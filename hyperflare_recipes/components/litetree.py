# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe LiteTree branching scorer, Gumbel Hedge, best-first tree builder, and pipelined shortlist runner.

Architectural boundary:
- This module and ``litetree_weights.py`` implement the recipe-agnostic 17-tensor FP32
  LiteTree head with optional vocabulary-wide ``MarkovFusionSidecar`` fusion, Gumbel Hedge,
  FP64 best-first tree expansion, survival confidence, cost-optimal width selection, and
  overlapped vocabulary-parallel shortlist scoring.
- ``hyperflare_recipes/recipes/nemotron_h/litetree.py`` and ``draft_weights.py`` implement
  the Nemotron-H 19-tensor Mamba/hybrid speculator with per-request LRU n-gram Markov tables
  (``flare::litetree_{markov_absorb,markov_features,markov_update,build,walk_accept}``).
  The two subsystems have disjoint custom-op names, weight schemas, and Markov state models.
- The four pipelining ops (``flare::litetree_{fork_root,fork_hidden,pipelined_depth_step,join_stream}``)
  share one caller-owned auxiliary stream handle so root prep, hidden prep, and depth steps
  ``0..D-1`` execute sequentially on that stream with a single trailing main-stream join
  (unlike ``side_streams.Task``'s one-in-flight-event-per-task lifecycle), while enforcing
  storage disjointness across mutated and read-only operands in both eager and fake/meta modes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .collectives import order_barrier
from .litetree_weights import LiteTreeConfig, LiteTreeWeights, MarkovFusionSidecar
from .side_streams import _spans_may_overlap, _tensor_byte_span
from .vp_markov_shortlists import (
    PreparedVPMarkovShortlists,
    _markov_head_vocab_size,
    _vp_markov_precompute_d0_kernel,
    build_markov_coupled_shortlists,
    make_markov_logits_fn,
)
from .vp_tree_verifier import gumbel32, gumbel32_cpu

NONE_FLOOR = 1e-6
DEFAULT_COST_OPTIMAL_WIDTHS: tuple[int, ...] = (4, 6, 8, 16)


@triton.jit
def _litetree_embed_rmsnorm_prior_kernel(
    Src,
    Toks,
    PriorW,
    OutEmb,
    OutPrior,
    src_stride,
    VOCAB: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    IS_EMBED: tl.constexpr,
    OUT_BF16: tl.constexpr,
    COMPUTE_PRIOR: tl.constexpr,
):
    """Fused single-pass embedding gather (or dense row read), FP32 RMSNorm, cast, and token prior dot."""
    row = tl.program_id(0).to(tl.int64)
    if IS_EMBED:
        tok = tl.load(Toks + row).to(tl.int64)
        tok = tl.minimum(tl.maximum(tok, 0), VOCAB - 1)
        src_ptr = Src + tok * src_stride
    else:
        src_ptr = Src + row * src_stride

    out_ptr = OutEmb + row * H
    if H == 5120:
        h = tl.arange(0, 1024)
        x0 = tl.load(src_ptr + h).to(tl.float32)
        x1 = tl.load(src_ptr + 1024 + h).to(tl.float32)
        x2 = tl.load(src_ptr + 2048 + h).to(tl.float32)
        x3 = tl.load(src_ptr + 3072 + h).to(tl.float32)
        x4 = tl.load(src_ptr + 4096 + h).to(tl.float32)
        if COMPUTE_PRIOR:
            w0 = tl.load(PriorW + h).to(tl.float32)
            w1 = tl.load(PriorW + 1024 + h).to(tl.float32)
            w2 = tl.load(PriorW + 2048 + h).to(tl.float32)
            w3 = tl.load(PriorW + 3072 + h).to(tl.float32)
            w4 = tl.load(PriorW + 4096 + h).to(tl.float32)
        sum_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4, axis=0)
        inv_rms = tl.rsqrt(sum_sq * (1.0 / H) + 1e-5)
        if OUT_BF16:
            tl.store(out_ptr + h, (x0 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 1024 + h, (x1 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 2048 + h, (x2 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 3072 + h, (x3 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 4096 + h, (x4 * inv_rms).to(tl.bfloat16))
        else:
            tl.store(out_ptr + h, x0 * inv_rms)
            tl.store(out_ptr + 1024 + h, x1 * inv_rms)
            tl.store(out_ptr + 2048 + h, x2 * inv_rms)
            tl.store(out_ptr + 3072 + h, x3 * inv_rms)
            tl.store(out_ptr + 4096 + h, x4 * inv_rms)
        if COMPUTE_PRIOR:
            raw_prior = tl.sum(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + x4 * w4, axis=0)
            tl.store(OutPrior + row, raw_prior * inv_rms)
    elif BLOCK_H >= H:
        h = tl.arange(0, BLOCK_H)
        hm = h < H
        x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
        if COMPUTE_PRIOR:
            wp = tl.load(PriorW + h, mask=hm, other=0.0).to(tl.float32)
        sum_sq = tl.sum(x * x, axis=0)
        inv_rms = tl.rsqrt(sum_sq * (1.0 / H) + 1e-5)
        xn = x * inv_rms
        if OUT_BF16:
            tl.store(out_ptr + h, xn.to(tl.bfloat16), mask=hm)
        else:
            tl.store(out_ptr + h, xn, mask=hm)
        if COMPUTE_PRIOR:
            raw_prior = tl.sum(x * wp, axis=0)
            tl.store(OutPrior + row, raw_prior * inv_rms)
    else:
        sq_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
            sq_vec += x * x
        inv_rms = tl.rsqrt(tl.sum(sq_vec, axis=0) * (1.0 / H) + 1e-5)

        prior_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
            xn = x * inv_rms
            if OUT_BF16:
                tl.store(out_ptr + h, xn.to(tl.bfloat16), mask=hm)
            else:
                tl.store(out_ptr + h, xn, mask=hm)
            if COMPUTE_PRIOR:
                wp = tl.load(PriorW + h, mask=hm, other=0.0).to(tl.float32)
                prior_vec += xn * wp
        if COMPUTE_PRIOR:
            tl.store(OutPrior + row, tl.sum(prior_vec, axis=0))


@triton.jit
def _litetree_layernorm_rows_kernel(
    X,
    Out,
    stride_x,
    stride_o,
    R: tl.constexpr,
    BR: tl.constexpr,
):
    """Parameter-free FP32 layer normalization over strided rows of width R."""
    row = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, BR)
    rm = r < R
    x = tl.load(X + row * stride_x + r, mask=rm, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) * (1.0 / R)
    diff = tl.where(rm, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) * (1.0 / R)
    y = diff * tl.rsqrt(var + 1e-5)
    tl.store(Out + row * stride_o + r, y, mask=rm)


@triton.jit
def _litetree_hidden_finalize_kernel(
    Hp,
    MWmOut,
    G,
    Gh,
    Mlp0HWT,
    PosT,
    Mlp0Bias,
    OutGMix,
    OutGhHp,
    OutMlpHTerm,
    DEPTH: tl.constexpr,
    R: tl.constexpr,
    BR: tl.constexpr,
    M_H: tl.constexpr,
    MLP_DIM: tl.constexpr,
    BM: tl.constexpr,
):
    """Fuse depth-conditioned g_mix, gh * hp, and hidden MLP context terms."""
    bj = tl.program_id(0).to(tl.int64)
    d = bj % DEPTH

    r = tl.arange(0, BR)
    rm = r < R
    hp = tl.load(Hp + bj * R + r, mask=rm, other=0.0).to(tl.float32)
    m_base = bj * (R + M_H)
    m_part = tl.load(MWmOut + m_base + r, mask=rm, other=0.0).to(tl.float32)
    g_d = tl.load(G + d * R + r, mask=rm, other=0.0).to(tl.float32)
    gh_d = tl.load(Gh + d * R + r, mask=rm, other=0.0).to(tl.float32)
    tl.store(OutGMix + bj * R + r, g_d + m_part, mask=rm)
    tl.store(OutGhHp + bj * R + r, gh_d * hp, mask=rm)

    m = tl.arange(0, BM)
    mm = m < MLP_DIM
    acc = tl.load(Mlp0Bias + m, mask=mm, other=0.0).to(tl.float32) + tl.load(
        PosT + d * MLP_DIM + m, mask=mm, other=0.0
    ).to(tl.float32)
    for j in range(M_H):
        hm_j = tl.load(MWmOut + m_base + R + j).to(tl.float32)
        w_j = tl.load(Mlp0HWT + j * MLP_DIM + m, mask=mm, other=0.0).to(tl.float32)
        acc += hm_j * w_j
    tl.store(OutMlpHTerm + bj * MLP_DIM + m, acc, mask=mm)


@triton.jit
def _litetree_query_bilinear_kernel(
    URoot,
    UPrev,
    GMix,
    GhHp,
    V,
    OutBilinear,
    u_batch_stride,
    u_depth_stride,
    v_batch_stride,
    v_depth_stride,
    v_k_stride,
    depth_idx,
    TOTAL_DEPTH: tl.constexpr,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SCALE_R: tl.constexpr,
    SINGLE_DEPTH: tl.constexpr,
):
    """Fused parent query modulation and scaled bilinear score dot product without materializing queries."""
    pid = tl.program_id(0).to(tl.int64)
    s = pid % SLOTS
    if SINGLE_DEPTH:
        b = pid // SLOTS
        d = (b * 0 + depth_idx).to(tl.int64)
        v_d = tl.full((), 0, dtype=tl.int64)
    else:
        bj_local = pid // SLOTS
        b = bj_local // TOTAL_DEPTH
        d = bj_local % TOTAL_DEPTH
        v_d = d
    bj = b * TOTAL_DEPTH + d

    use_root = (d == 0) | (s == K)
    u_ptr = tl.where(
        use_root,
        URoot + b * R,
        UPrev
        + b * u_batch_stride
        + tl.maximum(d - 1, 0) * u_depth_stride
        + tl.minimum(s, K - 1) * R,
    )
    g_ptr = GMix + bj * R
    gh_ptr = GhHp + bj * R
    v_base = V + b * v_batch_stride + v_d * v_depth_stride

    c = tl.arange(0, BK)
    cm = c < K
    acc = tl.zeros((BK,), dtype=tl.float32)
    for r0 in range(0, R, BLOCK_R):
        col_r = r0 + tl.arange(0, BLOCK_R)
        r_ok = col_r < R
        u_vec = tl.load(u_ptr + col_r, mask=r_ok, other=0.0).to(tl.float32)
        g_vec = tl.load(g_ptr + col_r, mask=r_ok, other=0.0).to(tl.float32)
        gh_vec = tl.load(gh_ptr + col_r, mask=r_ok, other=0.0).to(tl.float32)
        q_vec = u_vec * g_vec + gh_vec
        v_mat = tl.load(
            v_base + c[:, None].to(tl.int64) * v_k_stride + col_r[None, :],
            mask=cm[:, None] & r_ok[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(v_mat * q_vec[None, :], axis=1)

    tl.store(OutBilinear + (bj * SLOTS + s) * K + c, acc * SCALE_R, mask=cm)


@triton.jit
def _litetree_markov_bias_kernel(
    Roots,
    Ids,
    MarkEmbed,
    MarkHead,
    MarkScale,
    GateLogits,
    OutMarkovBias,
    depth_idx,
    TOTAL_DEPTH: tl.constexpr,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    MK_VOCAB: tl.constexpr,
    MK_RANK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    FP8: tl.constexpr,
    HAS_GATE_LOGITS: tl.constexpr,
    DEFAULT_GATE: tl.constexpr,
    SINGLE_DEPTH: tl.constexpr,
):
    """Fused Markov parent/candidate embedding gather, inner product, and depth gate scaling."""
    pid = tl.program_id(0).to(tl.int64)
    s = pid % SLOTS
    if SINGLE_DEPTH:
        b = pid // SLOTS
        d = (b * 0 + depth_idx).to(tl.int64)
    else:
        bj_local = pid // SLOTS
        b = bj_local // TOTAL_DEPTH
        d = bj_local % TOTAL_DEPTH
    bj = b * TOTAL_DEPTH + d

    use_root = (d == 0) | (s == K)
    ptok = tl.where(
        use_root,
        tl.load(Roots + b).to(tl.int64),
        tl.load(Ids + (bj - 1) * K + tl.minimum(s, K - 1), mask=~use_root, other=0).to(
            tl.int64
        ),
    )
    ptok = tl.minimum(tl.maximum(ptok, 0), MK_VOCAB - 1)

    c = tl.arange(0, BK)
    cm = c < K
    ctok = tl.load(Ids + bj * K + c, mask=cm, other=0).to(tl.int64)
    ctok = tl.minimum(tl.maximum(ctok, 0), MK_VOCAB - 1)

    acc = tl.zeros((BK,), dtype=tl.float32)
    for r0 in range(0, MK_RANK, BLOCK_R):
        col_r = r0 + tl.arange(0, BLOCK_R)
        r_ok = col_r < MK_RANK
        p_vec = tl.load(MarkEmbed + ptok * MK_RANK + col_r, mask=r_ok, other=0.0).to(
            tl.float32
        )
        c_mat = tl.load(
            MarkHead + ctok[:, None] * MK_RANK + col_r[None, :],
            mask=cm[:, None] & r_ok[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(c_mat * p_vec[None, :], axis=1)

    if FP8:
        scale = tl.load(MarkScale + ctok, mask=cm, other=0.0).to(tl.float32)
        acc *= scale
    acc_mean = tl.sum(tl.where(cm, acc, 0.0), axis=0) * (1.0 / K)
    acc = acc - acc_mean
    if HAS_GATE_LOGITS:
        gate = tl.sigmoid(tl.load(GateLogits + d).to(tl.float32))
    else:
        gate = DEFAULT_GATE
    tl.store(OutMarkovBias + (bj * SLOTS + s) * K + c, acc * gate, mask=cm)


@triton.jit
def _litetree_fused_mlp_kernel(
    Roots,
    LogP,
    Ids,
    MlpHTerm,
    Mlp0LpWT,
    Mlp0PrevLpWT,
    Mlp0NoneT,
    Mlp0SlotT,
    Mlp0ParentLpT,
    Mlp0RankT,
    Mlp2W,
    Mlp2B,
    OutMlp,
    OutNone0,
    depth_idx,
    TOTAL_DEPTH: tl.constexpr,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    MLP_DIM: tl.constexpr,
    BM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    OT: tl.constexpr,
    SINGLE_DEPTH: tl.constexpr,
):
    """Fused none0, parent rank lookup, split-MLP layer 0, SiLU, and layer 2 projection."""
    pid = tl.program_id(0).to(tl.int64)
    s = pid % SLOTS
    if SINGLE_DEPTH:
        b = pid // SLOTS
        d = (b * 0 + depth_idx).to(tl.int64)
    else:
        bj_local = pid // SLOTS
        b = bj_local // TOTAL_DEPTH
        d = bj_local % TOTAL_DEPTH
    bj = b * TOTAL_DEPTH + d

    c = tl.arange(0, BK)
    cm = c < K
    lp_vec = tl.load(LogP + bj * K + c, mask=cm, other=-float("inf")).to(tl.float32)
    ctok_vec = tl.load(Ids + bj * K + c, mask=cm, other=-1).to(tl.int64)

    mx_lp = tl.max(tl.where(cm, lp_vec, -float("inf")), axis=0)
    safe_mx = tl.where(mx_lp == -float("inf"), 0.0, mx_lp)
    sum_exp = tl.sum(tl.where(cm, tl.exp(lp_vec - safe_mx), 0.0), axis=0)
    mass = tl.minimum(mx_lp + tl.log(sum_exp), 0.0)
    neg_expm1 = tl.where(
        mass > -1e-3,
        -mass
        * (
            1.0
            + mass * (0.5 + mass * (0.16666666666666666 + mass * 0.041666666666666664))
        ),
        1.0 - tl.exp(mass),
    )
    none0 = tl.log(tl.maximum(neg_expm1, 1e-6))
    if s == 0:
        tl.store(OutNone0 + bj, none0)

    use_root = (d == 0) | (s == K)
    ptok = tl.where(
        use_root,
        tl.load(Roots + b).to(tl.int64),
        tl.load(Ids + (bj - 1) * K + tl.minimum(s, K - 1), mask=~use_root, other=0).to(
            tl.int64
        ),
    )
    parent_rank = tl.min(tl.where(cm & (ctok_vec == ptok), c, K), axis=0).to(tl.int64)
    has_plp = (d > 0) & (s < K)
    plp_s = tl.load(
        LogP + (bj - 1) * K + tl.minimum(s, K - 1), mask=has_plp, other=0.0
    ).to(tl.float32)

    m = tl.arange(0, BM)
    mm = m < MLP_DIM
    acc = (
        tl.load(MlpHTerm + bj * MLP_DIM + m, mask=mm, other=0.0).to(tl.float32)
        + tl.load(Mlp0SlotT + s * MLP_DIM + m, mask=mm, other=0.0).to(tl.float32)
        + plp_s * tl.load(Mlp0ParentLpT + m, mask=mm, other=0.0).to(tl.float32)
        + tl.load(Mlp0RankT + parent_rank * MLP_DIM + m, mask=mm, other=0.0).to(
            tl.float32
        )
        + none0 * tl.load(Mlp0NoneT + m, mask=mm, other=0.0).to(tl.float32)
    )
    for c_i in range(K):
        lp_ci = tl.load(LogP + bj * K + c_i).to(tl.float32)
        acc += lp_ci * tl.load(Mlp0LpWT + c_i * MLP_DIM + m, mask=mm, other=0.0).to(
            tl.float32
        )
        if d > 0:
            plp_ci = tl.load(LogP + (bj - 1) * K + c_i).to(tl.float32)
            acc += plp_ci * tl.load(
                Mlp0PrevLpWT + c_i * MLP_DIM + m, mask=mm, other=0.0
            ).to(tl.float32)

    silu = acc * tl.sigmoid(acc)
    out_base = (bj * SLOTS + s) * OUT_DIM
    for o0 in range(0, OUT_DIM, OT):
        o = o0 + tl.arange(0, OT)
        om = o < OUT_DIM
        w2 = tl.load(
            Mlp2W + o[:, None] * MLP_DIM + m[None, :],
            mask=om[:, None] & mm[None, :],
            other=0.0,
        ).to(tl.float32)
        b2 = tl.load(Mlp2B + o, mask=om, other=0.0).to(tl.float32)
        y = b2 + tl.sum(silu[None, :] * w2, axis=1)
        tl.store(OutMlp + out_base + o, y, mask=om)


def _litetree_wave_splits(
    rank: int, mlp_dim: int, slots: int
) -> tuple[int, int, int, int]:
    """Return ``(split_r, chunk_r, split_m, chunk_m)`` fitting within ``slots`` CTAs per batch row."""
    split_r = 1
    for cand in (8, 4, 2):
        if cand <= slots and rank >= cand * 64 and (rank % cand == 0):
            split_r = cand
            break
    if split_r == 1:
        for cand in (8, 4, 2):
            if cand <= slots and rank >= cand * 32 and (rank % cand == 0):
                split_r = cand
                break
    split_m = 1
    for cand in (16, 8, 4, 2):
        if cand <= slots and mlp_dim >= cand * 32 and (mlp_dim % cand == 0):
            split_m = cand
            break
    if split_m == 1:
        for cand in (16, 8, 4, 2):
            if cand <= slots and mlp_dim >= cand * 16 and (mlp_dim % cand == 0):
                split_m = cand
                break
    return split_r, rank // split_r, split_m, mlp_dim // split_m


@triton.jit
def _litetree_post_proj_wave_kernel(
    Roots,
    URoot,
    UBuf,
    GMix,
    GHHp,
    ProjUV,
    VSrc,
    LogP,
    Ids,
    MlpHTerm,
    Mlp0LpWT,
    Mlp0PrevLpWT,
    Mlp0NoneT,
    Mlp0SlotT,
    Mlp0ParentLpT,
    Mlp0RankT,
    Mlp2W,
    Mlp2B,
    MarkEmbed,
    MarkHead,
    MarkScale,
    GateLogits,
    SlotTable,
    TokenPrior,
    PrevBias,
    NextBias,
    LogA,
    NoneBias,
    RepeatBias,
    Seeds,
    RootPos,
    Temperatures,
    OutBilinear,
    OutMarkovBias,
    OutMlp,
    OutNone0,
    OutScores,
    OutNone,
    OutHedged,
    u_stride_b,
    u_stride_d,
    proj_stride_r,
    v_stride_b,
    v_stride_k,
    body_depth,
    epi_depth,
    TOTAL_DEPTH: tl.constexpr,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    R: tl.constexpr,
    BR: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SCALE_R: tl.constexpr,
    MLP_DIM: tl.constexpr,
    BM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    OT: tl.constexpr,
    MK_VOCAB: tl.constexpr,
    MK_RANK: tl.constexpr,
    MK_BLOCK_R: tl.constexpr,
    HAS_MARKOV: tl.constexpr,
    FP8: tl.constexpr,
    HAS_GATE_LOGITS: tl.constexpr,
    DEFAULT_GATE: tl.constexpr,
    NEED_U: tl.constexpr,
    FUSE_HEDGE: tl.constexpr,
    HEDGE_W: tl.constexpr,
    HEDGE_TOP_P: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
    BS: tl.constexpr = 32,
    BO: tl.constexpr = 32,
    SPLIT_R: tl.constexpr = 1,
    CHUNK_R: tl.constexpr = 512,
    SPLIT_M: tl.constexpr = 1,
    CHUNK_M: tl.constexpr = 512,
    TILE_M: tl.constexpr = 64,
):
    """Task-parallel wave executing split-R bilinear, split-M all-slots MLP, Markov bias, u-LN, and epilogue."""
    pid = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    b = pid // SLOTS
    s = pid % SLOTS

    if task == 0:
        if s < SPLIT_R:
            d = (b * 0 + body_depth).to(tl.int64)
            bj = b * TOTAL_DEPTH + d
            s_idx = tl.arange(0, BS)
            s_ok = s_idx < SLOTS
            c_idx = tl.arange(0, BK)
            c_ok = c_idx < K
            r_start = s * CHUNK_R
            r_end = tl.minimum(r_start + CHUNK_R, R)
            g_off = bj * R
            v_base = b * v_stride_b
            acc = tl.zeros((BS, BK), dtype=tl.float32)

            for r_off in tl.static_range(0, CHUNK_R, BLOCK_R):
                col_r = r_start + r_off + tl.arange(0, BLOCK_R)
                r_ok = col_r < r_end
                g_m = tl.load(GMix + g_off + col_r, mask=r_ok, other=0.0).to(tl.float32)
                gh_v = tl.load(GHHp + g_off + col_r, mask=r_ok, other=0.0).to(
                    tl.float32
                )
                u_root_v = tl.load(URoot + b * R + col_r, mask=r_ok, other=0.0).to(
                    tl.float32
                )
                if d == 0:
                    u_mat = tl.broadcast_to(u_root_v[None, :], (BS, BLOCK_R))
                else:
                    prev_u_base = b * u_stride_b + (d - 1) * u_stride_d
                    s_clamp = tl.minimum(s_idx, K - 1).to(tl.int64)
                    u_prev = tl.load(
                        UBuf + prev_u_base + s_clamp[:, None] * R + col_r[None, :],
                        mask=(s_idx[:, None] < K) & r_ok[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    u_mat = tl.where(s_idx[:, None] < K, u_prev, u_root_v[None, :])
                q_mat = tl.where(
                    s_ok[:, None] & r_ok[None, :],
                    u_mat * g_m[None, :] + gh_v[None, :],
                    0.0,
                )
                v_mat = tl.load(
                    VSrc
                    + v_base
                    + c_idx[:, None].to(tl.int64) * v_stride_k
                    + col_r[None, :],
                    mask=c_ok[:, None] & r_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.dot(q_mat, tl.trans(v_mat), allow_tf32=False)

            out_base = ((bj * SPLIT_R + s) * SLOTS) * K
            tl.store(
                OutBilinear
                + out_base
                + s_idx[:, None].to(tl.int64) * K
                + c_idx[None, :],
                acc * SCALE_R,
                mask=s_ok[:, None] & c_ok[None, :],
            )
    elif task == 1:
        if s < SPLIT_M:
            d = (b * 0 + body_depth).to(tl.int64)
            bj = b * TOTAL_DEPTH + d
            s_idx = tl.arange(0, BS)
            s_ok = s_idx < SLOTS
            c_idx = tl.arange(0, BK)
            c_ok = c_idx < K
            o_idx = tl.arange(0, BO)
            o_ok = o_idx < OUT_DIM

            lp_vec = tl.load(LogP + bj * K + c_idx, mask=c_ok, other=-float("inf")).to(
                tl.float32
            )
            ctok_vec = tl.load(Ids + bj * K + c_idx, mask=c_ok, other=-1).to(tl.int64)

            mx_lp = tl.max(tl.where(c_ok, lp_vec, -float("inf")), axis=0)
            safe_mx = tl.where(mx_lp == -float("inf"), 0.0, mx_lp)
            sum_exp = tl.sum(tl.where(c_ok, tl.exp(lp_vec - safe_mx), 0.0), axis=0)
            mass = tl.minimum(mx_lp + tl.log(sum_exp), 0.0)
            neg_expm1 = tl.where(
                mass > -1e-3,
                -mass
                * (
                    1.0
                    + mass
                    * (0.5 + mass * (0.16666666666666666 + mass * 0.041666666666666664))
                ),
                1.0 - tl.exp(mass),
            )
            none0 = tl.log(tl.maximum(neg_expm1, 1e-6))
            if s == 0:
                tl.store(OutNone0 + bj, none0)

            root_tok = tl.load(Roots + b).to(tl.int64)
            if d == 0:
                ptoks = tl.full((BS,), 0, dtype=tl.int64) + root_tok
                plp_s = tl.zeros((BS,), dtype=tl.float32)
                plp_vec = tl.zeros((BK,), dtype=tl.float32)
            else:
                s_clamp = tl.minimum(s_idx, K - 1).to(tl.int64)
                prev_toks = tl.load(
                    Ids + (bj - 1) * K + s_clamp, mask=s_idx < K, other=0
                ).to(tl.int64)
                ptoks = tl.where(s_idx < K, prev_toks, root_tok)
                plp_s = tl.load(
                    LogP + (bj - 1) * K + s_clamp, mask=s_idx < K, other=0.0
                ).to(tl.float32)
                plp_vec = tl.load(LogP + (bj - 1) * K + c_idx, mask=c_ok, other=0.0).to(
                    tl.float32
                )

            match_r = c_ok[None, :] & (ctok_vec[None, :] == ptoks[:, None])
            parent_ranks = tl.min(tl.where(match_r, c_idx[None, :], K), axis=1).to(
                tl.int64
            )

            m_start = s * CHUNK_M
            m_end = tl.minimum(m_start + CHUNK_M, MLP_DIM)
            acc = tl.zeros((BS, BO), dtype=tl.float32)
            for m_off in tl.static_range(0, CHUNK_M, TILE_M):
                col_m = m_start + m_off + tl.arange(0, TILE_M)
                m_ok = col_m < m_end
                w_lp = tl.load(
                    Mlp0LpWT + c_idx[:, None].to(tl.int64) * MLP_DIM + col_m[None, :],
                    mask=c_ok[:, None] & m_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                ctx_m = (
                    tl.load(MlpHTerm + bj * MLP_DIM + col_m, mask=m_ok, other=0.0).to(
                        tl.float32
                    )
                    + none0
                    * tl.load(Mlp0NoneT + col_m, mask=m_ok, other=0.0).to(tl.float32)
                    + tl.sum(
                        tl.where(c_ok[:, None], lp_vec[:, None] * w_lp, 0.0), axis=0
                    )
                )
                if d > 0:
                    w_plp = tl.load(
                        Mlp0PrevLpWT
                        + c_idx[:, None].to(tl.int64) * MLP_DIM
                        + col_m[None, :],
                        mask=c_ok[:, None] & m_ok[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    ctx_m += tl.sum(
                        tl.where(c_ok[:, None], plp_vec[:, None] * w_plp, 0.0), axis=0
                    )

                slot_t = tl.load(
                    Mlp0SlotT + s_idx[:, None].to(tl.int64) * MLP_DIM + col_m[None, :],
                    mask=s_ok[:, None] & m_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                parent_lp_t = tl.load(Mlp0ParentLpT + col_m, mask=m_ok, other=0.0).to(
                    tl.float32
                )
                rank_t = tl.load(
                    Mlp0RankT + parent_ranks[:, None] * MLP_DIM + col_m[None, :],
                    mask=s_ok[:, None] & m_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                pre = (
                    ctx_m[None, :]
                    + slot_t
                    + plp_s[:, None] * parent_lp_t[None, :]
                    + rank_t
                )
                silu = tl.where(
                    s_ok[:, None] & m_ok[None, :], pre * tl.sigmoid(pre), 0.0
                )
                w2 = tl.load(
                    Mlp2W + o_idx[:, None].to(tl.int64) * MLP_DIM + col_m[None, :],
                    mask=o_ok[:, None] & m_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.dot(silu, tl.trans(w2), allow_tf32=False)

            if s == 0:
                b2 = tl.load(Mlp2B + o_idx, mask=o_ok, other=0.0).to(tl.float32)
                acc += b2[None, :]

            out_base = ((bj * SPLIT_M + s) * SLOTS) * OUT_DIM
            tl.store(
                OutMlp
                + out_base
                + s_idx[:, None].to(tl.int64) * OUT_DIM
                + o_idx[None, :],
                acc,
                mask=s_ok[:, None] & o_ok[None, :],
            )
    elif task == 2:
        if HAS_MARKOV and (s == 0):
            d = (b * 0 + body_depth).to(tl.int64)
            bj = b * TOTAL_DEPTH + d
            s_idx = tl.arange(0, BS)
            s_ok = s_idx < SLOTS
            c_idx = tl.arange(0, BK)
            c_ok = c_idx < K

            root_tok = tl.load(Roots + b).to(tl.int64)
            if d == 0:
                ptoks = tl.full((BS,), 0, dtype=tl.int64) + root_tok
            else:
                s_clamp = tl.minimum(s_idx, K - 1).to(tl.int64)
                prev_toks = tl.load(
                    Ids + (bj - 1) * K + s_clamp, mask=s_idx < K, other=0
                ).to(tl.int64)
                ptoks = tl.where(s_idx < K, prev_toks, root_tok)
            ptoks = tl.minimum(tl.maximum(ptoks, 0), MK_VOCAB - 1)
            ctoks = tl.minimum(
                tl.maximum(
                    tl.load(Ids + bj * K + c_idx, mask=c_ok, other=0).to(tl.int64), 0
                ),
                MK_VOCAB - 1,
            )

            acc = tl.zeros((BS, BK), dtype=tl.float32)
            for r0 in tl.static_range(0, MK_RANK, MK_BLOCK_R):
                col_r = r0 + tl.arange(0, MK_BLOCK_R)
                r_ok = col_r < MK_RANK
                p_mat = tl.load(
                    MarkEmbed + ptoks[:, None] * MK_RANK + col_r[None, :],
                    mask=s_ok[:, None] & r_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                c_mat = tl.load(
                    MarkHead + ctoks[:, None] * MK_RANK + col_r[None, :],
                    mask=c_ok[:, None] & r_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.dot(p_mat, tl.trans(c_mat), allow_tf32=False)
            if FP8:
                sc = tl.load(MarkScale + ctoks, mask=c_ok, other=0.0).to(tl.float32)
                acc *= sc[None, :]
            acc_mean = tl.sum(tl.where(c_ok[None, :], acc, 0.0), axis=1) * (1.0 / K)
            acc = acc - acc_mean[:, None]
            gate = (
                tl.sigmoid(tl.load(GateLogits + d).to(tl.float32))
                if HAS_GATE_LOGITS
                else DEFAULT_GATE
            )
            tl.store(
                OutMarkovBias
                + (bj * SLOTS + s_idx[:, None].to(tl.int64)) * K
                + c_idx[None, :],
                acc * gate,
                mask=s_ok[:, None] & c_ok[None, :],
            )
    elif task == 3:
        if NEED_U and (s < K):
            d = (b * 0 + body_depth).to(tl.int64)
            row = b * K + s
            r = tl.arange(0, BR)
            rm = r < R
            x = tl.load(ProjUV + row * proj_stride_r + r, mask=rm, other=0.0).to(
                tl.float32
            )
            mean = tl.sum(x, axis=0) * (1.0 / R)
            diff = tl.where(rm, x - mean, 0.0)
            var = tl.sum(diff * diff, axis=0) * (1.0 / R)
            y = diff * tl.rsqrt(var + 1e-5)
            tl.store(UBuf + ((b * TOTAL_DEPTH + d) * K + s) * R + r, y, mask=rm)
    elif task == 4:
        if epi_depth >= 0:
            d = (b * 0 + epi_depth).to(tl.int64)
            bj = b * TOTAL_DEPTH + d
            slot_row = bj * SLOTS + s
            c = tl.arange(0, BK)
            cm = c < K

            lp = tl.load(LogP + bj * K + c, mask=cm, other=-float("inf")).to(tl.float32)
            none0 = tl.load(OutNone0 + bj).to(tl.float32)

            if SPLIT_M == 1:
                mlp_base = slot_row * OUT_DIM
                bias_c = tl.load(OutMlp + mlp_base + c, mask=cm, other=0.0).to(
                    tl.float32
                )
                bias_none = tl.load(OutMlp + mlp_base + K).to(tl.float32)
                t_val = tl.load(OutMlp + mlp_base + K + 1).to(tl.float32)
            else:
                bias_c = tl.zeros((BK,), dtype=tl.float32)
                bias_none = tl.full((), 0.0, dtype=tl.float32)
                t_val = tl.full((), 0.0, dtype=tl.float32)
                for sp in tl.static_range(SPLIT_M):
                    mlp_base = ((bj * SPLIT_M + sp) * SLOTS + s) * OUT_DIM
                    bias_c += tl.load(OutMlp + mlp_base + c, mask=cm, other=0.0).to(
                        tl.float32
                    )
                    bias_none += tl.load(OutMlp + mlp_base + K).to(tl.float32)
                    t_val += tl.load(OutMlp + mlp_base + K + 1).to(tl.float32)

            if SPLIT_R == 1:
                bilin = tl.load(OutBilinear + slot_row * K + c, mask=cm, other=0.0).to(
                    tl.float32
                )
            else:
                bilin = tl.zeros((BK,), dtype=tl.float32)
                for sp in tl.static_range(SPLIT_R):
                    bi_base = ((bj * SPLIT_R + sp) * SLOTS + s) * K
                    bilin += tl.load(OutBilinear + bi_base + c, mask=cm, other=0.0).to(
                        tl.float32
                    )

            log_a_j = tl.load(LogA + d).to(tl.float32)
            temp = tl.exp(log_a_j + t_val)

            slot_bias = tl.load(
                SlotTable + (d * SLOTS + s) * K + c, mask=cm, other=0.0
            ).to(tl.float32)
            tok_prior = tl.load(TokenPrior + bj * K + c, mask=cm, other=0.0).to(
                tl.float32
            )

            use_root = (d == 0) | (s == K)
            ptok = tl.where(
                use_root,
                tl.load(Roots + b).to(tl.int64),
                tl.load(
                    Ids + (bj - 1) * K + tl.minimum(s, K - 1), mask=~use_root, other=0
                ).to(tl.int64),
            )
            ctok = tl.load(Ids + bj * K + c, mask=cm, other=-1).to(tl.int64)

            if d > 0:
                prev_c = tl.load(Ids + (bj - 1) * K + c, mask=cm, other=-2).to(tl.int64)
                match_p = cm[None, :] & (ctok[:, None] == prev_c[None, :])
                rank_p = tl.min(tl.where(match_p, c[None, :], K), axis=1)
            else:
                rank_p = tl.full((BK,), K, dtype=tl.int32)
            nb_prev = tl.load(PrevBias + rank_p, mask=cm, other=0.0).to(tl.float32)

            if d < TOTAL_DEPTH - 1:
                next_c = tl.load(Ids + (bj + 1) * K + c, mask=cm, other=-2).to(tl.int64)
                match_n = cm[None, :] & (ctok[:, None] == next_c[None, :])
                rank_n = tl.min(tl.where(match_n, c[None, :], K), axis=1)
            else:
                rank_n = tl.full((BK,), K, dtype=tl.int32)
            nb_next = tl.load(NextBias + rank_n, mask=cm, other=0.0).to(tl.float32)

            eq_j = tl.load(RepeatBias + d).to(tl.float32)
            rep = tl.where(cm & (ptok == ctok), eq_j, 0.0)

            z = (
                temp * lp
                + bias_c
                + slot_bias
                + tok_prior
                + nb_prev
                + nb_next
                + rep
                + bilin
            )
            if HAS_MARKOV:
                z += tl.load(OutMarkovBias + slot_row * K + c, mask=cm, other=0.0).to(
                    tl.float32
                )

            zn = none0 + tl.load(NoneBias + d).to(tl.float32) + bias_none
            z_masked = tl.where(cm, z, -float("inf"))
            max_c = tl.max(z_masked, axis=0)
            mx = tl.maximum(max_c, zn)
            sum_exp = tl.sum(tl.where(cm, tl.exp(z_masked - mx), 0.0), axis=0) + tl.exp(
                zn - mx
            )
            lse = mx + tl.log(sum_exp)

            out_s = z - lse
            tl.store(OutScores + slot_row * K + c, out_s, mask=cm)
            tl.store(OutNone + slot_row, zn - lse)

            if FUSE_HEDGE:
                v = lp
                t_tok = tl.where(cm, ctok, 0)
                mx_v = tl.max(tl.where(cm, v, -float("inf")), axis=0)
                e_v = tl.where(cm, tl.exp(v - mx_v), 0.0)
                p_v = e_v / tl.maximum(tl.sum(e_v, axis=0), 1e-30)

                vr = tl.reshape(v, (1, BK))
                tr = tl.reshape(t_tok, (1, BK))
                pr = tl.reshape(p_v, (1, BK))
                mr = tl.reshape(cm, (1, BK))
                vc = tl.reshape(v, (BK, 1))
                tcol = tl.reshape(t_tok, (BK, 1))
                before = mr & ((vr > vc) | ((vr == vc) & (tr < tcol)))
                excl = tl.sum(tl.where(before, pr, 0.0), axis=1)
                kept = cm & (excl < HEDGE_TOP_P)

                seed = tl.load(Seeds + b).to(tl.int64)
                pos = tl.load(RootPos + b).to(tl.int64) + d + 1
                if HAS_TEMPERATURES:
                    req_temp = tl.load(Temperatures + b).to(tl.float32)
                else:
                    req_temp = FIXED_TEMP
                do_hedge = (seed >= 0) & (req_temp > 0.0)

                g = gumbel32(seed + c * 0, pos + c * 0, t_tok)
                q = tl.exp(out_s)
                mass = tl.sum(tl.where(kept, q, 0.0), axis=0)
                zh = tl.where(kept, out_s + g, -float("inf"))
                mzh = tl.max(zh, axis=0)
                mzh = tl.where(mzh == -float("inf"), 0.0, mzh)
                ezh = tl.where(kept, tl.exp(zh - mzh), 0.0)
                den = tl.sum(ezh, axis=0)
                cc = tl.where(den > 0.0, ezh / tl.where(den > 0.0, den, 1.0), 0.0)
                h = tl.log(tl.maximum((1.0 - HEDGE_W) * q + HEDGE_W * mass * cc, 1e-38))
                tl.store(
                    OutHedged + slot_row * K + c,
                    tl.where(kept & do_hedge, h, out_s),
                    mask=cm,
                )


@triton.jit
def _litetree_epilogue_logsoftmax_kernel(
    Roots,
    LogP,
    None0,
    MlpOut,
    SlotTable,
    TokenPrior,
    PrevBias,
    NextBias,
    Ids,
    Bilinear,
    MarkovBias,
    LogA,
    NoneBias,
    RepeatBias,
    Seeds,
    RootPos,
    Temperatures,
    OutScores,
    OutNone,
    OutHedged,
    depth_idx,
    TOTAL_DEPTH: tl.constexpr,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    HAS_MARKOV: tl.constexpr,
    SINGLE_DEPTH: tl.constexpr,
    FUSE_HEDGE: tl.constexpr,
    HEDGE_W: tl.constexpr,
    HEDGE_TOP_P: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
    SPLIT_R: tl.constexpr = 1,
    SPLIT_M: tl.constexpr = 1,
):
    """Fused LiteTree neighbor lookup, logit combination, (K + 1)-way log-softmax, and optional Gumbel Hedge."""
    pid = tl.program_id(0).to(tl.int64)
    s = pid % SLOTS
    if SINGLE_DEPTH:
        b = pid // SLOTS
        d = (b * 0 + depth_idx).to(tl.int64)
    else:
        bj_local = pid // SLOTS
        b = bj_local // TOTAL_DEPTH
        d = bj_local % TOTAL_DEPTH
    bj = b * TOTAL_DEPTH + d
    slot_row = bj * SLOTS + s

    c = tl.arange(0, BK)
    cm = c < K

    lp = tl.load(LogP + bj * K + c, mask=cm, other=-float("inf")).to(tl.float32)
    none0 = tl.load(None0 + bj).to(tl.float32)

    if SPLIT_M == 1:
        mlp_base = slot_row * (K + 2)
        bias_c = tl.load(MlpOut + mlp_base + c, mask=cm, other=0.0).to(tl.float32)
        bias_none = tl.load(MlpOut + mlp_base + K).to(tl.float32)
        t_val = tl.load(MlpOut + mlp_base + K + 1).to(tl.float32)
    else:
        bias_c = tl.zeros((BK,), dtype=tl.float32)
        bias_none = tl.full((), 0.0, dtype=tl.float32)
        t_val = tl.full((), 0.0, dtype=tl.float32)
        for sp in tl.static_range(SPLIT_M):
            mlp_base = ((bj * SPLIT_M + sp) * SLOTS + s) * (K + 2)
            bias_c += tl.load(MlpOut + mlp_base + c, mask=cm, other=0.0).to(tl.float32)
            bias_none += tl.load(MlpOut + mlp_base + K).to(tl.float32)
            t_val += tl.load(MlpOut + mlp_base + K + 1).to(tl.float32)

    if SPLIT_R == 1:
        bilin = tl.load(Bilinear + slot_row * K + c, mask=cm, other=0.0).to(tl.float32)
    else:
        bilin = tl.zeros((BK,), dtype=tl.float32)
        for sp in tl.static_range(SPLIT_R):
            bi_base = ((bj * SPLIT_R + sp) * SLOTS + s) * K
            bilin += tl.load(Bilinear + bi_base + c, mask=cm, other=0.0).to(tl.float32)

    log_a_j = tl.load(LogA + d).to(tl.float32)
    temp = tl.exp(log_a_j + t_val)

    slot_bias = tl.load(SlotTable + (d * SLOTS + s) * K + c, mask=cm, other=0.0).to(
        tl.float32
    )
    tok_prior = tl.load(TokenPrior + bj * K + c, mask=cm, other=0.0).to(tl.float32)

    use_root = (d == 0) | (s == K)
    ptok = tl.where(
        use_root,
        tl.load(Roots + b).to(tl.int64),
        tl.load(Ids + (bj - 1) * K + tl.minimum(s, K - 1), mask=~use_root, other=0).to(
            tl.int64
        ),
    )
    ctok = tl.load(Ids + bj * K + c, mask=cm, other=-1).to(tl.int64)

    if d > 0:
        prev_c = tl.load(Ids + (bj - 1) * K + c, mask=cm, other=-2).to(tl.int64)
        match_p = cm[None, :] & (ctok[:, None] == prev_c[None, :])
        rank_p = tl.min(tl.where(match_p, c[None, :], K), axis=1)
    else:
        rank_p = tl.full((BK,), K, dtype=tl.int32)
    nb_prev = tl.load(PrevBias + rank_p, mask=cm, other=0.0).to(tl.float32)

    if d < TOTAL_DEPTH - 1:
        next_c = tl.load(Ids + (bj + 1) * K + c, mask=cm, other=-2).to(tl.int64)
        match_n = cm[None, :] & (ctok[:, None] == next_c[None, :])
        rank_n = tl.min(tl.where(match_n, c[None, :], K), axis=1)
    else:
        rank_n = tl.full((BK,), K, dtype=tl.int32)
    nb_next = tl.load(NextBias + rank_n, mask=cm, other=0.0).to(tl.float32)

    eq_j = tl.load(RepeatBias + d).to(tl.float32)
    rep = tl.where(cm & (ptok == ctok), eq_j, 0.0)

    z = temp * lp + bias_c + slot_bias + tok_prior + nb_prev + nb_next + rep + bilin
    if HAS_MARKOV:
        z += tl.load(MarkovBias + slot_row * K + c, mask=cm, other=0.0).to(tl.float32)

    zn = none0 + tl.load(NoneBias + d).to(tl.float32) + bias_none
    z_masked = tl.where(cm, z, -float("inf"))
    max_c = tl.max(z_masked, axis=0)
    mx = tl.maximum(max_c, zn)
    sum_exp = tl.sum(tl.where(cm, tl.exp(z_masked - mx), 0.0), axis=0) + tl.exp(zn - mx)
    lse = mx + tl.log(sum_exp)

    out_s = z - lse
    tl.store(OutScores + slot_row * K + c, out_s, mask=cm)
    tl.store(OutNone + slot_row, zn - lse)

    if FUSE_HEDGE:
        v = lp
        t_tok = tl.where(cm, ctok, 0)
        mx_v = tl.max(tl.where(cm, v, -float("inf")), axis=0)
        e_v = tl.where(cm, tl.exp(v - mx_v), 0.0)
        p_v = e_v / tl.maximum(tl.sum(e_v, axis=0), 1e-30)

        vr = tl.reshape(v, (1, BK))
        tr = tl.reshape(t_tok, (1, BK))
        pr = tl.reshape(p_v, (1, BK))
        mr = tl.reshape(cm, (1, BK))
        vc = tl.reshape(v, (BK, 1))
        tcol = tl.reshape(t_tok, (BK, 1))
        before = mr & ((vr > vc) | ((vr == vc) & (tr < tcol)))
        excl = tl.sum(tl.where(before, pr, 0.0), axis=1)
        kept = cm & (excl < HEDGE_TOP_P)

        seed = tl.load(Seeds + b).to(tl.int64)
        pos = tl.load(RootPos + b).to(tl.int64) + d + 1
        if HAS_TEMPERATURES:
            req_temp = tl.load(Temperatures + b).to(tl.float32)
        else:
            req_temp = FIXED_TEMP
        do_hedge = (seed >= 0) & (req_temp > 0.0)

        g = gumbel32(seed + c * 0, pos + c * 0, t_tok)
        q = tl.exp(out_s)
        mass = tl.sum(tl.where(kept, q, 0.0), axis=0)
        zh = tl.where(kept, out_s + g, -float("inf"))
        mzh = tl.max(zh, axis=0)
        mzh = tl.where(mzh == -float("inf"), 0.0, mzh)
        ezh = tl.where(kept, tl.exp(zh - mzh), 0.0)
        den = tl.sum(ezh, axis=0)
        cc = tl.where(den > 0.0, ezh / tl.where(den > 0.0, den, 1.0), 0.0)
        h = tl.log(tl.maximum((1.0 - HEDGE_W) * q + HEDGE_W * mass * cc, 1e-38))
        tl.store(
            OutHedged + slot_row * K + c, tl.where(kept & do_hedge, h, out_s), mask=cm
        )


@triton.jit
def _hedge_rows_batched_kernel(
    S,
    Ids,
    LogP,
    Seeds,
    RootPos,
    Out,
    ROWS: tl.constexpr,
    NS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    W: tl.constexpr,
    TOP_P: tl.constexpr,
):
    """Batched position-keyed Gumbel Hedge over [B, ROWS, NS, K], parallel across all (b, j, s)."""
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    s = tl.program_id(2).to(tl.int64)
    c = tl.arange(0, BK)
    cm = c < K

    bj = b * ROWS + j
    v = tl.load(LogP + bj * K + c, mask=cm, other=-float("inf")).to(tl.float32)
    t = tl.load(Ids + bj * K + c, mask=cm, other=0).to(tl.int64)
    mx = tl.max(tl.where(cm, v, -float("inf")), axis=0)
    e = tl.where(cm, tl.exp(v - mx), 0.0)
    p = e / tl.maximum(tl.sum(e, axis=0), 1e-30)

    vr = tl.reshape(v, (1, BK))
    tr = tl.reshape(t, (1, BK))
    pr = tl.reshape(p, (1, BK))
    mr = tl.reshape(cm, (1, BK))
    vc = tl.reshape(v, (BK, 1))
    tcol = tl.reshape(t, (BK, 1))
    before = mr & ((vr > vc) | ((vr == vc) & (tr < tcol)))
    excl = tl.sum(tl.where(before, pr, 0.0), axis=1)
    kept = cm & (excl < TOP_P)

    seed = tl.load(Seeds + b).to(tl.int64)
    pos = tl.load(RootPos + b).to(tl.int64) + j + 1
    g = gumbel32(seed + c * 0, pos + c * 0, t)

    slot_off = (bj * NS + s) * K
    x = tl.load(S + slot_off + c, mask=cm, other=-float("inf")).to(tl.float32)
    q = tl.exp(x)
    mass = tl.sum(tl.where(kept, q, 0.0), axis=0)
    z = tl.where(kept, x + g, -float("inf"))
    mz = tl.max(z, axis=0)
    mz = tl.where(mz == -float("inf"), 0.0, mz)
    ez = tl.where(kept, tl.exp(z - mz), 0.0)
    den = tl.sum(ez, axis=0)
    cc = tl.where(den > 0.0, ez / tl.where(den > 0.0, den, 1.0), 0.0)
    h = tl.log(tl.maximum((1.0 - W) * q + W * mass * cc, 1e-38))
    tl.store(
        Out + slot_off + c,
        tl.where(kept & (seed >= 0), h, x),
        mask=cm,
    )


@triton.jit
def _lattice_sort_batched_kernel(
    Lattice,
    SRank,
    SScore,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    NSLOT: tl.constexpr,
    BS: tl.constexpr,
    BC: tl.constexpr,
    TOP1_LOG_BONUS: tl.constexpr,
    EDGE_LOG_BONUS: tl.constexpr,
):
    """Sort each [NSLOT, K] score slab in decreasing order with deterministic low-index tie-break."""
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    s = tl.arange(0, BS)
    c = tl.arange(0, BC)
    m = (s[:, None] < NSLOT) & (c[None, :] < K)
    base = (b * ROWS + j) * NSLOT * K
    x = tl.load(
        Lattice + base + s[:, None] * K + c[None, :], mask=m, other=-float("inf")
    ).to(tl.float32)
    x += EDGE_LOG_BONUS
    x += tl.where(c[None, :] == 0, TOP1_LOG_BONUS, 0.0)
    x = tl.where(m, x, -float("inf"))
    i = x.to(tl.int32, bitcast=True)
    o = tl.where(i >= 0, i, i ^ 0x7FFFFFFF).to(tl.int64)
    key = o * 64 + (63 - c[None, :]).to(tl.int64)
    key = tl.sort(key, dim=1, descending=True)
    rk = (63 - (key & 63)).to(tl.int32)
    o2 = (key >> 6).to(tl.int32)
    xs = tl.where(o2 >= 0, o2, o2 ^ 0x7FFFFFFF).to(tl.float32, bitcast=True)
    tl.store(SRank + base + s[:, None] * K + c[None, :], rk, mask=m)
    tl.store(SScore + base + s[:, None] * K + c[None, :], xs, mask=m)


@triton.jit
def _f64_to_ord64(x):
    """Map finite or -inf IEEE-754 float64 values to order-preserving signed int64 keys."""
    bits = x.to(tl.int64, bitcast=True)
    neg_zero = tl.full((), -0x7FFFFFFFFFFFFFFF - 1, dtype=tl.int64)
    bits = tl.where(bits == neg_zero, 0, bits)
    return tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFFFFFFFFFF)


@triton.jit
def _ord64_to_f64(o):
    """Invert ``_f64_to_ord64`` back to the exact IEEE-754 float64 bit pattern."""
    bits = tl.where(o >= 0, o, o ^ 0x7FFFFFFFFFFFFFFF)
    return bits.to(tl.float64, bitcast=True)


@triton.jit
def _best_first_combine_ord64(ord_a, meta_a, cum_a, ord_b, meta_b, cum_b):
    """Combine two best-first frontier lanes maximizing ordered score and tie-breaking by lowest metadata key."""
    take_a = (ord_a > ord_b) | ((ord_a == ord_b) & (meta_a < meta_b))
    return (
        tl.where(take_a, ord_a, ord_b),
        tl.where(take_a, meta_a, meta_b),
        tl.where(take_a, cum_a, cum_b),
    )


@triton.jit
def _lattice_tree_lazy_batched_kernel(
    SRank,
    SScore,
    RawScores,
    TokenRows,
    Roots,
    RootPositions,
    Budgets,
    MaxOddNodes,
    OutTokens,
    OutParents,
    OutDepths,
    OutPositions,
    OutLengths,
    OutReachProbs,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    NSLOT: tl.constexpr,
    MAX_BUDGET: tl.constexpr,
    VERIFY_BUDGET: tl.constexpr,
    FB: tl.constexpr,
    HAS_BUDGETS: tl.constexpr,
    HAS_MAX_ODD: tl.constexpr,
    MAX_DEPTH: tl.constexpr = 0,
):
    """Batched FP64 best-first tree builder using single-pass warp argmax and parallel reach-prob epilogue."""
    b = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, FB)

    root_tok = tl.load(Roots + b).to(tl.int64)
    root_pos = tl.load(RootPositions + b).to(tl.int64)
    if HAS_BUDGETS:
        budget = tl.minimum(
            tl.maximum(tl.load(Budgets + b).to(tl.int32), 1), MAX_BUDGET
        )
    else:
        budget = MAX_BUDGET
    if HAS_MAX_ODD:
        max_odd = tl.maximum(tl.load(MaxOddNodes + b).to(tl.int32), 0)
    else:
        max_odd = MAX_BUDGET

    sbase = b * ROWS * NSLOT * K
    tbase = b * ROWS * K
    obase = b * MAX_BUDGET

    r0 = tl.load(SRank + sbase + (NSLOT - 1) * K)
    s0 = tl.load(SScore + sbase + (NSLOT - 1) * K).to(tl.float64)
    neg_inf_ord = _f64_to_ord64(tl.full((), -float("inf"), dtype=tl.float64))
    s0_ord = _f64_to_ord64(s0)

    root = e == 0
    sc_ord = tl.where(root, s0_ord, neg_inf_ord)
    cum = tl.zeros((FB,), dtype=tl.float64)
    row = tl.zeros((FB,), dtype=tl.int32)
    slot = tl.where(root, NSLOT - 1, 0)
    ptr = tl.zeros((FB,), dtype=tl.int32)
    rk = tl.where(root, r0, 0)

    out_par = tl.full((FB,), -1, dtype=tl.int32)
    out_par_slot = tl.zeros((FB,), dtype=tl.int32)
    out_dep = tl.where(root, 0, -1)
    out_valid = root
    actual_len = tl.full((), 1, tl.int32)
    odd_count = ((root_pos & 1) == 1).to(tl.int32)
    stalled = tl.full((), False, dtype=tl.int1)

    USE_I64_META: tl.constexpr = (FB > 32) or (ROWS > 63)
    if MAX_BUDGET > 1:
        for node in tl.range(1, MAX_BUDGET, num_stages=1):
            in_budget = (node < budget) & (~stalled)
            if HAS_MAX_ODD:
                enforce_odd = node < VERIFY_BUDGET
                child_is_odd = ((root_pos + row.to(tl.int64) + 1) & 1) == 1
                cand_ord = tl.where(
                    enforce_odd & (odd_count >= max_odd) & child_is_odd,
                    neg_inf_ord,
                    sc_ord,
                )
            else:
                cand_ord = sc_ord

            if USE_I64_META:
                meta = (
                    (e.to(tl.int64) << 28)
                    | (rk.to(tl.int64) << 21)
                    | (row.to(tl.int64) << 14)
                    | (slot.to(tl.int64) << 7)
                    | ptr.to(tl.int64)
                )
            else:
                # Top bits (e, rk) strictly preserve lexicographic e * K + rk tie-breaking across distinct lanes.
                meta = (e << 26) | (rk << 20) | (row << 14) | (slot << 7) | ptr

            mx_ord, best_meta, c_w = tl.reduce(
                (cand_ord, meta, cum), axis=0, combine_fn=_best_first_combine_ord64
            )
            if USE_I64_META:
                w = ((best_meta >> 28) & 127).to(tl.int32)
                rank = ((best_meta >> 21) & 127).to(tl.int32)
                r_w = ((best_meta >> 14) & 127).to(tl.int32)
                s_w = ((best_meta >> 7) & 127).to(tl.int32)
                p_w = (best_meta & 127).to(tl.int32)
            else:
                w = (best_meta >> 26) & 31
                rank = (best_meta >> 20) & 63
                r_w = (best_meta >> 14) & 63
                s_w = (best_meta >> 7) & 127
                p_w = best_meta & 127

            depth = r_w + 1
            valid = in_budget & (mx_ord > neg_inf_ord)
            stalled = stalled | (in_budget & (~valid))
            mx = _ord64_to_f64(mx_ord)

            actual_len += valid.to(tl.int32)
            if HAS_MAX_ODD:
                odd_count += (valid & (((root_pos + depth.to(tl.int64)) & 1) == 1)).to(
                    tl.int32
                )

            nxt = p_w + 1
            has_n = nxt < K
            parent_base = sbase + (r_w * NSLOT + s_w) * K
            nr = tl.load(SRank + parent_base + nxt, mask=has_n, other=0)
            ns = tl.load(SScore + parent_base + nxt, mask=has_n, other=0.0)
            has_c = depth < ROWS
            child_base = sbase + (depth * NSLOT + rank) * K
            cr = tl.load(SRank + child_base, mask=has_c, other=0)
            cs = tl.load(SScore + child_base, mask=has_c, other=0.0)

            next_parent_ord = tl.where(
                valid & has_n, _f64_to_ord64(c_w + ns.to(tl.float64)), neg_inf_ord
            )
            next_child_ord = tl.where(
                valid & has_c, _f64_to_ord64(mx + cs.to(tl.float64)), neg_inf_ord
            )

            sel_valid = (e == w) & valid
            newe = e == node
            sc_ord = tl.where(sel_valid, next_parent_ord, sc_ord)
            rk = tl.where(sel_valid, nr, rk)
            ptr = tl.where(sel_valid, nxt, ptr)

            sc_ord = tl.where(newe, next_child_ord, sc_ord)
            cum = tl.where(newe, mx, cum)
            row = tl.where(newe, depth, row)
            slot = tl.where(newe, rank, slot)
            ptr = tl.where(newe, 0, ptr)
            rk = tl.where(newe, cr, rk)

            out_par = tl.where(newe, tl.where(valid, w, -1), out_par)
            out_par_slot = tl.where(newe, s_w, out_par_slot)
            out_dep = tl.where(newe, tl.where(valid, depth, -1), out_dep)
            out_valid = tl.where(newe, valid, out_valid)

    in_b = e < MAX_BUDGET
    is_child = in_b & out_valid & (e > 0)
    par_row = tl.maximum(out_dep - 1, 0)
    tok_child = tl.load(
        TokenRows + tbase + par_row * K + slot, mask=is_child, other=0
    ).to(tl.int64)
    tokens = tl.where(root, root_tok, tl.where(is_child, tok_child, 0))
    positions = tl.where(out_valid, root_pos + out_dep.to(tl.int64), -1)

    raw_edge = tl.load(
        RawScores + sbase + (par_row * NSLOT + out_par_slot) * K + slot,
        mask=is_child,
        other=-float("inf"),
    ).to(tl.float64)

    rc = tl.where(root, 0.0, -float("inf"))
    safe_par = tl.maximum(out_par, 0)
    EFF_DEPTH: tl.constexpr = (
        (ROWS if ROWS < (MAX_BUDGET - 1) else (MAX_BUDGET - 1))
        if MAX_DEPTH == 0
        else MAX_DEPTH
    )
    if EFF_DEPTH > 0:
        for d in tl.static_range(1, EFF_DEPTH + 1):
            par_rc = tl.gather(rc, safe_par, axis=0)
            rc = tl.where(is_child & (out_dep == d), par_rc + raw_edge, rc)

    reach_p = tl.where(
        root,
        1.0,
        tl.where(
            is_child, tl.minimum(tl.maximum(tl.exp(rc), 0.0), 1.0).to(tl.float32), 0.0
        ),
    )

    tl.store(OutTokens + obase + e, tokens, mask=in_b)
    tl.store(OutParents + obase + e, out_par, mask=in_b)
    tl.store(OutDepths + obase + e, out_dep, mask=in_b)
    tl.store(OutPositions + obase + e, positions, mask=in_b)
    tl.store(OutReachProbs + obase + e, reach_p, mask=in_b)
    tl.store(OutLengths + b, actual_len)


@triton.jit
def _tree_depth_survival_confidence_kernel(
    ReachProbs,
    Depths,
    Active,
    OutConfidence,
    NODES: tl.constexpr,
    NODE_BLOCK: tl.constexpr,
    MAX_DRAFTS: tl.constexpr,
    EPS: tl.constexpr,
    HAS_ACTIVE: tl.constexpr,
):
    """Compute exact depth-summed survival ratios c_d = clamp(S_d / max(S_{d-1}, eps), 0, 1) per row."""
    b = tl.program_id(0).to(tl.int64)
    act = (tl.load(Active + b) != 0) if HAS_ACTIVE else tl.full((), True, tl.int1)
    n = tl.arange(0, NODE_BLOCK)
    nm = n < NODES
    base = b * NODES
    raw_rp = tl.load(ReachProbs + base + n, mask=nm, other=0.0).to(tl.float32)
    finite_rp = tl.where(
        (raw_rp == raw_rp) & (raw_rp > 0.0), tl.minimum(raw_rp, 1.0), 0.0
    )
    dep = tl.load(Depths + base + n, mask=nm, other=-1).to(tl.int32)

    prev_s = tl.full((), 1.0, dtype=tl.float32)
    out_base = b * MAX_DRAFTS
    for d in tl.static_range(1, MAX_DRAFTS + 1):
        s_d = tl.sum(tl.where(nm & (dep == d), finite_rp, 0.0), axis=0)
        s_d = tl.minimum(tl.maximum(s_d, 0.0), prev_s)
        denom = tl.maximum(prev_s, EPS)
        ratio = tl.minimum(tl.maximum(s_d / denom, 0.0), 1.0)
        c_d = tl.where(act & (prev_s > EPS), ratio, 0.0)
        tl.store(OutConfidence + out_base + (d - 1), c_d)
        prev_s = s_d


def _rank_in_row(
    tokens: torch.Tensor, candidates: torch.Tensor, top_k: int
) -> torch.Tensor:
    """Rank of each token in ``candidates [B, D, K]``, or ``K`` when absent."""
    eq = tokens[..., None] == candidates[:, :, None, :]
    has = eq.any(dim=-1)
    first = eq.to(torch.int32).argmax(dim=-1).to(torch.int64)
    # Clamp guarantees [0, top_k] even on padded reduction lanes inside Inductor-fused gather kernels.
    return torch.where(has, first, top_k).clamp(0, top_k)


def _rms_norm_fp32(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


@dataclass(frozen=True)
class LiteTreeRootState:
    """Precomputed root-token LiteTree projections that depend only on ``roots``."""

    roots: torch.Tensor  # [B] int64 clamped to embedding vocabulary
    u_root: torch.Tensor  # [B, 1, R] fp32 layer-normed parent projection


@dataclass(frozen=True)
class LiteTreeHiddenState:
    """Precomputed hidden-state LiteTree projections that depend only on ``normed_hidden``."""

    depth: int
    g_mix: torch.Tensor  # [B, D, R] fp32: g[:D] + hp @ M^T
    gh_hp: torch.Tensor  # [B, D, R] fp32: gh[:D] * hp
    mlp_h_term: (
        torch.Tensor
    )  # [B, D, MLP_DIM] fp32: hm @ mlp0_h_w^T + pos_t[:D] + mlp0_bias


@dataclass(frozen=True)
class LiteTreeAuxPending:
    """Mutated auxiliary-stream scratch outputs and async-read inputs kept live until ``join_auxiliary``."""

    outputs: tuple[torch.Tensor, ...]
    read_inputs: tuple[torch.Tensor, ...]


def _launch_kernel_direct_or_wrapped(
    kernel, grid, *args, direct: bool = False, **kwargs
):
    if direct:
        kernel[grid](*args, **kwargs)
    else:
        torch.library.wrap_triton(kernel)[grid](*args, **kwargs)


def _litetree_embed_rmsnorm_launch_cfg(h_dim: int) -> tuple[int, int]:
    """Return ``(block_h, num_warps)`` selecting single-pass register-resident RMSNorm for ``h_dim <= 8192``."""
    if h_dim == 5120:
        return 1024, 4
    if h_dim <= 8192:
        block_h = max(16, triton.next_power_of_2(h_dim))
        return block_h, 4 if block_h <= 2048 else 8
    return 1024, 8


def _litetree_run_prepare_root_into(
    roots64: torch.Tensor,
    embed_weight: torch.Tensor,
    wu_proj_w: torch.Tensor,
    prior_w: torch.Tensor,
    emb_buf: torch.Tensor,
    proj_buf: torch.Tensor,
    u_root_out: torch.Tensor,
    *,
    bf16_projections: bool,
    markov_embed: torch.Tensor | None = None,
    mk_head_vals: torch.Tensor | None = None,
    mk_head_scale: torch.Tensor | None = None,
    mk_d0_out: torch.Tensor | None = None,
    mk_fp8: bool = False,
    direct: bool = False,
) -> None:
    """Populate ``u_root_out`` (plus optional ``mk_d0_out``) with zero allocations."""
    batch = int(roots64.shape[0])
    vocab = int(embed_weight.shape[0])
    h_dim = int(embed_weight.shape[1])
    rank = int(wu_proj_w.shape[0])
    block_h, emb_warps = _litetree_embed_rmsnorm_launch_cfg(h_dim)
    br = max(16, triton.next_power_of_2(rank))
    _launch_kernel_direct_or_wrapped(
        _litetree_embed_rmsnorm_prior_kernel,
        (batch,),
        embed_weight,
        roots64,
        prior_w,
        emb_buf,
        u_root_out,
        embed_weight.stride(0),
        VOCAB=vocab,
        H=h_dim,
        BLOCK_H=block_h,
        IS_EMBED=True,
        OUT_BF16=bf16_projections,
        COMPUTE_PRIOR=False,
        direct=direct,
        num_warps=emb_warps,
    )
    torch.mm(emb_buf, wu_proj_w.T, out=proj_buf)
    _launch_kernel_direct_or_wrapped(
        _litetree_layernorm_rows_kernel,
        (batch,),
        proj_buf,
        u_root_out,
        proj_buf.stride(0),
        rank,
        R=rank,
        BR=br,
        direct=direct,
        num_warps=4 if br >= 256 else 1,
    )
    if markov_embed is not None and mk_head_vals is not None and mk_d0_out is not None:
        local_v = int(mk_d0_out.shape[1])
        mk_vocab = int(markov_embed.shape[0])
        mk_rank = int(markov_embed.shape[1])
        tile = 128
        num_chunks = triton.cdiv(local_v, tile)
        mk_chunk = min(64, max(16, triton.next_power_of_2(mk_rank)))
        vals_arg = (
            mk_head_vals.view(torch.float8_e4m3fn)
            if (mk_fp8 and mk_head_vals.dtype == torch.uint8)
            else mk_head_vals
        )
        scale_arg = (
            mk_head_scale if (mk_fp8 and mk_head_scale is not None) else markov_embed
        )
        _launch_kernel_direct_or_wrapped(
            _vp_markov_precompute_d0_kernel,
            (batch, num_chunks),
            roots64,
            markov_embed,
            vals_arg,
            scale_arg,
            mk_d0_out,
            LOCAL_V=local_v,
            VOCAB=mk_vocab,
            TILE=tile,
            FP8=mk_fp8,
            RANK=mk_rank,
            MARKOV_CHUNK=mk_chunk,
            USE_FULLROW_64=(tile in (64, 128, 256) and mk_rank in (64, 128, 256)),
            direct=direct,
            num_warps=4,
        )


def _litetree_run_prepare_hidden_into(
    hidden: torch.Tensor,
    wh_proj_w: torch.Tensor,
    m_wm_w: torch.Tensor,
    g_w: torch.Tensor,
    gh_w: torch.Tensor,
    mlp0_h_w_t: torch.Tensor,
    mlp0_pos_t: torch.Tensor,
    mlp0_bias: torch.Tensor,
    h_norm_buf: torch.Tensor,
    hp_raw_buf: torch.Tensor,
    hp_buf: torch.Tensor,
    m_wm_buf: torch.Tensor,
    g_mix_out: torch.Tensor,
    gh_hp_out: torch.Tensor,
    mlp_h_term_out: torch.Tensor,
    *,
    bf16_projections: bool,
    direct: bool = False,
) -> None:
    """Populate ``g_mix_out``, ``gh_hp_out``, and ``mlp_h_term_out`` with zero allocations."""
    batch, depth, h_dim = (int(x) for x in hidden.shape)
    rows = batch * depth
    rank = int(wh_proj_w.shape[0])
    m_h = int(mlp0_h_w_t.shape[0])
    mlp_dim = int(mlp0_h_w_t.shape[1])
    block_h, emb_warps = _litetree_embed_rmsnorm_launch_cfg(h_dim)
    br = max(16, triton.next_power_of_2(rank))
    bm = max(16, triton.next_power_of_2(mlp_dim))

    hidden_2d = hidden.reshape(rows, h_dim)
    _launch_kernel_direct_or_wrapped(
        _litetree_embed_rmsnorm_prior_kernel,
        (rows,),
        hidden_2d,
        hidden_2d,
        mlp0_bias,
        h_norm_buf,
        mlp_h_term_out,
        hidden_2d.stride(0),
        VOCAB=1,
        H=h_dim,
        BLOCK_H=block_h,
        IS_EMBED=False,
        OUT_BF16=bf16_projections,
        COMPUTE_PRIOR=False,
        direct=direct,
        num_warps=emb_warps,
    )
    torch.mm(h_norm_buf, wh_proj_w.T, out=hp_raw_buf)
    _launch_kernel_direct_or_wrapped(
        _litetree_layernorm_rows_kernel,
        (rows,),
        hp_raw_buf,
        hp_buf,
        hp_raw_buf.stride(0),
        rank,
        R=rank,
        BR=br,
        direct=direct,
        num_warps=4 if br >= 256 else 1,
    )
    torch.mm(hp_buf, m_wm_w.T, out=m_wm_buf)
    _launch_kernel_direct_or_wrapped(
        _litetree_hidden_finalize_kernel,
        (rows,),
        hp_buf,
        m_wm_buf,
        g_w,
        gh_w,
        mlp0_h_w_t,
        mlp0_pos_t,
        mlp0_bias,
        g_mix_out,
        gh_hp_out,
        mlp_h_term_out,
        DEPTH=depth,
        R=rank,
        BR=br,
        M_H=m_h,
        MLP_DIM=mlp_dim,
        BM=bm,
        direct=direct,
        num_warps=4 if max(br, bm) >= 256 else 2,
    )


def _litetree_run_depth_wave_into(
    body_depth: int,
    epilogue_depth: int,
    total_depth: int,
    roots64: torch.Tensor,
    u_root: torch.Tensor,
    g_mix: torch.Tensor,
    gh_hp: torch.Tensor,
    mlp_h_term: torch.Tensor,
    lp: torch.Tensor,
    ids: torch.Tensor,
    embed_weight: torch.Tensor,
    wu_wv_proj: torch.Tensor,
    wv_proj: torch.Tensor,
    prior_w: torch.Tensor,
    mlp0_lp_w_t: torch.Tensor,
    mlp0_prev_lp_w_t: torch.Tensor,
    mlp0_none_t: torch.Tensor,
    mlp0_slot_t: torch.Tensor,
    mlp0_parent_lp_t: torch.Tensor,
    mlp0_rank_t: torch.Tensor,
    mlp2_w: torch.Tensor,
    mlp2_bias: torch.Tensor,
    slot_table: torch.Tensor,
    prev_bias: torch.Tensor,
    next_bias: torch.Tensor,
    log_a: torch.Tensor,
    none_bias: torch.Tensor,
    repeat_bias: torch.Tensor,
    mk_embed: torch.Tensor,
    mk_head_vals: torch.Tensor,
    mk_head_scale: torch.Tensor,
    mk_gate_logits: torch.Tensor,
    seeds: torch.Tensor,
    root_positions: torch.Tensor,
    temperatures: torch.Tensor,
    emb_buf: torch.Tensor,
    proj_uv_buf: torch.Tensor,
    proj_v_buf: torch.Tensor,
    u_buf: torch.Tensor,
    tok_prior_buf: torch.Tensor,
    bilinear_buf: torch.Tensor,
    markov_bias_buf: torch.Tensor,
    none0_buf: torch.Tensor,
    mlp_out_buf: torch.Tensor,
    out_scores: torch.Tensor,
    out_none: torch.Tensor,
    out_hedged: torch.Tensor,
    *,
    bf16_projections: bool,
    has_markov: bool,
    mk_fp8: bool,
    has_mk_gate_logits: bool,
    default_mk_gate: float,
    scale_r: float,
    fuse_hedge: bool,
    hedge_w: float,
    hedge_top_p: float,
    has_temperatures: bool,
    fixed_temp: float,
    direct: bool = False,
) -> None:
    """Compute depth ``body_depth`` LiteTree tensors and depth ``epilogue_depth`` log-softmax in 3 launches."""
    batch = int(ids.shape[0])
    k = int(ids.shape[2])
    slots = k + 1
    out_dim = k + 2
    vocab = int(embed_weight.shape[0])
    h_dim = int(embed_weight.shape[1])
    rank = int(wv_proj.shape[0])
    mlp_dim = int(mlp0_lp_w_t.shape[1])
    block_h, emb_warps = _litetree_embed_rmsnorm_launch_cfg(h_dim)
    bk = max(16, triton.next_power_of_2(k))
    bs = max(16, triton.next_power_of_2(slots))
    bo = max(16, triton.next_power_of_2(out_dim))
    br = max(16, triton.next_power_of_2(rank))
    bm = max(16, triton.next_power_of_2(mlp_dim))
    ot = 8 if out_dim >= 8 else max(1, triton.next_power_of_2(out_dim))
    split_r, chunk_r, split_m, chunk_m = _litetree_wave_splits(rank, mlp_dim, slots)
    block_r = min(64, max(16, triton.next_power_of_2(chunk_r)))
    tile_m = min(64, max(16, triton.next_power_of_2(chunk_m)))
    need_u = body_depth < (total_depth - 1)

    _launch_kernel_direct_or_wrapped(
        _litetree_embed_rmsnorm_prior_depth_kernel,
        (batch * k,),
        embed_weight,
        ids,
        prior_w,
        emb_buf,
        tok_prior_buf,
        embed_weight.stride(0),
        body_depth,
        TOTAL_DEPTH=total_depth,
        K=k,
        VOCAB=vocab,
        H=h_dim,
        BLOCK_H=block_h,
        OUT_BF16=bf16_projections,
        direct=direct,
        num_warps=emb_warps,
    )

    if need_u:
        torch.mm(emb_buf, wu_wv_proj.T, out=proj_uv_buf)
        v_src = proj_uv_buf[:, rank:]
        v_k_stride = int(proj_uv_buf.stride(0))
        v_batch_stride = k * v_k_stride
    else:
        torch.mm(emb_buf, wv_proj.T, out=proj_v_buf)
        v_src = proj_v_buf
        v_k_stride = rank
        v_batch_stride = k * rank

    if has_markov:
        mk_vocab = int(mk_embed.shape[0])
        mk_rank = int(mk_embed.shape[1])
        mk_block_r = min(64, max(16, triton.next_power_of_2(mk_rank)))
        vals_arg = (
            mk_head_vals.view(torch.float8_e4m3fn)
            if (mk_fp8 and mk_head_vals.dtype == torch.uint8)
            else mk_head_vals
        )
    else:
        mk_vocab = 1
        mk_rank = 16
        mk_block_r = 16
        vals_arg = mk_head_vals

    _launch_kernel_direct_or_wrapped(
        _litetree_post_proj_wave_kernel,
        (batch * slots, 5),
        roots64,
        u_root,
        u_buf,
        g_mix,
        gh_hp,
        proj_uv_buf,
        v_src,
        lp,
        ids,
        mlp_h_term,
        mlp0_lp_w_t,
        mlp0_prev_lp_w_t,
        mlp0_none_t,
        mlp0_slot_t,
        mlp0_parent_lp_t,
        mlp0_rank_t,
        mlp2_w,
        mlp2_bias,
        mk_embed,
        vals_arg,
        mk_head_scale,
        mk_gate_logits,
        slot_table,
        tok_prior_buf,
        prev_bias,
        next_bias,
        log_a,
        none_bias,
        repeat_bias,
        seeds,
        root_positions,
        temperatures,
        bilinear_buf,
        markov_bias_buf,
        mlp_out_buf,
        none0_buf,
        out_scores,
        out_none,
        out_hedged,
        u_buf.stride(0),
        u_buf.stride(1),
        proj_uv_buf.stride(0),
        v_batch_stride,
        v_k_stride,
        body_depth,
        epilogue_depth,
        TOTAL_DEPTH=total_depth,
        SLOTS=slots,
        K=k,
        BK=bk,
        R=rank,
        BR=br,
        BLOCK_R=block_r,
        SCALE_R=scale_r,
        MLP_DIM=mlp_dim,
        BM=bm,
        OUT_DIM=out_dim,
        OT=ot,
        MK_VOCAB=mk_vocab,
        MK_RANK=mk_rank,
        MK_BLOCK_R=mk_block_r,
        HAS_MARKOV=has_markov,
        FP8=mk_fp8,
        HAS_GATE_LOGITS=has_mk_gate_logits,
        DEFAULT_GATE=default_mk_gate,
        NEED_U=need_u,
        FUSE_HEDGE=fuse_hedge,
        HEDGE_W=float(hedge_w),
        HEDGE_TOP_P=float(hedge_top_p),
        HAS_TEMPERATURES=has_temperatures,
        FIXED_TEMP=float(fixed_temp),
        BS=bs,
        BO=bo,
        SPLIT_R=split_r,
        CHUNK_R=chunk_r,
        SPLIT_M=split_m,
        CHUNK_M=chunk_m,
        TILE_M=tile_m,
        direct=direct,
        num_warps=4,
    )


def _litetree_run_depth_epilogue_into(
    depth_idx: int,
    total_depth: int,
    roots64: torch.Tensor,
    lp: torch.Tensor,
    none0_buf: torch.Tensor,
    mlp_out_buf: torch.Tensor,
    slot_table: torch.Tensor,
    tok_prior_buf: torch.Tensor,
    prev_bias: torch.Tensor,
    next_bias: torch.Tensor,
    ids: torch.Tensor,
    bilinear_buf: torch.Tensor,
    markov_bias_buf: torch.Tensor,
    log_a: torch.Tensor,
    none_bias: torch.Tensor,
    repeat_bias: torch.Tensor,
    seeds: torch.Tensor,
    root_positions: torch.Tensor,
    temperatures: torch.Tensor,
    out_scores: torch.Tensor,
    out_none: torch.Tensor,
    out_hedged: torch.Tensor,
    *,
    has_markov: bool,
    fuse_hedge: bool,
    hedge_w: float,
    hedge_top_p: float,
    has_temperatures: bool,
    fixed_temp: float,
    split_r: int = 1,
    split_m: int = 1,
    direct: bool = False,
) -> None:
    """Finish LiteTree log-softmax (and optional fused Gumbel Hedge) for depth ``depth_idx``."""
    batch = int(ids.shape[0])
    k = int(ids.shape[2])
    slots = k + 1
    bk = max(16, triton.next_power_of_2(k))
    _launch_kernel_direct_or_wrapped(
        _litetree_epilogue_logsoftmax_kernel,
        (batch * slots,),
        roots64,
        lp,
        none0_buf,
        mlp_out_buf,
        slot_table,
        tok_prior_buf,
        prev_bias,
        next_bias,
        ids,
        bilinear_buf,
        markov_bias_buf,
        log_a,
        none_bias,
        repeat_bias,
        seeds,
        root_positions,
        temperatures,
        out_scores,
        out_none,
        out_hedged,
        depth_idx,
        TOTAL_DEPTH=total_depth,
        SLOTS=slots,
        K=k,
        BK=bk,
        HAS_MARKOV=has_markov,
        SINGLE_DEPTH=True,
        FUSE_HEDGE=fuse_hedge,
        HEDGE_W=float(hedge_w),
        HEDGE_TOP_P=float(hedge_top_p),
        HAS_TEMPERATURES=has_temperatures,
        FIXED_TEMP=float(fixed_temp),
        SPLIT_R=split_r,
        SPLIT_M=split_m,
        direct=direct,
        num_warps=1,
    )


@triton.jit
def _litetree_embed_rmsnorm_prior_depth_kernel(
    Embed,
    Ids,
    PriorW,
    OutEmb,
    OutPrior,
    embed_stride,
    depth_idx,
    TOTAL_DEPTH: tl.constexpr,
    K: tl.constexpr,
    VOCAB: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    """Single-pass embedding gather, FP32 RMSNorm, and token prior dot for one depth's [B, K] candidates."""
    row = tl.program_id(0).to(tl.int64)
    b = row // K
    c = row % K
    d = (b * 0 + depth_idx).to(tl.int64)
    bj = b * TOTAL_DEPTH + d
    tok = tl.minimum(tl.maximum(tl.load(Ids + bj * K + c).to(tl.int64), 0), VOCAB - 1)
    src_ptr = Embed + tok * embed_stride
    out_ptr = OutEmb + row * H

    if H == 5120:
        h = tl.arange(0, 1024)
        x0 = tl.load(src_ptr + h).to(tl.float32)
        x1 = tl.load(src_ptr + 1024 + h).to(tl.float32)
        x2 = tl.load(src_ptr + 2048 + h).to(tl.float32)
        x3 = tl.load(src_ptr + 3072 + h).to(tl.float32)
        x4 = tl.load(src_ptr + 4096 + h).to(tl.float32)

        w0 = tl.load(PriorW + h).to(tl.float32)
        w1 = tl.load(PriorW + 1024 + h).to(tl.float32)
        w2 = tl.load(PriorW + 2048 + h).to(tl.float32)
        w3 = tl.load(PriorW + 3072 + h).to(tl.float32)
        w4 = tl.load(PriorW + 4096 + h).to(tl.float32)

        sum_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4, axis=0)
        raw_prior = tl.sum(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + x4 * w4, axis=0)
        inv_rms = tl.rsqrt(sum_sq * (1.0 / H) + 1e-5)

        if OUT_BF16:
            tl.store(out_ptr + h, (x0 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 1024 + h, (x1 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 2048 + h, (x2 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 3072 + h, (x3 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 4096 + h, (x4 * inv_rms).to(tl.bfloat16))
        else:
            tl.store(out_ptr + h, x0 * inv_rms)
            tl.store(out_ptr + 1024 + h, x1 * inv_rms)
            tl.store(out_ptr + 2048 + h, x2 * inv_rms)
            tl.store(out_ptr + 3072 + h, x3 * inv_rms)
            tl.store(out_ptr + 4096 + h, x4 * inv_rms)
        tl.store(OutPrior + bj * K + c, raw_prior * inv_rms)
    elif BLOCK_H >= H:
        h = tl.arange(0, BLOCK_H)
        hm = h < H
        x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
        wp = tl.load(PriorW + h, mask=hm, other=0.0).to(tl.float32)
        sum_sq = tl.sum(x * x, axis=0)
        raw_prior = tl.sum(x * wp, axis=0)
        inv_rms = tl.rsqrt(sum_sq * (1.0 / H) + 1e-5)
        xn = x * inv_rms
        if OUT_BF16:
            tl.store(out_ptr + h, xn.to(tl.bfloat16), mask=hm)
        else:
            tl.store(out_ptr + h, xn, mask=hm)
        tl.store(OutPrior + bj * K + c, raw_prior * inv_rms)
    else:
        sq_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
            sq_vec += x * x
        inv_rms = tl.rsqrt(tl.sum(sq_vec, axis=0) * (1.0 / H) + 1e-5)

        prior_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
            xn = x * inv_rms
            if OUT_BF16:
                tl.store(out_ptr + h, xn.to(tl.bfloat16), mask=hm)
            else:
                tl.store(out_ptr + h, xn, mask=hm)
            wp = tl.load(PriorW + h, mask=hm, other=0.0).to(tl.float32)
            prior_vec += xn * wp
        tl.store(OutPrior + bj * K + c, tl.sum(prior_vec, axis=0))


def _gather_markov_head_rows(markov_head, indices: torch.Tensor) -> torch.Tensor:
    """Gather FP32 Markov head rows from dense tensors or row-scaled E4M3 weights."""
    if isinstance(markov_head, torch.Tensor):
        return F.embedding(indices, markov_head).float()
    if hasattr(markov_head, "values") and hasattr(markov_head, "scale"):
        vals = F.embedding(indices, markov_head.values).float()
        scales = F.embedding(indices, markov_head.scale.unsqueeze(-1)).float()
        return vals * scales
    raise TypeError(
        f"Unsupported markov_head type for row gather: {type(markov_head).__name__}"
    )


def _check_litetree_disjoint(
    inputs,
    outputs,
    *,
    op_name: str,
    check_storage: bool = True,
) -> None:
    """Enforce PyTorch custom_op functionalization disjointness for mutated operands.

    Rejects any mutated output that aliases another mutated output or any read-only input
    by object identity or overlapping storage byte span (safe under FakeTensorMode).
    """
    seen_ids: dict[int, str] = {}
    seen_spans: dict[object, list[tuple[object, object, str]]] = {}
    for role, group in (("input", inputs), ("output", outputs)):
        for tensor in group:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{op_name} {role} must be a tensor")
            obj_key = id(tensor)
            if obj_key in seen_ids and "output" in (seen_ids[obj_key], role):
                raise ValueError(
                    f"{op_name} mutated output may not alias another operand"
                )
            seen_ids[obj_key] = role
            if not check_storage:
                continue
            span = _tensor_byte_span(tensor)
            if span is None:
                continue
            space_key, lo, hi = span
            bucket = seen_spans.setdefault(space_key, [])
            for prev_lo, prev_hi, prev_role in bucket:
                if "output" in (prev_role, role) and _spans_may_overlap(
                    lo, hi, prev_lo, prev_hi
                ):
                    raise ValueError(
                        f"{op_name} mutated output may not alias or overlap storage with another operand"
                    )
            bucket.append((lo, hi, role))


@torch.library.custom_op(
    "flare::litetree_fork_root",
    mutates_args=("emb_buf", "proj_buf", "u_root", "mk_d0_out"),
)
def _litetree_fork_root(
    roots64: torch.Tensor,
    embed_weight: torch.Tensor,
    wu_proj_w: torch.Tensor,
    prior_w: torch.Tensor,
    mk_embed: torch.Tensor,
    mk_head_vals: torch.Tensor,
    mk_head_scale: torch.Tensor,
    emb_buf: torch.Tensor,
    proj_buf: torch.Tensor,
    u_root: torch.Tensor,
    mk_d0_out: torch.Tensor,
    bf16_projections: bool,
    compute_mk_d0: bool,
    mk_fp8: bool,
    stream_handle: int,
) -> None:
    _check_litetree_disjoint(
        (
            roots64,
            embed_weight,
            wu_proj_w,
            prior_w,
            mk_embed,
            mk_head_vals,
            mk_head_scale,
        ),
        (emb_buf, proj_buf, u_root, mk_d0_out),
        op_name="flare::litetree_fork_root",
        check_storage=not torch.compiler.is_compiling(),
    )
    main = torch.cuda.current_stream(roots64.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=roots64.device)
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        _litetree_run_prepare_root_into(
            roots64,
            embed_weight,
            wu_proj_w,
            prior_w,
            emb_buf,
            proj_buf,
            u_root,
            bf16_projections=bf16_projections,
            markov_embed=mk_embed if compute_mk_d0 else None,
            mk_head_vals=mk_head_vals if compute_mk_d0 else None,
            mk_head_scale=mk_head_scale if (compute_mk_d0 and mk_fp8) else None,
            mk_d0_out=mk_d0_out if compute_mk_d0 else None,
            mk_fp8=mk_fp8,
            direct=True,
        )


@_litetree_fork_root.register_fake
def _fake_litetree_fork_root(
    roots64,
    embed_weight,
    wu_proj_w,
    prior_w,
    mk_embed,
    mk_head_vals,
    mk_head_scale,
    emb_buf,
    proj_buf,
    u_root,
    mk_d0_out,
    bf16_projections,
    compute_mk_d0,
    mk_fp8,
    stream_handle,
):
    _check_litetree_disjoint(
        (
            roots64,
            embed_weight,
            wu_proj_w,
            prior_w,
            mk_embed,
            mk_head_vals,
            mk_head_scale,
        ),
        (emb_buf, proj_buf, u_root, mk_d0_out),
        op_name="flare::litetree_fork_root",
        check_storage=True,
    )


@torch.library.custom_op(
    "flare::litetree_fork_hidden",
    mutates_args=(
        "h_norm_buf",
        "hp_raw_buf",
        "hp_buf",
        "m_wm_buf",
        "g_mix",
        "gh_hp",
        "mlp_h_term",
    ),
)
def _litetree_fork_hidden(
    hidden: torch.Tensor,
    wh_proj_w: torch.Tensor,
    m_wm_w: torch.Tensor,
    g_w: torch.Tensor,
    gh_w: torch.Tensor,
    mlp0_h_w_t: torch.Tensor,
    mlp0_pos_t: torch.Tensor,
    mlp0_bias: torch.Tensor,
    h_norm_buf: torch.Tensor,
    hp_raw_buf: torch.Tensor,
    hp_buf: torch.Tensor,
    m_wm_buf: torch.Tensor,
    g_mix: torch.Tensor,
    gh_hp: torch.Tensor,
    mlp_h_term: torch.Tensor,
    bf16_projections: bool,
    stream_handle: int,
) -> None:
    _check_litetree_disjoint(
        (hidden, wh_proj_w, m_wm_w, g_w, gh_w, mlp0_h_w_t, mlp0_pos_t, mlp0_bias),
        (h_norm_buf, hp_raw_buf, hp_buf, m_wm_buf, g_mix, gh_hp, mlp_h_term),
        op_name="flare::litetree_fork_hidden",
        check_storage=not torch.compiler.is_compiling(),
    )
    main = torch.cuda.current_stream(hidden.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=hidden.device)
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        _litetree_run_prepare_hidden_into(
            hidden,
            wh_proj_w,
            m_wm_w,
            g_w,
            gh_w,
            mlp0_h_w_t,
            mlp0_pos_t,
            mlp0_bias,
            h_norm_buf,
            hp_raw_buf,
            hp_buf,
            m_wm_buf,
            g_mix,
            gh_hp,
            mlp_h_term,
            bf16_projections=bf16_projections,
            direct=True,
        )


@_litetree_fork_hidden.register_fake
def _fake_litetree_fork_hidden(
    hidden,
    wh_proj_w,
    m_wm_w,
    g_w,
    gh_w,
    mlp0_h_w_t,
    mlp0_pos_t,
    mlp0_bias,
    h_norm_buf,
    hp_raw_buf,
    hp_buf,
    m_wm_buf,
    g_mix,
    gh_hp,
    mlp_h_term,
    bf16_projections,
    stream_handle,
):
    _check_litetree_disjoint(
        (hidden, wh_proj_w, m_wm_w, g_w, gh_w, mlp0_h_w_t, mlp0_pos_t, mlp0_bias),
        (h_norm_buf, hp_raw_buf, hp_buf, m_wm_buf, g_mix, gh_hp, mlp_h_term),
        op_name="flare::litetree_fork_hidden",
        check_storage=True,
    )


@torch.library.custom_op(
    "flare::litetree_pipelined_depth_step",
    mutates_args=(
        "emb_buf",
        "proj_uv_buf",
        "proj_v_buf",
        "u_buf",
        "tok_prior_buf",
        "bilinear_buf",
        "markov_bias_buf",
        "none0_buf",
        "mlp_out_buf",
        "out_scores",
        "out_none",
        "out_hedged",
    ),
)
def _litetree_pipelined_depth_step(
    body_depth: int,
    epilogue_depth: int,
    final_epilogue: bool,
    total_depth: int,
    roots64: torch.Tensor,
    u_root: torch.Tensor,
    g_mix: torch.Tensor,
    gh_hp: torch.Tensor,
    mlp_h_term: torch.Tensor,
    lp: torch.Tensor,
    ids: torch.Tensor,
    embed_weight: torch.Tensor,
    wu_wv_proj: torch.Tensor,
    wv_proj: torch.Tensor,
    prior_w: torch.Tensor,
    mlp0_lp_w_t: torch.Tensor,
    mlp0_prev_lp_w_t: torch.Tensor,
    mlp0_none_t: torch.Tensor,
    mlp0_slot_t: torch.Tensor,
    mlp0_parent_lp_t: torch.Tensor,
    mlp0_rank_t: torch.Tensor,
    mlp2_w: torch.Tensor,
    mlp2_bias: torch.Tensor,
    slot_table: torch.Tensor,
    prev_bias: torch.Tensor,
    next_bias: torch.Tensor,
    log_a: torch.Tensor,
    none_bias: torch.Tensor,
    repeat_bias: torch.Tensor,
    mk_embed: torch.Tensor,
    mk_head_vals: torch.Tensor,
    mk_head_scale: torch.Tensor,
    mk_gate_logits: torch.Tensor,
    seeds: torch.Tensor,
    root_positions: torch.Tensor,
    temperatures: torch.Tensor,
    emb_buf: torch.Tensor,
    proj_uv_buf: torch.Tensor,
    proj_v_buf: torch.Tensor,
    u_buf: torch.Tensor,
    tok_prior_buf: torch.Tensor,
    bilinear_buf: torch.Tensor,
    markov_bias_buf: torch.Tensor,
    none0_buf: torch.Tensor,
    mlp_out_buf: torch.Tensor,
    out_scores: torch.Tensor,
    out_none: torch.Tensor,
    out_hedged: torch.Tensor,
    bf16_projections: bool,
    has_markov: bool,
    mk_fp8: bool,
    has_mk_gate_logits: bool,
    default_mk_gate: float,
    scale_r: float,
    fuse_hedge: bool,
    hedge_w: float,
    hedge_top_p: float,
    has_temperatures: bool,
    fixed_temp: float,
    stream_handle: int,
) -> None:
    _check_litetree_disjoint(
        (
            roots64,
            u_root,
            g_mix,
            gh_hp,
            mlp_h_term,
            lp,
            ids,
            embed_weight,
            wu_wv_proj,
            wv_proj,
            prior_w,
            mlp0_lp_w_t,
            mlp0_prev_lp_w_t,
            mlp0_none_t,
            mlp0_slot_t,
            mlp0_parent_lp_t,
            mlp0_rank_t,
            mlp2_w,
            mlp2_bias,
            slot_table,
            prev_bias,
            next_bias,
            log_a,
            none_bias,
            repeat_bias,
            mk_embed,
            mk_head_vals,
            mk_head_scale,
            mk_gate_logits,
            seeds,
            root_positions,
            temperatures,
        ),
        (
            emb_buf,
            proj_uv_buf,
            proj_v_buf,
            u_buf,
            tok_prior_buf,
            bilinear_buf,
            markov_bias_buf,
            none0_buf,
            mlp_out_buf,
            out_scores,
            out_none,
            out_hedged,
        ),
        op_name="flare::litetree_pipelined_depth_step",
        check_storage=not torch.compiler.is_compiling(),
    )
    main = torch.cuda.current_stream(ids.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=ids.device)
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        if body_depth >= 0:
            _litetree_run_depth_wave_into(
                body_depth,
                epilogue_depth,
                total_depth,
                roots64,
                u_root,
                g_mix,
                gh_hp,
                mlp_h_term,
                lp,
                ids,
                embed_weight,
                wu_wv_proj,
                wv_proj,
                prior_w,
                mlp0_lp_w_t,
                mlp0_prev_lp_w_t,
                mlp0_none_t,
                mlp0_slot_t,
                mlp0_parent_lp_t,
                mlp0_rank_t,
                mlp2_w,
                mlp2_bias,
                slot_table,
                prev_bias,
                next_bias,
                log_a,
                none_bias,
                repeat_bias,
                mk_embed,
                mk_head_vals,
                mk_head_scale,
                mk_gate_logits,
                seeds,
                root_positions,
                temperatures,
                emb_buf,
                proj_uv_buf,
                proj_v_buf,
                u_buf,
                tok_prior_buf,
                bilinear_buf,
                markov_bias_buf,
                none0_buf,
                mlp_out_buf,
                out_scores,
                out_none,
                out_hedged,
                bf16_projections=bf16_projections,
                has_markov=has_markov,
                mk_fp8=mk_fp8,
                has_mk_gate_logits=has_mk_gate_logits,
                default_mk_gate=default_mk_gate,
                scale_r=scale_r,
                fuse_hedge=fuse_hedge,
                hedge_w=hedge_w,
                hedge_top_p=hedge_top_p,
                has_temperatures=has_temperatures,
                fixed_temp=fixed_temp,
                direct=True,
            )
        elif epilogue_depth >= 0:
            split_r, _, split_m, _ = _litetree_wave_splits(
                int(wv_proj.shape[0]), int(mlp0_lp_w_t.shape[1]), int(ids.shape[2]) + 1
            )
            _litetree_run_depth_epilogue_into(
                epilogue_depth,
                total_depth,
                roots64,
                lp,
                none0_buf,
                mlp_out_buf,
                slot_table,
                tok_prior_buf,
                prev_bias,
                next_bias,
                ids,
                bilinear_buf,
                markov_bias_buf,
                log_a,
                none_bias,
                repeat_bias,
                seeds,
                root_positions,
                temperatures,
                out_scores,
                out_none,
                out_hedged,
                has_markov=has_markov,
                fuse_hedge=fuse_hedge,
                hedge_w=hedge_w,
                hedge_top_p=hedge_top_p,
                has_temperatures=has_temperatures,
                fixed_temp=fixed_temp,
                split_r=split_r,
                split_m=split_m,
                direct=True,
            )
        if final_epilogue and body_depth >= 0:
            split_r, _, split_m, _ = _litetree_wave_splits(
                int(wv_proj.shape[0]), int(mlp0_lp_w_t.shape[1]), int(ids.shape[2]) + 1
            )
            _litetree_run_depth_epilogue_into(
                body_depth,
                total_depth,
                roots64,
                lp,
                none0_buf,
                mlp_out_buf,
                slot_table,
                tok_prior_buf,
                prev_bias,
                next_bias,
                ids,
                bilinear_buf,
                markov_bias_buf,
                log_a,
                none_bias,
                repeat_bias,
                seeds,
                root_positions,
                temperatures,
                out_scores,
                out_none,
                out_hedged,
                has_markov=has_markov,
                fuse_hedge=fuse_hedge,
                hedge_w=hedge_w,
                hedge_top_p=hedge_top_p,
                has_temperatures=has_temperatures,
                fixed_temp=fixed_temp,
                split_r=split_r,
                split_m=split_m,
                direct=True,
            )


@_litetree_pipelined_depth_step.register_fake
def _fake_litetree_pipelined_depth_step(
    body_depth,
    epilogue_depth,
    final_epilogue,
    total_depth,
    roots64,
    u_root,
    g_mix,
    gh_hp,
    mlp_h_term,
    lp,
    ids,
    embed_weight,
    wu_wv_proj,
    wv_proj,
    prior_w,
    mlp0_lp_w_t,
    mlp0_prev_lp_w_t,
    mlp0_none_t,
    mlp0_slot_t,
    mlp0_parent_lp_t,
    mlp0_rank_t,
    mlp2_w,
    mlp2_bias,
    slot_table,
    prev_bias,
    next_bias,
    log_a,
    none_bias,
    repeat_bias,
    mk_embed,
    mk_head_vals,
    mk_head_scale,
    mk_gate_logits,
    seeds,
    root_positions,
    temperatures,
    emb_buf,
    proj_uv_buf,
    proj_v_buf,
    u_buf,
    tok_prior_buf,
    bilinear_buf,
    markov_bias_buf,
    none0_buf,
    mlp_out_buf,
    out_scores,
    out_none,
    out_hedged,
    bf16_projections,
    has_markov,
    mk_fp8,
    has_mk_gate_logits,
    default_mk_gate,
    scale_r,
    fuse_hedge,
    hedge_w,
    hedge_top_p,
    has_temperatures,
    fixed_temp,
    stream_handle,
):
    _check_litetree_disjoint(
        (
            roots64,
            u_root,
            g_mix,
            gh_hp,
            mlp_h_term,
            lp,
            ids,
            embed_weight,
            wu_wv_proj,
            wv_proj,
            prior_w,
            mlp0_lp_w_t,
            mlp0_prev_lp_w_t,
            mlp0_none_t,
            mlp0_slot_t,
            mlp0_parent_lp_t,
            mlp0_rank_t,
            mlp2_w,
            mlp2_bias,
            slot_table,
            prev_bias,
            next_bias,
            log_a,
            none_bias,
            repeat_bias,
            mk_embed,
            mk_head_vals,
            mk_head_scale,
            mk_gate_logits,
            seeds,
            root_positions,
            temperatures,
        ),
        (
            emb_buf,
            proj_uv_buf,
            proj_v_buf,
            u_buf,
            tok_prior_buf,
            bilinear_buf,
            markov_bias_buf,
            none0_buf,
            mlp_out_buf,
            out_scores,
            out_none,
            out_hedged,
        ),
        op_name="flare::litetree_pipelined_depth_step",
        check_storage=True,
    )


@torch.library.custom_op("flare::litetree_join_stream", mutates_args=("outputs",))
def _litetree_join_stream(
    outputs: list[torch.Tensor], dependencies: list[torch.Tensor], stream_handle: int
) -> None:
    if not outputs:
        raise ValueError(
            "flare::litetree_join_stream requires at least one output tensor"
        )
    _check_litetree_disjoint(
        dependencies,
        outputs,
        op_name="flare::litetree_join_stream",
        check_storage=not torch.compiler.is_compiling(),
    )
    dev = outputs[0].device
    torch.cuda.current_stream(dev).wait_stream(
        torch.cuda.ExternalStream(stream_handle, device=dev)
    )


@_litetree_join_stream.register_fake
def _fake_litetree_join_stream(outputs, dependencies, stream_handle):
    if not outputs:
        raise ValueError(
            "flare::litetree_join_stream requires at least one output tensor"
        )
    _check_litetree_disjoint(
        dependencies,
        outputs,
        op_name="flare::litetree_join_stream",
        check_storage=True,
    )


class PreparedLiteTreeScorer:
    """CUDA-graph-safe LiteTree transition scorer with optional DSpark Markov fusion."""

    def __init__(
        self,
        weights: LiteTreeWeights,
        embed_weight: torch.Tensor,
        *,
        markov_embed: torch.Tensor | None = None,
        markov_head=None,
        markov_gate_logits: torch.Tensor | None = None,
        default_markov_gate: float = 1.0,
        bf16_projections: bool = False,
    ):
        self.weights = weights
        self.config = weights.config
        self.head = weights.head
        self.embed_weight = embed_weight
        self.top_k = self.config.top_k
        self.depth = self.config.depth
        self.rank = self.config.rank
        self.mask_token_id = self.config.mask_token_id
        self.markov_fusion = weights.markov_fusion
        self._default_markov_gate = float(default_markov_gate)
        if self.markov_fusion is not None:
            self.markov_embed = self.markov_fusion.markov_embed
            self.markov_head = self.markov_fusion.markov_head
            self.markov_gate_logits = self.markov_fusion.gate_logits
        elif markov_embed is not None and markov_head is not None:
            mk_vocab = int(markov_embed.shape[0])
            head_vocab = _markov_head_vocab_size(markov_head)
            if head_vocab != mk_vocab:
                raise ValueError(
                    f"PreparedLiteTreeScorer requires full-vocab markov_head matching markov_embed "
                    f"({mk_vocab} rows), got {head_vocab} rows"
                )
            self.markov_embed = markov_embed
            self.markov_head = markov_head
            self.markov_gate_logits = markov_gate_logits
        else:
            self.markov_embed = self.markov_head = self.markov_gate_logits = None

        # Pre-split mlp.0.weight statically (zero dynamic slicing during Dynamo/graph capture).
        k, d, slots, m_h = (
            self.top_k,
            self.depth,
            self.top_k + 1,
            self.config.hidden_features,
        )
        w0 = self.head["mlp.0.weight"]
        splits = (k, k, 1, d, slots, 1, slots, m_h)
        lp_w, prev_lp_w, none_w, pos_w, slot_w, parent_lp_w, rank_w, h_w = w0.split(
            splits, dim=1
        )
        self._mlp0_lp_w = persistent_copy(lp_w.contiguous())
        self._mlp0_prev_lp_w = persistent_copy(prev_lp_w.contiguous())
        self._mlp0_lp_w_t = persistent_copy(lp_w.T.contiguous())
        self._mlp0_prev_lp_w_t = persistent_copy(prev_lp_w.T.contiguous())
        self._mlp0_none_t = persistent_copy(none_w.T.contiguous())
        self._mlp0_pos_t = persistent_copy(pos_w.T.contiguous())
        self._mlp0_slot_t = persistent_copy(slot_w.T.contiguous())
        self._mlp0_parent_lp_t = persistent_copy(parent_lp_w.T.contiguous())
        self._mlp0_rank_t = persistent_copy(rank_w.T.contiguous())
        self._mlp0_h_w = persistent_copy(h_w.contiguous())
        self._mlp0_h_w_t = persistent_copy(h_w.T.contiguous())
        self._mlp2_w = persistent_copy(self.head["mlp.2.weight"].contiguous())
        self._mlp2_w_t = persistent_copy(self.head["mlp.2.weight"].T.contiguous())
        self._m_wm = persistent_copy(
            torch.cat(
                (self.head["M.weight"], self.head["Wm.weight"]), dim=0
            ).contiguous()
        )
        self._prior_w = persistent_copy(self.head["w.weight"].reshape(-1).contiguous())
        next_b, prev_b = self.head["q.weight"][0].split(slots)
        self._next_bias = persistent_copy(next_b.contiguous())
        self._prev_bias = persistent_copy(prev_b.contiguous())
        self._wu_wv = persistent_copy(
            torch.cat(
                (self.head["Wu.weight"], self.head["Wv.weight"]), dim=0
            ).contiguous()
        )
        self._bf16_projections = bool(bf16_projections)
        self._wu_wv_bf16 = (
            persistent_copy(self._wu_wv.to(torch.bfloat16).contiguous())
            if self._bf16_projections
            else None
        )
        self._wu_bf16 = (
            persistent_copy(self.head["Wu.weight"].to(torch.bfloat16).contiguous())
            if self._bf16_projections
            else None
        )
        self._wv_bf16 = (
            persistent_copy(self.head["Wv.weight"].to(torch.bfloat16).contiguous())
            if self._bf16_projections
            else None
        )
        self._wh_bf16 = (
            persistent_copy(self.head["Wh.weight"].to(torch.bfloat16).contiguous())
            if self._bf16_projections
            else None
        )
        self._scale_r = 1.0 / math.sqrt(float(self.rank))
        self._has_markov = bool(
            self.markov_embed is not None and self.markov_head is not None
        )
        self._mk_fp8 = bool(
            self._has_markov
            and hasattr(self.markov_head, "values")
            and hasattr(self.markov_head, "scale")
        )
        self._mk_head_vals_u8 = (
            self.markov_head.values.view(torch.uint8)
            if self._mk_fp8
            else (self.markov_head if self._has_markov else None)
        )
        self._mk_head_scale = self.markov_head.scale if self._mk_fp8 else None
        for t in (
            self._mlp0_lp_w,
            self._mlp0_prev_lp_w,
            self._mlp0_lp_w_t,
            self._mlp0_prev_lp_w_t,
            self._mlp0_none_t,
            self._mlp0_pos_t,
            self._mlp0_slot_t,
            self._mlp0_parent_lp_t,
            self._mlp0_rank_t,
            self._mlp0_h_w,
            self._mlp0_h_w_t,
            self._mlp2_w,
            self._mlp2_w_t,
            self._m_wm,
            self._prior_w,
            self._next_bias,
            self._prev_bias,
            self._wu_wv,
            *(
                (self._wu_wv_bf16, self._wu_bf16, self._wv_bf16, self._wh_bf16)
                if self._bf16_projections
                else ()
            ),
        ):
            record_numeric_tensor(t)

    def _validate_roots(
        self, roots: torch.Tensor, *, expected_batch: int | None = None
    ) -> int:
        if roots.ndim != 1 or int(roots.shape[0]) < 1:
            raise ValueError(
                f"roots must be a non-empty 1D tensor [batch], got {tuple(roots.shape)}"
            )
        batch = int(roots.shape[0])
        if expected_batch is not None and batch != expected_batch:
            raise ValueError(
                f"Expected roots shape ({expected_batch},), got {tuple(roots.shape)}"
            )
        return batch

    def _validate_hidden(
        self,
        hidden: torch.Tensor,
        *,
        expected_batch: int | None = None,
        expected_depth: int | None = None,
    ) -> tuple[int, int, int]:
        if hidden.ndim != 3:
            raise ValueError(
                f"hidden must have shape [batch, depth, {self.config.hidden_dim}], "
                f"got {tuple(hidden.shape)}"
            )
        batch, depth, h_dim = (int(x) for x in hidden.shape)
        if batch < 1:
            raise ValueError(f"Expected hidden batch >= 1, got {batch}")
        if depth < 1 or depth > self.depth:
            raise ValueError(f"Expected hidden depth in [1, {self.depth}], got {depth}")
        if h_dim != self.config.hidden_dim:
            raise ValueError(
                f"Expected hidden dim == {self.config.hidden_dim}, got {h_dim}"
            )
        if expected_batch is not None and batch != expected_batch:
            raise ValueError(f"Expected hidden batch == {expected_batch}, got {batch}")
        if expected_depth is not None and depth != expected_depth:
            raise ValueError(
                f"Expected hidden depth == {expected_depth} matching shortlist depth, "
                f"got {depth}"
            )
        return batch, depth, h_dim

    def _validate_shortlist_inputs(
        self, ids: torch.Tensor, log_p: torch.Tensor
    ) -> tuple[int, int, int]:
        if ids.ndim != 3:
            raise ValueError(
                f"ids must have shape [batch, depth, {self.top_k}], got {tuple(ids.shape)}"
            )
        batch, depth, k = (int(x) for x in ids.shape)
        if batch < 1 or k != self.top_k or depth < 1 or depth > self.depth:
            raise ValueError(
                f"Expected batch >= 1, 1 <= depth <= {self.depth}, and K == {self.top_k}, "
                f"got batch={batch}, depth={depth}, K={k}"
            )
        if tuple(int(x) for x in log_p.shape) != (batch, depth, k):
            raise ValueError(
                f"Expected log_p shape {(batch, depth, k)} matching ids, "
                f"got {tuple(log_p.shape)}"
            )
        return batch, depth, k

    def _validate_root_state(self, *, batch: int, r_state: LiteTreeRootState) -> None:
        expected_roots = (batch,)
        expected_u_root = (batch, 1, self.rank)
        if tuple(int(x) for x in r_state.roots.shape) != expected_roots:
            raise ValueError(
                f"Expected LiteTreeRootState.roots shape {expected_roots}, "
                f"got {tuple(r_state.roots.shape)}"
            )
        if not r_state.roots.is_contiguous():
            raise ValueError("LiteTreeRootState.roots must be contiguous")
        if tuple(int(x) for x in r_state.u_root.shape) != expected_u_root:
            raise ValueError(
                f"Expected LiteTreeRootState.u_root shape {expected_u_root}, "
                f"got {tuple(r_state.u_root.shape)}"
            )
        if not r_state.u_root.is_contiguous():
            raise ValueError("LiteTreeRootState.u_root must be contiguous")

    def _validate_hidden_state(
        self, *, batch: int, depth: int, h_state: LiteTreeHiddenState
    ) -> None:
        if h_state.depth != depth:
            raise ValueError(
                f"Expected LiteTreeHiddenState.depth == {depth} matching shortlist depth, "
                f"got {h_state.depth}"
            )
        expected_rank = (batch, depth, self.rank)
        expected_mlp = (batch, depth, self.config.mlp_dim)
        for name, tensor, expected in (
            ("g_mix", h_state.g_mix, expected_rank),
            ("gh_hp", h_state.gh_hp, expected_rank),
            ("mlp_h_term", h_state.mlp_h_term, expected_mlp),
        ):
            if tuple(int(x) for x in tensor.shape) != expected:
                raise ValueError(
                    f"Expected LiteTreeHiddenState.{name} shape {expected}, "
                    f"got {tuple(tensor.shape)}"
                )
            if not tensor.is_contiguous():
                raise ValueError(f"LiteTreeHiddenState.{name} must be contiguous")

    def _validate_scorer_states(
        self,
        *,
        batch: int,
        depth: int,
        r_state: LiteTreeRootState,
        h_state: LiteTreeHiddenState,
    ) -> None:
        """Validate root and hidden states against shortlist ``(batch, depth)`` and contiguity."""
        self._validate_root_state(batch=batch, r_state=r_state)
        self._validate_hidden_state(batch=batch, depth=depth, h_state=h_state)

    def prepare_root(self, roots: torch.Tensor) -> LiteTreeRootState:
        """Precompute root-only projection ``u_root`` before draft shortlists arrive."""
        batch = self._validate_roots(roots)
        vocab = int(self.embed_weight.shape[0])
        roots64 = roots.to(torch.int64).reshape(batch).clamp(0, vocab - 1).contiguous()
        device = roots64.device
        r = self.rank
        if roots64.is_cuda:
            proj_dtype = torch.bfloat16 if self._bf16_projections else torch.float32
            wu_proj = (
                self._wu_bf16 if self._bf16_projections else self.head["Wu.weight"]
            )
            emb_buf = torch.empty(
                (batch, int(self.embed_weight.shape[1])),
                dtype=proj_dtype,
                device=device,
            )
            proj_buf = torch.empty((batch, r), dtype=proj_dtype, device=device)
            u_root = torch.empty((batch, 1, r), dtype=torch.float32, device=device)
            _litetree_run_prepare_root_into(
                roots64,
                self.embed_weight,
                wu_proj,
                self._prior_w,
                emb_buf,
                proj_buf,
                u_root.view(batch, r),
                bf16_projections=self._bf16_projections,
                direct=False,
            )
            return LiteTreeRootState(roots=roots64, u_root=u_root)

        root_emb = _rms_norm_fp32(F.embedding(roots64, self.embed_weight))
        if self._bf16_projections:
            u_raw = F.linear(root_emb.to(torch.bfloat16), self._wu_bf16).float()
        else:
            u_raw = F.linear(root_emb, self.head["Wu.weight"])
        u_root = F.layer_norm(u_raw, (r,)).unsqueeze(1).contiguous()
        return LiteTreeRootState(roots=roots64, u_root=u_root)

    def start_prepare_root(
        self,
        roots: torch.Tensor,
        *,
        auxiliary_stream_handle: int,
        vp_shortlist: "PreparedVPMarkovShortlists | None" = None,
        anchors: tuple[torch.Tensor, ...] = (),
    ) -> tuple[LiteTreeRootState, torch.Tensor | None, LiteTreeAuxPending]:
        """Fork ``prepare_root`` (plus optional ``vp_shortlist`` depth-0 Markov logits) onto an auxiliary stream."""
        batch = self._validate_roots(roots)
        vocab = int(self.embed_weight.shape[0])
        roots64 = roots.to(torch.int64).reshape(batch).clamp(0, vocab - 1).contiguous()
        device = roots64.device
        r = self.rank
        proj_dtype = torch.bfloat16 if self._bf16_projections else torch.float32
        wu_proj = self._wu_bf16 if self._bf16_projections else self.head["Wu.weight"]
        emb_buf = torch.empty(
            (batch, int(self.embed_weight.shape[1])), dtype=proj_dtype, device=device
        )
        proj_buf = torch.empty((batch, r), dtype=proj_dtype, device=device)
        u_root = torch.empty((batch, 1, r), dtype=torch.float32, device=device)

        compute_mk_d0 = bool(vp_shortlist is not None and vp_shortlist.has_markov)
        mk_d0_out = (
            torch.empty(
                (batch, vp_shortlist.local_vocab), dtype=torch.float32, device=device
            )
            if compute_mk_d0
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        mk_embed_arg = vp_shortlist.markov_embed if compute_mk_d0 else self._prior_w
        mk_head_vals_arg = (
            (
                vp_shortlist.markov_values.view(torch.uint8)
                if vp_shortlist.fp8
                else vp_shortlist.markov_values
            )
            if compute_mk_d0
            else self._prior_w
        )
        mk_head_scale_arg = (
            vp_shortlist.markov_scale
            if (
                compute_mk_d0
                and vp_shortlist.fp8
                and vp_shortlist.markov_scale is not None
            )
            else self._prior_w
        )
        mk_fp8_d0 = bool(compute_mk_d0 and vp_shortlist.fp8)

        _litetree_fork_root(
            roots64,
            self.embed_weight,
            wu_proj,
            self._prior_w,
            mk_embed_arg,
            mk_head_vals_arg,
            mk_head_scale_arg,
            emb_buf,
            proj_buf,
            u_root.view(batch, r),
            mk_d0_out,
            self._bf16_projections,
            compute_mk_d0,
            mk_fp8_d0,
            auxiliary_stream_handle,
        )
        pending = [emb_buf, proj_buf, u_root, mk_d0_out]
        read_inputs: tuple[torch.Tensor, ...] = (
            (roots64, mk_embed_arg, mk_head_vals_arg, mk_head_scale_arg)
            if compute_mk_d0
            else (roots64,)
        )
        order_barrier(roots64, pending)
        for anchor in anchors:
            order_barrier(anchor, pending)
        root_state = LiteTreeRootState(roots=roots64, u_root=u_root)
        return (
            root_state,
            (mk_d0_out if compute_mk_d0 else None),
            LiteTreeAuxPending(outputs=tuple(pending), read_inputs=read_inputs),
        )

    def prepare_hidden(self, hidden: torch.Tensor) -> LiteTreeHiddenState:
        """Precompute hidden-dependent LiteTree terms ``(g_mix, gh_hp, mlp_h_term)``."""
        batch, depth, h_dim = self._validate_hidden(hidden)
        device = hidden.device
        r = self.rank
        m_h = self.config.hidden_features
        mlp_dim = self.config.mlp_dim
        if hidden.is_cuda:
            rows = batch * depth
            proj_dtype = torch.bfloat16 if self._bf16_projections else torch.float32
            wh_proj = (
                self._wh_bf16 if self._bf16_projections else self.head["Wh.weight"]
            )
            h_norm_buf = torch.empty((rows, h_dim), dtype=proj_dtype, device=device)
            hp_raw_buf = torch.empty((rows, r), dtype=proj_dtype, device=device)
            hp_buf = torch.empty((rows, r), dtype=torch.float32, device=device)
            m_wm_buf = torch.empty((rows, r + m_h), dtype=torch.float32, device=device)
            g_mix = torch.empty((batch, depth, r), dtype=torch.float32, device=device)
            gh_hp = torch.empty((batch, depth, r), dtype=torch.float32, device=device)
            mlp_h_term = torch.empty(
                (batch, depth, mlp_dim), dtype=torch.float32, device=device
            )
            _litetree_run_prepare_hidden_into(
                hidden.contiguous(),
                wh_proj,
                self._m_wm,
                self.head["g"],
                self.head["gh"],
                self._mlp0_h_w_t,
                self._mlp0_pos_t,
                self.head["mlp.0.bias"],
                h_norm_buf,
                hp_raw_buf,
                hp_buf,
                m_wm_buf,
                g_mix,
                gh_hp,
                mlp_h_term,
                bf16_projections=self._bf16_projections,
                direct=False,
            )
            return LiteTreeHiddenState(
                depth=depth, g_mix=g_mix, gh_hp=gh_hp, mlp_h_term=mlp_h_term
            )

        w = self.head
        h_norm = _rms_norm_fp32(hidden)
        if self._bf16_projections:
            hp = F.layer_norm(
                F.linear(h_norm.to(torch.bfloat16), self._wh_bf16).float(), (r,)
            )
        else:
            hp = F.layer_norm(F.linear(h_norm, w["Wh.weight"]), (r,))
        hm = F.linear(hp, w["Wm.weight"])
        g_mix = w["g"][:depth][None, :, :] + F.linear(hp, w["M.weight"])
        gh_hp = w["gh"][:depth][None, :, :] * hp
        mlp_h_term = (
            F.linear(hm, self._mlp0_h_w)
            + self._mlp0_pos_t[:depth][None, :, :]
            + w["mlp.0.bias"][None, None, :]
        ).contiguous()
        return LiteTreeHiddenState(
            depth=depth,
            g_mix=g_mix.contiguous(),
            gh_hp=gh_hp.contiguous(),
            mlp_h_term=mlp_h_term,
        )

    def start_prepare_hidden(
        self,
        hidden: torch.Tensor,
        *,
        auxiliary_stream_handle: int,
        anchors: tuple[torch.Tensor, ...] = (),
    ) -> tuple[LiteTreeHiddenState, LiteTreeAuxPending]:
        """Fork ``prepare_hidden`` onto an auxiliary stream to overlap behind ``draft_head``."""
        batch, depth, h_dim = self._validate_hidden(hidden)
        device = hidden.device
        rows = batch * depth
        r = self.rank
        m_h = self.config.hidden_features
        mlp_dim = self.config.mlp_dim
        proj_dtype = torch.bfloat16 if self._bf16_projections else torch.float32
        wh_proj = self._wh_bf16 if self._bf16_projections else self.head["Wh.weight"]
        hidden_c = hidden.contiguous()
        h_norm_buf = torch.empty((rows, h_dim), dtype=proj_dtype, device=device)
        hp_raw_buf = torch.empty((rows, r), dtype=proj_dtype, device=device)
        hp_buf = torch.empty((rows, r), dtype=torch.float32, device=device)
        m_wm_buf = torch.empty((rows, r + m_h), dtype=torch.float32, device=device)
        g_mix = torch.empty((batch, depth, r), dtype=torch.float32, device=device)
        gh_hp = torch.empty((batch, depth, r), dtype=torch.float32, device=device)
        mlp_h_term = torch.empty(
            (batch, depth, mlp_dim), dtype=torch.float32, device=device
        )
        _litetree_fork_hidden(
            hidden_c,
            wh_proj,
            self._m_wm,
            self.head["g"],
            self.head["gh"],
            self._mlp0_h_w_t,
            self._mlp0_pos_t,
            self.head["mlp.0.bias"],
            h_norm_buf,
            hp_raw_buf,
            hp_buf,
            m_wm_buf,
            g_mix,
            gh_hp,
            mlp_h_term,
            self._bf16_projections,
            auxiliary_stream_handle,
        )
        pending = [h_norm_buf, hp_raw_buf, hp_buf, m_wm_buf, g_mix, gh_hp, mlp_h_term]
        order_barrier(hidden_c, pending)
        for anchor in anchors:
            order_barrier(anchor, pending)
        return (
            LiteTreeHiddenState(
                depth=depth, g_mix=g_mix, gh_hp=gh_hp, mlp_h_term=mlp_h_term
            ),
            LiteTreeAuxPending(outputs=tuple(pending), read_inputs=(hidden_c,)),
        )

    @staticmethod
    def join_auxiliary(
        outputs: Sequence[torch.Tensor | LiteTreeAuxPending],
        dependencies: Sequence[torch.Tensor],
        *,
        auxiliary_stream_handle: int,
    ) -> None:
        """Join an auxiliary stream back onto the current CUDA stream via a Heliopause-safe custom op."""
        out_tensors: list[torch.Tensor] = []
        dep_tensors: list[torch.Tensor] = []
        seen_out: set[int] = set()
        seen_dep: set[int] = set()
        for item in outputs:
            if isinstance(item, LiteTreeAuxPending):
                for t in item.outputs:
                    if id(t) not in seen_out:
                        seen_out.add(id(t))
                        out_tensors.append(t)
                for t in item.read_inputs:
                    if id(t) not in seen_dep:
                        seen_dep.add(id(t))
                        dep_tensors.append(t)
            else:
                if id(item) not in seen_out:
                    seen_out.add(id(item))
                    out_tensors.append(item)
        for t in dependencies:
            if id(t) not in seen_dep:
                seen_dep.add(id(t))
                dep_tensors.append(t)
        _litetree_join_stream(out_tensors, dep_tensors, auxiliary_stream_handle)

    def prepare_shortlists(
        self,
        draft_logits: torch.Tensor,
        *,
        roots: torch.Tensor | None = None,
        markov_root_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        markov_mix_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        noise_token_id: int | None = None,
        parent_mix_k: int = 4,
        temperatures: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract top-K candidate log-probs and token IDs from draft logits ``[B, D, V]``."""
        if draft_logits.ndim != 3:
            raise ValueError(
                f"draft_logits must have shape [B, D, V], got {tuple(draft_logits.shape)}"
            )
        mask_id = self.mask_token_id if noise_token_id is None else int(noise_token_id)
        if roots is not None and (markov_root_fn is not None or self._has_markov):
            root_fn = (
                markov_root_fn
                if markov_root_fn is not None
                else make_markov_logits_fn(self.markov_embed, self.markov_head)
            )
            return build_markov_coupled_shortlists(
                draft_logits,
                roots,
                top_k=self.top_k,
                markov_root_fn=root_fn,
                markov_mix_fn=markov_mix_fn,
                noise_token_id=mask_id,
                parent_mix_k=parent_mix_k,
                temperatures=temperatures,
            )
        z = draft_logits.float().clone()
        if 0 <= mask_id < z.shape[-1]:
            z[:, :, mask_id] = -float("inf")
        lse = torch.logsumexp(z, dim=-1, keepdim=True)
        vals, ids = torch.topk(z, k=self.top_k, dim=-1)
        return (vals - lse).contiguous(), ids.to(torch.int64).contiguous()

    def _score_cuda_impl(
        self,
        roots: torch.Tensor,
        hidden: torch.Tensor,
        log_p: torch.Tensor,
        ids: torch.Tensor,
        *,
        root_state: LiteTreeRootState | None,
        hidden_state: LiteTreeHiddenState | None,
        fuse_hedge: bool,
        seeds: torch.Tensor | None,
        root_positions: torch.Tensor | None,
        hedge_w: float,
        hedge_top_p: float,
        temperatures: torch.Tensor | float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        batch, depth, k = self._validate_shortlist_inputs(ids, log_p)
        if root_state is None:
            self._validate_roots(roots, expected_batch=batch)
        else:
            self._validate_root_state(batch=batch, r_state=root_state)
        if hidden_state is None:
            self._validate_hidden(hidden, expected_batch=batch, expected_depth=depth)
        else:
            self._validate_hidden_state(batch=batch, depth=depth, h_state=hidden_state)
        slots = k + 1
        w = self.head
        device = ids.device
        r = self.rank
        h_dim = int(self.embed_weight.shape[1])
        vocab = int(self.embed_weight.shape[0])
        mlp_dim = int(self.config.mlp_dim)

        lp_c = log_p.float().contiguous()
        ids64 = ids.to(torch.int64).contiguous()
        r_state = self.prepare_root(roots) if root_state is None else root_state
        h_state = self.prepare_hidden(hidden) if hidden_state is None else hidden_state
        self._validate_scorer_states(
            batch=batch, depth=depth, r_state=r_state, h_state=h_state
        )
        roots64 = r_state.roots

        proj_dtype = torch.bfloat16 if self._bf16_projections else torch.float32
        wu_wv_proj = self._wu_wv_bf16 if self._bf16_projections else self._wu_wv
        total_cand = batch * depth * k
        block_h, emb_warps = _litetree_embed_rmsnorm_launch_cfg(h_dim)
        bk = max(16, triton.next_power_of_2(k))
        br = max(16, triton.next_power_of_2(r))
        block_r = min(64, br)
        bm = max(16, triton.next_power_of_2(mlp_dim))

        cand_emb = torch.empty((total_cand, h_dim), dtype=proj_dtype, device=device)
        tok_prior = torch.empty((batch, depth, k), dtype=torch.float32, device=device)
        torch.library.wrap_triton(_litetree_embed_rmsnorm_prior_kernel)[(total_cand,)](
            self.embed_weight,
            ids64.reshape(-1),
            self._prior_w,
            cand_emb,
            tok_prior.reshape(-1),
            self.embed_weight.stride(0),
            VOCAB=vocab,
            H=h_dim,
            BLOCK_H=block_h,
            IS_EMBED=True,
            OUT_BF16=self._bf16_projections,
            COMPUTE_PRIOR=True,
            num_warps=emb_warps,
        )
        proj_uv = torch.empty((total_cand, 2 * r), dtype=proj_dtype, device=device)
        torch.mm(cand_emb, wu_wv_proj.T, out=proj_uv)

        if depth > 1:
            u_prev = torch.empty(
                (batch, depth, k, r), dtype=torch.float32, device=device
            )
            torch.library.wrap_triton(_litetree_layernorm_rows_kernel)[(total_cand,)](
                proj_uv,
                u_prev.reshape(total_cand, r),
                proj_uv.stride(0),
                r,
                R=r,
                BR=br,
                num_warps=4 if br >= 256 else 1,
            )
        else:
            u_prev = r_state.u_root

        bilinear = torch.empty(
            (batch, depth, slots, k), dtype=torch.float32, device=device
        )
        v_src = proj_uv[:, r:]
        torch.library.wrap_triton(_litetree_query_bilinear_kernel)[
            (batch * depth * slots,)
        ](
            r_state.u_root,
            u_prev,
            h_state.g_mix,
            h_state.gh_hp,
            v_src,
            bilinear,
            u_prev.stride(0) if depth > 1 else 0,
            u_prev.stride(1) if depth > 1 else 0,
            depth * k * proj_uv.stride(0),
            k * proj_uv.stride(0),
            proj_uv.stride(0),
            0,
            TOTAL_DEPTH=depth,
            SLOTS=slots,
            K=k,
            BK=bk,
            R=r,
            BLOCK_R=block_r,
            SCALE_R=self._scale_r,
            SINGLE_DEPTH=False,
            num_warps=4 if block_r >= 64 else 2,
        )

        if (
            self._has_markov
            and self.markov_embed is not None
            and self.markov_head is not None
        ):
            markov_bias = torch.empty(
                (batch, depth, slots, k), dtype=torch.float32, device=device
            )
            mk_vocab = int(self.markov_embed.shape[0])
            mk_rank = int(self.markov_embed.shape[1])
            mk_block_r = min(64, max(16, triton.next_power_of_2(mk_rank)))
            mk_vals = self.markov_head.values if self._mk_fp8 else self.markov_head
            mk_scale = self.markov_head.scale if self._mk_fp8 else tok_prior
            mk_gate = (
                self.markov_gate_logits
                if self.markov_gate_logits is not None
                else tok_prior
            )
            torch.library.wrap_triton(_litetree_markov_bias_kernel)[
                (batch * depth * slots,)
            ](
                roots64,
                ids64,
                self.markov_embed,
                mk_vals,
                mk_scale,
                mk_gate,
                markov_bias,
                0,
                TOTAL_DEPTH=depth,
                SLOTS=slots,
                K=k,
                BK=bk,
                MK_VOCAB=mk_vocab,
                MK_RANK=mk_rank,
                BLOCK_R=mk_block_r,
                FP8=self._mk_fp8,
                HAS_GATE_LOGITS=self.markov_gate_logits is not None,
                DEFAULT_GATE=self._default_markov_gate,
                SINGLE_DEPTH=False,
                num_warps=4 if mk_block_r >= 64 else 2,
            )
            mk_arg = markov_bias
        else:
            mk_arg = bilinear

        none0 = torch.empty((batch, depth), dtype=torch.float32, device=device)
        out_dim = k + 2
        ot = 8 if out_dim >= 8 else max(1, triton.next_power_of_2(out_dim))
        mlp_out = torch.empty(
            (batch, depth, slots, out_dim), dtype=torch.float32, device=device
        )
        torch.library.wrap_triton(_litetree_fused_mlp_kernel)[(batch * depth * slots,)](
            roots64,
            lp_c,
            ids64,
            h_state.mlp_h_term,
            self._mlp0_lp_w_t,
            self._mlp0_prev_lp_w_t,
            self._mlp0_none_t,
            self._mlp0_slot_t,
            self._mlp0_parent_lp_t,
            self._mlp0_rank_t,
            self._mlp2_w,
            w["mlp.2.bias"],
            mlp_out,
            none0,
            0,
            TOTAL_DEPTH=depth,
            SLOTS=slots,
            K=k,
            BK=bk,
            MLP_DIM=mlp_dim,
            BM=bm,
            OUT_DIM=out_dim,
            OT=ot,
            SINGLE_DEPTH=False,
            num_warps=8 if bm >= 256 else 4,
        )

        out_scores = torch.empty(
            (batch, depth, slots, k), dtype=torch.float32, device=device
        )
        out_none = torch.empty(
            (batch, depth, slots), dtype=torch.float32, device=device
        )
        out_hedged = (
            torch.empty((batch, depth, slots, k), dtype=torch.float32, device=device)
            if fuse_hedge
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        has_temps = isinstance(temperatures, torch.Tensor)
        temps_arg = (
            temperatures.to(device=device, dtype=torch.float32)
            .reshape(batch)
            .contiguous()
            if has_temps
            else tok_prior
        )
        fixed_temp = 1.0 if (has_temps or temperatures is None) else float(temperatures)
        seeds_arg = (
            seeds.to(device=device, dtype=torch.int64).reshape(batch).contiguous()
            if fuse_hedge
            else roots64
        )
        rpos_arg = (
            root_positions.to(device=device, dtype=torch.int64)
            .reshape(batch)
            .contiguous()
            if fuse_hedge
            else roots64
        )
        torch.library.wrap_triton(_litetree_epilogue_logsoftmax_kernel)[
            (batch * depth * slots,)
        ](
            roots64,
            lp_c,
            none0,
            mlp_out,
            w["T"],
            tok_prior,
            self._prev_bias,
            self._next_bias,
            ids64,
            bilinear,
            mk_arg,
            w["log_a"],
            w["bn"],
            w["eq"],
            seeds_arg,
            rpos_arg,
            temps_arg,
            out_scores,
            out_none,
            out_hedged,
            0,
            TOTAL_DEPTH=depth,
            SLOTS=slots,
            K=k,
            BK=bk,
            HAS_MARKOV=self._has_markov,
            SINGLE_DEPTH=False,
            FUSE_HEDGE=fuse_hedge,
            HEDGE_W=float(hedge_w),
            HEDGE_TOP_P=float(hedge_top_p),
            HAS_TEMPERATURES=has_temps,
            FIXED_TEMP=fixed_temp,
            SPLIT_R=1,
            SPLIT_M=1,
            num_warps=1,
        )
        return out_scores, out_none, (out_hedged if fuse_hedge else None)

    def score(
        self,
        roots: torch.Tensor,
        hidden: torch.Tensor,
        log_p: torch.Tensor,
        ids: torch.Tensor,
        *,
        root_state: LiteTreeRootState | None = None,
        hidden_state: LiteTreeHiddenState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score ``[B, D, K]`` candidates conditioned on ``roots [B]`` -> ``(scores [B, D, K+1, K], none [B, D, K+1])``."""
        batch, depth, k = self._validate_shortlist_inputs(ids, log_p)
        if ids.is_cuda:
            out_scores, out_none, _ = self._score_cuda_impl(
                roots,
                hidden,
                log_p,
                ids,
                root_state=root_state,
                hidden_state=hidden_state,
                fuse_hedge=False,
                seeds=None,
                root_positions=None,
                hedge_w=0.0,
                hedge_top_p=0.95,
                temperatures=None,
            )
            return out_scores, out_none

        if root_state is None:
            self._validate_roots(roots, expected_batch=batch)
        else:
            self._validate_root_state(batch=batch, r_state=root_state)
        if hidden_state is None:
            self._validate_hidden(hidden, expected_batch=batch, expected_depth=depth)
        else:
            self._validate_hidden_state(batch=batch, depth=depth, h_state=hidden_state)
        r_state = self.prepare_root(roots) if root_state is None else root_state
        h_state = self.prepare_hidden(hidden) if hidden_state is None else hidden_state
        self._validate_scorer_states(
            batch=batch, depth=depth, r_state=r_state, h_state=h_state
        )

        slots = k + 1
        w = self.head
        lp = log_p.float()
        ids64 = ids.to(torch.int64)
        roots64 = r_state.roots.to(torch.int64)

        previous = F.pad(ids64[:, :-1], (0, 0, 1, 0), value=-1)
        following = F.pad(ids64[:, 1:], (0, 0, 0, 1), value=-1)
        previous_lp = F.pad(lp[:, :-1], (0, 0, 1, 0), value=0.0)
        root_col = roots64[:, None, None].expand(batch, depth, 1)
        parent_ids = torch.cat(
            (torch.where(previous < 0, root_col, previous), root_col), dim=-1
        )

        parent_rank = _rank_in_row(parent_ids, ids64, k)
        nb_next = self._next_bias[_rank_in_row(ids64, following, k)]
        nb_prev = self._prev_bias[_rank_in_row(ids64, previous, k)]
        neighbors = (nb_next + nb_prev).contiguous()

        mass = torch.logsumexp(lp, dim=-1, keepdim=True).clamp_max(0.0)
        none0 = (-torch.expm1(mass)).clamp_min(NONE_FLOOR).log()

        vocab = int(self.embed_weight.shape[0])
        r = self.rank
        cand_emb = _rms_norm_fp32(
            F.embedding(
                ids64.reshape(batch, depth * k).clamp(0, vocab - 1), self.embed_weight
            )
        )
        if self._bf16_projections:
            proj_uv = F.linear(cand_emb.to(torch.bfloat16), self._wu_wv_bf16).float()
        else:
            proj_uv = F.linear(cand_emb, self._wu_wv)
        u_root = r_state.u_root
        if depth > 1:
            u_prev = F.layer_norm(proj_uv[:, : (depth - 1) * k, :r], (r,)).view(
                batch, depth - 1, k, r
            )
            u_d0 = u_root[:, None, :, :].expand(batch, 1, slots, r)
            u_rest = torch.cat(
                (u_prev, u_root[:, None, :, :].expand(batch, depth - 1, 1, r)), dim=-2
            )
            parents_u = torch.cat((u_d0, u_rest), dim=1)
        else:
            parents_u = u_root[:, None, :, :].expand(batch, 1, slots, r)
        children_v = proj_uv[:, :, r:].view(batch, depth, k, r)
        tok_prior = (
            (cand_emb * w["w.weight"]).sum(dim=-1).view(batch, depth, k).contiguous()
        )

        query = parents_u * h_state.g_mix[:, :, None, :] + h_state.gh_hp[:, :, None, :]
        bilinear = torch.matmul(query, children_v.transpose(-1, -2)) * self._scale_r

        ctx = (
            F.linear(lp, self._mlp0_lp_w)
            + F.linear(previous_lp, self._mlp0_prev_lp_w)
            + none0 * self._mlp0_none_t[None, :, :]
            + h_state.mlp_h_term
        ).contiguous()
        plp_pad = F.pad(previous_lp, (0, 1), value=0.0)
        pre = (
            ctx[:, :, None, :]
            + self._mlp0_slot_t[None, None, :, :]
            + plp_pad[..., None] * self._mlp0_parent_lp_t[None, None, :, :]
            + self._mlp0_rank_t[parent_rank]
        )
        mlp_h = F.silu(pre)
        mlp_out = F.linear(mlp_h, w["mlp.2.weight"], w["mlp.2.bias"]).contiguous()

        markov_bias = None
        if (
            self._has_markov
            and self.markov_embed is not None
            and self.markov_head is not None
        ):
            mk_vocab = int(self.markov_embed.shape[0])
            p_emb = F.embedding(
                parent_ids.clamp(0, mk_vocab - 1), self.markov_embed
            ).float()
            c_emb = _gather_markov_head_rows(
                self.markov_head, ids64.clamp(0, mk_vocab - 1)
            )
            raw_mk = torch.matmul(p_emb, c_emb.transpose(-1, -2))
            raw_mk = raw_mk - raw_mk.mean(dim=-1, keepdim=True)
            if self.markov_gate_logits is not None:
                gate = torch.sigmoid(self.markov_gate_logits[:depth]).view(
                    1, depth, 1, 1
                )
                markov_bias = (gate * raw_mk).contiguous()
            else:
                markov_bias = (self._default_markov_gate * raw_mk).contiguous()

        bias_c, bias_none, t_val = (
            mlp_out[..., :k],
            mlp_out[..., k],
            mlp_out[..., k + 1],
        )
        temp = torch.exp(w["log_a"][None, :depth, None] + t_val)
        z = temp[..., None] * lp[:, :, None, :] + bias_c + w["T"][None, :depth]
        z = z + (neighbors + tok_prior)[:, :, None, :]
        z = (
            z
            + w["eq"][None, :depth, None, None]
            * (parent_ids[..., None] == ids64[:, :, None, :])
            + bilinear
        )
        if markov_bias is not None:
            z = z + markov_bias
        zn = none0 + w["bn"][None, :depth, None] + bias_none
        full = F.log_softmax(torch.cat((z, zn[..., None]), dim=-1), dim=-1)
        return full[..., :k], full[..., k]

    def score_with_hedge(
        self,
        roots: torch.Tensor,
        hidden: torch.Tensor,
        log_p: torch.Tensor,
        ids: torch.Tensor,
        *,
        seeds: torch.Tensor,
        root_positions: torch.Tensor,
        hedge_w: float = 0.5,
        hedge_top_p: float = 0.95,
        temperatures: torch.Tensor | float | None = None,
        root_state: LiteTreeRootState | None = None,
        hidden_state: LiteTreeHiddenState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute unhedged and Gumbel-hedged LiteTree scores in one fused epilogue launch."""
        batch, _, _ = self._validate_shortlist_inputs(ids, log_p)
        if ids.is_cuda and float(hedge_w) > 0.0:
            out_scores, out_none, out_hedged = self._score_cuda_impl(
                roots,
                hidden,
                log_p,
                ids,
                root_state=root_state,
                hidden_state=hidden_state,
                fuse_hedge=True,
                seeds=seeds,
                root_positions=root_positions,
                hedge_w=float(hedge_w),
                hedge_top_p=float(hedge_top_p),
                temperatures=temperatures,
            )
            assert out_hedged is not None
            return out_scores, out_none, out_hedged

        unhedged, out_none = self.score(
            roots, hidden, log_p, ids, root_state=root_state, hidden_state=hidden_state
        )
        if float(hedge_w) <= 0.0:
            return unhedged, out_none, unhedged
        hedged = hedge_scores_batched(
            unhedged,
            ids,
            log_p,
            seeds,
            root_positions,
            w=float(hedge_w),
            top_p=float(hedge_top_p),
        )
        if isinstance(temperatures, torch.Tensor):
            use_h = (
                temperatures.to(device=unhedged.device, dtype=torch.float32).reshape(
                    batch
                )
                > 0.0
            ).view(batch, 1, 1, 1)
            hedged = torch.where(use_h, hedged, unhedged)
        elif temperatures is not None and float(temperatures) <= 0.0:
            hedged = unhedged
        return unhedged, out_none, hedged

    scores = score
    __call__ = score


def hedge_scores_batched(
    scores: torch.Tensor,
    ids: torch.Tensor,
    log_p: torch.Tensor,
    seeds: torch.Tensor,
    root_positions: torch.Tensor,
    *,
    w: float = 0.5,
    top_p: float = 0.95,
) -> torch.Tensor:
    """Apply CUDA-graph-safe batched MurmurHash3 Gumbel Hedge to LiteTree transition scores."""
    if scores.ndim != 4:
        raise ValueError(
            f"scores must have shape [B, D, K+1, K], got {tuple(scores.shape)}"
        )
    batch, rows, ns, k = (int(x) for x in scores.shape)
    if scores.is_cuda and ids.is_cuda and log_p.is_cuda:
        out = torch.empty_like(scores, dtype=torch.float32)
        torch.library.wrap_triton(_hedge_rows_batched_kernel)[(batch, rows, ns)](
            scores.float().contiguous(),
            ids.contiguous(),
            log_p.float().contiguous(),
            seeds.to(torch.int64).contiguous(),
            root_positions.to(torch.int64).contiguous(),
            out,
            ROWS=rows,
            NS=ns,
            K=k,
            BK=max(16, triton.next_power_of_2(k)),
            W=float(w),
            TOP_P=float(top_p),
            num_warps=1,
        )
        return out

    # Exact PyTorch fallback for CPU tests.
    s32 = scores.float()
    lp32 = log_p.float()
    t = ids.to(torch.int64)
    p = torch.softmax(lp32, dim=-1)
    before = (lp32.unsqueeze(-2) > lp32.unsqueeze(-1)) | (
        (lp32.unsqueeze(-2) == lp32.unsqueeze(-1)) & (t.unsqueeze(-2) < t.unsqueeze(-1))
    )
    excl = (p.unsqueeze(-2) * before).sum(dim=-1)
    kept = (excl < float(top_p)).unsqueeze(-2)
    pos = (
        root_positions.to(torch.int64)[:, None, None]
        + torch.arange(1, rows + 1, device=scores.device)[None, :, None]
    )
    g = gumbel32_cpu(seeds.to(torch.int64)[:, None, None], pos, t).unsqueeze(-2)
    q = torch.exp(s32)
    mass = torch.where(kept, q, torch.zeros_like(q)).sum(dim=-1, keepdim=True)
    z = torch.where(kept, s32 + g, torch.full_like(s32, -float("inf")))
    mz = z.max(dim=-1, keepdim=True).values
    mz = torch.where(mz == -float("inf"), torch.zeros_like(mz), mz)
    ez = torch.where(kept, torch.exp(z - mz), torch.zeros_like(s32))
    den = ez.sum(dim=-1, keepdim=True)
    cc = torch.where(
        den > 0,
        ez / torch.where(den > 0, den, torch.ones_like(den)),
        torch.zeros_like(ez),
    )
    h = torch.log(((1.0 - float(w)) * q + float(w) * mass * cc).clamp_min(1e-38))
    return torch.where(kept & (seeds.to(torch.int64)[:, None, None, None] >= 0), h, s32)


@dataclass(frozen=True)
class DraftTreeBatch:
    """Device-resident drafted speculative trees for one verification round."""

    tokens: torch.Tensor  # [B, N] int64
    parents: torch.Tensor  # [B, N] int32 (-1 for root/unused)
    depths: torch.Tensor  # [B, N] int32 (0 for root, -1 for unused)
    positions: torch.Tensor  # [B, N] int64 (-1 for unused)
    lengths: torch.Tensor  # [B] int32 (1..N)
    reach_probs: torch.Tensor | None = (
        None  # [B, N] fp32 calibrated path reach probabilities
    )
    selected_budget: torch.Tensor | None = (
        None  # [B] int32 cost-optimal verify width V*
    )
    confidence_reach_probs: torch.Tensor | None = (
        None  # [B, W_conf] fp32 full-width reach probabilities
    )
    confidence_depths: torch.Tensor | None = None  # [B, W_conf] int32 full-width depths


def compute_tree_depth_survival_confidence(
    reach_probs: torch.Tensor,
    depths: torch.Tensor,
    active: torch.Tensor | None = None,
    max_drafts: int = 7,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute exact per-depth conditional survival ratios ``c_0..c_{max_drafts-1}`` for Helios.

    For a speculative tree with mutually exclusive nodes at each depth ``d``, the probability
    of surviving to depth ``d`` is the depth-summed reach probability:

        S_d = sum_{depth(v) == d} P(reach v),   S_0 = 1.0,   E[AL] = 1 + sum_{d=1}^{max_drafts} S_d.

    Adjacent survival ratios ``c_{d-1} = clamp(S_d / max(S_{d-1}, eps), 0, 1)`` ensure that
    the cumulative prefix product ``prod_{i=0}^{d-1} c_i`` reproduces ``S_d`` and aligns with
    Helios's per-depth prefix-survival calibration.
    """
    if reach_probs.ndim != 2 or depths.ndim != 2 or reach_probs.shape != depths.shape:
        raise ValueError(
            f"reach_probs and depths must have matching shape [B, N], got {tuple(reach_probs.shape)} vs {tuple(depths.shape)}"
        )
    batch, nodes = (int(x) for x in reach_probs.shape)
    md = int(max_drafts)
    if md < 1:
        return torch.empty((batch, 0), dtype=torch.float32, device=reach_probs.device)
    eps_f = max(float(eps), 1e-12)
    device = reach_probs.device

    if reach_probs.is_cuda and depths.is_cuda:
        out = torch.empty((batch, md), dtype=torch.float32, device=device)
        has_active = active is not None
        act_arg = (
            active.to(device=device, dtype=torch.bool).reshape(batch).contiguous()
            if has_active
            else depths
        )
        torch.library.wrap_triton(_tree_depth_survival_confidence_kernel)[(batch,)](
            reach_probs.float().contiguous(),
            depths.to(torch.int32).contiguous(),
            act_arg,
            out,
            NODES=nodes,
            NODE_BLOCK=max(16, triton.next_power_of_2(nodes)),
            MAX_DRAFTS=md,
            EPS=eps_f,
            HAS_ACTIVE=has_active,
            num_warps=1,
        )
        return out

    rp = torch.nan_to_num(reach_probs.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(
        0.0, 1.0
    )
    dep = depths.to(torch.int32)
    act_b = (
        torch.ones((batch,), dtype=torch.bool, device=device)
        if active is None
        else active.to(device=device, dtype=torch.bool).reshape(batch)
    )
    prev_s = torch.ones((batch,), dtype=torch.float32, device=device)
    cols: list[torch.Tensor] = []
    for d in range(1, md + 1):
        s_d = torch.where(dep == d, rp, torch.zeros_like(rp)).sum(dim=-1)
        s_d = torch.minimum(s_d.clamp(0.0, 1.0), prev_s)
        c_d = torch.where(
            act_b & (prev_s > eps_f),
            (s_d / prev_s.clamp_min(eps_f)).clamp(0.0, 1.0),
            torch.zeros_like(prev_s),
        )
        cols.append(c_d)
        prev_s = s_d
    return torch.stack(cols, dim=-1).contiguous()


def select_cost_optimal_tree_budget(
    reach_probs: torch.Tensor,
    *,
    candidate_widths: tuple[int, ...],
    cost_ms: tuple[float, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select per-request cost-optimal verify width ``V*`` cleanly on device.

    Computes exact expected committed tokens from LiteTree's calibrated per-node reach
    probabilities (node 0 is the root with guaranteed base contribution 1.0 and draft nodes
    ``1..V-1`` contribute ``reach_probs[:, u]``):

        E[tokens(V)] = 1.0 + sum_{u=1}^{V-1} reach_probs[:, u] = sum_{u=0}^{V-1} reach_probs[:, u]

    and selects ``V* = argmax_V E[tokens(V)] / cost_ms[V]`` with deterministic tie-breaking
    toward the smallest ``V``, zero host synchronization, and zero H2D copies during CUDA
    graph capture. Callers supply ``candidate_widths`` and ``cost_ms`` explicitly for their
    target model and hardware topology.
    """
    if reach_probs.ndim != 2:
        raise ValueError(
            f"reach_probs must have shape [B, N], got {tuple(reach_probs.shape)}"
        )
    if len(candidate_widths) == 0 or len(candidate_widths) != len(cost_ms):
        raise ValueError(
            "candidate_widths and cost_ms must be non-empty tuples of equal length"
        )
    pairs = sorted(
        zip((int(v) for v in candidate_widths), (float(c) for c in cost_ms)),
        key=lambda item: item[0],
    )
    if any(v < 1 or c <= 0.0 for v, c in pairs):
        raise ValueError(f"candidate widths must be >= 1 and costs > 0, got {pairs}")
    widths = tuple(v for v, _ in pairs)
    costs = tuple(c for _, c in pairs)
    if len(set(widths)) != len(widths):
        raise ValueError(f"candidate_widths must be unique, got {candidate_widths}")

    n_nodes = int(reach_probs.shape[1])
    batch = int(reach_probs.shape[0])
    device = reach_probs.device
    rp = reach_probs.float().clamp(0.0, 1.0)
    prefix_draft = torch.cumsum(rp[:, 1:], dim=-1) if n_nodes > 1 else None

    expected_cols: list[torch.Tensor] = []
    for v in widths:
        if v <= 1 or prefix_draft is None:
            expected_cols.append(
                torch.ones((batch,), dtype=torch.float32, device=device)
            )
        else:
            col_idx = min(v, n_nodes) - 2
            expected_cols.append(1.0 + prefix_draft[:, col_idx])

    rate_cols = [exp_col * (1.0 / cost) for exp_col, cost in zip(expected_cols, costs)]
    expected_tokens = torch.stack(expected_cols, dim=-1)
    tok_per_ms = torch.stack(rate_cols, dim=-1)

    best_rate = rate_cols[0]
    optimal_budgets = torch.full(
        (batch,), min(widths[0], n_nodes), dtype=torch.int32, device=device
    )
    for v, rate in zip(widths[1:], rate_cols[1:]):
        better = rate > best_rate
        best_rate = torch.where(better, rate, best_rate)
        optimal_budgets = torch.where(
            better,
            torch.full_like(optimal_budgets, min(v, n_nodes)),
            optimal_budgets,
        )
    return optimal_budgets, expected_tokens, tok_per_ms


def truncate_draft_trees_batched(
    tree: DraftTreeBatch, budgets: torch.Tensor
) -> DraftTreeBatch:
    """Truncate best-first ``DraftTreeBatch`` cleanly to per-request prefix budgets on device."""
    n_nodes = int(tree.tokens.shape[1])
    device = tree.tokens.device
    bud = budgets.to(device=device, dtype=torch.int32).clamp(1, n_nodes)
    new_len = torch.minimum(tree.lengths.to(torch.int32), bud)
    keep = (
        torch.arange(n_nodes, device=device, dtype=torch.int32)[None, :]
        < new_len[:, None]
    )
    return DraftTreeBatch(
        tokens=torch.where(keep, tree.tokens, torch.zeros_like(tree.tokens)),
        parents=torch.where(keep, tree.parents, torch.full_like(tree.parents, -1)),
        depths=torch.where(keep, tree.depths, torch.full_like(tree.depths, -1)),
        positions=torch.where(
            keep, tree.positions, torch.full_like(tree.positions, -1)
        ),
        lengths=new_len,
        reach_probs=(
            None
            if tree.reach_probs is None
            else torch.where(keep, tree.reach_probs, torch.zeros_like(tree.reach_probs))
        ),
        selected_budget=bud,
        confidence_reach_probs=tree.confidence_reach_probs,
        confidence_depths=tree.confidence_depths,
    )


def build_best_first_trees_batched(
    scores: torch.Tensor,
    ids: torch.Tensor,
    roots: torch.Tensor,
    root_positions: torch.Tensor,
    *,
    max_budget: int = 16,
    budgets: torch.Tensor | None = None,
    max_odd_nodes: torch.Tensor | None = None,
    top1_log_bonus: float = 0.0,
    edge_log_bonus: float = 0.0,
    sizing_scores: torch.Tensor | None = None,
    candidate_widths: tuple[int, ...] | None = None,
    cost_ms: tuple[float, ...] | None = None,
    confidence_width: int | None = None,
) -> DraftTreeBatch:
    """Build deterministic FP64 best-first trees ``[B, max_budget]`` cleanly on GPU without host sync.

    When ``sizing_scores`` is provided (for example, unhedged LiteTree log-probabilities while
    ``scores`` carries Gumbel-hedged build scores), node ``reach_probs`` and cost-optimal width
    ``V*`` are computed from ``sizing_scores`` rather than the hedged build scores.

    When ``confidence_width`` exceeds ``max_budget``, a single best-first expansion up to
    ``confidence_width`` runs without extra kernel launches: because greedy best-first expansion
    preserves ``parent[i] < i``, the first ``max_budget`` nodes are identical to a direct
    ``max_budget`` tree, while ``confidence_reach_probs`` and ``confidence_depths`` expose all
    ``confidence_width`` nodes for full-depth survival confidence updates.
    """
    if scores.ndim != 4 or ids.ndim != 3:
        raise ValueError("Expected scores [B, D, K+1, K] and ids [B, D, K]")
    batch, rows, nslot, k = (int(x) for x in scores.shape)
    if batch < 1:
        raise ValueError(
            f"build_best_first_trees_batched requires batch >= 1, got {batch}"
        )
    if not 1 <= k <= 64:
        raise ValueError(
            f"build_best_first_trees_batched requires 1 <= K <= 64, got {k}"
        )
    if not 1 <= rows <= 64:
        raise ValueError(
            f"build_best_first_trees_batched requires 1 <= rows (depth) <= 64, got {rows}"
        )
    if nslot != k + 1 or tuple(ids.shape) != (batch, rows, k):
        raise ValueError("scores and ids geometry mismatch")
    if sizing_scores is not None and tuple(sizing_scores.shape) != tuple(scores.shape):
        raise ValueError(
            f"sizing_scores shape {tuple(sizing_scores.shape)} must match scores shape {tuple(scores.shape)}"
        )
    if max_odd_nodes is not None and int(max_odd_nodes.numel()) != batch:
        raise ValueError(
            f"max_odd_nodes must have {batch} elements, got {int(max_odd_nodes.numel())}"
        )
    if candidate_widths is not None and budgets is None and cost_ms is None:
        raise ValueError(
            "cost_ms must be provided explicitly when candidate_widths is specified"
        )
    if not 1 <= max_budget <= 64:
        raise ValueError(f"max_budget must be in [1, 64], got {max_budget}")
    conf_w = int(confidence_width) if confidence_width is not None else int(max_budget)
    if not 1 <= conf_w <= 64:
        raise ValueError(f"confidence_width must be in [1, 64], got {conf_w}")
    build_budget = max(int(max_budget), conf_w)
    wide_conf = build_budget > int(max_budget)
    device = scores.device

    if scores.is_cuda and ids.is_cuda:
        scores_c = scores.float().contiguous()
        raw_scores_c = (
            scores_c if sizing_scores is None else sizing_scores.float().contiguous()
        )
        ids_c = ids.to(torch.int64).contiguous()
        ranks = torch.empty_like(scores_c, dtype=torch.int32)
        ordered = torch.empty_like(scores_c, dtype=torch.float32)
        bs = max(16, triton.next_power_of_2(nslot))
        bc = max(16, triton.next_power_of_2(k))
        torch.library.wrap_triton(_lattice_sort_batched_kernel)[(batch, rows)](
            scores_c,
            ranks,
            ordered,
            ROWS=rows,
            K=k,
            NSLOT=nslot,
            BS=bs,
            BC=bc,
            TOP1_LOG_BONUS=float(top1_log_bonus),
            EDGE_LOG_BONUS=float(edge_log_bonus),
            num_warps=4,
        )
        fb = max(8, triton.next_power_of_2(build_budget))
        max_dep = min(rows, build_budget - 1)
        out_tokens = torch.empty(
            (batch, build_budget), dtype=torch.int64, device=device
        )
        out_parents = torch.empty(
            (batch, build_budget), dtype=torch.int32, device=device
        )
        out_depths = torch.empty(
            (batch, build_budget), dtype=torch.int32, device=device
        )
        out_positions = torch.empty(
            (batch, build_budget), dtype=torch.int64, device=device
        )
        out_lengths = torch.empty((batch,), dtype=torch.int32, device=device)
        out_reach = torch.empty(
            (batch, build_budget), dtype=torch.float32, device=device
        )
        roots_c = roots.to(torch.int64).contiguous()
        root_pos_c = root_positions.to(torch.int64).contiguous()
        dummy_i32 = roots_c.to(torch.int32)
        has_budgets = (budgets is not None) and (not wide_conf)
        budgets_arg = budgets.to(torch.int32).contiguous() if has_budgets else dummy_i32
        has_max_odd = max_odd_nodes is not None
        max_odd_arg = (
            max_odd_nodes.to(torch.int32).contiguous() if has_max_odd else dummy_i32
        )
        torch.library.wrap_triton(_lattice_tree_lazy_batched_kernel)[(batch,)](
            ranks,
            ordered,
            raw_scores_c,
            ids_c,
            roots_c,
            root_pos_c,
            budgets_arg,
            max_odd_arg,
            out_tokens,
            out_parents,
            out_depths,
            out_positions,
            out_lengths,
            out_reach,
            ROWS=rows,
            K=k,
            NSLOT=nslot,
            MAX_BUDGET=build_budget,
            VERIFY_BUDGET=int(max_budget),
            FB=fb,
            HAS_BUDGETS=has_budgets,
            HAS_MAX_ODD=has_max_odd,
            MAX_DEPTH=max_dep,
            num_warps=1,
        )
        if wide_conf:
            v_len = out_lengths.clamp(max=int(max_budget))
            tree = DraftTreeBatch(
                out_tokens[:, :max_budget].contiguous(),
                out_parents[:, :max_budget].contiguous(),
                out_depths[:, :max_budget].contiguous(),
                out_positions[:, :max_budget].contiguous(),
                v_len,
                reach_probs=out_reach[:, :max_budget].contiguous(),
                selected_budget=budgets.to(torch.int32)
                if budgets is not None
                else None,
                confidence_reach_probs=out_reach,
                confidence_depths=out_depths,
            )
            if budgets is not None:
                tree = truncate_draft_trees_batched(tree, budgets)
        else:
            tree = DraftTreeBatch(
                out_tokens,
                out_parents,
                out_depths,
                out_positions,
                out_lengths,
                reach_probs=out_reach,
                selected_budget=budgets.to(torch.int32)
                if budgets is not None
                else None,
                confidence_reach_probs=out_reach
                if confidence_width is not None
                else None,
                confidence_depths=out_depths if confidence_width is not None else None,
            )
        if candidate_widths is not None and budgets is None:
            assert cost_ms is not None
            opt_bud, _, _ = select_cost_optimal_tree_budget(
                tree.reach_probs,
                candidate_widths=candidate_widths,
                cost_ms=cost_ms,
            )
            return truncate_draft_trees_batched(tree, opt_bud)
        return tree

    # Exact CPU fallback matching Triton tie-breaking.
    out_tokens = torch.zeros((batch, build_budget), dtype=torch.int64, device=device)
    out_parents = torch.full(
        (batch, build_budget), -1, dtype=torch.int32, device=device
    )
    out_depths = torch.full((batch, build_budget), -1, dtype=torch.int32, device=device)
    out_positions = torch.full(
        (batch, build_budget), -1, dtype=torch.int64, device=device
    )
    out_lengths = torch.ones((batch,), dtype=torch.int32, device=device)
    out_reach = torch.zeros((batch, build_budget), dtype=torch.float32, device=device)
    raw_scores_list = (
        (scores if sizing_scores is None else sizing_scores).float().cpu().tolist()
    )
    adj = scores.float() + float(edge_log_bonus)
    adj = adj.clone()
    adj[..., 0] = adj[..., 0] + float(top1_log_bonus)
    c_idx = torch.arange(k, device=device, dtype=torch.int64)
    bits = adj.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    s32 = torch.where(bits >= 0x80000000, bits - 0x100000000, bits)
    o = torch.where(s32 >= 0, s32, s32 ^ 0x7FFFFFFF)
    key = o * 64 + (63 - c_idx)
    sorted_key, _ = torch.sort(key, dim=-1, descending=True)
    ranks = (63 - (sorted_key & 63)).to(torch.int32).cpu().tolist()
    o2 = torch.div(sorted_key, 64, rounding_mode="floor")
    o2_back = torch.where(o2 >= 0, o2, o2 ^ 0x7FFFFFFF)
    ordered = o2_back.to(torch.int32).contiguous().view(torch.float32).cpu().tolist()
    ids_list = ids.cpu().to(torch.int64).tolist()
    roots_list = roots.cpu().to(torch.int64).tolist()
    rpos_list = root_positions.cpu().to(torch.int64).tolist()
    bud_list = (
        [build_budget] * batch
        if (budgets is None or wide_conf)
        else [max(1, min(build_budget, int(v))) for v in budgets.cpu().tolist()]
    )
    odd_cap_list = (
        [build_budget] * batch
        if max_odd_nodes is None
        else [max(0, int(v)) for v in max_odd_nodes.cpu().tolist()]
    )

    neg_inf = -float("inf")
    for b in range(batch):
        bud = bud_list[b]
        odd_cap = odd_cap_list[b]
        rpos_b = rpos_list[b]
        out_tokens[b, 0] = roots_list[b]
        out_parents[b, 0] = -1
        out_depths[b, 0] = 0
        out_positions[b, 0] = rpos_b
        out_reach[b, 0] = 1.0
        odd_count = 1 if (rpos_b & 1) == 1 else 0
        sc = [neg_inf] * build_budget
        cum = [0.0] * build_budget
        raw_cum = [0.0] * build_budget
        r_arr = [0] * build_budget
        s_arr = [0] * build_budget
        p_arr = [0] * build_budget
        rk_arr = [0] * build_budget
        sc[0] = float(ordered[b][0][nslot - 1][0])
        rk_arr[0] = int(ranks[b][0][nslot - 1][0])
        s_arr[0] = nslot - 1
        actual = 1
        for node in range(1, bud):
            enforce_odd = node < int(max_budget)
            eff_sc = [
                sc[ei]
                if not (
                    enforce_odd
                    and ((rpos_b + r_arr[ei] + 1) & 1) == 1
                    and odd_count >= odd_cap
                )
                else neg_inf
                for ei in range(node)
            ]
            mx = max(eff_sc)
            if mx == neg_inf:
                break
            best_off = build_budget * k + k
            w_idx = 0
            for ei in range(node):
                if eff_sc[ei] == mx:
                    off = ei * k + rk_arr[ei]
                    if off < best_off:
                        best_off = off
                        w_idx = ei
            rank = rk_arr[w_idx]
            r_w, s_w, p_w, c_w = r_arr[w_idx], s_arr[w_idx], p_arr[w_idx], cum[w_idx]
            depth = r_w + 1
            node_raw_cum = raw_cum[w_idx] + float(raw_scores_list[b][r_w][s_w][rank])
            out_tokens[b, node] = ids_list[b][r_w][rank]
            out_parents[b, node] = w_idx
            out_depths[b, node] = depth
            out_positions[b, node] = rpos_b + depth
            out_reach[b, node] = (
                min(1.0, max(0.0, math.exp(node_raw_cum)))
                if node_raw_cum > -700.0
                else 0.0
            )
            if ((rpos_b + depth) & 1) == 1:
                odd_count += 1
            actual += 1
            nxt = p_w + 1
            if nxt < k:
                sc[w_idx] = c_w + float(ordered[b][r_w][s_w][nxt])
                rk_arr[w_idx] = int(ranks[b][r_w][s_w][nxt])
            else:
                sc[w_idx] = neg_inf
                rk_arr[w_idx] = 0
            p_arr[w_idx] = nxt
            if depth < rows:
                sc[node] = mx + float(ordered[b][depth][rank][0])
                rk_arr[node] = int(ranks[b][depth][rank][0])
            else:
                sc[node] = neg_inf
                rk_arr[node] = 0
            cum[node] = mx
            raw_cum[node] = node_raw_cum
            r_arr[node] = depth
            s_arr[node] = rank
            p_arr[node] = 0
        out_lengths[b] = actual
    if wide_conf:
        v_len = out_lengths.clamp(max=int(max_budget))
        tree = DraftTreeBatch(
            out_tokens[:, :max_budget].contiguous(),
            out_parents[:, :max_budget].contiguous(),
            out_depths[:, :max_budget].contiguous(),
            out_positions[:, :max_budget].contiguous(),
            v_len,
            reach_probs=out_reach[:, :max_budget].contiguous(),
            selected_budget=budgets.to(torch.int32) if budgets is not None else None,
            confidence_reach_probs=out_reach,
            confidence_depths=out_depths,
        )
        if budgets is not None:
            tree = truncate_draft_trees_batched(tree, budgets)
    else:
        tree = DraftTreeBatch(
            out_tokens,
            out_parents,
            out_depths,
            out_positions,
            out_lengths,
            reach_probs=out_reach,
            selected_budget=budgets.to(torch.int32) if budgets is not None else None,
            confidence_reach_probs=out_reach if confidence_width is not None else None,
            confidence_depths=out_depths if confidence_width is not None else None,
        )
    if candidate_widths is not None and budgets is None:
        assert cost_ms is not None
        opt_bud, _, _ = select_cost_optimal_tree_budget(
            tree.reach_probs,
            candidate_widths=candidate_widths,
            cost_ms=cost_ms,
        )
        return truncate_draft_trees_batched(tree, opt_bud)
    return tree


def run_shortlists_and_score_pipelined(
    vp_shortlist: PreparedVPMarkovShortlists,
    scorer: PreparedLiteTreeScorer,
    base_logits_shard: torch.Tensor,
    roots: torch.Tensor,
    hidden: torch.Tensor,
    *,
    auxiliary_stream: torch.cuda.Stream | None = None,
    auxiliary_stream_handle: int | None = None,
    temperatures: torch.Tensor | float | None = None,
    seeds: torch.Tensor | None = None,
    root_positions: torch.Tensor | None = None,
    hedge_w: float = 0.0,
    hedge_top_p: float = 0.95,
    root_state: LiteTreeRootState | None = None,
    hidden_state: LiteTreeHiddenState | None = None,
    precomputed_markov_d0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Overlap per-depth LiteTree scoring and Gumbel Hedge on ``auxiliary_stream`` behind VP shortlists.

    While the main stream runs ``vp_shortlist`` depth ``d`` (including its vocabulary-parallel
    AllGather), ``auxiliary_stream`` computes depth ``d - 1`` embeddings, ``Wu_Wv`` projection,
    bilinear scores, Markov bias, split-MLP, and depth ``d - 2`` neighbor lookahead + epilogue
    log-softmax + optional Gumbel Hedge using Heliopause-safe stream fork/join custom ops and
    ``order_barrier``.
    """
    if base_logits_shard.ndim != 3:
        raise ValueError(
            f"Expected base_logits_shard [{vp_shortlist.batch}, 1..{vp_shortlist.depth}, {vp_shortlist.local_vocab}], "
            f"got {tuple(base_logits_shard.shape)}"
        )
    batch, depth, local_v = (int(x) for x in base_logits_shard.shape)
    if (
        batch != vp_shortlist.batch
        or depth < 1
        or depth > vp_shortlist.depth
        or local_v != vp_shortlist.local_vocab
    ):
        raise ValueError(
            f"Expected base_logits_shard [{vp_shortlist.batch}, 1..{vp_shortlist.depth}, {vp_shortlist.local_vocab}], "
            f"got {tuple(base_logits_shard.shape)}"
        )
    if vp_shortlist.top_k != scorer.top_k or depth > scorer.depth:
        raise ValueError(
            f"Shortlist (K={vp_shortlist.top_k}, D={depth}) incompatible with LiteTree (K={scorer.top_k}, D={scorer.depth})"
        )
    scorer._validate_roots(roots, expected_batch=batch)
    if root_state is not None:
        scorer._validate_root_state(batch=batch, r_state=root_state)
    if hidden_state is None:
        scorer._validate_hidden(hidden, expected_batch=batch, expected_depth=depth)
    else:
        scorer._validate_hidden_state(batch=batch, depth=depth, h_state=hidden_state)

    fuse_hedge = bool(
        float(hedge_w) > 0.0 and seeds is not None and root_positions is not None
    )
    stream_handle: int | None = None
    if auxiliary_stream_handle is not None:
        stream_handle = auxiliary_stream_handle
    elif auxiliary_stream is not None:
        stream_handle = int(auxiliary_stream.cuda_stream)

    if stream_handle is None or not base_logits_shard.is_cuda:
        top_lp, top_ids = vp_shortlist(
            base_logits_shard,
            roots,
            temperatures=temperatures,
            precomputed_markov_d0=precomputed_markov_d0,
        )
        if fuse_hedge:
            assert seeds is not None and root_positions is not None
            unhedged, out_none, hedged = scorer.score_with_hedge(
                roots,
                hidden,
                top_lp,
                top_ids,
                seeds=seeds,
                root_positions=root_positions,
                hedge_w=float(hedge_w),
                hedge_top_p=float(hedge_top_p),
                temperatures=temperatures,
                root_state=root_state,
                hidden_state=hidden_state,
            )
            return top_lp, top_ids, unhedged, out_none, hedged
        unhedged, out_none = scorer.score(
            roots,
            hidden,
            top_lp,
            top_ids,
            root_state=root_state,
            hidden_state=hidden_state,
        )
        return top_lp, top_ids, unhedged, out_none, None

    device = base_logits_shard.device
    k = scorer.top_k
    slots = k + 1
    r = scorer.rank
    h_dim = int(scorer.embed_weight.shape[1])
    mlp_dim = int(scorer.config.mlp_dim)
    w = scorer.head
    roots64 = roots.to(device=device, dtype=torch.int64).reshape(batch).contiguous()

    pending_prep_outputs: list[torch.Tensor] = []
    pending_prep_reads: list[torch.Tensor] = []
    if root_state is None:
        r_state, _mk_d0_unused, pending_root = scorer.start_prepare_root(
            roots64,
            auxiliary_stream_handle=stream_handle,
            anchors=(base_logits_shard,),
        )
        pending_prep_outputs.extend(pending_root.outputs)
        pending_prep_reads.extend(pending_root.read_inputs)
    else:
        r_state = root_state
    if hidden_state is None:
        h_state, pending_hidden = scorer.start_prepare_hidden(
            hidden,
            auxiliary_stream_handle=stream_handle,
            anchors=(base_logits_shard,),
        )
        pending_prep_outputs.extend(pending_hidden.outputs)
        pending_prep_reads.extend(pending_hidden.read_inputs)
    else:
        h_state = hidden_state
    scorer._validate_scorer_states(
        batch=batch, depth=depth, r_state=r_state, h_state=h_state
    )

    has_temps = isinstance(temperatures, torch.Tensor)
    temps_t = (
        temperatures.to(device=device, dtype=torch.float32).reshape(batch).contiguous()
        if has_temps
        else roots64
    )
    fixed_temp = 1.0 if (has_temps or temperatures is None) else float(temperatures)
    sl_state = vp_shortlist._allocate_state(depth, device)
    out_lp = sl_state["out_lp"]
    out_ids = sl_state["out_ids"]
    assert out_lp is not None and out_ids is not None

    proj_dtype = torch.bfloat16 if scorer._bf16_projections else torch.float32
    wu_wv_proj = scorer._wu_wv_bf16 if scorer._bf16_projections else scorer._wu_wv
    wv_proj = scorer._wv_bf16 if scorer._bf16_projections else w["Wv.weight"]

    split_r, _, split_m, _ = _litetree_wave_splits(r, mlp_dim, slots)
    emb_buf = torch.empty((batch * k, h_dim), dtype=proj_dtype, device=device)
    proj_uv_buf = torch.empty((batch * k, 2 * r), dtype=proj_dtype, device=device)
    proj_v_buf = torch.empty((batch * k, r), dtype=proj_dtype, device=device)
    u_buf = torch.empty((batch, depth, k, r), dtype=torch.float32, device=device)
    tok_prior_buf = torch.empty((batch, depth, k), dtype=torch.float32, device=device)
    bilinear_buf = torch.empty(
        (batch, depth, split_r, slots, k), dtype=torch.float32, device=device
    )
    markov_bias_buf = (
        torch.empty((batch, depth, slots, k), dtype=torch.float32, device=device)
        if scorer._has_markov
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    none0_buf = torch.empty((batch, depth), dtype=torch.float32, device=device)
    mlp_out_buf = torch.empty(
        (batch, depth, split_m, slots, k + 2), dtype=torch.float32, device=device
    )
    out_scores = torch.empty(
        (batch, depth, slots, k), dtype=torch.float32, device=device
    )
    out_none = torch.empty((batch, depth, slots), dtype=torch.float32, device=device)
    out_hedged = (
        torch.empty((batch, depth, slots, k), dtype=torch.float32, device=device)
        if fuse_hedge
        else torch.empty((1,), dtype=torch.float32, device=device)
    )

    mk_embed_arg = (
        scorer.markov_embed
        if (scorer._has_markov and scorer.markov_embed is not None)
        else scorer._prior_w
    )
    mk_vals_arg = (
        scorer._mk_head_vals_u8
        if (scorer._has_markov and scorer._mk_head_vals_u8 is not None)
        else scorer._prior_w
    )
    mk_scale_arg = (
        scorer._mk_head_scale
        if (scorer._has_markov and scorer._mk_fp8 and scorer._mk_head_scale is not None)
        else scorer._prior_w
    )
    mk_gate_arg = (
        scorer.markov_gate_logits
        if (scorer._has_markov and scorer.markov_gate_logits is not None)
        else scorer._prior_w
    )
    has_mk_gate_logits = bool(
        scorer._has_markov and scorer.markov_gate_logits is not None
    )
    seeds_arg = (
        seeds.to(device=device, dtype=torch.int64).reshape(batch).contiguous()
        if fuse_hedge
        else roots64
    )
    rpos_arg = (
        root_positions.to(device=device, dtype=torch.int64).reshape(batch).contiguous()
        if fuse_hedge
        else roots64
    )
    aux_work_tensors = [
        emb_buf,
        proj_uv_buf,
        proj_v_buf,
        u_buf,
        tok_prior_buf,
        bilinear_buf,
        markov_bias_buf,
        none0_buf,
        mlp_out_buf,
        *pending_prep_outputs,
    ]
    if not fuse_hedge:
        aux_work_tensors.append(out_hedged)
    join_outputs = (
        [out_scores, out_none, out_hedged] if fuse_hedge else [out_scores, out_none]
    )
    aux_barrier_tensors = [*aux_work_tensors, *join_outputs]
    join_dep_candidates: list[torch.Tensor] = [
        *aux_work_tensors,
        *pending_prep_reads,
        r_state.roots,
        r_state.u_root,
        h_state.g_mix,
        h_state.gh_hp,
        h_state.mlp_h_term,
        out_lp,
        out_ids,
        roots64,
        temps_t,
        seeds_arg,
        rpos_arg,
    ]
    if scorer._has_markov:
        join_dep_candidates.extend(
            (mk_embed_arg, mk_vals_arg, mk_scale_arg, mk_gate_arg)
        )
    join_deps: list[torch.Tensor] = []
    seen_join_deps: set[int] = set()
    for dep in join_dep_candidates:
        if id(dep) not in seen_join_deps:
            seen_join_deps.add(id(dep))
            join_deps.append(dep)

    for d in range(depth):
        if d > 0:
            _litetree_pipelined_depth_step(
                d - 1,
                d - 2,
                False,
                depth,
                r_state.roots,
                r_state.u_root,
                h_state.g_mix,
                h_state.gh_hp,
                h_state.mlp_h_term,
                out_lp,
                out_ids,
                scorer.embed_weight,
                wu_wv_proj,
                wv_proj,
                scorer._prior_w,
                scorer._mlp0_lp_w_t,
                scorer._mlp0_prev_lp_w_t,
                scorer._mlp0_none_t,
                scorer._mlp0_slot_t,
                scorer._mlp0_parent_lp_t,
                scorer._mlp0_rank_t,
                scorer._mlp2_w,
                w["mlp.2.bias"],
                w["T"],
                scorer._prev_bias,
                scorer._next_bias,
                w["log_a"],
                w["bn"],
                w["eq"],
                mk_embed_arg,
                mk_vals_arg,
                mk_scale_arg,
                mk_gate_arg,
                seeds_arg,
                rpos_arg,
                temps_t,
                emb_buf,
                proj_uv_buf,
                proj_v_buf,
                u_buf,
                tok_prior_buf,
                bilinear_buf,
                markov_bias_buf,
                none0_buf,
                mlp_out_buf,
                out_scores,
                out_none,
                out_hedged,
                scorer._bf16_projections,
                scorer._has_markov,
                scorer._mk_fp8,
                has_mk_gate_logits,
                scorer._default_markov_gate,
                scorer._scale_r,
                fuse_hedge,
                float(hedge_w),
                float(hedge_top_p),
                has_temps,
                fixed_temp,
                stream_handle,
            )
            order_barrier(out_ids, aux_barrier_tensors)

        vp_shortlist._run_depth(
            d,
            depth,
            base_logits_shard,
            roots64,
            state=sl_state,
            has_temps=has_temps,
            temps_t=temps_t,
            fixed_temp=fixed_temp,
            precomputed_markov_d0=precomputed_markov_d0,
        )

    # Launch final depth body + trailing epilogues on auxiliary stream and join back to main stream.
    _litetree_pipelined_depth_step(
        depth - 1,
        depth - 2,
        True,
        depth,
        r_state.roots,
        r_state.u_root,
        h_state.g_mix,
        h_state.gh_hp,
        h_state.mlp_h_term,
        out_lp,
        out_ids,
        scorer.embed_weight,
        wu_wv_proj,
        wv_proj,
        scorer._prior_w,
        scorer._mlp0_lp_w_t,
        scorer._mlp0_prev_lp_w_t,
        scorer._mlp0_none_t,
        scorer._mlp0_slot_t,
        scorer._mlp0_parent_lp_t,
        scorer._mlp0_rank_t,
        scorer._mlp2_w,
        w["mlp.2.bias"],
        w["T"],
        scorer._prev_bias,
        scorer._next_bias,
        w["log_a"],
        w["bn"],
        w["eq"],
        mk_embed_arg,
        mk_vals_arg,
        mk_scale_arg,
        mk_gate_arg,
        seeds_arg,
        rpos_arg,
        temps_t,
        emb_buf,
        proj_uv_buf,
        proj_v_buf,
        u_buf,
        tok_prior_buf,
        bilinear_buf,
        markov_bias_buf,
        none0_buf,
        mlp_out_buf,
        out_scores,
        out_none,
        out_hedged,
        scorer._bf16_projections,
        scorer._has_markov,
        scorer._mk_fp8,
        has_mk_gate_logits,
        scorer._default_markov_gate,
        scorer._scale_r,
        fuse_hedge,
        float(hedge_w),
        float(hedge_top_p),
        has_temps,
        fixed_temp,
        stream_handle,
    )
    _litetree_join_stream(join_outputs, join_deps, stream_handle)
    return out_lp, out_ids, out_scores, out_none, (out_hedged if fuse_hedge else None)


class PreparedPipelinedShortlistLiteTree:
    """Dynamo/Heliopause-safe stateful wrapper binding a static auxiliary stream to VP shortlists + LiteTree."""

    def __init__(
        self,
        vp_shortlist: PreparedVPMarkovShortlists,
        scorer: PreparedLiteTreeScorer,
        *,
        auxiliary_stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.vp_shortlist = vp_shortlist
        self.scorer = scorer
        self._has_aux_stream = auxiliary_stream is not None
        self._stream_handle = (
            int(auxiliary_stream.cuda_stream) if auxiliary_stream is not None else 0
        )

    def __call__(
        self,
        base_logits_shard: torch.Tensor,
        roots: torch.Tensor,
        hidden: torch.Tensor,
        *,
        temperatures: torch.Tensor | float | None = None,
        seeds: torch.Tensor | None = None,
        root_positions: torch.Tensor | None = None,
        hedge_w: float = 0.0,
        hedge_top_p: float = 0.95,
        root_state: LiteTreeRootState | None = None,
        hidden_state: LiteTreeHiddenState | None = None,
        precomputed_markov_d0: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None
    ]:
        return run_shortlists_and_score_pipelined(
            self.vp_shortlist,
            self.scorer,
            base_logits_shard,
            roots,
            hidden,
            auxiliary_stream_handle=self._stream_handle
            if self._has_aux_stream
            else None,
            temperatures=temperatures,
            seeds=seeds,
            root_positions=root_positions,
            hedge_w=hedge_w,
            hedge_top_p=hedge_top_p,
            root_state=root_state,
            hidden_state=hidden_state,
            precomputed_markov_d0=precomputed_markov_d0,
        )


__all__ = [
    "DEFAULT_COST_OPTIMAL_WIDTHS",
    "DraftTreeBatch",
    "LiteTreeAuxPending",
    "LiteTreeConfig",
    "LiteTreeHiddenState",
    "LiteTreeRootState",
    "LiteTreeWeights",
    "MarkovFusionSidecar",
    "NONE_FLOOR",
    "PreparedLiteTreeScorer",
    "PreparedPipelinedShortlistLiteTree",
    "build_best_first_trees_batched",
    "compute_tree_depth_survival_confidence",
    "hedge_scores_batched",
    "run_shortlists_and_score_pipelined",
    "select_cost_optimal_tree_budget",
    "truncate_draft_trees_batched",
]
