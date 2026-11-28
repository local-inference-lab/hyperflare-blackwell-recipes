# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-materialization cross-pass message routing and fused loop message gates.

At the start of each repeated loop pass, the previous pass supplies two residual
blocks `(s0, s1)`. Normalizing them once yields BF16 `(n0, n1)` and FP32 `n1 - n0`.
For every core layer `l` and stream `s in {attn, k, v, mlp}`, the two-source
attention-residual weight is algebraically:

    p1[t, l, s] = sigmoid(dot(n1[t] - n0[t], q[l, s]))
    msg[t, l, s] = (1 - p1) * n0[t] + p1 * n1[t]

All `4 * core_layers` scalar probabilities compute in one small matrix multiply
and remain `[T, 4 * core_layers]` in memory. No `[T, H]` message tensor is
materialized to DRAM: the fused gate kernels reconstruct `msg` in registers from
`(n0, n1, p1)`.

For sliding-window Q/K/V decode/verify (`T <= 64`, power-of-two `rank >= 16`),
fused Tensor-Core Split-K Triton kernels read each gate weight once across the
batch, deterministically reduce FP32 partials, fuse `tanh` + cross-pass mixing,
and apply deterministic RMSNorm in 4 launches. Single-stream gates use the same
Tensor-Core Split-K path for `2 <= T <= 7`. Intermediate sizes (`T <= 256`) use
BF16 `F.linear` followed by fused mix+RMSNorm (and a single fused Q/K/V launch
on sliding loop layers). For prefill (`T > 256`), a three-stage zero-intermediate
Triton pipeline fuses RMSNorm + cross-pass message + down-projection directly
into `Z [T, R]` (eliminating `[T, 2H]` `cat_bf16`), fuses `Z @ [ForgetT, GainT]`
+ `tanh` + cross-pass mixing + deterministic partial sum-of-squares directly into
the BF16 output tensor, and applies RMSNorm scaling in place in L2 (sharing
`Hidden`, `N0`, `N1`, and `NormWeight` across Q/K/V on sliding loop layers).

Controller semantics follow Inkling2MessageController in vLLM PR #69028 at
b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0:
https://github.com/vllm-project/vllm/blob/b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0/vllm/models/inkling2/nvidia/loop.py
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.triton import launch_triton, prepare_triton

STREAMS = ("attn", "k", "v", "mlp")
_DECODE_FUSE_MAX_TOKENS = 64
_SINGLE_TC_MIN_TOKENS = 2
_SINGLE_TC_MAX_TOKENS = 7
_PREFILL_FUSE_MIN_TOKENS = 257

# Small-token norm-cat launches (`_norm_cat_from_cross_pass` and
# `_norm_cat_qkv_packed`) run one program per row *and* per role, so a
# one-token decode visit spreads its independent work over 2 or 3 thread blocks
# instead of leaving the card idle behind one block. Prefill shared-QKV kernels
# (`_norm_cat_qkv_shared_hidden` and `_gate_mix_rms_norm_qkv_shared`) stay
# single-block `(tokens, 1, 1)` to avoid extra HBM reads at large token counts.
NORM_CAT_ROLES = 2
NORM_CAT_QKV_PACKED_ROLES = 3

# A visit of at most this many rows computes its two rank projections with two
# launches instead of the prepared `F.linear` pair, whose split-K plan pays off
# as rows grow. Both projections of a one-token visit are narrow on one side
# (RANK rows of 2H, then 2H rows of RANK), so one launch per projection streams
# each gate weight once and reduces inside the program.
RANK_PROJECTION_MAX_TOKENS = 1
RANK_PROJECTION_RANKS_PER_PROGRAM = 1
RANK_PROJECTION_COLUMNS_PER_PROGRAM = 32
RANK_PROJECTION_BLOCK = 512


@triton.jit
def _prepare_cross_pass_sources(
    S0, S1, N0, N1, Diff,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """RMS-normalize the two previous-pass residual blocks once; emit BF16 `(n0, n1)` and FP32 `n1 - n0`."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    s0 = tl.load(S0 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n0 = s0 * tl.rsqrt(tl.sum(s0 * s0, 0) / HIDDEN + EPS)
    s1 = tl.load(S1 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n1 = s1 * tl.rsqrt(tl.sum(s1 * s1, 0) / HIDDEN + EPS)
    tl.store(N0 + row * HIDDEN + cols, n0.to(tl.bfloat16), valid)
    tl.store(N1 + row * HIDDEN + cols, n1.to(tl.bfloat16), valid)
    tl.store(Diff + row * HIDDEN + cols, n1 - n0, valid)


@triton.jit
def _norm_cat_from_cross_pass(
    Hidden, N0, N1, Probs, Out,
    STREAM_IDX: tl.constexpr, NUM_STREAMS: tl.constexpr,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Reconstruct `msg = (1-p1)*n0 + p1*n1` in registers, normalize both inputs, and store BF16 `[2H]`.

    Program `(row, 0)` normalizes the destination row, program `(row, 1)` the
    reconstructed cross-pass message of the same row; both write the bytes the
    single-block kernel wrote and the two roles share no store.
    """
    row = tl.program_id(0).to(tl.int64)
    role = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    if role == 0:
        h = tl.load(Hidden + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
        h_inv = tl.rsqrt(tl.sum(h * h, 0) / HIDDEN + EPS)
        tl.store(Out + row * (2 * HIDDEN) + cols, (h * h_inv).to(tl.bfloat16), valid)
    else:
        p1 = tl.load(Probs + row * NUM_STREAMS + STREAM_IDX).to(tl.float32)
        n0 = tl.load(N0 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
        n1 = tl.load(N1 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
        m = (1.0 - p1) * n0 + p1 * n1
        m_inv = tl.rsqrt(tl.sum(m * m, 0) / HIDDEN + EPS)
        tl.store(Out + row * (2 * HIDDEN) + HIDDEN + cols, (m * m_inv).to(tl.bfloat16), valid)


@triton.jit
def _norm_cat_qkv_shared_hidden(
    Hidden, N0, N1, Probs, OutQ, OutK, OutV,
    BASE_STREAM: tl.constexpr, NUM_STREAMS: tl.constexpr,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Fused Q/K/V norm-cat for sliding loop layers where Q, K, and V share one `Hidden` tensor."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    h = tl.load(Hidden + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    nh = (h * tl.rsqrt(tl.sum(h * h, 0) / HIDDEN + EPS)).to(tl.bfloat16)
    n0 = tl.load(N0 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n1 = tl.load(N1 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    base = row * (2 * HIDDEN)
    prob_base = row * NUM_STREAMS + BASE_STREAM

    pq = tl.load(Probs + prob_base).to(tl.float32)
    mq = (1.0 - pq) * n0 + pq * n1
    nmq = (mq * tl.rsqrt(tl.sum(mq * mq, 0) / HIDDEN + EPS)).to(tl.bfloat16)
    tl.store(OutQ + base + cols, nh, valid)
    tl.store(OutQ + base + HIDDEN + cols, nmq, valid)

    pk = tl.load(Probs + prob_base + 1).to(tl.float32)
    mk = (1.0 - pk) * n0 + pk * n1
    nmk = (mk * tl.rsqrt(tl.sum(mk * mk, 0) / HIDDEN + EPS)).to(tl.bfloat16)
    tl.store(OutK + base + cols, nh, valid)
    tl.store(OutK + base + HIDDEN + cols, nmk, valid)

    pv = tl.load(Probs + prob_base + 2).to(tl.float32)
    mv = (1.0 - pv) * n0 + pv * n1
    nmv = (mv * tl.rsqrt(tl.sum(mv * mv, 0) / HIDDEN + EPS)).to(tl.bfloat16)
    tl.store(OutV + base + cols, nh, valid)
    tl.store(OutV + base + HIDDEN + cols, nmv, valid)


@triton.jit
def _gate_mix_rms_norm_from_cross_pass(
    Hidden, N0, N1, Probs, ForgetGain, NormWeight, Out,
    STREAM_IDX: tl.constexpr, NUM_STREAMS: tl.constexpr,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Apply `(1 - tanh(f)) * hidden + tanh(g) * msg` and weighted RMSNorm directly to BF16."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    h = tl.load(Hidden + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    p1 = tl.load(Probs + row * NUM_STREAMS + STREAM_IDX).to(tl.float32)
    n0 = tl.load(N0 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n1 = tl.load(N1 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    m = (1.0 - p1) * n0 + p1 * n1

    fg_base = ForgetGain + row * (2 * HIDDEN)
    forget = tl.extra.cuda.libdevice.tanh(tl.load(fg_base + cols, valid, other=0.0).to(tl.float32))
    gain = tl.extra.cuda.libdevice.tanh(tl.load(fg_base + HIDDEN + cols, valid, other=0.0).to(tl.float32))
    mixed = (1.0 - forget) * h + gain * m
    inv = tl.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
    gamma = tl.load(NormWeight + cols, valid, other=0.0).to(tl.float32)
    tl.store(Out + row * HIDDEN + cols, (mixed * inv * gamma).to(tl.bfloat16), valid)


@triton.jit
def _gate_mix_rms_norm_qkv_shared(
    Hidden, N0, N1, Probs, FG_Q, FG_K, FG_V, NormWeight, OutQ, OutK, OutV,
    BASE_STREAM: tl.constexpr, NUM_STREAMS: tl.constexpr,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Fused Q/K/V gate-mix+RMSNorm reading `Hidden`, `N0`, `N1`, and `NormWeight` once."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    h = tl.load(Hidden + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n0 = tl.load(N0 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n1 = tl.load(N1 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    gamma = tl.load(NormWeight + cols, valid, other=0.0).to(tl.float32)
    pbase = row * NUM_STREAMS + BASE_STREAM
    fg_off = row * (2 * HIDDEN)
    out_off = row * HIDDEN

    pq = tl.load(Probs + pbase).to(tl.float32)
    mq = (1.0 - pq) * n0 + pq * n1
    fq = tl.extra.cuda.libdevice.tanh(tl.load(FG_Q + fg_off + cols, valid, other=0.0).to(tl.float32))
    gq = tl.extra.cuda.libdevice.tanh(tl.load(FG_Q + fg_off + HIDDEN + cols, valid, other=0.0).to(tl.float32))
    xq = (1.0 - fq) * h + gq * mq
    inv_q = tl.rsqrt(tl.sum(xq * xq, 0) / HIDDEN + EPS)
    tl.store(OutQ + out_off + cols, (xq * inv_q * gamma).to(tl.bfloat16), valid)

    pk = tl.load(Probs + pbase + 1).to(tl.float32)
    mk = (1.0 - pk) * n0 + pk * n1
    fk = tl.extra.cuda.libdevice.tanh(tl.load(FG_K + fg_off + cols, valid, other=0.0).to(tl.float32))
    gk = tl.extra.cuda.libdevice.tanh(tl.load(FG_K + fg_off + HIDDEN + cols, valid, other=0.0).to(tl.float32))
    xk = (1.0 - fk) * h + gk * mk
    inv_k = tl.rsqrt(tl.sum(xk * xk, 0) / HIDDEN + EPS)
    tl.store(OutK + out_off + cols, (xk * inv_k * gamma).to(tl.bfloat16), valid)

    pv = tl.load(Probs + pbase + 2).to(tl.float32)
    mv = (1.0 - pv) * n0 + pv * n1
    fv = tl.extra.cuda.libdevice.tanh(tl.load(FG_V + fg_off + cols, valid, other=0.0).to(tl.float32))
    gv = tl.extra.cuda.libdevice.tanh(tl.load(FG_V + fg_off + HIDDEN + cols, valid, other=0.0).to(tl.float32))
    xv = (1.0 - fv) * h + gv * mv
    inv_v = tl.rsqrt(tl.sum(xv * xv, 0) / HIDDEN + EPS)
    tl.store(OutV + out_off + cols, (xv * inv_v * gamma).to(tl.bfloat16), valid)


@triton.jit
def _norm_down_prefill(
    Hidden, N0, N1, Probs, DownW, Z,
    STREAM_IDX: tl.constexpr, NUM_STREAMS: tl.constexpr,
    T: tl.constexpr, HIDDEN: tl.constexpr, RANK: tl.constexpr, EPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Single-pass fused RMSNorm + cross-pass msg + Down projection -> Z [T, R] (zero cat_bf16 DRAM)."""
    pid_m = tl.program_id(0)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < T
    rows_i64 = rows.to(tl.int64)
    p1 = tl.load(Probs + rows_i64 * NUM_STREAMS + STREAM_IDX, mask=rmask, other=0.0).to(tl.float32)[:, None]
    p0 = 1.0 - p1
    r_offs = tl.arange(0, RANK)

    sum_h2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sum_m2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_h = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)
    acc_m = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)

    for k0 in range(0, HIDDEN, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        kmask = k_offs < HIDDEN
        mask = rmask[:, None] & kmask[None, :]
        h = tl.load(Hidden + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        n0 = tl.load(N0 + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        n1 = tl.load(N1 + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        m = p0 * n0 + p1 * n1
        sum_h2 += tl.sum(h * h, axis=1)
        sum_m2 += tl.sum(m * m, axis=1)
        wh = tl.load(DownW + r_offs[:, None] * (2 * HIDDEN) + k_offs[None, :], mask=kmask[None, :], other=0.0)
        wm = tl.load(DownW + r_offs[:, None] * (2 * HIDDEN) + HIDDEN + k_offs[None, :], mask=kmask[None, :], other=0.0)
        acc_h = tl.dot(h.to(tl.bfloat16), tl.trans(wh), acc_h)
        acc_m = tl.dot(m.to(tl.bfloat16), tl.trans(wm), acc_m)

    h_inv = tl.rsqrt(sum_h2 / HIDDEN + EPS)[:, None]
    m_inv = tl.rsqrt(sum_m2 / HIDDEN + EPS)[:, None]
    z = (acc_h * h_inv + acc_m * m_inv).to(tl.bfloat16)
    tl.store(Z + rows_i64[:, None] * RANK + r_offs[None, :], z, mask=rmask[:, None])


@triton.jit
def _norm_down_qkv_prefill(
    Hidden, N0, N1, Probs, DownQ, DownK, DownV, ZQ, ZK, ZV,
    BASE_STREAM: tl.constexpr, NUM_STREAMS: tl.constexpr,
    T: tl.constexpr, HIDDEN: tl.constexpr, RANK: tl.constexpr, EPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Co-scheduled 3-CTA-per-row-tile Q/K/V norm+down sharing Hidden/N0/N1 in L2 with zero cat_bf16."""
    s = tl.program_id(0)
    pid_m = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < T
    rows_i64 = rows.to(tl.int64)
    p1 = tl.load(Probs + rows_i64 * NUM_STREAMS + BASE_STREAM + s, mask=rmask, other=0.0).to(tl.float32)[:, None]
    p0 = 1.0 - p1
    r_offs = tl.arange(0, RANK)
    dw_ptr = DownQ if s == 0 else (DownK if s == 1 else DownV)
    z_ptr = ZQ if s == 0 else (ZK if s == 1 else ZV)

    sum_h2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sum_m2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_h = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)
    acc_m = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)

    for k0 in range(0, HIDDEN, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        kmask = k_offs < HIDDEN
        mask = rmask[:, None] & kmask[None, :]
        h = tl.load(Hidden + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        n0 = tl.load(N0 + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        n1 = tl.load(N1 + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        m = p0 * n0 + p1 * n1
        sum_h2 += tl.sum(h * h, axis=1)
        sum_m2 += tl.sum(m * m, axis=1)
        wh = tl.load(dw_ptr + r_offs[:, None] * (2 * HIDDEN) + k_offs[None, :], mask=kmask[None, :], other=0.0)
        wm = tl.load(dw_ptr + r_offs[:, None] * (2 * HIDDEN) + HIDDEN + k_offs[None, :], mask=kmask[None, :], other=0.0)
        acc_h = tl.dot(h.to(tl.bfloat16), tl.trans(wh), acc_h)
        acc_m = tl.dot(m.to(tl.bfloat16), tl.trans(wm), acc_m)

    h_inv = tl.rsqrt(sum_h2 / HIDDEN + EPS)[:, None]
    m_inv = tl.rsqrt(sum_m2 / HIDDEN + EPS)[:, None]
    z = (acc_h * h_inv + acc_m * m_inv).to(tl.bfloat16)
    tl.store(z_ptr + rows_i64[:, None] * RANK + r_offs[None, :], z, mask=rmask[:, None])


@triton.jit
def _fused_fg_mix_bf16_sumsq(
    Hidden, N0, N1, Probs, Z, ForgetT, GainT, OutBF16, PartSumSq,
    STREAM_IDX: tl.constexpr, NUM_STREAMS: tl.constexpr,
    T: tl.constexpr, HIDDEN: tl.constexpr, RANK: tl.constexpr,
    NUM_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """2D Tensor-Core FG+mix writing L2-resident BF16 output + deterministic partial sum_sq [T, NUM_N]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < T
    cmask = cols < HIDDEN
    mask = rmask[:, None] & cmask[None, :]
    rows_i64 = rows.to(tl.int64)

    r_offs = tl.arange(0, RANK)
    z = tl.load(Z + rows_i64[:, None] * RANK + r_offs[None, :], mask=rmask[:, None], other=0.0)
    wf = tl.load(ForgetT + r_offs[:, None] * HIDDEN + cols[None, :], mask=cmask[None, :], other=0.0)
    wg = tl.load(GainT + r_offs[:, None] * HIDDEN + cols[None, :], mask=cmask[None, :], other=0.0)
    f = tl.extra.cuda.libdevice.tanh(tl.dot(z, wf, out_dtype=tl.float32))
    g = tl.extra.cuda.libdevice.tanh(tl.dot(z, wg, out_dtype=tl.float32))

    p1 = tl.load(Probs + rows_i64 * NUM_STREAMS + STREAM_IDX, mask=rmask, other=0.0).to(tl.float32)[:, None]
    h = tl.load(Hidden + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s0 = tl.load(N0 + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(N1 + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    mixed = (1.0 - f) * h + g * ((1.0 - p1) * s0 + p1 * s1)
    psq = tl.sum(tl.where(cmask[None, :], mixed * mixed, 0.0), axis=1)
    tl.store(PartSumSq + rows_i64 * NUM_N + pid_n, psq, mask=rmask)
    tl.store(OutBF16 + rows_i64[:, None] * HIDDEN + cols[None, :], mixed.to(tl.bfloat16), mask=mask)


@triton.jit
def _fused_fg_mix_qkv_bf16_sumsq(
    Hidden, N0, N1, Probs, ZQ, ZK, ZV,
    FQ, GQ, FK, GK, FV, GV,
    OQ, OK, OV, SQ, SK, SV,
    BASE_STREAM: tl.constexpr, NUM_STREAMS: tl.constexpr,
    T: tl.constexpr, HIDDEN: tl.constexpr, RANK: tl.constexpr,
    NUM_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Shared-QKV 2D tiled FG+mix reading Hidden, N0, N1 once for Q, K, and V."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < T
    cmask = cols < HIDDEN
    mask = rmask[:, None] & cmask[None, :]
    rows_i64 = rows.to(tl.int64)
    r_offs = tl.arange(0, RANK)

    h = tl.load(Hidden + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s0 = tl.load(N0 + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(N1 + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    pbase = rows_i64 * NUM_STREAMS + BASE_STREAM
    z_off = rows_i64[:, None] * RANK + r_offs[None, :]
    w_off = r_offs[:, None] * HIDDEN + cols[None, :]
    o_off = rows_i64[:, None] * HIDDEN + cols[None, :]

    z = tl.load(ZQ + z_off, mask=rmask[:, None], other=0.0)
    f = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(FQ + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    g = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(GQ + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    p = tl.load(Probs + pbase + 0, mask=rmask, other=0.0).to(tl.float32)[:, None]
    mx = (1.0 - f) * h + g * ((1.0 - p) * s0 + p * s1)
    tl.store(SQ + rows_i64 * NUM_N + pid_n, tl.sum(tl.where(cmask[None, :], mx * mx, 0.0), axis=1), mask=rmask)
    tl.store(OQ + o_off, mx.to(tl.bfloat16), mask=mask)

    z = tl.load(ZK + z_off, mask=rmask[:, None], other=0.0)
    f = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(FK + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    g = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(GK + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    p = tl.load(Probs + pbase + 1, mask=rmask, other=0.0).to(tl.float32)[:, None]
    mx = (1.0 - f) * h + g * ((1.0 - p) * s0 + p * s1)
    tl.store(SK + rows_i64 * NUM_N + pid_n, tl.sum(tl.where(cmask[None, :], mx * mx, 0.0), axis=1), mask=rmask)
    tl.store(OK + o_off, mx.to(tl.bfloat16), mask=mask)

    z = tl.load(ZV + z_off, mask=rmask[:, None], other=0.0)
    f = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(FV + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    g = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(GV + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    p = tl.load(Probs + pbase + 2, mask=rmask, other=0.0).to(tl.float32)[:, None]
    mx = (1.0 - f) * h + g * ((1.0 - p) * s0 + p * s1)
    tl.store(SV + rows_i64 * NUM_N + pid_n, tl.sum(tl.where(cmask[None, :], mx * mx, 0.0), axis=1), mask=rmask)
    tl.store(OV + o_off, mx.to(tl.bfloat16), mask=mask)


@triton.jit
def _scale_from_sumsq_inplace(
    OutBF16, PartSumSq, NormW,
    T: tl.constexpr, HIDDEN: tl.constexpr, EPS: tl.constexpr, NUM_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_N_POW2: tl.constexpr,
):
    """In-place BF16 RMSNorm scaling from deterministic partial sum_sq (L2-resident, zero copy)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < T
    cmask = cols < HIDDEN
    mask = rmask[:, None] & cmask[None, :]
    rows_i64 = rows.to(tl.int64)
    n_offs = tl.arange(0, NUM_N_POW2)
    psq = tl.load(PartSumSq + rows_i64[:, None] * NUM_N + n_offs[None, :],
                  mask=rmask[:, None] & (n_offs[None, :] < NUM_N), other=0.0)
    inv = tl.rsqrt(tl.sum(psq, axis=1) / HIDDEN + EPS)[:, None]
    gamma = tl.load(NormW + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
    x = tl.load(OutBF16 + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    tl.store(OutBF16 + rows_i64[:, None] * HIDDEN + cols[None, :], (x * inv * gamma).to(tl.bfloat16), mask=mask)


@triton.jit
def _scale_qkv_from_sumsq_inplace(
    OQ, OK, OV, SQ, SK, SV, NormW,
    T: tl.constexpr, HIDDEN: tl.constexpr, EPS: tl.constexpr, NUM_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_N_POW2: tl.constexpr,
):
    """Fused in-place BF16 RMSNorm scaling for Q, K, and V sharing NormW."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < T
    cmask = cols < HIDDEN
    mask = rmask[:, None] & cmask[None, :]
    rows_i64 = rows.to(tl.int64)
    n_offs = tl.arange(0, NUM_N_POW2)
    nmask = rmask[:, None] & (n_offs[None, :] < NUM_N)
    gamma = tl.load(NormW + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
    off = rows_i64[:, None] * HIDDEN + cols[None, :]
    soff = rows_i64[:, None] * NUM_N + n_offs[None, :]

    inv = tl.rsqrt(tl.sum(tl.load(SQ + soff, mask=nmask, other=0.0), axis=1) / HIDDEN + EPS)[:, None]
    tl.store(OQ + off, (tl.load(OQ + off, mask=mask, other=0.0).to(tl.float32) * inv * gamma).to(tl.bfloat16), mask=mask)

    inv = tl.rsqrt(tl.sum(tl.load(SK + soff, mask=nmask, other=0.0), axis=1) / HIDDEN + EPS)[:, None]
    tl.store(OK + off, (tl.load(OK + off, mask=mask, other=0.0).to(tl.float32) * inv * gamma).to(tl.bfloat16), mask=mask)

    inv = tl.rsqrt(tl.sum(tl.load(SV + soff, mask=nmask, other=0.0), axis=1) / HIDDEN + EPS)[:, None]
    tl.store(OV + off, (tl.load(OV + off, mask=mask, other=0.0).to(tl.float32) * inv * gamma).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=("base_stream",))
def _norm_cat_qkv_packed(
    Hidden, N0, N1, Probs, Out3, base_stream,
    NUM_STREAMS: tl.constexpr, T: tl.constexpr, HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Pack Q/K/V `[nh, nm]` inputs into BF16 `[3, T, 2*H]`, one program per stream.

    Program `(row, 0..2)` packs one controller stream, so the launch spreads the
    three streams over three thread blocks and each program writes exactly the
    bytes the single-block kernel wrote for that stream.
    """
    row = tl.program_id(0).to(tl.int64)
    stream = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    h = tl.load(Hidden + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    h_inv = tl.rsqrt(tl.sum(h * h, 0) / HIDDEN + EPS)
    nh = (h * h_inv).to(tl.bfloat16)

    n0 = tl.load(N0 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n1 = tl.load(N1 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    p1 = tl.load(Probs + row * NUM_STREAMS + base_stream + stream).to(tl.float32)
    m = (1.0 - p1) * n0 + p1 * n1
    m_inv = tl.rsqrt(tl.sum(m * m, 0) / HIDDEN + EPS)
    nm = (m * m_inv).to(tl.bfloat16)
    out_base = Out3 + (stream * T + row) * (2 * HIDDEN)
    tl.store(out_base + cols, nh, valid)
    tl.store(out_base + HIDDEN + cols, nm, valid)


@triton.jit
def _down_qkv_splitk_tc(
    Cat3, DownQ, DownK, DownV, ZPart,
    T: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Single-weight-read Tensor-Core Split-K Q/K/V down-projection -> FP32 partials `[3, SPLIT_K, T, R]`."""
    s = tl.program_id(0).to(tl.int64)
    pid_r = tl.program_id(1)
    sk = tl.program_id(2)

    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < T
    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < R

    w_ptr = DownQ if s == 0 else (DownK if s == 1 else DownV)
    cat_base = Cat3 + s * (T * K)

    k_per_split = tl.cdiv(K, SPLIT_K)
    k_start = sk * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < k_end
        x = tl.load(cat_base + m_offs[:, None].to(tl.int64) * K + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptr + r_offs[:, None].to(tl.int64) * K + k_offs[None, :],
                    mask=r_mask[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

    out_base = ZPart + (s * SPLIT_K + sk.to(tl.int64)) * (T * R)
    tl.store(out_base + m_offs[:, None].to(tl.int64) * R + r_offs[None, :],
             acc, mask=m_mask[:, None] & r_mask[None, :])


@triton.jit(do_not_specialize=("base_stream",))
def _fg_mix_qkv_reduce_tc(
    Hidden, N0, N1, Probs, ZPart, FQ, FK, FV, GQ, GK, GV, Mixed3, base_stream,
    NUM_STREAMS: tl.constexpr, T: tl.constexpr, HIDDEN: tl.constexpr, RANK: tl.constexpr,
    SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Deterministic Split-K reduction + single-weight-read Tensor-Core forget/gain + cross-pass mix."""
    s = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)

    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < T
    r_offs = tl.arange(0, RANK)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    cmask = cols < HIDDEN

    z_acc = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)
    z_base = ZPart + s * (SPLIT_K * T * RANK)
    for sk in tl.static_range(SPLIT_K):
        z_acc += tl.load(z_base + sk * (T * RANK) + m_offs[:, None].to(tl.int64) * RANK + r_offs[None, :],
                         mask=m_mask[:, None], other=0.0)
    z_bf = z_acc.to(tl.bfloat16)

    wf_ptr = FQ if s == 0 else (FK if s == 1 else FV)
    wg_ptr = GQ if s == 0 else (GK if s == 1 else GV)
    wf = tl.load(wf_ptr + r_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :], mask=cmask[None, :], other=0.0)
    wg = tl.load(wg_ptr + r_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :], mask=cmask[None, :], other=0.0)

    f = tl.extra.cuda.libdevice.tanh(tl.dot(z_bf, wf, out_dtype=tl.float32))
    g = tl.extra.cuda.libdevice.tanh(tl.dot(z_bf, wg, out_dtype=tl.float32))

    p1 = tl.load(Probs + m_offs.to(tl.int64) * NUM_STREAMS + base_stream + s, mask=m_mask, other=0.0).to(tl.float32)[:, None]
    mask2 = m_mask[:, None] & cmask[None, :]
    h = tl.load(Hidden + m_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :], mask=mask2, other=0.0).to(tl.float32)
    s0 = tl.load(N0 + m_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :], mask=mask2, other=0.0).to(tl.float32)
    s1 = tl.load(N1 + m_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :], mask=mask2, other=0.0).to(tl.float32)
    mixed = (1.0 - f) * h + g * ((1.0 - p1) * s0 + p1 * s1)
    tl.store(Mixed3 + s * (T * HIDDEN) + m_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :],
             mixed.to(tl.bfloat16), mask=mask2)


@triton.jit
def _down_single_splitk_tc(
    Cat, Down, ZPart,
    T: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Single-weight-read Tensor-Core Split-K single-stream down-projection -> FP32 partials `[SPLIT_K, T, R]`."""
    pid_r = tl.program_id(0)
    sk = tl.program_id(1)
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < T
    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < R

    k_per_split = tl.cdiv(K, SPLIT_K)
    k_start = sk * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < k_end
        x = tl.load(Cat + m_offs[:, None].to(tl.int64) * K + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(Down + r_offs[:, None].to(tl.int64) * K + k_offs[None, :],
                    mask=r_mask[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

    out_base = ZPart + sk.to(tl.int64) * (T * R)
    tl.store(out_base + m_offs[:, None].to(tl.int64) * R + r_offs[None, :],
             acc, mask=m_mask[:, None] & r_mask[None, :])


@triton.jit(do_not_specialize=("stream_idx",))
def _fg_mix_single_reduce_tc(
    Hidden, N0, N1, Probs, ZPart, ForgetT, GainT, MixedOut, stream_idx,
    NUM_STREAMS: tl.constexpr, T: tl.constexpr, HIDDEN: tl.constexpr, RANK: tl.constexpr,
    SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Deterministic Split-K reduction + single-weight-read Tensor-Core forget/gain + mix for one stream."""
    pid_n = tl.program_id(0)
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < T
    r_offs = tl.arange(0, RANK)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    cmask = cols < HIDDEN

    z_acc = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        z_acc += tl.load(ZPart + sk * (T * RANK) + m_offs[:, None].to(tl.int64) * RANK + r_offs[None, :],
                         mask=m_mask[:, None], other=0.0)
    z_bf = z_acc.to(tl.bfloat16)

    wf = tl.load(ForgetT + r_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :], mask=cmask[None, :], other=0.0)
    wg = tl.load(GainT + r_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :], mask=cmask[None, :], other=0.0)

    f = tl.extra.cuda.libdevice.tanh(tl.dot(z_bf, wf, out_dtype=tl.float32))
    g = tl.extra.cuda.libdevice.tanh(tl.dot(z_bf, wg, out_dtype=tl.float32))

    p1 = tl.load(Probs + m_offs.to(tl.int64) * NUM_STREAMS + stream_idx, mask=m_mask, other=0.0).to(tl.float32)[:, None]
    mask2 = m_mask[:, None] & cmask[None, :]
    h = tl.load(Hidden + m_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :], mask=mask2, other=0.0).to(tl.float32)
    s0 = tl.load(N0 + m_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :], mask=mask2, other=0.0).to(tl.float32)
    s1 = tl.load(N1 + m_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :], mask=mask2, other=0.0).to(tl.float32)
    mixed = (1.0 - f) * h + g * ((1.0 - p1) * s0 + p1 * s1)
    tl.store(MixedOut + m_offs[:, None].to(tl.int64) * HIDDEN + cols[None, :],
             mixed.to(tl.bfloat16), mask=mask2)


@triton.jit
def _rmsnorm_rows_det(
    Mixed, NormW, Out,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Deterministic FP32 weighted RMSNorm per row (`enable_fp_fusion=False`)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    x = tl.load(Mixed + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / HIDDEN + EPS)
    w = tl.load(NormW + cols, valid, other=0.0).to(tl.float32)
    tl.store(Out + row * HIDDEN + cols, (x * inv * w).to(tl.bfloat16), valid)


@triton.jit
def _rank_projection_down(
    Cat, Down, Z,
    HIDDEN: tl.constexpr, RANK: tl.constexpr, RANKS_PER_PROGRAM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The first rank projection of one row: `Z[r] = sum_c Cat[c] * Down[r, c]` in BF16.

    `Down` is the packed `[RANK, 2H]` gate weight of a visit, `Cat` the BF16
    `[2H]` norm-cat row a previous launch stored, and `Z` the BF16 `[RANK]` row
    the second projection of the visit reads. Every program computes
    `RANKS_PER_PROGRAM` rows of `Z` and reduces the inner product in FP32 inside
    the program, so the launch spreads over the card instead of running one block
    per row.
    """
    ranks = tl.program_id(0) * RANKS_PER_PROGRAM + tl.arange(0, RANKS_PER_PROGRAM)
    row = tl.program_id(1).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid_ranks = ranks < RANK
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    accumulator = tl.zeros((RANKS_PER_PROGRAM, BLOCK), tl.float32)
    for start in range(0, HIDDEN, BLOCK):
        offsets = start + columns
        valid = offsets < HIDDEN
        cat = tl.load(Cat + row * HIDDEN + offsets, valid, other=0.0).to(tl.float32)
        weight = tl.load(Down + ranks[:, None] * HIDDEN + offsets[None, :],
                         valid_ranks[:, None] & valid[None, :], other=0.0).to(tl.float32)
        accumulator += weight * cat[None, :]
    tl.store(Z + row * RANK + ranks, tl.sum(accumulator, 1).to(tl.bfloat16), valid_ranks)


@triton.jit
def _rank_projection_gate(
    Z, ForgetGain, Out,
    COLUMNS: tl.constexpr, RANK: tl.constexpr, COLUMNS_PER_PROGRAM: tl.constexpr,
    BLOCK_RANK: tl.constexpr,
):
    """The second rank projection of one row: `Out[j] = sum_r Z[r] * ForgetGain[j, r]`.

    `ForgetGain` is the persistent `[2H, RANK]` gate weight, `Z` the BF16
    `[RANK]` row the first projection of the visit stored, and `Out` the BF16
    `[2H]` forget/gain row the gate-mix launch of the visit consumes. The weight
    tile is persistent, so a program fetches it before its programmatic
    dependency wait; `Z` is the predecessor's output and is read after it.
    """
    columns = tl.program_id(0) * COLUMNS_PER_PROGRAM + tl.arange(0, COLUMNS_PER_PROGRAM)
    row = tl.program_id(1).to(tl.int64)
    ranks = tl.arange(0, BLOCK_RANK)
    valid_columns = columns < COLUMNS
    valid_ranks = ranks < RANK
    weight = tl.load(ForgetGain + columns[:, None] * RANK + ranks[None, :],
                     valid_columns[:, None] & valid_ranks[None, :], other=0.0).to(tl.float32)
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    z = tl.load(Z + row * RANK + ranks, valid_ranks, other=0.0).to(tl.float32)
    tl.store(Out + row * COLUMNS + columns,
             tl.sum(weight * z[None, :], 1).to(tl.bfloat16), valid_columns)


@weight_container(("down", "forget_gain", "forget_t", "gain_t"))
@dataclass(frozen=True)
class GateWeights:
    """Packed BF16 controller weights: `down [R, 2H]`, `forget_gain [2H, R]`, and transposed `[R, H]`."""

    down: torch.Tensor
    forget_gain: torch.Tensor
    forget_t: torch.Tensor
    gain_t: torch.Tensor


@weight_container(("q", "k", "v", "mlp"))
@dataclass(frozen=True)
class LayerControllers:
    q: GateWeights
    k: GateWeights
    v: GateWeights
    mlp: GateWeights



def _validate_gate_weights(weights: GateWeights, *, hidden: int, device, expected_rank: int | None = None) -> int:
    rank = weights.down.shape[0]
    if expected_rank is not None and rank != expected_rank:
        raise ValueError(f"loop message gate ranks must match across Q/K/V, got {rank} vs {expected_rank}")
    if (weights.down.shape != (rank, 2 * hidden)
            or weights.forget_gain.shape != (2 * hidden, rank)
            or weights.forget_t.shape != (rank, hidden)
            or weights.gain_t.shape != (rank, hidden)):
        raise ValueError("loop message gate weights do not match hidden size and gate rank")
    for tensor in (weights.down, weights.forget_gain, weights.forget_t, weights.gain_t):
        if tensor.dtype != torch.bfloat16 or tensor.device != device or not tensor.is_contiguous():
            raise ValueError("loop message gate weights must be contiguous BF16 tensors on the target device")
    return rank


class PreparedCrossPassRouter:
    """Normalizes the two previous-pass blocks once and computes all `4 * core_layers` scalar weights."""

    def __init__(self, queries_all: torch.Tensor | None = None, *, tokens: int, hidden: int, eps: float,
                 queries_all_t: torch.Tensor | None = None, examples=None):
        if queries_all_t is not None:
            if queries_all_t.ndim != 2 or queries_all_t.dtype != torch.float32 or queries_all_t.shape[0] != hidden:
                raise ValueError("transposed cross-pass queries must be FP32 [hidden, 4 * core_layers]")
            self.queries_all_t = queries_all_t
            self.num_streams = queries_all_t.shape[1]
            device = queries_all_t.device
        else:
            if queries_all is None or queries_all.ndim != 2 or queries_all.dtype != torch.float32 or queries_all.shape[1] != hidden:
                raise ValueError("cross-pass queries must be FP32 [4 * core_layers, hidden]")
            self.queries_all_t = queries_all.t().contiguous()
            self.num_streams = queries_all.shape[0]
            device = queries_all.device
        self.tokens, self.hidden, self.eps = tokens, hidden, eps
        declarations = {} if examples is None else examples

        def example(role, shape, dtype=torch.float32):
            return declaration_tensor(declarations, "inkling.cross_pass." + role, shape, dtype, device)

        s0 = example("s0", (tokens, hidden), torch.bfloat16)
        s1 = example("s1", (tokens, hidden), torch.bfloat16)
        n0 = example("n0_bf16", (tokens, hidden), torch.bfloat16)
        n1 = example("n1_bf16", (tokens, hidden), torch.bfloat16)
        diff = example("diff", (tokens, hidden), torch.float32)
        block = triton.next_power_of_2(hidden)
        self._prep_opts = dict(HIDDEN=hidden, EPS=eps, BLOCK=block, num_warps=8, enable_fp_fusion=False)
        self._prep_compiled = prepare_triton(
            _prepare_cross_pass_sources, (s0, s1, n0, n1, diff), (tokens, 1, 1), **self._prep_opts
        ).compiled

    def __call__(self, s0: torch.Tensor, s1: torch.Tensor):
        device = s0.device
        n0 = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        n1 = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        diff = torch.empty((self.tokens, self.hidden), dtype=torch.float32, device=device)
        launch_triton(
            _prepare_cross_pass_sources, self._prep_compiled,
            (s0, s1, n0, n1, diff), (self.tokens, 1, 1), **self._prep_opts,
        )
        probs = torch.sigmoid(diff @ self.queries_all_t)
        return n0, n1, probs


class PreparedMessageGate:
    """Fused cross-pass message gate and downstream weighted RMSNorm."""

    def __init__(self, weights: GateWeights, norm_weight: torch.Tensor, *,
                 stream_idx: int, num_streams: int, tokens: int, hidden: int, eps: float,
                 examples=None):
        device = weights.down.device
        rank = _validate_gate_weights(weights, hidden=hidden, device=device)
        if norm_weight.shape != (hidden,) or norm_weight.dtype != torch.bfloat16:
            raise ValueError("loop message gate requires a BF16 downstream RMSNorm weight")
        self.tokens, self.hidden, self.rank, self.eps = tokens, hidden, rank, eps
        self.stream_idx, self.num_streams = stream_idx, num_streams
        self.down_w = weights.down
        self.fg_w = weights.forget_gain
        self.forget_t, self.gain_t = weights.forget_t, weights.gain_t
        self.norm_weight = norm_weight
        self.use_tiled_fg = tokens >= _PREFILL_FUSE_MIN_TOKENS
        self.use_single_tc = (
            _SINGLE_TC_MIN_TOKENS <= tokens <= _SINGLE_TC_MAX_TOKENS
            and rank >= 16 and (rank & (rank - 1)) == 0 and hidden >= 16
        )
        if self.use_tiled_fg and (rank <= 0 or (rank & (rank - 1)) != 0):
            raise ValueError(f"fused prefill message gate requires a power-of-two rank, got {rank}")
        declarations = {} if examples is None else examples

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(declarations, "inkling.gate." + role, shape, dtype, device)

        fp32_h = example("fp32_h", (tokens, hidden), torch.float32)
        bf16_n0 = example("bf16_n0", (tokens, hidden), torch.bfloat16)
        bf16_n1 = example("bf16_n1", (tokens, hidden), torch.bfloat16)
        probs = example("probs", (tokens, num_streams), torch.float32)
        z_bf16 = example("z_bf16", (tokens, rank), torch.bfloat16)
        out_bf16 = example("out_bf16", (tokens, hidden), torch.bfloat16)

        block = triton.next_power_of_2(hidden)
        self._norm_cat_compiled = None
        if not self.use_tiled_fg:
            cat_bf16 = example("cat_bf16", (tokens, 2 * hidden), torch.bfloat16)
            self._norm_cat_opts = dict(
                STREAM_IDX=stream_idx, NUM_STREAMS=num_streams,
                HIDDEN=hidden, EPS=eps, BLOCK=block, num_warps=8, enable_fp_fusion=False,
            )
            self._norm_cat_compiled = prepare_triton(
                _norm_cat_from_cross_pass, (fp32_h, bf16_n0, bf16_n1, probs, cat_bf16),
                (tokens, NORM_CAT_ROLES, 1), **self._norm_cat_opts,
            ).compiled

        self._norm_down_prefill_compiled = None
        self._tiled_compiled = None
        self._scale_compiled = None
        self._mix_norm_compiled = None
        self._down_decode_compiled = None
        self._fg_decode_compiled = None
        self._norm_decode_compiled = None

        # A visit of at most `RANK_PROJECTION_MAX_TOKENS` rows computes the two
        # rank projections itself, so it spends two launches on them instead of
        # the three the prepared `F.linear` pair takes.
        self._rank_compiled = None
        self._gate_projection_compiled = None
        self._decode_projection = tokens <= RANK_PROJECTION_MAX_TOKENS
        if self._decode_projection:
            fg_bf16 = example("fg_bf16", (tokens, 2 * hidden), torch.bfloat16)
            self._rank_grid = (triton.cdiv(rank, RANK_PROJECTION_RANKS_PER_PROGRAM), tokens, 1)
            self._rank_opts = dict(
                HIDDEN=2 * hidden, RANK=rank,
                RANKS_PER_PROGRAM=RANK_PROJECTION_RANKS_PER_PROGRAM,
                BLOCK=RANK_PROJECTION_BLOCK, num_warps=4, launch_pdl=True,
            )
            self._rank_compiled = prepare_triton(
                _rank_projection_down, (cat_bf16, self.down_w, z_bf16), self._rank_grid,
                **self._rank_opts,
            ).compiled
            self._gate_projection_grid = (
                triton.cdiv(2 * hidden, RANK_PROJECTION_COLUMNS_PER_PROGRAM), tokens, 1)
            self._gate_projection_opts = dict(
                COLUMNS=2 * hidden, RANK=rank,
                COLUMNS_PER_PROGRAM=RANK_PROJECTION_COLUMNS_PER_PROGRAM,
                BLOCK_RANK=triton.next_power_of_2(rank), num_warps=4, launch_pdl=True,
            )
            self._gate_projection_compiled = prepare_triton(
                _rank_projection_gate, (z_bf16, self.fg_w, fg_bf16), self._gate_projection_grid,
                **self._gate_projection_opts,
            ).compiled
        if self.use_tiled_fg:
            bm_nd, bk_nd = 64, 64
            self._norm_down_grid = (triton.cdiv(tokens, bm_nd), 1, 1)
            self._norm_down_opts = dict(
                STREAM_IDX=stream_idx, NUM_STREAMS=num_streams,
                T=tokens, HIDDEN=hidden, RANK=rank, EPS=eps,
                BLOCK_M=bm_nd, BLOCK_K=bk_nd, num_warps=4, num_stages=2,
            )
            self._norm_down_prefill_compiled = prepare_triton(
                _norm_down_prefill,
                (fp32_h, bf16_n0, bf16_n1, probs, self.down_w, z_bf16),
                self._norm_down_grid, **self._norm_down_opts,
            ).compiled

            bm, bn = 32, 128
            num_n = triton.cdiv(hidden, bn)
            self._num_n = num_n
            part_sumsq = example("part_sumsq", (tokens, num_n), torch.float32)
            self._tiled_grid = (triton.cdiv(tokens, bm), num_n, 1)
            self._tiled_opts = dict(
                STREAM_IDX=stream_idx, NUM_STREAMS=num_streams,
                T=tokens, HIDDEN=hidden, RANK=rank, NUM_N=num_n,
                BLOCK_M=bm, BLOCK_N=bn, num_warps=4, num_stages=2,
            )
            self._tiled_compiled = prepare_triton(
                _fused_fg_mix_bf16_sumsq,
                (fp32_h, bf16_n0, bf16_n1, probs, z_bf16, self.forget_t, self.gain_t, out_bf16, part_sumsq),
                self._tiled_grid, **self._tiled_opts,
            ).compiled
            self._scale_grid = (triton.cdiv(tokens, 32), num_n, 1)
            self._scale_opts = dict(
                T=tokens, HIDDEN=hidden, EPS=eps, NUM_N=num_n,
                BLOCK_M=32, BLOCK_N=bn, NUM_N_POW2=triton.next_power_of_2(num_n),
                num_warps=4, enable_fp_fusion=False,
            )
            self._scale_compiled = prepare_triton(
                _scale_from_sumsq_inplace, (out_bf16, part_sumsq, norm_weight),
                self._scale_grid, **self._scale_opts,
            ).compiled
        elif self.use_single_tc:
            mixed_bf16 = example("mixed_bf16", (tokens, hidden), torch.bfloat16)
            k_dim = 2 * hidden
            sk = 18 if (k_dim % 18 == 0 and k_dim >= 18 * 64) else min(8, max(1, k_dim // 64))
            bm = max(16, triton.next_power_of_2(tokens))
            br = min(32, rank)
            bk = min(64, max(16, triton.next_power_of_2(k_dim)))
            bn = 64 if hidden >= 64 else 16
            self._single_split_k = sk
            z_part = example("z_part", (sk, tokens, rank), torch.float32)
            self._down_decode_grid = (triton.cdiv(rank, br), sk, 1)
            self._down_decode_opts = dict(
                T=tokens, K=k_dim, R=rank, SPLIT_K=sk, BLOCK_M=bm, BLOCK_R=br, BLOCK_K=bk, num_warps=4,
            )
            self._down_decode_compiled = prepare_triton(
                _down_single_splitk_tc, (cat_bf16, self.down_w, z_part),
                self._down_decode_grid, **self._down_decode_opts,
            ).compiled
            self._fg_decode_grid = (triton.cdiv(hidden, bn), 1, 1)
            self._fg_decode_opts = dict(
                NUM_STREAMS=num_streams, T=tokens, HIDDEN=hidden, RANK=rank,
                SPLIT_K=sk, BLOCK_M=bm, BLOCK_N=bn, num_warps=4,
            )
            self._fg_decode_compiled = prepare_triton(
                _fg_mix_single_reduce_tc,
                (fp32_h, bf16_n0, bf16_n1, probs, z_part, self.forget_t, self.gain_t, mixed_bf16, stream_idx),
                self._fg_decode_grid, **self._fg_decode_opts,
            ).compiled
            self._norm_decode_opts = dict(HIDDEN=hidden, EPS=eps, BLOCK=block, num_warps=8, enable_fp_fusion=False)
            self._norm_decode_compiled = prepare_triton(
                _rmsnorm_rows_det, (mixed_bf16, norm_weight, out_bf16),
                (tokens, 1, 1), **self._norm_decode_opts,
            ).compiled
        else:
            fg_bf16 = example("fg_bf16", (tokens, 2 * hidden), torch.bfloat16)
            self._mix_norm_opts = dict(
                STREAM_IDX=stream_idx, NUM_STREAMS=num_streams,
                HIDDEN=hidden, EPS=eps, BLOCK=block, num_warps=8, enable_fp_fusion=False,
            )
            self._mix_norm_compiled = prepare_triton(
                _gate_mix_rms_norm_from_cross_pass,
                (fp32_h, bf16_n0, bf16_n1, probs, fg_bf16, norm_weight, out_bf16),
                (tokens, 1, 1), **self._mix_norm_opts,
            ).compiled

    def project_rank(self, cat_bf16: torch.Tensor) -> torch.Tensor:
        """Return the BF16 forget/gain row of a cat row.

        A visit of at most `RANK_PROJECTION_MAX_TOKENS` rows runs the two prepared
        rank projections, which round the rank row to BF16 between them exactly
        where the `F.linear` pair does; a wider visit returns the pair.
        """
        if not self._decode_projection:
            return F.linear(F.linear(cat_bf16, self.down_w), self.fg_w)
        z = torch.empty((self.tokens, self.rank), dtype=torch.bfloat16, device=cat_bf16.device)
        fg = torch.empty((self.tokens, 2 * self.hidden), dtype=torch.bfloat16,
                         device=cat_bf16.device)
        launch_triton(_rank_projection_down, self._rank_compiled, (cat_bf16, self.down_w, z),
                      self._rank_grid, **self._rank_opts)
        launch_triton(_rank_projection_gate, self._gate_projection_compiled,
                      (z, self.fg_w, fg), self._gate_projection_grid,
                      **self._gate_projection_opts)
        return fg

    def compute_fg(self, cat_bf16: torch.Tensor) -> torch.Tensor:
        return self.project_rank(cat_bf16)

    def apply_with_cat(self, hidden: torch.Tensor, cat_bf16: torch.Tensor,
                       n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        device = hidden.device
        out = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        if self.use_tiled_fg:
            z = F.linear(cat_bf16, self.down_w)
            part_sumsq = torch.empty((self.tokens, self._num_n), dtype=torch.float32, device=device)
            launch_triton(
                _fused_fg_mix_bf16_sumsq, self._tiled_compiled,
                (hidden, n0, n1, probs, z, self.forget_t, self.gain_t, out, part_sumsq),
                self._tiled_grid, **self._tiled_opts,
            )
            launch_triton(
                _scale_from_sumsq_inplace, self._scale_compiled,
                (out, part_sumsq, self.norm_weight),
                self._scale_grid, **self._scale_opts,
            )
            return out
        if self.use_single_tc:
            mixed = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
            z_part = torch.empty((self._single_split_k, self.tokens, self.rank), dtype=torch.float32, device=device)
            launch_triton(
                _down_single_splitk_tc, self._down_decode_compiled,
                (cat_bf16, self.down_w, z_part), self._down_decode_grid, **self._down_decode_opts,
            )
            launch_triton(
                _fg_mix_single_reduce_tc, self._fg_decode_compiled,
                (hidden, n0, n1, probs, z_part, self.forget_t, self.gain_t, mixed, self.stream_idx),
                self._fg_decode_grid, **self._fg_decode_opts,
            )
            launch_triton(
                _rmsnorm_rows_det, self._norm_decode_compiled,
                (mixed, self.norm_weight, out), (self.tokens, 1, 1), **self._norm_decode_opts,
            )
            return out
        fg = self.project_rank(cat_bf16)
        launch_triton(
            _gate_mix_rms_norm_from_cross_pass, self._mix_norm_compiled,
            (hidden, n0, n1, probs, fg, self.norm_weight, out),
            (self.tokens, 1, 1), **self._mix_norm_opts,
        )
        return out

    def __call__(self, hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        if self.use_tiled_fg:
            device = hidden.device
            z = torch.empty((self.tokens, self.rank), dtype=torch.bfloat16, device=device)
            launch_triton(
                _norm_down_prefill, self._norm_down_prefill_compiled,
                (hidden, n0, n1, probs, self.down_w, z),
                self._norm_down_grid, **self._norm_down_opts,
            )
            out = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
            part_sumsq = torch.empty((self.tokens, self._num_n), dtype=torch.float32, device=device)
            launch_triton(
                _fused_fg_mix_bf16_sumsq, self._tiled_compiled,
                (hidden, n0, n1, probs, z, self.forget_t, self.gain_t, out, part_sumsq),
                self._tiled_grid, **self._tiled_opts,
            )
            launch_triton(
                _scale_from_sumsq_inplace, self._scale_compiled,
                (out, part_sumsq, self.norm_weight),
                self._scale_grid, **self._scale_opts,
            )
            return out
        cat_bf16 = torch.empty((self.tokens, 2 * self.hidden), dtype=torch.bfloat16, device=hidden.device)
        launch_triton(
            _norm_cat_from_cross_pass, self._norm_cat_compiled,
            (hidden, n0, n1, probs, cat_bf16), (self.tokens, NORM_CAT_ROLES, 1),
            **self._norm_cat_opts,
        )
        return self.apply_with_cat(hidden, cat_bf16, n0, n1, probs)


class PreparedSharedQKVNormCat:
    """Computes Q, K, and V `[nh, nm]` inputs and fused decode/prefill gate-mix in minimal Triton launches."""

    def __init__(self, norm_weight: torch.Tensor, *, base_stream: int, num_streams: int,
                 tokens: int, hidden: int, eps: float, device, examples=None,
                 gates: tuple[GateWeights, GateWeights, GateWeights] | None = None):
        self.tokens, self.hidden = tokens, hidden
        self.base_stream = base_stream
        self.norm_weight = norm_weight
        if gates is not None:
            if len(gates) != 3:
                raise ValueError(f"PreparedSharedQKVNormCat requires 3 GateWeights (Q, K, V), got {len(gates)}")
            rank = _validate_gate_weights(gates[0], hidden=hidden, device=device)
            _validate_gate_weights(gates[1], hidden=hidden, device=device, expected_rank=rank)
            _validate_gate_weights(gates[2], hidden=hidden, device=device, expected_rank=rank)
        else:
            rank = 0
        self.gates = gates
        self.rank = rank
        self.use_fused_decode = (
            gates is not None
            and 1 <= tokens <= _DECODE_FUSE_MAX_TOKENS
            and rank >= 16 and (rank & (rank - 1)) == 0 and hidden >= 16
        )
        self.use_fused_prefill = (
            gates is not None
            and tokens >= _PREFILL_FUSE_MIN_TOKENS
            and rank > 0 and (rank & (rank - 1)) == 0
        )
        self.use_fused_mix = tokens < _PREFILL_FUSE_MIN_TOKENS and not self.use_fused_decode
        declarations = {} if examples is None else examples

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(declarations, "inkling.qkv_cat." + role, shape, dtype, device)

        fp32_h = example("fp32_h", (tokens, hidden), torch.float32)
        bf16_n0 = example("bf16_n0", (tokens, hidden), torch.bfloat16)
        bf16_n1 = example("bf16_n1", (tokens, hidden), torch.bfloat16)
        probs = example("probs", (tokens, num_streams), torch.float32)
        block = triton.next_power_of_2(hidden)

        self._compiled = None
        self._mix_compiled = None
        self._packed_cat_compiled = None
        self._qkv_down_compiled = None
        self._qkv_fg_compiled = None
        self._qkv_norm_compiled = None
        self._prefill_nd_compiled = None
        self._prefill_fg_compiled = None
        self._prefill_sc_compiled = None

        if self.use_fused_decode:
            gq, gk, gv = gates
            cat3 = example("cat3", (3, tokens, 2 * hidden), torch.bfloat16)
            m3 = example("m3", (3, tokens, hidden), torch.bfloat16)
            o3 = example("o3", (3, tokens, hidden), torch.bfloat16)
            self._packed_cat_opts = dict(
                NUM_STREAMS=num_streams, T=tokens, HIDDEN=hidden, EPS=eps,
                BLOCK=block, num_warps=8, enable_fp_fusion=False,
            )
            self._packed_cat_compiled = prepare_triton(
                _norm_cat_qkv_packed, (fp32_h, bf16_n0, bf16_n1, probs, cat3, base_stream),
                (tokens, NORM_CAT_QKV_PACKED_ROLES, 1), **self._packed_cat_opts,
            ).compiled

            k_dim = 2 * hidden
            sk = 9 if (k_dim % 9 == 0 and k_dim >= 9 * 64) else min(8, max(1, k_dim // 64))
            bm = max(16, triton.next_power_of_2(tokens))
            br = min(32, rank)
            bk = min(64, max(16, triton.next_power_of_2(k_dim)))
            bn = 64 if hidden >= 64 else 16
            self._qkv_split_k = sk
            z3_part = example("z3_part", (3, sk, tokens, rank), torch.float32)
            self._qkv_down_grid = (3, triton.cdiv(rank, br), sk)
            self._qkv_down_opts = dict(
                T=tokens, K=k_dim, R=rank, SPLIT_K=sk, BLOCK_M=bm, BLOCK_R=br, BLOCK_K=bk, num_warps=4,
            )
            self._qkv_down_compiled = prepare_triton(
                _down_qkv_splitk_tc, (cat3, gq.down, gk.down, gv.down, z3_part),
                self._qkv_down_grid, **self._qkv_down_opts,
            ).compiled
            self._qkv_fg_grid = (3, triton.cdiv(hidden, bn), 1)
            self._qkv_fg_opts = dict(
                NUM_STREAMS=num_streams, T=tokens, HIDDEN=hidden, RANK=rank,
                SPLIT_K=sk, BLOCK_M=bm, BLOCK_N=bn, num_warps=4,
            )
            self._qkv_fg_compiled = prepare_triton(
                _fg_mix_qkv_reduce_tc,
                (fp32_h, bf16_n0, bf16_n1, probs, z3_part,
                 gq.forget_t, gk.forget_t, gv.forget_t, gq.gain_t, gk.gain_t, gv.gain_t, m3, base_stream),
                self._qkv_fg_grid, **self._qkv_fg_opts,
            ).compiled
            self._qkv_norm_opts = dict(HIDDEN=hidden, EPS=eps, BLOCK=block, num_warps=8, enable_fp_fusion=False)
            self._qkv_norm_compiled = prepare_triton(
                _rmsnorm_rows_det, (m3, norm_weight, o3),
                (3 * tokens, 1, 1), **self._qkv_norm_opts,
            ).compiled
            return

        if self.use_fused_prefill:
            gq, gk, gv = gates
            zq = example("pref_zq", (tokens, rank), torch.bfloat16)
            zk = example("pref_zk", (tokens, rank), torch.bfloat16)
            zv = example("pref_zv", (tokens, rank), torch.bfloat16)
            oq = example("pref_oq", (tokens, hidden), torch.bfloat16)
            ok = example("pref_ok", (tokens, hidden), torch.bfloat16)
            ov = example("pref_ov", (tokens, hidden), torch.bfloat16)
            bm_nd, bk_nd = 64, 64
            self._prefill_nd_grid = (3, triton.cdiv(tokens, bm_nd), 1)
            self._prefill_nd_opts = dict(
                BASE_STREAM=base_stream, NUM_STREAMS=num_streams,
                T=tokens, HIDDEN=hidden, RANK=rank, EPS=eps,
                BLOCK_M=bm_nd, BLOCK_K=bk_nd, num_warps=4, num_stages=2,
            )
            self._prefill_nd_compiled = prepare_triton(
                _norm_down_qkv_prefill,
                (fp32_h, bf16_n0, bf16_n1, probs, gq.down, gk.down, gv.down, zq, zk, zv),
                self._prefill_nd_grid, **self._prefill_nd_opts,
            ).compiled
            bm_fg, bn_fg = 32, 128
            num_n = triton.cdiv(hidden, bn_fg)
            self._prefill_num_n = num_n
            sq = example("pref_sq", (tokens, num_n), torch.float32)
            sk = example("pref_sk", (tokens, num_n), torch.float32)
            sv = example("pref_sv", (tokens, num_n), torch.float32)
            self._prefill_fg_grid = (triton.cdiv(tokens, bm_fg), num_n, 1)
            self._prefill_fg_opts = dict(
                BASE_STREAM=base_stream, NUM_STREAMS=num_streams,
                T=tokens, HIDDEN=hidden, RANK=rank, NUM_N=num_n,
                BLOCK_M=bm_fg, BLOCK_N=bn_fg, num_warps=4, num_stages=2,
            )
            self._prefill_fg_compiled = prepare_triton(
                _fused_fg_mix_qkv_bf16_sumsq,
                (fp32_h, bf16_n0, bf16_n1, probs, zq, zk, zv,
                 gq.forget_t, gq.gain_t, gk.forget_t, gk.gain_t, gv.forget_t, gv.gain_t,
                 oq, ok, ov, sq, sk, sv),
                self._prefill_fg_grid, **self._prefill_fg_opts,
            ).compiled
            self._prefill_sc_grid = (triton.cdiv(tokens, 32), num_n, 1)
            self._prefill_sc_opts = dict(
                T=tokens, HIDDEN=hidden, EPS=eps, NUM_N=num_n,
                BLOCK_M=32, BLOCK_N=bn_fg, NUM_N_POW2=triton.next_power_of_2(num_n),
                num_warps=4, enable_fp_fusion=False,
            )
            self._prefill_sc_compiled = prepare_triton(
                _scale_qkv_from_sumsq_inplace,
                (oq, ok, ov, sq, sk, sv, norm_weight),
                self._prefill_sc_grid, **self._prefill_sc_opts,
            ).compiled
            return

        self._opts = dict(
            BASE_STREAM=base_stream, NUM_STREAMS=num_streams,
            HIDDEN=hidden, EPS=eps, BLOCK=block, num_warps=8, enable_fp_fusion=False,
        )
        out_q = example("out_q", (tokens, 2 * hidden), torch.bfloat16)
        out_k = example("out_k", (tokens, 2 * hidden), torch.bfloat16)
        out_v = example("out_v", (tokens, 2 * hidden), torch.bfloat16)
        self._compiled = prepare_triton(
            _norm_cat_qkv_shared_hidden, (fp32_h, bf16_n0, bf16_n1, probs, out_q, out_k, out_v),
            (tokens, 1, 1), **self._opts,
        ).compiled
        if self.use_fused_mix:
            fg_q = example("fg_q", (tokens, 2 * hidden), torch.bfloat16)
            fg_k = example("fg_k", (tokens, 2 * hidden), torch.bfloat16)
            fg_v = example("fg_v", (tokens, 2 * hidden), torch.bfloat16)
            oq = example("mix_oq", (tokens, hidden), torch.bfloat16)
            ok = example("mix_ok", (tokens, hidden), torch.bfloat16)
            ov = example("mix_ov", (tokens, hidden), torch.bfloat16)
            self._mix_compiled = prepare_triton(
                _gate_mix_rms_norm_qkv_shared,
                (fp32_h, bf16_n0, bf16_n1, probs, fg_q, fg_k, fg_v, norm_weight, oq, ok, ov),
                (tokens, 1, 1), **self._opts,
            ).compiled

    def apply_fused_prefill(self, hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor):
        if not self.use_fused_prefill:
            raise RuntimeError("apply_fused_prefill requires use_fused_prefill=True (gates provided, T >= 257, power-of-two rank)")
        device = hidden.device
        gq, gk, gv = self.gates
        zq = torch.empty((self.tokens, self.rank), dtype=torch.bfloat16, device=device)
        zk = torch.empty((self.tokens, self.rank), dtype=torch.bfloat16, device=device)
        zv = torch.empty((self.tokens, self.rank), dtype=torch.bfloat16, device=device)
        launch_triton(
            _norm_down_qkv_prefill, self._prefill_nd_compiled,
            (hidden, n0, n1, probs, gq.down, gk.down, gv.down, zq, zk, zv),
            self._prefill_nd_grid, **self._prefill_nd_opts,
        )
        oq = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        ok = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        ov = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        sq = torch.empty((self.tokens, self._prefill_num_n), dtype=torch.float32, device=device)
        sk = torch.empty((self.tokens, self._prefill_num_n), dtype=torch.float32, device=device)
        sv = torch.empty((self.tokens, self._prefill_num_n), dtype=torch.float32, device=device)
        launch_triton(
            _fused_fg_mix_qkv_bf16_sumsq, self._prefill_fg_compiled,
            (hidden, n0, n1, probs, zq, zk, zv,
             gq.forget_t, gq.gain_t, gk.forget_t, gk.gain_t, gv.forget_t, gv.gain_t,
             oq, ok, ov, sq, sk, sv),
            self._prefill_fg_grid, **self._prefill_fg_opts,
        )
        launch_triton(
            _scale_qkv_from_sumsq_inplace, self._prefill_sc_compiled,
            (oq, ok, ov, sq, sk, sv, self.norm_weight),
            self._prefill_sc_grid, **self._prefill_sc_opts,
        )
        return oq, ok, ov

    def forward_fused(self, hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor):
        """Run fused 4-launch Q/K/V Tensor-Core Split-K message gate + RMSNorm."""
        if not self.use_fused_decode:
            raise RuntimeError("forward_fused requires use_fused_decode=True (gates provided, T <= 64, power-of-two rank >= 16)")
        device = hidden.device
        gq, gk, gv = self.gates
        cat3 = torch.empty((3, self.tokens, 2 * self.hidden), dtype=torch.bfloat16, device=device)
        launch_triton(
            _norm_cat_qkv_packed, self._packed_cat_compiled,
            (hidden, n0, n1, probs, cat3, self.base_stream),
            (self.tokens, NORM_CAT_QKV_PACKED_ROLES, 1), **self._packed_cat_opts,
        )
        m3 = torch.empty((3, self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        z3_part = torch.empty((3, self._qkv_split_k, self.tokens, self.rank), dtype=torch.float32, device=device)
        launch_triton(
            _down_qkv_splitk_tc, self._qkv_down_compiled,
            (cat3, gq.down, gk.down, gv.down, z3_part), self._qkv_down_grid, **self._qkv_down_opts,
        )
        launch_triton(
            _fg_mix_qkv_reduce_tc, self._qkv_fg_compiled,
            (hidden, n0, n1, probs, z3_part,
             gq.forget_t, gk.forget_t, gv.forget_t, gq.gain_t, gk.gain_t, gv.gain_t, m3, self.base_stream),
            self._qkv_fg_grid, **self._qkv_fg_opts,
        )
        o3 = torch.empty((3, self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        launch_triton(
            _rmsnorm_rows_det, self._qkv_norm_compiled,
            (m3, self.norm_weight, o3), (3 * self.tokens, 1, 1), **self._qkv_norm_opts,
        )
        return o3[0], o3[1], o3[2]

    def __call__(self, hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor):
        if self.use_fused_decode:
            raise RuntimeError("PreparedSharedQKVNormCat prepared for fused decode; call forward_fused() instead")
        if self.use_fused_prefill:
            raise RuntimeError("PreparedSharedQKVNormCat prepared for fused prefill; call apply_fused_prefill() instead")
        device = hidden.device
        out_q = torch.empty((self.tokens, 2 * self.hidden), dtype=torch.bfloat16, device=device)
        out_k = torch.empty((self.tokens, 2 * self.hidden), dtype=torch.bfloat16, device=device)
        out_v = torch.empty((self.tokens, 2 * self.hidden), dtype=torch.bfloat16, device=device)
        launch_triton(
            _norm_cat_qkv_shared_hidden, self._compiled,
            (hidden, n0, n1, probs, out_q, out_k, out_v),
            (self.tokens, 1, 1), **self._opts,
        )
        return out_q, out_k, out_v

    def mix_qkv(self, hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor,
                fg_q: torch.Tensor, fg_k: torch.Tensor, fg_v: torch.Tensor):
        if self.use_fused_decode or self.use_fused_prefill or not self.use_fused_mix:
            raise RuntimeError("mix_qkv is only prepared when use_fused_mix=True and fused decode/prefill are inactive")
        device = hidden.device
        oq = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        ok = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        ov = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        launch_triton(
            _gate_mix_rms_norm_qkv_shared, self._mix_compiled,
            (hidden, n0, n1, probs, fg_q, fg_k, fg_v, self.norm_weight, oq, ok, ov),
            (self.tokens, 1, 1), **self._opts,
        )
        return oq, ok, ov
