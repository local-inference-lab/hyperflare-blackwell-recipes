# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-parallel 2-kernel tree & speculative verifier with lossless MurmurHash3 Gumbel-Max."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .collectives import PreparedAllGather, allgather_is_rank_major
from .speculation import SpeculativeAcceptance
from .vocabulary_sampling import _gpu_acquire_fence, _gpu_release_fence

_VP_SUMMARY_WORDS = 32
DEFAULT_CARRY_BLOCK = 8
DEFAULT_CARRY_TOPK = 8
DEFAULT_MASK_TOKEN_ID = 128799


def _validate_carry_block(carry_block: int) -> int:
    if (
        isinstance(carry_block, bool)
        or not isinstance(carry_block, int)
        or carry_block < 1
    ):
        raise ValueError(f"carry_block must be a positive integer, got {carry_block!r}")
    return carry_block


def _extract_topk_carry_from_logits(
    verify_logits: torch.Tensor,
    *,
    topk: int = DEFAULT_CARRY_TOPK,
    temperature: float = 1.0,
    mask_id: int = DEFAULT_MASK_TOKEN_ID,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract normalized top-k verifier token IDs and probabilities without materializing full softmax."""
    if verify_logits.ndim != 3:
        raise ValueError(
            f"verify_logits must have shape [B, W, V], got {tuple(verify_logits.shape)}"
        )
    scaled = (
        verify_logits.float()
        if temperature == 1.0
        else (verify_logits.float() / float(temperature))
    )
    lse = torch.logsumexp(scaled, dim=-1, keepdim=True)
    top_vals, top_ids = torch.topk(scaled, k=int(topk), dim=-1)
    top_probs = torch.exp(top_vals - lse)
    top_probs = torch.where(
        top_ids != int(mask_id), top_probs, torch.zeros_like(top_probs)
    )
    denom = top_probs.sum(dim=-1, keepdim=True)
    has_mass = denom > 1e-9
    top_probs = torch.where(
        has_mass, top_probs / denom.clamp_min(1e-9), torch.zeros_like(top_probs)
    )
    return top_ids.to(torch.int32).contiguous(), top_probs.to(
        torch.float32
    ).contiguous()


@triton.jit
def _rotl32(x, s: tl.constexpr):
    return ((x << s) | (x >> (32 - s))) & 0xFFFFFFFF


@triton.jit
def _mix32(h, k):
    k = (k * 0xCC9E2D51) & 0xFFFFFFFF
    k = _rotl32(k, 15)
    k = (k * 0x1B873593) & 0xFFFFFFFF
    h = h ^ k
    h = _rotl32(h, 13)
    return (h * 5 + 0xE6546B64) & 0xFFFFFFFF


@triton.jit
def murmur3_hash32(seed, pos, tok):
    """Domain-zero MurmurHash3 32-bit hash over broadcastable seed, pos, and token IDs."""
    s_lo = (seed & 0xFFFFFFFF).to(tl.uint64)
    s_hi = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint64)
    p_lo = (pos & 0xFFFFFFFF).to(tl.uint64)
    o32 = (tok & 0xFFFFFFFF).to(tl.uint64)
    h = s_lo * 0
    h = _mix32(h, s_lo)
    h = _mix32(h, s_hi)
    h = _mix32(h, p_lo)
    h = _mix32(h, o32)
    h = h ^ 16
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    return h ^ (h >> 16)


@triton.jit
def gumbel32(seed, pos, tok):
    """Position-keyed standard Gumbel(0, 1) variates derived from MurmurHash3."""
    r = murmur3_hash32(seed, pos, tok)
    hi = (r >> 16).to(tl.int32).to(tl.float32)
    lo = (r & 0xFFFF).to(tl.int32).to(tl.float32)
    u = hi * 1.52587890625e-05 + (lo + 0.5) * 2.3283064365386963e-10
    poly = tl.full(u.shape, 0.125, tl.float32)
    poly = u * poly + 0.14285714285714285
    poly = u * poly + 0.16666666666666666
    poly = u * poly + 0.2
    poly = u * poly + 0.25
    poly = u * poly + 0.3333333333333333
    poly = u * poly + 0.5
    poly = u * poly + 1.0
    series = (-u) * poly
    one_m = tl.maximum(1.0 - u, 5.960464477539063e-08)
    x = tl.where(u < 0.25, series, tl.log(one_m))
    return -tl.log(-x)


@triton.jit
def _vocab_gumbel_argmax_pass1_kernel(
    Logits,
    TreeDepths,
    Seeds,
    RootPos,
    Temperatures,
    BlockBestVal,
    BlockBestTok,
    logit_row_stride,
    NODES: tl.constexpr,
    VOCAB: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCKS: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
):
    """Pass 1: per-block Gumbel-max (or greedy when T==0) reduction across full vocabulary."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    b = row // NODES
    depth = tl.load(TreeDepths + row).to(tl.int64)
    valid_node = depth >= 0

    tok = blk * BLOCK_V + tl.arange(0, BLOCK_V)
    in_v = (tok < VOCAB) & valid_node
    z = tl.load(
        Logits + row * logit_row_stride + tok, mask=in_v, other=-float("inf")
    ).to(tl.float32)

    if HAS_TEMPERATURES:
        temp = tl.load(Temperatures + b).to(tl.float32)
    else:
        temp = FIXED_TEMP

    seed = tl.load(Seeds + b).to(tl.int64)
    pos = tl.load(RootPos + b).to(tl.int64) + tl.maximum(depth, 0) + 1
    use_gumbel = (temp > 0.0) & (seed >= 0)
    safe_t = tl.where(temp > 0.0, temp, 1.0)
    g = tl.where(
        use_gumbel, gumbel32(seed + tok * 0, pos + tok * 0, tok.to(tl.int64)), 0.0
    )
    score = tl.where(in_v, tl.div_rn(z, safe_t) + g, -float("inf"))

    best_val = tl.max(score, axis=0)
    is_best = in_v & (score == best_val)
    best_tok = tl.min(tl.where(is_best, tok, VOCAB + 1), axis=0)
    best_tok = tl.where(valid_node & (best_tok < VOCAB), best_tok, 0)

    out_idx = row * BLOCKS + blk
    tl.store(BlockBestVal + out_idx, best_val)
    tl.store(BlockBestTok + out_idx, best_tok.to(tl.int64))


@triton.jit
def _vocab_gumbel_argmax_pass2_kernel(
    BlockBestVal,
    BlockBestTok,
    OutSampled,
    BLOCKS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Pass 2: reduce block maxima into exact global Gumbel-max token ID per tree node."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_B)
    m = offs < BLOCKS
    vals = tl.load(BlockBestVal + row * BLOCKS + offs, mask=m, other=-float("inf")).to(
        tl.float32
    )
    toks = tl.load(BlockBestTok + row * BLOCKS + offs, mask=m, other=0).to(tl.int64)
    mx = tl.max(vals, axis=0)
    best_blk = tl.min(tl.where(m & (vals == mx), offs, BLOCK_B), axis=0)
    winner = tl.sum(tl.where(offs == best_blk, toks, 0), axis=0)
    tl.store(OutSampled + row, winner)


@triton.jit
def _support_gumbel_argmax_batched_kernel(
    TargetIds,
    TargetWeights,
    TreeDepths,
    Seeds,
    RootPos,
    OutSampled,
    NODES: tl.constexpr,
    SUPPORT: tl.constexpr,
    SUPPORT_BLOCK: tl.constexpr,
):
    """Batched Gumbel-max over top-K filtered target support [B, N, SUPPORT] in FP64."""
    row = tl.program_id(0).to(tl.int64)
    b = row // NODES
    depth = tl.load(TreeDepths + row).to(tl.int64)
    offs = tl.arange(0, SUPPORT_BLOCK)
    sm = offs < SUPPORT
    ids = tl.load(TargetIds + row * SUPPORT + offs, mask=sm, other=-1).to(tl.int64)
    w = tl.load(TargetWeights + row * SUPPORT + offs, mask=sm, other=0.0).to(tl.float64)
    ok = sm & (w > 0.0) & (depth >= 0)
    seed = tl.load(Seeds + b).to(tl.int64)
    pos = tl.load(RootPos + b).to(tl.int64) + tl.maximum(depth, 0) + 1
    g = tl.where(
        seed >= 0,
        gumbel32(seed + offs * 0, pos + offs * 0, tl.where(ok, ids, 0)).to(tl.float64),
        0.0,
    )
    score = tl.where(ok, tl.log(tl.where(ok, w, 1.0)) + g, -float("inf"))
    best = tl.max(score, axis=0)
    rank = tl.min(tl.where(ok & (score == best), offs, SUPPORT_BLOCK), axis=0)
    rank = tl.minimum(rank, SUPPORT - 1)
    sampled = tl.sum(tl.where(offs == rank, ids, 0), axis=0)
    tl.store(OutSampled + row, tl.where(depth >= 0, sampled, 0))


@triton.jit
def _tree_walk_accept_kernel(
    TreeTokens,
    TreeParents,
    TreeDepths,
    SampledTokens,
    Active,
    TokenLimits,
    RowSlotIds,
    EosIds,
    EosCounts,
    DistOk,
    RawLse,
    OutPathLen,
    OutPathNodes,
    OutEmittedTokens,
    OutPathInputTokens,
    OutTerminalNode,
    OutBonusTokens,
    OutOfferedDrafts,
    OutAcceptedDrafts,
    OutCarrySrcRows,
    OutValid,
    OutSurvival,
    OutPathRawLse,
    NODES: tl.constexpr,
    NODE_BLOCK: tl.constexpr,
    CARRY_BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
    EOS_WIDTH: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_EOS: tl.constexpr,
    HAS_DIST_OK_PER_NODE: tl.constexpr,
    HAS_DIST_OK_PER_ROW: tl.constexpr,
    HAS_RAW_LSE: tl.constexpr,
    WRITE_SURVIVAL: tl.constexpr,
):
    """Device-resident sample-and-match tree acceptance, survival, path raw_lse, and carry extraction."""
    b = tl.program_id(0).to(tl.int64)
    n_offs = tl.arange(0, NODE_BLOCK)
    nm = n_offs < NODES
    base = b * NODES

    act = tl.load(Active + b) != 0
    tokens = tl.load(TreeTokens + base + n_offs, mask=nm, other=-1).to(tl.int64)
    parents = tl.load(TreeParents + base + n_offs, mask=nm, other=-2).to(tl.int32)
    depths = tl.load(TreeDepths + base + n_offs, mask=nm, other=-1).to(tl.int32)
    sampled = tl.load(SampledTokens + base + n_offs, mask=nm, other=0).to(tl.int64)

    max_depth = tl.maximum(tl.max(tl.where(nm, depths, 0), axis=0), 0)
    if HAS_LIMITS:
        limit = tl.minimum(tl.maximum(tl.load(TokenLimits + b).to(tl.int32), 1), NODES)
    else:
        limit = NODES

    current = tl.full((), 0, tl.int32)
    path_len = tl.full((), 1, tl.int32)
    path = tl.where(n_offs == 0, 0, -1).to(tl.int32)
    emitted = tl.full((NODE_BLOCK,), -1, tl.int64)
    walking = act

    for step in tl.range(0, NODES - 1, num_stages=1):
        step_ok = walking & (step < max_depth) & (path_len < limit)
        prop = tl.sum(tl.where(n_offs == current, sampled, 0), axis=0)
        matches = nm & step_ok & (parents == current) & (tokens == prop)
        child = tl.min(tl.where(matches, n_offs, NODE_BLOCK), axis=0).to(tl.int32)
        found = step_ok & (child < NODE_BLOCK)
        emitted = tl.where(step_ok & (n_offs == path_len - 1), prop, emitted)
        path = tl.where(found & (n_offs == path_len), child, path)
        path_len += found.to(tl.int32)
        current = tl.where(found, child, current)
        walking = tl.where(step_ok, found, walking)

    # Emit terminal bonus when loop ended because walk reached a leaf or token limit.
    term_prop = tl.sum(tl.where(n_offs == current, sampled, 0), axis=0)
    emitted = tl.where(walking & (n_offs == path_len - 1), term_prop, emitted)

    # Extract input tokens (and optional raw_lse) along path: path_inputs[k] = tokens[path[k]].
    path_inputs = tl.full((NODE_BLOCK,), 0, tl.int64)
    if HAS_RAW_LSE:
        node_lse = tl.load(RawLse + base + n_offs, mask=nm, other=0.0).to(tl.float32)
        node_lse_0 = tl.load(RawLse + base).to(tl.float32)
        path_lse = tl.full((NODE_BLOCK,), 0.0, tl.float32)
    for k_i in tl.range(0, NODES, num_stages=1):
        p_node = tl.sum(tl.where(n_offs == k_i, path, 0), axis=0)
        tok_k = tl.sum(tl.where(n_offs == p_node, tokens, 0), axis=0)
        path_inputs = tl.where((n_offs == k_i) & (k_i < path_len), tok_k, path_inputs)
        if HAS_RAW_LSE:
            safe_node = tl.minimum(tl.maximum(p_node, 0), NODES - 1)
            lse_k = tl.sum(tl.where(n_offs == safe_node, node_lse, 0.0), axis=0)
            path_lse = tl.where(n_offs == k_i, lse_k, path_lse)

    # Truncate path cleanly at first EOS token if present among committed outputs.
    hit_eos = tl.full((), False, tl.int1)
    if HAS_EOS and EOS_WIDTH > 0:
        slot = tl.load(RowSlotIds + b).to(tl.int64)
        slot_ok = (slot >= 0) & (slot < CAPACITY)
        safe_slot = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
        eos_cnt = tl.where(slot_ok, tl.load(EosCounts + safe_slot), 0)
        eos_hit = tl.zeros((NODE_BLOCK,), dtype=tl.int1)
        for e_i in tl.range(0, EOS_WIDTH, num_stages=1):
            ev = e_i < eos_cnt
            etok = tl.load(EosIds + safe_slot * EOS_WIDTH + e_i, mask=ev, other=-1).to(
                tl.int64
            )
            eos_hit = eos_hit | (ev & (n_offs < path_len) & (emitted == etok))
        hit_eos = tl.max(eos_hit.to(tl.int32), axis=0) != 0
        first_eos = tl.min(tl.where(eos_hit, n_offs + 1, NODE_BLOCK), axis=0).to(
            tl.int32
        )
        path_len = tl.minimum(path_len, first_eos)

    final_len = tl.where(act, path_len, 0)
    term_idx = tl.maximum(final_len - 1, 0)
    terminal = tl.sum(tl.where(n_offs == term_idx, path, 0), axis=0)
    bonus = tl.sum(tl.where(n_offs == term_idx, emitted, 0), axis=0)

    dist_ok = tl.full((), True, tl.int1)
    if HAS_DIST_OK_PER_NODE:
        node_ok = tl.load(DistOk + base + n_offs, mask=nm, other=1).to(tl.int32)
        dist_ok = tl.min(tl.where(nm, node_ok, 1), axis=0) != 0
    elif HAS_DIST_OK_PER_ROW:
        dist_ok = tl.load(DistOk + b) != 0
    final_valid = act & dist_ok

    in_path = nm & (n_offs < final_len)
    offered = tl.where(act, tl.minimum(max_depth, tl.maximum(limit - 1, 0)), 0)
    accepted = tl.where(act, tl.maximum(final_len - 1, 0), 0)
    tl.store(OutPathLen + b, final_len)
    tl.store(OutPathNodes + base + n_offs, tl.where(in_path, path, 0), mask=nm)
    tl.store(OutEmittedTokens + base + n_offs, tl.where(in_path, emitted, -1), mask=nm)
    tl.store(
        OutPathInputTokens + base + n_offs, tl.where(in_path, path_inputs, 0), mask=nm
    )
    tl.store(OutTerminalNode + b, tl.where(act, terminal, 0))
    tl.store(OutBonusTokens + b, tl.where(act, bonus, 0))
    tl.store(OutOfferedDrafts + b, offered)
    tl.store(OutAcceptedDrafts + b, accepted)
    tl.store(OutValid + b, final_valid)
    if HAS_RAW_LSE:
        tl.store(
            OutPathRawLse + base + n_offs,
            tl.where(in_path, path_lse, node_lse_0),
            mask=nm,
        )
    if WRITE_SURVIVAL:
        sm = n_offs < (NODES - 1)
        obs_s = final_valid & (n_offs < offered)
        surv_v = tl.where(obs_s, (n_offs < accepted).to(tl.float32), -1.0)
        tl.store(OutSurvival + b * (NODES - 1) + n_offs, surv_v, mask=sm)

    # Extract only token-matched uncommitted continuations from terminal_node for Prediction Carry.
    # Rejected children (tokens != bonus) and post-EOS steps never carry; they map to -1 (noise fallback).
    c_base = b * CARRY_BLOCK
    tl.store(OutCarrySrcRows + c_base, -1)
    cur_c = terminal
    want_tok = bonus
    carry_ok = act & (~hit_eos)
    for m_i in tl.range(1, CARRY_BLOCK, num_stages=1):
        has_cur = carry_ok & (cur_c >= 0) & (cur_c < NODES)
        match_m = nm & has_cur & (parents == cur_c) & (tokens == want_tok)
        child_m = tl.min(tl.where(match_m, n_offs, NODE_BLOCK), axis=0).to(tl.int32)
        ok_m = has_cur & (child_m < NODE_BLOCK)
        tl.store(OutCarrySrcRows + c_base + m_i, tl.where(ok_m, child_m, -1))
        next_want = tl.sum(tl.where(n_offs == child_m, sampled, 0), axis=0)
        carry_ok = ok_m
        cur_c = tl.where(ok_m, child_m, -1)
        want_tok = next_want


def _mul32_cpu(a: torch.Tensor, b: int | torch.Tensor) -> torch.Tensor:
    a_lo, a_hi = a & 0xFFFF, (a >> 16) & 0xFFFF
    if isinstance(b, torch.Tensor):
        b_lo, b_hi = b & 0xFFFF, (b >> 16) & 0xFFFF
    else:
        b_lo, b_hi = b & 0xFFFF, (b >> 16) & 0xFFFF
    return ((a_lo * b_lo) + (((a_lo * b_hi + a_hi * b_lo) & 0xFFFF) << 16)) & 0xFFFFFFFF


def _rotl32_cpu(x: torch.Tensor, s: int) -> torch.Tensor:
    return ((x << s) | (x >> (32 - s))) & 0xFFFFFFFF


def _mix32_cpu(h: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    k = _mul32_cpu(k, 0xCC9E2D51)
    k = _rotl32_cpu(k, 15)
    k = _mul32_cpu(k, 0x1B873593)
    h = _rotl32_cpu(h ^ k, 13)
    return (_mul32_cpu(h, 5) + 0xE6546B64) & 0xFFFFFFFF


def murmur3_hash32_cpu(
    seed: torch.Tensor, pos: torch.Tensor, tok: torch.Tensor
) -> torch.Tensor:
    s, p, t = torch.broadcast_tensors(
        seed.to(torch.int64), pos.to(torch.int64), tok.to(torch.int64)
    )
    h = torch.zeros_like(s)
    h = _mix32_cpu(h, s & 0xFFFFFFFF)
    h = _mix32_cpu(h, (s >> 32) & 0xFFFFFFFF)
    h = _mix32_cpu(h, p & 0xFFFFFFFF)
    h = _mix32_cpu(h, t & 0xFFFFFFFF)
    h = h ^ 16
    h = h ^ (h >> 16)
    h = _mul32_cpu(h, 0x85EBCA6B)
    h = h ^ (h >> 13)
    h = _mul32_cpu(h, 0xC2B2AE35)
    return h ^ (h >> 16)


def gumbel32_cpu(
    seed: torch.Tensor, pos: torch.Tensor, tok: torch.Tensor
) -> torch.Tensor:
    r = murmur3_hash32_cpu(seed, pos, tok)
    hi = ((r >> 16) & 0xFFFF).to(torch.float32)
    lo = (r & 0xFFFF).to(torch.float32)
    u = hi * 1.52587890625e-05 + (lo + 0.5) * 2.3283064365386963e-10
    poly = torch.full_like(u, 0.125)
    for coeff in (
        0.14285714285714285,
        0.16666666666666666,
        0.2,
        0.25,
        0.3333333333333333,
        0.5,
        1.0,
    ):
        poly = u * poly + coeff
    series = (-u) * poly
    one_m = torch.clamp(1.0 - u, min=5.960464477539063e-08)
    x = torch.where(u < 0.25, series, torch.log(one_m))
    return -torch.log(-x)


@dataclass(frozen=True)
class TreeVerificationResult:
    """Device-resident outputs of sample-and-match tree verification."""

    path_len: torch.Tensor  # [B] int32 (emitted count = accepted_drafts + 1)
    path_nodes: (
        torch.Tensor
    )  # [B, N] int32 (local tree node indices along accepted path)
    emitted_tokens: (
        torch.Tensor
    )  # [B, N] int64 (accepted draft tokens + bonus at path_len-1)
    path_input_tokens: (
        torch.Tensor
    )  # [B, N] int64 (root + accepted draft tokens; feeds Helios commit)
    terminal_node: torch.Tensor  # [B] int32 (final accepted tree node index)
    bonus_tokens: torch.Tensor  # [B] int64
    carry_top8_ids: torch.Tensor | None  # [B, N, 8] int32
    carry_top8_probs: torch.Tensor | None  # [B, N, 8] float16
    carry_src_rows: torch.Tensor  # [B, carry_block] int32
    acceptance: SpeculativeAcceptance
    raw_lse: torch.Tensor | None = None  # [B, N] fp32 per-node raw log-sum-exp
    path_raw_lse: torch.Tensor | None = (
        None  # [B, N] fp32 raw_lse gathered along path_nodes
    )
    path_sample_indices: torch.Tensor | None = (
        None  # [B * N] int64 sample indices mapped along path_nodes
    )


def sample_and_match_tree_verify(
    tree: Any,
    *,
    seeds: torch.Tensor,
    root_positions: torch.Tensor,
    active: torch.Tensor,
    target_logits: torch.Tensor | None = None,
    target_ids: torch.Tensor | None = None,
    target_weights: torch.Tensor | None = None,
    temperature: float | torch.Tensor = 1.0,
    token_limits: torch.Tensor | None = None,
    row_slot_ids: torch.Tensor | None = None,
    eos_ids: torch.Tensor | None = None,
    eos_counts: torch.Tensor | None = None,
    carry_block: int = DEFAULT_CARRY_BLOCK,
    carry_topk: int = DEFAULT_CARRY_TOPK,
    mask_token_id: int = DEFAULT_MASK_TOKEN_ID,
    compute_carry_top8: bool = True,
) -> TreeVerificationResult:
    """Device-resident sample-and-match tree verification returning Helios-ready acceptance and carry."""
    carry_block = _validate_carry_block(carry_block)
    if (target_logits is None) == (target_ids is None):
        raise ValueError(
            "provide exactly one of target_logits or (target_ids, target_weights)"
        )
    batch, nodes = (int(x) for x in tree.tokens.shape)
    device = tree.tokens.device
    if not 1 <= nodes <= 64:
        raise ValueError(f"tree nodes must be in [1, 64], got {nodes}")

    carry_top8_ids = carry_top8_probs = None
    if target_logits is not None:
        if target_logits.ndim != 3 or target_logits.shape[:2] != (batch, nodes):
            raise ValueError(
                f"target_logits must have shape {(batch, nodes, -1)}, got {tuple(target_logits.shape)}"
            )
        vocab = int(target_logits.shape[2])
        if target_logits.is_cuda:
            logits_flat = target_logits.reshape(batch * nodes, vocab).contiguous()
            block_v = 2048
            blocks = triton.cdiv(vocab, block_v)
            blk_val = torch.empty(
                (batch * nodes, blocks), dtype=torch.float32, device=device
            )
            blk_tok = torch.empty(
                (batch * nodes, blocks), dtype=torch.int64, device=device
            )
            has_temps = isinstance(temperature, torch.Tensor)
            temps_t = (
                temperature.to(device=device, dtype=torch.float32).contiguous()
                if has_temps
                else logits_flat
            )
            fixed_temp = 1.0 if has_temps else float(temperature)
            torch.library.wrap_triton(_vocab_gumbel_argmax_pass1_kernel)[
                (batch * nodes, blocks)
            ](
                logits_flat,
                tree.depths.reshape(-1).contiguous(),
                seeds.to(torch.int64).contiguous(),
                root_positions.to(torch.int64).contiguous(),
                temps_t,
                blk_val,
                blk_tok,
                logits_flat.stride(0),
                NODES=nodes,
                VOCAB=vocab,
                BLOCK_V=block_v,
                BLOCKS=blocks,
                HAS_TEMPERATURES=has_temps,
                FIXED_TEMP=fixed_temp,
                num_warps=4,
            )
            sampled = torch.empty((batch * nodes,), dtype=torch.int64, device=device)
            torch.library.wrap_triton(_vocab_gumbel_argmax_pass2_kernel)[
                (batch * nodes,)
            ](
                blk_val,
                blk_tok,
                sampled,
                BLOCKS=blocks,
                BLOCK_B=max(16, triton.next_power_of_2(blocks)),
                num_warps=1,
            )
            sampled_tokens = sampled.view(batch, nodes)
        else:
            temp_val = (
                temperature.float().view(batch, 1, 1)
                if isinstance(temperature, torch.Tensor)
                else float(temperature)
            )
            z = target_logits.float()
            pos = (
                root_positions.to(torch.int64)[:, None]
                + tree.depths.to(torch.int64).clamp_min(0)
                + 1
            )
            tok_grid = torch.arange(vocab, device=device, dtype=torch.int64)[
                None, None, :
            ]
            g = gumbel32_cpu(
                seeds.to(torch.int64)[:, None, None], pos[:, :, None], tok_grid
            )
            if isinstance(temp_val, torch.Tensor):
                use_g = (temp_val > 0.0) & (seeds.to(torch.int64)[:, None, None] >= 0)
                scaled = torch.where(temp_val > 0.0, z / temp_val.clamp_min(1e-6), z)
                sampled_tokens = (
                    scaled + torch.where(use_g, g, torch.zeros_like(g))
                ).argmax(dim=-1)
            elif temp_val > 0.0:
                use_g = seeds.to(torch.int64)[:, None, None] >= 0
                sampled_tokens = (
                    z / temp_val + torch.where(use_g, g, torch.zeros_like(g))
                ).argmax(dim=-1)
            else:
                sampled_tokens = z.argmax(dim=-1)

        if compute_carry_top8:
            t_carry = (
                float(temperature) if not isinstance(temperature, torch.Tensor) else 1.0
            )
            c_ids, c_probs = _extract_topk_carry_from_logits(
                target_logits,
                topk=carry_topk,
                temperature=t_carry if t_carry > 0.0 else 1.0,
                mask_id=mask_token_id,
            )
            carry_top8_ids = c_ids
            carry_top8_probs = c_probs.to(torch.float16)
    else:
        if (
            target_weights is None
            or target_ids.ndim != 3
            or target_weights.shape != target_ids.shape
        ):
            raise ValueError(
                "target_ids and target_weights must have matching shape [B, N, S]"
            )
        support = int(target_ids.shape[2])
        if target_ids.is_cuda:
            sampled = torch.empty((batch * nodes,), dtype=torch.int64, device=device)
            torch.library.wrap_triton(_support_gumbel_argmax_batched_kernel)[
                (batch * nodes,)
            ](
                target_ids.reshape(batch * nodes, support).contiguous(),
                target_weights.reshape(batch * nodes, support).contiguous(),
                tree.depths.reshape(-1).contiguous(),
                seeds.to(torch.int64).contiguous(),
                root_positions.to(torch.int64).contiguous(),
                sampled,
                NODES=nodes,
                SUPPORT=support,
                SUPPORT_BLOCK=max(16, triton.next_power_of_2(support)),
                num_warps=1,
            )
            sampled_tokens = sampled.view(batch, nodes)
        else:
            pos = (
                root_positions.to(torch.int64)[:, None, None]
                + tree.depths.to(torch.int64).clamp_min(0)[:, :, None]
                + 1
            )
            w = target_weights.double()
            ok = (w > 0.0) & (tree.depths[:, :, None] >= 0)
            g = gumbel32_cpu(
                seeds.to(torch.int64)[:, None, None],
                pos,
                torch.where(ok, target_ids.long(), 0),
            ).double()
            g = torch.where(
                seeds.to(torch.int64)[:, None, None] >= 0, g, torch.zeros_like(g)
            )
            sc = torch.where(
                ok,
                torch.log(torch.where(ok, w, torch.ones_like(w))) + g,
                torch.full_like(w, -float("inf")),
            )
            best_idx = sc.argmax(dim=-1, keepdim=True)
            sampled_tokens = target_ids.long().gather(-1, best_idx).squeeze(-1)

        if compute_carry_top8:
            k_take = min(carry_topk, support)
            c_probs_f, c_idx = torch.topk(target_weights.float(), k=k_take, dim=-1)
            c_ids = target_ids.to(torch.int32).gather(-1, c_idx)
            if k_take < carry_topk:
                pad_k = carry_topk - k_take
                c_ids = F.pad(c_ids, (0, pad_k), value=mask_token_id)
                c_probs_f = F.pad(c_probs_f, (0, pad_k), value=0.0)
            carry_top8_ids = c_ids.contiguous()
            carry_top8_probs = c_probs_f.to(torch.float16).contiguous()

    return _run_tree_walk_accept(
        tree,
        sampled_tokens=sampled_tokens,
        active=active,
        token_limits=token_limits,
        row_slot_ids=row_slot_ids,
        eos_ids=eos_ids,
        eos_counts=eos_counts,
        carry_block=carry_block,
        carry_top8_ids=carry_top8_ids,
        carry_top8_probs=carry_top8_probs,
    )


def _run_tree_walk_accept(
    tree: Any,
    *,
    sampled_tokens: torch.Tensor,
    active: torch.Tensor,
    token_limits: torch.Tensor | None = None,
    row_slot_ids: torch.Tensor | None = None,
    eos_ids: torch.Tensor | None = None,
    eos_counts: torch.Tensor | None = None,
    carry_block: int = DEFAULT_CARRY_BLOCK,
    carry_top8_ids: torch.Tensor | None = None,
    carry_top8_probs: torch.Tensor | None = None,
    dist_valid: torch.Tensor | None = None,
    dist_ok_per_node: torch.Tensor | None = None,
    raw_lse: torch.Tensor | None = None,
) -> TreeVerificationResult:
    """Shared device-resident tree walk acceptance and Helios SpeculativeAcceptance packaging."""
    carry_block = _validate_carry_block(carry_block)
    batch, nodes = (int(x) for x in tree.tokens.shape)
    device = tree.tokens.device
    has_limits = token_limits is not None
    has_eos = (
        eos_ids is not None
        and eos_counts is not None
        and row_slot_ids is not None
        and eos_ids.shape[1] > 0
    )
    eos_width = int(eos_ids.shape[1]) if has_eos else 0
    capacity = int(eos_ids.shape[0]) if has_eos else 1
    has_raw_lse = raw_lse is not None
    path_raw_lse: torch.Tensor | None = None

    if tree.tokens.is_cuda:
        depths_c = tree.depths.contiguous()
        active_b = active.to(torch.bool).contiguous()
        path_len = torch.empty((batch,), dtype=torch.int32, device=device)
        path_nodes = torch.empty((batch, nodes), dtype=torch.int32, device=device)
        emitted_tokens = torch.empty((batch, nodes), dtype=torch.int64, device=device)
        path_input_tokens = torch.empty(
            (batch, nodes), dtype=torch.int64, device=device
        )
        terminal_node = torch.empty((batch,), dtype=torch.int32, device=device)
        bonus_tokens = torch.empty((batch,), dtype=torch.int64, device=device)
        offered_drafts = torch.empty((batch,), dtype=torch.int32, device=device)
        accepted_drafts = torch.empty((batch,), dtype=torch.int32, device=device)
        carry_src_rows = torch.empty(
            (batch, carry_block), dtype=torch.int32, device=device
        )
        valid = torch.empty((batch,), dtype=torch.bool, device=device)
        write_survival = nodes > 1
        survival = (
            torch.empty((batch, nodes - 1), dtype=torch.float32, device=device)
            if write_survival
            else torch.empty((batch, 0), dtype=torch.float32, device=device)
        )
        survival_arg = (
            survival
            if write_survival
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        if has_raw_lse:
            raw_lse_c = (
                raw_lse.to(device=device, dtype=torch.float32)
                .reshape(batch, nodes)
                .contiguous()
            )
            path_raw_lse = torch.empty(
                (batch, nodes), dtype=torch.float32, device=device
            )
            path_raw_lse_arg = path_raw_lse
        else:
            raw_lse_c = depths_c
            path_raw_lse_arg = torch.empty((1,), dtype=torch.float32, device=device)
        has_dist_node = dist_ok_per_node is not None
        has_dist_row = (dist_valid is not None) and (not has_dist_node)
        dist_arg = (
            dist_ok_per_node.to(device=device, dtype=torch.bool).contiguous()
            if has_dist_node
            else (
                dist_valid.to(device=device, dtype=torch.bool).contiguous()
                if has_dist_row
                else active_b
            )
        )
        torch.library.wrap_triton(_tree_walk_accept_kernel)[(batch,)](
            tree.tokens.contiguous(),
            tree.parents.contiguous(),
            depths_c,
            sampled_tokens.contiguous(),
            active_b,
            token_limits.to(torch.int32).contiguous() if has_limits else depths_c,
            row_slot_ids.to(torch.int32).contiguous() if has_eos else depths_c,
            eos_ids.contiguous() if has_eos else depths_c,
            eos_counts.contiguous() if has_eos else depths_c,
            dist_arg,
            raw_lse_c,
            path_len,
            path_nodes,
            emitted_tokens,
            path_input_tokens,
            terminal_node,
            bonus_tokens,
            offered_drafts,
            accepted_drafts,
            carry_src_rows,
            valid,
            survival_arg,
            path_raw_lse_arg,
            NODES=nodes,
            NODE_BLOCK=max(16, triton.next_power_of_2(nodes)),
            CARRY_BLOCK=int(carry_block),
            CAPACITY=capacity,
            EOS_WIDTH=eos_width,
            HAS_LIMITS=has_limits,
            HAS_EOS=has_eos,
            HAS_DIST_OK_PER_NODE=has_dist_node,
            HAS_DIST_OK_PER_ROW=has_dist_row,
            HAS_RAW_LSE=has_raw_lse,
            WRITE_SURVIVAL=write_survival,
            num_warps=1,
        )
        rng_increment = torch.zeros((batch,), dtype=torch.int64, device=device)
        acceptance = SpeculativeAcceptance(
            token_ids=emitted_tokens,
            proposed_count=path_len,
            accepted_drafts=accepted_drafts,
            offered_drafts=offered_drafts,
            valid=valid,
            rng_increment=rng_increment,
            survival=survival,
        )
        return TreeVerificationResult(
            path_len=path_len,
            path_nodes=path_nodes,
            emitted_tokens=emitted_tokens,
            path_input_tokens=path_input_tokens,
            terminal_node=terminal_node,
            bonus_tokens=bonus_tokens,
            carry_top8_ids=carry_top8_ids,
            carry_top8_probs=carry_top8_probs,
            carry_src_rows=carry_src_rows,
            acceptance=acceptance,
            raw_lse=raw_lse_c if has_raw_lse else None,
            path_raw_lse=path_raw_lse,
        )

    path_len = torch.zeros((batch,), dtype=torch.int32, device=device)
    path_nodes = torch.zeros((batch, nodes), dtype=torch.int32, device=device)
    emitted_tokens = torch.full((batch, nodes), -1, dtype=torch.int64, device=device)
    path_input_tokens = torch.zeros((batch, nodes), dtype=torch.int64, device=device)
    terminal_node = torch.zeros((batch,), dtype=torch.int32, device=device)
    bonus_tokens = torch.zeros((batch,), dtype=torch.int64, device=device)
    offered_drafts = torch.zeros((batch,), dtype=torch.int32, device=device)
    accepted_drafts = torch.zeros((batch,), dtype=torch.int32, device=device)
    carry_src_rows = torch.full(
        (batch, carry_block), -1, dtype=torch.int32, device=device
    )
    valid = torch.zeros((batch,), dtype=torch.bool, device=device)
    for b in range(batch):
        if not bool(active[b].item()):
            continue
        lim = int(token_limits[b].item()) if has_limits else nodes
        lim = max(1, min(nodes, lim))
        toks_b = tree.tokens[b].tolist()
        pars_b = tree.parents[b].tolist()
        deps_b = tree.depths[b].tolist()
        samp_b = sampled_tokens[b].tolist()
        max_d = max(0, max(deps_b))
        cur = 0
        p_nodes = [0]
        em = []
        for _ in range(max_d):
            if len(p_nodes) >= lim:
                break
            prop = samp_b[cur]
            em.append(prop)
            nxt = None
            for v in range(nodes):
                if pars_b[v] == cur and toks_b[v] == prop:
                    nxt = v
                    break
            if nxt is None:
                break
            p_nodes.append(nxt)
            cur = nxt
        else:
            em.append(samp_b[cur])
        if len(em) < len(p_nodes):
            em.append(samp_b[cur])
        hit_eos_b = False
        if has_eos:
            sl = int(row_slot_ids[b].item())
            if 0 <= sl < capacity:
                ecnt = int(eos_counts[sl].item())
                eset = set(eos_ids[sl, :ecnt].tolist())
                for idx_e, tok_e in enumerate(em):
                    if tok_e in eset:
                        p_nodes = p_nodes[: idx_e + 1]
                        em = em[: idx_e + 1]
                        hit_eos_b = True
                        break
        plen = len(p_nodes)
        path_len[b] = plen
        path_nodes[b, :plen] = torch.tensor(p_nodes, dtype=torch.int32, device=device)
        emitted_tokens[b, :plen] = torch.tensor(em, dtype=torch.int64, device=device)
        path_input_tokens[b, :plen] = torch.tensor(
            [toks_b[n] for n in p_nodes], dtype=torch.int64, device=device
        )
        terminal_node[b] = p_nodes[-1]
        bonus_tokens[b] = em[-1]
        offered_drafts[b] = min(max_d, max(lim - 1, 0))
        accepted_drafts[b] = plen - 1
        valid[b] = True
        cur_c = p_nodes[-1]
        want_tok = em[-1]
        carry_ok_b = not hit_eos_b
        for m_i in range(1, carry_block):
            nxt_c = -1
            if carry_ok_b and cur_c >= 0:
                for v in range(nodes):
                    if pars_b[v] == cur_c and toks_b[v] == want_tok:
                        nxt_c = v
                        break
            carry_src_rows[b, m_i] = nxt_c
            if nxt_c >= 0:
                cur_c = nxt_c
                want_tok = samp_b[nxt_c]
            else:
                carry_ok_b = False
                cur_c = -1

    if dist_ok_per_node is not None:
        valid = valid & dist_ok_per_node.to(device=device, dtype=torch.bool).view(
            batch, nodes
        ).all(dim=1)
    elif dist_valid is not None:
        valid = valid & dist_valid.to(device=device, dtype=torch.bool)
    if has_raw_lse:
        raw_lse_c = (
            raw_lse.to(device=device, dtype=torch.float32)
            .reshape(batch, nodes)
            .contiguous()
        )
        path_raw_lse = raw_lse_c.gather(
            1, path_nodes.clamp(0, nodes - 1).to(torch.int64)
        ).contiguous()
    else:
        raw_lse_c = None

    survival = torch.full(
        (batch, max(nodes - 1, 1)), -1.0, dtype=torch.float32, device=device
    )
    if nodes > 1:
        pos_s = torch.arange(nodes - 1, device=device)[None, :]
        obs_s = valid[:, None] & (pos_s < offered_drafts[:, None])
        survival = torch.where(
            obs_s, (pos_s < accepted_drafts[:, None]).to(torch.float32), survival
        )
    rng_increment = torch.zeros((batch,), dtype=torch.int64, device=device)
    acceptance = SpeculativeAcceptance(
        token_ids=emitted_tokens,
        proposed_count=path_len,
        accepted_drafts=accepted_drafts,
        offered_drafts=offered_drafts,
        valid=valid,
        rng_increment=rng_increment,
        survival=survival
        if nodes > 1
        else torch.empty((batch, 0), dtype=torch.float32, device=device),
    )
    return TreeVerificationResult(
        path_len=path_len,
        path_nodes=path_nodes,
        emitted_tokens=emitted_tokens,
        path_input_tokens=path_input_tokens,
        terminal_node=terminal_node,
        bonus_tokens=bonus_tokens,
        carry_top8_ids=carry_top8_ids,
        carry_top8_probs=carry_top8_probs,
        carry_src_rows=carry_src_rows,
        acceptance=acceptance,
        raw_lse=raw_lse_c,
        path_raw_lse=path_raw_lse,
    )


@triton.jit
def _vp_tree_gumbel_score_kernel(
    Logits,
    VocabOffset,
    TreeTokens,
    TreeParents,
    TreeDepths,
    Active,
    Seeds,
    RootPos,
    Slots,
    Params,
    TopK,
    Histogram,
    GrammarMask,
    GrammarEnabled,
    Temperatures,
    Scores,
    Partials,
    RawPartials,
    ArrivalCounts,
    Summary,
    logit_row_stride,
    hist_stride,
    mask_stride,
    NODES: tl.constexpr,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCKS: tl.constexpr,
    PARTIAL_WORDS: tl.constexpr,
    HAS_REQUESTS: tl.constexpr,
    APPLY_FILTERS: tl.constexpr,
    WRITE_SCORES: tl.constexpr,
    COMPUTE_RAW_LSE: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
    FUSE_SUMMARY: tl.constexpr = False,
    BLOCK_T: tl.constexpr = 16,
    SUMMARY_WORDS: tl.constexpr = _VP_SUMMARY_WORDS,
    EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Pass 1: score local vocab shard, exact MurmurHash3 Gumbel-max, and raw unmodified logit LSE stats."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    b = row // NODES
    node = (row % NODES).to(tl.int32)
    act = tl.load(Active + b) != 0
    depth = tl.load(TreeDepths + row).to(tl.int64)
    valid_node = act & (depth >= 0)

    vocab_off = tl.load(VocabOffset).to(tl.int32)
    local_id = (blk * BLOCK_V).to(tl.int32) + tl.arange(0, BLOCK_V)
    in_local = local_id < LOCAL_V
    global_id = vocab_off + local_id
    in_raw = in_local & (global_id < VOCAB)
    present = valid_node & in_raw

    z_raw = tl.load(
        Logits + row * logit_row_stride + local_id, mask=in_raw, other=-float("inf")
    ).to(tl.float32)
    z = tl.where(present, z_raw, 0.0)
    has_penalty = tl.full((), False, tl.int1)
    has_grammar = tl.full((), False, tl.int1)

    if HAS_REQUESTS:
        slot = tl.minimum(tl.maximum(tl.load(Slots + b).to(tl.int64), 0), CAPACITY - 1)
        temp = tl.load(Params + slot * 6).to(tl.float32)
        rep = tl.load(Params + slot * 6 + 3).to(tl.float32)
        pres = tl.load(Params + slot * 6 + 4).to(tl.float32)
        freq = tl.load(Params + slot * 6 + 5).to(tl.float32)
        has_penalty = (
            (rep != 1.0)
            | (pres.to(tl.int32, bitcast=True) != 0)
            | (freq.to(tl.int32, bitcast=True) != 0)
        )
        if has_penalty:
            count = tl.load(
                Histogram + slot * hist_stride + global_id, mask=present, other=0
            )
            cur = node
            for _ in tl.static_range(NODES - 1):
                if cur > 0:
                    anc_tok = tl.load(TreeTokens + b * NODES + cur).to(tl.int32)
                    count += (global_id == anc_tok).to(tl.int32)
                    cur = tl.load(TreeParents + b * NODES + cur).to(tl.int32)
            repeated = tl.where(z > 0.0, tl.div_rn(z, rep), z * rep)
            z = tl.where(count > 0, repeated, z)
            z = z - (count > 0).to(tl.float32) * pres - count.to(tl.float32) * freq
        z = tl.div_rn(z, tl.where(temp > 0.0, temp, 1.0))
        has_grammar = tl.load(GrammarEnabled + slot) != 0
        if has_grammar:
            allowed = tl.load(
                GrammarMask + slot * mask_stride + global_id // 32,
                mask=present,
                other=0,
            )
            present = present & (((allowed >> (global_id % 32)) & 1) != 0)
    else:
        if HAS_TEMPERATURES:
            temp = tl.load(Temperatures + b).to(tl.float32)
        else:
            temp = FIXED_TEMP
        z = tl.div_rn(z, tl.where(temp > 0.0, temp, 1.0))

    score = tl.where(present, z, -float("inf"))
    if WRITE_SCORES:
        tl.store(Scores + row * LOCAL_V + local_id, score, mask=in_local)

    bad = (
        tl.sum(
            (present & ((score != score) | (score == float("inf")))).to(tl.int32),
            axis=0,
        )
        != 0
    )
    if HAS_REQUESTS and (not APPLY_FILTERS):
        if blk == 0:
            tk = tl.load(TopK + slot)
            tp = tl.load(Params + slot * 6 + 1)
            mp = tl.load(Params + slot * 6 + 2)
            bad = bad | (
                valid_node & (((tk > 0) & (tk < VOCAB)) | (tp != 1.0) | (mp != 0.0))
            )

    p_base = row * PARTIAL_WORDS * BLOCKS + blk
    if APPLY_FILTERS:
        tile_max = tl.max(score, axis=0)
        stable_max = tl.where(tl.abs(tile_max) < float("inf"), tile_max, 0.0)
        tile_mass = tl.sum(tl.where(present, tl.exp(score - stable_max), 0.0), axis=0)
        tl.store(Partials + p_base, tile_max)
        tl.store(Partials + p_base + BLOCKS, tile_mass)
        if COMPUTE_RAW_LSE:
            is_raw_identity = (
                valid_node & (temp == 1.0) & (~has_penalty) & (~has_grammar)
            )
            if is_raw_identity:
                raw_max = tile_max
                raw_mass = tile_mass
            else:
                raw_max = tl.max(z_raw, axis=0)
                raw_safe = tl.where(tl.abs(raw_max) < float("inf"), raw_max, 0.0)
                raw_mass = tl.sum(
                    tl.where(in_raw, tl.exp(z_raw - raw_safe), 0.0), axis=0
                )
            rp_base = row * 2 * BLOCKS + blk
            tl.store(RawPartials + rp_base, raw_max)
            tl.store(RawPartials + rp_base + BLOCKS, raw_mass)
    else:
        # Unfiltered fast path skips filtered score softmax-mass reductions; only raw_lse stats run if enabled.
        if COMPUTE_RAW_LSE:
            raw_max = tl.max(z_raw, axis=0)
            raw_safe = tl.where(tl.abs(raw_max) < float("inf"), raw_max, 0.0)
            raw_mass = tl.sum(tl.where(in_raw, tl.exp(z_raw - raw_safe), 0.0), axis=0)
            tl.store(Partials + p_base, raw_max)
            tl.store(Partials + p_base + BLOCKS, raw_mass)
        else:
            tl.store(Partials + p_base, -float("inf"))
            tl.store(Partials + p_base + BLOCKS, 0.0)

    seed = tl.load(Seeds + b).to(tl.int64)
    pos = tl.load(RootPos + b).to(tl.int64) + tl.maximum(depth, 0) + 1
    use_gumbel = (temp > 0.0) & (seed >= 0)
    g = tl.where(
        use_gumbel,
        gumbel32(seed + local_id * 0, pos + local_id * 0, global_id.to(tl.int64)),
        0.0,
    )
    g_score = tl.where(present, score + g, -float("inf"))
    best_g = tl.max(g_score, axis=0)
    is_best = present & (g_score == best_g)
    best_local = tl.min(tl.where(is_best, local_id, LOCAL_V + 1), axis=0)
    best_gid = tl.where(
        valid_node & (best_local < LOCAL_V), vocab_off + best_local, 0
    ).to(tl.int32)

    tl.store(Partials + p_base + 2 * BLOCKS, best_g)
    tl.store(Partials.to(tl.pointer_type(tl.int32)) + p_base + 3 * BLOCKS, best_gid)
    tl.store(Partials + p_base + 4 * BLOCKS, bad.to(tl.float32))
    if PARTIAL_WORDS == 6:
        tl.store(Partials + p_base + 5 * BLOCKS, 0.0)

    if FUSE_SUMMARY:
        _gpu_release_fence(EMIT_GPU_FENCE)
        tl.debug_barrier()
        arrived = tl.atomic_add(ArrivalCounts + row, 1, sem="acq_rel", scope="gpu")
        if arrived == BLOCKS - 1:
            tl.atomic_xchg(ArrivalCounts + row, 0, sem="release", scope="gpu")
            _gpu_acquire_fence(EMIT_GPU_FENCE)

            tiles = tl.arange(0, BLOCK_T)
            tm = tiles < BLOCKS
            rbase = row * PARTIAL_WORDS * BLOCKS + tiles
            if COMPUTE_RAW_LSE:
                rmaxima = tl.load(
                    Partials + rbase, mask=tm, other=-float("inf"), cache_modifier=".cg"
                )
                rmasses = tl.load(
                    Partials + rbase + BLOCKS, mask=tm, other=0.0, cache_modifier=".cg"
                )
                r_max = tl.max(rmaxima, axis=0)
                r_orig = tl.where(tl.abs(r_max) < float("inf"), r_max, 0.0)
                r_mass = tl.sum(rmasses * tl.exp(rmaxima - r_orig), axis=0)
            else:
                r_max = tl.full((), -float("inf"), dtype=tl.float32)
                r_mass = tl.full((), 0.0, dtype=tl.float32)

            cands = tl.load(
                Partials + rbase + 2 * BLOCKS,
                mask=tm,
                other=-float("inf"),
                cache_modifier=".cg",
            )
            cand_max = tl.max(cands, axis=0)
            best_tile = tl.min(
                tl.where(tm & (cands == cand_max), tiles, BLOCK_T), axis=0
            )
            gids = tl.load(
                Partials.to(tl.pointer_type(tl.int32)) + rbase + 3 * BLOCKS,
                mask=tm,
                other=0,
                cache_modifier=".cg",
            )
            win_gid = tl.sum(tl.where(tiles == best_tile, gids, 0), axis=0)
            bad_sum = tl.sum(
                tl.load(
                    Partials + rbase + 4 * BLOCKS,
                    mask=tm,
                    other=0.0,
                    cache_modifier=".cg",
                ),
                axis=0,
            )

            s_base = row * SUMMARY_WORDS
            w = tl.arange(0, SUMMARY_WORDS)
            win_gid_f32 = win_gid.to(tl.int32).to(tl.float32, bitcast=True)
            rec = tl.where(
                w == 0,
                -float("inf"),
                tl.where(
                    w == 1,
                    0.0,
                    tl.where(
                        w == 2,
                        cand_max,
                        tl.where(
                            w == 3,
                            win_gid_f32,
                            tl.where(
                                w == 4,
                                bad_sum,
                                tl.where(w == 5, r_max, tl.where(w == 6, r_mass, 0.0)),
                            ),
                        ),
                    ),
                ),
            )
            tl.store(Summary + s_base + w, rec)


@triton.jit
def _vp_tree_post_filter_gumbel_kernel(
    Scores,
    VocabOffset,
    TreeDepths,
    Active,
    Seeds,
    RootPos,
    Slots,
    Params,
    Temperatures,
    Partials,
    Gate,
    NODES: tl.constexpr,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCKS: tl.constexpr,
    PARTIAL_WORDS: tl.constexpr,
    HAS_REQUESTS: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
):
    """Gated post-filter Pass 2: recompute local Gumbel-max over masked scores when filters are active."""
    if tl.load(Gate) == 0:
        return
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    b = row // NODES
    act = tl.load(Active + b) != 0
    depth = tl.load(TreeDepths + row).to(tl.int64)
    valid_node = act & (depth >= 0)

    vocab_off = tl.load(VocabOffset).to(tl.int32)
    local_id = (blk * BLOCK_V).to(tl.int32) + tl.arange(0, BLOCK_V)
    in_local = local_id < LOCAL_V
    global_id = vocab_off + local_id
    present = valid_node & in_local & (global_id < VOCAB)

    score = tl.load(
        Scores + row * LOCAL_V + local_id, mask=present, other=-float("inf")
    ).to(tl.float32)
    alive = present & (score > -float("inf"))

    if HAS_REQUESTS:
        slot = tl.minimum(tl.maximum(tl.load(Slots + b).to(tl.int64), 0), CAPACITY - 1)
        temp = tl.load(Params + slot * 6).to(tl.float32)
    elif HAS_TEMPERATURES:
        temp = tl.load(Temperatures + b).to(tl.float32)
    else:
        temp = FIXED_TEMP

    seed = tl.load(Seeds + b).to(tl.int64)
    pos = tl.load(RootPos + b).to(tl.int64) + tl.maximum(depth, 0) + 1
    use_gumbel = (temp > 0.0) & (seed >= 0)
    g = tl.where(
        use_gumbel,
        gumbel32(seed + local_id * 0, pos + local_id * 0, global_id.to(tl.int64)),
        0.0,
    )
    g_score = tl.where(alive, score + g, -float("inf"))
    best_g = tl.max(g_score, axis=0)
    is_best = alive & (g_score == best_g)
    best_local = tl.min(tl.where(is_best, local_id, LOCAL_V + 1), axis=0)
    best_gid = tl.where(
        valid_node & (best_local < LOCAL_V), vocab_off + best_local, 0
    ).to(tl.int32)

    p_base = row * PARTIAL_WORDS * BLOCKS + blk
    tl.store(Partials + p_base + 2 * BLOCKS, best_g)
    tl.store(Partials.to(tl.pointer_type(tl.int32)) + p_base + 3 * BLOCKS, best_gid)


@triton.jit
def _vp_tree_reduce_summary_kernel(
    Partials,
    RawPartials,
    Summary,
    Gate,
    BLOCKS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    PARTIAL_WORDS: tl.constexpr,
    SUMMARY_WORDS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    APPLY_FILTERS: tl.constexpr,
    COMPUTE_RAW_LSE: tl.constexpr,
):
    """Reduce per-tile partials into a 32-word vocabulary_filter-compatible record with raw LSE stats in words 5..6."""
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    tiles = tl.arange(0, BLOCK_T)
    tm = tiles < BLOCKS
    base = row * PARTIAL_WORDS * BLOCKS + tiles

    if APPLY_FILTERS:
        maxima = tl.load(Partials + base, mask=tm, other=-float("inf"))
        masses = tl.load(Partials + base + BLOCKS, mask=tm, other=0.0)
        maximum = tl.max(maxima, axis=0)
        origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
        mass = tl.sum(masses * tl.exp(maxima - origin), axis=0)
        if COMPUTE_RAW_LSE and (not HAS_GATE):
            r_base = row * 2 * BLOCKS + tiles
            rmaxima = tl.load(RawPartials + r_base, mask=tm, other=-float("inf"))
            rmasses = tl.load(RawPartials + r_base + BLOCKS, mask=tm, other=0.0)
            raw_max = tl.max(rmaxima, axis=0)
            raw_origin = tl.where(tl.abs(raw_max) < float("inf"), raw_max, 0.0)
            raw_mass = tl.sum(rmasses * tl.exp(rmaxima - raw_origin), axis=0)
        else:
            raw_max = tl.full((), -float("inf"), dtype=tl.float32)
            raw_mass = tl.full((), 0.0, dtype=tl.float32)
    else:
        maximum = tl.full((), -float("inf"), dtype=tl.float32)
        mass = tl.full((), 0.0, dtype=tl.float32)
        if COMPUTE_RAW_LSE:
            rmaxima = tl.load(Partials + base, mask=tm, other=-float("inf"))
            rmasses = tl.load(Partials + base + BLOCKS, mask=tm, other=0.0)
            raw_max = tl.max(rmaxima, axis=0)
            raw_origin = tl.where(tl.abs(raw_max) < float("inf"), raw_max, 0.0)
            raw_mass = tl.sum(rmasses * tl.exp(rmaxima - raw_origin), axis=0)
        else:
            raw_max = tl.full((), -float("inf"), dtype=tl.float32)
            raw_mass = tl.full((), 0.0, dtype=tl.float32)

    cands = tl.load(Partials + base + 2 * BLOCKS, mask=tm, other=-float("inf"))
    cand_max = tl.max(cands, axis=0)
    best_tile = tl.min(tl.where(tm & (cands == cand_max), tiles, BLOCK_T), axis=0)
    gids = tl.load(
        Partials.to(tl.pointer_type(tl.int32)) + base + 3 * BLOCKS, mask=tm, other=0
    )
    best_gid = tl.sum(tl.where(tiles == best_tile, gids, 0), axis=0)
    bad = tl.sum(tl.load(Partials + base + 4 * BLOCKS, mask=tm, other=0.0), axis=0)

    s_base = row * SUMMARY_WORDS
    w = tl.arange(0, SUMMARY_WORDS)
    best_gid_f32 = best_gid.to(tl.int32).to(tl.float32, bitcast=True)
    rec = tl.where(
        w == 0,
        maximum,
        tl.where(
            w == 1,
            mass,
            tl.where(
                w == 2,
                cand_max,
                tl.where(
                    w == 3,
                    best_gid_f32,
                    tl.where(
                        w == 4,
                        bad,
                        tl.where(w == 5, raw_max, tl.where(w == 6, raw_mass, 0.0)),
                    ),
                ),
            ),
        ),
    )
    tl.store(Summary + s_base + w, rec)


@triton.jit
def _vp_tree_pick_and_walk_kernel(
    Gathered1,
    Gathered2,
    Gate,
    TreeTokens,
    TreeParents,
    TreeDepths,
    Active,
    TokenLimits,
    RowSlotIds,
    EosIds,
    EosCounts,
    BaseSampleIdx,
    OutPathLen,
    OutPathNodes,
    OutEmittedTokens,
    OutPathInputTokens,
    OutTerminalNode,
    OutBonusTokens,
    OutOfferedDrafts,
    OutAcceptedDrafts,
    OutCarrySrcRows,
    OutValid,
    OutRngInc,
    OutSurvival,
    OutRawLse,
    OutPathRawLse,
    OutPathSampleIdx,
    NODES: tl.constexpr,
    NODE_BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    SUMMARY_WORDS: tl.constexpr,
    CARRY_BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
    EOS_WIDTH: tl.constexpr,
    HAS_GATE: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_EOS: tl.constexpr,
    COMPUTE_RAW_LSE: tl.constexpr,
    WRITE_SURVIVAL: tl.constexpr,
    HAS_BASE_SAMPLE_IDX: tl.constexpr,
    RANK_MAJOR: tl.constexpr = False,
):
    """Fused post-AllGather global Gumbel-max selection, raw LSE reduction, tree walk, carry, and path sample mapping."""
    b = tl.program_id(0).to(tl.int64)
    n_offs = tl.arange(0, NODE_BLOCK)
    nm = n_offs < NODES
    base = b * NODES

    act = tl.load(Active + b) != 0
    tokens = tl.load(TreeTokens + base + n_offs, mask=nm, other=-1).to(tl.int64)
    parents = tl.load(TreeParents + base + n_offs, mask=nm, other=-2).to(tl.int32)
    depths = tl.load(TreeDepths + base + n_offs, mask=nm, other=-1).to(tl.int32)
    valid_node = act & nm & (depths >= 0)

    r = tl.arange(0, RANK_PAD)
    rm = r < WORLD
    row_idx = base + n_offs[:, None]
    if RANK_MAJOR:
        r_base = (r[None, :].to(tl.int64) * ROWS + row_idx) * SUMMARY_WORDS
    else:
        r_base = (row_idx * WORLD + r[None, :].to(tl.int64)) * SUMMARY_WORDS
    m2d = nm[:, None] & rm[None, :]

    c1 = tl.load(Gathered1 + r_base + 2, mask=m2d, other=-float("inf"))
    g1 = tl.load(
        Gathered1.to(tl.pointer_type(tl.int32)) + r_base + 3, mask=m2d, other=0
    )
    b1 = tl.load(Gathered1 + r_base + 4, mask=m2d, other=0.0)
    if HAS_GATE:
        use_second = tl.load(Gate) != 0
        m2d_second = m2d & use_second
        c2 = tl.load(Gathered2 + r_base + 2, mask=m2d_second, other=-float("inf"))
        g2 = tl.load(
            Gathered2.to(tl.pointer_type(tl.int32)) + r_base + 3,
            mask=m2d_second,
            other=0,
        )
        b2 = tl.load(Gathered2 + r_base + 4, mask=m2d_second, other=0.0)
        cands = tl.where(use_second, c2, c1)
        gids = tl.where(use_second, g2, g1)
        bads = tl.where(use_second, b2, b1)
    else:
        cands = c1
        gids = g1
        bads = b1

    mx = tl.max(cands, axis=1)
    best_r = tl.min(
        tl.where(m2d & (cands == mx[:, None]), r[None, :], RANK_PAD), axis=1
    )
    sampled = tl.sum(tl.where(r[None, :] == best_r[:, None], gids, 0), axis=1)
    sampled = tl.where(valid_node & (mx > -float("inf")), sampled, 0).to(tl.int64)

    node_ok = (tl.sum(bads, axis=1) == 0.0) & ((~valid_node) | (mx > -float("inf")))
    dist_ok = tl.min(tl.where(nm, node_ok.to(tl.int32), 1), axis=0) != 0

    if COMPUTE_RAW_LSE:
        raw_max_r = tl.load(Gathered1 + r_base + 5, mask=m2d, other=-float("inf"))
        raw_mass_r = tl.load(Gathered1 + r_base + 6, mask=m2d, other=0.0)
        g_raw_max = tl.max(raw_max_r, axis=1)
        g_raw_safe = tl.where(tl.abs(g_raw_max) < float("inf"), g_raw_max, 0.0)
        g_raw_mass = tl.sum(
            tl.where(
                m2d & (raw_max_r > -float("inf")),
                raw_mass_r * tl.exp(raw_max_r - g_raw_safe[:, None]),
                0.0,
            ),
            axis=1,
        )
        node_lse = tl.where(
            g_raw_max == -float("inf"), -float("inf"), g_raw_max + tl.log(g_raw_mass)
        )

    max_depth = tl.maximum(tl.max(tl.where(nm, depths, 0), axis=0), 0)
    if HAS_LIMITS:
        limit = tl.minimum(tl.maximum(tl.load(TokenLimits + b).to(tl.int32), 1), NODES)
    else:
        limit = NODES

    current = tl.full((), 0, tl.int32)
    path_len = tl.full((), 1, tl.int32)
    path = tl.where(n_offs == 0, 0, -1).to(tl.int32)
    emitted = tl.full((NODE_BLOCK,), -1, tl.int64)
    walking = act

    for step in tl.range(0, NODES - 1, num_stages=1):
        step_ok = walking & (step < max_depth) & (path_len < limit)
        prop = tl.sum(tl.where(n_offs == current, sampled, 0), axis=0)
        matches = nm & step_ok & (parents == current) & (tokens == prop)
        child = tl.min(tl.where(matches, n_offs, NODE_BLOCK), axis=0).to(tl.int32)
        found = step_ok & (child < NODE_BLOCK)
        emitted = tl.where(step_ok & (n_offs == path_len - 1), prop, emitted)
        path = tl.where(found & (n_offs == path_len), child, path)
        path_len += found.to(tl.int32)
        current = tl.where(found, child, current)
        walking = tl.where(step_ok, found, walking)

    term_prop = tl.sum(tl.where(n_offs == current, sampled, 0), axis=0)
    emitted = tl.where(walking & (n_offs == path_len - 1), term_prop, emitted)

    path_inputs = tl.full((NODE_BLOCK,), 0, tl.int64)
    if HAS_BASE_SAMPLE_IDX:
        base_sidx = tl.load(BaseSampleIdx + base + n_offs, mask=nm, other=0).to(
            tl.int64
        )
        base_sidx_0 = tl.load(BaseSampleIdx + base).to(tl.int64)
        path_sidx = tl.full((NODE_BLOCK,), 0, tl.int64)
    if COMPUTE_RAW_LSE:
        node_lse_0 = tl.sum(tl.where(n_offs == 0, node_lse, 0.0), axis=0)
        path_lse = tl.full((NODE_BLOCK,), 0.0, tl.float32)
    for k_i in tl.range(0, NODES, num_stages=1):
        p_node = tl.sum(tl.where(n_offs == k_i, path, 0), axis=0)
        tok_k = tl.sum(tl.where(n_offs == p_node, tokens, 0), axis=0)
        path_inputs = tl.where((n_offs == k_i) & (k_i < path_len), tok_k, path_inputs)
        safe_node = tl.minimum(tl.maximum(p_node, 0), NODES - 1)
        if HAS_BASE_SAMPLE_IDX:
            sidx_k = tl.sum(tl.where(n_offs == safe_node, base_sidx, 0), axis=0)
            path_sidx = tl.where(n_offs == k_i, sidx_k, path_sidx)
        if COMPUTE_RAW_LSE:
            lse_k = tl.sum(tl.where(n_offs == safe_node, node_lse, 0.0), axis=0)
            path_lse = tl.where(n_offs == k_i, lse_k, path_lse)

    hit_eos = tl.full((), False, tl.int1)
    if HAS_EOS and EOS_WIDTH > 0:
        slot = tl.load(RowSlotIds + b).to(tl.int64)
        slot_ok = (slot >= 0) & (slot < CAPACITY)
        safe_slot = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
        eos_cnt = tl.where(slot_ok, tl.load(EosCounts + safe_slot), 0)
        eos_hit = tl.zeros((NODE_BLOCK,), dtype=tl.int1)
        for e_i in tl.range(0, EOS_WIDTH, num_stages=1):
            ev = e_i < eos_cnt
            etok = tl.load(EosIds + safe_slot * EOS_WIDTH + e_i, mask=ev, other=-1).to(
                tl.int64
            )
            eos_hit = eos_hit | (ev & (n_offs < path_len) & (emitted == etok))
        hit_eos = tl.max(eos_hit.to(tl.int32), axis=0) != 0
        first_eos = tl.min(tl.where(eos_hit, n_offs + 1, NODE_BLOCK), axis=0).to(
            tl.int32
        )
        path_len = tl.minimum(path_len, first_eos)

    final_len = tl.where(act, path_len, 0)
    term_idx = tl.maximum(final_len - 1, 0)
    terminal = tl.sum(tl.where(n_offs == term_idx, path, 0), axis=0)
    bonus = tl.sum(tl.where(n_offs == term_idx, emitted, 0), axis=0)
    final_valid = act & dist_ok
    in_path = nm & (n_offs < final_len)
    offered = tl.where(act, tl.minimum(max_depth, tl.maximum(limit - 1, 0)), 0)
    accepted = tl.where(act, tl.maximum(final_len - 1, 0), 0)

    tl.store(OutPathLen + b, final_len)
    tl.store(OutPathNodes + base + n_offs, tl.where(in_path, path, 0), mask=nm)
    tl.store(OutEmittedTokens + base + n_offs, tl.where(in_path, emitted, -1), mask=nm)
    tl.store(
        OutPathInputTokens + base + n_offs, tl.where(in_path, path_inputs, 0), mask=nm
    )
    tl.store(OutTerminalNode + b, tl.where(act, terminal, 0))
    tl.store(OutBonusTokens + b, tl.where(act, bonus, 0))
    tl.store(OutOfferedDrafts + b, offered)
    tl.store(OutAcceptedDrafts + b, accepted)
    tl.store(OutValid + b, final_valid)
    tl.store(OutRngInc + b, tl.full((), 0, dtype=tl.int64))
    if HAS_BASE_SAMPLE_IDX:
        tl.store(
            OutPathSampleIdx + base + n_offs,
            tl.where(in_path, path_sidx, base_sidx_0),
            mask=nm,
        )
    if COMPUTE_RAW_LSE:
        tl.store(OutRawLse + base + n_offs, node_lse, mask=nm)
        tl.store(
            OutPathRawLse + base + n_offs,
            tl.where(in_path, path_lse, node_lse_0),
            mask=nm,
        )
    if WRITE_SURVIVAL:
        sm = n_offs < (NODES - 1)
        obs_s = final_valid & (n_offs < offered)
        surv_v = tl.where(obs_s, (n_offs < accepted).to(tl.float32), -1.0)
        tl.store(OutSurvival + b * (NODES - 1) + n_offs, surv_v, mask=sm)

    c_base = b * CARRY_BLOCK
    tl.store(OutCarrySrcRows + c_base, -1)
    cur_c = terminal
    want_tok = bonus
    carry_ok = act & (~hit_eos)
    for m_i in tl.range(1, CARRY_BLOCK, num_stages=1):
        has_cur = carry_ok & (cur_c >= 0) & (cur_c < NODES)
        match_m = nm & has_cur & (parents == cur_c) & (tokens == want_tok)
        child_m = tl.min(tl.where(match_m, n_offs, NODE_BLOCK), axis=0).to(tl.int32)
        ok_m = has_cur & (child_m < NODE_BLOCK)
        tl.store(OutCarrySrcRows + c_base + m_i, tl.where(ok_m, child_m, -1))
        next_want = tl.sum(tl.where(n_offs == child_m, sampled, 0), axis=0)
        carry_ok = ok_m
        cur_c = tl.where(ok_m, child_m, -1)
        want_tok = next_want


class PreparedVPTreeVerifier:
    """Vocabulary-parallel lossless Gumbel-Max tree verifier eliminating full-vocab logits AllGather.

    Computes exact MurmurHash3 Gumbel-Max and exact unmodified ``raw_lse [B, W]`` over each
    rank's local ``[B, W, V_local]`` FP32 shard and exchanges only 32 FP32 words per tree node
    via ``sampling_runtime`` (zero extra collectives for ``PreparedVocabularyParallelLogprobs``).
    When ``apply_filters=True``, integrates ``vocabulary_filter.filter_scores`` for exact
    distributed ``top_k``, ``top_p`` (including boundary ties across ranks), and ``min_p``
    filtering. When ``apply_filters=False``, skips unused filtered softmax-mass reductions.
    """

    def __init__(
        self,
        *,
        batch: int,
        nodes: int,
        local_vocab: int,
        vocab_size: int,
        start: int,
        world_size: int,
        device: torch.device | str,
        requests=None,
        apply_filters: bool = False,
        compute_raw_lse: bool = True,
        runtime=None,
        session=None,
        coordinator=None,
        name: str = "vp_tree_verify",
        gather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        filter_gather_fn: Callable[..., torch.Tensor] | None = None,
    ) -> None:
        dev = torch.device(device)
        self.batch = int(batch)
        self.nodes = int(nodes)
        if self.batch < 1:
            raise ValueError(
                f"PreparedVPTreeVerifier requires batch >= 1, got {self.batch}"
            )
        if not 1 <= self.nodes <= 64:
            raise ValueError(f"tree nodes must be in [1, 64], got {self.nodes}")
        self.rows = self.batch * self.nodes
        self.local_vocab = int(local_vocab)
        self.vocab_size = int(vocab_size)
        self.world_size = int(world_size)
        if self.local_vocab < 1 or self.vocab_size < 1 or self.world_size < 1:
            raise ValueError(
                f"PreparedVPTreeVerifier requires positive local_vocab, vocab_size, and world_size; "
                f"got {(self.local_vocab, self.vocab_size, self.world_size)}"
            )
        self.requests = requests
        self.has_requests = requests is not None
        self.apply_filters = bool(apply_filters and self.has_requests)
        self.compute_raw_lse = bool(compute_raw_lse)
        self.summary_words = _VP_SUMMARY_WORDS
        self.vocab_offset = persistent_copy(
            torch.tensor([int(start)], dtype=torch.int32, device=dev)
        )
        record_numeric_tensor(self.vocab_offset)

        # vocabulary_filter._mask updates 6-word partials with BLOCK=256; unfiltered runs use
        # 1024-col tiles for B <= 8 (filling 188 SMs) and 2048-col tiles for larger batches,
        # fusing the summary reduction via GPU-scope atomic arrival inside the score launch.
        self.score_block = (
            256 if self.apply_filters else (1024 if self.batch <= 8 else 2048)
        )
        self.score_blocks = triton.cdiv(self.local_vocab, self.score_block)
        self.block_t = max(16, triton.next_power_of_2(self.score_blocks))
        self.partial_words = 6 if self.apply_filters else 5
        self.rank_pad = max(2, triton.next_power_of_2(self.world_size))
        self.fuse_summary = not self.apply_filters
        self.arrival_counts = (
            persistent_zeros((self.rows,), torch.int32, dev)
            if self.fuse_summary
            else None
        )
        if self.arrival_counts is not None:
            record_numeric_tensor(self.arrival_counts)

        self._use_gather_fn = gather_fn is not None
        self._gather_fn = gather_fn
        self._filter_gather_fn = filter_gather_fn
        self.gather = None
        self.filter_gather = None
        self.rank_major = False
        if self.world_size > 1 and self._use_gather_fn:
            if self.apply_filters and self._filter_gather_fn is None:
                raise ValueError(
                    "PreparedVPTreeVerifier requires filter_gather_fn when apply_filters=True, "
                    "world_size > 1, and gather_fn is provided"
                )
        elif self.world_size > 1:
            if runtime is None:
                raise ValueError(
                    "PreparedVPTreeVerifier requires runtime when world_size > 1"
                )
            self.rank_major = allgather_is_rank_major(runtime)
            sum_ex = torch.zeros(
                (self.rows, self.summary_words), dtype=torch.float32, device=dev
            )
            gat_shape = (
                (self.world_size, self.rows, self.summary_words)
                if self.rank_major
                else (self.rows, self.world_size * self.summary_words)
            )
            gat_ex = torch.zeros(gat_shape, dtype=torch.float32, device=dev)
            self.gather = PreparedAllGather(
                sum_ex,
                gat_ex,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.gather",
            ).functional(session=session)
            if self.apply_filters:
                # SmP2PAllGather and DmaAllReduce do not support gated gathers; use an
                # un-gated PreparedAllGather on rank-major transports and keep gated gathers
                # on RoCE and DcpAllToAll.
                self.filter_gather = PreparedAllGather(
                    sum_ex,
                    gat_ex,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=f"{name}.filter_gather",
                    has_gate=not self.rank_major,
                ).functional(session=session)

    def _resolve_gathered_rank_major(self, gathered: torch.Tensor) -> bool:
        if self.world_size == 1:
            return False
        if not self._use_gather_fn:
            return self.rank_major
        shape = tuple(gathered.shape)
        if shape == (self.world_size, self.rows, self.summary_words):
            return True
        if shape == (self.rows, self.world_size * self.summary_words):
            return False
        raise ValueError(
            f"gather_fn returned shape {shape}; expected {(self.rows, self.world_size * self.summary_words)} "
            f"or {(self.world_size, self.rows, self.summary_words)}"
        )

    def __call__(
        self,
        tree: Any,
        local_logits: torch.Tensor,
        *,
        seeds: torch.Tensor,
        root_positions: torch.Tensor,
        active: torch.Tensor,
        slots: torch.Tensor | None = None,
        temperature: float | torch.Tensor = 1.0,
        token_limits: torch.Tensor | None = None,
        eos_ids: torch.Tensor | None = None,
        eos_counts: torch.Tensor | None = None,
        carry_block: int = DEFAULT_CARRY_BLOCK,
        base_sample_indices: torch.Tensor | None = None,
    ) -> TreeVerificationResult:
        carry_block = _validate_carry_block(carry_block)
        batch, nodes = (int(x) for x in tree.tokens.shape)
        if batch != self.batch or nodes != self.nodes:
            raise ValueError(
                f"Expected tree [{self.batch}, {self.nodes}], got {(batch, nodes)}"
            )
        if local_logits.ndim == 3:
            logits_flat = local_logits.reshape(self.rows, self.local_vocab).contiguous()
        else:
            logits_flat = local_logits.contiguous()
        if logits_flat.shape != (self.rows, self.local_vocab):
            raise ValueError(
                f"Expected local_logits {(self.rows, self.local_vocab)}, got {tuple(logits_flat.shape)}"
            )

        device = logits_flat.device
        active_b = active.to(device=device, dtype=torch.bool).contiguous()
        depths_flat = tree.depths.reshape(-1).contiguous()
        seeds_c = seeds.to(device=device, dtype=torch.int64).contiguous()
        root_pos_c = root_positions.to(device=device, dtype=torch.int64).contiguous()

        has_temps = isinstance(temperature, torch.Tensor)
        temps_t = (
            temperature.to(device=device, dtype=torch.float32)
            .reshape(batch)
            .contiguous()
            if has_temps
            else logits_flat
        )
        fixed_temp = 1.0 if has_temps else float(temperature)

        if self.has_requests:
            if slots is None:
                raise ValueError(
                    "PreparedVPTreeVerifier with requests requires runtime slots"
                )
            slots_c = slots.to(device=device, dtype=torch.int32).contiguous()
            params = self.requests.parameters
            top_k_t = self.requests.top_k
            histogram = self.requests.histogram
            grammar_mask = self.requests.grammar_mask
            grammar_enabled = self.requests.grammar_enabled
            capacity = int(self.requests.capacity)
            hist_stride = int(histogram.stride(0))
            mask_stride = int(grammar_mask.stride(0))
        else:
            if (eos_ids is not None or eos_counts is not None) and slots is None:
                raise ValueError(
                    "PreparedVPTreeVerifier requires runtime slots when eos_ids or eos_counts are provided"
                )
            # Dummy pointer placeholders for HAS_REQUESTS=False in score/reduce kernels (never read for EOS).
            slots_c = depths_flat
            params = logits_flat
            top_k_t = depths_flat
            histogram = depths_flat
            grammar_mask = depths_flat
            grammar_enabled = depths_flat
            capacity = 1
            hist_stride = 0
            mask_stride = 0

        scores = (
            torch.empty(
                (self.rows, self.local_vocab), dtype=torch.float32, device=device
            )
            if self.apply_filters
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        partials = torch.empty(
            (self.rows, self.partial_words, self.score_blocks),
            dtype=torch.float32,
            device=device,
        )
        raw_partials = (
            torch.empty(
                (self.rows, 2, self.score_blocks), dtype=torch.float32, device=device
            )
            if (self.apply_filters and self.compute_raw_lse)
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        summary1 = torch.empty(
            (self.rows, self.summary_words), dtype=torch.float32, device=device
        )
        arrival_arg = (
            self.arrival_counts
            if self.fuse_summary and self.arrival_counts is not None
            else torch.empty((1,), dtype=torch.int32, device=device)
        )

        score_warps = 8 if self.score_block >= 1024 else 4
        torch.library.wrap_triton(_vp_tree_gumbel_score_kernel)[
            (self.rows, self.score_blocks)
        ](
            logits_flat,
            self.vocab_offset,
            tree.tokens.contiguous(),
            tree.parents.contiguous(),
            depths_flat,
            active_b,
            seeds_c,
            root_pos_c,
            slots_c,
            params,
            top_k_t,
            histogram,
            grammar_mask,
            grammar_enabled,
            temps_t,
            scores,
            partials,
            raw_partials,
            arrival_arg,
            summary1,
            logits_flat.stride(0),
            hist_stride,
            mask_stride,
            NODES=nodes,
            LOCAL_V=self.local_vocab,
            VOCAB=self.vocab_size,
            CAPACITY=capacity,
            BLOCK_V=self.score_block,
            BLOCKS=self.score_blocks,
            PARTIAL_WORDS=self.partial_words,
            HAS_REQUESTS=self.has_requests,
            APPLY_FILTERS=self.apply_filters,
            WRITE_SCORES=self.apply_filters,
            COMPUTE_RAW_LSE=self.compute_raw_lse,
            HAS_TEMPERATURES=has_temps,
            FIXED_TEMP=fixed_temp,
            FUSE_SUMMARY=self.fuse_summary,
            BLOCK_T=self.block_t,
            SUMMARY_WORDS=self.summary_words,
            num_warps=score_warps,
        )
        if not self.fuse_summary:
            torch.library.wrap_triton(_vp_tree_reduce_summary_kernel)[(self.rows,)](
                partials,
                raw_partials,
                summary1,
                slots_c,
                BLOCKS=self.score_blocks,
                BLOCK_T=self.block_t,
                PARTIAL_WORDS=self.partial_words,
                SUMMARY_WORDS=self.summary_words,
                HAS_GATE=False,
                APPLY_FILTERS=self.apply_filters,
                COMPUTE_RAW_LSE=self.compute_raw_lse,
                num_warps=1,
            )
        if self.world_size == 1:
            gathered1 = summary1
        elif self._use_gather_fn:
            gathered1 = self._gather_fn(summary1)
        else:
            gathered1 = self.gather(summary1)
        use_rank_major = self._resolve_gathered_rank_major(gathered1)

        active_gate = None
        gathered2 = gathered1
        if self.apply_filters:
            from .vocabulary_filter import filter_scores

            def _single_gather(src, output=None, gate=None):
                if output is None:
                    return src.clone()
                output.copy_(src)
                return output

            f_gather = (
                _single_gather
                if self.world_size == 1
                else (
                    self._filter_gather_fn
                    if self._use_gather_fn
                    else self.filter_gather
                )
            )
            if use_rank_major:
                # vocabulary_filter.filter_scores reads batch-major [rows, world * 32] records.
                filter_records = (
                    gathered1.transpose(0, 1)
                    .reshape(self.rows, self.world_size * self.summary_words)
                    .contiguous()
                )

                def _batch_major_filter_gather(src, output=None, gate=None):
                    raw = f_gather(src, gate=gate)
                    bm = raw.transpose(0, 1).reshape(
                        self.rows, self.world_size * self.summary_words
                    )
                    if output is None:
                        return bm.contiguous()
                    output.copy_(bm)
                    return output

                filter_gather_arg = _batch_major_filter_gather
            else:
                filter_records = gathered1
                filter_gather_arg = f_gather

            active_gate = filter_scores(
                scores,
                None,
                partials,
                filter_records,
                slots_c,
                params,
                top_k_t,
                filter_gather_arg,
                width=nodes,
                vocabulary=self.vocab_size,
                world=self.world_size,
            )
            torch.library.wrap_triton(_vp_tree_post_filter_gumbel_kernel)[
                (self.rows, self.score_blocks)
            ](
                scores,
                self.vocab_offset,
                depths_flat,
                active_b,
                seeds_c,
                root_pos_c,
                slots_c,
                params,
                temps_t,
                partials,
                active_gate,
                NODES=nodes,
                LOCAL_V=self.local_vocab,
                VOCAB=self.vocab_size,
                CAPACITY=capacity,
                BLOCK_V=self.score_block,
                BLOCKS=self.score_blocks,
                PARTIAL_WORDS=self.partial_words,
                HAS_REQUESTS=self.has_requests,
                HAS_TEMPERATURES=has_temps,
                FIXED_TEMP=fixed_temp,
                num_warps=score_warps,
            )
            summary2 = torch.empty(
                (self.rows, self.summary_words), dtype=torch.float32, device=device
            )
            # Reduce unconditionally so summary2 always contains defined records for
            # un-gated rank-major transports even when active_gate == 0.
            torch.library.wrap_triton(_vp_tree_reduce_summary_kernel)[(self.rows,)](
                partials,
                raw_partials,
                summary2,
                active_gate,
                BLOCKS=self.score_blocks,
                BLOCK_T=self.block_t,
                PARTIAL_WORDS=self.partial_words,
                SUMMARY_WORDS=self.summary_words,
                HAS_GATE=False,
                APPLY_FILTERS=True,
                COMPUTE_RAW_LSE=False,
                num_warps=1,
            )
            if self.world_size == 1:
                gathered2 = summary2
            elif self._use_gather_fn:
                gathered2 = f_gather(summary2, gate=active_gate)
            else:
                # Keep gathered1 intact for raw_lse words 5..6 and pre-initialize
                # gated transports so gathered2 never holds uninitialized memory.
                gathered2_out = (
                    torch.zeros_like(gathered1)
                    if getattr(self.filter_gather, "gated", False)
                    else None
                )
                gathered2 = self.filter_gather(
                    summary2, output=gathered2_out, gate=active_gate
                )
            if self._resolve_gathered_rank_major(gathered2) != use_rank_major:
                raise ValueError(
                    f"filter_gather_fn returned shape {tuple(gathered2.shape)} that does not match "
                    f"gather_fn layout (rank_major={use_rank_major})"
                )

        has_limits = token_limits is not None
        row_slots_eos = (
            slots_c
            if self.has_requests
            else (
                slots.to(device=device, dtype=torch.int32).contiguous()
                if slots is not None
                else None
            )
        )
        has_eos = (
            eos_ids is not None
            and eos_counts is not None
            and row_slots_eos is not None
            and eos_ids.shape[1] > 0
        )
        eos_width = int(eos_ids.shape[1]) if has_eos else 0
        eos_capacity = int(eos_ids.shape[0]) if has_eos else 1
        has_base_sidx = base_sample_indices is not None
        write_survival = nodes > 1

        path_len = torch.empty((batch,), dtype=torch.int32, device=device)
        path_nodes = torch.empty((batch, nodes), dtype=torch.int32, device=device)
        emitted_tokens = torch.empty((batch, nodes), dtype=torch.int64, device=device)
        path_input_tokens = torch.empty(
            (batch, nodes), dtype=torch.int64, device=device
        )
        terminal_node = torch.empty((batch,), dtype=torch.int32, device=device)
        bonus_tokens = torch.empty((batch,), dtype=torch.int64, device=device)
        offered_drafts = torch.empty((batch,), dtype=torch.int32, device=device)
        accepted_drafts = torch.empty((batch,), dtype=torch.int32, device=device)
        carry_src_rows = torch.empty(
            (batch, carry_block), dtype=torch.int32, device=device
        )
        valid = torch.empty((batch,), dtype=torch.bool, device=device)
        rng_increment = torch.empty((batch,), dtype=torch.int64, device=device)
        survival = (
            torch.empty((batch, nodes - 1), dtype=torch.float32, device=device)
            if write_survival
            else torch.empty((batch, 0), dtype=torch.float32, device=device)
        )
        survival_arg = (
            survival
            if write_survival
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        raw_lse_out = (
            torch.empty((batch, nodes), dtype=torch.float32, device=device)
            if self.compute_raw_lse
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        path_raw_lse_out = (
            torch.empty((batch, nodes), dtype=torch.float32, device=device)
            if self.compute_raw_lse
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        path_sample_idx_out = (
            torch.empty((self.rows,), dtype=torch.int64, device=device)
            if has_base_sidx
            else torch.empty((1,), dtype=torch.int64, device=device)
        )

        torch.library.wrap_triton(_vp_tree_pick_and_walk_kernel)[(batch,)](
            gathered1,
            gathered2,
            active_gate if active_gate is not None else slots_c,
            tree.tokens.contiguous(),
            tree.parents.contiguous(),
            tree.depths.contiguous(),
            active_b,
            token_limits.to(torch.int32).contiguous() if has_limits else slots_c,
            row_slots_eos if has_eos else depths_flat,
            eos_ids.to(device=device).contiguous() if has_eos else depths_flat,
            eos_counts.to(device=device, dtype=torch.int32).contiguous()
            if has_eos
            else depths_flat,
            base_sample_indices.to(torch.int64).reshape(self.rows).contiguous()
            if has_base_sidx
            else seeds_c,
            path_len,
            path_nodes,
            emitted_tokens,
            path_input_tokens,
            terminal_node,
            bonus_tokens,
            offered_drafts,
            accepted_drafts,
            carry_src_rows,
            valid,
            rng_increment,
            survival_arg,
            raw_lse_out,
            path_raw_lse_out,
            path_sample_idx_out,
            NODES=nodes,
            NODE_BLOCK=max(16, triton.next_power_of_2(nodes)),
            ROWS=self.rows,
            WORLD=self.world_size,
            RANK_PAD=self.rank_pad,
            SUMMARY_WORDS=self.summary_words,
            CARRY_BLOCK=carry_block,
            CAPACITY=eos_capacity,
            EOS_WIDTH=eos_width,
            HAS_GATE=active_gate is not None,
            HAS_LIMITS=has_limits,
            HAS_EOS=has_eos,
            COMPUTE_RAW_LSE=self.compute_raw_lse,
            WRITE_SURVIVAL=write_survival,
            HAS_BASE_SAMPLE_IDX=has_base_sidx,
            RANK_MAJOR=use_rank_major,
            num_warps=1,
        )
        acceptance = SpeculativeAcceptance(
            token_ids=emitted_tokens,
            proposed_count=path_len,
            accepted_drafts=accepted_drafts,
            offered_drafts=offered_drafts,
            valid=valid,
            rng_increment=rng_increment,
            survival=survival,
        )
        return TreeVerificationResult(
            path_len=path_len,
            path_nodes=path_nodes,
            emitted_tokens=emitted_tokens,
            path_input_tokens=path_input_tokens,
            terminal_node=terminal_node,
            bonus_tokens=bonus_tokens,
            carry_top8_ids=None,
            carry_top8_probs=None,
            carry_src_rows=carry_src_rows,
            acceptance=acceptance,
            raw_lse=raw_lse_out if self.compute_raw_lse else None,
            path_raw_lse=path_raw_lse_out if self.compute_raw_lse else None,
            path_sample_indices=path_sample_idx_out if has_base_sidx else None,
        )


def map_tree_sample_indices_to_accepted_path(
    base_sample_indices: torch.Tensor,
    path_nodes: torch.Tensor,
    *,
    batch: int,
    width: int,
) -> torch.Tensor:
    """Remap verification sample_indices along accepted tree path nodes for Helios logprob commit."""
    if batch < 1 or width < 1:
        raise ValueError(
            f"batch and width must be >= 1, got batch={batch}, width={width}"
        )
    if base_sample_indices.numel() != batch * width:
        raise ValueError(
            f"base_sample_indices must have {batch * width} elements, got {base_sample_indices.numel()}"
        )
    if tuple(path_nodes.shape) != (batch, width):
        raise ValueError(
            f"path_nodes must have shape {(batch, width)}, got {tuple(path_nodes.shape)}"
        )
    grid = base_sample_indices.reshape(batch, width)
    safe_nodes = path_nodes.to(torch.int64).clamp(0, width - 1)
    return grid.gather(1, safe_nodes).reshape(-1).contiguous()


__all__ = [
    "DEFAULT_CARRY_BLOCK",
    "DEFAULT_CARRY_TOPK",
    "DEFAULT_MASK_TOKEN_ID",
    "PreparedVPTreeVerifier",
    "TreeVerificationResult",
    "gumbel32",
    "gumbel32_cpu",
    "map_tree_sample_indices_to_accepted_path",
    "murmur3_hash32",
    "murmur3_hash32_cpu",
    "sample_and_match_tree_verify",
]
