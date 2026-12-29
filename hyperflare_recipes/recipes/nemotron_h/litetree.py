# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LiteTree draft head, per-request Markov tables, ragged/packed tree verification, and compaction."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.grammar_delivery import resolve_grammar_delivery
from hyperflare_recipes.components.paged_batch import Metadata, PreparedBatch
from hyperflare_recipes.components.probability_normalization import PreparedProbabilityNormalization
from hyperflare_recipes.components.shortlist_topk import can_shortlist_topk, shortlist_topk_logprobs
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeCommit,
    SpeculativeAcceptance,
    TARGET_RNG_DOMAIN,
    _mask_invalid_scores,
)
from ignition.components.flashinfer_sampling import (
    filter_probabilities_out,
    probability_filter_workspace_size,
)
from ignition.components.grammar_delivery import (
    PreparedGrammarWait,
    publish_grammar_proposals,
)
from ignition.components.state import save_hidden
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy

LITETREE_DEPTH = 7
LITETREE_CANDIDATES = 20
LITETREE_MK_ENTRIES = 8
LITETREE_NONE_FLOOR = 1e-6
LITETREE_EPS_F = 1e-3
_SCORE_BLOCK = 4096


@triton.jit
def _splitmix_gumbel(seed, pos, token):
    """Deterministic SplitMix64 Gumbel(0, 1) noise keyed on (seed, pos, token), shared by hedge and verifier."""
    x = (
        seed.to(tl.uint64) * tl.full((), 0x9E3779B97F4A7C15, dtype=tl.uint64)
        ^ (pos.to(tl.uint64) + tl.full((), 0xBF58476D1CE4E5B9, dtype=tl.uint64))
        * tl.full((), 0x94D049BB133111EB, dtype=tl.uint64)
        ^ (token.to(tl.uint64) + tl.full((), 0x100000001B3, dtype=tl.uint64))
        * tl.full((), 0xD6E8FEB86659FD93, dtype=tl.uint64)
    )
    x = (x ^ (x >> 30)) * tl.full((), 0xBF58476D1CE4E5B9, dtype=tl.uint64)
    x = (x ^ (x >> 27)) * tl.full((), 0x94D049BB133111EB, dtype=tl.uint64)
    x = x ^ (x >> 31)
    u32 = (x >> 40).to(tl.int32)
    u = (u32.to(tl.float32) + 0.5) * tl.full((), 1.0 / 16777216.0, dtype=tl.float32)
    u = tl.minimum(tl.maximum(u, tl.full((), 1e-7, dtype=tl.float32)), tl.full((), 1.0 - 1e-7, dtype=tl.float32))
    return (-tl.log(-tl.log(u))).to(tl.float32)


# ---------------------------------------------------------------------------
# Per-request Markov bigram tables (NG + TR)
# ---------------------------------------------------------------------------


@triton.jit
def _markov_clear_kernel(
    NgIds, NgCnt, NgSt, TrIds, TrP, Clock, MkGen, LastTok,
    Starts, Lengths, RowSlots, ReqGen,
    CAPACITY: tl.constexpr, V: tl.constexpr, MK_S: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0)
    chunk = tl.program_id(1)
    if tl.load(Lengths + b) <= 0:
        return
    slot = tl.load(RowSlots + b).to(tl.int64)
    if (slot < 0) | (slot >= CAPACITY):
        return
    start = tl.load(Starts + b)
    rgen = tl.load(ReqGen + slot) + 1
    mgen = tl.load(MkGen + slot)
    if (start != 0) & (mgen == rgen):
        return
    row_base = slot * V * MK_S
    v_idx = chunk * BLOCK_V + tl.arange(0, BLOCK_V)
    vm = v_idx < V
    for k in tl.static_range(MK_S):
        off = row_base + v_idx.to(tl.int64) * MK_S + k
        tl.store(NgIds + off, -1, mask=vm)
        tl.store(NgCnt + off, 0, mask=vm)
        tl.store(NgSt + off, -1, mask=vm)
        tl.store(TrIds + off, -1, mask=vm)
        tl.store(TrP + off, 0.0, mask=vm)
    if chunk == 0:
        tl.store(Clock + slot, 0)
        tl.store(LastTok + slot, -1)


@triton.jit
def _lru_put_device(NgIds, NgCnt, NgSt, row_base, a, c, stamp, MK_S: tl.constexpr):
    entry_base = row_base + a * MK_S
    hit = -1
    min_k = 0
    min_st = 0x7FFFFFFF
    for k in tl.static_range(MK_S):
        kid = tl.load(NgIds + entry_base + k)
        kst = tl.load(NgSt + entry_base + k)
        if (hit < 0) & (kid == c):
            hit = k
        if kst < min_st:
            min_st = kst
            min_k = k
    if hit >= 0:
        cnt = tl.load(NgCnt + entry_base + hit)
        tl.store(NgCnt + entry_base + hit, cnt + 1)
        tl.store(NgSt + entry_base + hit, stamp)
    else:
        tl.store(NgIds + entry_base + min_k, c)
        tl.store(NgCnt + entry_base + min_k, 1)
        tl.store(NgSt + entry_base + min_k, stamp)


@triton.jit
def _markov_prefill_ng_kernel(
    NgIds, NgCnt, NgSt, Clock, MkGen, LastTok,
    TokenIds, QueryStartLoc, Lengths, RowSlots, ReqGen, PendingToken,
    CAPACITY: tl.constexpr, V: tl.constexpr, MK_S: tl.constexpr,
    APPEND_PENDING: tl.constexpr,
):
    b = tl.program_id(0)
    length = tl.load(Lengths + b)
    if length <= 0:
        return
    slot = tl.load(RowSlots + b).to(tl.int64)
    if (slot < 0) | (slot >= CAPACITY):
        return
    q0 = tl.load(QueryStartLoc + b).to(tl.int64)
    clk = tl.load(Clock + slot)
    prev = tl.load(LastTok + slot)
    row_base = slot * V * MK_S
    for i in range(length):
        tok = tl.load(TokenIds + q0 + i)
        if (prev >= 0) & (prev < V) & (tok >= 0) & (tok < V):
            clk += 1
            _lru_put_device(NgIds, NgCnt, NgSt, row_base, prev, tok.to(tl.int32), clk, MK_S)
        prev = tok
    if APPEND_PENDING:
        pend = tl.load(PendingToken + slot)
        if (pend >= 0) & (pend < V):
            if (prev >= 0) & (prev < V):
                clk += 1
                _lru_put_device(NgIds, NgCnt, NgSt, row_base, prev, pend.to(tl.int32), clk, MK_S)
            prev = pend
    tl.store(Clock + slot, clk)
    tl.store(LastTok + slot, prev)
    tl.store(MkGen + slot, tl.load(ReqGen + slot) + 1)


@triton.jit
def _markov_feature_kernel(
    NgIds, NgCnt, TrIds, TrP, MkGen, ReqGen,
    Ids20, Root, RowSlots, OutF,
    CAPACITY: tl.constexpr, V: tl.constexpr,
    D: tl.constexpr, NS: tl.constexpr, K: tl.constexpr, K_PAD: tl.constexpr,
    MK_S: tl.constexpr, EPS_F: tl.constexpr,
):
    """Compute LiteTree MK-A feature F[b, j, s, c] matching MarkovRef.feature."""
    b = tl.program_id(0)
    j = tl.program_id(1)
    s = tl.program_id(2)
    slot = tl.load(RowSlots + b).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    if (j == 0) | (s == K):
        tau = tl.load(Root + b).to(tl.int64)
    else:
        tau = tl.load(Ids20 + (b * D + (j - 1)) * K + s).to(tl.int64)
    ks = tl.arange(0, K_PAD)
    km = ks < K
    cand = tl.load(Ids20 + (b * D + j) * K + ks, mask=km, other=-2).to(tl.int32)
    gen_ok = tl.load(MkGen + safe) == (tl.load(ReqGen + safe) + 1)
    valid_tau = (slot >= 0) & (slot < CAPACITY) & gen_ok & (tau >= 0) & (tau < V)
    cn = tl.zeros((K_PAD,), dtype=tl.float32)
    tq = tl.zeros((K_PAD,), dtype=tl.float32)
    if valid_tau:
        entry = (safe * V + tau) * MK_S
        for mk in tl.static_range(MK_S):
            gid = tl.load(NgIds + entry + mk)
            gcn = tl.load(NgCnt + entry + mk).to(tl.float32)
            tid = tl.load(TrIds + entry + mk)
            tp = tl.load(TrP + entry + mk)
            cn += tl.where(km & (gid == cand), gcn, 0.0)
            tq += tl.where(km & (tid == cand), tp, 0.0)
    sn = tl.sum(cn, axis=0)
    st = tl.sum(tq, axis=0)
    avn = sn > 0.0
    avt = st > 0.0
    pn = tl.where(avn, cn / tl.where(avn, sn, 1.0), 0.0)
    pt = tl.where(avt, tq / tl.where(avt, st, 1.0), 0.0)
    m = tl.where(avn & avt, 0.5 * (pn + pt), tl.where(avn, pn, tl.where(avt, pt, 0.0)))
    feat = tl.log(1.0 + m / EPS_F)
    feat = feat.to(tl.float16).to(tl.bfloat16).to(tl.float32)
    out_base = ((b.to(tl.int64) * D + j) * NS + s) * K
    tl.store(OutF + out_base + ks, feat, mask=km)


@triton.jit
def _markov_verify_update_packed_kernel(
    NgIds, NgCnt, NgSt, TrIds, TrP, Clock, MkGen, LastTok,
    TreeTokens, TreePath, EmittedCount, AccTokens,
    QueryStartLoc, Lengths, Ids8Packed, P8Packed, RowSlots, ReqGen, Active,
    CAPACITY: tl.constexpr, V: tl.constexpr, W: tl.constexpr, PACKED: tl.constexpr, MK_S: tl.constexpr,
):
    b = tl.program_id(0)
    if tl.load(Active + b) == 0:
        return
    emitted = tl.load(EmittedCount + b)
    len_b = tl.load(Lengths + b)
    if (emitted <= 0) | (len_b <= 0):
        return
    slot = tl.load(RowSlots + b).to(tl.int64)
    if (slot < 0) | (slot >= CAPACITY):
        return
    if tl.load(MkGen + slot) != (tl.load(ReqGen + slot) + 1):
        return
    q0 = tl.load(QueryStartLoc + b).to(tl.int64)
    row_base = slot * V * MK_S
    for nd in range(len_b):
        if (q0 + nd >= 0) & (q0 + nd < PACKED):
            tok = tl.load(TreeTokens + b * W + nd).to(tl.int64)
            if (tok >= 0) & (tok < V):
                entry = row_base + tok * MK_S
                src_base = (q0 + nd) * MK_S
                for mk in tl.static_range(MK_S):
                    tl.store(TrIds + entry + mk, tl.load(Ids8Packed + src_base + mk).to(tl.int32))
                    tl.store(TrP + entry + mk, tl.load(P8Packed + src_base + mk))
    clk = tl.load(Clock + slot)
    prev = tl.load(TreeTokens + b * W + tl.load(TreePath + b * W + 0)).to(tl.int64)
    for r in range(W):
        if r < emitted:
            nxt = tl.load(AccTokens + b * W + r).to(tl.int64)
            if (prev >= 0) & (prev < V) & (nxt >= 0) & (nxt < V):
                clk += 1
                _lru_put_device(NgIds, NgCnt, NgSt, row_base, prev, nxt.to(tl.int32), clk, MK_S)
            prev = nxt
    tl.store(Clock + slot, clk)
    tl.store(LastTok + slot, prev)


@torch.library.custom_op(
    "flare::litetree_markov_absorb",
    mutates_args=("ng_ids", "ng_cnt", "ng_st", "tr_ids", "tr_p", "clock", "generation", "last_token"),
)
def _markov_absorb_op(
    ng_ids: torch.Tensor,
    ng_cnt: torch.Tensor,
    ng_st: torch.Tensor,
    tr_ids: torch.Tensor,
    tr_p: torch.Tensor,
    clock: torch.Tensor,
    generation: torch.Tensor,
    last_token: torch.Tensor,
    token_ids: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    row_slots: torch.Tensor,
    req_generations: torch.Tensor,
    pending_token: torch.Tensor,
    capacity: int,
    vocab_size: int,
    entries: int,
    sample: bool,
) -> None:
    batch = int(lengths.numel())
    block_v = 512
    chunks = triton.cdiv(vocab_size, block_v)
    _markov_clear_kernel[(batch, chunks)](
        ng_ids, ng_cnt, ng_st, tr_ids, tr_p,
        clock, generation, last_token,
        starts, lengths, row_slots, req_generations,
        CAPACITY=capacity, V=vocab_size, MK_S=entries, BLOCK_V=block_v,
        num_warps=4,
    )
    _markov_prefill_ng_kernel[(batch,)](
        ng_ids, ng_cnt, ng_st, clock, generation, last_token,
        token_ids, query_start_loc, lengths, row_slots, req_generations, pending_token,
        CAPACITY=capacity, V=vocab_size, MK_S=entries,
        APPEND_PENDING=bool(sample),
        num_warps=1,
    )


@_markov_absorb_op.register_fake
def _fake_markov_absorb_op(
    ng_ids, ng_cnt, ng_st, tr_ids, tr_p, clock, generation, last_token,
    token_ids, starts, lengths, query_start_loc, row_slots, req_generations, pending_token,
    capacity, vocab_size, entries, sample,
):
    pass


@torch.library.custom_op("flare::litetree_markov_features", mutates_args=("out",))
def _markov_features_op(
    ng_ids: torch.Tensor,
    ng_cnt: torch.Tensor,
    tr_ids: torch.Tensor,
    tr_p: torch.Tensor,
    generation: torch.Tensor,
    req_generations: torch.Tensor,
    ids20: torch.Tensor,
    root: torch.Tensor,
    row_slots: torch.Tensor,
    out: torch.Tensor,
    capacity: int,
    vocab_size: int,
    entries: int,
) -> None:
    batch, depth, k = ids20.shape
    ns = out.shape[2]
    _markov_feature_kernel[(batch, depth, ns)](
        ng_ids, ng_cnt, tr_ids, tr_p, generation, req_generations,
        ids20, root, row_slots, out,
        CAPACITY=capacity, V=vocab_size,
        D=depth, NS=ns, K=k, K_PAD=max(16, triton.next_power_of_2(k)),
        MK_S=entries, EPS_F=LITETREE_EPS_F,
        num_warps=1,
    )


@_markov_features_op.register_fake
def _fake_markov_features_op(
    ng_ids, ng_cnt, tr_ids, tr_p, generation, req_generations,
    ids20, root, row_slots, out, capacity, vocab_size, entries,
):
    pass


@torch.library.custom_op(
    "flare::litetree_markov_update",
    mutates_args=("ng_ids", "ng_cnt", "ng_st", "tr_ids", "tr_p", "clock", "generation", "last_token"),
)
def _markov_update_op(
    ng_ids: torch.Tensor,
    ng_cnt: torch.Tensor,
    ng_st: torch.Tensor,
    tr_ids: torch.Tensor,
    tr_p: torch.Tensor,
    clock: torch.Tensor,
    generation: torch.Tensor,
    last_token: torch.Tensor,
    tree_tokens: torch.Tensor,
    tree_path: torch.Tensor,
    emitted_count: torch.Tensor,
    acc_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    ids8_packed: torch.Tensor,
    p8_packed: torch.Tensor,
    row_slots: torch.Tensor,
    req_generations: torch.Tensor,
    active: torch.Tensor,
    capacity: int,
    vocab_size: int,
    entries: int,
) -> None:
    batch, width = tree_tokens.shape
    packed = int(ids8_packed.shape[0])
    _markov_verify_update_packed_kernel[(batch,)](
        ng_ids, ng_cnt, ng_st, tr_ids, tr_p,
        clock, generation, last_token,
        tree_tokens, tree_path, emitted_count,
        acc_tokens, query_start_loc, lengths,
        ids8_packed, p8_packed,
        row_slots, req_generations, active,
        CAPACITY=capacity, V=vocab_size, W=width, PACKED=packed, MK_S=entries,
        num_warps=1,
    )


@_markov_update_op.register_fake
def _fake_markov_update_op(
    ng_ids, ng_cnt, ng_st, tr_ids, tr_p, clock, generation, last_token,
    tree_tokens, tree_path, emitted_count, acc_tokens, query_start_loc, lengths,
    ids8_packed, p8_packed, row_slots, req_generations, active, capacity, vocab_size, entries,
):
    pass


class LiteTreeMarkovState:
    """Per-request device Markov bigram tables (NG + TR) for LiteTree."""

    def __init__(self, capacity: int, vocab_size: int, device: torch.device, *, entries: int = LITETREE_MK_ENTRIES):
        self.capacity = int(capacity)
        self.vocab_size = int(vocab_size)
        self.entries = int(entries)
        self.device = device
        i32 = dict(dtype=torch.int32, device=device)
        self.ng_ids = torch.full((self.capacity, self.vocab_size, self.entries), -1, **i32)
        self.ng_cnt = torch.zeros((self.capacity, self.vocab_size, self.entries), **i32)
        self.ng_st = torch.full((self.capacity, self.vocab_size, self.entries), -1, **i32)
        self.tr_ids = torch.full((self.capacity, self.vocab_size, self.entries), -1, **i32)
        self.tr_p = torch.zeros((self.capacity, self.vocab_size, self.entries), dtype=torch.float32, device=device)
        self.clock = torch.zeros((self.capacity,), **i32)
        self.generation = torch.zeros((self.capacity,), dtype=torch.int64, device=device)
        self.last_token = torch.full((self.capacity,), -1, dtype=torch.int64, device=device)
        self.async_grammar_gen = torch.zeros((self.capacity,), dtype=torch.int64, device=device)

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.state_tensors().values())

    def state_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "ng_ids": self.ng_ids,
            "ng_cnt": self.ng_cnt,
            "ng_st": self.ng_st,
            "tr_ids": self.tr_ids,
            "tr_p": self.tr_p,
            "clock": self.clock,
            "generation": self.generation,
            "last_token": self.last_token,
            "async_grammar_gen": self.async_grammar_gen,
        }

    def clear_all(self):
        self.ng_ids.fill_(-1)
        self.ng_cnt.zero_()
        self.ng_st.fill_(-1)
        self.tr_ids.fill_(-1)
        self.tr_p.zero_()
        self.clock.zero_()
        self.generation.zero_()
        self.last_token.fill_(-1)
        self.async_grammar_gen.zero_()

    def zero_ranges(self):
        from ignition.preparation.disposable import storage_ranges

        return storage_ranges(list(self.state_tensors().values()))

    def absorb_prefill(
        self,
        token_ids: torch.Tensor,
        starts: torch.Tensor,
        lengths: torch.Tensor,
        query_start_loc: torch.Tensor,
        row_slots: torch.Tensor,
        req_generations: torch.Tensor,
        pending_token: torch.Tensor,
        *,
        sample: bool,
    ):
        _markov_absorb_op(
            self.ng_ids, self.ng_cnt, self.ng_st, self.tr_ids, self.tr_p,
            self.clock, self.generation, self.last_token,
            token_ids.contiguous(), starts.contiguous(), lengths.contiguous(),
            query_start_loc.contiguous(), row_slots.contiguous(),
            req_generations.contiguous(), pending_token.contiguous(),
            self.capacity, self.vocab_size, self.entries, bool(sample),
        )

    def compute_features(
        self,
        ids20: torch.Tensor,
        root: torch.Tensor,
        row_slots: torch.Tensor,
        req_generations: torch.Tensor,
    ) -> torch.Tensor:
        batch, depth, k = ids20.shape
        ns = max(9, k + 1)
        out = torch.empty((batch, depth, ns, k), dtype=torch.float32, device=ids20.device)
        _markov_features_op(
            self.ng_ids, self.ng_cnt, self.tr_ids, self.tr_p,
            self.generation, req_generations.contiguous(),
            ids20.contiguous(), root.contiguous(), row_slots.contiguous(), out,
            self.capacity, self.vocab_size, self.entries,
        )
        return out

    def update_from_verify_packed(
        self,
        tree_tokens: torch.Tensor,
        tree_path: torch.Tensor,
        emitted_count: torch.Tensor,
        acc_tokens: torch.Tensor,
        query_start_loc: torch.Tensor,
        lengths: torch.Tensor,
        ids8_packed: torch.Tensor,
        p8_packed: torch.Tensor,
        row_slots: torch.Tensor,
        req_generations: torch.Tensor,
        active: torch.Tensor,
    ):
        _markov_update_op(
            self.ng_ids, self.ng_cnt, self.ng_st, self.tr_ids, self.tr_p,
            self.clock, self.generation, self.last_token,
            tree_tokens.contiguous(), tree_path.contiguous(), emitted_count.contiguous(),
            acc_tokens.contiguous(), query_start_loc.contiguous(), lengths.contiguous(),
            ids8_packed.contiguous(), p8_packed.contiguous(),
            row_slots.contiguous(), req_generations.contiguous(), active.contiguous(),
            self.capacity, self.vocab_size, self.entries,
        )


# ---------------------------------------------------------------------------
# LiteTree Head (TopHead4MKD)
# ---------------------------------------------------------------------------


def _rms(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def _rank_one_hot(a: torch.Tensor, row: torch.Tensor, k: int) -> torch.Tensor:
    eq = a[..., :, None] == row[..., None, :]
    has = eq.any(-1)
    r = torch.where(has, eq.float().argmax(-1), torch.full_like(has, k, dtype=torch.long))
    return F.one_hot(r, k + 1).float()


class PreparedLiteTreeHead:
    """TopHead4MKD conditional candidate scorer (6,669,272 parameters)."""

    def __init__(self, weights: dict[str, torch.Tensor], embedding: torch.Tensor, *,
                 batch: int, depth: int = LITETREE_DEPTH, top_k: int = LITETREE_CANDIDATES,
                 session=None, name: str = "litetree.head", examples=None, shared_cache: dict | None = None):
        self.batch = int(batch)
        self.depth = int(depth)
        self.top_k = int(top_k)
        self.nslot = max(9, self.top_k + 1)
        self.root_slot = self.nslot - 1
        self.r = int(weights["Wv.weight"].shape[0])
        self.device = embedding.device
        self.w = weights
        cache = shared_cache if shared_cache is not None else {}
        if not cache:
            wu_bf16 = weights["Wu.weight"].to(torch.bfloat16).contiguous()
            wv_bf16 = weights["Wv.weight"].to(torch.bfloat16).contiguous()
            w_bf16 = weights["w.weight"].to(torch.bfloat16).contiguous()
            # Pad packed [Wu; Wv; w] row count to a multiple of 8 for 16-byte Tensor Core alignment.
            raw_rows = wu_bf16.shape[0] + wv_bf16.shape[0] + w_bf16.shape[0]
            pad_rows = (-raw_rows) % 8
            parts = [wu_bf16, wv_bf16, w_bf16]
            if pad_rows:
                parts.append(torch.zeros((pad_rows, wu_bf16.shape[1]), dtype=torch.bfloat16, device=self.device))
            cache["wh_bf16"] = persistent_copy(weights["Wh.weight"].to(torch.bfloat16).contiguous())
            cache["w_uvw_bf16"] = persistent_copy(torch.cat(parts, dim=0).contiguous())
            cache["depth_oh"] = persistent_copy(torch.eye(self.depth, dtype=torch.float32, device=self.device))
            cache["slot_oh"] = persistent_copy(torch.eye(self.nslot, dtype=torch.float32, device=self.device))
        self.wh_bf16 = cache["wh_bf16"]
        self.w_uvw_bf16 = cache["w_uvw_bf16"]
        self.depth_oh = cache["depth_oh"]
        self.slot_oh = cache["slot_oh"]
        self.inv_sqrt_r = 1.0 / math.sqrt(self.r)
        hidden = embedding.shape[1]
        total_ids = self.batch * (self.depth * self.top_k + 1)
        ids_ex = declaration_tensor(examples, "nemotron.litetree.embed_ids", (total_ids,), torch.int64, self.device)
        emb_ex = declaration_tensor(examples, "nemotron.litetree.embed_out", (total_ids, hidden), embedding.dtype, self.device)
        self.embedding = PreparedEmbedding(embedding, ids_ex, emb_ex, session=session, name=name + ".embedding")

    def functional(self, *, session):
        self.embedding.functional(session=session, dynamic_inputs=True)
        return self

    def __call__(
        self,
        ids: torch.Tensor,
        lp: torch.Tensor,
        root: torch.Tensor,
        hidden: torch.Tensor,
        mk_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Compute parent-conditioned log-probabilities S [B, D, NS, K]."""
        b, d, k = ids.shape
        ns = self.nslot
        w = self.w
        lp = lp.float()

        vocab_limit = self.embedding.weight.shape[0] - 1
        flat_ids = torch.cat((ids.reshape(b, d * k), root.unsqueeze(1)), dim=1).reshape(-1).clamp(0, vocab_limit)
        emb_all = self.embedding(flat_ids).view(b, d * k + 1, -1)
        emb_all_bf16 = _rms(emb_all).to(torch.bfloat16)
        h_bf16 = _rms(hidden).to(torch.bfloat16)

        mass = torch.logsumexp(lp, -1)
        none0 = torch.log(torch.clamp(-torch.expm1(torch.clamp(mass, max=0.0)), min=LITETREE_NONE_FLOOR))
        lp_prev = torch.cat((torch.zeros_like(lp[:, :1]), lp[:, :-1]), dim=1)
        depth_oh = self.depth_oh[None].expand(b, d, d)
        ctx = torch.cat((lp, lp_prev, none0[..., None], depth_oh), dim=-1)

        pad = torch.full((b, 1, k), -1, dtype=ids.dtype, device=ids.device)
        nxt = torch.cat((ids[:, 1:], pad), dim=1)
        prv = torch.cat((pad, ids[:, :-1]), dim=1)
        cf = torch.cat((_rank_one_hot(ids, nxt, k), _rank_one_hot(ids, prv, k)), dim=-1)

        hp = F.layer_norm(F.linear(h_bf16, self.wh_bf16).float(), (self.r,))
        hm = F.linear(hp, w["Wm.weight"])

        root_col = root[:, None, None].expand(b, d, 1)
        root_row0 = root[:, None, None].expand(b, 1, ns)
        ptok_tail = torch.cat((ids[:, :-1], root_col[:, 1:]), dim=-1)
        ptok = torch.cat((root_row0, ptok_tail), dim=1)

        slot_oh = self.slot_oh[None, None].expand(b, d, ns, ns)
        plp_tail = torch.cat((lp[:, :-1], torch.zeros((b, d - 1, 1), dtype=torch.float32, device=ids.device)), dim=-1)
        plp = torch.cat((torch.zeros((b, 1, ns), dtype=torch.float32, device=ids.device), plp_tail), dim=1)
        p_in_row = _rank_one_hot(ptok, ids, k)

        feats = torch.cat((
            ctx[:, :, None, :].expand(b, d, ns, ctx.shape[-1]),
            slot_oh,
            plp[..., None],
            p_in_row,
            hm[:, :, None, :].expand(b, d, ns, hm.shape[-1]),
        ), dim=-1)

        h1 = F.silu(F.linear(feats, w["mlp.0.weight"], w["mlp.0.bias"]) + F.linear(mk_feat, w["mk_in.weight"]))
        o = F.linear(h1, w["mlp.2.weight"], w["mlp.2.bias"])
        bias_c = o[..., :k] + w["alpha"][None, :, None, None] * mk_feat
        bias_none = o[..., k]
        t = o[..., k + 1]
        temp = torch.exp(w["log_a"][None, :, None] + t)

        uvw = F.linear(emb_all_bf16, self.w_uvw_bf16).float()
        u_all = F.layer_norm(uvw[..., : self.r], (self.r,))
        uc = u_all[:, : d * k].view(b, d, k, self.r)
        ur = u_all[:, d * k]
        v = uvw[:, : d * k, self.r : 2 * self.r].view(b, d, k, self.r)
        w_term = uvw[:, : d * k, 2 * self.r].view(b, d, k)

        z = temp[..., None] * lp[:, :, None, :] + bias_c + w["T"][None]
        z = z + w_term[:, :, None, :]
        z = z + F.linear(cf, w["q.weight"])[..., 0][:, :, None, :]
        z = z + w["eq"][None, :, None, None] * (ptok[..., None] == ids[:, :, None, :]).float()

        ur_row0 = ur[:, None, None, :].expand(b, 1, ns, self.r)
        ur_col = ur[:, None, None, :].expand(b, d - 1, 1, self.r)
        U = torch.cat((ur_row0, torch.cat((uc[:, :-1], ur_col), dim=2)), dim=1)
        Q = U * (w["g"][None, :, None, :] + F.linear(hp, w["M.weight"])[:, :, None, :])
        Q = Q + (w["gh"][None] * hp)[:, :, None, :]
        z = z + torch.einsum("bjsr,bjcr->bjsc", Q, v) * self.inv_sqrt_r

        zn = none0[:, :, None] + w["bn"][None, :, None] + bias_none
        full = F.log_softmax(torch.cat((z, zn[..., None]), dim=-1), dim=-1)
        return full[..., :k]


# ---------------------------------------------------------------------------
# Hedge + Ragged Best-First Tree Builder & Ragged Metadata Packing
# ---------------------------------------------------------------------------


@triton.jit
def _litetree_hedge_and_build_kernel(
    Scores, Ids20, Vals20, Root, Seed, BaseOffset,
    Parameters, GrammarEnabled, AsyncGrammarGen, ReqGen, SafeSlots, Active, Limits,
    OutTokens, OutParent, OutDepth, OutAncMask, OutMaxDepth,
    D: tl.constexpr, NS: tl.constexpr, K: tl.constexpr, K_PAD: tl.constexpr,
    N_NODES: tl.constexpr, HEDGE_W: tl.constexpr, HEDGE_TOP_P: tl.constexpr,
):
    """Build per-request draft trees up to Limits[b] nodes (chains for grammar-enabled requests)."""
    b = tl.program_id(0)
    root_tok = tl.load(Root + b)
    active = tl.load(Active + b) != 0
    limit = tl.minimum(tl.maximum(tl.load(Limits + b), 0), N_NODES)
    safe = tl.load(SafeSlots + b).to(tl.int64)
    temp = tl.load(Parameters + safe * 6)
    gram = (tl.load(GrammarEnabled + safe) != 0) | (
        tl.load(AsyncGrammarGen + safe) == (tl.load(ReqGen + safe) + 1)
    )
    seed = tl.load(Seed + b)
    base_off = tl.load(BaseOffset + b)

    # Grammar-constrained requests emit a LiteTree-scored linear chain so host async grammar masks
    # advance deterministically along proposed tokens; unconstrained requests build full branching trees.
    use_hedge = active & (~gram) & (temp == 1.0) & (HEDGE_W > 0.0)
    chain_only = gram | (~active)

    ks = tl.arange(0, K_PAD)
    km = ks < K

    tl.store(OutTokens + b * N_NODES + 0, root_tok)
    tl.store(OutParent + b * N_NODES + 0, -1)
    tl.store(OutDepth + b * N_NODES + 0, 0)
    tl.store(OutAncMask + b * N_NODES + 0, 1)

    used0 = tl.full((), 0, dtype=tl.int32)
    used1 = tl.full((), 0, dtype=tl.int32)
    used2 = tl.full((), 0, dtype=tl.int32)
    used3 = tl.full((), 0, dtype=tl.int32)
    used4 = tl.full((), 0, dtype=tl.int32)
    used5 = tl.full((), 0, dtype=tl.int32)
    used6 = tl.full((), 0, dtype=tl.int32)

    slot0 = tl.full((), K, dtype=tl.int32)
    slot1 = tl.full((), 0, dtype=tl.int32)
    slot2 = tl.full((), 0, dtype=tl.int32)
    slot3 = tl.full((), 0, dtype=tl.int32)
    slot4 = tl.full((), 0, dtype=tl.int32)
    slot5 = tl.full((), 0, dtype=tl.int32)
    slot6 = tl.full((), 0, dtype=tl.int32)

    sc0 = tl.full((), 0.0, dtype=tl.float32)
    sc1 = tl.full((), -1e30, dtype=tl.float32)
    sc2 = tl.full((), -1e30, dtype=tl.float32)
    sc3 = tl.full((), -1e30, dtype=tl.float32)
    sc4 = tl.full((), -1e30, dtype=tl.float32)
    sc5 = tl.full((), -1e30, dtype=tl.float32)
    sc6 = tl.full((), -1e30, dtype=tl.float32)

    max_depth = tl.full((), 0, dtype=tl.int32)

    for step in tl.static_range(1, N_NODES):
        if step < limit:
            best_val = tl.full((), -1e30, dtype=tl.float32)
            best_p = tl.full((), 0, dtype=tl.int32)
            best_c = tl.full((), 0, dtype=tl.int32)

            for p_idx in tl.static_range(step):
                p_depth = tl.load(OutDepth + b * N_NODES + p_idx)
                can_expand = (p_depth < D) & ((~chain_only) | (p_idx == step - 1))
                if can_expand:
                    if p_idx == 0:
                        p_slot, p_sc, p_used = slot0, sc0, used0
                    elif p_idx == 1:
                        p_slot, p_sc, p_used = slot1, sc1, used1
                    elif p_idx == 2:
                        p_slot, p_sc, p_used = slot2, sc2, used2
                    elif p_idx == 3:
                        p_slot, p_sc, p_used = slot3, sc3, used3
                    elif p_idx == 4:
                        p_slot, p_sc, p_used = slot4, sc4, used4
                    elif p_idx == 5:
                        p_slot, p_sc, p_used = slot5, sc5, used5
                    else:
                        p_slot, p_sc, p_used = slot6, sc6, used6

                    row_off = ((b.to(tl.int64) * D + p_depth) * NS + p_slot) * K
                    row_s = tl.load(Scores + row_off + ks, mask=km, other=-1e30)
                    if use_hedge:
                        v_row = tl.load(Vals20 + (b.to(tl.int64) * D + p_depth) * K + ks, mask=km, other=-1e30)
                        v_max = tl.max(tl.where(km, v_row, -1e30), axis=0)
                        v_e = tl.where(km, tl.exp(v_row - v_max), 0.0)
                        v_p = v_e / tl.maximum(tl.sum(v_e, axis=0), 1e-30)
                        excl = tl.cumsum(v_p, axis=0) - v_p
                        kept = km & (excl < HEDGE_TOP_P)
                        c_ids = tl.load(Ids20 + (b.to(tl.int64) * D + p_depth) * K + ks, mask=km, other=0)
                        g = _splitmix_gumbel(seed, base_off + p_depth.to(tl.int64), c_ids)
                        q = tl.where(km, tl.exp(row_s), 0.0)
                        M = tl.sum(tl.where(kept, q, 0.0), axis=0)
                        z0 = tl.where(kept, row_s + g, -1e30)
                        mz = tl.max(z0, axis=0)
                        ez = tl.where(kept, tl.exp(z0 - mz), 0.0)
                        den = tl.sum(ez, axis=0)
                        cc = tl.where(den > 0.0, ez / tl.where(den > 0.0, den, 1.0), 0.0)
                        h = (1.0 - HEDGE_W) * q + HEDGE_W * M * cc
                        row_s = tl.where(kept, tl.log(tl.maximum(h, 1e-30)), row_s)

                    avail = km & (((p_used >> ks) & 1) == 0)
                    cand_scores = tl.where(avail, p_sc + row_s, -1e30)
                    local_max = tl.max(cand_scores, axis=0)
                    is_max = avail & (cand_scores == local_max)
                    local_c = tl.min(tl.where(is_max, ks, K_PAD), axis=0)
                    better = (local_c < K) & (local_max > best_val)
                    best_val = tl.where(better, local_max, best_val)
                    best_p = tl.where(better, p_idx, best_p)
                    best_c = tl.where(better, local_c, best_c)

            bit = (1 << best_c).to(tl.int32)
            if best_p == 0:
                used0 |= bit
            elif best_p == 1:
                used1 |= bit
            elif best_p == 2:
                used2 |= bit
            elif best_p == 3:
                used3 |= bit
            elif best_p == 4:
                used4 |= bit
            elif best_p == 5:
                used5 |= bit
            else:
                used6 |= bit

            parent_depth = tl.load(OutDepth + b * N_NODES + best_p)
            new_depth = parent_depth + 1
            new_tok = tl.load(Ids20 + (b.to(tl.int64) * D + parent_depth) * K + best_c)
            parent_anc = tl.load(OutAncMask + b * N_NODES + best_p)
            new_anc = parent_anc | (1 << step)

            tl.store(OutTokens + b * N_NODES + step, new_tok)
            tl.store(OutParent + b * N_NODES + step, best_p)
            tl.store(OutDepth + b * N_NODES + step, new_depth)
            tl.store(OutAncMask + b * N_NODES + step, new_anc)
            max_depth = tl.maximum(max_depth, new_depth)

            if step == 1:
                slot1, sc1 = best_c, best_val
            elif step == 2:
                slot2, sc2 = best_c, best_val
            elif step == 3:
                slot3, sc3 = best_c, best_val
            elif step == 4:
                slot4, sc4 = best_c, best_val
            elif step == 5:
                slot5, sc5 = best_c, best_val
            elif step == 6:
                slot6, sc6 = best_c, best_val
        else:
            tl.store(OutTokens + b * N_NODES + step, 0)
            tl.store(OutParent + b * N_NODES + step, 0)
            tl.store(OutDepth + b * N_NODES + step, 0)
            tl.store(OutAncMask + b * N_NODES + step, 1)

    tl.store(OutMaxDepth + b, tl.where(active, max_depth, 0))


@torch.library.custom_op(
    "flare::litetree_build",
    mutates_args=("tokens", "parent", "depths", "anc_mask", "max_depth"),
)
def _litetree_build_op(
    scores: torch.Tensor,
    ids20: torch.Tensor,
    vals20: torch.Tensor,
    root: torch.Tensor,
    seed: torch.Tensor,
    base_offset: torch.Tensor,
    parameters: torch.Tensor,
    grammar_enabled: torch.Tensor,
    async_grammar_gen: torch.Tensor,
    req_gen: torch.Tensor,
    safe_slots: torch.Tensor,
    active: torch.Tensor,
    limits: torch.Tensor,
    tokens: torch.Tensor,
    parent: torch.Tensor,
    depths: torch.Tensor,
    anc_mask: torch.Tensor,
    max_depth: torch.Tensor,
    num_nodes: int,
    hedge_weight: float,
    hedge_top_p: float,
) -> None:
    batch, depth, ns, k = scores.shape
    _litetree_hedge_and_build_kernel[(batch,)](
        scores, ids20, vals20,
        root, seed, base_offset,
        parameters, grammar_enabled, async_grammar_gen, req_gen, safe_slots,
        active, limits,
        tokens, parent, depths, anc_mask, max_depth,
        D=depth, NS=ns, K=k, K_PAD=max(16, triton.next_power_of_2(k)),
        N_NODES=num_nodes, HEDGE_W=float(hedge_weight), HEDGE_TOP_P=float(hedge_top_p),
        num_warps=1,
    )


@_litetree_build_op.register_fake
def _fake_litetree_build_op(
    scores, ids20, vals20, root, seed, base_offset, parameters, grammar_enabled,
    async_grammar_gen, req_gen, safe_slots, active, limits, tokens, parent, depths,
    anc_mask, max_depth, num_nodes, hedge_weight, hedge_top_p,
):
    pass


def build_litetree(
    scores: torch.Tensor,
    ids20: torch.Tensor,
    vals20: torch.Tensor,
    root: torch.Tensor,
    seed: torch.Tensor,
    base_offset: torch.Tensor,
    parameters: torch.Tensor,
    grammar_enabled: torch.Tensor,
    async_grammar_gen: torch.Tensor,
    req_gen: torch.Tensor,
    safe_slots: torch.Tensor,
    active: torch.Tensor,
    limits: torch.Tensor,
    *,
    num_nodes: int,
    hedge_weight: float = 0.5,
    hedge_top_p: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = scores.shape[0]
    dev = scores.device
    tokens = torch.empty((batch, num_nodes), dtype=torch.int64, device=dev)
    parent = torch.empty((batch, num_nodes), dtype=torch.int32, device=dev)
    depths = torch.empty((batch, num_nodes), dtype=torch.int32, device=dev)
    anc_mask = torch.empty((batch, num_nodes), dtype=torch.int32, device=dev)
    max_depth = torch.empty((batch,), dtype=torch.int32, device=dev)
    _litetree_build_op(
        scores.contiguous(), ids20.contiguous(), vals20.contiguous(),
        root.contiguous(), seed.contiguous(), base_offset.contiguous(),
        parameters.contiguous(), grammar_enabled.contiguous(),
        async_grammar_gen, req_gen.contiguous(), safe_slots.contiguous(),
        active.contiguous(), limits.contiguous(),
        tokens, parent, depths, anc_mask, max_depth,
        int(num_nodes), float(hedge_weight), float(hedge_top_p),
    )
    return tokens, parent, depths, anc_mask, max_depth


@triton.jit
def _pack_tree_metadata_kernel(
    TreeParent, TreeDepth, TreeAncMask, QueryStartLoc, Lengths,
    PackedParent, PackedDepth, PackedAncMask, PackedReq, PackedNode,
    B: tl.constexpr, W: tl.constexpr, PACKED: tl.constexpr,
):
    """Pack per-request tree metadata into contiguous [PACKED] buffers aligned with Metadata.pack."""
    p = tl.program_id(0)
    if p >= PACKED:
        return
    req = -1
    node = 0
    for b in tl.static_range(B):
        q0 = tl.load(QueryStartLoc + b)
        ln = tl.load(Lengths + b)
        hit = (ln > 0) & (p >= q0) & (p < q0 + ln)
        req = tl.where(hit, b, req)
        node = tl.where(hit, p - q0, node)
    if req >= 0:
        tl.store(PackedParent + p, tl.load(TreeParent + req * W + node))
        tl.store(PackedDepth + p, tl.load(TreeDepth + req * W + node))
        tl.store(PackedAncMask + p, tl.load(TreeAncMask + req * W + node))
        tl.store(PackedReq + p, req)
        tl.store(PackedNode + p, node)
    else:
        tl.store(PackedParent + p, -1)
        tl.store(PackedDepth + p, 0)
        tl.store(PackedAncMask + p, 1)
        tl.store(PackedReq + p, -1)
        tl.store(PackedNode + p, 0)


# ---------------------------------------------------------------------------
# Ragged/Packed Tree Mamba short_conv & commit + Tree KV Cache compaction
# ---------------------------------------------------------------------------


@triton.jit
def _tree_short_conv_ragged_kernel(
    X, Weight, Bias, ConvState, QueryStartLoc, Slots, Fresh, PackedTreeParent, Out,
    x_row_stride, state_slot_stride, state_ch_stride, out_row_stride,
    BATCH: tl.constexpr, TOTAL_ROWS: tl.constexpr,
    CHANNELS: tl.constexpr, COLUMNS: tl.constexpr, COL_PAD: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Ragged tree-parent causal conv1d (K=4) + bias + SiLU with 2D coalesced weight/state I/O."""
    b = tl.program_id(0)
    tile = tl.program_id(1)
    ch = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = ch < CHANNELS
    if b == 0:
        q_end = tl.load(QueryStartLoc + BATCH)
        for r in range(q_end, TOTAL_ROWS):
            tl.store(Out + r.to(tl.int64) * out_row_stride + ch, 0.0, mask=cm)
    q0 = tl.load(QueryStartLoc + b)
    q1 = tl.load(QueryStartLoc + b + 1)
    length = q1 - q0
    if length <= 0:
        return
    slot = tl.load(Slots + b).to(tl.int64)
    if slot < 0:
        for i in range(length):
            tl.store(Out + (q0 + i).to(tl.int64) * out_row_stride + ch, 0.0, mask=cm)
        return
    fresh = tl.load(Fresh + b) != 0

    k4 = tl.arange(0, 4)
    w2d = tl.load(Weight + ch[:, None] * 4 + k4[None, :], mask=cm[:, None], other=0.0).to(tl.float32)
    w0 = tl.sum(tl.where(k4[None, :] == 0, w2d, 0.0), axis=1)
    w1 = tl.sum(tl.where(k4[None, :] == 1, w2d, 0.0), axis=1)
    w2 = tl.sum(tl.where(k4[None, :] == 2, w2d, 0.0), axis=1)
    w3 = tl.sum(tl.where(k4[None, :] == 3, w2d, 0.0), axis=1)
    bias = tl.load(Bias + ch, mask=cm, other=0.0).to(tl.float32)

    s_slot_base = ConvState + slot * state_slot_stride
    h2d = tl.load(
        s_slot_base + ch[:, None] * state_ch_stride + k4[None, :],
        mask=cm[:, None] & (k4[None, :] < 3), other=0.0,
    ).to(tl.float32)
    h0 = tl.where(fresh, 0.0, tl.sum(tl.where(k4[None, :] == 0, h2d, 0.0), axis=1))
    h1 = tl.where(fresh, 0.0, tl.sum(tl.where(k4[None, :] == 1, h2d, 0.0), axis=1))
    h2 = tl.where(fresh, 0.0, tl.sum(tl.where(k4[None, :] == 2, h2d, 0.0), axis=1))

    cols = tl.arange(0, COL_PAD)
    st_acc = tl.where(cols[None, :] == 0, h1[:, None], tl.where(cols[None, :] == 1, h2[:, None], 0.0))

    for i in range(length):
        p_cur = q0 + i
        x0_bf16 = tl.load(X + p_cur.to(tl.int64) * x_row_stride + ch, mask=cm, other=0.0)
        x0 = x0_bf16.to(tl.float32)
        p1 = tl.load(PackedTreeParent + p_cur)
        if p1 < 0:
            t1, t2, t3 = h2, h1, h0
        else:
            t1 = tl.load(X + (q0 + p1).to(tl.int64) * x_row_stride + ch, mask=cm, other=0.0).to(tl.float32)
            p2 = tl.load(PackedTreeParent + q0 + p1)
            if p2 < 0:
                t2, t3 = h2, h1
            else:
                t2 = tl.load(X + (q0 + p2).to(tl.int64) * x_row_stride + ch, mask=cm, other=0.0).to(tl.float32)
                p3 = tl.load(PackedTreeParent + q0 + p2)
                if p3 < 0:
                    t3 = h2
                else:
                    t3 = tl.load(X + (q0 + p3).to(tl.int64) * x_row_stride + ch, mask=cm, other=0.0).to(tl.float32)
        acc = bias + w0 * t3 + w1 * t2 + w2 * t1 + w3 * x0
        y = (acc * tl.sigmoid(acc)).to(tl.bfloat16)
        tl.store(Out + p_cur.to(tl.int64) * out_row_stride + ch, y, mask=cm)
        st_acc = tl.where(cols[None, :] == (2 + i), x0[:, None], st_acc)

    tl.store(
        s_slot_base + ch[:, None] * state_ch_stride + cols[None, :],
        st_acc.to(tl.bfloat16),
        mask=cm[:, None] & (cols[None, :] < COLUMNS),
    )


def run_tree_short_conv(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    conv_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slot_ids: torch.Tensor,
    state_is_fresh: torch.Tensor,
    packed_tree_parent: torch.Tensor,
    *,
    max_width: int,
) -> torch.Tensor:
    batch = int(query_start_loc.numel()) - 1
    total_rows, channels = x.shape
    columns = conv_state.shape[2]
    if max_width > columns - 2:
        raise ValueError(f"tree short convolution requires columns >= max_width + 2, got {columns} vs {max_width + 2}")
    col_pad = max(16, triton.next_power_of_2(columns))
    out = torch.empty_like(x)
    block_c = 128
    grid = (batch, triton.cdiv(channels, block_c))
    torch.library.wrap_triton(_tree_short_conv_ragged_kernel)[grid](
        x, conv_weight, conv_bias, conv_state, query_start_loc, state_slot_ids, state_is_fresh,
        packed_tree_parent, out,
        x.stride(0), conv_state.stride(0), conv_state.stride(1), out.stride(0),
        BATCH=batch, TOTAL_ROWS=total_rows,
        CHANNELS=channels, COLUMNS=columns, COL_PAD=col_pad, BLOCK_C=block_c,
        num_warps=4,
    )
    return out


@triton.jit
def _commit_tree_convolution_kernel(
    Backing, Offsets, Rows, Counts, TreePath,
    STRIDE: tl.constexpr, CHANNELS: tl.constexpr, COLUMNS: tl.constexpr,
    W: tl.constexpr, BLOCK: tl.constexpr,
):
    """Commit accepted tree path into the 3-column Mamba convolution history."""
    layer = tl.program_id(0)
    row = tl.program_id(1)
    tile = tl.program_id(2)
    count = tl.minimum(tl.load(Counts + row), W)
    state = tl.load(Rows + row).to(tl.int64)
    ch = tile * BLOCK + tl.arange(0, BLOCK)
    live = (count > 1) & (state > 0) & (ch < CHANNELS)
    if not ((count > 1) & (state > 0)):
        return
    base = Backing + state * STRIDE + tl.load(Offsets + layer) + ch * COLUMNS
    if count == 2:
        p1 = tl.load(TreePath + row * W + 1)
        c0 = tl.load(base + 1, mask=live, other=0)
        c1 = tl.load(base + 2, mask=live, other=0)
        c2 = tl.load(base + 2 + p1, mask=live, other=0)
    elif count == 3:
        p1 = tl.load(TreePath + row * W + 1)
        p2 = tl.load(TreePath + row * W + 2)
        c0 = tl.load(base + 2, mask=live, other=0)
        c1 = tl.load(base + 2 + p1, mask=live, other=0)
        c2 = tl.load(base + 2 + p2, mask=live, other=0)
    else:
        pa = tl.load(TreePath + row * W + count - 3)
        pb = tl.load(TreePath + row * W + count - 2)
        pc = tl.load(TreePath + row * W + count - 1)
        c0 = tl.load(base + 2 + pa, mask=live, other=0)
        c1 = tl.load(base + 2 + pb, mask=live, other=0)
        c2 = tl.load(base + 2 + pc, mask=live, other=0)
    tl.store(base + 0, c0, mask=live)
    tl.store(base + 1, c1, mask=live)
    tl.store(base + 2, c2, mask=live)


@triton.jit
def _compact_paged_kv_bytes_kernel(
    Cache, PageTable, Starts, Counts, TreePath,
    page_stride, tok_stride, pt_stride,
    BYTES_PER_TOK: tl.constexpr, PAGE_TOKENS: tl.constexpr,
    NUM_PAGES: tl.constexpr, PT_COLS: tl.constexpr,
    W: tl.constexpr, BLOCK: tl.constexpr,
):
    """In-place ascending compaction of accepted tree KV tokens from P+path[r] -> P+r."""
    b = tl.program_id(0)
    tile = tl.program_id(1)
    count = tl.minimum(tl.load(Counts + b), W)
    if count <= 1:
        return
    start = tl.load(Starts + b).to(tl.int64)
    if start < 0:
        return
    b_i64 = b.to(tl.int64)
    pt_row = PageTable + b_i64 * tl.cast(pt_stride, tl.int64)
    page_stride_i64 = tl.cast(page_stride, tl.int64)
    tok_stride_i64 = tl.cast(tok_stride, tl.int64)
    offs = (tile * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    om = offs < BYTES_PER_TOK
    for r in range(1, W):
        if r < count:
            node = tl.load(TreePath + b_i64 * W + r).to(tl.int64)
            if (node >= 0) & (node != r):
                src_pos = start + node
                dst_pos = start + r
                src_col = src_pos // PAGE_TOKENS
                dst_col = dst_pos // PAGE_TOKENS
                cols_ok = (src_pos >= 0) & (dst_pos >= 0) & (src_col < PT_COLS) & (dst_col < PT_COLS)
                src_pg = tl.load(pt_row + src_col, mask=cols_ok, other=-1).to(tl.int64)
                dst_pg = tl.load(pt_row + dst_col, mask=cols_ok, other=-1).to(tl.int64)
                if cols_ok & (src_pg >= 0) & (src_pg < NUM_PAGES) & (dst_pg >= 0) & (dst_pg < NUM_PAGES):
                    src_ptr = Cache + src_pg * page_stride_i64 + (src_pos % PAGE_TOKENS) * tok_stride_i64 + offs
                    dst_ptr = Cache + dst_pg * page_stride_i64 + (dst_pos % PAGE_TOKENS) * tok_stride_i64 + offs
                    tl.store(dst_ptr, tl.load(src_ptr, mask=om, other=0), mask=om)


def compact_paged_kv_layer(
    cache_u8: torch.Tensor,
    page_table: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    tree_path: torch.Tensor,
    *,
    page_tokens: int,
):
    flat = cache_u8.view(torch.uint8).view(cache_u8.shape[0], page_tokens, -1)
    bytes_per_tok = flat.shape[2]
    batch, width = tree_path.shape
    if page_table.ndim != 2 or page_table.shape[0] < batch or page_table.stride(1) != 1:
        raise ValueError(
            "compact_paged_kv_layer requires a 2D page_table with contiguous columns "
            f"and at least {batch} rows, got shape={tuple(page_table.shape)} stride={tuple(page_table.stride())}"
        )
    block = min(512, max(64, triton.next_power_of_2(bytes_per_tok)))
    grid = (batch, triton.cdiv(bytes_per_tok, block))
    torch.library.wrap_triton(_compact_paged_kv_bytes_kernel)[grid](
        flat, page_table, starts, counts, tree_path,
        flat.stride(0), flat.stride(1), page_table.stride(0),
        BYTES_PER_TOK=bytes_per_tok, PAGE_TOKENS=page_tokens,
        NUM_PAGES=flat.shape[0], PT_COLS=page_table.shape[1],
        W=width, BLOCK=block,
        num_warps=4,
    )


@triton.jit
def _gather_packed_tree_aux_kernel(
    AuxIn, QueryStartLoc, Lengths, TreePath, AuxOut,
    in_stride, out_stride,
    W: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    r = tl.program_id(1)
    tile = tl.program_id(2)
    ln = tl.load(Lengths + b)
    if r >= ln:
        return
    q0 = tl.load(QueryStartLoc + b).to(tl.int64)
    node = tl.load(TreePath + b * W + r).to(tl.int64)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    cm = cols < DIM
    val = tl.load(AuxIn + (q0 + node) * in_stride + cols, mask=cm, other=0)
    tl.store(AuxOut + (q0 + r) * out_stride + cols, val, mask=cm)


# ---------------------------------------------------------------------------
# Packed Target Scoring (with Dynamic Speculative Grammar), Filtering, & S&M
# ---------------------------------------------------------------------------


@triton.jit
def _tree_target_scores_packed_kernel(
    Logits, Histogram, TreeTokens, PackedAncMask, PackedReq, PackedNode,
    Slots, Parameters, GrammarMask, GrammarEnabled,
    RowMaskIndex, CompactMasks,
    Scores, PackedTopK, PackedTopP, PackedMinP, PartVal, PartId,
    hist_stride, mask_row_stride,
    CAPACITY: tl.constexpr, W: tl.constexpr, V: tl.constexpr,
    HAS_ASYNC_GRAMMAR: tl.constexpr, MAX_PACKED_ROWS: tl.constexpr,
    ASYNC_MASK_WORDS: tl.constexpr, MAX_MASK_ROWS: tl.constexpr,
    BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
):
    """Score packed [PACKED, V] tree logits with ancestor penalties, grammar masks, and block maxima."""
    p = tl.program_id(0)
    block = tl.program_id(1)
    row = tl.load(PackedReq + p)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    if row < 0:
        tl.store(Scores + p.to(tl.int64) * V + token, tl.where(token == 0, 0.0, -float("inf")), mask=inside)
        tl.store(PartVal + p * BLOCKS + block, -float("inf"))
        tl.store(PartId + p * BLOCKS + block, V)
        if block == 0:
            tl.store(PackedTopK + p, V)
            tl.store(PackedTopP + p, 1.0)
            tl.store(PackedMinP + p * 3 + 2, 0.0)
        return
    node = tl.load(PackedNode + p)
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    score = tl.load(Logits + p.to(tl.int64) * V + token, mask=inside, other=0.0).to(tl.float32)

    temperature = tl.load(Parameters + safe * 6)
    top_p = tl.load(Parameters + safe * 6 + 1)
    min_p = tl.load(Parameters + safe * 6 + 2)
    repetition = tl.load(Parameters + safe * 6 + 3)
    presence = tl.load(Parameters + safe * 6 + 4)
    frequency = tl.load(Parameters + safe * 6 + 5)
    neutral = (
        (repetition == 1.0)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    if not neutral:
        count = tl.load(Histogram + safe * hist_stride + token, mask=inside, other=0)
        anc = tl.load(PackedAncMask + p)
        for idx in tl.static_range(W):
            if (idx > 0) & (idx <= node) & (((anc >> idx) & 1) != 0):
                cand = tl.load(TreeTokens + row * W + idx)
                count += ((token == cand) & (cand >= 0) & (cand < V)).to(tl.int32)
        adjusted = tl.where(score > 0, tl.math.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.math.div_rn(score, tl.where(temperature > 0, temperature, 1.0))

    grammar_on = tl.load(GrammarEnabled + safe) != 0
    if HAS_ASYNC_GRAMMAR:
        in_packed = (p >= 0) & (p < MAX_PACKED_ROWS)
        mask_idx = tl.load(RowMaskIndex + p, mask=in_packed, other=-1)
        if mask_idx >= 0:
            in_mask = inside & (mask_idx < MAX_MASK_ROWS)
            word = tl.load(
                CompactMasks + mask_idx.to(tl.int64) * ASYNC_MASK_WORDS + token // 32,
                mask=in_mask, other=0,
            ).to(tl.uint32)
            score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
        elif grammar_on:
            if node == 0:
                word = tl.load(GrammarMask + safe * mask_row_stride + token // 32, mask=inside, other=0)
                score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
            else:
                score = tl.full([BLOCK], -float("inf"), dtype=tl.float32)
    elif grammar_on:
        if node == 0:
            word = tl.load(GrammarMask + safe * mask_row_stride + token // 32, mask=inside, other=0)
            score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
        else:
            score = tl.full([BLOCK], -float("inf"), dtype=tl.float32)

    tl.store(Scores + p.to(tl.int64) * V + token, score, mask=inside)
    has_nan = tl.max((inside & (score != score)).to(tl.int32), axis=0)
    gval = tl.where(inside, score, -float("inf"))
    bmax = tl.max(gval, axis=0)
    finite_block = (has_nan == 0) & (bmax == bmax) & (tl.abs(bmax) < float("inf"))
    is_best = inside & finite_block & (gval == bmax)
    bid = tl.min(tl.where(is_best, token, V), axis=0)
    tl.store(PartVal + p * BLOCKS + block, tl.where(has_nan != 0, float("nan"), bmax))
    tl.store(PartId + p * BLOCKS + block, tl.where(finite_block, bid, V))
    if block == 0:
        if temperature <= 0.0:
            tl.store(PackedTopK + p, V)
            tl.store(PackedTopP + p, 1.0)
            tl.store(PackedMinP + p * 3 + 2, 0.0)
        else:
            tl.store(PackedTopP + p, top_p)
            tl.store(PackedMinP + p * 3 + 2, min_p)


@triton.jit
def _tree_scores_validate_kernel(
    PartVal, PackedReq, ScoreValid,
    BLOCKS: tl.constexpr, B_PAD: tl.constexpr,
):
    """Validate that each active packed score row has no NaN and a finite maximum."""
    p = tl.program_id(0)
    row = tl.load(PackedReq + p)
    bi = tl.arange(0, B_PAD)
    bm = bi < BLOCKS
    vals = tl.load(PartVal + p * BLOCKS + bi, mask=bm, other=-float("inf"))
    has_nan = tl.max((bm & (vals != vals)).to(tl.int32), axis=0)
    gmax = tl.where(has_nan != 0, float("nan"), tl.max(vals, axis=0))
    ok = (row >= 0) & (has_nan == 0) & (gmax == gmax) & (tl.abs(gmax) < float("inf"))
    tl.store(ScoreValid + p, ok)


@triton.jit
def _gumbel_argmax_packed_part_kernel(
    FilteredProbs, PackedReq, PackedDepth,
    Seed, BaseOffset, Parameters, Slots,
    PartVal, PartId,
    CAPACITY: tl.constexpr, V: tl.constexpr,
    BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
):
    p = tl.program_id(0)
    block = tl.program_id(1)
    row = tl.load(PackedReq + p)
    if row < 0:
        return
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    temp = tl.load(Parameters + safe * 6)
    if temp <= 0.0:
        return
    seed = tl.load(Seed + row)
    pos = tl.load(BaseOffset + row) + tl.load(PackedDepth + p).to(tl.int64)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    neg_inf = tl.full([BLOCK], -float("inf"), dtype=tl.float32)
    prob = tl.load(FilteredProbs + p.to(tl.int64) * V + token, mask=inside, other=0.0, eviction_policy="evict_first").to(tl.float32)
    has_nan = tl.max((inside & (prob != prob)).to(tl.int32), axis=0)
    g = _splitmix_gumbel(seed, pos, token.to(tl.int64))
    val = tl.where(inside & (prob > 0.0), (tl.log(tl.maximum(prob, 1e-38)) + g).to(tl.float32), neg_inf)
    bmax = tl.max(val, axis=0)
    finite_block = (has_nan == 0) & (bmax == bmax) & (tl.abs(bmax) < float("inf"))
    is_best = inside & finite_block & (val == bmax)
    bid = tl.min(tl.where(is_best, token, V), axis=0)
    tl.store(PartVal + p * BLOCKS + block, tl.where(has_nan != 0, float("nan"), bmax))
    tl.store(PartId + p * BLOCKS + block, tl.where(finite_block, bid, V))


@triton.jit
def _gumbel_argmax_finish_kernel(
    PartVal, PartId, PackedReq, Parameters, Slots, ScoreValid, StochValid, Draws, Valid,
    CAPACITY: tl.constexpr, BLOCKS: tl.constexpr, B_PAD: tl.constexpr, V: tl.constexpr,
):
    p = tl.program_id(0)
    row = tl.load(PackedReq + p)
    bi = tl.arange(0, B_PAD)
    bm = bi < BLOCKS
    vals = tl.load(PartVal + p * BLOCKS + bi, mask=bm, other=-float("inf"))
    ids = tl.load(PartId + p * BLOCKS + bi, mask=bm, other=V)
    has_nan = tl.max((bm & (vals != vals)).to(tl.int32), axis=0)
    gmax = tl.where(has_nan != 0, float("nan"), tl.max(vals, axis=0))
    finite = (has_nan == 0) & (gmax == gmax) & (tl.abs(gmax) < float("inf"))
    is_best = bm & finite & (vals == gmax) & (ids < V)
    best_id = tl.min(tl.where(is_best, ids, V), axis=0)
    if row >= 0:
        safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
        temp = tl.load(Parameters + safe * 6)
        row_ok = tl.where(temp <= 0.0, tl.load(ScoreValid + p) != 0, tl.load(StochValid + p) != 0)
    else:
        row_ok = tl.full((), False, dtype=tl.int1)
    ok = row_ok & finite & (best_id < V)
    tl.store(Draws + p, tl.where(ok, best_id, 0).to(tl.int64))
    tl.store(Valid + p, ok)


@triton.jit
def _tree_walk_accept_packed_kernel(
    TreeTokens, TreeParent, TreeDepth, TreeAncMask, MaxDepth,
    QueryStartLoc, Lengths, DrawsPacked, DrawValidPacked, Active,
    GrammarEnabled, RowMaskIndex, SafeSlots, ReqGen, AsyncGrammarGen,
    OutPath, OutPathInputs, OutPathSampleIdx, OutTokenIds,
    OutProposed, OutAccepted, OutOffered, OutBonus, OutValid, OutRngInc, OutSurvival,
    W: tl.constexpr, PACKED: tl.constexpr, HAS_ASYNC_GRAMMAR: tl.constexpr, MAX_PACKED_ROWS: tl.constexpr,
):
    """Ragged/packed Sample-and-Match tree walk with async-grammar latch and sync-grammar fallback cap."""
    b = tl.program_id(0)
    active = tl.load(Active + b) != 0
    q0 = tl.load(QueryStartLoc + b).to(tl.int64)
    len_b = tl.load(Lengths + b)
    live = active & (len_b > 0) & (q0 >= 0) & (q0 < PACKED)
    safe = tl.load(SafeSlots + b).to(tl.int64)
    grammar_on = tl.where(live, tl.load(GrammarEnabled + safe) != 0, False)

    # Async grammar delivery evaluates proposed tokens as a linear chain and sets
    # GrammarEnabled=0. When any packed row for this request carries an async mask,
    # latch AsyncGrammarGen so subsequent rounds build pure chains, and restrict
    # this round's walk to the contiguous linear prefix where parent[i] == i - 1
    # (and covered by an async mask whenever GrammarEnabled != 0). When
    # GrammarEnabled != 0 has no async mask covering node > 0, cap eff_len to 1.
    eff_len = len_b
    max_d = tl.load(MaxDepth + b)
    if HAS_ASYNC_GRAMMAR:
        if live:
            has_async_mask = tl.full((), False, dtype=tl.int1)
            for i in tl.static_range(W):
                if i < len_b:
                    p_idx = q0 + i
                    in_packed = (p_idx >= 0) & (p_idx < MAX_PACKED_ROWS)
                    if tl.load(RowMaskIndex + p_idx, mask=in_packed, other=-1) >= 0:
                        has_async_mask = tl.full((), True, dtype=tl.int1)
            if has_async_mask:
                tl.store(AsyncGrammarGen + safe, tl.load(ReqGen + safe) + 1)
                chain_len = tl.full((), 1, dtype=tl.int32)
                chain_open = tl.full((), True, dtype=tl.int1)
                for i in tl.static_range(1, W):
                    if chain_open & (i < len_b):
                        p_idx = q0 + i
                        in_packed = (p_idx >= 0) & (p_idx < MAX_PACKED_ROWS)
                        mask_ok = (~grammar_on) | (tl.load(RowMaskIndex + p_idx, mask=in_packed, other=-1) >= 0)
                        if (tl.load(TreeParent + b * W + i) == (i - 1)) & mask_ok:
                            chain_len = i + 1
                        else:
                            chain_open = tl.full((), False, dtype=tl.int1)
                eff_len = chain_len
                max_d = tl.minimum(max_d, eff_len - 1)
            elif grammar_on:
                eff_len = tl.full((), 1, dtype=tl.int32)
                max_d = tl.full((), 0, dtype=tl.int32)
    else:
        if live & grammar_on:
            eff_len = tl.full((), 1, dtype=tl.int32)
            max_d = tl.full((), 0, dtype=tl.int32)

    ok_bits = tl.full((), 1, dtype=tl.int32)
    root_valid = tl.load(DrawValidPacked + q0, mask=live, other=False) != 0

    for i in tl.static_range(1, W):
        if live & (i < eff_len):
            p = tl.load(TreeParent + b * W + i)
            p_in = (p >= 0) & (p < eff_len) & ((q0 + p) < PACKED)
            pvalid = tl.load(DrawValidPacked + q0 + p, mask=p_in, other=False) != 0
            pdraw = tl.load(DrawsPacked + q0 + p, mask=p_in, other=-1)
            tok = tl.load(TreeTokens + b * W + i)
            if pvalid & (tok == pdraw):
                ok_bits |= (1 << i)

    best_node = tl.full((), 0, dtype=tl.int32)
    best_depth = tl.full((), 0, dtype=tl.int32)
    for i in tl.static_range(1, W):
        if live & (i < eff_len):
            anc = tl.load(TreeAncMask + b * W + i)
            if (anc & (~ok_bits)) == 0:
                d = tl.load(TreeDepth + b * W + i)
                if d > best_depth:
                    best_depth = d
                    best_node = i

    best_in = live & (best_node >= 0) & ((q0 + best_node) < PACKED)
    bonus = tl.load(DrawsPacked + q0 + best_node, mask=best_in, other=0)
    path_valid = root_valid & (tl.load(DrawValidPacked + q0 + best_node, mask=best_in, other=False) != 0)
    for r in tl.static_range(W):
        tl.store(OutPath + b * W + r, r)
    cur = best_node
    for step in tl.static_range(W):
        d = best_depth - step
        if (d >= 0) & live:
            tl.store(OutPath + b * W + d, cur)
            cur_in = (cur >= 0) & ((q0 + cur) < PACKED)
            if tl.load(DrawValidPacked + q0 + cur, mask=cur_in, other=False) == 0:
                path_valid = tl.full((), False, dtype=tl.int1)
            cur = tl.load(TreeParent + b * W + cur)
            cur = tl.where(cur >= 0, cur, 0)

    for r in tl.static_range(W):
        node = tl.load(OutPath + b * W + r)
        tok = tl.load(TreeTokens + b * W + node)
        tl.store(OutPathInputs + b * W + r, tok)
        sidx = tl.where(live & (r < len_b) & ((q0 + node.to(tl.int64)) < PACKED), q0 + node.to(tl.int64), -1)
        tl.store(OutPathSampleIdx + b * W + r, sidx)
    for r in tl.static_range(W):
        if r < best_depth:
            next_node = tl.load(OutPath + b * W + r + 1)
            tl.store(OutTokenIds + b * W + r, tl.load(TreeTokens + b * W + next_node))
        elif r == best_depth:
            tl.store(OutTokenIds + b * W + r, bonus)
        else:
            tl.store(OutTokenIds + b * W + r, 0)
    for r in tl.static_range(W - 1):
        surv = 1.0 if r < best_depth else 0.0
        tl.store(OutSurvival + b * (W - 1) + r, surv)

    offered = tl.maximum(max_d, best_depth)
    proposed = tl.where(live, best_depth + 1, 1)
    accepted = tl.where(live, best_depth, 0)
    tl.store(OutProposed + b, proposed)
    tl.store(OutAccepted + b, accepted)
    tl.store(OutOffered + b, tl.where(live, offered, 0))
    tl.store(OutBonus + b, bonus)
    tl.store(OutValid + b, live & path_valid)
    tl.store(OutRngInc + b, proposed.to(tl.int64))


@torch.library.custom_op(
    "flare::litetree_walk_accept",
    mutates_args=(
        "async_grammar_gen",
        "tree_path", "path_inputs", "path_sample_indices", "acc_tokens",
        "acc_proposed", "acc_accepted", "acc_offered", "bonus",
        "acc_valid", "acc_rng_inc", "acc_surv",
    ),
)
def _tree_walk_accept_op(
    tree_tokens: torch.Tensor,
    tree_parent: torch.Tensor,
    tree_depth: torch.Tensor,
    tree_anc_mask: torch.Tensor,
    max_depth: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    draws_packed: torch.Tensor,
    draw_valid_packed: torch.Tensor,
    active: torch.Tensor,
    grammar_enabled: torch.Tensor,
    row_mask_index: torch.Tensor,
    safe_slots: torch.Tensor,
    req_gen: torch.Tensor,
    async_grammar_gen: torch.Tensor,
    tree_path: torch.Tensor,
    path_inputs: torch.Tensor,
    path_sample_indices: torch.Tensor,
    acc_tokens: torch.Tensor,
    acc_proposed: torch.Tensor,
    acc_accepted: torch.Tensor,
    acc_offered: torch.Tensor,
    bonus: torch.Tensor,
    acc_valid: torch.Tensor,
    acc_rng_inc: torch.Tensor,
    acc_surv: torch.Tensor,
    width: int,
    has_async_grammar: bool,
    max_packed_rows: int,
) -> None:
    b = int(tree_tokens.shape[0])
    packed = int(draws_packed.shape[0])
    _tree_walk_accept_packed_kernel[(b,)](
        tree_tokens, tree_parent, tree_depth, tree_anc_mask, max_depth,
        query_start_loc, lengths,
        draws_packed, draw_valid_packed, active,
        grammar_enabled, row_mask_index, safe_slots, req_gen, async_grammar_gen,
        tree_path, path_inputs, path_sample_indices, acc_tokens,
        acc_proposed, acc_accepted, acc_offered, bonus, acc_valid, acc_rng_inc, acc_surv,
        W=width, PACKED=packed, HAS_ASYNC_GRAMMAR=bool(has_async_grammar),
        MAX_PACKED_ROWS=int(max_packed_rows), num_warps=1,
    )


@_tree_walk_accept_op.register_fake
def _fake_tree_walk_accept_op(
    tree_tokens, tree_parent, tree_depth, tree_anc_mask, max_depth,
    query_start_loc, lengths, draws_packed, draw_valid_packed, active,
    grammar_enabled, row_mask_index, safe_slots, req_gen, async_grammar_gen,
    tree_path, path_inputs, path_sample_indices, acc_tokens,
    acc_proposed, acc_accepted, acc_offered, bonus, acc_valid, acc_rng_inc, acc_surv,
    width, has_async_grammar, max_packed_rows,
):
    pass


# ---------------------------------------------------------------------------
# PreparedLiteTreeRound: ragged/packed speculative round graph for Helios
# ---------------------------------------------------------------------------


class PreparedLiteTreeRound:
    """Ragged/packed LiteTree draft -> tree verify -> Sample-and-Match -> path compaction round."""

    def __init__(self, owner, batch: int, width: int, name: str, *, target_token_capacity: int | None = None):
        self.owner = owner
        self.batch = int(batch)
        self.width = int(width)
        self.name = name
        self.target_token_capacity = (
            self.batch * self.width if target_token_capacity is None else int(target_token_capacity)
        )
        self.draft_cfg = owner.weights.config.draft
        self.vocab_size = owner.weights.config.vocabulary
        self.top_k = self.draft_cfg.litetree_num_candidates
        self.depth = self.draft_cfg.litetree_num_drafts
        self.hedge_weight = self.draft_cfg.litetree_sampled_token_weight
        self.hedge_top_p = self.draft_cfg.litetree_nucleus_top_p
        self.grammar_delivery = resolve_grammar_delivery(owner.requests, enabled=(owner.completion is not None))
        if self.grammar_delivery is not None and self.grammar_delivery.mask_words < (self.vocab_size + 31) // 32:
            raise ValueError("grammar_delivery.mask_words must cover verification vocabulary")
        self.grammar_wait = None
        self.validator = None
        self.validation = None
        self.decoder = None
        self.context = None
        self.draft = None
        self.tree_head = None
        self.normalization = None
        self.commit = None
        self.filter_workspace_bytes = 0
        self.batch_rows = None
        self.vocab_offset = None
        self.compilation_variant = "litetree3.g" if self.grammar_delivery is not None else "litetree3"

    def prepare(self):
        o, b, w = self.owner, self.batch, self.width
        packed = self.target_token_capacity
        device = o.pool.backing.device
        blocks = o.inputs.page_tables.shape[1]
        self.batch_rows = persistent_copy(torch.arange(b, device=device, dtype=torch.int64))
        self.vocab_offset = persistent_copy(torch.zeros((1,), dtype=torch.int32, device=device))
        self.validator = PreparedBatch(
            o.inputs, o.requests, Metadata.allocate(b, b, blocks, device),
            mode="decode", shard=o.weights.shard, pool=o.pool,
            verification_width=w, target_token_capacity=packed,
        )
        self.validation = PreparedAllReduce(
            self.validator.validation_input, self.validator.validation_sum,
            runtime=o.collectives["runtime"], coordinator=o.collectives["coordinator"],
            session=o.session, name=self.name + ".validation",
        ).functional(session=o.session)
        verify_meta = Metadata.allocate(packed, b, blocks, device, max_query_tokens=w, samples=b * w)
        self.decoder = o.decoder(
            o.weights, o.tables, o.scratch.rows(packed, packed), verify_meta, o.pool,
            mode="decode" if w == 1 else "verify", session=o.session, name=self.name + ".target", workspace=o.workspace,
            tree_mode=(w > 1), compact_logits=True,
            **o.collectives,
        )
        self.context = o.context(
            o.weights, self.decoder.auxiliary, verify_meta, o.pool,
            session=o.session, name=self.name + ".context", workspace=o.workspace,
        )
        if w > 1:
            draft_tokens = b * o.block_size
            draft_meta = Metadata.allocate(draft_tokens, b, blocks, device,
                                           max_query_tokens=o.block_size, samples=draft_tokens)
            self.draft = o.draft(
                o.weights, o.draft_scratch.rows(draft_tokens, draft_tokens), draft_meta, o.pool,
                session=o.session, name=self.name + ".draft", workspace=o.workspace,
                logit_slice=(1, 1 + self.depth),
                **o.collectives,
            )
            shared_cache = getattr(o, "_litetree_head_cache", None)
            if shared_cache is None:
                shared_cache = {}
                o._litetree_head_cache = shared_cache
            self.tree_head = PreparedLiteTreeHead(
                o.weights.draft.tree_head, o.weights.embedding,
                batch=b, depth=self.depth, top_k=self.top_k,
                session=o.session, name=self.name + ".litetree_head", examples=o.examples,
                shared_cache=shared_cache,
            )
        if self.grammar_delivery is not None:
            self.grammar_wait = PreparedGrammarWait(self.grammar_delivery)
        self.filter_workspace_bytes = probability_filter_workspace_size(packed, self.vocab_size)
        self.normalization = PreparedProbabilityNormalization(
            torch.empty((packed, 1, self.vocab_size), dtype=torch.float32, device=device),
            torch.empty((packed, 1), dtype=torch.bool, device=device),
        ).functional()
        dummy_acc = SpeculativeAcceptance.allocate(b, w, device)
        dummy_inputs = torch.zeros((b, w), dtype=torch.int64, device=device)
        self.commit = PreparedSpeculativeCommit(
            o.requests, dummy_acc, dummy_inputs,
            o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows,
            o.completion, o.frame, o.sequence,
            logits=o.scratch.rows(packed, packed).logits,
            rng=o.rng, draft_context_lag=0, compact_logits=True,
            grammar_delivery=self.grammar_delivery,
        )
        self.commit.prepare()
        self.validator.functional()
        self.decoder.release_outputs()
        self.context.functional()
        if self.draft is not None:
            self.draft.release_outputs()
        if self.tree_head is not None:
            self.tree_head.functional(session=o.session)
        self.commit.functional()
        return self

    def __call__(self):
        self._round()

    def observe(self):
        """Execute one round and return its metadata and acceptance for diagnostics."""
        draft_meta, verify_meta, acceptance, committed = self._round()
        values = {}
        for prefix, item in (("target", verify_meta), ("draft", draft_meta)):
            if item is not None:
                for field in ("live_counts", "starts", "lengths", "query_start_loc"):
                    values[f"{prefix}.{field}"] = getattr(item, field)
        for field in ("offered_drafts", "accepted_drafts", "survival", "valid"):
            values[f"acceptance.{field}"] = getattr(acceptance, field)
        for field in ("accepted_drafts", "emitted_count", "emitted_ids"):
            values[f"commit.{field}"] = getattr(committed, field)
        return values

    def _round(self):
        o, b, w = self.owner, self.batch, self.width
        packed = self.target_token_capacity
        device = o.pool.backing.device
        validation, present = self.validator.validate()
        validated = self.validator.begin(self.validation(validation), present=present)
        row_slots = o.inputs.row_slot_ids[:b]
        row_gens = o.inputs.row_generations[:b]
        live_rows = o.inputs.live_rows
        safe = row_slots.long().clamp(0, o.requests.capacity - 1)
        active = validated.lengths > 0
        before = o.requests.consumed_tokens[safe]
        limits = torch.where(active, o.inputs.query_lengths[:b].clamp(0, w), 0)
        states = o.inputs.request_state_rows[safe, 0]
        root = torch.where(active, o.requests.pending_token[safe], 0).clamp(0, self.vocab_size - 1)
        req_seed = o.requests.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN
        base_offset = torch.where(o.rng.generation[safe] == o.requests.generation[safe], o.rng.target_offset[safe], 0)

        if w == 1:
            draft_meta = None
            tree_tokens = root.unsqueeze(1)
            tree_parent = torch.full((b, 1), -1, dtype=torch.int32, device=device)
            tree_depth = torch.zeros((b, 1), dtype=torch.int32, device=device)
            tree_anc_mask = torch.ones((b, 1), dtype=torch.int32, device=device)
            max_depth = torch.zeros((b,), dtype=torch.int32, device=device)
        else:
            # 1. Run PRQ DFlash / LiLiCorr backbone for draft positions 1..7.
            draft_tokens_in = torch.full((b, o.block_size), self.draft_cfg.noise_token, dtype=torch.int64, device=device)
            draft_tokens_in[:, 0] = root
            draft_lengths = torch.where(active & (limits > 1), o.block_size, 0).to(torch.int32)
            draft_meta = Metadata.pack(
                before, draft_lengths, states, o.inputs.page_tables,
                draft_tokens_in, o.inputs.live_rows,
                token_capacity=b * o.block_size, sample_count=b * o.block_size,
                max_query_tokens=o.block_size, page_row_indices=safe,
            )
            head_hidden, draft_logits = self.draft.forward_litetree(draft_meta)
            if (draft_logits.dtype == torch.bfloat16 and draft_logits.shape[-1] == self.vocab_size
                    and can_shortlist_topk(draft_logits, self.vocab_offset, top_k=self.top_k,
                                           vocabulary_size=self.vocab_size, world_size=1)):
                vals20_flat, ids20_flat, lp20_flat = shortlist_topk_logprobs(
                    draft_logits, self.vocab_offset, top_k=self.top_k,
                    vocabulary_size=self.vocab_size, padded=False,
                )
                vals20 = vals20_flat.view(b, self.depth, self.top_k)
                ids20 = ids20_flat.view(b, self.depth, self.top_k)
                lp20 = lp20_flat.view(b, self.depth, self.top_k)
            else:
                vals_f32 = draft_logits.view(b, self.depth, self.vocab_size).float()
                vals20, ids20 = vals_f32.topk(self.top_k, dim=-1, sorted=True)
                lse = torch.logsumexp(vals_f32, dim=-1, keepdim=True)
                lp20 = vals20 - lse

            # 2. Compute Markov bigram feature F and run TopHead4MKD.
            mk_feat = o.markov_state.compute_features(ids20, root, row_slots, o.requests.generation)
            scores = self.tree_head(ids20, lp20, root, head_hidden.view(b, self.depth, -1), mk_feat)

            # 3. Optional Gumbel hedge + per-request best-first tree build (chain for grammar requests).
            tree_tokens, tree_parent, tree_depth, tree_anc_mask, max_depth = build_litetree(
                scores, ids20, vals20, root, req_seed, base_offset,
                o.requests.parameters, o.requests.grammar_enabled,
                o.markov_state.async_grammar_gen, o.requests.generation,
                safe, active, limits,
                num_nodes=w, hedge_weight=self.hedge_weight, hedge_top_p=self.hedge_top_p,
            )

        # 4. Pack ragged per-request trees tightly into [packed] tokens.
        verify_meta = Metadata.pack(
            before, limits.to(torch.int32), states, o.inputs.page_tables,
            tree_tokens, o.inputs.live_rows,
            token_capacity=packed, sample_count=b * w,
            max_query_tokens=w, page_row_indices=safe,
        )
        packed_parent = torch.empty((packed,), dtype=torch.int32, device=device)
        packed_depth = torch.empty((packed,), dtype=torch.int32, device=device)
        packed_anc_mask = torch.empty((packed,), dtype=torch.int32, device=device)
        packed_req = torch.empty((packed,), dtype=torch.int32, device=device)
        packed_node = torch.empty((packed,), dtype=torch.int32, device=device)
        torch.library.wrap_triton(_pack_tree_metadata_kernel)[(packed,)](
            tree_parent, tree_depth, tree_anc_mask,
            verify_meta.query_start_loc, verify_meta.lengths,
            packed_parent, packed_depth, packed_anc_mask, packed_req, packed_node,
            B=b, W=w, PACKED=packed, num_warps=1,
        )

        # 5. Publish mid-graph dynamic grammar proposals before the target forward pass.
        gd = self.grammar_delivery
        if gd is not None:
            publish_grammar_proposals(
                row_slots,
                row_gens,
                verify_meta.query_start_loc[:b],
                verify_meta.lengths,
                live_rows,
                verify_meta.query_start_loc[b : b + 1],
                tree_tokens[:, 1:],
                o.requests.generation,
                o.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                o.sequence,
            )

        # 6. Target ragged/packed tree verify forward pass over [packed] tokens.
        if w > 1:
            hidden, logits, auxiliary, records = self.decoder(
                verify_meta, tree_parent=packed_parent, tree_mask=packed_anc_mask,
            )
        else:
            hidden, logits, auxiliary, records = self.decoder(verify_meta)

        # 7. Wait for dynamic speculative grammar masks before scoring target logits.
        if self.grammar_wait is not None:
            self.grammar_wait(logits)

        # 8. Score packed [packed, V] logits (ancestor penalties + dynamic/static grammar masks + greedy partial argmax).
        blocks = triton.cdiv(self.vocab_size, _SCORE_BLOCK)
        b_pad = max(16, triton.next_power_of_2(blocks))
        scores_buf = torch.empty((packed, self.vocab_size), dtype=torch.float32, device=device)
        part_val = torch.empty((packed, blocks), dtype=torch.float32, device=device)
        part_id = torch.empty((packed, blocks), dtype=torch.int32, device=device)
        packed_top_k = torch.where(
            packed_req >= 0,
            torch.where(
                o.requests.top_k[safe[packed_req.clamp_min(0).long()]] > 0,
                o.requests.top_k[safe[packed_req.clamp_min(0).long()]],
                self.vocab_size,
            ),
            self.vocab_size,
        ).to(torch.int32).contiguous()
        packed_top_p = torch.ones((packed,), dtype=torch.float32, device=device)
        packed_min_p = torch.zeros((packed, 3), dtype=torch.float32, device=device)
        has_async = gd is not None
        logits_c = logits.contiguous()
        torch.library.wrap_triton(_tree_target_scores_packed_kernel)[(packed, blocks)](
            logits_c, o.requests.histogram, tree_tokens, packed_anc_mask, packed_req, packed_node,
            row_slots, o.requests.parameters, o.requests.grammar_mask, o.requests.grammar_enabled,
            gd.row_mask_index if has_async else row_slots,
            gd.masks if has_async else o.requests.grammar_mask,
            scores_buf, packed_top_k, packed_top_p, packed_min_p, part_val, part_id,
            o.requests.histogram.stride(0), o.requests.grammar_mask.stride(0),
            CAPACITY=o.requests.capacity, W=w, V=self.vocab_size,
            HAS_ASYNC_GRAMMAR=has_async,
            MAX_PACKED_ROWS=gd.max_packed_rows if has_async else 1,
            ASYNC_MASK_WORDS=gd.masks.stride(0) if has_async else 1,
            MAX_MASK_ROWS=gd.max_packed_rows if has_async else 1,
            BLOCK=_SCORE_BLOCK, BLOCKS=blocks, num_warps=8,
        )

        score_valid = torch.empty((packed,), dtype=torch.bool, device=device)
        torch.library.wrap_triton(_tree_scores_validate_kernel)[(packed,)](
            part_val, packed_req, score_valid,
            BLOCKS=blocks, B_PAD=b_pad, num_warps=2,
        )
        torch.library.wrap_triton(_mask_invalid_scores)[(packed, blocks)](
            scores_buf, score_valid, V=self.vocab_size, BLOCK=_SCORE_BLOCK,
        )

        # Compute top-8 TR rows on [packed] raw logits for Markov update when w > 1.
        if w > 1:
            if (logits_c.dtype == torch.bfloat16 and logits_c.shape[-1] == self.vocab_size
                    and can_shortlist_topk(logits_c, self.vocab_offset, top_k=o.markov_state.entries,
                                           vocabulary_size=self.vocab_size, world_size=1)):
                _, tr_ids8_packed, tr_lp8 = shortlist_topk_logprobs(
                    logits_c, self.vocab_offset, top_k=o.markov_state.entries,
                    vocabulary_size=self.vocab_size, padded=False,
                )
                tr_p8_raw = torch.exp(tr_lp8)
            else:
                logits_f32 = logits_c.float()
                tr_v8, tr_ids8_packed = torch.topk(
                    logits_f32, o.markov_state.entries, dim=-1, largest=True, sorted=True,
                )
                tr_lse = torch.logsumexp(logits_f32, dim=-1, keepdim=True)
                tr_p8_raw = torch.exp(tr_v8 - tr_lse)
            before_mass = tr_p8_raw.cumsum(-1) - tr_p8_raw
            tr_p8_packed = torch.where(before_mass < self.hedge_top_p, tr_p8_raw, torch.zeros_like(tr_p8_raw))

        filtered = torch.empty((packed, self.vocab_size), dtype=torch.float32, device=device)
        row_states = torch.zeros((1024 * 1024,), dtype=torch.uint8, device=device)
        softmax_ws = torch.empty((1024 * 1024,), dtype=torch.uint8, device=device)
        top_p_ws = torch.empty((self.filter_workspace_bytes,), dtype=torch.uint8, device=device)
        filter_probabilities_out(
            scores_buf, packed_top_k, packed_top_p, row_states, softmax_ws, filtered, top_p_ws,
        )
        stoch_valid = score_valid.clone()
        self.normalization.run(
            filtered.view(packed, 1, self.vocab_size),
            packed_min_p,
            filtered.view(packed, 1, self.vocab_size),
            stoch_valid.view(packed, 1),
        )

        torch.library.wrap_triton(_gumbel_argmax_packed_part_kernel)[(packed, blocks)](
            filtered, packed_req, packed_depth,
            req_seed, base_offset, o.requests.parameters, row_slots,
            part_val, part_id,
            CAPACITY=o.requests.capacity, V=self.vocab_size,
            BLOCK=_SCORE_BLOCK, BLOCKS=blocks, num_warps=8,
        )
        draws_packed = torch.empty((packed,), dtype=torch.int64, device=device)
        draw_valid_packed = torch.empty((packed,), dtype=torch.bool, device=device)
        torch.library.wrap_triton(_gumbel_argmax_finish_kernel)[(packed,)](
            part_val, part_id, packed_req, o.requests.parameters, row_slots,
            score_valid, stoch_valid, draws_packed, draw_valid_packed,
            CAPACITY=o.requests.capacity, BLOCKS=blocks, B_PAD=b_pad, V=self.vocab_size,
            num_warps=2,
        )

        # 9. Ragged Sample-and-Match tree walk.
        tree_path = torch.empty((b, w), dtype=torch.int32, device=device)
        path_inputs = torch.empty((b, w), dtype=torch.int64, device=device)
        path_sample_indices = torch.empty((b * w,), dtype=torch.int64, device=device)
        acc_tokens = torch.empty((b, w), dtype=torch.int64, device=device)
        acc_proposed = torch.empty((b,), dtype=torch.int32, device=device)
        acc_accepted = torch.empty((b,), dtype=torch.int32, device=device)
        acc_offered = torch.empty((b,), dtype=torch.int32, device=device)
        bonus = torch.empty((b,), dtype=torch.int64, device=device)
        acc_valid = torch.empty((b,), dtype=torch.bool, device=device)
        acc_rng_inc = torch.empty((b,), dtype=torch.int64, device=device)
        acc_surv = torch.empty((b, max(1, w - 1)), dtype=torch.float32, device=device)
        _tree_walk_accept_op(
            tree_tokens.contiguous(), tree_parent.contiguous(), tree_depth.contiguous(),
            tree_anc_mask.contiguous(), max_depth.contiguous(),
            verify_meta.query_start_loc.contiguous(), verify_meta.lengths.contiguous(),
            draws_packed.contiguous(), draw_valid_packed.contiguous(), active.contiguous(),
            o.requests.grammar_enabled.contiguous(),
            gd.row_mask_index if has_async else row_slots,
            safe.contiguous(), o.requests.generation.contiguous(), o.markov_state.async_grammar_gen,
            tree_path, path_inputs, path_sample_indices, acc_tokens,
            acc_proposed, acc_accepted, acc_offered, bonus, acc_valid, acc_rng_inc, acc_surv,
            w, has_async, gd.max_packed_rows if has_async else 1,
        )
        acceptance = SpeculativeAcceptance(
            token_ids=acc_tokens,
            proposed_count=acc_proposed,
            accepted_drafts=acc_accepted,
            offered_drafts=acc_offered,
            valid=acc_valid,
            rng_increment=acc_rng_inc,
            survival=acc_surv[:, : max(0, w - 1)],
        )

        # 10. Commit request state, completion outputs, logprobs, and grammar commit notification.
        committed = self.commit(
            logits, acceptance=acceptance, inputs=path_inputs,
            sample_indices=path_sample_indices, token_limits=limits.to(torch.int32),
        )
        counts = committed.emitted_count

        # 11. Compact KV cache, Mamba conv_state, ReplaySSM ring, last_hidden, and draft context.
        if w > 1:
            self.decoder.commit(counts, records, verify_meta, tree_path=tree_path)
        last_node = tree_path[self.batch_rows, (counts - 1).long().clamp(0, w - 1)].long()
        last_packed_idx = (verify_meta.query_start_loc[:b].long() + last_node).clamp(0, packed - 1)
        save_hidden(hidden[last_packed_idx], o.pool.last_hidden, verify_meta.state_rows, counts > 0)
        if self.context is not None:
            aux_gathered = torch.empty_like(auxiliary)
            aux_dim = auxiliary.shape[1]
            blk = 256
            torch.library.wrap_triton(_gather_packed_tree_aux_kernel)[(b, w, triton.cdiv(aux_dim, blk))](
                auxiliary, verify_meta.query_start_loc, verify_meta.lengths, tree_path, aux_gathered,
                auxiliary.stride(0), aux_gathered.stride(0),
                W=w, DIM=aux_dim, BLOCK=blk, num_warps=4,
            )
            self.context(aux_gathered, counts, verify_meta)
        if w > 1:
            o.markov_state.update_from_verify_packed(
                tree_tokens, tree_path, counts, acc_tokens,
                verify_meta.query_start_loc, verify_meta.lengths,
                tr_ids8_packed, tr_p8_packed, row_slots, o.requests.generation, active,
            )
        return draft_meta, verify_meta, acceptance, committed
