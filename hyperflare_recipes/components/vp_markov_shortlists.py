# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""L2-pinned vocabulary-parallel Markov-coupled shortlist generator with marginal parent mixtures."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .collectives import (
    PreparedAllGather,
    allgather_is_rank_major,
    resolve_allgather_packet_words,
    resolve_shared_allgather_layout,
)
from .markov_sampling import RowScaledFP8MarkovWeight, _slab64_transition_bias
from .shortlist_topk import _ord_u32_to_f32_u32, f32_u32_to_ord
from .vp_tree_verifier import DEFAULT_MASK_TOKEN_ID

_VP_SHORTLIST_PACKET_WORDS = 256
DEFAULT_NOISE_TOKEN_ID: int = DEFAULT_MASK_TOKEN_ID


def _markov_head_vocab_size(markov_head) -> int:
    if isinstance(markov_head, torch.Tensor):
        return int(markov_head.shape[0])
    if hasattr(markov_head, "out_features"):
        return int(markov_head.out_features)
    if hasattr(markov_head, "values") and isinstance(markov_head.values, torch.Tensor):
        return int(markov_head.values.shape[0])
    raise TypeError(f"Unsupported markov_head type: {type(markov_head).__name__}")


def make_markov_logits_fn(
    markov_embed: torch.Tensor,
    markov_head,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a CUDA-graph-safe ``tokens [N] -> logits [N, V]`` FP32 callable for replicated Markov weights."""
    mk_vocab = int(markov_embed.shape[0])
    head_vocab = _markov_head_vocab_size(markov_head)
    if head_vocab != mk_vocab:
        raise ValueError(
            f"Replicated Markov projection requires matching embed/head vocab sizes, got {mk_vocab} vs {head_vocab}"
        )

    def _project(tokens: torch.Tensor) -> torch.Tensor:
        idx = tokens.to(torch.int64).clamp(0, mk_vocab - 1)
        emb = F.embedding(idx, markov_embed)
        if isinstance(markov_head, torch.Tensor):
            return F.linear(emb.to(markov_head.dtype), markov_head).float()
        if hasattr(markov_head, "values") and hasattr(markov_head, "scale"):
            w = markov_head.values.float() * markov_head.scale[:, None]
            return F.linear(emb.float(), w)
        raise TypeError(f"Unsupported markov_head type: {type(markov_head).__name__}")

    return _project


def build_markov_coupled_shortlists(
    base_logits: torch.Tensor,
    roots: torch.Tensor,
    *,
    top_k: int,
    markov_root_fn: Callable[[torch.Tensor], torch.Tensor],
    markov_mix_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    noise_token_id: int = DEFAULT_NOISE_TOKEN_ID,
    parent_mix_k: int = 4,
    temperatures: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build CUDA-graph-safe Markov-coupled top-K candidate log-probs and IDs ``([B, D, K], [B, D, K])``.

    A draft backbone emits residual logits ``base_logits[d]`` that combine additively with
    the Markov transition head ``markov_head(prev_token)``:
    - Depth ``0`` conditions directly on ``roots`` (``base_logits[:, 0] + markov_head(roots)``).
    - Depth ``d >= 1`` forms the probability-weighted mixture over the top ``parent_mix_k`` candidates
      from depth ``d - 1`` so both primary and alternate branches stay inside top-K.
    ``noise_token_id`` is masked out at every depth before softmax/top-K selection.
    """
    if base_logits.ndim != 3:
        raise ValueError(
            f"base_logits must have shape [B, D, V], got {tuple(base_logits.shape)}"
        )
    batch, depth, vocab = (int(x) for x in base_logits.shape)
    if depth < 1:
        raise ValueError(f"base_logits depth must be >= 1, got {depth}")
    has_noise = 0 <= int(noise_token_id) < vocab
    k_eff = min(int(top_k), vocab - (1 if has_noise else 0))
    if k_eff < 1:
        raise ValueError(f"top_k={top_k} leaves no selectable tokens for vocab={vocab}")
    m_mix = min(max(1, int(parent_mix_k)), k_eff)
    mix_fn = markov_mix_fn if markov_mix_fn is not None else markov_root_fn

    temp_col: torch.Tensor | float | None = None
    if isinstance(temperatures, torch.Tensor):
        tf = temperatures.to(device=base_logits.device, dtype=torch.float32).reshape(
            batch
        )
        temp_col = torch.where(tf > 0.0, tf, torch.ones_like(tf)).view(batch, 1)
    elif temperatures is not None:
        t_val = float(temperatures)
        if t_val > 0.0 and t_val != 1.0:
            temp_col = t_val

    # Depth 0: exact conditioning on roots.
    mk0 = markov_root_fn(roots.to(torch.int64).reshape(batch).contiguous()).float()
    z0 = base_logits[:, 0, :].float() + mk0
    if has_noise:
        z0[:, int(noise_token_id)] = -float("inf")
    if temp_col is not None:
        z0 = z0 / temp_col
    lp0 = F.log_softmax(z0, dim=-1)
    vals0, ids0 = torch.topk(lp0, k=k_eff, dim=-1)

    lp_rows = [vals0]
    id_rows = [ids0.to(torch.int64)]
    for d in range(1, depth):
        prev_ids = id_rows[-1][:, :m_mix]
        prev_w = F.softmax(lp_rows[-1][:, :m_mix], dim=-1)
        mk_m = (
            mix_fn(prev_ids.reshape(-1).contiguous()).float().view(batch, m_mix, vocab)
        )
        zm = base_logits[:, d, None, :].float() + mk_m
        if has_noise:
            zm[:, :, int(noise_token_id)] = -float("inf")
        if isinstance(temp_col, torch.Tensor):
            zm = zm / temp_col[:, :, None]
        elif temp_col is not None:
            zm = zm / temp_col
        pm = F.softmax(zm, dim=-1)
        mix_p = (prev_w[:, :, None] * pm).sum(dim=1)
        lp_d = torch.log(mix_p.clamp_min(1e-30))
        if has_noise:
            lp_d[:, int(noise_token_id)] = -float("inf")
        vals_d, ids_d = torch.topk(lp_d, k=k_eff, dim=-1)
        lp_rows.append(vals_d)
        id_rows.append(ids_d.to(torch.int64))

    return torch.stack(lp_rows, dim=1).contiguous(), torch.stack(
        id_rows, dim=1
    ).contiguous()


@triton.jit
def _vp_markov_precompute_d0_kernel(
    Roots,
    MarkEmbed,
    MarkHead,
    MarkScale,
    OutMk,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    TILE: tl.constexpr,
    FP8: tl.constexpr,
    RANK: tl.constexpr,
    MARKOV_CHUNK: tl.constexpr,
    USE_FULLROW_64: tl.constexpr = False,
):
    """Precompute depth-0 local Markov logits [B, LOCAL_V] from ``roots`` before draft logits arrive."""
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    root_tok = tl.minimum(tl.maximum(tl.load(Roots + b).to(tl.int64), 0), VOCAB - 1)
    base = (chunk * TILE).to(tl.int32)
    local_col = base + tl.arange(0, TILE)
    in_local = local_col < LOCAL_V

    if USE_FULLROW_64:
        col_r = tl.arange(0, RANK)
        e_full = tl.load(MarkEmbed + root_tok * RANK + col_r).to(tl.float32)
        if TILE == 256:
            q0 = _slab64_transition_bias(MarkHead, base, e_full, LOCAL_V, RANK)
            q1 = _slab64_transition_bias(MarkHead, base + 64, e_full, LOCAL_V, RANK)
            q2 = _slab64_transition_bias(MarkHead, base + 128, e_full, LOCAL_V, RANK)
            q3 = _slab64_transition_bias(MarkHead, base + 192, e_full, LOCAL_V, RANK)
            h0 = tl.reshape(tl.trans(tl.join(q0, q1)), (128,))
            h1 = tl.reshape(tl.trans(tl.join(q2, q3)), (128,))
            bias = tl.reshape(tl.trans(tl.join(h0, h1)), (256,))
        elif TILE == 128:
            h0 = _slab64_transition_bias(MarkHead, base, e_full, LOCAL_V, RANK)
            h1 = _slab64_transition_bias(MarkHead, base + 64, e_full, LOCAL_V, RANK)
            bias = tl.reshape(tl.trans(tl.join(h0, h1)), (128,))
        else:
            bias = _slab64_transition_bias(MarkHead, base, e_full, LOCAL_V, RANK)
    elif MARKOV_CHUNK >= RANK:
        col_r = tl.arange(0, MARKOV_CHUNK)
        r_ok = col_r < RANK
        w = tl.load(
            MarkHead + local_col[:, None].to(tl.int64) * RANK + col_r[None, :],
            mask=in_local[:, None] & r_ok[None, :],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        e = tl.load(MarkEmbed + root_tok * RANK + col_r, mask=r_ok, other=0.0).to(
            tl.float32
        )
        bias = tl.sum(w * e[None, :], axis=1)
    else:
        bias = tl.full((TILE,), 0.0, dtype=tl.float32)
        for r0 in tl.static_range(0, RANK, MARKOV_CHUNK):
            col_r = r0 + tl.arange(0, MARKOV_CHUNK)
            r_ok = col_r < RANK
            w = tl.load(
                MarkHead + local_col[:, None].to(tl.int64) * RANK + col_r[None, :],
                mask=in_local[:, None] & r_ok[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            e = tl.load(MarkEmbed + root_tok * RANK + col_r, mask=r_ok, other=0.0).to(
                tl.float32
            )
            bias += tl.sum(w * e[None, :], axis=1)
    if FP8:
        bias *= tl.load(MarkScale + local_col, mask=in_local, other=0.0).to(tl.float32)
    tl.store(OutMk + b * LOCAL_V + local_col, bias, mask=in_local)


@triton.jit
def _vp_markov_shortlist_tree_reduce_kernel(
    InKeys,
    OutKeys,
    NUM_CHUNKS: tl.constexpr,
    K_PER: tl.constexpr,
    K_PAD: tl.constexpr,
    CHUNKS_PER_GRP: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Parallel group top-K reduction over [FAMILIES, NUM_CHUNKS * K_PER] -> [FAMILIES, NUM_GROUPS * K_PER]."""
    fam = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)
    total_in = NUM_CHUNKS * K_PER
    start = grp * (CHUNKS_PER_GRP * K_PER)
    end = tl.minimum(start + CHUNKS_PER_GRP * K_PER, total_in)
    offs = tl.arange(0, BLOCK_G)
    valid = (start + offs) < end
    keys = tl.load(InKeys + fam * total_in + start + offs, mask=valid, other=-1)
    top_keys = tl.topk(keys, K_PAD, descending=True)
    k_offs = tl.arange(0, K_PAD)
    tl.store(
        OutKeys + (fam * NUM_GROUPS + grp) * K_PER + k_offs,
        top_keys,
        mask=k_offs < K_PER,
    )


@triton.jit
def _vp_markov_shortlist_stage1_kernel(
    BaseLogits,
    VocabOffset,
    PrevTok,
    MarkEmbed,
    MarkHead,
    MarkScale,
    PrecompMk,
    Temperatures,
    OutKeys,
    OutChunkMax,
    OutChunkSum,
    base_batch_stride,
    base_depth_stride,
    depth_idx,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NOISE_TOKEN_ID: tl.constexpr,
    HAS_MARKOV: tl.constexpr,
    PRECOMPUTED_MARKOV: tl.constexpr,
    FP8: tl.constexpr,
    RANK: tl.constexpr,
    MARKOV_CHUNK: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
    PREV_STRIDE: tl.constexpr,
    USE_FULLROW_64: tl.constexpr = False,
):
    """Fused single-pass sharded base_logits + Markov dot product -> chunk LSE and bitonic top-K keys."""
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    valid_local = tl.minimum(LOCAL_V, tl.maximum(VOCAB - vocab_off, 0))
    base_row_ptr = (
        BaseLogits + b * base_batch_stride + (b * 0 + depth_idx) * base_depth_stride
    )
    if HAS_MARKOV and (not PRECOMPUTED_MARKOV):
        prev_tok = tl.minimum(
            tl.maximum(tl.load(PrevTok + b * PREV_STRIDE).to(tl.int64), 0), VOCAB - 1
        )
        if USE_FULLROW_64:
            e_full = tl.load(MarkEmbed + prev_tok * RANK + tl.arange(0, RANK)).to(
                tl.float32
            )
        elif MARKOV_CHUNK >= RANK:
            col_r0 = tl.arange(0, MARKOV_CHUNK)
            r_ok0 = col_r0 < RANK
            e_hoisted = tl.load(
                MarkEmbed + prev_tok * RANK + col_r0, mask=r_ok0, other=0.0
            ).to(tl.float32)
    if HAS_TEMPERATURES:
        temp = tl.load(Temperatures + b).to(tl.float32)
    else:
        temp = FIXED_TEMP
    safe_t = tl.where(temp > 0.0, temp, 1.0)

    offs = tl.arange(0, TILE)
    k_offs = tl.arange(0, K_PAD)
    chunk_base = (chunk * (TILES_PER_CHUNK * TILE)).to(tl.int32)
    chunk_max = tl.full((), -float("inf"), dtype=tl.float32)
    chunk_sum = tl.full((), 0.0, dtype=tl.float32)
    top_keys = tl.full((K_PAD,), -1, dtype=tl.int64)

    for t in tl.static_range(TILES_PER_CHUNK):
        tile_base = chunk_base + t * TILE
        local_col = tile_base + offs
        in_local = local_col < LOCAL_V
        global_id = vocab_off + local_col
        valid = in_local & (global_id < VOCAB) & (global_id != NOISE_TOKEN_ID)
        z = tl.load(
            base_row_ptr + local_col,
            mask=valid,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if HAS_MARKOV:
            if PRECOMPUTED_MARKOV:
                bias = tl.load(
                    PrecompMk + b * LOCAL_V + local_col, mask=valid, other=0.0
                ).to(tl.float32)
            else:
                if USE_FULLROW_64:
                    if TILE == 256:
                        q0 = _slab64_transition_bias(
                            MarkHead, tile_base, e_full, valid_local, RANK
                        )
                        q1 = _slab64_transition_bias(
                            MarkHead, tile_base + 64, e_full, valid_local, RANK
                        )
                        q2 = _slab64_transition_bias(
                            MarkHead, tile_base + 128, e_full, valid_local, RANK
                        )
                        q3 = _slab64_transition_bias(
                            MarkHead, tile_base + 192, e_full, valid_local, RANK
                        )
                        h0 = tl.reshape(tl.trans(tl.join(q0, q1)), (128,))
                        h1 = tl.reshape(tl.trans(tl.join(q2, q3)), (128,))
                        bias = tl.reshape(tl.trans(tl.join(h0, h1)), (256,))
                    elif TILE == 128:
                        h0 = _slab64_transition_bias(
                            MarkHead, tile_base, e_full, valid_local, RANK
                        )
                        h1 = _slab64_transition_bias(
                            MarkHead, tile_base + 64, e_full, valid_local, RANK
                        )
                        bias = tl.reshape(tl.trans(tl.join(h0, h1)), (128,))
                    else:
                        bias = _slab64_transition_bias(
                            MarkHead, tile_base, e_full, valid_local, RANK
                        )
                elif MARKOV_CHUNK >= RANK:
                    w = tl.load(
                        MarkHead
                        + local_col[:, None].to(tl.int64) * RANK
                        + col_r0[None, :],
                        mask=valid[:, None] & r_ok0[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    ).to(tl.float32)
                    bias = tl.sum(w * e_hoisted[None, :], axis=1)
                else:
                    bias = tl.full((TILE,), 0.0, dtype=tl.float32)
                    for r0 in tl.static_range(0, RANK, MARKOV_CHUNK):
                        col_r = r0 + tl.arange(0, MARKOV_CHUNK)
                        r_ok = col_r < RANK
                        w = tl.load(
                            MarkHead
                            + local_col[:, None].to(tl.int64) * RANK
                            + col_r[None, :],
                            mask=valid[:, None] & r_ok[None, :],
                            other=0.0,
                            eviction_policy="evict_last",
                        ).to(tl.float32)
                        e = tl.load(
                            MarkEmbed + prev_tok * RANK + col_r, mask=r_ok, other=0.0
                        ).to(tl.float32)
                        bias += tl.sum(w * e[None, :], axis=1)
                if FP8:
                    bias *= tl.load(MarkScale + local_col, mask=valid, other=0.0).to(
                        tl.float32
                    )
            z += bias
        z = tl.where(valid, tl.div_rn(z, safe_t), -float("inf"))

        tile_max = tl.max(z, axis=0)
        new_max = tl.maximum(chunk_max, tile_max)
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        rescale = tl.where(
            chunk_max == -float("inf"), 0.0, tl.exp(chunk_max - safe_max)
        )
        chunk_sum = chunk_sum * rescale + tl.sum(
            tl.where(valid, tl.exp(z - safe_max), 0.0), axis=0
        )
        chunk_max = new_max

        ord_u32 = f32_u32_to_ord(z.to(tl.uint32, bitcast=True))
        key64 = tl.where(
            valid,
            (ord_u32.to(tl.int64) << 31) | (0x7FFFFFFF - local_col).to(tl.int64),
            -1,
        )
        t_top = tl.topk(key64, K_PAD, descending=True)
        if t == 0:
            top_keys = t_top
        else:
            top_keys = tl.topk(
                tl.join(top_keys, t_top).reshape(2 * K_PAD), K_PAD, descending=True
            )

    chunk_idx = b * NUM_CHUNKS + chunk
    tl.store(OutKeys + chunk_idx * K + k_offs, top_keys, mask=k_offs < K)
    tl.store(OutChunkMax + chunk_idx, chunk_max)
    tl.store(OutChunkSum + chunk_idx, chunk_sum)


@triton.jit
def _vp_markov_shortlist_stage2_kernel(
    InKeys,
    InChunkMax,
    InChunkSum,
    VocabOffset,
    OutA,
    OutB,
    NextPrev,
    NextPrevLogP,
    depth_idx,
    DEPTH: tl.constexpr,
    TOTAL_CANDS: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_S2: tl.constexpr,
    BLOCK_C: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    MIX_K: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
    PACK: tl.constexpr,
    PRE_NORMALIZED: tl.constexpr,
):
    """Merge local chunk keys and LSE stats into a gather packet (PACK=True) or final outputs (PACK=False)."""
    b = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_S2)
    keys = tl.load(InKeys + b * TOTAL_CANDS + offs, mask=offs < TOTAL_CANDS, other=-1)
    top_keys = tl.topk(keys, K_PAD, descending=True)

    if PRE_NORMALIZED:
        row_max = tl.full((), 0.0, dtype=tl.float32)
        row_sum = tl.full((), 1.0, dtype=tl.float32)
    else:
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < NUM_CHUNKS
        c_base = b * NUM_CHUNKS + c_offs
        c_max = tl.load(InChunkMax + c_base, mask=c_mask, other=-float("inf"))
        c_sum = tl.load(InChunkSum + c_base, mask=c_mask, other=0.0)
        row_max = tl.max(c_max, axis=0)
        safe_row_max = tl.where(row_max == -float("inf"), 0.0, row_max)
        row_sum = tl.sum(
            tl.where(
                c_mask & (c_max != -float("inf")),
                c_sum * tl.exp(c_max - safe_row_max),
                0.0,
            ),
            axis=0,
        )

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < K
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    valid_k = k_mask & (top_keys >= 0)
    win_ord = ((top_keys >> 31) & 0xFFFFFFFF).to(tl.uint32)
    val_f32 = tl.where(
        valid_k,
        _ord_u32_to_f32_u32(win_ord).to(tl.float32, bitcast=True),
        -float("inf"),
    )
    global_id = tl.where(
        valid_k, (0x7FFFFFFF - (top_keys & 0x7FFFFFFF)).to(tl.int32) + vocab_off, 0
    )

    if PACK:
        p_base = b * PACKET_WORDS
        tl.store(OutA + p_base, row_max)
        tl.store(OutA + p_base + 1, row_sum)
        tl.store(OutA + p_base + 2 + k_offs, val_f32, mask=k_mask)
        out_i32 = OutA.to(tl.pointer_type(tl.int32))
        tl.store(out_i32 + p_base + 2 + K + k_offs, global_id, mask=k_mask)
    else:
        if PRE_NORMALIZED:
            final_lp = val_f32
        else:
            row_lse = tl.where(
                row_max == -float("inf"), -float("inf"), row_max + tl.log(row_sum)
            )
            final_lp = val_f32 - row_lse
        out_base = (b * DEPTH + depth_idx) * K
        tl.store(OutA + out_base + k_offs, final_lp, mask=k_mask)
        tl.store(OutB + out_base + k_offs, global_id.to(tl.int64), mask=k_mask)
        m_mask = k_offs < MIX_K
        tl.store(NextPrev + b * MIX_K + k_offs, global_id.to(tl.int64), mask=m_mask)
        tl.store(NextPrevLogP + b * MIX_K + k_offs, final_lp, mask=m_mask)


@triton.jit
def _vp_markov_shortlist_merge_global_kernel(
    Gathered,
    OutLogP,
    OutIds,
    NextPrev,
    NextPrevLogP,
    depth_idx,
    BATCH: tl.constexpr,
    DEPTH: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    MIX_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PRE_NORMALIZED: tl.constexpr,
    RANK_MAJOR: tl.constexpr = False,
):
    """Combine all-gathered per-rank (max, sum_exp, top-K scores, top-K global IDs) into exact global top-K."""
    b = tl.program_id(0).to(tl.int64)
    if PRE_NORMALIZED:
        g_lse = tl.full((), 0.0, dtype=tl.float32)
    else:
        r_offs = tl.arange(0, RANK_PAD)
        r_mask = r_offs < WORLD
        if RANK_MAJOR:
            r_base = (r_offs.to(tl.int64) * BATCH + b) * PACKET_WORDS
        else:
            r_base = (b * WORLD + r_offs.to(tl.int64)) * PACKET_WORDS
        r_max = tl.load(Gathered + r_base, mask=r_mask, other=-float("inf"))
        r_sum = tl.load(Gathered + r_base + 1, mask=r_mask, other=0.0)
        g_max = tl.max(r_max, axis=0)
        safe_g_max = tl.where(g_max == -float("inf"), 0.0, g_max)
        g_sum = tl.sum(
            tl.where(
                r_mask & (r_max != -float("inf")),
                r_sum * tl.exp(r_max - safe_g_max),
                0.0,
            ),
            axis=0,
        )
        g_lse = tl.where(g_max == -float("inf"), -float("inf"), g_max + tl.log(g_sum))

    idx = tl.arange(0, BLOCK_M)
    valid = idx < (WORLD * K)
    rk = idx // K
    sl = idx % K
    if RANK_MAJOR:
        pkt_base = (rk.to(tl.int64) * BATCH + b) * PACKET_WORDS
    else:
        pkt_base = (b * WORLD + rk.to(tl.int64)) * PACKET_WORDS
    g_i32 = Gathered.to(tl.pointer_type(tl.int32))
    val_u32 = tl.load(g_i32 + pkt_base + 2 + sl, mask=valid, other=0).to(
        tl.uint32, bitcast=True
    )
    gid = tl.load(g_i32 + pkt_base + 2 + K + sl, mask=valid, other=0)
    ord_u32 = f32_u32_to_ord(val_u32)
    keys = tl.where(
        valid, (ord_u32.to(tl.int64) << 31) | (0x7FFFFFFF - gid).to(tl.int64), -1
    )
    top_keys = tl.topk(keys, K_PAD, descending=True)

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < K
    win_ord = ((top_keys >> 31) & 0xFFFFFFFF).to(tl.uint32)
    win_val = _ord_u32_to_f32_u32(win_ord).to(tl.float32, bitcast=True)
    win_gid = (0x7FFFFFFF - (top_keys & 0x7FFFFFFF)).to(tl.int32)
    final_lp = win_val - g_lse

    out_base = (b * DEPTH + depth_idx) * K
    tl.store(OutLogP + out_base + k_offs, final_lp, mask=k_mask)
    tl.store(OutIds + out_base + k_offs, win_gid.to(tl.int64), mask=k_mask)
    m_mask = k_offs < MIX_K
    tl.store(NextPrev + b * MIX_K + k_offs, win_gid.to(tl.int64), mask=m_mask)
    tl.store(NextPrevLogP + b * MIX_K + k_offs, final_lp, mask=m_mask)


@triton.jit
def _vp_markov_shortlist_mix2_stage1_kernel(
    BaseLogits,
    VocabOffset,
    PrevIds,
    MarkEmbed,
    MarkHead,
    MarkScale,
    Temperatures,
    OutZ0,
    OutZ1,
    OutKeysAll,
    OutChunkStats,
    base_batch_stride,
    base_depth_stride,
    depth_idx,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    K_PER: tl.constexpr,
    K_PAD: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NOISE_TOKEN_ID: tl.constexpr,
    FP8: tl.constexpr,
    RANK: tl.constexpr,
    MARKOV_CHUNK: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
):
    """Single-weight-load stage1 for parent_mix_k=2 using bitonic top-K over z0, z1, and 0.5*(z0+z1)."""
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    base_row_ptr = (
        BaseLogits + b * base_batch_stride + (b * 0 + depth_idx) * base_depth_stride
    )
    tok0 = tl.minimum(tl.maximum(tl.load(PrevIds + b * 2).to(tl.int64), 0), VOCAB - 1)
    tok1 = tl.minimum(
        tl.maximum(tl.load(PrevIds + b * 2 + 1).to(tl.int64), 0), VOCAB - 1
    )
    if HAS_TEMPERATURES:
        temp = tl.load(Temperatures + b).to(tl.float32)
    else:
        temp = FIXED_TEMP
    safe_t = tl.where(temp > 0.0, temp, 1.0)

    offs = tl.arange(0, TILE)
    k_offs = tl.arange(0, K_PAD)
    chunk_base = (chunk * (TILES_PER_CHUNK * TILE)).to(tl.int32)
    cmax0 = tl.full((), -float("inf"), dtype=tl.float32)
    csum0 = tl.full((), 0.0, dtype=tl.float32)
    cmax1 = tl.full((), -float("inf"), dtype=tl.float32)
    csum1 = tl.full((), 0.0, dtype=tl.float32)
    top0 = tl.full((K_PAD,), -1, dtype=tl.int64)
    top1 = tl.full((K_PAD,), -1, dtype=tl.int64)
    top01 = tl.full((K_PAD,), -1, dtype=tl.int64)

    for t in tl.static_range(TILES_PER_CHUNK):
        local_col = chunk_base + t * TILE + offs
        in_local = local_col < LOCAL_V
        global_id = vocab_off + local_col
        valid = in_local & (global_id < VOCAB) & (global_id != NOISE_TOKEN_ID)
        base_z = tl.load(
            base_row_ptr + local_col,
            mask=valid,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        bias0 = tl.full((TILE,), 0.0, dtype=tl.float32)
        bias1 = tl.full((TILE,), 0.0, dtype=tl.float32)
        for r0 in tl.static_range(0, RANK, MARKOV_CHUNK):
            col_r = r0 + tl.arange(0, MARKOV_CHUNK)
            r_ok = col_r < RANK
            w = tl.load(
                MarkHead + local_col[:, None].to(tl.int64) * RANK + col_r[None, :],
                mask=valid[:, None] & r_ok[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            e0 = tl.load(MarkEmbed + tok0 * RANK + col_r, mask=r_ok, other=0.0).to(
                tl.float32
            )
            e1 = tl.load(MarkEmbed + tok1 * RANK + col_r, mask=r_ok, other=0.0).to(
                tl.float32
            )
            bias0 += tl.sum(w * e0[None, :], axis=1)
            bias1 += tl.sum(w * e1[None, :], axis=1)
        if FP8:
            sc = tl.load(MarkScale + local_col, mask=valid, other=0.0).to(tl.float32)
            bias0 *= sc
            bias1 *= sc

        z0 = tl.where(valid, tl.div_rn(base_z + bias0, safe_t), -float("inf"))
        z1 = tl.where(valid, tl.div_rn(base_z + bias1, safe_t), -float("inf"))
        z01 = tl.where(valid, 0.5 * (z0 + z1), -float("inf"))
        tl.store(OutZ0 + b * LOCAL_V + local_col, z0, mask=in_local)
        tl.store(OutZ1 + b * LOCAL_V + local_col, z1, mask=in_local)

        tmax0 = tl.max(z0, axis=0)
        nmax0 = tl.maximum(cmax0, tmax0)
        smax0 = tl.where(nmax0 == -float("inf"), 0.0, nmax0)
        rsc0 = tl.where(cmax0 == -float("inf"), 0.0, tl.exp(cmax0 - smax0))
        csum0 = csum0 * rsc0 + tl.sum(tl.where(valid, tl.exp(z0 - smax0), 0.0), axis=0)
        cmax0 = nmax0

        tmax1 = tl.max(z1, axis=0)
        nmax1 = tl.maximum(cmax1, tmax1)
        smax1 = tl.where(nmax1 == -float("inf"), 0.0, nmax1)
        rsc1 = tl.where(cmax1 == -float("inf"), 0.0, tl.exp(cmax1 - smax1))
        csum1 = csum1 * rsc1 + tl.sum(tl.where(valid, tl.exp(z1 - smax1), 0.0), axis=0)
        cmax1 = nmax1

        ord0 = f32_u32_to_ord(z0.to(tl.uint32, bitcast=True))
        key0 = tl.where(
            valid, (ord0.to(tl.int64) << 31) | (0x7FFFFFFF - local_col).to(tl.int64), -1
        )
        ord1 = f32_u32_to_ord(z1.to(tl.uint32, bitcast=True))
        key1 = tl.where(
            valid, (ord1.to(tl.int64) << 31) | (0x7FFFFFFF - local_col).to(tl.int64), -1
        )
        ord01 = f32_u32_to_ord(z01.to(tl.uint32, bitcast=True))
        key01 = tl.where(
            valid,
            (ord01.to(tl.int64) << 31) | (0x7FFFFFFF - local_col).to(tl.int64),
            -1,
        )

        t0 = tl.topk(key0, K_PAD, descending=True)
        t1 = tl.topk(key1, K_PAD, descending=True)
        t01 = tl.topk(key01, K_PAD, descending=True)
        if t == 0:
            top0 = t0
            top1 = t1
            top01 = t01
        else:
            top0 = tl.topk(tl.join(top0, t0).reshape(2 * K_PAD), K_PAD, descending=True)
            top1 = tl.topk(tl.join(top1, t1).reshape(2 * K_PAD), K_PAD, descending=True)
            top01 = tl.topk(
                tl.join(top01, t01).reshape(2 * K_PAD), K_PAD, descending=True
            )

    total_per = NUM_CHUNKS * K_PER
    km = k_offs < K_PER
    tl.store(
        OutKeysAll + (b * 3 + 0) * total_per + chunk * K_PER + k_offs, top0, mask=km
    )
    tl.store(
        OutKeysAll + (b * 3 + 1) * total_per + chunk * K_PER + k_offs, top1, mask=km
    )
    tl.store(
        OutKeysAll + (b * 3 + 2) * total_per + chunk * K_PER + k_offs, top01, mask=km
    )
    s_base = (b * NUM_CHUNKS + chunk) * 4
    tl.store(OutChunkStats + s_base, cmax0)
    tl.store(OutChunkStats + s_base + 1, csum0)
    tl.store(OutChunkStats + s_base + 2, cmax1)
    tl.store(OutChunkStats + s_base + 3, csum1)


@triton.jit
def _vp_markov_shortlist_mix2_stage2_pack_kernel(
    InKeysAll,
    InChunkStats,
    Z0,
    Z1,
    VocabOffset,
    Packet,
    LOCAL_V: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    K_PER: tl.constexpr,
    K_PAD: tl.constexpr,
    TOTAL_PER: tl.constexpr,
    BLOCK_S2: tl.constexpr,
    N_CAND: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
):
    """Pack exact local (max0, sum0, max1, sum1) and deduplicated union of top(z0), top(z1), top((z0+z1)/2)."""
    b = tl.program_id(0).to(tl.int64)
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < NUM_CHUNKS
    cs_base = (b * NUM_CHUNKS + c_offs) * 4
    cm0 = tl.load(InChunkStats + cs_base, mask=c_mask, other=-float("inf"))
    cs0 = tl.load(InChunkStats + cs_base + 1, mask=c_mask, other=0.0)
    cm1 = tl.load(InChunkStats + cs_base + 2, mask=c_mask, other=-float("inf"))
    cs1 = tl.load(InChunkStats + cs_base + 3, mask=c_mask, other=0.0)

    rmax0 = tl.max(cm0, axis=0)
    srmax0 = tl.where(rmax0 == -float("inf"), 0.0, rmax0)
    rsum0 = tl.sum(
        tl.where(c_mask & (cm0 != -float("inf")), cs0 * tl.exp(cm0 - srmax0), 0.0),
        axis=0,
    )
    rmax1 = tl.max(cm1, axis=0)
    srmax1 = tl.where(rmax1 == -float("inf"), 0.0, rmax1)
    rsum1 = tl.sum(
        tl.where(c_mask & (cm1 != -float("inf")), cs1 * tl.exp(cm1 - srmax1), 0.0),
        axis=0,
    )

    o0 = tl.arange(0, BLOCK_S2)
    om = o0 < TOTAL_PER
    top0 = tl.topk(
        tl.load(InKeysAll + (b * 3 + 0) * TOTAL_PER + o0, mask=om, other=-1),
        K_PAD,
        descending=True,
    )
    top1 = tl.topk(
        tl.load(InKeysAll + (b * 3 + 1) * TOTAL_PER + o0, mask=om, other=-1),
        K_PAD,
        descending=True,
    )
    top01 = tl.topk(
        tl.load(InKeysAll + (b * 3 + 2) * TOTAL_PER + o0, mask=om, other=-1),
        K_PAD,
        descending=True,
    )

    k_idx = tl.arange(0, K_PAD)
    km = k_idx < K_PER

    lid0 = tl.where(
        km & (top0 >= 0), (0x7FFFFFFF - (top0 & 0x7FFFFFFF)).to(tl.int32), -1
    )
    lid1_raw = tl.where(
        km & (top1 >= 0), (0x7FFFFFFF - (top1 & 0x7FFFFFFF)).to(tl.int32), -1
    )
    dup1 = (
        tl.sum(
            ((lid1_raw[:, None] == lid0[None, :]) & (lid0[None, :] >= 0)).to(tl.int32),
            axis=1,
        )
        > 0
    )
    lid1 = tl.where(dup1, -1, lid1_raw)

    lid01_raw = tl.where(
        km & (top01 >= 0), (0x7FFFFFFF - (top01 & 0x7FFFFFFF)).to(tl.int32), -1
    )
    dup01 = (
        tl.sum(
            ((lid01_raw[:, None] == lid0[None, :]) & (lid0[None, :] >= 0)).to(tl.int32),
            axis=1,
        )
        + tl.sum(
            ((lid01_raw[:, None] == lid1[None, :]) & (lid1[None, :] >= 0)).to(tl.int32),
            axis=1,
        )
    ) > 0
    lid01 = tl.where(dup01, -1, lid01_raw)

    vocab_off = tl.load(VocabOffset).to(tl.int32)
    p_base = b * PACKET_WORDS
    pkt_i32 = Packet.to(tl.pointer_type(tl.int32))
    tl.store(Packet + p_base, rmax0)
    tl.store(Packet + p_base + 1, rsum0)
    tl.store(Packet + p_base + 2, rmax1)
    tl.store(Packet + p_base + 3, rsum1)

    z0_ptr = Z0 + b * LOCAL_V
    z1_ptr = Z1 + b * LOCAL_V

    ok0 = km & (lid0 >= 0)
    safe0 = tl.maximum(lid0, 0)
    tl.store(pkt_i32 + p_base + 4 + k_idx, tl.where(ok0, lid0 + vocab_off, -1), mask=km)
    tl.store(
        Packet + p_base + 4 + N_CAND + k_idx,
        tl.load(z0_ptr + safe0, mask=ok0, other=-float("inf")),
        mask=km,
    )
    tl.store(
        Packet + p_base + 4 + 2 * N_CAND + k_idx,
        tl.load(z1_ptr + safe0, mask=ok0, other=-float("inf")),
        mask=km,
    )

    ok1 = km & (lid1 >= 0)
    safe1 = tl.maximum(lid1, 0)
    tl.store(
        pkt_i32 + p_base + 4 + K_PER + k_idx,
        tl.where(ok1, lid1 + vocab_off, -1),
        mask=km,
    )
    tl.store(
        Packet + p_base + 4 + N_CAND + K_PER + k_idx,
        tl.load(z0_ptr + safe1, mask=ok1, other=-float("inf")),
        mask=km,
    )
    tl.store(
        Packet + p_base + 4 + 2 * N_CAND + K_PER + k_idx,
        tl.load(z1_ptr + safe1, mask=ok1, other=-float("inf")),
        mask=km,
    )

    ok01 = km & (lid01 >= 0)
    safe01 = tl.maximum(lid01, 0)
    tl.store(
        pkt_i32 + p_base + 4 + 2 * K_PER + k_idx,
        tl.where(ok01, lid01 + vocab_off, -1),
        mask=km,
    )
    tl.store(
        Packet + p_base + 4 + N_CAND + 2 * K_PER + k_idx,
        tl.load(z0_ptr + safe01, mask=ok01, other=-float("inf")),
        mask=km,
    )
    tl.store(
        Packet + p_base + 4 + 2 * N_CAND + 2 * K_PER + k_idx,
        tl.load(z1_ptr + safe01, mask=ok01, other=-float("inf")),
        mask=km,
    )


@triton.jit
def _vp_markov_shortlist_mix2_merge_global_kernel(
    Gathered,
    OutLogP,
    OutIds,
    NextPrev,
    PrevLogP,
    depth_idx,
    BATCH: tl.constexpr,
    DEPTH: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
    N_CAND: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    RANK_MAJOR: tl.constexpr = False,
):
    """Merge per-rank exact LSE_0/LSE_1 and single-gather heuristic union candidates into mix2 top-K."""
    b = tl.program_id(0).to(tl.int64)
    lp0 = tl.load(PrevLogP + b * 2).to(tl.float32)
    lp1 = tl.load(PrevLogP + b * 2 + 1).to(tl.float32)
    mx_w = tl.maximum(lp0, lp1)
    ew0 = tl.exp(lp0 - mx_w)
    ew1 = tl.exp(lp1 - mx_w)
    inv_w = 1.0 / (ew0 + ew1)
    w0 = ew0 * inv_w
    w1 = ew1 * inv_w

    r_offs = tl.arange(0, RANK_PAD)
    r_mask = r_offs < WORLD
    if RANK_MAJOR:
        r_base = (r_offs.to(tl.int64) * BATCH + b) * PACKET_WORDS
    else:
        r_base = (b * WORLD + r_offs.to(tl.int64)) * PACKET_WORDS
    rm0 = tl.load(Gathered + r_base, mask=r_mask, other=-float("inf"))
    rs0 = tl.load(Gathered + r_base + 1, mask=r_mask, other=0.0)
    rm1 = tl.load(Gathered + r_base + 2, mask=r_mask, other=-float("inf"))
    rs1 = tl.load(Gathered + r_base + 3, mask=r_mask, other=0.0)

    gm0 = tl.max(rm0, axis=0)
    sgm0 = tl.where(gm0 == -float("inf"), 0.0, gm0)
    gs0 = tl.sum(
        tl.where(r_mask & (rm0 != -float("inf")), rs0 * tl.exp(rm0 - sgm0), 0.0), axis=0
    )
    lse0 = tl.where(gm0 == -float("inf"), -float("inf"), gm0 + tl.log(gs0))

    gm1 = tl.max(rm1, axis=0)
    sgm1 = tl.where(gm1 == -float("inf"), 0.0, gm1)
    gs1 = tl.sum(
        tl.where(r_mask & (rm1 != -float("inf")), rs1 * tl.exp(rm1 - sgm1), 0.0), axis=0
    )
    lse1 = tl.where(gm1 == -float("inf"), -float("inf"), gm1 + tl.log(gs1))

    idx = tl.arange(0, BLOCK_M)
    valid = idx < (WORLD * N_CAND)
    rk = idx // N_CAND
    sl = idx % N_CAND
    if RANK_MAJOR:
        pkt_base = (rk.to(tl.int64) * BATCH + b) * PACKET_WORDS
    else:
        pkt_base = (b * WORLD + rk.to(tl.int64)) * PACKET_WORDS
    g_i32 = Gathered.to(tl.pointer_type(tl.int32))
    gid = tl.load(g_i32 + pkt_base + 4 + sl, mask=valid, other=-1)
    z0 = tl.load(Gathered + pkt_base + 4 + N_CAND + sl, mask=valid, other=-float("inf"))
    z1 = tl.load(
        Gathered + pkt_base + 4 + 2 * N_CAND + sl, mask=valid, other=-float("inf")
    )
    ok = valid & (gid >= 0)

    p0 = tl.where(ok & (z0 > -float("inf")), tl.exp(z0 - lse0), 0.0)
    p1 = tl.where(ok & (z1 > -float("inf")), tl.exp(z1 - lse1), 0.0)
    lp_mix = tl.where(ok, tl.log(tl.maximum(w0 * p0 + w1 * p1, 1e-30)), -float("inf"))
    ord_u32 = f32_u32_to_ord(lp_mix.to(tl.uint32, bitcast=True))
    keys = tl.where(
        ok, (ord_u32.to(tl.int64) << 31) | (0x7FFFFFFF - gid).to(tl.int64), -1
    )
    top_keys = tl.topk(keys, K_PAD, descending=True)

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < K
    win_ord = ((top_keys >> 31) & 0xFFFFFFFF).to(tl.uint32)
    win_lp = _ord_u32_to_f32_u32(win_ord).to(tl.float32, bitcast=True)
    win_gid = (0x7FFFFFFF - (top_keys & 0x7FFFFFFF)).to(tl.int32)

    out_base = (b * DEPTH + depth_idx) * K
    tl.store(OutLogP + out_base + k_offs, win_lp, mask=k_mask)
    tl.store(OutIds + out_base + k_offs, win_gid.to(tl.int64), mask=k_mask)
    m_mask = k_offs < 2
    tl.store(NextPrev + b * 2 + k_offs, win_gid.to(tl.int64), mask=m_mask)
    tl.store(PrevLogP + b * 2 + k_offs, win_lp, mask=m_mask)


@triton.jit
def _vp_markov_shortlist_mixM_stage1_kernel(
    BaseLogits,
    VocabOffset,
    PrevIds,
    MarkEmbed,
    MarkHead,
    MarkScale,
    Temperatures,
    OutZM,
    OutChunkMax,
    OutChunkSum,
    base_batch_stride,
    base_depth_stride,
    depth_idx,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    MIX_K: tl.constexpr,
    MIX_DOT_N: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NOISE_TOKEN_ID: tl.constexpr,
    FP8: tl.constexpr,
    RANK: tl.constexpr,
    MARKOV_CHUNK: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
):
    """Single-weight-load stage1 for general parent_mix_k=M emitting L2-resident z_m and chunk LSE stats."""
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    base_row_ptr = (
        BaseLogits + b * base_batch_stride + (b * 0 + depth_idx) * base_depth_stride
    )
    if HAS_TEMPERATURES:
        temp = tl.load(Temperatures + b).to(tl.float32)
    else:
        temp = FIXED_TEMP
    safe_t = tl.where(temp > 0.0, temp, 1.0)

    offs = tl.arange(0, TILE)
    chunk_base = (chunk * (TILES_PER_CHUNK * TILE)).to(tl.int32)
    m_offs = tl.arange(0, MIX_DOT_N)
    m_mask = m_offs < MIX_K
    toks_m = tl.minimum(
        tl.maximum(
            tl.load(PrevIds + b * MIX_K + m_offs, mask=m_mask, other=0).to(tl.int64), 0
        ),
        VOCAB - 1,
    )
    cmax = tl.full((MIX_DOT_N,), -float("inf"), dtype=tl.float32)
    csum = tl.full((MIX_DOT_N,), 0.0, dtype=tl.float32)

    for t in range(TILES_PER_CHUNK):
        local_col = chunk_base + t * TILE + offs
        in_local = local_col < LOCAL_V
        global_id = vocab_off + local_col
        valid = in_local & (global_id < VOCAB) & (global_id != NOISE_TOKEN_ID)
        base_z = tl.load(
            base_row_ptr + local_col,
            mask=valid,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if FP8:
            sc = tl.load(MarkScale + local_col, mask=valid, other=0.0).to(tl.float32)

        bias_mat = tl.zeros((TILE, MIX_DOT_N), dtype=tl.float32)
        for r0 in tl.static_range(0, RANK, MARKOV_CHUNK):
            col_r = r0 + tl.arange(0, MARKOV_CHUNK)
            r_ok = col_r < RANK
            w = tl.load(
                MarkHead + local_col[:, None].to(tl.int64) * RANK + col_r[None, :],
                mask=valid[:, None] & r_ok[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            e_mat = tl.load(
                MarkEmbed + toks_m[:, None] * RANK + col_r[None, :],
                mask=m_mask[:, None] & r_ok[None, :],
                other=0.0,
            ).to(tl.float32)
            bias_mat += tl.dot(w, tl.trans(e_mat), input_precision="ieee")
        if FP8:
            bias_mat *= sc[:, None]

        z_mat = tl.where(
            valid[:, None] & m_mask[None, :],
            tl.div_rn(base_z[:, None] + bias_mat, safe_t),
            -float("inf"),
        )
        tl.store(
            OutZM
            + (b * MIX_K + m_offs[None, :].to(tl.int64)) * LOCAL_V
            + local_col[:, None],
            z_mat,
            mask=in_local[:, None] & m_mask[None, :],
        )
        tmax = tl.max(z_mat, axis=0)
        nmax = tl.maximum(cmax, tmax)
        smax = tl.where(nmax == -float("inf"), 0.0, nmax)
        rsc = tl.where(cmax == -float("inf"), 0.0, tl.exp(cmax - smax))
        csum = csum * rsc + tl.sum(
            tl.where(
                valid[:, None] & m_mask[None, :], tl.exp(z_mat - smax[None, :]), 0.0
            ),
            axis=0,
        )
        cmax = nmax

    tl.store(
        OutChunkMax + (b * MIX_K + m_offs.to(tl.int64)) * NUM_CHUNKS + chunk,
        cmax,
        mask=m_mask,
    )
    tl.store(
        OutChunkSum + (b * MIX_K + m_offs.to(tl.int64)) * NUM_CHUNKS + chunk,
        csum,
        mask=m_mask,
    )


@triton.jit
def _vp_markov_shortlist_mixM_lse_local_kernel(
    InChunkMax,
    InChunkSum,
    OutBuf,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    MIX_K: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
    PACK: tl.constexpr,
):
    """Reduce chunk LSE stats per parent component into either an AllGather packet or global LSE."""
    bm = tl.program_id(0).to(tl.int64)
    b = bm // MIX_K
    m = bm % MIX_K
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < NUM_CHUNKS
    c_base = bm * NUM_CHUNKS + c_offs
    cm = tl.load(InChunkMax + c_base, mask=c_mask, other=-float("inf"))
    cs = tl.load(InChunkSum + c_base, mask=c_mask, other=0.0)
    rmax = tl.max(cm, axis=0)
    srmax = tl.where(rmax == -float("inf"), 0.0, rmax)
    rsum = tl.sum(
        tl.where(c_mask & (cm != -float("inf")), cs * tl.exp(cm - srmax), 0.0), axis=0
    )
    if PACK:
        tl.store(OutBuf + b * PACKET_WORDS + 2 * m, rmax)
        tl.store(OutBuf + b * PACKET_WORDS + 2 * m + 1, rsum)
    else:
        lse = tl.where(rmax == -float("inf"), -float("inf"), rmax + tl.log(rsum))
        tl.store(OutBuf + bm, lse)


@triton.jit
def _vp_markov_shortlist_mixM_lse_global_kernel(
    Gathered,
    OutGlobalLse,
    BATCH: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    MIX_K: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
    RANK_MAJOR: tl.constexpr = False,
):
    """Reduce all-gathered per-rank (max_m, sum_m) into exact global LSE_m."""
    bm = tl.program_id(0).to(tl.int64)
    b = bm // MIX_K
    m = bm % MIX_K
    r_offs = tl.arange(0, RANK_PAD)
    r_mask = r_offs < WORLD
    if RANK_MAJOR:
        r_base = (r_offs.to(tl.int64) * BATCH + b) * PACKET_WORDS + 2 * m
    else:
        r_base = (b * WORLD + r_offs.to(tl.int64)) * PACKET_WORDS + 2 * m
    rm = tl.load(Gathered + r_base, mask=r_mask, other=-float("inf"))
    rs = tl.load(Gathered + r_base + 1, mask=r_mask, other=0.0)
    gm = tl.max(rm, axis=0)
    sgm = tl.where(gm == -float("inf"), 0.0, gm)
    gs = tl.sum(
        tl.where(r_mask & (rm != -float("inf")), rs * tl.exp(rm - sgm), 0.0), axis=0
    )
    lse = tl.where(gm == -float("inf"), -float("inf"), gm + tl.log(gs))
    tl.store(OutGlobalLse + bm, lse)


@triton.jit
def _vp_markov_shortlist_mixM_l2_topk_kernel(
    ZM,
    GlobalLse,
    PrevLogP,
    VocabOffset,
    OutKeys,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    MIX_K: tl.constexpr,
    MIX_PAD: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NOISE_TOKEN_ID: tl.constexpr,
):
    """L2-only exact probability-space mixture over z_m [B, MIX_K, LOCAL_V] -> chunk top-K keys."""
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    vocab_off = tl.load(VocabOffset).to(tl.int32)

    m_offs = tl.arange(0, MIX_PAD)
    m_mask = m_offs < MIX_K
    plp = tl.load(PrevLogP + b * MIX_K + m_offs, mask=m_mask, other=-float("inf")).to(
        tl.float32
    )
    mx_p = tl.max(plp, axis=0)
    ew = tl.where(m_mask, tl.exp(plp - mx_p), 0.0)
    w_m = ew / tl.maximum(tl.sum(ew, axis=0), 1e-30)
    lse_m = tl.load(GlobalLse + b * MIX_K + m_offs, mask=m_mask, other=0.0).to(
        tl.float32
    )

    offs = tl.arange(0, TILE)
    k_offs = tl.arange(0, K_PAD)
    chunk_base = (chunk * (TILES_PER_CHUNK * TILE)).to(tl.int32)
    top_keys = tl.full((K_PAD,), -1, dtype=tl.int64)

    for t in tl.static_range(TILES_PER_CHUNK):
        local_col = chunk_base + t * TILE + offs
        in_local = local_col < LOCAL_V
        global_id = vocab_off + local_col
        valid = in_local & (global_id < VOCAB) & (global_id != NOISE_TOKEN_ID)
        zm = tl.load(
            ZM
            + (b * MIX_K + m_offs[None, :].to(tl.int64)) * LOCAL_V
            + local_col[:, None],
            mask=valid[:, None] & m_mask[None, :],
            other=-float("inf"),
        ).to(tl.float32)
        pm = tl.where(
            valid[:, None] & m_mask[None, :] & (zm > -float("inf")),
            tl.exp(zm - lse_m[None, :]),
            0.0,
        )
        mix_p = tl.sum(pm * w_m[None, :], axis=1)
        lp_mix = tl.where(valid, tl.log(tl.maximum(mix_p, 1e-30)), -float("inf"))

        ord_u32 = f32_u32_to_ord(lp_mix.to(tl.uint32, bitcast=True))
        key64 = tl.where(
            valid,
            (ord_u32.to(tl.int64) << 31) | (0x7FFFFFFF - local_col).to(tl.int64),
            -1,
        )
        t_top = tl.topk(key64, K_PAD, descending=True)
        if t == 0:
            top_keys = t_top
        else:
            top_keys = tl.topk(
                tl.join(top_keys, t_top).reshape(2 * K_PAD), K_PAD, descending=True
            )

    chunk_idx = b * NUM_CHUNKS + chunk
    tl.store(OutKeys + chunk_idx * K + k_offs, top_keys, mask=k_offs < K)


class PreparedVPMarkovShortlists:
    """Vocabulary-parallel fused sharded Markov shortlist builder supporting ``parent_mix_k >= 1``.

    Eliminates full-vocabulary draft logit AllGathers and replicated full-vocabulary Markov
    projections by fusing ``base_logits_shard + sharded_markov_head(prev_tokens)`` against a
    single HBM load of the sharded Markov head per depth:

    - ``parent_mix_k = 1``: single-pass top-K with one compact AllGather per depth.
    - ``parent_mix_k = 2`` (default): when ``exact_two_pass=False`` and ``world_size > 1``,
      uses a single-gather heuristic union of per-rank ``top(z0)``, ``top(z1)``, and
      ``top(0.5 * (z0 + z1))`` candidates scored against exact global ``LSE_0`` and ``LSE_1``
      within one AllGather packet (zero extra collectives or HBM weight reads). Set
      ``exact_two_pass=True`` to evaluate the exact full-vocabulary probability mixture.
    - ``parent_mix_k >= 3`` (for example, ``parent_mix_k = 4``) or ``exact_two_pass=True``:
      single-weight-load L2-resident exact probability-space marginal mixture across all
      ``parent_mix_k`` parents.
    """

    def __init__(
        self,
        *,
        batch: int,
        depth: int,
        local_vocab: int,
        vocab_size: int,
        top_k: int,
        start: int,
        world_size: int,
        device: torch.device | str,
        markov_embed: torch.Tensor | None = None,
        markov_head=None,
        noise_token_id: int = DEFAULT_NOISE_TOKEN_ID,
        parent_mix_k: int = 2,
        exact_two_pass: bool = False,
        runtime=None,
        session=None,
        coordinator=None,
        name: str = "vp_markov_shortlist",
        gather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        shared_gather=None,
    ) -> None:
        dev = torch.device(device)
        self.batch = int(batch)
        self.depth = int(depth)
        self.local_vocab = int(local_vocab)
        self.vocab_size = int(vocab_size)
        self.top_k = int(top_k)
        self.world_size = int(world_size)
        self.noise_token_id = int(noise_token_id)
        self.has_markov = markov_embed is not None and markov_head is not None
        self.parent_mix_k = (
            min(max(1, int(parent_mix_k)), self.top_k) if self.has_markov else 1
        )
        if gather_fn is not None and shared_gather is not None:
            raise ValueError(
                "PreparedVPMarkovShortlists accepts at most one of gather_fn or shared_gather"
            )
        required_words = 2 + 2 * self.top_k
        if required_words > _VP_SHORTLIST_PACKET_WORDS:
            raise ValueError(
                f"top_k={self.top_k} exceeds VP shortlist packet capacity ({_VP_SHORTLIST_PACKET_WORDS} words)"
            )
        self._use_gather_fn = gather_fn is not None
        self._gather_fn = gather_fn
        self.gather = None
        self.rank_major = False
        if self.world_size > 1 and not self._use_gather_fn:
            if shared_gather is not None:
                self.packet_words, self.rank_major = resolve_shared_allgather_layout(
                    shared_gather,
                    batch=self.batch,
                    world_size=self.world_size,
                    required_words=required_words,
                    runtime=runtime,
                    dtype=torch.float32,
                )
                self.gather = shared_gather
            else:
                if runtime is None:
                    raise ValueError(
                        "PreparedVPMarkovShortlists requires runtime when world_size > 1"
                    )
                # Single-parent shortlists pack (max, sum, top-K scores, top-K global IDs) in
                # 2 + 2*K words; match a fixed-width PCIe DcpAllToAll channel while keeping
                # compact power-of-two packets on SmP2PAllGather, DmaAllReduce, and RoCE.
                self.packet_words = resolve_allgather_packet_words(
                    required_words,
                    runtime=runtime,
                    max_words=_VP_SHORTLIST_PACKET_WORDS,
                    min_compact_words=64,
                    compact=(self.parent_mix_k == 1),
                )
                self.rank_major = allgather_is_rank_major(runtime)
                pkt_ex = torch.zeros(
                    (self.batch, self.packet_words), dtype=torch.float32, device=dev
                )
                out_shape = (
                    (self.world_size, self.batch, self.packet_words)
                    if self.rank_major
                    else (self.batch, self.world_size * self.packet_words)
                )
                out_ex = torch.zeros(out_shape, dtype=torch.float32, device=dev)
                self.gather = PreparedAllGather(
                    pkt_ex,
                    out_ex,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=f"{name}.gather",
                ).functional(session=session)
        else:
            self.packet_words = resolve_allgather_packet_words(
                required_words,
                runtime=None,
                max_words=_VP_SHORTLIST_PACKET_WORDS,
                min_compact_words=64,
                compact=(self.parent_mix_k == 1),
            )
        self.vocab_offset = persistent_copy(
            torch.tensor([int(start)], dtype=torch.int32, device=dev)
        )
        record_numeric_tensor(self.vocab_offset)

        self.exact_two_pass = bool(exact_two_pass)
        if self.has_markov:
            self.markov_embed = markov_embed
            if isinstance(markov_head, RowScaledFP8MarkovWeight):
                self.fp8 = True
                self.markov_values = markov_head.values
                self.markov_scale = markov_head.scale
                self.rank = int(markov_head.in_features)
                head_rows = int(markov_head.out_features)
            elif isinstance(markov_head, torch.Tensor):
                self.fp8 = False
                self.markov_values = markov_head
                self.markov_scale = None
                self.rank = int(markov_head.shape[1])
                head_rows = int(markov_head.shape[0])
            else:
                raise TypeError(
                    f"Unsupported sharded markov_head type: {type(markov_head).__name__}"
                )
            if head_rows != self.local_vocab:
                raise ValueError(
                    f"Sharded markov_head rows ({head_rows}) must match local_vocab ({self.local_vocab})"
                )
        else:
            self.markov_embed = self.markov_values = self.markov_scale = None
            self.fp8 = False
            self.rank = 64

        max_mix2_per = (min(self.packet_words, _VP_SHORTLIST_PACKET_WORDS) - 4) // 9
        self._use_mix2_single_gather = bool(
            self.has_markov
            and self.parent_mix_k == 2
            and self.world_size > 1
            and (not self.exact_two_pass)
            and (self.top_k <= max_mix2_per)
        )
        if self._use_mix2_single_gather:
            self.mix2_k_per = max_mix2_per
            self.mix2_k_pad = max(16, triton.next_power_of_2(self.mix2_k_per))
            self.mix2_n_cand = 3 * self.mix2_k_per
            self.mix2_block_m = max(
                32, triton.next_power_of_2(self.world_size * self.mix2_n_cand)
            )
        else:
            self.mix2_k_per = self.mix2_k_pad = self.mix2_n_cand = self.mix2_block_m = 0

        self.tile = 128
        self.tiles_per_chunk = 1 if self.local_vocab <= 65536 else 2
        self.num_chunks = triton.cdiv(
            self.local_vocab, self.tile * self.tiles_per_chunk
        )
        self.k_pad = max(2, triton.next_power_of_2(self.top_k))
        self.total_cands = self.num_chunks * self.top_k
        self._use_tree_s2 = self.total_cands > 512
        if self._use_tree_s2:
            self.s2_chunks_per_grp = max(2, 512 // self.top_k)
            self.s2_num_groups = triton.cdiv(self.num_chunks, self.s2_chunks_per_grp)
            self.s2_block_g = max(
                32,
                self.k_pad,
                triton.next_power_of_2(self.s2_chunks_per_grp * self.top_k),
            )
            self.s2_reduced_cands = self.s2_num_groups * self.top_k
        else:
            self.s2_chunks_per_grp = self.num_chunks
            self.s2_num_groups = 1
            self.s2_block_g = 32
            self.s2_reduced_cands = self.total_cands
        self.block_s2 = max(
            32, self.k_pad, triton.next_power_of_2(self.s2_reduced_cands)
        )
        self.block_c = max(16, triton.next_power_of_2(self.num_chunks))
        self.rank_pad = max(2, triton.next_power_of_2(self.world_size))
        self.block_m = max(
            32, self.k_pad, triton.next_power_of_2(self.world_size * self.top_k)
        )
        self.use_fullrow_markov = bool(
            self.has_markov
            and self.tile in (64, 128, 256)
            and self.rank in (64, 128, 256)
        )
        self.markov_chunk = min(32, max(16, triton.next_power_of_2(self.rank)))
        self.mix_pad = max(2, triton.next_power_of_2(self.parent_mix_k))
        if self._use_mix2_single_gather:
            self.mix2_total_per = self.num_chunks * self.mix2_k_per
            self._use_mix2_tree = self.mix2_total_per > 512
            if self._use_mix2_tree:
                self.mix2_chunks_per_grp = max(2, 512 // self.mix2_k_per)
                self.mix2_num_groups = triton.cdiv(
                    self.num_chunks, self.mix2_chunks_per_grp
                )
                self.mix2_block_g = max(
                    32,
                    self.mix2_k_pad,
                    triton.next_power_of_2(self.mix2_chunks_per_grp * self.mix2_k_per),
                )
                self.mix2_reduced_per = self.mix2_num_groups * self.mix2_k_per
            else:
                self.mix2_chunks_per_grp = self.num_chunks
                self.mix2_num_groups = 1
                self.mix2_block_g = 32
                self.mix2_reduced_per = self.mix2_total_per
            self.mix2_block_s2 = max(
                32, self.mix2_k_pad, triton.next_power_of_2(self.mix2_reduced_per)
            )
        else:
            self.mix2_total_per = self.mix2_chunks_per_grp = self.mix2_num_groups = 0
            self.mix2_block_g = self.mix2_reduced_per = self.mix2_block_s2 = 0
            self._use_mix2_tree = False

    def _resolve_gathered_rank_major(self, gathered: torch.Tensor) -> bool:
        if not self._use_gather_fn:
            return self.rank_major
        shape = tuple(gathered.shape)
        if shape == (self.world_size, self.batch, self.packet_words):
            return True
        if shape == (self.batch, self.world_size * self.packet_words):
            return False
        raise ValueError(
            f"gather_fn returned shape {shape}; expected {(self.batch, self.world_size * self.packet_words)} "
            f"or {(self.world_size, self.batch, self.packet_words)}"
        )

    def precompute_markov_d0(
        self,
        roots: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Precompute depth-0 local Markov logits ``[B, LOCAL_V]`` FP32 from ``roots``."""
        if (
            not self.has_markov
            or self.markov_embed is None
            or self.markov_values is None
        ):
            return None
        roots64 = (
            roots.to(device=self.vocab_offset.device, dtype=torch.int64)
            .reshape(self.batch)
            .contiguous()
        )
        dst = (
            torch.empty(
                (self.batch, self.local_vocab),
                dtype=torch.float32,
                device=roots64.device,
            )
            if out is None
            else out
        )
        tile = 128
        num_chunks = triton.cdiv(self.local_vocab, tile)
        scale_arg = (
            self.markov_scale
            if (self.fp8 and self.markov_scale is not None)
            else self.markov_embed
        )
        torch.library.wrap_triton(_vp_markov_precompute_d0_kernel)[
            (self.batch, num_chunks)
        ](
            roots64,
            self.markov_embed,
            self.markov_values,
            scale_arg,
            dst,
            LOCAL_V=self.local_vocab,
            VOCAB=self.vocab_size,
            TILE=tile,
            FP8=self.fp8,
            RANK=self.rank,
            MARKOV_CHUNK=self.markov_chunk,
            USE_FULLROW_64=(tile in (64, 128, 256) and self.rank in (64, 128, 256)),
            num_warps=4,
        )
        return dst

    def _allocate_state(
        self, depth: int, device: torch.device
    ) -> dict[str, torch.Tensor | None]:
        batch = self.batch
        mix_k = self.parent_mix_k
        state: dict[str, torch.Tensor | None] = {
            "out_lp": torch.empty(
                (batch, depth, self.top_k), dtype=torch.float32, device=device
            ),
            "out_ids": torch.empty(
                (batch, depth, self.top_k), dtype=torch.int64, device=device
            ),
            "stage1_keys": torch.empty(
                (batch, self.total_cands), dtype=torch.int64, device=device
            ),
            "stage1_keys_red": (
                torch.empty(
                    (batch, self.s2_reduced_cands), dtype=torch.int64, device=device
                )
                if self._use_tree_s2
                else None
            ),
            "stage1_max": torch.empty(
                (batch, self.num_chunks), dtype=torch.float32, device=device
            ),
            "stage1_sum": torch.empty(
                (batch, self.num_chunks), dtype=torch.float32, device=device
            ),
            "packet": (
                torch.empty(
                    (batch, self.packet_words), dtype=torch.float32, device=device
                )
                if self.world_size > 1
                else None
            ),
            "next_prev": torch.empty((batch, mix_k), dtype=torch.int64, device=device),
            "next_prev_lp": torch.empty(
                (batch, mix_k), dtype=torch.float32, device=device
            ),
        }
        if self._use_mix2_single_gather and depth > 1:
            state["z0"] = torch.empty(
                (batch, self.local_vocab), dtype=torch.float32, device=device
            )
            state["z1"] = torch.empty(
                (batch, self.local_vocab), dtype=torch.float32, device=device
            )
            state["mix2_keys_all"] = torch.empty(
                (batch * 3, self.mix2_total_per), dtype=torch.int64, device=device
            )
            state["mix2_keys_red"] = (
                torch.empty(
                    (batch * 3, self.mix2_reduced_per), dtype=torch.int64, device=device
                )
                if self._use_mix2_tree
                else None
            )
            state["mix2_stats"] = torch.empty(
                (batch, self.num_chunks, 4), dtype=torch.float32, device=device
            )
        elif mix_k > 1 and depth > 1:
            state["zm"] = torch.empty(
                (batch, mix_k, self.local_vocab), dtype=torch.float32, device=device
            )
            state["mixm_max"] = torch.empty(
                (batch, mix_k, self.num_chunks), dtype=torch.float32, device=device
            )
            state["mixm_sum"] = torch.empty(
                (batch, mix_k, self.num_chunks), dtype=torch.float32, device=device
            )
            state["global_lse"] = torch.empty(
                (batch, mix_k), dtype=torch.float32, device=device
            )
        return state

    def _run_depth(
        self,
        d: int,
        depth: int,
        base_logits_shard: torch.Tensor,
        roots64: torch.Tensor,
        *,
        state: dict[str, torch.Tensor | None],
        has_temps: bool,
        temps_t: torch.Tensor,
        fixed_temp: float,
        precomputed_markov_d0: torch.Tensor | None,
    ) -> None:
        batch = self.batch
        out_lp = state["out_lp"]
        out_ids = state["out_ids"]
        stage1_keys = state["stage1_keys"]
        stage1_max = state["stage1_max"]
        stage1_sum = state["stage1_sum"]
        packet = state["packet"]
        next_prev = state["next_prev"]
        next_prev_lp = state["next_prev_lp"]
        assert (
            out_lp is not None
            and out_ids is not None
            and stage1_keys is not None
            and stage1_max is not None
            and stage1_sum is not None
            and next_prev is not None
            and next_prev_lp is not None
        )

        mk_embed = self.markov_embed if self.has_markov else base_logits_shard
        mk_vals = self.markov_values if self.has_markov else base_logits_shard
        mk_scale = (
            self.markov_scale if (self.has_markov and self.fp8) else base_logits_shard
        )
        s2_warps = 2 if self.block_s2 <= 256 else (4 if self.block_s2 <= 1024 else 8)
        m_warps = 2 if self.block_m <= 256 else 4

        use_single_parent = (
            (d == 0) or (self.parent_mix_k == 1) or (not self.has_markov)
        )
        if use_single_parent:
            prev_arg = roots64 if d == 0 else next_prev
            prev_stride = 1 if d == 0 else self.parent_mix_k
            use_precomp = bool(
                d == 0 and self.has_markov and precomputed_markov_d0 is not None
            )
            precomp_arg = (
                precomputed_markov_d0.contiguous() if use_precomp else base_logits_shard
            )
            torch.library.wrap_triton(_vp_markov_shortlist_stage1_kernel)[
                (batch, self.num_chunks)
            ](
                base_logits_shard,
                self.vocab_offset,
                prev_arg,
                mk_embed,
                mk_vals,
                mk_scale,
                precomp_arg,
                temps_t,
                stage1_keys,
                stage1_max,
                stage1_sum,
                base_logits_shard.stride(0),
                base_logits_shard.stride(1),
                d,
                LOCAL_V=self.local_vocab,
                VOCAB=self.vocab_size,
                K=self.top_k,
                K_PAD=self.k_pad,
                TILE=self.tile,
                TILES_PER_CHUNK=self.tiles_per_chunk,
                NUM_CHUNKS=self.num_chunks,
                NOISE_TOKEN_ID=self.noise_token_id,
                HAS_MARKOV=self.has_markov,
                PRECOMPUTED_MARKOV=use_precomp,
                FP8=self.fp8,
                RANK=self.rank,
                MARKOV_CHUNK=self.markov_chunk,
                HAS_TEMPERATURES=has_temps,
                FIXED_TEMP=fixed_temp,
                PREV_STRIDE=prev_stride,
                USE_FULLROW_64=self.use_fullrow_markov,
                num_warps=4,
            )
            if self._use_tree_s2:
                s2_keys_in = state["stage1_keys_red"]
                assert s2_keys_in is not None
                torch.library.wrap_triton(_vp_markov_shortlist_tree_reduce_kernel)[
                    (batch, self.s2_num_groups)
                ](
                    stage1_keys,
                    s2_keys_in,
                    NUM_CHUNKS=self.num_chunks,
                    K_PER=self.top_k,
                    K_PAD=self.k_pad,
                    CHUNKS_PER_GRP=self.s2_chunks_per_grp,
                    NUM_GROUPS=self.s2_num_groups,
                    BLOCK_G=self.s2_block_g,
                    num_warps=4 if self.s2_block_g >= 512 else 2,
                )
            else:
                s2_keys_in = stage1_keys
            if self.world_size == 1:
                torch.library.wrap_triton(_vp_markov_shortlist_stage2_kernel)[(batch,)](
                    s2_keys_in,
                    stage1_max,
                    stage1_sum,
                    self.vocab_offset,
                    out_lp,
                    out_ids,
                    next_prev,
                    next_prev_lp,
                    d,
                    DEPTH=depth,
                    TOTAL_CANDS=self.s2_reduced_cands,
                    NUM_CHUNKS=self.num_chunks,
                    BLOCK_S2=self.block_s2,
                    BLOCK_C=self.block_c,
                    K=self.top_k,
                    K_PAD=self.k_pad,
                    MIX_K=self.parent_mix_k,
                    PACKET_WORDS=self.packet_words,
                    PACK=False,
                    PRE_NORMALIZED=False,
                    num_warps=s2_warps,
                )
            else:
                assert packet is not None
                torch.library.wrap_triton(_vp_markov_shortlist_stage2_kernel)[(batch,)](
                    s2_keys_in,
                    stage1_max,
                    stage1_sum,
                    self.vocab_offset,
                    packet,
                    out_ids,
                    next_prev,
                    next_prev_lp,
                    d,
                    DEPTH=depth,
                    TOTAL_CANDS=self.s2_reduced_cands,
                    NUM_CHUNKS=self.num_chunks,
                    BLOCK_S2=self.block_s2,
                    BLOCK_C=self.block_c,
                    K=self.top_k,
                    K_PAD=self.k_pad,
                    MIX_K=self.parent_mix_k,
                    PACKET_WORDS=self.packet_words,
                    PACK=True,
                    PRE_NORMALIZED=False,
                    num_warps=s2_warps,
                )
                gathered = (
                    self._gather_fn(packet)
                    if self._use_gather_fn
                    else self.gather(packet)
                )
                use_rank_major = self._resolve_gathered_rank_major(gathered)
                torch.library.wrap_triton(_vp_markov_shortlist_merge_global_kernel)[
                    (batch,)
                ](
                    gathered,
                    out_lp,
                    out_ids,
                    next_prev,
                    next_prev_lp,
                    d,
                    BATCH=batch,
                    DEPTH=depth,
                    WORLD=self.world_size,
                    RANK_PAD=self.rank_pad,
                    PACKET_WORDS=self.packet_words,
                    K=self.top_k,
                    K_PAD=self.k_pad,
                    MIX_K=self.parent_mix_k,
                    BLOCK_M=self.block_m,
                    PRE_NORMALIZED=False,
                    RANK_MAJOR=use_rank_major,
                    num_warps=m_warps,
                )
            return

        if self._use_mix2_single_gather:
            z0 = state["z0"]
            z1 = state["z1"]
            keys_all = state["mix2_keys_all"]
            stats = state["mix2_stats"]
            assert (
                z0 is not None
                and z1 is not None
                and keys_all is not None
                and stats is not None
                and packet is not None
            )
            torch.library.wrap_triton(_vp_markov_shortlist_mix2_stage1_kernel)[
                (batch, self.num_chunks)
            ](
                base_logits_shard,
                self.vocab_offset,
                next_prev,
                mk_embed,
                mk_vals,
                mk_scale,
                temps_t,
                z0,
                z1,
                keys_all,
                stats,
                base_logits_shard.stride(0),
                base_logits_shard.stride(1),
                d,
                LOCAL_V=self.local_vocab,
                VOCAB=self.vocab_size,
                K_PER=self.mix2_k_per,
                K_PAD=self.mix2_k_pad,
                TILE=self.tile,
                TILES_PER_CHUNK=self.tiles_per_chunk,
                NUM_CHUNKS=self.num_chunks,
                NOISE_TOKEN_ID=self.noise_token_id,
                FP8=self.fp8,
                RANK=self.rank,
                MARKOV_CHUNK=self.markov_chunk,
                HAS_TEMPERATURES=has_temps,
                FIXED_TEMP=fixed_temp,
                num_warps=4,
            )
            if self._use_mix2_tree:
                mix2_s2_in = state["mix2_keys_red"]
                assert mix2_s2_in is not None
                torch.library.wrap_triton(_vp_markov_shortlist_tree_reduce_kernel)[
                    (batch * 3, self.mix2_num_groups)
                ](
                    keys_all,
                    mix2_s2_in,
                    NUM_CHUNKS=self.num_chunks,
                    K_PER=self.mix2_k_per,
                    K_PAD=self.mix2_k_pad,
                    CHUNKS_PER_GRP=self.mix2_chunks_per_grp,
                    NUM_GROUPS=self.mix2_num_groups,
                    BLOCK_G=self.mix2_block_g,
                    num_warps=4 if self.mix2_block_g >= 512 else 2,
                )
            else:
                mix2_s2_in = keys_all
            s2_mix2_warps = (
                2
                if self.mix2_block_s2 <= 256
                else (4 if self.mix2_block_s2 <= 1024 else 8)
            )
            torch.library.wrap_triton(_vp_markov_shortlist_mix2_stage2_pack_kernel)[
                (batch,)
            ](
                mix2_s2_in,
                stats,
                z0,
                z1,
                self.vocab_offset,
                packet,
                LOCAL_V=self.local_vocab,
                NUM_CHUNKS=self.num_chunks,
                BLOCK_C=self.block_c,
                K_PER=self.mix2_k_per,
                K_PAD=self.mix2_k_pad,
                TOTAL_PER=self.mix2_reduced_per,
                BLOCK_S2=self.mix2_block_s2,
                N_CAND=self.mix2_n_cand,
                PACKET_WORDS=self.packet_words,
                num_warps=s2_mix2_warps,
            )
            gathered = (
                self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)
            )
            use_rank_major = self._resolve_gathered_rank_major(gathered)
            m2_warps = 2 if self.mix2_block_m <= 256 else 4
            torch.library.wrap_triton(_vp_markov_shortlist_mix2_merge_global_kernel)[
                (batch,)
            ](
                gathered,
                out_lp,
                out_ids,
                next_prev,
                next_prev_lp,
                d,
                BATCH=batch,
                DEPTH=depth,
                WORLD=self.world_size,
                RANK_PAD=self.rank_pad,
                PACKET_WORDS=self.packet_words,
                N_CAND=self.mix2_n_cand,
                K=self.top_k,
                K_PAD=self.k_pad,
                BLOCK_M=self.mix2_block_m,
                RANK_MAJOR=use_rank_major,
                num_warps=m2_warps,
            )
            return

        # General exact probability-space mixture over parent_mix_k = M parents (single W_mk load + L2 pass).
        zm = state["zm"]
        mixm_max = state["mixm_max"]
        mixm_sum = state["mixm_sum"]
        global_lse = state["global_lse"]
        assert (
            zm is not None
            and mixm_max is not None
            and mixm_sum is not None
            and global_lse is not None
        )
        mix_k = self.parent_mix_k
        torch.library.wrap_triton(_vp_markov_shortlist_mixM_stage1_kernel)[
            (batch, self.num_chunks)
        ](
            base_logits_shard,
            self.vocab_offset,
            next_prev,
            mk_embed,
            mk_vals,
            mk_scale,
            temps_t,
            zm,
            mixm_max,
            mixm_sum,
            base_logits_shard.stride(0),
            base_logits_shard.stride(1),
            d,
            LOCAL_V=self.local_vocab,
            VOCAB=self.vocab_size,
            MIX_K=mix_k,
            MIX_DOT_N=max(16, triton.next_power_of_2(mix_k)),
            TILE=self.tile,
            TILES_PER_CHUNK=self.tiles_per_chunk,
            NUM_CHUNKS=self.num_chunks,
            NOISE_TOKEN_ID=self.noise_token_id,
            FP8=self.fp8,
            RANK=self.rank,
            MARKOV_CHUNK=self.markov_chunk,
            HAS_TEMPERATURES=has_temps,
            FIXED_TEMP=fixed_temp,
            num_warps=4,
            num_stages=1,
        )
        if self.world_size == 1:
            torch.library.wrap_triton(_vp_markov_shortlist_mixM_lse_local_kernel)[
                (batch * mix_k,)
            ](
                mixm_max,
                mixm_sum,
                global_lse,
                NUM_CHUNKS=self.num_chunks,
                BLOCK_C=self.block_c,
                MIX_K=mix_k,
                PACKET_WORDS=self.packet_words,
                PACK=False,
                num_warps=1,
            )
        else:
            assert packet is not None
            torch.library.wrap_triton(_vp_markov_shortlist_mixM_lse_local_kernel)[
                (batch * mix_k,)
            ](
                mixm_max,
                mixm_sum,
                packet,
                NUM_CHUNKS=self.num_chunks,
                BLOCK_C=self.block_c,
                MIX_K=mix_k,
                PACKET_WORDS=self.packet_words,
                PACK=True,
                num_warps=1,
            )
            gathered_lse = (
                self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)
            )
            use_rank_major_lse = self._resolve_gathered_rank_major(gathered_lse)
            torch.library.wrap_triton(_vp_markov_shortlist_mixM_lse_global_kernel)[
                (batch * mix_k,)
            ](
                gathered_lse,
                global_lse,
                BATCH=batch,
                WORLD=self.world_size,
                RANK_PAD=self.rank_pad,
                MIX_K=mix_k,
                PACKET_WORDS=self.packet_words,
                RANK_MAJOR=use_rank_major_lse,
                num_warps=1,
            )

        torch.library.wrap_triton(_vp_markov_shortlist_mixM_l2_topk_kernel)[
            (batch, self.num_chunks)
        ](
            zm,
            global_lse,
            next_prev_lp,
            self.vocab_offset,
            stage1_keys,
            LOCAL_V=self.local_vocab,
            VOCAB=self.vocab_size,
            MIX_K=mix_k,
            MIX_PAD=self.mix_pad,
            K=self.top_k,
            K_PAD=self.k_pad,
            TILE=self.tile,
            TILES_PER_CHUNK=self.tiles_per_chunk,
            NUM_CHUNKS=self.num_chunks,
            NOISE_TOKEN_ID=self.noise_token_id,
            num_warps=4,
        )
        if self._use_tree_s2:
            s2_keys_in = state["stage1_keys_red"]
            assert s2_keys_in is not None
            torch.library.wrap_triton(_vp_markov_shortlist_tree_reduce_kernel)[
                (batch, self.s2_num_groups)
            ](
                stage1_keys,
                s2_keys_in,
                NUM_CHUNKS=self.num_chunks,
                K_PER=self.top_k,
                K_PAD=self.k_pad,
                CHUNKS_PER_GRP=self.s2_chunks_per_grp,
                NUM_GROUPS=self.s2_num_groups,
                BLOCK_G=self.s2_block_g,
                num_warps=4 if self.s2_block_g >= 512 else 2,
            )
        else:
            s2_keys_in = stage1_keys
        if self.world_size == 1:
            torch.library.wrap_triton(_vp_markov_shortlist_stage2_kernel)[(batch,)](
                s2_keys_in,
                stage1_max,
                stage1_sum,
                self.vocab_offset,
                out_lp,
                out_ids,
                next_prev,
                next_prev_lp,
                d,
                DEPTH=depth,
                TOTAL_CANDS=self.s2_reduced_cands,
                NUM_CHUNKS=self.num_chunks,
                BLOCK_S2=self.block_s2,
                BLOCK_C=self.block_c,
                K=self.top_k,
                K_PAD=self.k_pad,
                MIX_K=mix_k,
                PACKET_WORDS=self.packet_words,
                PACK=False,
                PRE_NORMALIZED=True,
                num_warps=s2_warps,
            )
        else:
            assert packet is not None
            torch.library.wrap_triton(_vp_markov_shortlist_stage2_kernel)[(batch,)](
                s2_keys_in,
                stage1_max,
                stage1_sum,
                self.vocab_offset,
                packet,
                out_ids,
                next_prev,
                next_prev_lp,
                d,
                DEPTH=depth,
                TOTAL_CANDS=self.s2_reduced_cands,
                NUM_CHUNKS=self.num_chunks,
                BLOCK_S2=self.block_s2,
                BLOCK_C=self.block_c,
                K=self.top_k,
                K_PAD=self.k_pad,
                MIX_K=mix_k,
                PACKET_WORDS=self.packet_words,
                PACK=True,
                PRE_NORMALIZED=True,
                num_warps=s2_warps,
            )
            gathered = (
                self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)
            )
            use_rank_major = self._resolve_gathered_rank_major(gathered)
            torch.library.wrap_triton(_vp_markov_shortlist_merge_global_kernel)[
                (batch,)
            ](
                gathered,
                out_lp,
                out_ids,
                next_prev,
                next_prev_lp,
                d,
                BATCH=batch,
                DEPTH=depth,
                WORLD=self.world_size,
                RANK_PAD=self.rank_pad,
                PACKET_WORDS=self.packet_words,
                K=self.top_k,
                K_PAD=self.k_pad,
                MIX_K=mix_k,
                BLOCK_M=self.block_m,
                PRE_NORMALIZED=True,
                RANK_MAJOR=use_rank_major,
                num_warps=m_warps,
            )

    def __call__(
        self,
        base_logits_shard: torch.Tensor,
        roots: torch.Tensor,
        *,
        temperatures: torch.Tensor | float | None = None,
        precomputed_markov_d0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, depth, local_v = (int(x) for x in base_logits_shard.shape)
        if batch != self.batch or depth > self.depth or local_v != self.local_vocab:
            raise ValueError(
                f"Expected base_logits_shard [{self.batch}, <= {self.depth}, {self.local_vocab}], "
                f"got {tuple(base_logits_shard.shape)}"
            )
        device = base_logits_shard.device
        roots64 = roots.to(device=device, dtype=torch.int64).reshape(batch).contiguous()
        has_temps = isinstance(temperatures, torch.Tensor)
        temps_t = (
            temperatures.to(device=device, dtype=torch.float32)
            .reshape(batch)
            .contiguous()
            if has_temps
            else roots64
        )
        fixed_temp = 1.0 if (has_temps or temperatures is None) else float(temperatures)
        state = self._allocate_state(depth, device)

        for d in range(depth):
            self._run_depth(
                d,
                depth,
                base_logits_shard,
                roots64,
                state=state,
                has_temps=has_temps,
                temps_t=temps_t,
                fixed_temp=fixed_temp,
                precomputed_markov_d0=precomputed_markov_d0,
            )

        out_lp = state["out_lp"]
        out_ids = state["out_ids"]
        assert out_lp is not None and out_ids is not None
        return out_lp, out_ids


__all__ = [
    "DEFAULT_NOISE_TOKEN_ID",
    "PreparedVPMarkovShortlists",
    "build_markov_coupled_shortlists",
    "make_markov_logits_fn",
]
