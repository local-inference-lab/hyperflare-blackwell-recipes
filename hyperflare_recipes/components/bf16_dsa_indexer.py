# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared all-BF16 DSA sparse indexer with exact hierarchical candidate sharing (SM120 v2).

SM120 optimizations (preserving 100% BF16 K/Q storage & exact 32-bit IEEE FP32 scoring):
  - **Set-Exact Device-Side Short-Context Bypass (``cache_len <= 512``):** inspired by Kimi
    ``hwopt4 D2``. When all cached compressed tokens fit inside ``topk=512`` (i.e., ``pos < 1024``
    on ratio-2 layers L2/8/14 and ``pos < 512`` on ratio-1 layers L20..36), partitions skip
    ``Q``/``W``/``K_cache`` loads and matmuls completely and emit the exact valid token set
    ``[0..cache_len-1]`` in ``<1 us`` (disable via ``short_ctx_bypass=False`` if strict
    score-sorted ordering is required even when ``cache_len <= 512``).
  - **L2 Streaming (``eviction_policy="evict_first"``):** prevents 1M-context BF16 K-cache
    scans from evicting model weights out of the 128 MiB L2 cache.
  - **Multi-Query Cooperative K-Cache Tiling (``Q_TILE=4``, ``[128,128] x [128,64]``):**
    inspired by Kimi ``hwopt4 W2-2a`` (``fp8_grouped_decode``). On DSpark verify batches
    (``rows >= 4``, ``rows % 4 == 0``), 4 queries sharing a page load each 64-token BF16
    K-tile ONCE and score all 4x32=128 heads in a single Tensor Core GEMM (4x less HBM K
    bandwidth + 4x higher arithmetic intensity), with exact per-tile fallback across
    request boundaries.
  - **SM120 Native CuTeDSL Fused Scan + Radix Top-K:** zero-spill ``bf16_mma_m16n8k16_f32``
    fused token/block scanners with exact 32-bit IEEE FP32 scoring and ``b12x`` ``run_row_topk``
    reduction, falling back cleanly to fused Triton bitonic kernels on unsupported shapes/devices.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components._cuda_device import (
    concrete_data_ptr,
    cuda_device_context,
    is_concrete_tensor,
    same_operand_device,
)
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

BF16_INDEX_HEAD_DIM = 128
BF16_INDEX_RECORD_BYTES = BF16_INDEX_HEAD_DIM * 2  # 256 bytes per compressed token
BF16_INDEX_NUM_HEADS = 32
BF16_INDEX_TOPK = 512
BF16_INDEX_BLOCK_SIZE = 8
BF16_INDEX_CANDIDATE_BLOCKS = 2048
_INT32_MAX = 2147483647
_FLT_MAX = 3.4028234663852886e38


def _ptr_aligned(tensor: torch.Tensor, align: int) -> bool:
    ptr = concrete_data_ptr(tensor)
    if ptr is None:
        return True
    return (
        (int(tensor.storage_offset()) * tensor.element_size()) % align == 0
        and ptr % align == 0
    )


def _expand_page_table(
    page_table: torch.Tensor,
    rows: int,
    *,
    request_ids: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    token_pages: torch.Tensor | None = None,
) -> torch.Tensor:
    if token_pages is not None:
        return token_pages
    if request_ids is not None:
        if rows == 0:
            return page_table[:0]
        pt_rows = int(page_table.shape[0])
        if pt_rows == 1:
            return page_table.expand(rows, -1)
        if pt_rows <= 0:
            raise ValueError("BF16 indexer page_table must have at least 1 row when request_ids is set")
        req_idx = request_ids.to(torch.int64).clamp(0, pt_rows - 1)
        return page_table.index_select(0, req_idx)
    if query_start_loc is not None:
        if rows == 0:
            return page_table[:0]
        pt_rows = int(page_table.shape[0])
        if pt_rows == 1:
            return page_table.expand(rows, -1)
        if pt_rows <= 0:
            raise ValueError("BF16 indexer page_table must have at least 1 row when query_start_loc is set")
        row_idx = torch.arange(rows, dtype=query_start_loc.dtype, device=query_start_loc.device)
        req_idx = torch.searchsorted(query_start_loc[1:], row_idx, right=True).clamp(0, pt_rows - 1).to(torch.int64)
        return page_table.index_select(0, req_idx)
    return page_table


def _view_bf16_index_cache(cache: torch.Tensor, *, page_size: int) -> torch.Tensor:
    if cache.ndim != 2 or cache.dtype != torch.uint8:
        raise ValueError(f"BF16 index cache must be rank-2 uint8, got {tuple(cache.shape)} {cache.dtype}")
    expected_bytes = page_size * BF16_INDEX_RECORD_BYTES
    if cache.shape[1] != expected_bytes:
        raise ValueError(
            f"BF16 index cache width must be {expected_bytes} for page_size={page_size}, got {cache.shape[1]}"
        )
    if cache.stride(1) != 1 or cache.stride(0) % 2 != 0:
        raise ValueError(
            f"BF16 index cache must have unit inner stride and even row stride, got {cache.stride()}"
        )
    return cache.view(torch.bfloat16)


def bf16_dsa_write_keys_reference(
    keys: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    page_size: int,
) -> None:
    """Reference BF16 indexer K cache writer (CPU and CUDA)."""
    cache_bf16 = _view_bf16_index_cache(cache, page_size=page_size)
    slots_i64 = slots.to(torch.int64)
    pages = torch.div(slots_i64, page_size, rounding_mode="floor")
    toks = slots_i64 - pages * page_size
    valid = (slots_i64 >= 0) & (pages < cache_bf16.shape[0])
    if bool(valid.any()):
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        cache_view = cache_bf16.as_strided(
            (cache_bf16.shape[0], page_size, BF16_INDEX_HEAD_DIM),
            (cache_bf16.stride(0), BF16_INDEX_HEAD_DIM, 1),
        )
        cache_view[pages[v_idx], toks[v_idx]] = keys[v_idx].to(torch.bfloat16)


def bf16_dsa_indexer_reference(
    query: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    pages: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
    candidates: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
    produce_candidates: bool = False,
    topk: int = BF16_INDEX_TOPK,
    candidate_topk_blocks: int = BF16_INDEX_CANDIDATE_BLOCKS,
):
    """Reference all-BF16 DSA sparse indexer matching b12x hierarchical block contract."""
    if query.ndim != 3 or query.shape[1] != BF16_INDEX_NUM_HEADS or query.shape[2] != BF16_INDEX_HEAD_DIM:
        raise ValueError(
            f"BF16 indexer query must have shape [rows, {BF16_INDEX_NUM_HEADS}, {BF16_INDEX_HEAD_DIM}], "
            f"got {tuple(query.shape)}"
        )
    if produce_candidates and candidates is not None:
        raise ValueError("indexer cannot both produce and consume hierarchical candidates")
    rows = query.shape[0]
    device = query.device
    cache_bf16 = _view_bf16_index_cache(cache, page_size=page_size)
    cache_view = cache_bf16.as_strided(
        (cache_bf16.shape[0], page_size, BF16_INDEX_HEAD_DIM),
        (cache_bf16.stride(0), BF16_INDEX_HEAD_DIM, 1),
    )
    q_f32 = query.float()
    w_f32 = weights.float()
    pt_width = pages.shape[1]
    width_cap = pt_width * page_size
    num_pages = cache_view.shape[0]

    out_indices = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    candidates_out = (
        torch.full((rows, candidate_topk_blocks * BF16_INDEX_BLOCK_SIZE), -1, dtype=torch.int32, device=device)
        if produce_candidates
        else None
    )
    counts_out = (
        torch.zeros((rows,), dtype=torch.int32, device=device)
        if produce_candidates
        else None
    )

    for r in range(rows):
        vis = max(0, min(int(lengths[r].item()), width_cap))
        if vis == 0:
            continue
        if candidates is not None:
            cnt = max(0, min(int(counts[r].item()), candidates.shape[1]))
            if cnt == 0:
                continue
            cand = candidates[r, :cnt].to(torch.int64)
            c_ok = (cand >= 0) & (cand < vis)
            if not bool(c_ok.any()):
                continue
            cand_valid = cand[c_ok]
            l_pages = torch.div(cand_valid, page_size, rounding_mode="floor")
            l_toks = cand_valid - l_pages * page_size
            phys_pages = pages[r, l_pages].to(torch.int64)
            p_ok = (phys_pages >= 0) & (phys_pages < num_pages)
            if not bool(p_ok.any()):
                continue
            tok_ids = cand_valid[p_ok]
            k_f32 = cache_view[phys_pages[p_ok], l_toks[p_ok]].float()
            dots = torch.matmul(q_f32[r], k_f32.t())
            scores = (torch.relu(dots) * w_f32[r, :, None]).sum(dim=0)
            scores = torch.where(torch.isnan(scores), torch.full_like(scores, float("-inf")), scores)
            scores = torch.where(scores == 0.0, torch.zeros_like(scores), scores)
            k_eff = min(topk, scores.numel())
            _, order = torch.sort(scores, descending=True, stable=True)
            pos = order[:k_eff]
            win_scores = scores[pos]
            win_ids = tok_ids[pos]
            # Canonicalize winning top-k by (score DESC, token_id ASC), matching CuTe & Triton finalize.
            id_order = torch.argsort(win_ids, descending=False, stable=True)
            win_scores = win_scores[id_order]
            win_ids = win_ids[id_order]
            sc_order = torch.argsort(win_scores, descending=True, stable=True)
            out_indices[r, :k_eff] = win_ids[sc_order].to(torch.int32)
            continue

        tok_pos = torch.arange(vis, dtype=torch.int64, device=device)
        l_pages = torch.div(tok_pos, page_size, rounding_mode="floor")
        l_toks = tok_pos - l_pages * page_size
        phys_pages = pages[r, l_pages].to(torch.int64)
        p_ok = (phys_pages >= 0) & (phys_pages < num_pages) if num_pages > 0 else torch.zeros_like(phys_pages, dtype=torch.bool)
        scores = torch.full((vis,), float("-inf"), dtype=torch.float32, device=device)
        if bool(p_ok.any()):
            valid_tok_ids = tok_pos[p_ok]
            k_f32 = cache_view[phys_pages[p_ok], l_toks[p_ok]].float()
            dots = torch.matmul(q_f32[r], k_f32.t())
            valid_scores = (torch.relu(dots) * w_f32[r, :, None]).sum(dim=0)
            valid_scores = torch.where(
                torch.isnan(valid_scores), torch.full_like(valid_scores, float("-inf")), valid_scores
            )
            valid_scores = torch.where(valid_scores == 0.0, torch.zeros_like(valid_scores), valid_scores)
            scores[p_ok] = valid_scores
            k_eff = min(topk, valid_scores.numel())
            _, order = torch.sort(valid_scores, descending=True, stable=True)
            pos = order[:k_eff]
            out_indices[r, :k_eff] = valid_tok_ids[pos].to(torch.int32)

        if produce_candidates:
            num_blocks = (vis + BF16_INDEX_BLOCK_SIZE - 1) // BF16_INDEX_BLOCK_SIZE
            padded_len = num_blocks * BF16_INDEX_BLOCK_SIZE
            padded_scores = torch.full((padded_len,), float("-inf"), dtype=torch.float32, device=device)
            padded_scores[:vis] = scores
            block_scores = padded_scores.view(num_blocks, BF16_INDEX_BLOCK_SIZE).amax(dim=1)
            newest = (vis - 1) // BF16_INDEX_BLOCK_SIZE
            block_scores_priority = torch.clamp(block_scores, max=_FLT_MAX)
            block_scores_priority[newest] = float("inf")
            sel_blocks_k = min(candidate_topk_blocks, num_blocks)
            _, b_order = torch.sort(block_scores_priority, descending=True, stable=True)
            sel_blk_ids = b_order[:sel_blocks_k]
            sel_blk_ids, _ = torch.sort(sel_blk_ids.to(torch.int64), descending=False)
            expanded = (
                sel_blk_ids[:, None] * BF16_INDEX_BLOCK_SIZE
                + torch.arange(BF16_INDEX_BLOCK_SIZE, dtype=torch.int64, device=device)[None, :]
            ).reshape(-1)
            valid_exp = expanded < vis
            expanded_out = torch.where(valid_exp, expanded.to(torch.int32), -1)
            candidates_out[r, : expanded_out.numel()] = expanded_out
            counts_out[r] = int(valid_exp.sum().item())

    return (out_indices, candidates_out, counts_out) if produce_candidates else out_indices


@triton.jit
def _bf16_index_write_keys_kernel(
    Keys,
    Slots,
    Cache,
    key_row_stride,
    key_col_stride,
    slot_stride,
    cache_page_stride,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row * slot_stride).to(tl.int64)
    if slot < 0:
        return
    page = slot // PAGE_SIZE
    if page >= num_pages:
        return
    tok = slot - page * PAGE_SIZE
    cols = tl.arange(0, D).to(tl.int64)
    val = tl.load(
        Keys + row * key_row_stride + cols * key_col_stride,
        eviction_policy="evict_first",
    )
    tl.store(
        Cache + page * cache_page_stride + tok * D + cols,
        val,
        eviction_policy="evict_first",
    )


@triton.jit
def _pack_score_idx(score, idx, valid, is_priority):
    """Order-preserving uint64 pack: (score_key_hi << 32) | (~idx_u32).

    - Invalid slots pack to 0 (strictly below every valid score including -inf).
    - Valid NaN scores map to -inf; non-priority block clamping to +FLT_MAX is done
      in ``_tile_blocks_8`` so token scoring preserves genuine ``+inf``.
    - Priority slots (mandatory newest block) pack with key_hi = 0xFFFFFFFF.
    - Equal scores tie-break deterministically in favor of smaller ``idx``.
    """
    clean_sc = tl.where(score == score, score, float("-inf"))
    clean_sc = tl.where(clean_sc == 0.0, 0.0, clean_sc)
    u = clean_sc.to(tl.uint32, bitcast=True)
    is_neg = (u & 0x80000000) != 0
    key_hi = tl.where(is_neg, ~u, u ^ 0x80000000)
    key_hi = tl.where(is_priority, tl.full(key_hi.shape, 0xFFFFFFFF, dtype=tl.uint32), key_hi)
    inv_idx = (~idx.to(tl.uint32)).to(tl.uint64)
    packed = (key_hi.to(tl.uint64) << 32) | inv_idx
    return tl.where(valid, packed, tl.zeros(packed.shape, dtype=tl.uint64))


@triton.jit
def _unpack_idx_only(packed):
    valid = (packed >> 32) != 0
    return tl.where(valid, (~(packed & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32), -1)


@triton.jit
def _unpack_score_idx(packed):
    hi = (packed >> 32).to(tl.uint32)
    valid = hi != 0
    is_priority = hi == 0xFFFFFFFF
    raw_u = tl.where((hi & 0x80000000) != 0, hi ^ 0x80000000, ~hi)
    score = raw_u.to(tl.float32, bitcast=True)
    score = tl.where(is_priority, float("inf"), score)
    pad_sent = tl.full(score.shape, 0xFFFFFFFF, dtype=tl.uint32).to(tl.float32, bitcast=True)
    score = tl.where(valid, score, pad_sent)
    idx = tl.where(valid, (~(packed & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32), -1)
    return score, idx


@triton.jit
def _bf16_index_score_candidates_kernel(
    Q,
    W,
    Cache,
    Pages,
    Lengths,
    Candidates,
    Counts,
    Scores,
    q_s0,
    q_s1,
    w_s0,
    w_s1,
    cache_page_stride,
    num_pages,
    pt_s0,
    pt_s1,
    pt_width,
    cand_s0,
    cand_s1,
    sc_s0,
    max_candidates,
    PAGE_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    t0 = tile * BLOCK_T
    cols = t0 + tl.arange(0, BLOCK_T)
    col_in = cols < max_candidates

    pad_sent = tl.full((BLOCK_T,), 0xFFFFFFFF, dtype=tl.uint32).to(tl.float32, bitcast=True)

    cnt = tl.load(Counts + row).to(tl.int64)
    cnt = tl.minimum(tl.maximum(cnt, 0), max_candidates)
    if t0 >= cnt:
        tl.store(Scores + row * sc_s0 + cols, pad_sent, mask=col_in)
        return

    cache_len = tl.load(Lengths + row).to(tl.int64)
    cache_len = tl.minimum(tl.maximum(cache_len, 0), tl.cast(pt_width, tl.int64) * PAGE_SIZE)

    col_valid = cols < cnt
    cand = tl.load(Candidates + row * cand_s0 + cols * cand_s1, mask=col_valid, other=-1).to(tl.int64)
    c_ok = col_valid & (cand >= 0) & (cand < cache_len)
    safe_c = tl.where(c_ok, cand, 0)
    l_page = safe_c // PAGE_SIZE
    l_tok = safe_c - l_page * PAGE_SIZE
    pt_ok = c_ok & (l_page < pt_width)
    phys_page = tl.load(
        Pages + row * pt_s0 + tl.where(pt_ok, l_page, 0) * pt_s1,
        mask=pt_ok,
        other=-1,
    ).to(tl.int64)
    k_ok = pt_ok & (phys_page >= 0) & (phys_page < num_pages)

    has_any = tl.sum(k_ok.to(tl.int32), axis=0) > 0
    if not has_any:
        tl.store(Scores + row * sc_s0 + cols, pad_sent, mask=col_in)
        return

    h_offs = tl.arange(0, H)
    d_offs = tl.arange(0, D)
    q = tl.load(Q + row * q_s0 + h_offs[:, None] * q_s1 + d_offs[None, :]).to(tl.bfloat16)
    w = tl.load(W + row * w_s0 + h_offs * w_s1).to(tl.float32)

    safe_page = tl.where(k_ok, phys_page, 0)
    safe_tok = tl.where(k_ok, l_tok, 0)
    k_ptrs = Cache + (safe_page * cache_page_stride + safe_tok * D)[:, None] + d_offs[None, :]
    k = tl.load(k_ptrs, mask=k_ok[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)

    dots = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
    sc = tl.sum(tl.maximum(dots, 0.0, propagate_nan=tl.PropagateNan.ALL) * w[:, None], axis=0)
    sc = tl.where(sc == sc, sc, float("-inf"))
    sc = tl.where(sc == 0.0, 0.0, sc)
    sc = tl.where(k_ok, sc, pad_sent)
    tl.store(Scores + row * sc_s0 + cols, sc, mask=col_in)


@triton.jit
def _bf16_index_cand_topk_kernel(
    Scores,
    Candidates,
    Counts,
    Out,
    sc_s0,
    cand_s0,
    cand_s1,
    out_s0,
    max_candidates,
    TOK_K: tl.constexpr,
):
    """Fused single-CTA top-512 selection over candidate scores with canonical (score DESC, token_id ASC) output."""
    row = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts + row).to(tl.int64)
    cnt = tl.minimum(tl.maximum(cnt, 0), max_candidates)
    tok_offs = tl.arange(0, TOK_K)
    pad_sent = tl.full((TOK_K,), 0xFFFFFFFF, dtype=tl.uint32).to(tl.float32, bitcast=True)

    top = tl.zeros((TOK_K,), dtype=tl.uint64)
    false_k = tl.zeros((TOK_K,), dtype=tl.int1)
    num_chunks = (cnt + TOK_K - 1) // TOK_K
    for chunk in range(0, num_chunks):
        cols = chunk * TOK_K + tok_offs
        c_in = cols < cnt
        cand = tl.load(
            Candidates + row * cand_s0 + cols * cand_s1,
            mask=c_in,
            other=-1,
            eviction_policy="evict_first",
        ).to(tl.int32)
        sc = tl.load(
            Scores + row * sc_s0 + cols,
            mask=c_in,
            other=pad_sent,
            eviction_policy="evict_first",
        )
        valid = c_in & (cand >= 0) & (sc == sc)
        packed = _pack_score_idx(sc, cols.to(tl.int32), valid, false_k)
        if chunk == 0:
            top = tl.sort(packed, descending=True)
        else:
            top = tl.sort(tl.maximum(top, tl.sort(packed, descending=False)), descending=True)

    top_cols = _unpack_idx_only(top)
    has_col = top_cols >= 0
    out_cand = tl.load(
        Candidates + row * cand_s0 + tl.where(has_col, top_cols, 0).to(tl.int64) * cand_s1,
        mask=has_col,
        other=-1,
    ).to(tl.int32)
    # Re-pack selected winners with actual token_id and re-sort into canonical
    # (score DESC, token_id ASC), matching CuTe _bf16_index_finalize_topk512_kernel
    # and bf16_dsa_indexer_reference.
    score_hi = top & tl.full((TOK_K,), 0xFFFFFFFF00000000, dtype=tl.uint64)
    inv_cand = (~out_cand.to(tl.uint32)).to(tl.uint64)
    final_packed = tl.where(has_col, score_hi | inv_cand, tl.zeros((TOK_K,), dtype=tl.uint64))
    final_sorted = tl.sort(final_packed, descending=True)
    tl.store(Out + row * out_s0 + tok_offs, _unpack_idx_only(final_sorted))


@triton.jit
def _score_tile_64(
    q,
    w,
    Cache,
    Pages,
    row,
    tile_start,
    cache_len,
    cache_page_stride,
    num_pages,
    pt_s0,
    pt_s1,
    pt_width,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    t_offs = tile_start + tl.arange(0, 64)
    d_offs = tl.arange(0, D)
    t_in = t_offs < cache_len
    if PAGE_SIZE >= 64 and (PAGE_SIZE % 64) == 0:
        l_page = tile_start // PAGE_SIZE
        l_tok0 = tile_start - l_page * PAGE_SIZE
        pt_ok = (tile_start < cache_len) & (l_page < pt_width)
        phys_page = tl.load(
            Pages + row * pt_s0 + tl.where(pt_ok, l_page, 0) * pt_s1,
            mask=pt_ok,
            other=-1,
        ).to(tl.int64)
        page_ok = pt_ok & (phys_page >= 0) & (phys_page < num_pages)
        k_ok = t_in & page_ok
        safe_page = tl.where(page_ok, phys_page, 0)
        k_ptrs = Cache + (safe_page * cache_page_stride + (l_tok0 + tl.arange(0, 64)) * D)[:, None] + d_offs[None, :]
        k = tl.load(k_ptrs, mask=k_ok[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
    else:
        safe_t = tl.where(t_in, t_offs, 0)
        l_page = safe_t // PAGE_SIZE
        l_tok = safe_t - l_page * PAGE_SIZE
        pt_ok = t_in & (l_page < pt_width)
        phys_page = tl.load(
            Pages + row * pt_s0 + tl.where(pt_ok, l_page, 0) * pt_s1,
            mask=pt_ok,
            other=-1,
        ).to(tl.int64)
        k_ok = pt_ok & (phys_page >= 0) & (phys_page < num_pages)
        safe_page = tl.where(k_ok, phys_page, 0)
        safe_tok = tl.where(k_ok, l_tok, 0)
        k_ptrs = Cache + (safe_page * cache_page_stride + safe_tok * D)[:, None] + d_offs[None, :]
        k = tl.load(k_ptrs, mask=k_ok[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)

    dots = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
    sc = tl.sum(tl.maximum(dots, 0.0, propagate_nan=tl.PropagateNan.ALL) * w[:, None], axis=0)
    sc = tl.where(sc == sc, sc, float("-inf"))
    sc = tl.where(sc == 0.0, 0.0, sc)
    sc = tl.where(k_ok, sc, float("-inf"))
    return sc, k_ok, t_offs.to(tl.int32)


@triton.jit
def _tile_blocks_8(sc_64, tile_start, num_blocks, newest_block):
    blk_sc = tl.max(tl.reshape(sc_64, (8, 8)), axis=1)
    blk_sc = tl.where(blk_sc > 3.4028234663852886e38, 3.4028234663852886e38, blk_sc)
    blk_id = (tile_start // 8).to(tl.int32) + tl.arange(0, 8)
    blk_valid = blk_id < num_blocks
    is_newest = blk_valid & (blk_id == newest_block)
    return _pack_score_idx(blk_sc, blk_id, blk_valid, is_newest)


@triton.jit
def _bf16_index_partition_scan_kernel(
    Q,
    W,
    Cache,
    Pages,
    Lengths,
    PartTokPacked,
    PartBlkScores,
    PartBlkIds,
    BlkStage,
    BlkTop,
    q_s0,
    q_s1,
    w_s0,
    w_s1,
    cache_page_stride,
    num_pages,
    pt_s0,
    pt_s1,
    pt_width,
    ptp_s0,
    ptp_s1,
    pbs_s0,
    pbs_s1,
    stage_s0,
    stage_s1,
    NUM_PARTS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PRODUCE_BLOCKS: tl.constexpr,
    SHORT_CTX_BYPASS: tl.constexpr,
    TOK_K: tl.constexpr,
    BLK_K: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    part_id = tl.program_id(1).to(tl.int64)

    cache_len = tl.load(Lengths + row).to(tl.int64)
    cache_len = tl.minimum(tl.maximum(cache_len, 0), tl.cast(pt_width, tl.int64) * PAGE_SIZE)

    tok_offs = tl.arange(0, TOK_K)
    out_tok_base = row * ptp_s0 + part_id * ptp_s1

    if part_id * TOK_K >= cache_len:
        tl.store(PartTokPacked + out_tok_base + tok_offs, tl.zeros((TOK_K,), dtype=tl.uint64))
        if PRODUCE_BLOCKS:
            blk_offs = tl.arange(0, BLK_K)
            out_blk_base = row * pbs_s0 + part_id * pbs_s1
            pad_blk = tl.full((BLK_K,), 0xFFFFFFFF, dtype=tl.uint32).to(tl.float32, bitcast=True)
            tl.store(PartBlkScores + out_blk_base + blk_offs, pad_blk)
            tl.store(PartBlkIds + out_blk_base + blk_offs, -1)
        return

    # Set-Exact Short-Context Bypass (hwopt4 D2): when cache_len <= 512, every valid token fits
    # inside topk=512; emit exact valid IDs with 0 Q/W/K_cache loads and 0 matmuls.
    if SHORT_CTX_BYPASS and cache_len <= TOK_K:
        t_in = tok_offs < cache_len
        safe_t = tl.where(t_in, tok_offs, 0)
        l_page = safe_t // PAGE_SIZE
        pt_ok = t_in & (l_page < pt_width)
        phys = tl.load(
            Pages + row * pt_s0 + tl.where(pt_ok, l_page, 0) * pt_s1,
            mask=pt_ok,
            other=-1,
        ).to(tl.int64)
        valid = pt_ok & (phys >= 0) & (phys < num_pages)
        zeros_f32 = tl.zeros((TOK_K,), dtype=tl.float32)
        false_k = tl.zeros((TOK_K,), dtype=tl.int1)
        packed = tl.sort(_pack_score_idx(zeros_f32, tok_offs.to(tl.int32), valid, false_k), descending=True)
        tl.store(PartTokPacked + out_tok_base + tok_offs, packed)
        if PRODUCE_BLOCKS:
            blk_offs = tl.arange(0, BLK_K)
            num_blocks = (cache_len + 7) // 8
            b_ok = blk_offs < num_blocks
            out_blk_base = row * pbs_s0 + part_id * pbs_s1
            pad_blk = tl.full((), 0xFFFFFFFF, dtype=tl.uint32).to(tl.float32, bitcast=True)
            tl.store(PartBlkScores + out_blk_base + blk_offs, tl.where(b_ok, 0.0, pad_blk))
            tl.store(PartBlkIds + out_blk_base + blk_offs, tl.where(b_ok, blk_offs.to(tl.int32), -1))
        return

    h_offs = tl.arange(0, H)
    d_offs = tl.arange(0, D)
    q = tl.load(Q + row * q_s0 + h_offs[:, None] * q_s1 + d_offs[None, :]).to(tl.bfloat16)
    w = tl.load(W + row * w_s0 + h_offs * w_s1).to(tl.float32)

    top_tok = tl.zeros((TOK_K,), dtype=tl.uint64)
    num_blocks = (cache_len + 7) // 8
    newest_block = (cache_len - 1) // 8
    blk_pos = 0
    blk_flushes = 0
    stage_base = row * stage_s0 + part_id * stage_s1
    false_64 = tl.zeros((64,), dtype=tl.int1)
    need_block_track = PRODUCE_BLOCKS and (cache_len > BLK_K * 8)

    num_steps = (cache_len + TOK_K - 1) // TOK_K
    for step in range(part_id, num_steps, NUM_PARTS):
        base_t = step * TOK_K

        sc0, ok0, id0 = _score_tile_64(
            q, w, Cache, Pages, row, base_t + 0, cache_len,
            cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D,
        )
        sc1, ok1, id1 = _score_tile_64(
            q, w, Cache, Pages, row, base_t + 64, cache_len,
            cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D,
        )
        sc2, ok2, id2 = _score_tile_64(
            q, w, Cache, Pages, row, base_t + 128, cache_len,
            cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D,
        )
        sc3, ok3, id3 = _score_tile_64(
            q, w, Cache, Pages, row, base_t + 192, cache_len,
            cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D,
        )
        sc4, ok4, id4 = _score_tile_64(
            q, w, Cache, Pages, row, base_t + 256, cache_len,
            cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D,
        )
        sc5, ok5, id5 = _score_tile_64(
            q, w, Cache, Pages, row, base_t + 320, cache_len,
            cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D,
        )
        sc6, ok6, id6 = _score_tile_64(
            q, w, Cache, Pages, row, base_t + 384, cache_len,
            cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D,
        )
        sc7, ok7, id7 = _score_tile_64(
            q, w, Cache, Pages, row, base_t + 448, cache_len,
            cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D,
        )

        p0 = _pack_score_idx(sc0, id0, ok0, false_64)
        p1 = _pack_score_idx(sc1, id1, ok1, false_64)
        p2 = _pack_score_idx(sc2, id2, ok2, false_64)
        p3 = _pack_score_idx(sc3, id3, ok3, false_64)
        p4 = _pack_score_idx(sc4, id4, ok4, false_64)
        p5 = _pack_score_idx(sc5, id5, ok5, false_64)
        p6 = _pack_score_idx(sc6, id6, ok6, false_64)
        p7 = _pack_score_idx(sc7, id7, ok7, false_64)

        p01 = tl.reshape(tl.join(p0, p1), (128,))
        p23 = tl.reshape(tl.join(p2, p3), (128,))
        p45 = tl.reshape(tl.join(p4, p5), (128,))
        p67 = tl.reshape(tl.join(p6, p7), (128,))
        p0123 = tl.reshape(tl.join(p01, p23), (256,))
        p4567 = tl.reshape(tl.join(p45, p67), (256,))
        batch_512 = tl.reshape(tl.join(p0123, p4567), (512,))

        if step == part_id:
            top_tok = tl.sort(batch_512, descending=True)
        else:
            batch_asc = tl.sort(batch_512, descending=False)
            top_tok = tl.sort(tl.maximum(top_tok, batch_asc), descending=True)

        if need_block_track:
            b0 = _tile_blocks_8(sc0, base_t + 0, num_blocks, newest_block)
            b1 = _tile_blocks_8(sc1, base_t + 64, num_blocks, newest_block)
            b2 = _tile_blocks_8(sc2, base_t + 128, num_blocks, newest_block)
            b3 = _tile_blocks_8(sc3, base_t + 192, num_blocks, newest_block)
            b4 = _tile_blocks_8(sc4, base_t + 256, num_blocks, newest_block)
            b5 = _tile_blocks_8(sc5, base_t + 320, num_blocks, newest_block)
            b6 = _tile_blocks_8(sc6, base_t + 384, num_blocks, newest_block)
            b7 = _tile_blocks_8(sc7, base_t + 448, num_blocks, newest_block)
            b01 = tl.reshape(tl.join(b0, b1), (16,))
            b23 = tl.reshape(tl.join(b2, b3), (16,))
            b45 = tl.reshape(tl.join(b4, b5), (16,))
            b67 = tl.reshape(tl.join(b6, b7), (16,))
            b0123 = tl.reshape(tl.join(b01, b23), (32,))
            b4567 = tl.reshape(tl.join(b45, b67), (32,))
            blk_64 = tl.reshape(tl.join(b0123, b4567), (64,))
            tl.store(BlkStage + stage_base + blk_pos + tl.arange(0, 64), blk_64)
            blk_pos += 64
            if blk_pos == BLK_K:
                tl.debug_barrier()
                blk_offs = tl.arange(0, BLK_K)
                new_blk = tl.load(BlkStage + stage_base + blk_offs)
                if blk_flushes == 0:
                    cur_top = tl.sort(new_blk, descending=True)
                else:
                    cur_top = tl.load(BlkTop + stage_base + blk_offs)
                    cur_top = tl.sort(
                        tl.maximum(cur_top, tl.sort(new_blk, descending=False)),
                        descending=True,
                    )
                tl.store(BlkTop + stage_base + blk_offs, cur_top)
                tl.debug_barrier()
                blk_pos = 0
                blk_flushes += 1

    tl.store(PartTokPacked + out_tok_base + tok_offs, top_tok)

    if PRODUCE_BLOCKS:
        blk_offs = tl.arange(0, BLK_K)
        out_blk_base = row * pbs_s0 + part_id * pbs_s1
        pad_blk = tl.full((BLK_K,), 0xFFFFFFFF, dtype=tl.uint32).to(tl.float32, bitcast=True)
        if not need_block_track:
            # All blocks fit inside 2048; emit identity on part 0, padding sentinel on part > 0.
            if part_id == 0:
                b_ok = blk_offs < num_blocks
                tl.store(PartBlkScores + out_blk_base + blk_offs, tl.where(b_ok, 0.0, pad_blk))
                tl.store(PartBlkIds + out_blk_base + blk_offs, tl.where(b_ok, blk_offs.to(tl.int32), -1))
            else:
                tl.store(PartBlkScores + out_blk_base + blk_offs, pad_blk)
                tl.store(PartBlkIds + out_blk_base + blk_offs, -1)
        elif blk_flushes == 0:
            if blk_pos > 0:
                tl.debug_barrier()
                tail = tl.load(BlkStage + stage_base + blk_offs, mask=blk_offs < blk_pos, other=0)
                blk_scores, blk_ids = _unpack_score_idx(tail)
                tl.store(PartBlkScores + out_blk_base + blk_offs, blk_scores)
                tl.store(PartBlkIds + out_blk_base + blk_offs, blk_ids)
            else:
                tl.store(PartBlkScores + out_blk_base + blk_offs, pad_blk)
                tl.store(PartBlkIds + out_blk_base + blk_offs, -1)
        else:
            tl.debug_barrier()
            cur_top = tl.load(BlkTop + stage_base + blk_offs)
            if blk_pos > 0:
                tail = tl.load(BlkStage + stage_base + blk_offs, mask=blk_offs < blk_pos, other=0)
                cur_top = tl.maximum(cur_top, tl.sort(tail, descending=False))
            blk_scores, blk_ids = _unpack_score_idx(cur_top)
            tl.store(PartBlkScores + out_blk_base + blk_offs, blk_scores)
            tl.store(PartBlkIds + out_blk_base + blk_offs, blk_ids)


@triton.jit
def _score_tile_64_q4(
    q_flat,
    w0,
    w1,
    w2,
    w3,
    Cache,
    Pages,
    r0,
    r1,
    r2,
    r3,
    len0,
    len1,
    len2,
    len3,
    tile_start,
    cache_page_stride,
    num_pages,
    pt_s0,
    pt_s1,
    pt_width,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    """Score 4 queries against a 64-token K tile, loading K ONCE when all 4 share the page."""
    t_offs = tile_start + tl.arange(0, 64)
    d_offs = tl.arange(0, D)
    l_page = tile_start // PAGE_SIZE
    l_tok0 = tile_start - l_page * PAGE_SIZE
    in_pt = l_page < pt_width

    p0 = tl.load(Pages + r0 * pt_s0 + tl.where(in_pt, l_page, 0) * pt_s1, mask=in_pt & (tile_start < len0), other=-1).to(tl.int64)
    p1 = tl.load(Pages + r1 * pt_s0 + tl.where(in_pt, l_page, 0) * pt_s1, mask=in_pt & (tile_start < len1), other=-1).to(tl.int64)
    p2 = tl.load(Pages + r2 * pt_s0 + tl.where(in_pt, l_page, 0) * pt_s1, mask=in_pt & (tile_start < len2), other=-1).to(tl.int64)
    p3 = tl.load(Pages + r3 * pt_s0 + tl.where(in_pt, l_page, 0) * pt_s1, mask=in_pt & (tile_start < len3), other=-1).to(tl.int64)

    ok_p0 = (p0 >= 0) & (p0 < num_pages)
    ok_p1 = (p1 >= 0) & (p1 < num_pages)
    ok_p2 = (p2 >= 0) & (p2 < num_pages)
    ok_p3 = (p3 >= 0) & (p3 < num_pages)

    # Fast path (100% hit on same-request DSpark verify): all active rows map to the same physical page.
    ref_p = tl.where(ok_p0, p0, tl.where(ok_p1, p1, tl.where(ok_p2, p2, p3)))
    all_shared = (
        ((not ok_p0) | (p0 == ref_p))
        & ((not ok_p1) | (p1 == ref_p))
        & ((not ok_p2) | (p2 == ref_p))
        & ((not ok_p3) | (p3 == ref_p))
        & (ref_p >= 0)
        & (ref_p < num_pages)
    )
    k0_ok = ok_p0 & (t_offs < len0)
    k1_ok = ok_p1 & (t_offs < len1)
    k2_ok = ok_p2 & (t_offs < len2)
    k3_ok = ok_p3 & (t_offs < len3)

    if all_shared:
        any_valid = k0_ok | k1_ok | k2_ok | k3_ok
        k_ptrs = Cache + (ref_p * cache_page_stride + (l_tok0 + tl.arange(0, 64)) * D)[:, None] + d_offs[None, :]
        k = tl.load(k_ptrs, mask=any_valid[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
        # ONE [128, 128] x [128, 64] SM120 Tensor Core GEMM for all 4 queries!
        dots_all = tl.maximum(
            tl.dot(q_flat, tl.trans(k), out_dtype=tl.float32),
            0.0,
            propagate_nan=tl.PropagateNan.ALL,
        )
        dots_4 = tl.reshape(dots_all, (4, 32, 64))
        # tl.join appends a trailing axis of 2, so join(join(w0, w2), join(w1, w3))
        # flattens to [w0, w1, w2, w3] along axis 1 (not [w0, w2, w1, w3]).
        w_02 = tl.join(w0, w2)  # [32, 2]
        w_13 = tl.join(w1, w3)  # [32, 2]
        w_4 = tl.trans(tl.reshape(tl.join(w_02, w_13), (32, 4)))  # [4, 32] = [w0, w1, w2, w3]
        sc_4 = tl.sum(dots_4 * w_4[:, :, None], axis=1)  # [4, 64]
        q_idx = tl.arange(0, 4)[:, None]
        sc0 = tl.sum(tl.where(q_idx == 0, sc_4, 0.0), axis=0)
        sc1 = tl.sum(tl.where(q_idx == 1, sc_4, 0.0), axis=0)
        sc2 = tl.sum(tl.where(q_idx == 2, sc_4, 0.0), axis=0)
        sc3 = tl.sum(tl.where(q_idx == 3, sc_4, 0.0), axis=0)
        sc0 = tl.where(k0_ok, sc0, float("-inf"))
        sc1 = tl.where(k1_ok, sc1, float("-inf"))
        sc2 = tl.where(k2_ok, sc2, float("-inf"))
        sc3 = tl.where(k3_ok, sc3, float("-inf"))
        return sc0, k0_ok, sc1, k1_ok, sc2, k2_ok, sc3, k3_ok

    # Mixed-request boundary fallback: score each row against its own physical page.
    q_4 = tl.reshape(q_flat, (4, 32, D))
    q_idx3 = tl.arange(0, 4)[:, None, None]
    q0 = tl.sum(tl.where(q_idx3 == 0, q_4.to(tl.float32), 0.0), axis=0).to(tl.bfloat16)
    q1 = tl.sum(tl.where(q_idx3 == 1, q_4.to(tl.float32), 0.0), axis=0).to(tl.bfloat16)
    q2 = tl.sum(tl.where(q_idx3 == 2, q_4.to(tl.float32), 0.0), axis=0).to(tl.bfloat16)
    q3 = tl.sum(tl.where(q_idx3 == 3, q_4.to(tl.float32), 0.0), axis=0).to(tl.bfloat16)

    sc0, k0_ok, _ = _score_tile_64(q0, w0, Cache, Pages, r0, tile_start, len0, cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D)
    sc1, k1_ok, _ = _score_tile_64(q1, w1, Cache, Pages, r1, tile_start, len1, cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D)
    sc2, k2_ok, _ = _score_tile_64(q2, w2, Cache, Pages, r2, tile_start, len2, cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D)
    sc3, k3_ok, _ = _score_tile_64(q3, w3, Cache, Pages, r3, tile_start, len3, cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D)
    return sc0, k0_ok, sc1, k1_ok, sc2, k2_ok, sc3, k3_ok


@triton.jit
def _bf16_index_multiquery_scan_kernel(
    Q,
    W,
    Cache,
    Pages,
    Lengths,
    PartTokPacked,
    MqStage,
    q_s0,
    q_s1,
    w_s0,
    w_s1,
    cache_page_stride,
    num_pages,
    pt_s0,
    pt_s1,
    pt_width,
    ptp_s0,
    ptp_s1,
    NUM_PARTS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SHORT_CTX_BYPASS: tl.constexpr,
    TOK_K: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
):
    """Multi-query (Q_TILE=4) cooperative K-cache scan for DSpark decode/verify batches.

    Uses a single looped [128,128]x[128,64] Tensor Core dot + L2-resident 512-entry
    staging so only ONE top-512 vector is ever live in registers (0 register spills).
    """
    grp = tl.program_id(0).to(tl.int64)
    part_id = tl.program_id(1).to(tl.int64)
    r0 = grp * 4
    r1 = r0 + 1
    r2 = r0 + 2
    r3 = r0 + 3

    cap = tl.cast(pt_width, tl.int64) * PAGE_SIZE
    len0 = tl.minimum(tl.maximum(tl.load(Lengths + r0).to(tl.int64), 0), cap)
    len1 = tl.minimum(tl.maximum(tl.load(Lengths + r1).to(tl.int64), 0), cap)
    len2 = tl.minimum(tl.maximum(tl.load(Lengths + r2).to(tl.int64), 0), cap)
    len3 = tl.minimum(tl.maximum(tl.load(Lengths + r3).to(tl.int64), 0), cap)
    max_len = tl.maximum(tl.maximum(len0, len1), tl.maximum(len2, len3))

    tok_offs = tl.arange(0, TOK_K)
    zeros_u64 = tl.zeros((TOK_K,), dtype=tl.uint64)

    if part_id * TOK_K >= max_len:
        tl.store(PartTokPacked + r0 * ptp_s0 + part_id * ptp_s1 + tok_offs, zeros_u64)
        tl.store(PartTokPacked + r1 * ptp_s0 + part_id * ptp_s1 + tok_offs, zeros_u64)
        tl.store(PartTokPacked + r2 * ptp_s0 + part_id * ptp_s1 + tok_offs, zeros_u64)
        tl.store(PartTokPacked + r3 * ptp_s0 + part_id * ptp_s1 + tok_offs, zeros_u64)
        return

    if SHORT_CTX_BYPASS and max_len <= TOK_K:
        zeros_f32 = tl.zeros((TOK_K,), dtype=tl.float32)
        false_k = tl.zeros((TOK_K,), dtype=tl.int1)
        for qi in tl.static_range(0, 4):
            ri = r0 + qi
            li = tl.minimum(tl.maximum(tl.load(Lengths + ri).to(tl.int64), 0), cap)
            t_in = tok_offs < li
            safe_t = tl.where(t_in, tok_offs, 0)
            lp = safe_t // PAGE_SIZE
            pt_ok = t_in & (lp < pt_width)
            phys = tl.load(Pages + ri * pt_s0 + tl.where(pt_ok, lp, 0) * pt_s1, mask=pt_ok, other=-1).to(tl.int64)
            valid = pt_ok & (phys >= 0) & (phys < num_pages)
            packed = tl.sort(_pack_score_idx(zeros_f32, tok_offs.to(tl.int32), valid, false_k), descending=True)
            tl.store(
                PartTokPacked + ri * ptp_s0 + part_id * ptp_s1 + tok_offs,
                packed,
            )
        return

    # Load all 4 queries into [128, 128] BF16 once!
    gh_offs = tl.arange(0, 4 * H)
    q_row = r0 + (gh_offs // H)
    q_head = gh_offs - (gh_offs // H) * H
    d_offs = tl.arange(0, D)
    q_flat = tl.load(Q + q_row[:, None] * q_s0 + q_head[:, None] * q_s1 + d_offs[None, :]).to(tl.bfloat16)

    h_offs = tl.arange(0, H)
    w0 = tl.load(W + r0 * w_s0 + h_offs * w_s1).to(tl.float32)
    w1 = tl.load(W + r1 * w_s0 + h_offs * w_s1).to(tl.float32)
    w2 = tl.load(W + r2 * w_s0 + h_offs * w_s1).to(tl.float32)
    w3 = tl.load(W + r3 * w_s0 + h_offs * w_s1).to(tl.float32)
    false_64 = tl.zeros((64,), dtype=tl.int1)
    sub_offs = tl.arange(0, 64)

    num_steps = (max_len + TOK_K - 1) // TOK_K
    for step in range(part_id, num_steps, NUM_PARTS):
        base_t = step * TOK_K
        # Score 8x64=512 tokens with ONE cooperative K-tile load per 64 tokens; stage in L2.
        for sub in range(0, 8):
            t0 = base_t + sub * 64
            s0, ok0, s1, ok1, s2, ok2, s3, ok3 = _score_tile_64_q4(
                q_flat, w0, w1, w2, w3, Cache, Pages, r0, r1, r2, r3, len0, len1, len2, len3,
                t0, cache_page_stride, num_pages, pt_s0, pt_s1, pt_width, PAGE_SIZE, D,
            )
            ids = (t0 + sub_offs).to(tl.int32)
            st_off = part_id * ptp_s1 + sub * 64 + sub_offs
            tl.store(MqStage + r0 * ptp_s0 + st_off, _pack_score_idx(s0, ids, ok0, false_64))
            tl.store(MqStage + r1 * ptp_s0 + st_off, _pack_score_idx(s1, ids, ok1, false_64))
            tl.store(MqStage + r2 * ptp_s0 + st_off, _pack_score_idx(s2, ids, ok2, false_64))
            tl.store(MqStage + r3 * ptp_s0 + st_off, _pack_score_idx(s3, ids, ok3, false_64))

        # Ensure all 64-wide global scratch stores across warps complete before 512-wide loads.
        tl.debug_barrier()

        # Sequentially update each query's top-512 (only 1x512 uint64 live in registers at a time).
        for qi in tl.static_range(0, 4):
            ri = r0 + qi
            off = ri * ptp_s0 + part_id * ptp_s1 + tok_offs
            batch = tl.load(MqStage + off)
            if step == part_id:
                merged = tl.sort(batch, descending=True)
            else:
                cur = tl.load(PartTokPacked + off)
                merged = tl.sort(tl.maximum(cur, tl.sort(batch, descending=False)), descending=True)
            tl.store(PartTokPacked + off, merged)

        # Ensure all warps finish reading MqStage before the next step overwrites it.
        tl.debug_barrier()


@triton.jit
def _bf16_index_merge_tok_kernel(
    PartTokPacked,
    Lengths,
    Out,
    ptp_s0,
    ptp_s1,
    out_s0,
    NUM_PARTS: tl.constexpr,
    TOK_K: tl.constexpr,
):
    """Single-launch fused bitonic merge of NUM_PARTS uint64 token top-512 partitions."""
    row = tl.program_id(0).to(tl.int64)
    cache_len = tl.load(Lengths + row).to(tl.int64)
    tok_offs = tl.arange(0, TOK_K)
    row_base = PartTokPacked + row * ptp_s0

    top = tl.load(row_base + tok_offs, eviction_policy="evict_first")
    if cache_len > TOK_K:
        for p in range(1, NUM_PARTS):
            cand = tl.load(row_base + p * ptp_s1 + tok_offs, eviction_policy="evict_first")
            top = tl.sort(tl.maximum(top, tl.sort(cand, descending=False)), descending=True)

    tl.store(Out + row * out_s0 + tok_offs, _unpack_idx_only(top))


@triton.jit
def _bf16_index_score_candidates_v2_kernel(
    Q,
    W,
    Cache,
    Pages,
    Lengths,
    Candidates,
    Counts,
    ClampedCounts,
    Scores,
    q_s0,
    q_s1,
    w_s0,
    w_s1,
    cache_page_stride,
    num_pages,
    pt_s0,
    pt_s1,
    pt_width,
    len_s0,
    cand_s0,
    cand_s1,
    cnt_s0,
    sc_s0,
    max_candidates,
    PAGE_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    EVICT_K: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
):
    """Multi-tile zero-spill candidate scorer: loads Q/W once across TILES_PER_CTA*64 candidates."""
    row = tl.program_id(0).to(tl.int64)
    tile_grp = tl.program_id(1).to(tl.int64)
    grp_t0 = tile_grp * (TILES_PER_CTA * BLOCK_T)
    pad_sent = tl.full((BLOCK_T,), 0xFFFFFFFF, dtype=tl.uint32).to(tl.float32, bitcast=True)

    cnt = tl.load(Counts + row * cnt_s0).to(tl.int64)
    cnt = tl.minimum(tl.maximum(cnt, 0), max_candidates)
    if tile_grp == 0:
        tl.store(ClampedCounts + row, cnt.to(tl.int32))
    if grp_t0 >= cnt:
        for sub in range(0, TILES_PER_CTA):
            cols = grp_t0 + sub * BLOCK_T + tl.arange(0, BLOCK_T)
            tl.store(Scores + row * sc_s0 + cols, pad_sent, mask=cols < max_candidates)
        return

    cache_len = tl.load(Lengths + row * len_s0).to(tl.int64)
    cache_len = tl.minimum(tl.maximum(cache_len, 0), tl.cast(pt_width, tl.int64) * PAGE_SIZE)

    h_offs = tl.arange(0, H)
    d_offs = tl.arange(0, D)
    q = tl.load(Q + row * q_s0 + h_offs[:, None] * q_s1 + d_offs[None, :]).to(tl.bfloat16)
    w = tl.load(W + row * w_s0 + h_offs * w_s1).to(tl.float32)

    for sub in range(0, TILES_PER_CTA):
        t0 = grp_t0 + sub * BLOCK_T
        cols = t0 + tl.arange(0, BLOCK_T)
        col_in = cols < max_candidates
        if t0 >= cnt:
            tl.store(Scores + row * sc_s0 + cols, pad_sent, mask=col_in)
        else:
            col_valid = cols < cnt
            cand = tl.load(
                Candidates + row * cand_s0 + cols * cand_s1, mask=col_valid, other=-1
            ).to(tl.int64)
            c_ok = col_valid & (cand >= 0) & (cand < cache_len)
            safe_c = tl.where(c_ok, cand, 0)
            l_page = safe_c // PAGE_SIZE
            l_tok = safe_c - l_page * PAGE_SIZE
            pt_ok = c_ok & (l_page < pt_width)
            phys_page = tl.load(
                Pages + row * pt_s0 + tl.where(pt_ok, l_page, 0) * pt_s1,
                mask=pt_ok,
                other=-1,
            ).to(tl.int64)
            k_ok = pt_ok & (phys_page >= 0) & (phys_page < num_pages)
            safe_page = tl.where(k_ok, phys_page, 0)
            safe_tok = tl.where(k_ok, l_tok, 0)
            k_ptrs = Cache + (safe_page * cache_page_stride + safe_tok * D)[:, None] + d_offs[None, :]
            if EVICT_K:
                k = tl.load(k_ptrs, mask=k_ok[:, None], other=0.0, eviction_policy="evict_first").to(
                    tl.bfloat16
                )
            else:
                k = tl.load(k_ptrs, mask=k_ok[:, None], other=0.0).to(tl.bfloat16)
            dots = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
            sc = tl.sum(tl.maximum(dots, 0.0, propagate_nan=tl.PropagateNan.ALL) * w[:, None], axis=0)
            sc = tl.where(sc == sc, sc, float("-inf"))
            sc = tl.where(sc == 0.0, 0.0, sc)
            sc = tl.where(k_ok, sc, pad_sent)
            tl.store(Scores + row * sc_s0 + cols, sc, mask=col_in)


@triton.jit
def _bf16_index_finalize_topk512_kernel(
    TopVals,
    TopIds,
    Out,
    tv_s0,
    ti_s0,
    out_s0,
    TOK_K: tl.constexpr,
):
    """Canonicalize 512 top-k pairs into descending score + smallest-ID tie-break with -1 tail.

    Valid scores (including genuine FP32 ``-inf``) satisfy ``v == v``; unused padding
    slots carry ``0xFFFFFFFF`` (negative quiet NaN), which fails ``v == v`` cleanly.
    """
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, TOK_K)
    v = tl.load(TopVals + row * tv_s0 + offs)
    idx = tl.load(TopIds + row * ti_s0 + offs).to(tl.int32)
    valid = (v == v) & (idx >= 0)
    false_k = tl.zeros((TOK_K,), dtype=tl.int1)
    packed = _pack_score_idx(v, idx, valid, false_k)
    sorted_p = tl.sort(packed, descending=True)
    tl.store(Out + row * out_s0 + offs, _unpack_idx_only(sorted_p))


@triton.jit
def _bf16_sort_and_expand_blocks_kernel(
    BlkIds,
    Lengths,
    CandOut,
    CountsOut,
    bi_s0,
    co_s0,
    width_cap,
    MAX_BLOCKS: tl.constexpr,
    ALREADY_SORTED: tl.constexpr,
):
    """Fused ascending int32 sort of 2048 block IDs + 8-token expansion to [rows, 16384]."""
    row = tl.program_id(0).to(tl.int64)
    vis = tl.load(Lengths + row).to(tl.int64)
    vis = tl.minimum(tl.maximum(vis, 0), width_cap)
    total_slots: tl.constexpr = MAX_BLOCKS * 8
    blk_offs = tl.arange(0, MAX_BLOCKS)

    # Fast identity expand when vis <= 16384 (every compressed token fits in candidate set).
    if vis <= total_slots:
        for k in tl.static_range(0, 8):
            s = k * MAX_BLOCKS + blk_offs
            valid = s < vis
            tl.store(CandOut + row * co_s0 + s, tl.where(valid, s.to(tl.int32), -1))
        tl.store(CountsOut + row, vis.to(tl.int32))
        return

    raw_blk = tl.load(BlkIds + row * bi_s0 + blk_offs, eviction_policy="evict_first").to(tl.int32)
    clean_blk = tl.where(raw_blk >= 0, raw_blk, 2147483647)
    sorted_blk = clean_blk if ALREADY_SORTED else tl.sort(clean_blk, descending=False)
    sorted_blk_i64 = sorted_blk.to(tl.int64)

    valid_sum = 0
    for lane in tl.static_range(0, 8):
        tok = sorted_blk_i64 * 8 + lane
        valid = (sorted_blk_i64 >= 0) & (sorted_blk_i64 < 2147483647) & (tok < vis)
        tl.store(CandOut + row * co_s0 + blk_offs * 8 + lane, tl.where(valid, tok.to(tl.int32), -1))
        valid_sum += tl.sum(valid.to(tl.int32), axis=0)
    tl.store(CountsOut + row, valid_sum)


@triton.jit
def _bf16_expand_sorted_blocks_kernel(
    SortedBlocks,
    Lengths,
    CandOut,
    CountsOut,
    sb_s0,
    co_s0,
    width_cap,
    MAX_BLOCKS: tl.constexpr,
    BLOCK_THREADS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    vis = tl.load(Lengths + row).to(tl.int64)
    vis = tl.minimum(tl.maximum(vis, 0), width_cap)
    total_slots: tl.constexpr = MAX_BLOCKS * 8
    iters: tl.constexpr = total_slots // BLOCK_THREADS
    base_offs = tl.arange(0, BLOCK_THREADS)

    # Fast identity expand when vis <= 16384 (every compressed token fits in candidate set).
    if vis <= total_slots:
        for k in tl.static_range(0, iters):
            s = k * BLOCK_THREADS + base_offs
            valid = s < vis
            tl.store(CandOut + row * co_s0 + s, tl.where(valid, s.to(tl.int32), -1))
        tl.store(CountsOut + row, vis.to(tl.int32))
        return

    valid_sum = 0
    for k in tl.static_range(0, iters):
        s = k * BLOCK_THREADS + base_offs
        blk = tl.load(SortedBlocks + row * sb_s0 + (s >> 3), eviction_policy="evict_first").to(tl.int64)
        tok = blk * 8 + (s & 7)
        valid = (blk >= 0) & (blk < 2147483647) & (tok < vis)
        val = tl.where(valid, tok.to(tl.int32), -1)
        tl.store(CandOut + row * co_s0 + s, val)
        valid_sum += tl.sum(valid.to(tl.int32), axis=0)
    tl.store(CountsOut + row, valid_sum)


class PreparedBF16Indexer:
    """Drop-in SM120-optimized all-BF16 replacement for PreparedMXFP4Indexer.

    Notes on exactness contract:
      - All scoring uses full 32-bit IEEE FP32 accumulation (zero BF16 score truncation,
        zero fastmath).
      - ``short_ctx_bypass=True`` skips scoring when ``cache_len <= 512`` because all valid
        compressed tokens fit in ``topk=512`` (exact token set; pass ``short_ctx_bypass=False``
        if strict score-sorted order is required for ``<= 512`` tokens).
      - Hierarchical candidates produced by L20 are strictly ascending by token ID; for
        external candidate inputs, top-k ties break deterministically by column position
        (matching ``bf16_dsa_indexer_reference``) and winners are finalized by
        ``(score DESC, token_id ASC)``.
    """

    is_bf16_indexer = True

    def __init__(
        self,
        query,
        weights,
        cache,
        pages,
        lengths,
        active,
        output,
        *,
        page_size,
        session,
        name,
        workspace,
        candidates=None,
        counts=None,
        candidates_out=None,
        counts_out=None,
        request_ids=None,
        query_start_loc=None,
        token_pages=None,
        buffers=None,
        mode="decode",
        short_ctx_bypass: bool = True,
    ):
        del workspace, buffers
        if query.ndim != 3 or query.shape[1] != BF16_INDEX_NUM_HEADS or query.shape[2] != BF16_INDEX_HEAD_DIM:
            raise ValueError(
                f"BF16 indexer query must be [rows, {BF16_INDEX_NUM_HEADS}, {BF16_INDEX_HEAD_DIM}], "
                f"got {tuple(query.shape)}"
            )
        if weights.ndim != 2 or tuple(weights.shape) != (int(query.shape[0]), BF16_INDEX_NUM_HEADS):
            raise ValueError(
                f"BF16 indexer weights must be [{int(query.shape[0])}, {BF16_INDEX_NUM_HEADS}], "
                f"got {tuple(weights.shape)}"
            )
        if candidates is not None and candidates_out is not None:
            raise ValueError("BF16 indexer cannot both consume and produce hierarchical candidates")
        _view_bf16_index_cache(cache, page_size=page_size)

        self.plan = None
        self._cute_plan = None
        self._cute_query = None
        self._tok_merge_len = None
        self.cute_variant = None
        self.cute_num_parts = 0
        self.mode = mode
        self.short_ctx_bypass = bool(short_ctx_bypass)
        self.has_request_ids = request_ids is not None
        self.request_ids = request_ids
        self.query_start_loc = query_start_loc
        self.page_size = int(page_size)
        self.topk = int(output.shape[1])
        if query.device.type == "cuda" and self.topk != BF16_INDEX_TOPK:
            raise ValueError(
                f"CUDA PreparedBF16Indexer requires topk={BF16_INDEX_TOPK}, got {self.topk}"
            )
        self.produce_candidates = candidates_out is not None
        self.consume_candidates = candidates is not None
        expected_cand_width = BF16_INDEX_CANDIDATE_BLOCKS * BF16_INDEX_BLOCK_SIZE
        if self.produce_candidates and (
            candidates_out.ndim != 2 or int(candidates_out.shape[1]) != expected_cand_width
        ):
            raise ValueError(
                f"BF16 hierarchical indexer requires candidates_out shape [rows, {expected_cand_width}], "
                f"got {tuple(candidates_out.shape)}"
            )
        self.candidate_topk_blocks = BF16_INDEX_CANDIDATE_BLOCKS if self.produce_candidates else 0
        rows = int(query.shape[0])
        self._prepared_rows = rows
        self.uses_multiquery = bool(
            mode == "decode"
            and not self.produce_candidates
            and not self.consume_candidates
            and rows >= 4
            and rows % 4 == 0
            and self.page_size >= 64
            and self.page_size % 64 == 0
        )
        # SM-count-aware partition schedule (fallback Triton path):
        if self.uses_multiquery:
            self.num_parts = 16 if rows <= 16 else 8
        elif rows <= 4:
            self.num_parts = 32
        elif rows <= 16:
            self.num_parts = 16
        elif rows <= 64:
            self.num_parts = 8
        else:
            self.num_parts = 4

        # SM120 CuTeDSL fused indexer preparation (exact 32-bit IEEE FP32, zero register spills).
        cache_bf16_decl = _view_bf16_index_cache(cache, page_size=self.page_size)
        if (
            query.device.type == "cuda"
            and query.dtype == torch.bfloat16
            and weights.dtype in (torch.bfloat16, torch.float32)
            and self.topk == BF16_INDEX_TOPK
            and _ptr_aligned(query, 16)
            and _ptr_aligned(weights, 4 if weights.dtype == torch.float32 else 2)
            and _ptr_aligned(cache_bf16_decl, 16)
            and _ptr_aligned(pages, 4)
        ):
            from hyperflare_recipes.components._bf16_indexer_cute import (
                BF16CuteIndexerQuery,
                create_bf16_cute_plan,
                select_bf16_cute_schedule,
                supports_sm120_bf16_cute_indexer,
            )

            if supports_sm120_bf16_cute_indexer(query.device):
                variant, cute_parts = select_bf16_cute_schedule(
                    rows=rows,
                    pt_width=int(pages.shape[1]),
                    page_size=self.page_size,
                    produce_candidates=self.produce_candidates,
                    consume_candidates=self.consume_candidates,
                )
                self._cute_query = BF16CuteIndexerQuery(
                    variant=variant,
                    num_parts=cute_parts,
                    page_size=self.page_size,
                    w_is_f32=(weights.dtype == torch.float32),
                    short_ctx_bypass=self.short_ctx_bypass,
                    topk=self.topk,
                )
                self.cute_variant = variant
                self.cute_num_parts = cute_parts
                self._cute_plan = create_bf16_cute_plan(
                    self._cute_query,
                    device=query.device,
                    session=session,
                    name=f"{name}.cute",
                )
                self.plan = self._cute_plan
                if cute_parts > 1 and rows > 0 and is_concrete_tensor(query):
                    self._tok_merge_len = persistent_copy(
                        torch.full((rows,), cute_parts * self.topk, dtype=torch.int32, device=query.device)
                    )
                    record_numeric_tensor(self._tok_merge_len)

        self.query, self.cache, self.output = query, cache, output
        self.token_pages = token_pages
        self.arguments = dict(
            query_weights=weights,
            index_k_cache=cache,
            page_table=pages,
            cache_lengths=lengths,
            active_width=active,
            output_indices=output,
            candidate_indices=candidates,
            candidate_lengths=counts,
            candidate_output=candidates_out,
            candidate_output_lengths=counts_out,
        )

    def write_keys(self, keys, slots):
        if keys.ndim != 2 or int(keys.shape[1]) != BF16_INDEX_HEAD_DIM:
            raise ValueError(
                f"BF16 indexer write_keys expects keys [N, {BF16_INDEX_HEAD_DIM}], got {tuple(keys.shape)}"
            )
        if slots.ndim != 1 or int(slots.shape[0]) != int(keys.shape[0]):
            raise ValueError(
                f"BF16 indexer write_keys expects slots [{keys.shape[0]}], got {tuple(slots.shape)}"
            )
        if keys.dtype != torch.bfloat16:
            raise ValueError(f"BF16 indexer write_keys expects bfloat16 keys, got {keys.dtype}")
        if slots.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"BF16 indexer write_keys expects int32/int64 slots, got {slots.dtype}")
        if int(keys.shape[0]) == 0:
            return
        if self.cache.device.type != "cuda":
            bf16_dsa_write_keys_reference(keys, self.cache, slots, page_size=self.page_size)
            return
        device, _ = same_operand_device(self.cache, keys, slots, op_name="BF16 indexer write_keys")
        cache_bf16 = _view_bf16_index_cache(self.cache, page_size=self.page_size)
        cache_ptr = concrete_data_ptr(cache_bf16)
        if cache_ptr is not None and (cache_ptr % 2) != 0:
            raise ValueError(
                f"BF16 indexer write_keys requires 2-byte aligned cache pointer, got ptr={cache_ptr:#x}"
            )
        with cuda_device_context(device, tensor=cache_bf16):
            torch.library.wrap_triton(_bf16_index_write_keys_kernel)[(keys.shape[0],)](
                keys,
                slots,
                cache_bf16,
                keys.stride(0),
                keys.stride(1),
                slots.stride(0),
                cache_bf16.stride(0),
                cache_bf16.shape[0],
                PAGE_SIZE=self.page_size,
                D=BF16_INDEX_HEAD_DIM,
                num_warps=2,
            )

    def functional(self, *, session):
        self.layouts = {
            key: None if value is None else (tuple(value.shape), tuple(value.stride()), value.dtype)
            for key, value in self.arguments.items()
            if key in ("output_indices", "candidate_output", "candidate_output_lengths")
        }
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.query = self.output = self.arguments = self.token_pages = self.request_ids = self.query_start_loc = None

    def _can_use_cute(
        self,
        query: torch.Tensor,
        weights: torch.Tensor,
        cache_bf16: torch.Tensor,
        pages: torch.Tensor,
        lengths: torch.Tensor,
        output: torch.Tensor,
        candidates: torch.Tensor | None,
        counts: torch.Tensor | None,
        candidates_out: torch.Tensor | None,
        counts_out: torch.Tensor | None,
    ) -> bool:
        cq = getattr(self, "_cute_query", None)
        if cq is None:
            return False
        rows = int(query.shape[0])
        if rows <= 0:
            return False
        plan = getattr(self, "_cute_plan", None)
        if plan is not None and plan._device != query.device:
            return False
        w_align = 4 if cq.w_is_f32 else 2
        if (
            query.dtype != torch.bfloat16
            or query.stride(2) != 1
            or not _ptr_aligned(query, 16)
            or (query.stride(0) * 2) % 4 != 0
            or (query.stride(1) * 2) % 4 != 0
            or weights.dtype not in (torch.bfloat16, torch.float32)
            or (weights.dtype == torch.float32) != cq.w_is_f32
            or not _ptr_aligned(weights, w_align)
            or not _ptr_aligned(cache_bf16, 16)
            or (cache_bf16.stride(0) * 2) % 16 != 0
            or pages.ndim != 2
            or int(pages.shape[0]) != rows
            or pages.dtype != torch.int32
            or not _ptr_aligned(pages, 4)
            or lengths.ndim != 1
            or int(lengths.shape[0]) != rows
            or not lengths.is_contiguous()
            or lengths.dtype != torch.int32
            or output.ndim != 2
            or tuple(output.shape) != (rows, self.topk)
            or output.dtype != torch.int32
            or output.stride(1) != 1
            or self.topk != BF16_INDEX_TOPK
        ):
            return False
        if candidates is not None:
            return (
                cq.variant == "consume"
                and candidates.ndim == 2
                and int(candidates.shape[0]) == rows
                and candidates.dtype == torch.int32
                and counts is not None
                and counts.ndim == 1
                and int(counts.shape[0]) == rows
                and counts.dtype == torch.int32
            )
        if candidates_out is not None:
            expected_cand_width = BF16_INDEX_CANDIDATE_BLOCKS * BF16_INDEX_BLOCK_SIZE
            if (
                candidates_out.ndim != 2
                or tuple(candidates_out.shape) != (rows, expected_cand_width)
                or candidates_out.dtype != torch.int32
                or candidates_out.stride(1) != 1
                or counts_out is None
                or counts_out.ndim != 1
                or int(counts_out.shape[0]) != rows
                or counts_out.dtype != torch.int32
                or not counts_out.is_contiguous()
            ):
                return False
            if cq.variant == "q4_flat_blk":
                max_blocks = (int(pages.shape[1]) * self.page_size + 7) // 8
                return rows >= 4 and rows % 4 == 0 and rows * max_blocks <= 4_194_304
            if cq.variant == "q2_blk":
                return rows >= 2 and rows % 2 == 0
            return cq.variant == "q1_blk"
        if cq.variant == "q4_tok":
            return rows >= 4 and rows % 4 == 0
        return cq.variant == "q1_tok"

    def _run_cuda_cute(
        self,
        query: torch.Tensor,
        weights: torch.Tensor,
        cache_bf16: torch.Tensor,
        pages: torch.Tensor,
        lengths: torch.Tensor,
        output: torch.Tensor,
        *,
        candidates: torch.Tensor | None,
        counts: torch.Tensor | None,
        candidates_out: torch.Tensor | None,
        counts_out: torch.Tensor | None,
    ) -> None:
        from hyperflare_recipes.components._bf16_indexer_cute import (
            op_row_topk_direct,
            op_row_topk_gather,
            op_scan_q4,
            op_scan_q21,
        )

        cq = self._cute_query
        # Pass unbacked SymInt handle directly without int(...) for fullgraph export!
        handle = -1 if self._cute_plan is None else self._cute_plan.handle
        rows = int(query.shape[0])
        device = query.device
        pt_width = int(pages.shape[1])
        width_cap = pt_width * self.page_size

        if candidates is not None:
            max_candidates = int(candidates.shape[1])
            if max_candidates == 0:
                output.fill_(-1)
                return
            cand_contig = candidates if candidates.is_contiguous() else candidates.contiguous()
            scores = torch.empty((rows, max_candidates), dtype=torch.float32, device=device)
            clamped_counts = torch.empty((rows,), dtype=torch.int32, device=device)
            block_t = 64
            tiles_per_cta = 4 if rows <= 32 else 16
            grid = (rows, triton.cdiv(max_candidates, block_t * tiles_per_cta))
            torch.library.wrap_triton(_bf16_index_score_candidates_v2_kernel)[grid](
                query,
                weights,
                cache_bf16,
                pages,
                lengths,
                cand_contig,
                counts,
                clamped_counts,
                scores,
                query.stride(0),
                query.stride(1),
                weights.stride(0),
                weights.stride(1),
                cache_bf16.stride(0),
                cache_bf16.shape[0],
                pages.stride(0),
                pages.stride(1),
                pt_width,
                lengths.stride(0),
                cand_contig.stride(0),
                cand_contig.stride(1),
                counts.stride(0),
                scores.stride(0),
                max_candidates,
                PAGE_SIZE=self.page_size,
                BLOCK_T=block_t,
                TILES_PER_CTA=tiles_per_cta,
                EVICT_K=(self.mode != "prefill"),
                H=BF16_INDEX_NUM_HEADS,
                D=BF16_INDEX_HEAD_DIM,
                num_warps=4,
                num_stages=2,
            )
            top_v = torch.empty((rows, self.topk), dtype=torch.float32, device=device)
            top_i = torch.empty((rows, self.topk), dtype=torch.int32, device=device)
            op_row_topk_gather(
                scores,
                clamped_counts,
                cand_contig,
                top_v,
                top_i,
                handle,
                "tok_topk",
                cq.variant,
                cq.num_parts,
                cq.page_size,
                cq.w_is_f32,
                cq.short_ctx_bypass,
                cq.topk,
                self.topk,
            )
            torch.library.wrap_triton(_bf16_index_finalize_topk512_kernel)[(rows,)](
                top_v,
                top_i,
                output,
                top_v.stride(0),
                top_i.stride(0),
                output.stride(0),
                TOK_K=self.topk,
                num_warps=4,
            )
            return

        num_parts = cq.num_parts
        pv = torch.empty((rows, num_parts, BF16_INDEX_TOPK), dtype=torch.float32, device=device)
        pi = torch.empty((rows, num_parts, BF16_INDEX_TOPK), dtype=torch.int32, device=device)

        def _get_tok_merge_len():
            cached = getattr(self, "_tok_merge_len", None)
            if cached is not None and int(cached.shape[0]) == rows and cached.device == device:
                return cached
            return torch.full((rows,), num_parts * BF16_INDEX_TOPK, dtype=torch.int32, device=device)

        if cq.variant in ("q4_tok", "q4_flat_blk"):
            write_flat_blk = cq.variant == "q4_flat_blk"
            if write_flat_blk:
                max_blocks = max(1, (width_cap + 7) // 8)
                blk_sc = torch.empty((rows, max_blocks), dtype=torch.float32, device=device)
                blk_len = torch.empty((rows,), dtype=torch.int32, device=device)
            else:
                blk_sc = torch.empty((1,), dtype=torch.float32, device=device)
                blk_len = torch.empty((1,), dtype=torch.int32, device=device)
            op_scan_q4(
                query,
                weights,
                cache_bf16,
                pages,
                lengths,
                pv,
                pi,
                blk_sc,
                blk_len,
                handle,
                cq.variant,
                num_parts,
                cq.page_size,
                cq.w_is_f32,
                cq.short_ctx_bypass,
                cq.topk,
            )
            if num_parts == 1:
                top_v = pv.view(rows, BF16_INDEX_TOPK)
                top_i = pi.view(rows, BF16_INDEX_TOPK)
            else:
                top_v = torch.empty((rows, BF16_INDEX_TOPK), dtype=torch.float32, device=device)
                top_i = torch.empty((rows, BF16_INDEX_TOPK), dtype=torch.int32, device=device)
                op_row_topk_gather(
                    pv.view(rows, num_parts * BF16_INDEX_TOPK),
                    _get_tok_merge_len(),
                    pi.view(rows, num_parts * BF16_INDEX_TOPK),
                    top_v,
                    top_i,
                    handle,
                    "tok_topk",
                    cq.variant,
                    num_parts,
                    cq.page_size,
                    cq.w_is_f32,
                    cq.short_ctx_bypass,
                    cq.topk,
                    BF16_INDEX_TOPK,
                )
            torch.library.wrap_triton(_bf16_index_finalize_topk512_kernel)[(rows,)](
                top_v,
                top_i,
                output,
                top_v.stride(0),
                top_i.stride(0),
                output.stride(0),
                TOK_K=BF16_INDEX_TOPK,
                num_warps=4,
            )
            if write_flat_blk:
                blk_i = torch.empty(
                    (rows, BF16_INDEX_CANDIDATE_BLOCKS), dtype=torch.int32, device=device
                )
                if width_cap > BF16_INDEX_CANDIDATE_BLOCKS * BF16_INDEX_BLOCK_SIZE:
                    blk_v = torch.empty(
                        (rows, BF16_INDEX_CANDIDATE_BLOCKS), dtype=torch.float32, device=device
                    )
                    op_row_topk_direct(
                        blk_sc,
                        blk_len,
                        blk_v,
                        blk_i,
                        handle,
                        "blk_topk",
                        cq.variant,
                        num_parts,
                        cq.page_size,
                        cq.w_is_f32,
                        cq.short_ctx_bypass,
                        cq.topk,
                        BF16_INDEX_CANDIDATE_BLOCKS,
                    )
                torch.library.wrap_triton(_bf16_sort_and_expand_blocks_kernel)[(rows,)](
                    blk_i,
                    lengths,
                    candidates_out,
                    counts_out,
                    blk_i.stride(0),
                    candidates_out.stride(0),
                    width_cap,
                    MAX_BLOCKS=BF16_INDEX_CANDIDATE_BLOCKS,
                    ALREADY_SORTED=False,
                    num_warps=8,
                )
            return

        # q2_blk, q1_tok, q1_blk
        produce = cq.variant in ("q2_blk", "q1_blk")
        if produce:
            pbv = torch.empty(
                (rows, num_parts, BF16_INDEX_CANDIDATE_BLOCKS), dtype=torch.float32, device=device
            )
            pbi = torch.empty(
                (rows, num_parts, BF16_INDEX_CANDIDATE_BLOCKS), dtype=torch.int32, device=device
            )
            blk_mlen = torch.empty((rows,), dtype=torch.int32, device=device)
        else:
            pbv = torch.empty((1,), dtype=torch.float32, device=device)
            pbi = torch.empty((1,), dtype=torch.int32, device=device)
            blk_mlen = torch.empty((1,), dtype=torch.int32, device=device)
        op_scan_q21(
            query,
            weights,
            cache_bf16,
            pages,
            lengths,
            pv,
            pi,
            pbv,
            pbi,
            blk_mlen,
            handle,
            cq.variant,
            num_parts,
            cq.page_size,
            cq.w_is_f32,
            cq.short_ctx_bypass,
            cq.topk,
        )
        if num_parts == 1:
            top_v = pv.view(rows, BF16_INDEX_TOPK)
            top_i = pi.view(rows, BF16_INDEX_TOPK)
        else:
            top_v = torch.empty((rows, BF16_INDEX_TOPK), dtype=torch.float32, device=device)
            top_i = torch.empty((rows, BF16_INDEX_TOPK), dtype=torch.int32, device=device)
            op_row_topk_gather(
                pv.view(rows, num_parts * BF16_INDEX_TOPK),
                _get_tok_merge_len(),
                pi.view(rows, num_parts * BF16_INDEX_TOPK),
                top_v,
                top_i,
                handle,
                "tok_topk",
                cq.variant,
                num_parts,
                cq.page_size,
                cq.w_is_f32,
                cq.short_ctx_bypass,
                cq.topk,
                BF16_INDEX_TOPK,
            )
        torch.library.wrap_triton(_bf16_index_finalize_topk512_kernel)[(rows,)](
            top_v,
            top_i,
            output,
            top_v.stride(0),
            top_i.stride(0),
            output.stride(0),
            TOK_K=BF16_INDEX_TOPK,
            num_warps=4,
        )
        if produce:
            if num_parts == 1:
                blk_i = pbi.view(rows, BF16_INDEX_CANDIDATE_BLOCKS)
                already_sorted = True
            else:
                blk_i = torch.empty(
                    (rows, BF16_INDEX_CANDIDATE_BLOCKS), dtype=torch.int32, device=device
                )
                if width_cap > BF16_INDEX_CANDIDATE_BLOCKS * BF16_INDEX_BLOCK_SIZE:
                    blk_v = torch.empty(
                        (rows, BF16_INDEX_CANDIDATE_BLOCKS), dtype=torch.float32, device=device
                    )
                    op_row_topk_gather(
                        pbv.view(rows, num_parts * BF16_INDEX_CANDIDATE_BLOCKS),
                        blk_mlen,
                        pbi.view(rows, num_parts * BF16_INDEX_CANDIDATE_BLOCKS),
                        blk_v,
                        blk_i,
                        handle,
                        "blk_topk",
                        cq.variant,
                        num_parts,
                        cq.page_size,
                        cq.w_is_f32,
                        cq.short_ctx_bypass,
                        cq.topk,
                        BF16_INDEX_CANDIDATE_BLOCKS,
                    )
                already_sorted = False
            torch.library.wrap_triton(_bf16_sort_and_expand_blocks_kernel)[(rows,)](
                blk_i,
                lengths,
                candidates_out,
                counts_out,
                blk_i.stride(0),
                candidates_out.stride(0),
                width_cap,
                MAX_BLOCKS=BF16_INDEX_CANDIDATE_BLOCKS,
                ALREADY_SORTED=already_sorted,
                num_warps=8,
            )

    def _run_cuda(
        self,
        query: torch.Tensor,
        weights: torch.Tensor,
        pages: torch.Tensor,
        lengths: torch.Tensor,
        output: torch.Tensor,
        *,
        candidates: torch.Tensor | None,
        counts: torch.Tensor | None,
        candidates_out: torch.Tensor | None,
        counts_out: torch.Tensor | None,
    ) -> None:
        if query.ndim != 3 or int(query.shape[1]) != BF16_INDEX_NUM_HEADS or int(query.shape[2]) != BF16_INDEX_HEAD_DIM:
            raise ValueError(
                f"BF16 indexer query must be [rows, {BF16_INDEX_NUM_HEADS}, {BF16_INDEX_HEAD_DIM}], "
                f"got {tuple(query.shape)}"
            )
        rows = int(query.shape[0])
        if weights.ndim != 2 or tuple(weights.shape) != (rows, BF16_INDEX_NUM_HEADS):
            raise ValueError(
                f"BF16 indexer weights must be [{rows}, {BF16_INDEX_NUM_HEADS}], got {tuple(weights.shape)}"
            )
        if query.dtype != torch.bfloat16:
            raise ValueError(f"CUDA PreparedBF16Indexer requires bfloat16 query, got {query.dtype}")
        if weights.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"CUDA PreparedBF16Indexer requires bf16/fp32 weights, got {weights.dtype}")
        if rows == 0:
            return
        if self.topk != BF16_INDEX_TOPK:
            raise ValueError(
                f"CUDA PreparedBF16Indexer requires topk={BF16_INDEX_TOPK}, got {self.topk}"
            )
        device = query.device
        for t in (weights, self.cache, pages, lengths, output, candidates, counts, candidates_out, counts_out):
            if t is not None and t.device != device:
                raise ValueError(
                    f"CUDA PreparedBF16Indexer requires all tensors on {device}, got {t.device}"
                )
        if pages.ndim != 2 or int(pages.shape[0]) != rows:
            raise ValueError(
                f"BF16 indexer pages must have shape [{rows}, pt_width], got {tuple(pages.shape)}"
            )
        if lengths.ndim != 1 or int(lengths.shape[0]) != rows:
            raise ValueError(
                f"BF16 indexer lengths must have shape [{rows}], got {tuple(lengths.shape)}"
            )
        if output.ndim != 2 or tuple(output.shape) != (rows, self.topk) or output.dtype != torch.int32 or output.stride(1) != 1:
            raise ValueError(
                f"BF16 indexer output must be int32 [{rows}, {self.topk}] with inner stride 1, "
                f"got {tuple(output.shape)} {output.dtype} stride={output.stride()}"
            )
        if candidates is not None and candidates_out is not None:
            raise ValueError("BF16 indexer cannot both consume and produce hierarchical candidates")

        if candidates_out is not None:
            expected_cand_width = BF16_INDEX_CANDIDATE_BLOCKS * BF16_INDEX_BLOCK_SIZE
            if (
                candidates_out.ndim != 2
                or tuple(candidates_out.shape) != (rows, expected_cand_width)
                or candidates_out.dtype != torch.int32
                or candidates_out.stride(1) != 1
                or counts_out is None
                or counts_out.ndim != 1
                or int(counts_out.shape[0]) != rows
                or counts_out.dtype != torch.int32
                or not counts_out.is_contiguous()
            ):
                raise ValueError(
                    f"BF16 indexer candidates_out/counts_out must be int32 [{rows}, {expected_cand_width}] "
                    f"(stride1=1) and contiguous [{rows}]"
                )

        lengths_c = lengths if lengths.is_contiguous() else lengths.contiguous()
        counts_c = counts
        if candidates is not None:
            if candidates.ndim != 2 or int(candidates.shape[0]) != rows:
                raise ValueError(
                    f"BF16 indexer candidates must have shape [{rows}, K], got {tuple(candidates.shape)}"
                )
            if counts is None or counts.ndim != 1 or int(counts.shape[0]) != rows:
                raise ValueError(f"BF16 indexer counts must have shape [{rows}]")
            if int(candidates.shape[1]) == 0:
                output.fill_(-1)
                return
            counts_c = counts if counts.is_contiguous() else counts.contiguous()

        cache_bf16 = _view_bf16_index_cache(self.cache, page_size=self.page_size)
        pt_width = int(pages.shape[1])

        with cuda_device_context(device, tensor=query):
            if self._can_use_cute(
                query, weights, cache_bf16, pages, lengths_c, output,
                candidates, counts_c, candidates_out, counts_out,
            ):
                self._run_cuda_cute(
                    query,
                    weights,
                    cache_bf16,
                    pages,
                    lengths_c,
                    output,
                    candidates=candidates,
                    counts=counts_c,
                    candidates_out=candidates_out,
                    counts_out=counts_out,
                )
                return

            self._run_cuda_triton_fallback(
                query,
                weights,
                cache_bf16,
                pages,
                lengths_c,
                output,
                pt_width=pt_width,
                candidates=candidates,
                counts=counts_c,
                candidates_out=candidates_out,
                counts_out=counts_out,
            )

    def _run_cuda_triton_fallback(
        self,
        query: torch.Tensor,
        weights: torch.Tensor,
        cache_bf16: torch.Tensor,
        pages: torch.Tensor,
        lengths_c: torch.Tensor,
        output: torch.Tensor,
        *,
        pt_width: int,
        candidates: torch.Tensor | None,
        counts: torch.Tensor | None,
        candidates_out: torch.Tensor | None,
        counts_out: torch.Tensor | None,
    ) -> None:
        rows = int(query.shape[0])
        device = query.device
        counts_c = counts
        q_fb = query if query.stride(2) == 1 else query.contiguous()

        if candidates is not None:
            max_candidates = int(candidates.shape[1])
            scores = torch.empty((rows, max_candidates), dtype=torch.float32, device=device)
            block_t = 64
            grid = (rows, triton.cdiv(max_candidates, block_t))
            torch.library.wrap_triton(_bf16_index_score_candidates_kernel)[grid](
                q_fb,
                weights,
                cache_bf16,
                pages,
                lengths_c,
                candidates,
                counts_c,
                scores,
                q_fb.stride(0),
                q_fb.stride(1),
                weights.stride(0),
                weights.stride(1),
                cache_bf16.stride(0),
                cache_bf16.shape[0],
                pages.stride(0),
                pages.stride(1),
                pt_width,
                candidates.stride(0),
                candidates.stride(1),
                scores.stride(0),
                max_candidates,
                PAGE_SIZE=self.page_size,
                BLOCK_T=block_t,
                H=BF16_INDEX_NUM_HEADS,
                D=BF16_INDEX_HEAD_DIM,
                num_warps=4,
                num_stages=1,
            )
            torch.library.wrap_triton(_bf16_index_cand_topk_kernel)[(rows,)](
                scores,
                candidates,
                counts_c,
                output,
                scores.stride(0),
                candidates.stride(0),
                candidates.stride(1),
                output.stride(0),
                max_candidates,
                TOK_K=self.topk,
                num_warps=4,
            )
            return

        num_parts = self.num_parts
        part_tok_packed = torch.empty((rows, num_parts, BF16_INDEX_TOPK), dtype=torch.uint64, device=device)
        produce = candidates_out is not None

        if self.uses_multiquery and not produce and rows % 4 == 0:
            mq_stage = torch.empty_like(part_tok_packed)
            torch.library.wrap_triton(_bf16_index_multiquery_scan_kernel)[(rows // 4, num_parts)](
                q_fb,
                weights,
                cache_bf16,
                pages,
                lengths_c,
                part_tok_packed,
                mq_stage,
                q_fb.stride(0),
                q_fb.stride(1),
                weights.stride(0),
                weights.stride(1),
                cache_bf16.stride(0),
                cache_bf16.shape[0],
                pages.stride(0),
                pages.stride(1),
                pt_width,
                part_tok_packed.stride(0),
                part_tok_packed.stride(1),
                NUM_PARTS=num_parts,
                PAGE_SIZE=self.page_size,
                SHORT_CTX_BYPASS=self.short_ctx_bypass,
                TOK_K=BF16_INDEX_TOPK,
                H=BF16_INDEX_NUM_HEADS,
                D=BF16_INDEX_HEAD_DIM,
                num_warps=4,
                num_stages=1,
            )
        else:
            if produce:
                part_blk_scores = torch.empty(
                    (rows, num_parts, BF16_INDEX_CANDIDATE_BLOCKS), dtype=torch.float32, device=device
                )
                part_blk_ids = torch.empty(
                    (rows, num_parts, BF16_INDEX_CANDIDATE_BLOCKS), dtype=torch.int32, device=device
                )
                blk_stage = torch.empty(
                    (rows, num_parts, BF16_INDEX_CANDIDATE_BLOCKS), dtype=torch.uint64, device=device
                )
                blk_top = torch.empty(
                    (rows, num_parts, BF16_INDEX_CANDIDATE_BLOCKS), dtype=torch.uint64, device=device
                )
                pbs_s0, pbs_s1 = part_blk_scores.stride(0), part_blk_scores.stride(1)
                st_s0, st_s1 = blk_stage.stride(0), blk_stage.stride(1)
            else:
                part_blk_scores = torch.empty((1,), dtype=torch.float32, device=device)
                part_blk_ids = torch.empty((1,), dtype=torch.int32, device=device)
                blk_stage = torch.empty((1,), dtype=torch.uint64, device=device)
                blk_top = torch.empty((1,), dtype=torch.uint64, device=device)
                pbs_s0 = pbs_s1 = 0
                st_s0 = st_s1 = 0

            torch.library.wrap_triton(_bf16_index_partition_scan_kernel)[(rows, num_parts)](
                q_fb,
                weights,
                cache_bf16,
                pages,
                lengths_c,
                part_tok_packed,
                part_blk_scores,
                part_blk_ids,
                blk_stage,
                blk_top,
                q_fb.stride(0),
                q_fb.stride(1),
                weights.stride(0),
                weights.stride(1),
                cache_bf16.stride(0),
                cache_bf16.shape[0],
                pages.stride(0),
                pages.stride(1),
                pt_width,
                part_tok_packed.stride(0),
                part_tok_packed.stride(1),
                pbs_s0,
                pbs_s1,
                st_s0,
                st_s1,
                NUM_PARTS=num_parts,
                PAGE_SIZE=self.page_size,
                PRODUCE_BLOCKS=produce,
                SHORT_CTX_BYPASS=self.short_ctx_bypass,
                TOK_K=BF16_INDEX_TOPK,
                BLK_K=BF16_INDEX_CANDIDATE_BLOCKS,
                H=BF16_INDEX_NUM_HEADS,
                D=BF16_INDEX_HEAD_DIM,
                num_warps=4,
                num_stages=1,
            )

        # Single-launch fused uint64 bitonic token merge (replaces torch.topk + gather + where).
        torch.library.wrap_triton(_bf16_index_merge_tok_kernel)[(rows,)](
            part_tok_packed,
            lengths_c,
            output,
            part_tok_packed.stride(0),
            part_tok_packed.stride(1),
            output.stride(0),
            NUM_PARTS=num_parts,
            TOK_K=self.topk,
            num_warps=4,
        )

        if produce:
            flat_blk_scores = part_blk_scores.view(rows, num_parts * BF16_INDEX_CANDIDATE_BLOCKS)
            flat_blk_ids = part_blk_ids.view(rows, num_parts * BF16_INDEX_CANDIDATE_BLOCKS)
            valid_b = (~torch.isnan(flat_blk_scores)) & (flat_blk_ids >= 0)
            id_order = torch.argsort(flat_blk_ids, dim=-1, stable=True)
            sc_by_id = torch.gather(flat_blk_scores, 1, id_order)
            id_by_id = torch.gather(flat_blk_ids, 1, id_order)
            val_by_id = torch.gather(valid_b, 1, id_order)
            sc_clean = torch.where(val_by_id, sc_by_id, torch.zeros_like(sc_by_id)) + 0.0
            bits_i32 = sc_clean.view(torch.int32)
            bits_u64 = bits_i32.to(torch.int64) & 0xFFFFFFFF
            is_neg = bits_i32 < 0
            key_u64 = torch.where(is_neg, (~bits_u64) & 0xFFFFFFFF, bits_u64 | 0x80000000)
            key_i64 = torch.where(val_by_id, key_u64 + 1, torch.zeros_like(key_u64))
            _, sc_order = torch.sort(key_i64, dim=-1, descending=True, stable=True)
            top_pos = sc_order[:, :BF16_INDEX_CANDIDATE_BLOCKS]
            sel_valid = torch.gather(val_by_id, 1, top_pos)
            sel_blks = torch.where(sel_valid, torch.gather(id_by_id, 1, top_pos), _INT32_MAX)
            sorted_blks, _ = torch.sort(sel_blks, dim=-1, descending=False)
            torch.library.wrap_triton(_bf16_expand_sorted_blocks_kernel)[(rows,)](
                sorted_blks,
                lengths_c,
                candidates_out,
                counts_out,
                sorted_blks.stride(0),
                candidates_out.stride(0),
                pt_width * self.page_size,
                MAX_BLOCKS=BF16_INDEX_CANDIDATE_BLOCKS,
                BLOCK_THREADS=1024,
                num_warps=8,
            )

    def __call__(
        self,
        query=None,
        weights=None,
        pages=None,
        lengths=None,
        active=None,
        *,
        candidates=None,
        counts=None,
        quantized=None,
        request_ids=None,
        token_pages=None,
        output=None,
        query_start_loc=None,
    ):
        del active
        if quantized is not None:
            raise ValueError("PreparedBF16Indexer forbids MXFP4-quantized query inputs")
        if self.arguments is None:
            rows = int(query.shape[0])
            active_pages = _expand_page_table(
                pages,
                rows,
                request_ids=request_ids,
                query_start_loc=query_start_loc,
                token_pages=token_pages,
            )

            def allocate(layout_name):
                layout = self.layouts[layout_name]
                if layout is None:
                    return None
                shape, stride, dtype = layout
                if int(shape[0]) != rows:
                    return torch.empty((rows,) + shape[1:], dtype=dtype, device=query.device)
                return torch.empty_strided(shape, stride, dtype=dtype, device=query.device)

            if output is None:
                output = allocate("output_indices")
            else:
                expected_shape = (rows, self.topk)
                if (
                    tuple(output.shape) != expected_shape
                    or output.dtype != torch.int32
                    or not output.is_contiguous()
                ):
                    raise ValueError(
                        f"PreparedBF16Indexer output must be contiguous int32 {expected_shape}, "
                        f"got {tuple(output.shape)} {output.dtype}"
                    )
            if candidates is not None and self.layouts.get("candidate_output") is not None:
                raise ValueError(
                    "BF16 indexer cannot both consume and produce hierarchical candidates"
                )
            candidates_out = allocate("candidate_output")
            counts_out = allocate("candidate_output_lengths")
            if query.device.type != "cuda":
                ref = bf16_dsa_indexer_reference(
                    query,
                    weights,
                    self.cache,
                    active_pages,
                    lengths,
                    page_size=self.page_size,
                    candidates=candidates,
                    counts=counts,
                    produce_candidates=candidates_out is not None,
                    topk=self.topk,
                )
                if candidates_out is not None:
                    output.copy_(ref[0])
                    candidates_out.copy_(ref[1])
                    counts_out.copy_(ref[2])
                    return output, candidates_out, counts_out
                output.copy_(ref)
                return output
            self._run_cuda(
                query,
                weights,
                active_pages,
                lengths,
                output,
                candidates=candidates,
                counts=counts,
                candidates_out=candidates_out,
                counts_out=counts_out,
            )
            return output if candidates_out is None else (output, candidates_out, counts_out)

        a = self.arguments
        if token_pages is not None or request_ids is not None or query_start_loc is not None:
            call_token_pages = token_pages
            call_request_ids = request_ids
            call_query_start_loc = query_start_loc
        else:
            call_token_pages = self.token_pages
            call_request_ids = getattr(self, "request_ids", None)
            call_query_start_loc = getattr(self, "query_start_loc", None)
        eager_pages = _expand_page_table(
            a["page_table"],
            int(self.query.shape[0]),
            request_ids=call_request_ids,
            query_start_loc=call_query_start_loc,
            token_pages=call_token_pages,
        )
        if self.query.device.type != "cuda":
            ref = bf16_dsa_indexer_reference(
                self.query,
                a["query_weights"],
                self.cache,
                eager_pages,
                a["cache_lengths"],
                page_size=self.page_size,
                candidates=a["candidate_indices"],
                counts=a["candidate_lengths"],
                produce_candidates=a["candidate_output"] is not None,
                topk=self.topk,
            )
            if a["candidate_output"] is not None:
                self.output.copy_(ref[0])
                a["candidate_output"].copy_(ref[1])
                a["candidate_output_lengths"].copy_(ref[2])
            else:
                self.output.copy_(ref)
            return self.output
        self._run_cuda(
            self.query,
            a["query_weights"],
            eager_pages,
            a["cache_lengths"],
            self.output,
            candidates=a["candidate_indices"],
            counts=a["candidate_lengths"],
            candidates_out=a["candidate_output"],
            counts_out=a["candidate_output_lengths"],
        )
        return self.output
