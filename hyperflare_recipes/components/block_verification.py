# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact online multi-step joint block verification for speculative decoding.

Implements an exact, marginal-preserving K-step joint block verification
recursion using only the realized target and draft distributions along the
drafted token path ``(x_0, ..., x_{K-1})``:

- Forward scalar prefix budgets:
    ``c_{-1} = 1``,
    ``c_j = min(1, c_{j-1} * p_j(x_j) / q_j(x_j))``
- Per-step overlap masses for ``j = 1 .. K-1``:
    ``M_j = sum_v min(c_{j-1} * p_j(v), q_j(v))``,
    ``alpha_j = max(0, c_{j-1} - M_j) / max(1 - M_j, 1e-30)``
- Backward acceptance decision with independent uniforms ``u_0 .. u_{K-1}``:
    - Accept all ``K`` drafts with probability ``c_{K-1}`` and sample the bonus
      token from ``p_K``.
    - Otherwise walk ``j = K-1 .. 1`` accepting ``j`` drafts with conditional
      probability ``alpha_j`` and sampling the replacement token from
      ``max(0, c_{j-1} * p_j - q_j)``.
    - Otherwise accept ``0`` drafts and sample from ``max(0, p_0 - q_0)``.

Residual sampling uses the parallel Gumbel-Max identity
``argmax_v (w_v / Exp(1))``, avoiding sequential prefix-sum dependencies and
host-device synchronization during CUDA-graph replay across any vocabulary
size ``V >= 1`` and draft depth ``K >= 2``.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only test environments without Triton
    triton = None
    tl = None


def should_use_block_verification(batch_size: int, draft_depth: int, *, max_batch: int = 8) -> bool:
    """Return True when batch size and draft depth sit inside the joint verification regime."""
    if type(max_batch) is not int or max_batch < 1:
        raise ValueError("max_batch must be a positive integer")
    return draft_depth >= 2 and 1 <= batch_size <= max_batch


def compute_exact_block_budgets(
    draft_probs: torch.Tensor,
    draft_ids: torch.Tensor,
    target_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference PyTorch computation of exact ``(c, M, alpha)`` tensors for ``(B, K, V)``."""
    if draft_probs.ndim != 3 or target_probs.ndim != 3 or draft_ids.ndim != 2:
        raise ValueError("block budgets require 3D draft_probs, 2D draft_ids, and 3D target_probs")
    b, k, v = draft_probs.shape
    if b < 1 or k < 1 or v < 1:
        raise ValueError("block budgets require positive batch, draft depth, and vocabulary dimensions")
    if draft_ids.shape != (b, k) or target_probs.shape != (b, k + 1, v):
        raise ValueError("target_probs must have shape (B, K + 1, V) matching draft_probs (B, K, V) and draft_ids (B, K)")
    if not (draft_probs.device == draft_ids.device == target_probs.device):
        raise ValueError("draft_probs, draft_ids, and target_probs must share a device")

    device = draft_probs.device
    c = torch.empty((b, k), dtype=torch.float32, device=device)
    m = torch.zeros((b, k), dtype=torch.float32, device=device)
    alpha = torch.zeros((b, k), dtype=torch.float32, device=device)

    c_prev = torch.ones((b,), dtype=torch.float32, device=device)
    row_idx = torch.arange(b, device=device)
    for j in range(k):
        tok = draft_ids[:, j].long()
        p_x = target_probs[row_idx, j, tok].float()
        q_x = draft_probs[row_idx, j, tok].float()
        ratio = torch.where(q_x > 1e-30, p_x / q_x.clamp(min=1e-30), torch.where(p_x > 0, 1e30, 1.0))
        c_cur = torch.minimum(torch.ones_like(c_prev), c_prev * ratio)
        c[:, j] = c_cur
        if j > 0:
            mj = torch.minimum(
                c_prev.unsqueeze(-1) * target_probs[:, j, :].float(),
                draft_probs[:, j, :].float(),
            ).sum(-1)
            m[:, j] = mj
            num = (c_prev - mj).clamp(min=0.0)
            den = (1.0 - mj).clamp(min=1e-30)
            alpha[:, j] = torch.where(den > 1e-12, (num / den).clamp(max=1.0), torch.zeros_like(num))
        c_prev = c_cur
    return c, m, alpha


if triton is not None:

    @triton.jit
    def _compute_c_kernel(
        draft_probs_ptr,
        draft_ids_ptr,
        target_probs_ptr,
        c_out_ptr,
        B,
        K: tl.constexpr,
        V: tl.constexpr,
    ):
        b = tl.program_id(0)
        if b >= B:
            return
        c_prev = 1.0
        for j in tl.static_range(K):
            tok = tl.load(draft_ids_ptr + b * K + j).to(tl.int64)
            p_x = tl.load(target_probs_ptr + (b * (K + 1) + j) * V + tok).to(tl.float32)
            q_x = tl.load(draft_probs_ptr + b * K * V + j * V + tok).to(tl.float32)
            ratio = tl.where(q_x > 1.0e-30, p_x / q_x, tl.where(p_x > 0.0, 1.0e30, 1.0))
            c_cur = tl.minimum(1.0, c_prev * ratio)
            tl.store(c_out_ptr + b * K + j, c_cur)
            c_prev = c_cur

    @triton.jit
    def _overlap_partial_kernel(
        draft_probs_ptr,
        target_probs_ptr,
        c_ptr,
        partial_m_ptr,
        B,
        K: tl.constexpr,
        V: tl.constexpr,
        BLOCK_V: tl.constexpr,
        NBLOCKS: tl.constexpr,
    ):
        bk = tl.program_id(0)
        blk = tl.program_id(1)
        b = bk // K
        j = bk % K
        if b >= B:
            return
        offs = blk * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs < V
        c_prev = tl.where(j == 0, 1.0, tl.load(c_ptr + b * K + tl.maximum(j - 1, 0)))
        pv = tl.load(target_probs_ptr + (b * (K + 1) + j) * V + offs, mask=mask, other=0.0).to(tl.float32)
        qv = tl.load(draft_probs_ptr + (b * K + j) * V + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.sum(tl.minimum(c_prev * pv, qv), axis=0)
        tl.store(partial_m_ptr + (b * K + j) * NBLOCKS + blk, s)

    @triton.jit
    def _decide_accept_kernel(
        c_ptr,
        m_ptr,
        draft_ids_ptr,
        seed_ptr,
        offset_ptr,
        emitted_ptr,
        indep_acc_ptr,
        out_tokens_ptr,
        res_scale_ptr,
        B,
        K: tl.constexpr,
        PAD_K: tl.constexpr,
    ):
        b = tl.program_id(0)
        if b >= B:
            return
        seed = tl.load(seed_ptr + b).to(tl.int64)
        off = tl.load(offset_ptr + b).to(tl.int64)
        idx_u = tl.arange(0, PAD_K)
        u_vec = tl.rand(seed, (off + idx_u).to(tl.int32))
        chosen_l = 0
        decided = 0
        res_scale = 1.0

        c_last = tl.load(c_ptr + b * K + (K - 1))
        u_last = tl.sum(tl.where(idx_u == (K - 1), u_vec, 0.0), axis=0)
        if u_last <= c_last:
            chosen_l = K
            decided = 1
            res_scale = 1.0

        for rev in tl.static_range(K - 1):
            j = K - 1 - rev
            if decided == 0:
                c_prev = tl.load(c_ptr + b * K + (j - 1))
                m_j = tl.load(m_ptr + b * K + j)
                num = tl.maximum(0.0, c_prev - m_j)
                den = tl.maximum(1.0 - m_j, 1.0e-30)
                alpha_j = tl.where(den > 1.0e-12, tl.minimum(1.0, num / den), 0.0)
                u_j = tl.sum(tl.where(idx_u == (j - 1), u_vec, 0.0), axis=0)
                if u_j <= alpha_j:
                    chosen_l = j
                    decided = 1
                    res_scale = c_prev

        if decided == 0:
            chosen_l = 0
            res_scale = 1.0

        tl.store(emitted_ptr + b, chosen_l)
        tl.store(indep_acc_ptr + b, chosen_l)
        tl.store(res_scale_ptr + b, res_scale)
        for j in tl.static_range(K + 1):
            if j < chosen_l:
                tok = tl.load(draft_ids_ptr + b * K + j).to(tl.int32)
                tl.store(out_tokens_ptr + b * (K + 1) + j, tok)
            else:
                tl.store(out_tokens_ptr + b * (K + 1) + j, -1)

    @triton.jit
    def _residual_gumbel_partial_kernel(
        draft_probs_ptr,
        target_probs_ptr,
        emitted_ptr,
        res_scale_ptr,
        seed_ptr,
        offset_ptr,
        part_val_ptr,
        part_idx_ptr,
        B,
        K: tl.constexpr,
        V: tl.constexpr,
        BLOCK_V: tl.constexpr,
        NBLOCKS: tl.constexpr,
    ):
        b = tl.program_id(0)
        blk = tl.program_id(1)
        if b >= B:
            return
        l_acc = tl.load(emitted_ptr + b)
        res_sc = tl.load(res_scale_ptr + b)
        seed = tl.load(seed_ptr + b).to(tl.int64)
        off = tl.load(offset_ptr + b).to(tl.int64) + K + 1

        offs = blk * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs < V
        pv = tl.load(target_probs_ptr + (b * (K + 1) + l_acc) * V + offs, mask=mask, other=0.0).to(tl.float32)
        if l_acc < K:
            qv = tl.load(draft_probs_ptr + (b * K + l_acc) * V + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.maximum(0.0, res_sc * pv - qv)
            w = tl.where(w > 0.0, w, 1.0e-12 * pv)
        else:
            w = pv
        u = tl.rand(seed, (off * 262144 + offs).to(tl.int32))
        u = tl.minimum(tl.maximum(u, 1.0e-7), 1.0 - 1.0e-7)
        key = tl.where(mask & (w > 0.0), w / (-tl.log(u)), -1.0)
        best_val = tl.max(key, axis=0)
        best_idx = tl.min(tl.where((key == best_val) & mask, offs, V + 1), axis=0)
        tl.store(part_val_ptr + b * NBLOCKS + blk, best_val)
        tl.store(part_idx_ptr + b * NBLOCKS + blk, best_idx)

    @triton.jit
    def _residual_gumbel_finish_kernel(
        part_val_ptr,
        part_idx_ptr,
        emitted_ptr,
        out_tokens_ptr,
        B,
        K: tl.constexpr,
        NBLOCKS: tl.constexpr,
        PAD_NB: tl.constexpr,
    ):
        b = tl.program_id(0)
        if b >= B:
            return
        offs = tl.arange(0, PAD_NB)
        mask = offs < NBLOCKS
        vals = tl.load(part_val_ptr + b * NBLOCKS + offs, mask=mask, other=-2.0)
        idxs = tl.load(part_idx_ptr + b * NBLOCKS + offs, mask=mask, other=0)
        best_v = tl.max(vals, axis=0)
        best_tok = tl.min(tl.where((vals == best_v) & mask, idxs, 999999999), axis=0)
        best_tok = tl.where(best_tok >= 999999999, 0, best_tok)
        l_acc = tl.load(emitted_ptr + b)
        tl.store(out_tokens_ptr + b * (K + 1) + l_acc, best_tok.to(tl.int32))


def verify_joint_block(
    draft_probs: torch.Tensor,
    draft_ids: torch.Tensor,
    target_probs: torch.Tensor,
    independent_accepted: torch.Tensor,
    emitted_drafts: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    """Execute CUDA-graph-safe exact K-step joint block verification."""
    if triton is None:
        raise RuntimeError("Triton is required for GPU joint block verification")
    if draft_probs.device.type != "cuda":
        raise ValueError("verify_joint_block requires CUDA tensors")
    if draft_probs.ndim != 3:
        raise ValueError("draft_probs must have shape (B, K, V)")
    b, k, v = draft_probs.shape
    if b < 1 or k < 2 or v < 1:
        raise ValueError(f"verify_joint_block requires B >= 1, K >= 2, and V >= 1, got {(b, k, v)}")
    dev = draft_probs.device
    if draft_probs.dtype != torch.float32 or not draft_probs.is_contiguous():
        raise ValueError("draft_probs requires contiguous float32 storage")
    if (
        target_probs.shape != (b, k + 1, v)
        or target_probs.dtype != torch.float32
        or target_probs.device != dev
        or not target_probs.is_contiguous()
    ):
        raise ValueError("target_probs requires contiguous float32 (B, K + 1, V) storage on draft_probs.device")
    if (
        draft_ids.shape != (b, k)
        or draft_ids.dtype not in (torch.int32, torch.int64)
        or draft_ids.device != dev
        or not draft_ids.is_contiguous()
    ):
        raise ValueError("draft_ids requires contiguous int32 or int64 (B, K) storage on draft_probs.device")
    for tensor, dtype, name in (
        (independent_accepted, torch.int32, "independent_accepted"),
        (emitted_drafts, torch.int32, "emitted_drafts"),
        (seed, torch.int64, "seed"),
        (offset, torch.int64, "offset"),
    ):
        if tensor.shape != (b,) or tensor.dtype != dtype or tensor.device != dev or not tensor.is_contiguous():
            raise ValueError(f"{name} requires contiguous {dtype} ({b},) storage on {dev}")

    block_v = 1024
    nblocks = triton.cdiv(v, block_v)
    pad_nb = max(16, 1 << (nblocks - 1).bit_length())
    pad_k = max(8, 1 << (k - 1).bit_length())

    c_buf = torch.empty((b, k), dtype=torch.float32, device=dev)
    part_m = torch.empty((b, k, nblocks), dtype=torch.float32, device=dev)
    res_scale = torch.empty((b,), dtype=torch.float32, device=dev)
    out_tokens = torch.empty((b, k + 1), dtype=torch.int32, device=dev)
    part_val = torch.empty((b, nblocks), dtype=torch.float32, device=dev)
    part_idx = torch.empty((b, nblocks), dtype=torch.int32, device=dev)

    torch.library.wrap_triton(_compute_c_kernel)[(b,)](
        draft_probs, draft_ids, target_probs, c_buf, b, K=k, V=v, num_warps=1,
    )
    torch.library.wrap_triton(_overlap_partial_kernel)[(b * k, nblocks)](
        draft_probs, target_probs, c_buf, part_m, b, K=k, V=v, BLOCK_V=block_v, NBLOCKS=nblocks, num_warps=4,
    )
    m_buf = part_m.sum(dim=-1)
    torch.library.wrap_triton(_decide_accept_kernel)[(b,)](
        c_buf, m_buf, draft_ids, seed, offset,
        emitted_drafts, independent_accepted, out_tokens, res_scale,
        b, K=k, PAD_K=pad_k, num_warps=1,
    )
    torch.library.wrap_triton(_residual_gumbel_partial_kernel)[(b, nblocks)](
        draft_probs, target_probs, emitted_drafts, res_scale, seed, offset,
        part_val, part_idx, b, K=k, V=v, BLOCK_V=block_v, NBLOCKS=nblocks, num_warps=4,
    )
    torch.library.wrap_triton(_residual_gumbel_finish_kernel)[(b,)](
        part_val, part_idx, emitted_drafts, out_tokens,
        b, K=k, NBLOCKS=nblocks, PAD_NB=pad_nb, num_warps=4,
    )
    return out_tokens
