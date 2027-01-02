# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash compressed indexer geometry: kpool-4 pooled keys, top-2048 slots.

Pure-torch / interpreter-compatible building blocks for one sparse layer's
compressed indexer (the captured serving wiring lives in ``model.py``):

* pooled group keys per ``index_kpool``=4 tokens (gated softmax over the four
  slots with ``intra_group_ape``, FP32, then RMSNorm 128);
* interleaved RoPE on the trailing 64 channels of queries and pooled keys;
* head-weighted ReLU scoring over 16 x 128 heads;
* selection of 511 complete prior groups plus the query's own group, expanded
  into a fixed 2048-entry token-slot table with ``-1`` padding.
"""

from __future__ import annotations

import torch

from .config import INDEX_HEAD_DIM, INDEX_KPOOL, PAGE_TOKENS, ROPE_SECTIONS
from .decoder import rope_axes_for, rotary_embeddings

__all__ = [
    "INDEX_GROUP_TOPK",
    "INDEX_HEAD_DIM",
    "INDEX_HEADS",
    "INDEX_KPOOL",
    "INDEX_TOPK",
    "POOLED_PER_PAGE",
    "ROPE_DIM",
    "apply_indexer_rope",
    "indexer_inv_freq",
    "indexer_rope_cos_sin",
    "rotate_indexer_query_into",
    "rotate_indexer_tail",
    "pool_groups_reference",
    "scale_head_weights",
    "score_groups_reference",
    "select_groups_reference",
    "select_token_slots",
    "token_keys_reference",
]

INDEX_HEADS = 16
INDEX_GROUP_TOPK = 512  # includes the own group: 511 prior groups + own
INDEX_TOPK = 2048
POOLED_PER_PAGE = PAGE_TOKENS // INDEX_KPOOL  # 32 pooled keys per 128-token page
ROPE_DIM = 64


def indexer_inv_freq(theta: float, device=None) -> torch.Tensor:
    """Inverse frequencies for the 64 interleaved rotary channels (32 pairs)."""
    return 1.0 / (float(theta) ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float32, device=device) / ROPE_DIM))


def indexer_rope_cos_sin(positions: torch.Tensor, theta: float,
                         axes: torch.Tensor | None = None, *,
                         inverse_frequency: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Doubled ``[rows, 64]`` FP32 cos/sin for the indexer's trailing rotary channels.

    ``positions`` is one token index per row, or per-axis ``[rows, 3]`` M-RoPE
    positions (``[rows, 1]`` reuses the one column for every axis). Each pair's
    cos/sin is repeated on both channels (HF's interleaved layout); equal axes
    give the same angles as the one-dimensional path.
    """
    rows = int(positions.shape[0])
    inv = indexer_inv_freq(theta, positions.device) if inverse_frequency is None else inverse_frequency
    if positions.ndim == 1:
        if positions.shape != (rows,):
            raise ValueError("positions must be [rows]")
        cos, sin = rotary_embeddings(positions, inv)
    elif positions.ndim == 2 and positions.shape[0] == rows and positions.shape[1] >= 1:
        table = (rope_axes_for(ROPE_SECTIONS, ROPE_DIM // 2).to(positions.device)
                 if axes is None else axes)
        cos, sin = rotary_embeddings(positions, inv, table, len(ROPE_SECTIONS))
    else:
        raise ValueError("positions must be [rows] or [rows, axes]")
    # ``rotary_embeddings`` packs cos(pair) twice ([cos, cos]); HF's interleaved
    # rotation wants each pair repeated across its two adjacent channels instead.
    pairs = ROPE_DIM // 2
    return cos[:, :pairs].repeat_interleave(2, dim=-1), sin[:, :pairs].repeat_interleave(2, dim=-1)


def rotate_indexer_tail(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the trailing 64 channels of ``x`` [rows, 128] by doubled cos/sin -> FP32 copy."""
    if x.ndim != 2 or x.shape[1] != INDEX_HEAD_DIM:
        raise ValueError(f"indexer x must be [rows, {INDEX_HEAD_DIM}], got {tuple(x.shape)}")
    out = x.float().clone()
    tail = out[:, INDEX_HEAD_DIM - ROPE_DIM :]
    even, odd = tail[:, 0::2].clone(), tail[:, 1::2].clone()
    c, s = cos[:, 0::2], sin[:, 0::2]
    tail[:, 0::2] = even * c - odd * s
    tail[:, 1::2] = odd * c + even * s
    return out


def rotate_indexer_query_into(x: torch.Tensor, rope: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Write ``x`` cast to FP32 into ``out`` with each query head's tail rotated.

    ``x`` is ``[tokens, INDEX_HEADS, INDEX_HEAD_DIM]`` (the BF16 query projection),
    ``rope`` is each token's doubled ``[tokens, 2 * ROPE_DIM]`` cos/sin table
    (``[cos, sin]``, the same values :func:`apply_indexer_rope` gives the
    ``repeat_interleave(16)`` rows), and ``out`` is the token-major FP32 query
    buffer. Each head uses :func:`rotate_indexer_tail`'s per-pair arithmetic.
    """
    if x.ndim != 3 or x.shape[-1] != INDEX_HEAD_DIM or out.shape != x.shape:
        raise ValueError(
            f"indexer query must be [tokens, heads, {INDEX_HEAD_DIM}] with matching out, "
            f"got {tuple(x.shape)} and {tuple(out.shape)}")
    if rope.ndim != 2 or rope.shape[0] != x.shape[0] or rope.shape[1] != 2 * ROPE_DIM:
        raise ValueError(
            f"indexer rope must be [rows, {2 * ROPE_DIM}], got {tuple(rope.shape)}")
    out.copy_(x)
    tail = out[:, :, INDEX_HEAD_DIM - ROPE_DIM :]
    even, odd = tail[:, :, 0::2].clone(), tail[:, :, 1::2].clone()
    c, s = rope[:, :ROPE_DIM:2], rope[:, ROPE_DIM::2]
    tail[:, :, 0::2] = even * c[:, None, :] - odd * s[:, None, :]
    tail[:, :, 1::2] = odd * c[:, None, :] + even * s[:, None, :]
    return out


def apply_indexer_rope(x: torch.Tensor, positions: torch.Tensor, theta: float,
                       axes: torch.Tensor | None = None) -> torch.Tensor:
    """Interleaved RoPE on the trailing 64 channels of ``x`` [rows, 128] -> FP32 copy.

    ``positions`` is one token index per row, or per-axis ``[rows, 3]`` M-RoPE
    positions (``[rows, 1]`` reuses the one column for every axis). Equal axes
    take the same FP32 angle as the one-dimensional path.
    """
    if x.ndim != 2 or x.shape[1] != INDEX_HEAD_DIM:
        raise ValueError(f"indexer x must be [rows, {INDEX_HEAD_DIM}], got {tuple(x.shape)}")
    if int(x.shape[0]) == 0:
        return x.float().clone()
    cos, sin = indexer_rope_cos_sin(positions, theta, axes)
    return rotate_indexer_tail(x, cos, sin)


def token_keys_reference(hidden: torch.Tensor, weight: torch.Tensor, norm_weight: torch.Tensor,
                         eps: float = 1e-5) -> torch.Tensor:
    """``RMSNorm(hidden @ wk.T)`` in FP32 (token-key path of the compressed indexer)."""
    keys = hidden.float() @ weight.float().t()
    var = keys.pow(2).mean(-1, keepdim=True)
    return keys * torch.rsqrt(var + eps) * norm_weight.float()


def pool_groups_reference(token_keys: torch.Tensor, value_proj: torch.Tensor, gate_proj: torch.Tensor,
                          ape: torch.Tensor, norm_weight: torch.Tensor, *, eps: float = 1e-5) -> torch.Tensor:
    """FP32 gated pooling of complete 4-token groups -> ``[groups, 128]``."""
    tokens = int(token_keys.shape[0])
    groups = tokens // INDEX_KPOOL
    if groups == 0:
        return torch.zeros((0, INDEX_HEAD_DIM), dtype=torch.float32, device=token_keys.device)
    grouped = token_keys[: groups * INDEX_KPOOL].float().view(groups, INDEX_KPOOL, INDEX_HEAD_DIM)
    values = grouped @ value_proj.float().t()
    gates = grouped @ gate_proj.float().t() + ape.float().unsqueeze(0)
    pooled = (values * gates.softmax(dim=1)).sum(dim=1)
    return pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + eps) * norm_weight.float()


def scale_head_weights(head_weight_projection: torch.Tensor) -> torch.Tensor:
    """Apply the reference ``n_heads**-0.5 * head_dim**-0.5`` scaling."""
    return head_weight_projection.float() * (INDEX_HEADS ** -0.5) * (INDEX_HEAD_DIM ** -0.5)


def score_groups_reference(query: torch.Tensor, head_weights: torch.Tensor,
                           k_groups: torch.Tensor) -> torch.Tensor:
    """``sum_h w[row,h] * relu(q[row,h] . k[g])`` -> FP32 ``[rows, groups]``."""
    if query.ndim != 3 or query.shape[1:] != (INDEX_HEADS, INDEX_HEAD_DIM):
        raise ValueError(f"query must be [rows, {INDEX_HEADS}, {INDEX_HEAD_DIM}]")
    scores = torch.relu(torch.einsum("rhd,gd->rhg", query.float(), k_groups.float()))
    return torch.einsum("rh,rhg->rg", head_weights.float(), scores)


def select_groups_reference(scores: torch.Tensor, positions: torch.Tensor, *,
                            topk_groups: int = INDEX_GROUP_TOPK) -> torch.Tensor:
    """Top ``topk_groups - 1`` complete prior groups per query row (own group excluded)."""
    rows = int(scores.shape[0])
    prior_k = topk_groups - 1
    out = torch.full((rows, prior_k), -1, dtype=torch.int64, device=scores.device)
    for row in range(rows):
        pos = int(positions[row])
        prior = max(0, pos) // INDEX_KPOOL
        if prior <= 0:
            continue
        k = min(prior_k, prior)
        picked = torch.topk(scores[row, :prior], k).indices.sort().values
        out[row, :k] = picked
    return out


def select_token_slots(groups: torch.Tensor, positions: torch.Tensor, *,
                       topk: int = INDEX_TOPK) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand prior group ids + the own causal group into a padded token-slot table.

    Returns ``(table, lengths)``: int64 ``[rows, topk]`` token positions with a
    valid prefix (prior groups' four tokens in group order, then the own group's
    causal tokens up to the query) and int32 ``[rows]`` valid counts.
    """
    if topk < INDEX_KPOOL or topk % INDEX_KPOOL:
        raise ValueError("topk must be a positive multiple of INDEX_KPOOL")
    rows = int(groups.shape[0])
    device = groups.device
    table = torch.full((rows, topk), -1, dtype=torch.int64, device=device)
    lengths = torch.zeros((rows,), dtype=torch.int32, device=device)
    offsets = torch.arange(INDEX_KPOOL, device=device)
    max_prior = topk // INDEX_KPOOL - 1
    for row in range(rows):
        valid = groups[row, :max_prior][groups[row, :max_prior] >= 0]
        k = int(valid.numel())
        if k:
            expanded = (valid[:, None] * INDEX_KPOOL + offsets[None, :]).reshape(-1)
            table[row, : expanded.numel()] = expanded
        pos = int(positions[row])
        count = 0
        if pos >= 0:
            own_group = pos // INDEX_KPOOL
            own_count = pos % INDEX_KPOOL + 1
            own = own_group * INDEX_KPOOL + offsets[:own_count]
            start = k * INDEX_KPOOL
            table[row, start : start + own_count] = own
            count = own_count
        lengths[row] = k * INDEX_KPOOL + count
    return table, lengths
