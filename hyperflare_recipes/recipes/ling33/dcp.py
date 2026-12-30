# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""General decode context parallelism (DCP = 1/2/4/8/16) for Ling-3.3-flash CSA Sparse MLA.

Global token positions are striped across ``W = dcp_size`` ranks in 4-token CSA
compression blocks:
  - global position ``t`` belongs to rank ``(t // 4) % W`` at local record
    ``(t // (4 * W)) * 4 + (t % 4)``;
  - global C4 pool ``p = t // 4`` lives entirely on rank ``p % W`` as local
    pool ``p // W``.

Keeping each 4-token CSA block on one rank makes C4 weighted pooling 100%
rank-local with zero cross-rank pooling traffic. Each rank stores 256 local
latent records (64 local C4 pools) per logical KV page, covering ``256 * W``
global tokens. Under ``W > 1``, attention gathers query heads across DCP ranks
via ``components.head_exchange`` (``DcpAllToAll``), attends over local KV
shards with natural-log LSE, and reduces partial outputs back to each rank's
local head shard via ``PreparedLseReduceScatter``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from ignition.preparation.persistent import persistent_copy

from .config import (
    CSA_COMPRESS_RATIO as GROUP,
    CSA_POOL_TOPK as POOL_TOPK,
    INDEX_POOLS_PER_PAGE,
    PAGE_RECORDS,
)
from .recipe import SUPPORTED_DCP_SIZES


@dataclass(frozen=True)
class ContextShards:
    """One rank's share of the global CSA KV/index sequence.

    ``index`` is a 1-element int64 device tensor holding ``rank`` so traced /
    compiled forwards remain rank-invariant across all DCP ranks.
    """

    rank: int = 0
    world: int = 1
    index: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.world not in SUPPORTED_DCP_SIZES or not (0 <= self.rank < self.world):
            raise ValueError(
                f"Ling-3.3-flash DCP requires world in {SUPPORTED_DCP_SIZES} and 0 <= rank < world, "
                f"got rank={self.rank}, world={self.world}"
            )
        if self.world > 1 and (
            self.index is None
            or self.index.shape != (1,)
            or self.index.dtype != torch.int64
        ):
            raise ValueError("DCP > 1 requires rank as a 1-element int64 device tensor")

    @classmethod
    def on(cls, rank: int, world: int, device: torch.device | str) -> ContextShards:
        return cls(
            rank=rank,
            world=world,
            index=persistent_copy(
                torch.tensor([rank], dtype=torch.int64, device=device)
            ),
        )

    @property
    def owner(self) -> int | torch.Tensor:
        return 0 if self.index is None else self.index

    @property
    def page_tokens(self) -> int:
        return PAGE_RECORDS * self.world

    def token_slots(
        self,
        positions: torch.Tensor,
        tables: torch.Tensor,
        *,
        requests: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map global positions to local physical KV record indices, or -1 if owned by another rank."""
        owner = (positions // GROUP) % self.world
        local = (positions // (GROUP * self.world)) * GROUP + (positions % GROUP)
        raw_column = local // PAGE_RECORDS
        in_bounds = (raw_column >= 0) & (raw_column < tables.shape[-1])
        column = raw_column.clamp(0, tables.shape[-1] - 1).long()
        if requests is not None:
            req = requests.long().clamp(0, tables.shape[0] - 1)
            if column.ndim > req.ndim:
                req = req.unsqueeze(-1)
            page = tables[req, column].long()
        elif column.ndim == tables.ndim - 1:
            page = tables.gather(-1, column[..., None]).squeeze(-1).long()
        else:
            page = tables.gather(-1, column).long()
        live = (positions >= 0) & in_bounds & (owner == self.owner) & (page >= 0)
        return torch.where(live, page * PAGE_RECORDS + (local % PAGE_RECORDS), -1)

    def pool_slots(
        self,
        global_pools: torch.Tensor,
        tables: torch.Tensor,
        *,
        requests: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map global C4 pool indices to local physical index cache slots, or -1 if non-local."""
        owner = global_pools % self.world
        local_pool = global_pools // self.world
        raw_column = local_pool // INDEX_POOLS_PER_PAGE
        in_bounds = (raw_column >= 0) & (raw_column < tables.shape[-1])
        column = raw_column.clamp(0, tables.shape[-1] - 1).long()
        if requests is not None:
            req = requests.long().clamp(0, tables.shape[0] - 1)
            if column.ndim > req.ndim:
                req = req.unsqueeze(-1)
            page = tables[req, column].long()
        elif column.ndim == tables.ndim - 1:
            page = tables.gather(-1, column[..., None]).squeeze(-1).long()
        else:
            page = tables.gather(-1, column).long()
        live = (global_pools >= 0) & in_bounds & (owner == self.owner) & (page >= 0)
        return torch.where(
            live,
            page * INDEX_POOLS_PER_PAGE + (local_pool % INDEX_POOLS_PER_PAGE),
            -1,
        )

    def local_tokens(self, lengths: torch.Tensor) -> torch.Tensor:
        """Number of local KV records belonging to this rank within the first ``lengths`` global tokens."""
        span = GROUP * self.world
        return (lengths // span) * GROUP + (lengths % span - self.owner * GROUP).clamp(
            0, GROUP
        )

    def local_pools(self, total_pools: torch.Tensor) -> torch.Tensor:
        """Number of local C4 pools belonging to this rank within the first ``total_pools`` global pools."""
        return total_pools // self.world + (
            total_pools % self.world - self.owner
        ).clamp(0, 1)


@dataclass(frozen=True)
class ContextParallel:
    """Live FLARE/b12x DCP collectives shared across all 9 CSA Sparse MLA layers.

    ``heads`` is a ``b12x.comm.pcie.DcpAllToAll`` (or RoCE collective) created
    by ``hyperflare_recipes.components.head_exchange.create_head_exchange`` for
    query head all-gather and ``PreparedLseReduceScatter``. ``candidates`` is a
    ``PreparedAllGather``-compatible runtime carrying packed FP32
    ``(score, global_pool_id)`` pairs across DCP ranks.
    """

    shards: ContextShards
    heads: object
    candidates: object
    coordinator: object
    remote: bool = False


def pack_candidates(
    local_pools: torch.Tensor,
    local_scores: torch.Tensor,
    shards: ContextShards,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert rank-local C4 pool indices to global pool IDs, canonicalizing invalid entries."""
    valid = local_pools >= 0
    global_pools = torch.where(
        valid,
        (local_pools.to(torch.int64) * shards.world + shards.owner).to(torch.int32),
        -1,
    )
    scores = torch.where(
        valid,
        local_scores.to(torch.float32),
        torch.full_like(local_scores, float("-inf"), dtype=torch.float32),
    )
    return global_pools, scores


def pack_candidate_words(
    global_pools: torch.Tensor, scores: torch.Tensor
) -> torch.Tensor:
    """Pack ``(scores [R, K] fp32, global_pools [R, K] int32)`` into contiguous ``[R, 2*K]`` fp32 for AllGather."""
    return (
        torch.stack(
            (scores.float(), global_pools.to(torch.int32).view(torch.float32)), dim=-1
        )
        .reshape(global_pools.shape[0], -1)
        .contiguous()
    )


def unpack_candidate_words(
    gathered: torch.Tensor, *, dcp_world: int, pool_topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack ``[R, dcp_world * 2 * K]`` fp32 gathered words into ``(pools [R, W*K] int32, scores [R, W*K] fp32)``."""
    pairs = gathered.view(gathered.shape[0], dcp_world * pool_topk, 2)
    scores = pairs[..., 0]
    pools = pairs.view(torch.int32)[..., 1]
    return pools, scores


def merge_dcp_candidates(
    gathered_pools: torch.Tensor,
    gathered_scores: torch.Tensor,
    *,
    topk: int = POOL_TOPK,
) -> torch.Tensor:
    """Merge ``[rows, W * topk]`` global C4 pool candidates into deterministic global top-``topk`` pool IDs.

    Invalid entries (``pool < 0`` or non-finite score) receive ``-inf`` score and sort strictly last.
    Returns ``[rows, topk]`` int32 global pool IDs (``-1`` for unfilled slots).
    """
    valid = (gathered_pools >= 0) & torch.isfinite(gathered_scores)
    safe_scores = torch.where(
        valid,
        gathered_scores.to(torch.float32),
        torch.full_like(gathered_scores, float("-inf"), dtype=torch.float32),
    )
    k = min(topk, gathered_pools.shape[-1])
    top_scores, top_pos = torch.topk(
        safe_scores, k=k, dim=-1, largest=True, sorted=True
    )
    top_pools = gathered_pools.gather(-1, top_pos)
    return torch.where(torch.isfinite(top_scores) & (top_pools >= 0), top_pools, -1).to(
        torch.int32
    )


def expand_selected_pools_to_local_slots(
    selected_pools: torch.Tensor,
    positions: torch.Tensor,
    tables: torch.Tensor,
    shards: ContextShards,
    *,
    pool_topk: int = POOL_TOPK,
    requests: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand global selected C4 pools plus causal incomplete-block tail into compacted local KV slots.

    Returns ``(slots [rows, pool_topk * 4 + 3] int32, counts [rows] int32)``:
      - When total complete causal blocks ``(pos + 1) // 4 <= pool_topk``, attends
        to every causal token ``0 .. pos`` (matching HF ``BailingCSAIndexer`` dense fallback).
      - When ``(pos + 1) // 4 > pool_topk``, expands the ``pool_topk`` selected
        complete 4-token blocks plus the ``0..3`` trailing tokens of the current
        incomplete block ``[complete_blocks * 4 .. pos]``.
      - Filters to tokens owned by ``shards`` (``(tok // 4) % world == rank``),
        maps through ``tables``, and compacts valid physical slots to the left.
    """
    rows = positions.shape[0]
    device = positions.device
    max_width = pool_topk * GROUP + (GROUP - 1)
    pos = positions.to(torch.int64)
    complete_blocks = (pos + 1).clamp_min(0) // GROUP
    dense_mode = (pos >= 0) & (complete_blocks <= pool_topk)

    dense_pools = torch.arange(pool_topk, dtype=torch.int64, device=device).unsqueeze(0)
    dense_pools = torch.where(dense_pools < complete_blocks[:, None], dense_pools, -1)
    eff_pools = torch.where(
        dense_mode[:, None], dense_pools, selected_pools.to(torch.int64)
    )
    eff_pools = torch.where(
        (eff_pools >= 0) & (eff_pools < complete_blocks[:, None]), eff_pools, -1
    )

    sub = torch.arange(GROUP, dtype=torch.int64, device=device)
    # Invalid eff_pools entries (-1) expand to [-GROUP..-1], which remain negative
    # and are filtered by global_tokens >= 0 and shards.token_slots.
    blk_tokens = (eff_pools.unsqueeze(-1) * GROUP + sub).reshape(
        rows, pool_topk * GROUP
    )

    tail_base = complete_blocks * GROUP
    tail_offsets = torch.arange(GROUP - 1, dtype=torch.int64, device=device)
    tail_tokens = tail_base[:, None] + tail_offsets[None, :]
    tail_tokens = torch.where(
        (pos[:, None] >= 0) & (tail_tokens <= pos[:, None]), tail_tokens, -1
    )

    global_tokens = torch.cat((blk_tokens, tail_tokens), dim=-1)
    global_tokens = torch.where(
        (global_tokens >= 0) & (global_tokens <= pos[:, None]), global_tokens, -1
    )
    local_slots = shards.token_slots(global_tokens, tables, requests=requests)
    valid = local_slots >= 0
    order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)
    compacted = local_slots.gather(-1, order).to(torch.int32)
    counts = valid.sum(dim=-1).to(torch.int32)
    return compacted[:, :max_width].contiguous(), counts.contiguous()


def split_selected_blocks_and_tail(
    selected_pools: torch.Tensor,
    positions: torch.Tensor,
    tables: torch.Tensor,
    shards: ContextShards,
    *,
    pool_topk: int = POOL_TOPK,
    requests: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split selected tokens into ``<= 2048`` complete-block slots and ``0..3`` incomplete-block tail slots.

    Used by prefill (``sparse_mla`` extend mode requires ``max_width <= 2048`` for
    ``GLM_NSA``). Complete blocks execute through ``PreparedSparseMLA`` and the
    0..3 trailing incomplete-block causal tokens merge via exact LSE combination.
    """
    rows = positions.shape[0]
    device = positions.device
    pos = positions.to(torch.int64)
    complete_blocks = (pos + 1).clamp_min(0) // GROUP
    dense_mode = (pos >= 0) & (complete_blocks <= pool_topk)

    dense_pools = torch.arange(pool_topk, dtype=torch.int64, device=device).unsqueeze(0)
    dense_pools = torch.where(dense_pools < complete_blocks[:, None], dense_pools, -1)
    eff_pools = torch.where(
        dense_mode[:, None], dense_pools, selected_pools.to(torch.int64)
    )
    eff_pools = torch.where(
        (eff_pools >= 0) & (eff_pools < complete_blocks[:, None]), eff_pools, -1
    )

    sub = torch.arange(GROUP, dtype=torch.int64, device=device)
    # Invalid eff_pools entries (-1) expand to [-GROUP..-1], which remain negative
    # and are rejected as -1 by shards.token_slots.
    blk_tokens = (eff_pools.unsqueeze(-1) * GROUP + sub).reshape(
        rows, pool_topk * GROUP
    )
    blk_slots_raw = shards.token_slots(blk_tokens, tables, requests=requests)
    blk_valid = blk_slots_raw >= 0
    blk_order = torch.argsort((~blk_valid).to(torch.int8), dim=-1, stable=True)
    blk_slots = blk_slots_raw.gather(-1, blk_order).to(torch.int32).contiguous()
    blk_counts = blk_valid.sum(dim=-1).to(torch.int32).contiguous()

    tail_base = complete_blocks * GROUP
    tail_offsets = torch.arange(GROUP - 1, dtype=torch.int64, device=device)
    tail_tokens = tail_base[:, None] + tail_offsets[None, :]
    tail_tokens = torch.where(
        (pos[:, None] >= 0) & (tail_tokens <= pos[:, None]), tail_tokens, -1
    )
    tail_slots = (
        shards.token_slots(tail_tokens, tables, requests=requests)
        .to(torch.int32)
        .contiguous()
    )
    tail_valid = (tail_slots >= 0).contiguous()
    return blk_slots, blk_counts, tail_slots, tail_valid


def merge_two_attention_lse(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
    *,
    lse_base2: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact log-sum-exp merge of two disjoint attention partitions ``(out_a, lse_a)`` and ``(out_b, lse_b)``."""
    ln2 = math.log(2.0)
    la = lse_a.float() * ln2 if lse_base2 else lse_a.float()
    lb = lse_b.float() * ln2 if lse_base2 else lse_b.float()
    pos_a = torch.isposinf(la)
    pos_b = torch.isposinf(lb)
    any_pos = pos_a | pos_b
    fin_a = torch.isfinite(la)
    fin_b = torch.isfinite(lb)
    la_fin = torch.where(fin_a, la, torch.full_like(la, float("-inf")))
    lb_fin = torch.where(fin_b, lb, torch.full_like(lb, float("-inf")))
    max_l = torch.maximum(la_fin, lb_fin)
    finite = torch.isfinite(max_l)
    base = torch.where(finite, max_l, torch.zeros_like(max_l))
    wa_fin = torch.exp(la_fin - base)
    wb_fin = torch.exp(lb_fin - base)
    wa = torch.where(any_pos, pos_a.to(la.dtype), wa_fin)
    wb = torch.where(any_pos, pos_b.to(lb.dtype), wb_fin)
    denom = wa + wb
    safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
    wa_u = wa.unsqueeze(-1)
    wb_u = wb.unsqueeze(-1)
    term_a = torch.where(wa_u > 0.0, wa_u * out_a.float(), 0.0)
    term_b = torch.where(wb_u > 0.0, wb_u * out_b.float(), 0.0)
    merged_out = ((term_a + term_b) / safe_denom.unsqueeze(-1)).to(out_a.dtype)
    merged_lse_nat = torch.where(
        any_pos,
        torch.full_like(base, float("inf")),
        torch.where(
            denom > 0.0,
            base + torch.log(safe_denom),
            torch.full_like(base, float("-inf")),
        ),
    )
    merged_lse = merged_lse_nat / ln2 if lse_base2 else merged_lse_nat
    return merged_out, merged_lse


def combine_dcp_attention(
    partials: torch.Tensor,
    lses: torch.Tensor,
    *,
    lse_base2: bool = False,
) -> torch.Tensor:
    """Exact log-sum-exp combine of ``[W, rows, heads, dim]`` partial outputs and ``[W, rows, heads]`` LSEs."""
    ln2 = math.log(2.0)
    lse_nat = lses.float() * ln2 if lse_base2 else lses.float()
    pos_inf = torch.isposinf(lse_nat)
    any_pos = pos_inf.any(dim=0, keepdim=True)
    is_fin = torch.isfinite(lse_nat)
    fin_lse = torch.where(is_fin, lse_nat, torch.full_like(lse_nat, float("-inf")))
    max_lse = fin_lse.max(dim=0, keepdim=True).values
    has_any = torch.isfinite(max_lse)
    safe_max = torch.where(has_any, max_lse, torch.zeros_like(max_lse))
    fin_weights = torch.exp(fin_lse - safe_max)
    weights = torch.where(any_pos, pos_inf.to(lse_nat.dtype), fin_weights)
    total = weights.sum(dim=0, keepdim=True)
    safe_total = torch.where(total > 0.0, total, torch.ones_like(total))
    w_u = weights.unsqueeze(-1)
    weighted = torch.where(w_u > 0.0, partials.float() * w_u, 0.0)
    combined = weighted.sum(dim=0) / safe_total.squeeze(0).unsqueeze(-1)
    return torch.where(
        total.squeeze(0).unsqueeze(-1) > 0.0, combined, torch.zeros_like(combined)
    ).to(partials.dtype)
