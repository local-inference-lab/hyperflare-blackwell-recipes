# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Ling-3.3-flash Compressed Sparse Attention (CSA) 4x weighted-pooling indexer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllGather
from hyperflare_recipes.components.fp8_indexer import (
    PreparedFP8Indexer,
    write_fp8_index_keys,
)
from hyperflare_recipes.components.linear import UnquantizedProjection
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena

from .dcp import (
    POOL_TOPK,
    ContextParallel,
    ContextShards,
    expand_selected_pools_to_local_slots,
    merge_dcp_candidates,
    pack_candidate_words,
    pack_candidates,
    unpack_candidate_words,
)
from .config import CSA_COMPRESS_RATIO, CSA_INDEX_HEAD_DIM, CSA_INDEX_HEADS
from .rotary import BailingRotary, rotate_leading_interleaved
from .state import CSAIndexState, StepMetadata, shared_decl

_SELECT_ROWS = 512
_PREFILL_RECORDS_PER_CALL = 131072


@weight_container(
    (
        "wq_b",
        "wk",
        "wk_gate",
        "wk_gate_ape",
        "k_norm_weight",
        "k_norm_bias",
        "weights_proj",
    )
)
@dataclass(frozen=True)
class CSAIndexerWeights:
    """Replicated BF16 weights of one Ling-3.3-flash ``BailingCSAIndexer`` layer."""

    wq_b: torch.Tensor  # [32 * 128, 1536] BF16
    wk: torch.Tensor  # [128, 4096] BF16
    wk_gate: torch.Tensor  # [128, 4096] BF16
    wk_gate_ape: torch.Tensor  # [4, 128] BF16
    k_norm_weight: torch.Tensor  # [128] BF16
    k_norm_bias: torch.Tensor  # [128] BF16
    weights_proj: torch.Tensor  # [32, 4096] BF16


def _pool_and_rotate_blocks(
    raw_blocks: torch.Tensor,
    gate_blocks: torch.Tensor,
    wk_gate_ape: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    start_positions: torch.Tensor,
    rotary: BailingRotary,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pool ``[B, 4, 128]`` CSA blocks -> LayerNorm -> leading-64 interleaved RoPE using first-token position.

    Matches ``BailingCSAIndexer.forward`` in ``modeling_bailing_moe_v3_3.py``:
      1. ``weights = softmax(gate_blocks + wk_gate_ape, dim=1)`` (across the 4 tokens in each block)
      2. ``k_pooled = sum(raw_blocks * weights, dim=1)`` -> ``[B, 128]``
      3. ``k_normed = LayerNorm(k_pooled, eps=1e-6)``
      4. Leading ``64`` dims rotated with interleaved RoPE at ``start_positions`` (the block's first token).
    """
    dtype = raw_blocks.dtype
    scores = gate_blocks.float() + wk_gate_ape.float().unsqueeze(0)
    weights = torch.softmax(scores, dim=1)
    pooled = (raw_blocks.float() * weights).sum(dim=1).to(dtype)
    normed = F.layer_norm(
        pooled,
        (CSA_INDEX_HEAD_DIM,),
        k_norm_weight,
        k_norm_bias,
        eps,
    )
    pos_1d = start_positions[:, 0] if start_positions.ndim == 2 else start_positions
    cos, sin = rotary.cos_sin(pos_1d, dtype=dtype)
    rotated = rotate_leading_interleaved(
        normed.unsqueeze(1), cos, sin, rotary.rotary_dim
    ).squeeze(1)
    return rotated


class PreparedLingCSAIndexer:
    """Prepared Ling-3.3-flash C4 weighted-pooling FP8 indexer reusing ``PreparedFP8Indexer``."""

    def __init__(
        self,
        weights: CSAIndexerWeights,
        source: torch.Tensor,
        q_lora: torch.Tensor,
        state: CSAIndexState,
        metadata: StepMetadata,
        rotary: BailingRotary,
        *,
        mode: str,
        shards: ContextShards,
        dcp: ContextParallel | None = None,
        pool_topk: int = POOL_TOPK,
        eps: float = 1e-6,
        session,
        name: str,
        workspace: ScratchArena | None = None,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(
                f"PreparedLingCSAIndexer mode must be 'prefill' or 'decode', got {mode!r}"
            )
        rows = source.shape[0]
        device = source.device
        max_pages = metadata.block_table.shape[1]

        self.weights = weights
        self.state = state
        self.rotary = rotary
        self.mode = mode
        self.shards = shards
        self.dcp = dcp
        self.pool_topk = int(pool_topk)
        self.eps = float(eps)

        q_decl = shared_decl(
            session,
            "indexer.0",
            (rows, CSA_INDEX_HEADS * CSA_INDEX_HEAD_DIM),
            torch.bfloat16,
            device,
        )
        wk_decl = shared_decl(
            session, "indexer.1", (rows, CSA_INDEX_HEAD_DIM), torch.bfloat16, device
        )
        wkg_decl = shared_decl(
            session, "indexer.2", (rows, CSA_INDEX_HEAD_DIM), torch.bfloat16, device
        )
        w_decl = shared_decl(
            session, "indexer.3", (rows, CSA_INDEX_HEADS), torch.bfloat16, device
        )

        self.wq_b = UnquantizedProjection(
            q_lora, weights.wq_b, q_decl, session=session, name=f"{name}.wq_b"
        ).functional(session=session)
        self.wk = UnquantizedProjection(
            source, weights.wk, wk_decl, session=session, name=f"{name}.wk"
        ).functional(session=session)
        self.wk_gate = UnquantizedProjection(
            source, weights.wk_gate, wkg_decl, session=session, name=f"{name}.wk_gate"
        ).functional(session=session)
        self.weights_proj = UnquantizedProjection(
            source,
            weights.weights_proj,
            w_decl,
            session=session,
            name=f"{name}.weights_proj",
        ).functional(session=session)

        select_step = _SELECT_ROWS if mode == "prefill" else rows
        self._slices = tuple(
            (start, min(start + select_step, rows))
            for start in range(0, rows, select_step)
        )
        q_decl_3d = q_decl.view(rows, CSA_INDEX_HEADS, CSA_INDEX_HEAD_DIM)
        flat_cache_decl = state.cache.view(state.cache.shape[0], -1)
        self.selectors = tuple(
            PreparedFP8Indexer(
                q_decl_3d[start:end],
                w_decl[start:end],
                flat_cache_decl,
                (
                    shared_decl(
                        session,
                        "indexer.4.prefill",
                        (1, max_pages),
                        torch.int32,
                        device,
                    ).expand(end - start, -1)
                    if mode == "prefill"
                    else shared_decl(
                        session,
                        f"indexer.4.{end - start}",
                        (end - start, max_pages),
                        torch.int32,
                        device,
                    )
                ),
                shared_decl(
                    session,
                    f"indexer.5.{end - start}",
                    (end - start,),
                    torch.int32,
                    device,
                ),
                None,
                shared_decl(
                    session,
                    f"indexer.6.{end - start}",
                    (end - start, self.pool_topk),
                    torch.int32,
                    device,
                ),
                mode=mode,
                session=session,
                name=f"{name}.select"
                if len(self._slices) == 1
                else f"{name}.select{start}",
                workspace=workspace,
                prefill_records_per_call=_PREFILL_RECORDS_PER_CALL
                if mode == "prefill"
                else None,
                topk=self.pool_topk,
                scores=(
                    shared_decl(
                        session,
                        f"indexer.7.{end - start}",
                        (end - start, self.pool_topk),
                        torch.float32,
                        device,
                    )
                    if shards.world > 1
                    else None
                ),
                head_weight_scale=1.0,
                hadamard=False,
                key_power_of_two=False,
            ).functional(session=session)
            for start, end in self._slices
        )

        self.candidate_gather = None
        self._candidate_transport_world = shards.world
        self._candidate_subgroup_ranks = None
        if dcp is not None and shards.world > 1 and dcp.candidates is not None:
            transport_world = getattr(dcp.candidates, "world_size", shards.world)
            if dcp.remote and transport_world > shards.world:
                if (
                    dcp.subgroup_ranks is None
                    or dcp.subgroup_ranks.shape != (shards.world,)
                    or dcp.subgroup_ranks.dtype != torch.int64
                ):
                    raise ValueError(
                        "multi-host subgroup DCP indexer requires a 1D int64 subgroup_ranks tensor"
                    )
                self._candidate_transport_world = int(transport_world)
                self._candidate_subgroup_ranks = dcp.subgroup_ranks
            send_decl = shared_decl(
                session, "indexer.8", (rows, self.pool_topk * 2), torch.float32, device
            )
            recv_decl = shared_decl(
                session,
                "indexer.9",
                (rows, self._candidate_transport_world * self.pool_topk * 2),
                torch.float32,
                device,
            )
            self.candidate_gather = PreparedAllGather(
                send_decl,
                recv_decl,
                runtime=dcp.candidates,
                session=session,
                coordinator=dcp.coordinator,
                name=f"{name}.gather_candidates",
            ).functional(session=session)

    def _update_pools(
        self,
        raw_k: torch.Tensor,
        gate_k: torch.Tensor,
        metadata: StepMetadata,
    ) -> None:
        """Buffer tokens in per-sequence tails and flush every completed 4-token CSA block to FP8 cache.

        Both decode and prefill paths are 100% vectorized with zero host syncs
        (no ``.item()``, no Python loops over sequences, no data-dependent
        control flow), so both modes are ``make_fx``-traceable and
        CUDA-graph-capturable. Row 0 of ``state.tail`` is reserved as the
        inactive null sink (active rows require ``state_slots > 0``).
        """
        positions = metadata.positions
        requests = metadata.requests
        state_slots = metadata.state_slots
        block_table = metadata.block_table
        device = raw_k.device
        tokens = raw_k.shape[0]

        pos3 = positions[:, None].expand(tokens, 3)

        req_idx = requests.long().clamp(0, state_slots.shape[0] - 1)
        row_slots = state_slots[req_idx]
        live = (positions >= 0) & (row_slots > 0)
        safe_slots = torch.where(live, row_slots, 0)
        sub_idx = (positions % CSA_COMPRESS_RATIO).clamp(0, CSA_COMPRESS_RATIO - 1)
        pool_ids = (positions // CSA_COMPRESS_RATIO).clamp_min(0)
        raw_phys = self.shards.pool_slots(pool_ids, block_table, requests=req_idx)
        phys_slots = torch.where(
            live & (sub_idx == (CSA_COMPRESS_RATIO - 1)), raw_phys, -1
        )

        if self.mode == "decode":
            self.state.tail[safe_slots, 0, sub_idx] = raw_k
            self.state.tail[safe_slots, 1, sub_idx] = gate_k
            self.state.tail_positions[safe_slots, sub_idx] = pos3

            raw_blk = self.state.tail[safe_slots, 0]
            gate_blk = self.state.tail[safe_slots, 1]
            start_pos = self.state.tail_positions[safe_slots, 0]
            keys = _pool_and_rotate_blocks(
                raw_blk,
                gate_blk,
                self.weights.wk_gate_ape,
                self.weights.k_norm_weight,
                self.weights.k_norm_bias,
                start_pos,
                self.rotary,
                self.eps,
            )
            write_fp8_index_keys(
                keys.contiguous(),
                phys_slots.to(torch.int64),
                self.state.cache,
                hadamard=False,
                power_of_two=False,
            )
            return

        # Vectorized prefill path: reconstruct every candidate block [k=0,1,2,3] ending at token i,
        # seamlessly reading carry-over tokens from state.tail when a block began in a prior chunk.
        idx = torch.arange(tokens, dtype=torch.int64, device=device)
        raw_slots_list: list[torch.Tensor] = []
        gate_slots_list: list[torch.Tensor] = []
        start_pos: torch.Tensor | None = None
        for k in range(CSA_COMPRESS_RATIO - 1):
            delta = (CSA_COMPRESS_RATIO - 1) - k
            src_idx = (idx - delta).clamp_min(0)
            from_chunk = (
                (idx >= delta)
                & (requests[src_idx] == requests)
                & (positions[src_idx] == positions - delta)
            )
            raw_slots_list.append(
                torch.where(
                    from_chunk[:, None],
                    raw_k[src_idx],
                    self.state.tail[safe_slots, 0, k],
                )
            )
            gate_slots_list.append(
                torch.where(
                    from_chunk[:, None],
                    gate_k[src_idx],
                    self.state.tail[safe_slots, 1, k],
                )
            )
            if k == 0:
                start_pos = torch.where(
                    from_chunk[:, None],
                    pos3[src_idx],
                    self.state.tail_positions[safe_slots, 0],
                )
        raw_slots_list.append(raw_k)
        gate_slots_list.append(gate_k)
        assert start_pos is not None

        raw_blk = torch.stack(raw_slots_list, dim=1)  # [T, 4, 128]
        gate_blk = torch.stack(gate_slots_list, dim=1)  # [T, 4, 128]
        keys = _pool_and_rotate_blocks(
            raw_blk,
            gate_blk,
            self.weights.wk_gate_ape,
            self.weights.k_norm_weight,
            self.weights.k_norm_bias,
            start_pos,
            self.rotary,
            self.eps,
        )
        write_fp8_index_keys(
            keys.contiguous(),
            phys_slots.to(torch.int64),
            self.state.cache,
            hadamard=False,
            power_of_two=False,
        )

        # Scatter each sequence's final incomplete block (0..3 tokens) into state.tail (zero host sync).
        seq_starts = metadata.query_start_loc[:-1]
        seq_ends_excl = metadata.query_start_loc[1:]
        seq_nonempty = seq_ends_excl > seq_starts
        seq_last_idx = (seq_ends_excl - 1).clamp(0, max(tokens - 1, 0)).long()
        seq_last_pos = torch.where(seq_nonempty, positions[seq_last_idx], -1)
        tok_last_pos = seq_last_pos[req_idx]
        is_trailing = (
            live
            & (tok_last_pos >= 0)
            & ((tok_last_pos % CSA_COMPRESS_RATIO) < (CSA_COMPRESS_RATIO - 1))
            & (
                (positions // CSA_COMPRESS_RATIO)
                == (tok_last_pos // CSA_COMPRESS_RATIO)
            )
        )
        tail_slot = torch.where(is_trailing, row_slots, 0)
        self.state.tail[tail_slot, 0, sub_idx] = raw_k
        self.state.tail[tail_slot, 1, sub_idx] = gate_k
        self.state.tail_positions[tail_slot, sub_idx] = pos3

    def select_pools(
        self,
        source: torch.Tensor,
        q_lora: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        metadata: StepMetadata,
    ) -> torch.Tensor:
        """Update C4 index cache and return ``selected_pools [T, pool_topk]``."""
        rows = source.shape[0]
        raw_k = self.wk(source)
        gate_k = self.wk_gate(source)
        self._update_pools(raw_k, gate_k, metadata)

        queries = self.wq_b(q_lora).view(rows, CSA_INDEX_HEADS, CSA_INDEX_HEAD_DIM)
        queries = rotate_leading_interleaved(
            queries, cos, sin, self.rotary.rotary_dim
        ).contiguous()
        weights = self.weights_proj(source)

        if metadata.block_table.shape[0] == 1:
            token_tables = metadata.block_table[:1].expand(rows, -1)
        elif metadata.token_block_table is not None:
            token_tables = metadata.token_block_table.contiguous()
        else:
            token_tables = metadata.block_table[metadata.requests.long()].contiguous()
        total_complete_pools = (
            (metadata.positions + 1).clamp_min(0) // CSA_COMPRESS_RATIO
        ).to(torch.int64)
        local_pool_lengths = self.shards.local_pools(total_complete_pools).to(
            torch.int32
        )
        local_pool_lengths = torch.where(metadata.positions >= 0, local_pool_lengths, 0)

        flat_cache = self.state.cache.view(self.state.cache.shape[0], -1)
        if len(self._slices) == 1:
            result = self.selectors[0](
                queries,
                weights,
                token_tables,
                local_pool_lengths,
                None,
                cache=flat_cache,
            )
            if self.shards.world > 1:
                local_pools, local_scores = result
            else:
                selected_pools = result
        else:
            pool_chunks: list[torch.Tensor] = []
            score_chunks: list[torch.Tensor] = []
            for (start, end), selector in zip(
                self._slices, self.selectors, strict=True
            ):
                chunk_res = selector(
                    queries[start:end],
                    weights[start:end],
                    token_tables[start:end],
                    local_pool_lengths[start:end],
                    None,
                    cache=flat_cache,
                )
                if self.shards.world > 1:
                    pool_chunks.append(chunk_res[0])
                    score_chunks.append(chunk_res[1])
                else:
                    pool_chunks.append(chunk_res)
            if self.shards.world > 1:
                local_pools = torch.cat(pool_chunks, dim=0)
                local_scores = torch.cat(score_chunks, dim=0)
            else:
                selected_pools = torch.cat(pool_chunks, dim=0)

        if self.shards.world > 1:
            global_pools, global_scores = pack_candidates(
                local_pools, local_scores, self.shards
            )
            if self.candidate_gather is None:
                raise ValueError(
                    "DCP > 1 CSA indexing requires a ContextParallel candidate gather runtime"
                )
            packed = pack_candidate_words(global_pools, global_scores)
            gathered = self.candidate_gather(packed)
            if self._candidate_subgroup_ranks is not None:
                gathered = (
                    gathered.view(rows, self._candidate_transport_world, self.pool_topk * 2)
                    .index_select(1, self._candidate_subgroup_ranks)
                    .reshape(rows, self.shards.world * self.pool_topk * 2)
                )
            all_pools, all_scores = unpack_candidate_words(
                gathered, dcp_world=self.shards.world, pool_topk=self.pool_topk
            )
            selected_pools = merge_dcp_candidates(
                all_pools, all_scores, topk=self.pool_topk
            )
        return selected_pools

    def __call__(
        self,
        source: torch.Tensor,
        q_lora: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        metadata: StepMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update C4 index cache and return ``(selected_slots [T, 2051], selected_lengths [T])``."""
        selected_pools = self.select_pools(source, q_lora, cos, sin, metadata)
        return expand_selected_pools_to_local_slots(
            selected_pools,
            metadata.positions,
            metadata.block_table,
            self.shards,
            pool_topk=self.pool_topk,
            requests=metadata.requests,
        )
