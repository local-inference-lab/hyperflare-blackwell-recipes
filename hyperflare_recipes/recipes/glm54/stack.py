# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Complete GLM-5.4 looped text forward (prelude, 2-cycle damped loop with SWA staging, coda, head)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl
from b12x.attention._shared.mrope import compute_inv_freq
from b12x.comm import pcie
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    _collective_reserve_sms,
    order_barrier,
)
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.loop_gate import PreparedLoopDampGate
from hyperflare_recipes.components.mlp import MLPScratch
from hyperflare_recipes.components.moe import slice_valid_tokens
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.swa_slot_builder import PreparedSwaSlotBuilder
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import warmup_triton

from .contract import INDEX_RECORD_BYTES, LATENT_RECORD_BYTES, LOOP_SWA_WINDOW, PAGE_RECORDS, VOCABULARY
from .dcp import (
    build_dcp_chunk_swa_slots_op,
    build_dcp_swa_indices,
    gather_current_latents_op,
    scatter_current_latents_op,
)
from .decoder import (
    DEFAULT_DENSE_INTERMEDIATE_SIZE,
    LayerScratch,
    PreparedGlm54DecoderLayer,
    collect_attention_plans,
    fused_add_rms_norm,
    warmup_glm54_add_rms_norm,
)
from .indexer import IndexMetadata, _validate_active_width, compute_active_width
from .mla import HIDDEN_SIZE, NUM_HEADS, QK_ROPE_HEAD_DIM, MLAScratch, _projection_activation_mode
from .model import Glm54Config, Glm54TextConfig
from .moe import MoeScratch
from .state import DecoderMetadata, DecoderState, resolve_page_geometry
from .weights import ModelWeights, MoEWeights

_RECORD_U64 = LATENT_RECORD_BYTES // 8
_BLOCK_U64 = 128
_SWA_STAGE_LAUNCH_OPTIONS: dict[str, int] = {
    "num_warps": 4,
    "num_ctas": 1,
    "num_stages": 2,
}


def _resolve_text_config(config: Glm54Config | Glm54TextConfig) -> Glm54TextConfig:
    if isinstance(config, Glm54Config):
        return config.text_config
    if isinstance(config, Glm54TextConfig):
        return config
    raise TypeError(f"expected Glm54Config or Glm54TextConfig, got {type(config).__name__}")


def _chunk_swa_blocks(sequences: int, tokens: int, window_size: int, block_size: int) -> int:
    """Return ``block_size``-record block count for transient cycle-1 ring-SWA chunk staging."""
    slots = sequences * window_size + tokens
    return (slots + block_size - 1) // block_size


def _prefill_pipelined(mode: str, tokens: int, shard: TensorParallelShard, runtime, workspace, steering) -> bool:
    """Enable 2-microbatch ping-pong prefill overlap over PCIe DMA AllReduce."""
    if (
        mode != "prefill"
        or steering is not None
        or runtime is None
        or not isinstance(runtime, pcie.DmaAllReduce)
        or not isinstance(workspace, ScratchArena)
        or not workspace.overlap
        or shard.world_size < 2
    ):
        return False
    if tokens < 4 * DMA_PREFILL_TOKENS or tokens % (2 * shard.world_size * 8) != 0:
        return False
    return (tokens // 2) >= DMA_PREFILL_TOKENS


def _split_index_metadata(indexed: IndexMetadata, half: int) -> tuple[IndexMetadata, IndexMetadata]:
    """Split prefill IndexMetadata into causal halves ``[0:half]`` and ``[half:2*half]``."""
    pos_a = indexed.positions[:half]
    pos_b = indexed.positions[half:]
    mrope_a = indexed.mrope_positions[:, :half].contiguous()
    mrope_b = indexed.mrope_positions[:, half:].contiguous()
    num_a = slice_valid_tokens(indexed.num_tokens, 0, half)
    num_b = slice_valid_tokens(indexed.num_tokens, half, half)
    meta_a = IndexMetadata(
        positions=pos_a,
        mrope_positions=mrope_a,
        token_slots=indexed.token_slots[:half],
        swa_token_slots=indexed.swa_token_slots[:half],
        requests=indexed.requests[:half],
        state_slots=indexed.state_slots,
        query_start_loc=indexed.query_start_loc,
        block_table=indexed.block_table,
        swa_block_table=indexed.swa_block_table,
        num_tokens=num_a,
        num_seqs=indexed.num_seqs,
        active_width=compute_active_width(pos_a),
    )
    meta_b = IndexMetadata(
        positions=pos_b,
        mrope_positions=mrope_b,
        token_slots=indexed.token_slots[half:],
        swa_token_slots=indexed.swa_token_slots[half:],
        requests=indexed.requests[half:],
        state_slots=indexed.state_slots,
        query_start_loc=indexed.query_start_loc,
        block_table=indexed.block_table,
        swa_block_table=indexed.swa_block_table,
        num_tokens=num_b,
        num_seqs=indexed.num_seqs,
        active_width=compute_active_width(pos_b),
    )
    return meta_a, meta_b


@triton.jit(do_not_specialize=("num_seqs", "total_tokens", "window_size", "out_indices_stride"))
def _build_chunk_swa_slots_kernel(
    positions_ptr,
    requests_ptr,
    query_start_loc_ptr,
    out_slots_ptr,
    out_indices_ptr,
    out_lengths_ptr,
    num_seqs,
    total_tokens,
    window_size,
    out_indices_stride,
    BLOCK_W: tl.constexpr,
):
    """Build contiguous transient chunk-SWA write slots and causal window indices per token."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK_W)
    out_mask = k < window_size
    idx_row = out_indices_ptr + t * out_indices_stride

    pos = tl.load(positions_ptr + t).to(tl.int64)
    req = tl.load(requests_ptr + t).to(tl.int64)
    active = (pos >= 0) & (req >= 0) & (req < num_seqs)
    if not active:
        tl.store(out_slots_ptr + t, tl.full((), -1, dtype=tl.int64))
        tl.store(out_lengths_ptr + t, tl.zeros((), dtype=tl.int32))
        tl.store(idx_row + k, tl.full((BLOCK_W,), -1, dtype=tl.int32), mask=out_mask)
        return

    q_start = tl.load(query_start_loc_ptr + req).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + req + 1).to(tl.int64)
    in_seq = (t >= q_start) & (t < q_end) & (q_start >= 0) & (q_start < total_tokens)
    if not in_seq:
        tl.store(out_slots_ptr + t, tl.full((), -1, dtype=tl.int64))
        tl.store(out_lengths_ptr + t, tl.zeros((), dtype=tl.int32))
        tl.store(idx_row + k, tl.full((BLOCK_W,), -1, dtype=tl.int32), mask=out_mask)
        return

    start_pos = tl.load(positions_ptr + q_start).to(tl.int64)
    prior_base = req * window_size
    chunk_base = num_seqs * window_size
    prior_start_pos = tl.maximum(start_pos - window_size, 0)

    tl.store(out_slots_ptr + t, chunk_base + t)

    win_start = tl.maximum(pos - window_size + 1, 0)
    count = (pos - win_start + 1).to(tl.int32)
    valid_k = k < count
    p = win_start + k.to(tl.int64)

    is_prior = p < start_pos
    prior_slot = prior_base + (p - prior_start_pos)
    chunk_slot = chunk_base + q_start + (p - start_pos)
    slot = tl.where(valid_k, tl.where(is_prior, prior_slot, chunk_slot), -1).to(tl.int32)

    tl.store(idx_row + k, slot, mask=out_mask)
    tl.store(out_lengths_ptr + t, count)


@triton.jit(do_not_specialize=("total_tokens", "window_size", "ring_row_stride_u64"))
def _stage_swa_prior_kernel(
    ring_cache_u64_ptr,
    chunk_cache_u64_ptr,
    positions_ptr,
    query_start_loc_ptr,
    state_slots_ptr,
    memory_capacity_ptr,
    total_tokens,
    window_size,
    ring_row_stride_u64,
    RECORD_U64: tl.constexpr,
    BLOCK_U64: tl.constexpr,
):
    """Copy each active request's pre-chunk SWA ring records into contiguous prior slots."""
    req = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    q_start = tl.load(query_start_loc_ptr + req).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + req + 1).to(tl.int64)
    seq_len = q_end - q_start
    state_slot = tl.load(state_slots_ptr + req).to(tl.int64)
    state_limit = tl.load(memory_capacity_ptr).to(tl.int64)
    if (
        (seq_len <= 0)
        | (q_start < 0)
        | (q_start >= total_tokens)
        | (state_slot <= 0)
        | (state_slot >= state_limit)
    ):
        return

    start_pos = tl.load(positions_ptr + q_start).to(tl.int64)
    prior_count = tl.minimum(start_pos, window_size)
    if (start_pos <= 0) | (j >= prior_count):
        return

    prior_start_pos = tl.maximum(start_pos - window_size, 0)
    p = prior_start_pos + j
    src_base = state_slot * ring_row_stride_u64 + (p % window_size) * RECORD_U64
    dst_slot = req * window_size + j
    offs = tl.arange(0, BLOCK_U64)
    mask = offs < RECORD_U64
    vals = tl.load(
        ring_cache_u64_ptr + src_base + offs,
        mask=mask,
        other=0,
        eviction_policy="evict_first",
    )
    tl.store(chunk_cache_u64_ptr + dst_slot * RECORD_U64 + offs, vals, mask=mask)


@triton.jit(do_not_specialize=("num_seqs", "total_tokens", "window_size", "ring_row_stride_u64"))
def _commit_swa_ring_kernel(
    chunk_cache_u64_ptr,
    ring_cache_u64_ptr,
    positions_ptr,
    query_start_loc_ptr,
    state_slots_ptr,
    memory_capacity_ptr,
    num_seqs,
    total_tokens,
    window_size,
    ring_row_stride_u64,
    RECORD_U64: tl.constexpr,
    BLOCK_U64: tl.constexpr,
):
    """Commit the trailing ``min(window_size, seq_len)`` chunk records back into the SWA ring."""
    req = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    q_start = tl.load(query_start_loc_ptr + req).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + req + 1).to(tl.int64)
    seq_len = q_end - q_start
    state_slot = tl.load(state_slots_ptr + req).to(tl.int64)
    state_limit = tl.load(memory_capacity_ptr).to(tl.int64)
    if (
        (seq_len <= 0)
        | (q_start < 0)
        | (q_start >= total_tokens)
        | (state_slot <= 0)
        | (state_slot >= state_limit)
    ):
        return

    start_pos = tl.load(positions_ptr + q_start).to(tl.int64)
    if start_pos < 0:
        return
    commit_count = tl.minimum(seq_len, window_size)
    if j >= commit_count:
        return

    local_idx = (seq_len - commit_count) + j
    p = start_pos + local_idx
    src_slot = num_seqs * window_size + q_start + local_idx
    dst_base = state_slot * ring_row_stride_u64 + (p % window_size) * RECORD_U64
    offs = tl.arange(0, BLOCK_U64)
    mask = offs < RECORD_U64
    vals = tl.load(
        chunk_cache_u64_ptr + src_slot * RECORD_U64 + offs,
        mask=mask,
        other=0,
        eviction_policy="evict_first",
    )
    tl.store(
        ring_cache_u64_ptr + dst_base + offs,
        vals,
        mask=mask,
        eviction_policy="evict_first",
    )


@triton.jit(do_not_specialize=("total_tokens", "window_size", "ring_row_stride_u64"))
def _commit_spec_swa_ring_kernel(
    records_u64_ptr,
    ring_cache_u64_ptr,
    positions_ptr,
    query_start_loc_ptr,
    state_slots_ptr,
    emitted_counts_ptr,
    memory_capacity_ptr,
    total_tokens,
    window_size,
    ring_row_stride_u64,
    RECORD_U64: tl.constexpr,
    BLOCK_U64: tl.constexpr,
):
    """Commit only accepted speculative verification records into each request's SWA ring."""
    req = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64)
    q_start = tl.load(query_start_loc_ptr + req).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + req + 1).to(tl.int64)
    seq_len = q_end - q_start
    emitted = tl.load(emitted_counts_ptr + req).to(tl.int64)
    count = tl.minimum(emitted, seq_len)
    state_slot = tl.load(state_slots_ptr + req).to(tl.int64)
    state_limit = tl.load(memory_capacity_ptr).to(tl.int64)
    if (
        (count <= 0)
        | (col >= count)
        | (q_start < 0)
        | (q_start >= total_tokens)
        | (state_slot <= 0)
        | (state_slot >= state_limit)
    ):
        return

    src_idx = q_start + col
    if src_idx >= total_tokens:
        return
    pos = tl.load(positions_ptr + src_idx).to(tl.int64)
    if pos < 0:
        return
    dst_base = state_slot * ring_row_stride_u64 + (pos % window_size) * RECORD_U64
    offs = tl.arange(0, BLOCK_U64)
    mask = offs < RECORD_U64
    vals = tl.load(
        records_u64_ptr + src_idx * RECORD_U64 + offs,
        mask=mask,
        other=0,
        eviction_policy="evict_first",
    )
    tl.store(
        ring_cache_u64_ptr + dst_base + offs,
        vals,
        mask=mask,
        eviction_policy="evict_first",
    )


@triton.jit(do_not_specialize=("total_tokens", "window_size", "ring_row_stride_u64"))
def _commit_spec_swa_ring_batched_kernel(
    records_u64_ptr,
    ring_base_u64_ptr,
    ring_layer_offsets_u64_ptr,
    positions_ptr,
    query_start_loc_ptr,
    state_slots_ptr,
    emitted_counts_ptr,
    memory_capacity_ptr,
    total_tokens,
    window_size,
    ring_row_stride_u64,
    RECORD_U64: tl.constexpr,
    BLOCK_U64: tl.constexpr,
):
    """Commit one accepted record per layer, request and verification column.

    Uses a GLM-5.4-local kernel rather than ``PreparedRingCommit`` because
    speculative verification indexes ragged ``query_start_loc`` spans and
    per-token ``positions``, bounds-checks dynamic ``memory_capacity[0]`` and
    ``total_tokens``, and streams 656-byte latent records as vectorized
    ``int64`` transfers with ``evict_first`` while
    ``PreparedGlm54Stack.commit_swa_records`` retains an independent-storage
    fallback.
    """
    layer = tl.program_id(0).to(tl.int64)
    req = tl.program_id(1).to(tl.int64)
    col = tl.program_id(2).to(tl.int64)
    q_start = tl.load(query_start_loc_ptr + req).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + req + 1).to(tl.int64)
    seq_len = q_end - q_start
    emitted = tl.load(emitted_counts_ptr + req).to(tl.int64)
    count = tl.minimum(emitted, seq_len)
    state_slot = tl.load(state_slots_ptr + req).to(tl.int64)
    state_limit = tl.load(memory_capacity_ptr).to(tl.int64)
    if (
        (count <= 0)
        | (col >= count)
        | (q_start < 0)
        | (q_start >= total_tokens)
        | (state_slot <= 0)
        | (state_slot >= state_limit)
    ):
        return

    src_idx = q_start + col
    if src_idx >= total_tokens:
        return
    pos = tl.load(positions_ptr + src_idx).to(tl.int64)
    if pos < 0:
        return

    layer_off_u64 = tl.load(ring_layer_offsets_u64_ptr + layer).to(tl.int64)
    src_base = (layer * total_tokens + src_idx) * RECORD_U64
    dst_base = layer_off_u64 + state_slot * ring_row_stride_u64 + (pos % window_size) * RECORD_U64
    offs = tl.arange(0, BLOCK_U64)
    mask = offs < RECORD_U64
    vals = tl.load(
        records_u64_ptr + src_base + offs,
        mask=mask,
        other=0,
        eviction_policy="evict_first",
    )
    tl.store(
        ring_base_u64_ptr + dst_base + offs,
        vals,
        mask=mask,
        eviction_policy="evict_first",
    )


@torch.library.custom_op(
    "flare::glm54_build_chunk_swa_slots",
    mutates_args=("out_slots", "out_indices", "out_lengths"),
)
def _build_chunk_swa_slots_op(
    positions: torch.Tensor,
    requests: torch.Tensor,
    query_start_loc: torch.Tensor,
    out_slots: torch.Tensor,
    out_indices: torch.Tensor,
    out_lengths: torch.Tensor,
    window_size: int,
) -> None:
    total_tokens = int(positions.shape[0])
    num_seqs = int(query_start_loc.shape[0]) - 1
    if total_tokens == 0 or num_seqs <= 0:
        return
    block_w = max(16, int(triton.next_power_of_2(window_size)))
    with torch.cuda.device(positions.device):
        _build_chunk_swa_slots_kernel[(total_tokens,)](
            positions,
            requests,
            query_start_loc,
            out_slots,
            out_indices,
            out_lengths,
            num_seqs,
            total_tokens,
            window_size,
            out_indices.stride(0),
            BLOCK_W=block_w,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )


@_build_chunk_swa_slots_op.register_fake
def _build_chunk_swa_slots_fake(
    positions: torch.Tensor,
    requests: torch.Tensor,
    query_start_loc: torch.Tensor,
    out_slots: torch.Tensor,
    out_indices: torch.Tensor,
    out_lengths: torch.Tensor,
    window_size: int,
) -> None:
    pass


@torch.library.custom_op("flare::glm54_stage_swa_prior", mutates_args=("chunk_cache",))
def _stage_swa_prior_op(
    ring_cache: torch.Tensor,
    chunk_cache: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    memory_capacity: torch.Tensor,
    window_size: int,
) -> None:
    num_seqs = int(state_slots.shape[0])
    total_tokens = int(positions.shape[0])
    if num_seqs <= 0 or total_tokens == 0:
        return
    ring_u64 = ring_cache.view(torch.int64)
    with torch.cuda.device(ring_cache.device):
        _stage_swa_prior_kernel[(num_seqs, window_size)](
            ring_u64,
            chunk_cache.view(torch.int64),
            positions,
            query_start_loc,
            state_slots,
            memory_capacity,
            total_tokens,
            window_size,
            int(ring_u64.stride(0)),
            RECORD_U64=_RECORD_U64,
            BLOCK_U64=_BLOCK_U64,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )


@_stage_swa_prior_op.register_fake
def _stage_swa_prior_fake(
    ring_cache: torch.Tensor,
    chunk_cache: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    memory_capacity: torch.Tensor,
    window_size: int,
) -> None:
    pass


@torch.library.custom_op("flare::glm54_commit_swa_ring", mutates_args=("ring_cache",))
def _commit_swa_ring_op(
    chunk_cache: torch.Tensor,
    ring_cache: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    memory_capacity: torch.Tensor,
    window_size: int,
) -> None:
    num_seqs = int(state_slots.shape[0])
    total_tokens = int(positions.shape[0])
    if num_seqs <= 0 or total_tokens == 0:
        return
    ring_u64 = ring_cache.view(torch.int64)
    with torch.cuda.device(ring_cache.device):
        _commit_swa_ring_kernel[(num_seqs, window_size)](
            chunk_cache.view(torch.int64),
            ring_u64,
            positions,
            query_start_loc,
            state_slots,
            memory_capacity,
            num_seqs,
            total_tokens,
            window_size,
            int(ring_u64.stride(0)),
            RECORD_U64=_RECORD_U64,
            BLOCK_U64=_BLOCK_U64,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )


@_commit_swa_ring_op.register_fake
def _commit_swa_ring_fake(
    chunk_cache: torch.Tensor,
    ring_cache: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    memory_capacity: torch.Tensor,
    window_size: int,
) -> None:
    pass


@torch.library.custom_op("flare::glm54_commit_spec_swa_ring", mutates_args=("ring_cache",))
def _commit_spec_swa_ring_op(
    records: torch.Tensor,
    ring_cache: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    emitted_counts: torch.Tensor,
    memory_capacity: torch.Tensor,
    max_width: int,
    window_size: int,
) -> None:
    num_seqs = int(state_slots.shape[0])
    total_tokens = int(positions.shape[0])
    if num_seqs <= 0 or total_tokens == 0 or max_width <= 0:
        return
    ring_u64 = ring_cache.view(torch.int64)
    with torch.cuda.device(ring_cache.device):
        _commit_spec_swa_ring_kernel[(num_seqs, max_width)](
            records.view(torch.int64),
            ring_u64,
            positions,
            query_start_loc,
            state_slots,
            emitted_counts,
            memory_capacity,
            total_tokens,
            window_size,
            int(ring_u64.stride(0)),
            RECORD_U64=_RECORD_U64,
            BLOCK_U64=_BLOCK_U64,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )


@_commit_spec_swa_ring_op.register_fake
def _commit_spec_swa_ring_fake(
    records: torch.Tensor,
    ring_cache: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    emitted_counts: torch.Tensor,
    memory_capacity: torch.Tensor,
    max_width: int,
    window_size: int,
) -> None:
    pass


def _compute_shared_ring_layer_offsets_u64(ring_caches: Sequence[torch.Tensor]) -> tuple[int, ...] | None:
    """Return int64 element offsets from the first ring, or None when rings cannot share a batched launch."""
    if not ring_caches:
        return None
    first = ring_caches[0]
    if (
        first.ndim != 3
        or first.shape[0] == 0
        or first.shape[1] == 0
        or first.shape[2] != LATENT_RECORD_BYTES
        or first.stride(0) < first.shape[1] * LATENT_RECORD_BYTES
        or first.stride(0) % 8
        or first.stride(1) != LATENT_RECORD_BYTES
        or first.stride(2) != 1
    ):
        return None
    storage = first.untyped_storage()
    base_offset = first.storage_offset()
    offsets = []
    for ring in ring_caches:
        if (
            ring.dtype != torch.uint8
            or ring.device != first.device
            or ring.shape != first.shape
            or ring.stride() != first.stride()
            or ring.untyped_storage() is not storage
            or ring.storage_offset() % 8
        ):
            return None
        offsets.append((ring.storage_offset() - base_offset) // 8)
    min_gap_u64 = first.shape[1] * _RECORD_U64
    ordered = sorted(offsets)
    if any(b - a < min_gap_u64 for a, b in zip(ordered, ordered[1:])):
        return None
    if first.shape[0] > 1 and ordered[-1] - ordered[0] + min_gap_u64 > first.stride(0) // 8:
        return None
    return tuple(offsets)


@torch.library.custom_op("flare::glm54_commit_spec_swa_ring_batched", mutates_args=("ring_caches",))
def _commit_spec_swa_ring_batched_op(
    records: torch.Tensor,
    ring_caches: Sequence[torch.Tensor],
    ring_layer_offsets_u64: torch.Tensor,
    expected_offsets_u64: Sequence[int],
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    emitted_counts: torch.Tensor,
    memory_capacity: torch.Tensor,
    max_width: int,
    window_size: int,
) -> None:
    if (
        records.ndim != 3
        or records.dtype != torch.uint8
        or not records.is_contiguous()
        or records.storage_offset() % 8
        or records.shape[2] != LATENT_RECORD_BYTES
        or positions.shape != (records.shape[1],)
    ):
        raise ValueError("speculative SWA records must be contiguous uint8 [layers, tokens, record_bytes]")
    num_layers, total_tokens, _ = records.shape
    if len(ring_caches) != num_layers:
        raise ValueError("speculative SWA requires one ring per record layer")
    actual_offsets = _compute_shared_ring_layer_offsets_u64(ring_caches) if num_layers else ()
    if num_layers and (actual_offsets is None or ring_caches[0].device != records.device):
        raise ValueError("speculative SWA rings must share aligned uint8 storage and strides on the records device")
    if tuple(expected_offsets_u64) != actual_offsets:
        raise ValueError("speculative SWA ring offsets must match the bound ring layout")
    if window_size <= 0 or (num_layers and ring_caches[0].shape[1] < window_size) or max_width > window_size:
        raise ValueError("speculative SWA window must be positive, fit the ring, and cover max_width")
    if (
        ring_layer_offsets_u64.shape != (num_layers,)
        or ring_layer_offsets_u64.dtype != torch.int64
        or not ring_layer_offsets_u64.is_contiguous()
        or ring_layer_offsets_u64.device != records.device
    ):
        raise ValueError("speculative SWA requires one contiguous int64 offset per layer on the records device")
    num_seqs = state_slots.numel()
    if (
        state_slots.ndim != 1
        or query_start_loc.shape != (num_seqs + 1,)
        or emitted_counts.shape != (num_seqs,)
        or memory_capacity.numel() < 1
        or positions.dtype != torch.int64
        or state_slots.dtype != torch.int64
        or query_start_loc.dtype != torch.int32
        or emitted_counts.dtype != torch.int32
        or memory_capacity.dtype != torch.int64
        or any(
            t.device != records.device or not t.is_contiguous()
            for t in (positions, query_start_loc, state_slots, emitted_counts, memory_capacity)
        )
    ):
        raise ValueError("invalid speculative SWA request metadata")
    if not records.is_cuda:
        raise ValueError("speculative SWA records must be on CUDA")
    if num_layers == 0 or num_seqs <= 0 or total_tokens == 0 or max_width <= 0:
        return

    ring_base_u64 = ring_caches[0].view(torch.int64)
    with torch.cuda.device(records.device):
        _commit_spec_swa_ring_batched_kernel[(num_layers, num_seqs, max_width)](
            records.view(torch.int64),
            ring_base_u64,
            ring_layer_offsets_u64,
            positions,
            query_start_loc,
            state_slots,
            emitted_counts,
            memory_capacity,
            total_tokens,
            window_size,
            ring_base_u64.stride(0),
            RECORD_U64=_RECORD_U64,
            BLOCK_U64=_BLOCK_U64,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )


@_commit_spec_swa_ring_batched_op.register_fake
def _commit_spec_swa_ring_batched_fake(
    records: torch.Tensor,
    ring_caches: Sequence[torch.Tensor],
    ring_layer_offsets_u64: torch.Tensor,
    expected_offsets_u64: Sequence[int],
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    emitted_counts: torch.Tensor,
    memory_capacity: torch.Tensor,
    max_width: int,
    window_size: int,
) -> None:
    pass


def _warmup_ring_swa_staging(
    device: torch.device,
    *,
    window_size: int,
    include_spec_commit: bool,
) -> None:
    """Pre-compile ring-SWA chunk staging kernels so CUDA graph capture performs zero compilation."""
    block_w = max(16, int(triton.next_power_of_2(window_size)))
    positions = torch.zeros((1,), dtype=torch.int64, device=device)
    requests = torch.zeros((1,), dtype=torch.int32, device=device)
    query_start_loc = torch.zeros((2,), dtype=torch.int32, device=device)
    state_slots = torch.zeros((1,), dtype=torch.int64, device=device)
    memory_capacity = torch.zeros((2,), dtype=torch.int64, device=device)
    out_slots = torch.zeros((1,), dtype=torch.int64, device=device)
    out_indices = torch.zeros((1, window_size), dtype=torch.int32, device=device)
    out_lengths = torch.zeros((1,), dtype=torch.int32, device=device)
    ring_u64 = torch.zeros((1, window_size, _RECORD_U64), dtype=torch.int64, device=device)
    chunk_u64 = torch.zeros((1, window_size, _RECORD_U64), dtype=torch.int64, device=device)
    ring_row_stride_u64 = int(ring_u64.stride(0))

    with torch.cuda.device(device):
        warmup_triton(
            _build_chunk_swa_slots_kernel,
            (
                positions,
                requests,
                query_start_loc,
                out_slots,
                out_indices,
                out_lengths,
                1,
                1,
                window_size,
                out_indices.stride(0),
            ),
            (1,),
            BLOCK_W=block_w,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )
        warmup_triton(
            _stage_swa_prior_kernel,
            (
                ring_u64,
                chunk_u64,
                positions,
                query_start_loc,
                state_slots,
                memory_capacity,
                1,
                window_size,
                ring_row_stride_u64,
            ),
            (1, 1),
            RECORD_U64=_RECORD_U64,
            BLOCK_U64=_BLOCK_U64,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )
        warmup_triton(
            _commit_swa_ring_kernel,
            (
                chunk_u64,
                ring_u64,
                positions,
                query_start_loc,
                state_slots,
                memory_capacity,
                1,
                1,
                window_size,
                ring_row_stride_u64,
            ),
            (1, 1),
            RECORD_U64=_RECORD_U64,
            BLOCK_U64=_BLOCK_U64,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )
        if include_spec_commit:
            records_u64 = torch.zeros((1, _RECORD_U64), dtype=torch.int64, device=device)
            emitted = torch.zeros((1,), dtype=torch.int32, device=device)
            offsets_u64 = torch.zeros((1,), dtype=torch.int64, device=device)
            spec_args = (
                positions, query_start_loc, state_slots, emitted, memory_capacity, 1, window_size, ring_row_stride_u64
            )
            warmup_triton(
                _commit_spec_swa_ring_kernel,
                (records_u64, ring_u64, *spec_args),
                (1, 1),
                RECORD_U64=_RECORD_U64,
                BLOCK_U64=_BLOCK_U64,
                **_SWA_STAGE_LAUNCH_OPTIONS,
            )
            warmup_triton(
                _commit_spec_swa_ring_batched_kernel,
                (records_u64.unsqueeze(0), ring_u64, offsets_u64, *spec_args),
                (1, 1, 1),
                RECORD_U64=_RECORD_U64,
                BLOCK_U64=_BLOCK_U64,
                **_SWA_STAGE_LAUNCH_OPTIONS,
            )


@dataclass(frozen=True)
class DecoderScratch:
    """Declaration scratch shared across all GLM-5.4 decoder layers and vocabulary projection."""

    embedding: torch.Tensor
    residual: torch.Tensor
    normalized: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor
    mla: MLAScratch
    dense: MLPScratch
    moe: MoeScratch
    attention_output: torch.Tensor
    mlp_output: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        blocks: int,
        mode: str,
        device,
        *,
        shard: TensorParallelShard,
        sample_rows: int,
        page_tokens: int = PAGE_RECORDS,
        vocab_size: int = VOCABULARY,
        dense_intermediate_size: int = DEFAULT_DENSE_INTERMEDIATE_SIZE,
        loop_swa_window: int = LOOP_SWA_WINDOW,
        logit_rows: int | None = None,
        dcp_size: int = 1,
        empty: bool = False,
        buffers=None,
    ) -> DecoderScratch:
        if type(sample_rows) is not int or not 0 < sample_rows <= tokens:
            raise ValueError("GLM-5.4 sampling capacity must be positive and fit within token capacity")
        full_logit_rows = sample_rows if logit_rows is None else logit_rows
        if type(full_logit_rows) is not int or not 0 <= full_logit_rows <= sample_rows:
            raise ValueError("GLM-5.4 full-logit capacity must be nonnegative and fit within sampling capacity")
        if buffers is not None and empty:
            raise ValueError("GLM-5.4 decoder scratch cannot combine GraphBuffers with empty=True")
        alloc = torch.empty if empty else torch.zeros

        def buf(*shape: int) -> torch.Tensor:
            if buffers is not None:
                return buffers.zeros(shape, torch.bfloat16)
            return alloc(shape, dtype=torch.bfloat16, device=device)

        dense_first, dense_last = shard.partition(dense_intermediate_size, alignment=32)
        local_dense = dense_last - dense_first
        vocab_first, vocab_last = shard.padded_partition(vocab_size, alignment=64)
        local_vocab = vocab_last - vocab_first

        mla = MLAScratch.allocate(
            tokens,
            NUM_HEADS // shard.world_size,
            blocks,
            mode,
            device,
            page_tokens=page_tokens,
            loop_swa_window=loop_swa_window,
            has_indexer=True,
            has_swa=True,
            dcp_size=dcp_size,
            empty=empty,
            buffers=buffers,
        )
        dense = MLPScratch.allocate(tokens, HIDDEN_SIZE, local_dense, device, buffers=buffers)
        moe = MoeScratch.allocate(tokens, shard.world_size, device, buffers=buffers)
        local_logits = buf(sample_rows, local_vocab)
        logits = local_logits if full_logit_rows == 0 else buf(full_logit_rows, vocab_size)
        return cls(
            embedding=buf(tokens, HIDDEN_SIZE),
            residual=buf(tokens, HIDDEN_SIZE),
            normalized=buf(tokens, HIDDEN_SIZE),
            hidden=buf(sample_rows, HIDDEN_SIZE),
            local_logits=local_logits,
            logits=logits,
            mla=mla,
            dense=dense,
            moe=moe,
            attention_output=buf(tokens, HIDDEN_SIZE),
            mlp_output=buf(tokens, HIDDEN_SIZE),
        )

    def rows(self, tokens: int, mode: str, *, sample_rows: int) -> DecoderScratch:
        if type(tokens) is not int or not 0 < tokens <= self.embedding.shape[0]:
            raise ValueError("GLM-5.4 decoder rows exceed scratch capacity")
        if type(sample_rows) is not int or not 0 < sample_rows <= min(tokens, self.hidden.shape[0]):
            raise ValueError("GLM-5.4 sample rows exceed scratch capacity")
        logits = (
            self.local_logits[:sample_rows]
            if sample_rows > self.logits.shape[0]
            else self.logits[:sample_rows]
        )
        return DecoderScratch(
            embedding=self.embedding[:tokens],
            residual=self.residual[:tokens],
            normalized=self.normalized[:tokens],
            hidden=self.hidden[:sample_rows],
            local_logits=self.local_logits[:sample_rows],
            logits=logits,
            mla=self.mla.rows(tokens, mode),
            dense=self.dense.rows(tokens),
            moe=self.moe.rows(tokens),
            attention_output=self.attention_output[:tokens],
            mlp_output=self.mlp_output[:tokens],
        )

    def layer(self, *, sparse: bool) -> LayerScratch:
        return LayerScratch(
            residual=self.residual,
            normalized=self.normalized,
            attention=self.mla,
            attention_output=self.attention_output,
            mlp=self.moe if sparse else self.dense,
            mlp_output=self.mlp_output,
        )


class PreparedGlm54Stack:
    """Complete GLM-5.4 looped text stack for one tensor-parallel rank.

    Executes the exact ``prelude + 2 * loop_layers + coda`` effective-layer
    forward parameterized from ``config.text_config``:
      1. Token embedding lookup (``PreparedEmbedding`` or mapped-host
         ``HostRowGather``).
      2. Prelude layers ``0 .. loop_start - 1``, propagating IndexShare
         ``(topk, selected_lengths)`` across full and shared layers.
      3. Loop cycle 0 over physical layers ``loop_start .. loop_end - 1``
         wrapped by ``loop_gates[0]``, saving each loop layer's cycle-0
         ``(topk, selected_lengths)`` in ``first_cycle_topk``.
      4. Loop cycle 1 over shared-weight dual-bank views of the same physical
         layers wrapped by ``loop_gates[1]``:
           - In 1-token-per-request decode or paged-SWA mode, builds causal
             SWA slots once via ``PreparedSwaSlotBuilder`` and executes each
             cycle-1 layer directly against ``state.loop.cache``.
           - In multi-token ring-SWA mode (prefill or speculative verification
             with ``not paged_swa``), stages each request's prior ring records
             into one transient chunk-SWA buffer reused serially across all
             cycle-1 layers, attends over contiguous conflict-free chunk SWA
             slots, and either commits trailing records back into the ring
             (prefill) or returns per-layer candidate records for deferred
             accepted-prefix commit via ``commit_swa_records(...)``
             (speculative verification).
      5. Coda layers ``loop_end .. num_hidden_layers - 1``, resuming cycle 0's
         IndexShare chain from ``first_cycle_topk[-1]``.
      6. Final RMSNorm (``round_before_weight=True``), optional prompt scoring,
         ``sample_indices`` gather, and vocabulary projection.
    """

    sample: bool = True
    need_final_norm: bool = True

    def __init__(
        self,
        weights: ModelWeights,
        scratch: DecoderScratch,
        state: DecoderState,
        metadata: DecoderMetadata,
        *,
        mode: str,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        page_tokens: int = PAGE_RECORDS,
        progress=None,
        feedback: torch.Tensor | None = None,
        max_cache_pages: int | None = None,
        vocabulary_parallel: bool = False,
        scoring=None,
        vision=None,
        sample: bool = True,
        position_axes: int = 3,
        record_swa: bool = False,
        verification_width: int = 1,
        memory_capacity: torch.Tensor | None = None,
        dcp=None,
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 stack mode must be 'decode' or 'prefill', got {mode!r}")
        if not sample and mode != "prefill":
            raise ValueError("GLM-5.4 non-sampling decoder requires prefill mode")
        if record_swa and mode != "decode":
            raise ValueError("deferred speculative SWA record capture requires mode='decode'")

        text = _resolve_text_config(weights.config)
        if text.loop_cycles != 2:
            raise ValueError(f"GLM-5.4 prepared stack requires loop_cycles=2, got {text.loop_cycles}")
        language = weights.tree.model.language_model
        num_layers = text.num_hidden_layers
        if (
            len(weights.layers) != num_layers
            or len(language.layers) != num_layers
            or len(state.layers) != num_layers
        ):
            raise ValueError(
                f"GLM-5.4 stack layer counts disagree with text_config.num_hidden_layers ({num_layers})"
            )
        if len(weights.loop_gates) != text.loop_cycles:
            raise ValueError(
                f"GLM-5.4 stack requires {text.loop_cycles} loop damping gates, got {len(weights.loop_gates)}"
            )
        if state.loop_start != text.loop_start_layer or state.loop_end != text.loop_end_layer:
            raise ValueError("GLM-5.4 DecoderState loop range disagrees with text_config")
        if metadata.token_ids.shape != scratch.embedding.shape[:1]:
            raise ValueError("GLM-5.4 token metadata and scratch capacities differ")
        if metadata.sample_indices.shape != scratch.hidden.shape[:1]:
            raise ValueError("GLM-5.4 sample indices and hidden-output capacities differ")

        dcp_size = 1 if dcp is None else int(dcp.dcp_size)
        blocks_per_page, _, _ = resolve_page_geometry(
            page_tokens,
            loop_swa_window=text.loop_swa_window,
            dcp_size=dcp_size,
        )
        first_loop_state = state.layers[text.loop_start_layer].loop
        if first_loop_state is None:
            raise ValueError("GLM-5.4 loop layers require allocated LoopMLAState")
        ring_capacity = int(first_loop_state.ring_capacity)
        paged_swa = ring_capacity == 0

        self.weights = weights
        self.text_config = text
        self.scratch: DecoderScratch | None = scratch
        self.state = state
        self.metadata: DecoderMetadata | None = metadata
        self.mode = mode
        self.vision = vision
        self.sample = bool(sample)
        self.full_feedback = feedback is not None
        self.need_final_norm = self.sample or self.full_feedback or scoring is not None
        self.feedback = feedback
        self.tokens = int(scratch.embedding.shape[0])
        self.sequences = int(metadata.indexed.state_slots.numel())
        self.sample_rows = int(scratch.hidden.shape[0])
        self.device = metadata.token_ids.device
        self.page_tokens = page_tokens
        self.blocks_per_page = blocks_per_page
        self.dcp = dcp
        self.dcp_size = dcp_size
        self.loop_start = text.loop_start_layer
        self.loop_end = text.loop_end_layer
        self.loop_count = text.loop_layers
        self.loop_swa_window = int(first_loop_state.window_tokens)
        self.paged_swa = paged_swa
        self.record_swa = bool(record_swa and not paged_swa)
        self.verification_width = int(verification_width)
        self._extra_page_size = int(first_loop_state.cache.shape[1])
        if memory_capacity is not None:
            if (
                not isinstance(memory_capacity, torch.Tensor)
                or memory_capacity.ndim < 1
                or memory_capacity.numel() < 1
                or memory_capacity.dtype != torch.int64
                or memory_capacity.device != self.device
            ):
                raise ValueError("GLM-5.4 stack memory_capacity must be a nonempty int64 tensor on stack device")
            self.memory_capacity = memory_capacity
        else:
            self.memory_capacity = persistent_copy(
                torch.tensor([int(first_loop_state.cache.shape[0])], dtype=torch.int64, device=self.device)
            )
        self._use_ring_swa_staging = (not paged_swa) and (
            mode == "prefill" or self.record_swa or self.tokens > self.sequences
        )
        self._chunk_swa_blocks = (
            _chunk_swa_blocks(self.sequences, self.tokens, self.loop_swa_window, self._extra_page_size)
            if self._use_ring_swa_staging
            else 0
        )
        self._functional = False

        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeRuntime

        self._tiered_moe = TieredMoeRuntime.from_weights(weights)

        record_numeric_tensor(weights.norm)
        language.norm.weight = torch.nn.Parameter(weights.norm, requires_grad=False)
        self.norm_weight = weights.norm
        self.norm_eps = float(text.rms_norm_eps)

        self.inv_freq = persistent_copy(
            compute_inv_freq(QK_ROPE_HEAD_DIM, text.rope_theta, device=self.device)
        )

        if getattr(weights, "host_embedding", False):
            self.host_embedding = weights.embedding_gather(rows=self.tokens)
            self.embedding = None
        else:
            self.host_embedding = None
            self.embedding = PreparedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.embedding,
                num_rows=metadata.indexed.num_tokens,
                session=session,
                name=f"{name}.embedding",
            )

        self.loop_gates = tuple(
            PreparedLoopDampGate(gate.weight, gate.bias, warmup=True)
            for gate in weights.loop_gates
        )

        # In ring mode, each state_slot owns one loop_swa_window-record ring inside state_pool;
        # in paged mode, match the logical or expanded table granularity configured on metadata.
        if paged_swa:
            logical_blocks = int(metadata.indexed.block_table.shape[1])
            swa_blocks = int(metadata.indexed.swa_block_table.shape[1])
            if swa_blocks == logical_blocks:
                swa_builder_page_size = page_tokens
            elif swa_blocks == logical_blocks * blocks_per_page:
                swa_builder_page_size = PAGE_RECORDS
            else:
                raise ValueError(
                    f"paged SWA swa_block_table width ({swa_blocks}) must equal "
                    f"block_table width ({logical_blocks}) or expanded blocks ({logical_blocks * blocks_per_page})"
                )
        else:
            swa_builder_page_size = self._extra_page_size

        steering_layers = getattr(getattr(weights, "steering", None), "layers", None)
        self.pipelined_prefill = _prefill_pipelined(
            mode, self.tokens, weights.shard, runtime, workspace, steering_layers
        )
        self.half_tokens = self.tokens // 2 if self.pipelined_prefill else self.tokens
        layer_scratch_holder = (
            scratch.rows(self.half_tokens, mode, sample_rows=min(self.sample_rows, self.half_tokens))
            if self.pipelined_prefill
            else scratch
        )
        layer_indexed_meta = (
            IndexMetadata.allocate(
                self.half_tokens,
                self.sequences,
                int(metadata.indexed.block_table.shape[1]),
                self.device,
                swa_blocks=int(metadata.indexed.swa_block_table.shape[1]),
            )
            if self.pipelined_prefill
            else metadata.indexed
        )

        self.swa_slot_builder = (
            None
            if (self.dcp is not None and self.mode == "decode")
            else PreparedSwaSlotBuilder(
                page_size=swa_builder_page_size,
                window_size=self.loop_swa_window,
                max_window=int(layer_scratch_holder.mla.swa_selected_indices.shape[1]),
                ring_capacity=ring_capacity,
                device=self.device,
                positions_dtype=metadata.indexed.positions.dtype,
                requests_dtype=metadata.indexed.requests.dtype,
                extra_selected_indices=layer_scratch_holder.mla.swa_selected_indices,
                extra_selected_lengths=layer_scratch_holder.mla.swa_selected_lengths,
                warmup=True,
            )
        )

        if self._use_ring_swa_staging:
            _warmup_ring_swa_staging(
                self.device,
                window_size=self.loop_swa_window,
                include_spec_commit=self.record_swa,
            )
        warmup_glm54_add_rms_norm(self.device)

        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                scratch.embedding,
                weights.head,
                vocabulary=text.vocab_size,
                valid_vocabulary=text.vocab_size,
                session=session,
                coordinator=coordinator,
                name=f"{name}.prompt",
                workspace=workspace,
            )
        )

        self.layers: list[PreparedGlm54DecoderLayer] = []
        self.cycle1_layers: list[PreparedGlm54DecoderLayer] = []
        moe_reserve_sms = _collective_reserve_sms(runtime) if self.pipelined_prefill else 0

        for index, (module, layer_weights, layer_state) in enumerate(
            zip(language.layers, weights.layers, state.layers, strict=True)
        ):
            sparse = isinstance(layer_weights.mlp, MoEWeights)
            layer_steering = None if steering_layers is None else steering_layers.get(index)
            layer = PreparedGlm54DecoderLayer(
                module,
                layer_weights,
                layer_scratch_holder.embedding if index == 0 else layer_scratch_holder.residual,
                layer_scratch_holder.layer(sparse=sparse),
                layer_state,
                layer_indexed_meta,
                mode=mode,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.layer{index}",
                workspace=workspace,
                page_tokens=page_tokens,
                max_cache_pages=max_cache_pages,
                dual_bank=False,
                position_axes=position_axes,
                inv_freq=self.inv_freq,
                num_valid_tokens=layer_indexed_meta.num_tokens,
                reserve_sms=moe_reserve_sms,
                steering=layer_steering,
                dcp=dcp,
                pipelined=self.pipelined_prefill,
            )
            self.layers.append(layer)
            if self.loop_start <= index < self.loop_end:
                cycle1 = layer.prepare_cycle1(
                    session=session,
                    name=f"{name}.layer{index}.cycle1",
                    workspace=workspace,
                    scratch=layer_scratch_holder.layer(sparse=sparse),
                    metadata=layer_indexed_meta,
                    swa_slot_builder=self.swa_slot_builder,
                    max_cache_pages=max_cache_pages,
                )
                self.cycle1_layers.append(cycle1)
            if progress is not None:
                progress(f"declared {mode} layer {index + 1}/{num_layers}")

        if self.pipelined_prefill:
            required_sms = _collective_reserve_sms(runtime)
            for index in range(1, len(self.layers)):
                prev_cr = self.layers[index - 1].cr_mlp_1
                if prev_cr is not None:
                    for plan in collect_attention_plans(self.layers[index].attention):
                        workspace.register_parallel(
                            prev_cr.reduce.plan, plan, reserve_sms=required_sms
                        )
            for offset in range(1, len(self.cycle1_layers)):
                prev_cr = self.cycle1_layers[offset - 1].cr_mlp_1
                if prev_cr is not None:
                    for plan in collect_attention_plans(self.cycle1_layers[offset].attention):
                        workspace.register_parallel(
                            prev_cr.reduce.plan, plan, reserve_sms=required_sms
                        )

        self._index_active_width: torch.Tensor | None = None
        for layer in self.layers:
            indexer = layer.attention.indexer
            if indexer is not None and indexer._active_width is not None:
                if self._index_active_width is None:
                    self._index_active_width = indexer._active_width
                elif indexer._active_width is not self._index_active_width:
                    raise RuntimeError(
                        "GLM-5.4 prefill full indexers must share one bound active_width buffer"
                    )
        self._use_index_active_width = self._index_active_width is not None

        self.lm_head = (
            PreparedVocabularyProjection(
                scratch.hidden,
                weights.head,
                scratch.local_logits,
                scratch.logits,
                gather=not vocabulary_parallel,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.lm_head",
                activation_mode=_projection_activation_mode(weights.head),
                workspace=workspace,
            )
            if self.sample
            else None
        )
        self._spec_ring_offsets_host: tuple[int, ...] | None = None
        self._spec_ring_bound_caches: tuple[torch.Tensor, ...] | None = None
        self._spec_ring_layer_offsets_u64: torch.Tensor | None = None
        self._refresh_spec_ring_batch()

    def functional(self, *, session) -> PreparedGlm54Stack:
        """Release declaration scratch so forwards allocate invocation-local tensors."""
        if self._functional:
            return self
        if self.embedding is not None:
            self.embedding.functional(session=session, dynamic_inputs=True)
        for gate in self.loop_gates:
            gate.functional()
        if self.swa_slot_builder is not None:
            self.swa_slot_builder.functional()
        for layer in self.layers:
            layer.functional(session=session)
        for layer in self.cycle1_layers:
            layer.functional(session=session)
        if self.lm_head is not None:
            self.lm_head.functional(session=session)
        self.scratch = None
        self.metadata = None
        self.feedback = None
        self._index_active_width = None
        self._functional = True
        return self

    def rebind_pages(self) -> None:
        """Rebind all cycle-0 and cycle-1 layers after a KV/SWA pool replacement."""
        for layer in self.layers:
            layer.rebind_pages()
        for layer in self.cycle1_layers:
            layer.rebind_pages()
        self._refresh_spec_ring_batch()

    def _loop_ring_caches(self) -> list[torch.Tensor]:
        rings = []
        for offset in range(self.loop_count):
            loop_state = self.state.layers[self.loop_start + offset].loop
            assert loop_state is not None
            rings.append(loop_state.cache)
        return rings

    def _refresh_spec_ring_batch(self) -> None:
        rings: list[torch.Tensor] = []
        offsets_u64 = None
        if self.record_swa and not self.paged_swa and self.loop_count > 0:
            rings = self._loop_ring_caches()
            offsets_u64 = _compute_shared_ring_layer_offsets_u64(rings)
        self._spec_ring_offsets_host = offsets_u64
        if offsets_u64 is None or self.device.type != "cuda":
            self._spec_ring_bound_caches = None
            self._spec_ring_layer_offsets_u64 = None
            return
        self._spec_ring_bound_caches = tuple(rings)
        offsets = torch.tensor(offsets_u64, dtype=torch.int64, device=self.device)
        bound = self._spec_ring_layer_offsets_u64
        if bound is not None and bound.shape == offsets.shape:
            bound.copy_(offsets)
        else:
            self._spec_ring_layer_offsets_u64 = persistent_copy(offsets)
            record_numeric_tensor(self._spec_ring_layer_offsets_u64)

    def commit_swa_records(
        self,
        swa_records: torch.Tensor | tuple[torch.Tensor, ...] | None,
        emitted_counts: torch.Tensor,
        metadata: DecoderMetadata,
    ) -> None:
        """Commit accepted speculative records (contiguous [layers, tokens, 656] slab or per-layer tuple) into SWA rings."""
        if swa_records is None or self.paged_swa:
            return
        indexed = metadata.indexed
        if isinstance(swa_records, torch.Tensor) and (
            swa_records.ndim != 3
            or swa_records.dtype != torch.uint8
            or swa_records.shape[1:] != (indexed.positions.shape[0], LATENT_RECORD_BYTES)
            or not swa_records.is_contiguous()
        ):
            raise ValueError("commit_swa_records requires a contiguous uint8 [layers, tokens, record_bytes] slab")
        if len(swa_records) != self.loop_count:
            raise ValueError(
                f"commit_swa_records expected {self.loop_count} loop layer records, got {len(swa_records)}"
            )
        ring_caches = self._loop_ring_caches()
        counts_i32 = emitted_counts.to(torch.int32)
        args = (
            indexed.positions,
            indexed.query_start_loc,
            indexed.state_slots,
            counts_i32,
            self.memory_capacity,
            self.verification_width,
            self.loop_swa_window,
        )
        # Dynamo cannot trace Tensor.storage_offset() or untyped_storage(); verify bound ring
        # tensor identity during compilation and full storage/offset layout on eager calls.
        bound_caches = self._spec_ring_bound_caches
        use_batched = self._spec_ring_layer_offsets_u64 is not None and (
            (
                bound_caches is not None
                and len(ring_caches) == len(bound_caches)
                and all(ring is bound for ring, bound in zip(ring_caches, bound_caches))
            )
            if torch.compiler.is_compiling()
            else _compute_shared_ring_layer_offsets_u64(ring_caches) == self._spec_ring_offsets_host
        )
        if use_batched:
            assert self._spec_ring_offsets_host is not None
            slab = swa_records if isinstance(swa_records, torch.Tensor) else torch.stack(swa_records)
            _commit_spec_swa_ring_batched_op(
                slab,
                ring_caches,
                self._spec_ring_layer_offsets_u64,
                self._spec_ring_offsets_host,
                *args,
            )
            return
        for records, ring in zip(swa_records, ring_caches, strict=True):
            _commit_spec_swa_ring_op(records, ring, *args)

    def _embed(self, metadata: DecoderMetadata) -> torch.Tensor:
        if self.host_embedding is not None:
            if self._functional:
                return self.host_embedding(metadata.token_ids, metadata.indexed.num_tokens)
            assert self.scratch is not None
            return self.host_embedding.run_into(
                metadata.token_ids,
                metadata.indexed.num_tokens,
                self.scratch.embedding,
            )
        assert self.embedding is not None
        return self.embedding(token_ids=metadata.token_ids, num_rows=metadata.indexed.num_tokens)

    def _run_cycle1_ring_staged(
        self,
        hidden: torch.Tensor,
        indexed: IndexMetadata,
        first_cycle_topk: list[tuple[torch.Tensor, torch.Tensor]],
        *,
        num_valid_tokens: torch.Tensor,
        token_scale: torch.Tensor | None,
        linear_latent_slab: torch.Tensor | None = None,
        recon_end_sp: torch.Tensor | None = None,
        cycle0_current_latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self._functional:
            raise RuntimeError(
                "ring-SWA multi-token staging requires PreparedGlm54Stack.functional(session=...) before execution"
            )
        dcp_decode = self.dcp is not None and self.mode == "decode"
        swa_width = self.loop_swa_window // self.dcp_size if dcp_decode else self.loop_swa_window
        chunk_swa_slots = torch.empty((self.tokens,), dtype=torch.int64, device=hidden.device)
        chunk_swa_indices = torch.empty(
            (self.tokens, swa_width), dtype=torch.int32, device=hidden.device
        )
        chunk_swa_lengths = torch.empty((self.tokens,), dtype=torch.int32, device=hidden.device)
        if dcp_decode:
            build_dcp_chunk_swa_slots_op(
                indexed.positions,
                indexed.requests,
                indexed.query_start_loc,
                self.dcp.rank_tensor,
                chunk_swa_slots,
                chunk_swa_indices,
                chunk_swa_lengths,
                self.dcp_size,
                self.loop_swa_window,
            )
        else:
            _build_chunk_swa_slots_op(
                indexed.positions,
                indexed.requests,
                indexed.query_start_loc,
                chunk_swa_slots,
                chunk_swa_indices,
                chunk_swa_lengths,
                self.loop_swa_window,
            )

        # One transient chunk-SWA buffer reused serially across all loop layers in cycle 1.
        chunk_swa_cache = torch.empty(
            (self._chunk_swa_blocks, self._extra_page_size, LATENT_RECORD_BYTES),
            dtype=torch.uint8,
            device=hidden.device,
        )
        chunk_base = self.sequences * self.loop_swa_window
        recorded_slab = None
        if self.record_swa:
            if len(self.cycle1_layers) != self.loop_count:
                raise ValueError(
                    f"cycle1_layers length ({len(self.cycle1_layers)}) must match loop_count ({self.loop_count})"
                )
            recorded_slab = torch.empty(
                (self.loop_count, self.tokens, LATENT_RECORD_BYTES), dtype=torch.uint8, device=hidden.device
            )

        for offset, cycle1_layer in enumerate(self.cycle1_layers):
            loop_state = self.state.layers[self.loop_start + offset].loop
            assert loop_state is not None
            ring_cache = loop_state.cache
            _stage_swa_prior_op(
                ring_cache,
                chunk_swa_cache,
                indexed.positions,
                indexed.query_start_loc,
                indexed.state_slots,
                self.memory_capacity,
                self.loop_swa_window,
            )
            prev_topk, prev_len = first_cycle_topk[offset]
            layer_linear_latent = None
            if linear_latent_slab is not None and recon_end_sp is not None:
                assert self.dcp is not None
                layer_linear_latent = self.dcp.kv_reconstruct.reconstruct_latent(
                    self.state.layers[self.loop_start + offset].cache,
                    indexed.block_table,
                    recon_end_sp,
                    linear_latent_slab,
                    dependencies=(hidden,),
                )
                if cycle0_current_latents is not None:
                    scatter_current_latents_op(
                        cycle0_current_latents[offset],
                        indexed.positions,
                        layer_linear_latent,
                        [],
                    )
            hidden, _, _ = cycle1_layer(
                hidden,
                indexed,
                prev_topk_indices=prev_topk,
                prev_selected_lengths=prev_len,
                swa_selected_indices=chunk_swa_indices,
                swa_selected_lengths=chunk_swa_lengths,
                extra_cache=chunk_swa_cache,
                extra_slots=chunk_swa_slots,
                num_valid_tokens=num_valid_tokens,
                token_scale=token_scale,
                linear_latent_cache=layer_linear_latent,
            )
            if recorded_slab is not None:
                flat = chunk_swa_cache.view(-1, LATENT_RECORD_BYTES)
                recorded_slab[offset].copy_(flat[chunk_base : chunk_base + self.tokens])
            else:
                _commit_swa_ring_op(
                    chunk_swa_cache,
                    ring_cache,
                    indexed.positions,
                    indexed.query_start_loc,
                    indexed.state_slots,
                    self.memory_capacity,
                    self.loop_swa_window,
                )

        return hidden, recorded_slab

    def _run_pipelined_segment(
        self,
        layer_specs: Sequence[tuple[PreparedGlm54DecoderLayer, int, int | None]],
        h_a: torch.Tensor,
        h_b: torch.Tensor,
        meta_a: IndexMetadata,
        meta_b: IndexMetadata,
        *,
        indexed: IndexMetadata,
        topk_a: torch.Tensor | None = None,
        len_a: torch.Tensor | None = None,
        topk_b: torch.Tensor | None = None,
        len_b: torch.Tensor | None = None,
        first_cycle_topk_a: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
        first_cycle_topk_b: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
        record_topk: bool = False,
        dcp_prefill: bool = False,
        linear_latent_slab: torch.Tensor | None = None,
        linear_index_slab: torch.Tensor | None = None,
        linear_index_raw: torch.Tensor | None = None,
        recon_end_sp: torch.Tensor | None = None,
        save_cycle0_latents: torch.Tensor | None = None,
        restore_cycle0_latents: torch.Tensor | None = None,
        chunk_swa_cache: torch.Tensor | None = None,
        chunk_swa_slots_a: torch.Tensor | None = None,
        chunk_swa_slots_b: torch.Tensor | None = None,
        swa_indices_a: torch.Tensor | None = None,
        swa_lengths_a: torch.Tensor | None = None,
        swa_indices_b: torch.Tensor | None = None,
        swa_lengths_b: torch.Tensor | None = None,
        skip_last_tail: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        list[tuple[torch.Tensor, torch.Tensor]],
        list[tuple[torch.Tensor, torch.Tensor]],
    ]:
        """Run a contiguous layer segment with 2-microbatch ping-pong compute/comm overlap."""
        recorded_a: list[tuple[torch.Tensor, torch.Tensor]] = []
        recorded_b: list[tuple[torch.Tensor, torch.Tensor]] = []
        next_norm_a: torch.Tensor | None = None
        pending_res_a: tuple[torch.Tensor, torch.Tensor] | None = None
        pending_prev_b = None

        last_pos = len(layer_specs) - 1
        for spec_idx, (layer, phys_idx, c1_offset) in enumerate(layer_specs):
            is_last_no_tail = skip_last_tail and spec_idx == last_pos
            assert (
                layer.cr_attn_0 is not None
                and layer.cr_attn_1 is not None
                and layer.cr_mlp_0 is not None
                and layer.cr_mlp_1 is not None
            )
            if next_norm_a is not None:
                norm_a = next_norm_a
                next_norm_a = None
            elif pending_res_a is not None:
                res_a_prev, mlp_out_a_prev = pending_res_a
                h_a, norm_a = fused_add_rms_norm(
                    res_a_prev,
                    mlp_out_a_prev,
                    layer.input_layernorm_weight,
                    layer.eps,
                )
                pending_res_a = None
            else:
                norm_a = torch.empty_like(h_a)
                rms_norm(
                    h_a,
                    layer.input_layernorm_weight,
                    norm_a,
                    layer.eps,
                    round_before_weight=True,
                )

            ring_cache = None
            if c1_offset is not None and chunk_swa_cache is not None:
                loop_state = self.state.layers[phys_idx].loop
                assert loop_state is not None
                ring_cache = loop_state.cache
                _stage_swa_prior_op(
                    ring_cache,
                    chunk_swa_cache,
                    indexed.positions,
                    indexed.query_start_loc,
                    indexed.state_slots,
                    self.memory_capacity,
                    self.loop_swa_window,
                )

            lin_lat = None
            lin_idx = None
            if dcp_prefill and linear_latent_slab is not None and recon_end_sp is not None:
                assert self.dcp is not None
                layer_state = self.state.layers[phys_idx]
                lin_lat = self.dcp.kv_reconstruct.reconstruct_latent(
                    layer_state.cache,
                    indexed.block_table,
                    recon_end_sp,
                    linear_latent_slab,
                    dependencies=(norm_a,),
                )
                if restore_cycle0_latents is not None and c1_offset is not None:
                    scatter_current_latents_op(
                        restore_cycle0_latents[c1_offset],
                        indexed.positions,
                        lin_lat,
                        [],
                    )
                if (
                    c1_offset is None
                    and layer_state.index is not None
                    and layer.attention.indexer is not None
                    and linear_index_raw is not None
                    and linear_index_slab is not None
                ):
                    lin_idx = self.dcp.kv_reconstruct.reconstruct_index(
                        layer_state.index.cache,
                        indexed.block_table,
                        recon_end_sp,
                        linear_index_raw,
                        linear_index_slab,
                        dependencies=(lin_lat,),
                    )

            if c1_offset is not None:
                assert first_cycle_topk_a is not None and first_cycle_topk_b is not None
                prev_topk_a, prev_len_a = first_cycle_topk_a[c1_offset]
                prev_topk_b, prev_len_b = first_cycle_topk_b[c1_offset]
            else:
                prev_topk_a, prev_len_a = topk_a, len_a
                prev_topk_b, prev_len_b = topk_b, len_b

            # 1. Attn(A) executes on compute stream while previous layer's MLP_AR(B) runs on aux stream.
            attn_a, cur_topk_a, cur_len_a = layer.attention(
                norm_a,
                meta_a,
                prev_topk_indices=prev_topk_a,
                prev_selected_lengths=prev_len_a,
                swa_selected_indices=swa_indices_a,
                swa_selected_lengths=swa_lengths_a,
                extra_cache=chunk_swa_cache,
                extra_slots=chunk_swa_slots_a,
                linear_latent_cache=lin_lat,
                linear_index_cache=lin_idx,
            )

            # Join previous layer's MLP_AR(B) and produce (h_b, norm_b).
            if pending_prev_b is not None:
                prev_cr_mlp_1, pending_mlp_b, prev_b_fused = pending_prev_b
                if prev_b_fused:
                    h_b, norm_b = prev_cr_mlp_1.finish_add_rms_norm(
                        pending_mlp_b,
                        attn_a,
                        fallback_fn=fused_add_rms_norm,
                    )
                    attn_a_deps = (h_b, norm_b)
                else:
                    res_b_prev, mlp_pending = pending_mlp_b
                    mlp_out_b_prev = prev_cr_mlp_1.finish(mlp_pending, attn_a)
                    h_b, norm_b = fused_add_rms_norm(
                        res_b_prev,
                        mlp_out_b_prev,
                        layer.input_layernorm_weight,
                        layer.eps,
                    )
                    attn_a_deps = (mlp_out_b_prev,)
                pending_prev_b = None
            else:
                norm_b = torch.empty_like(h_b)
                rms_norm(
                    h_b,
                    layer.input_layernorm_weight,
                    norm_b,
                    layer.eps,
                    round_before_weight=True,
                )
                attn_a_deps = ()

            # 2. Overlap Attn_AR(A) (+ fused post_attention_layernorm) on aux stream with Attn(B).
            if is_last_no_tail:
                attn_b_last, _, _ = layer.attention(
                    norm_b,
                    meta_b,
                    prev_topk_indices=prev_topk_b,
                    prev_selected_lengths=prev_len_b,
                    swa_selected_indices=swa_indices_b,
                    swa_selected_lengths=swa_lengths_b,
                    extra_cache=chunk_swa_cache,
                    extra_slots=chunk_swa_slots_b,
                    linear_latent_cache=lin_lat,
                    linear_index_cache=lin_idx,
                )
                if save_cycle0_latents is not None and lin_lat is not None:
                    gather_current_latents_op(
                        lin_lat,
                        indexed.positions,
                        save_cycle0_latents[spec_idx],
                        [attn_b_last],
                    )
                if ring_cache is not None and chunk_swa_cache is not None:
                    _commit_swa_ring_op(
                        chunk_swa_cache,
                        ring_cache,
                        indexed.positions,
                        indexed.query_start_loc,
                        indexed.state_slots,
                        self.memory_capacity,
                        self.loop_swa_window,
                    )
                break

            pending_attn_a = layer.cr_attn_0.start_add_rms_norm(
                attn_a,
                h_a,
                layer.post_attention_layernorm_weight,
                layer.post_eps,
                round_before_weight=True,
                dependencies=attn_a_deps,
                own_source=True,
                anchors=(norm_b,),
            )
            attn_b, cur_topk_b, cur_len_b = layer.attention(
                norm_b,
                meta_b,
                prev_topk_indices=prev_topk_b,
                prev_selected_lengths=prev_len_b,
                swa_selected_indices=swa_indices_b,
                swa_selected_lengths=swa_lengths_b,
                extra_cache=chunk_swa_cache,
                extra_slots=chunk_swa_slots_b,
                linear_latent_cache=lin_lat,
                linear_index_cache=lin_idx,
            )
            if save_cycle0_latents is not None and lin_lat is not None:
                gather_current_latents_op(
                    lin_lat,
                    indexed.positions,
                    save_cycle0_latents[spec_idx],
                    [attn_b],
                )
            if ring_cache is not None and chunk_swa_cache is not None:
                _commit_swa_ring_op(
                    chunk_swa_cache,
                    ring_cache,
                    indexed.positions,
                    indexed.query_start_loc,
                    indexed.state_slots,
                    self.memory_capacity,
                    self.loop_swa_window,
                )

            if c1_offset is None:
                topk_a, len_a = cur_topk_a, cur_len_a
                topk_b, len_b = cur_topk_b, cur_len_b
                if record_topk:
                    assert (
                        topk_a is not None
                        and len_a is not None
                        and topk_b is not None
                        and len_b is not None
                    )
                    recorded_a.append((topk_a, len_a))
                    recorded_b.append((topk_b, len_b))

            # 3. Join Attn_AR(A)+norm, overlap Attn_AR(B)+norm with MLP(A).
            res_a, norm_mlp_a = layer.cr_attn_0.finish_add_rms_norm(
                pending_attn_a,
                attn_b,
                fallback_fn=fused_add_rms_norm,
            )
            pending_attn_b = layer.cr_attn_1.start_add_rms_norm(
                attn_b,
                h_b,
                layer.post_attention_layernorm_weight,
                layer.post_eps,
                round_before_weight=True,
                dependencies=(res_a, norm_mlp_a),
                own_source=True,
                anchors=(norm_mlp_a,),
            )
            mlp_a = layer.run_mlp_partial(norm_mlp_a, num_valid_tokens=meta_a.num_tokens)

            # 4. Join Attn_AR(B)+norm, overlap MLP_AR(A) (+ next input_layernorm when available) with MLP(B).
            res_b, norm_mlp_b = layer.cr_attn_1.finish_add_rms_norm(
                pending_attn_b,
                mlp_a,
                fallback_fn=fused_add_rms_norm,
            )
            if spec_idx < last_pos:
                next_layer = layer_specs[spec_idx + 1][0]
                pending_mlp_a = layer.cr_mlp_0.start_add_rms_norm(
                    mlp_a,
                    res_a,
                    next_layer.input_layernorm_weight,
                    next_layer.eps,
                    round_before_weight=True,
                    dependencies=(res_b, norm_mlp_b),
                    own_source=True,
                    anchors=(norm_mlp_b,),
                )
                mlp_b = layer.run_mlp_partial(norm_mlp_b, num_valid_tokens=meta_b.num_tokens)

                # 5. Join MLP_AR(A)+next_norm and start MLP_AR(B)+next_norm to overlap with next Attn(A).
                h_a, next_norm_a = layer.cr_mlp_0.finish_add_rms_norm(
                    pending_mlp_a,
                    mlp_b,
                    fallback_fn=fused_add_rms_norm,
                )
                pending_mlp_b = layer.cr_mlp_1.start_add_rms_norm(
                    mlp_b,
                    res_b,
                    next_layer.input_layernorm_weight,
                    next_layer.eps,
                    round_before_weight=True,
                    dependencies=(h_a, next_norm_a),
                    own_source=True,
                    anchors=(next_norm_a,),
                )
                pending_prev_b = (layer.cr_mlp_1, pending_mlp_b, True)
            else:
                pending_mlp_a = layer.cr_mlp_0.start(
                    mlp_a,
                    dependencies=(res_b, norm_mlp_b),
                    own_source=True,
                    anchors=(norm_mlp_b,),
                )
                mlp_b = layer.run_mlp_partial(norm_mlp_b, num_valid_tokens=meta_b.num_tokens)

                # 5. Final layer of segment: join MLP_AR(A) and start MLP_AR(B) without next input_layernorm.
                mlp_out_a = layer.cr_mlp_0.finish(pending_mlp_a, mlp_b)
                pending_mlp_b = layer.cr_mlp_1.start(
                    mlp_b,
                    dependencies=(mlp_out_a,),
                    own_source=True,
                    anchors=(res_a,),
                )
                pending_res_a = (res_a, mlp_out_a)
                pending_prev_b = (layer.cr_mlp_1, (res_b, pending_mlp_b), False)

        if pending_res_a is not None:
            res_a_prev, mlp_out_a_prev = pending_res_a
            h_a = res_a_prev + mlp_out_a_prev
        if pending_prev_b is not None:
            prev_cr_mlp_1, pending_mlp_b, prev_b_fused = pending_prev_b
            assert not prev_b_fused
            res_b_prev, mlp_pending = pending_mlp_b
            mlp_out_b_prev = prev_cr_mlp_1.finish(mlp_pending, h_a)
            h_b = res_b_prev + mlp_out_b_prev

        return h_a, h_b, topk_a, len_a, topk_b, len_b, recorded_a, recorded_b

    def _run_pipelined_stack(
        self,
        hidden: torch.Tensor,
        indexed: IndexMetadata,
        *,
        dcp_prefill: bool,
        linear_latent_slab: torch.Tensor | None,
        linear_index_slab: torch.Tensor | None,
        linear_index_raw: torch.Tensor | None,
        recon_end_sp: torch.Tensor | None,
        cycle0_current_latents: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Execute all 106 virtual GLM-5.4 layers with 2-microbatch ping-pong overlap."""
        half = self.half_tokens
        meta_a, meta_b = _split_index_metadata(indexed, half)
        h_a = hidden[:half]
        h_b = hidden[half:]

        # 1. Prelude layers 0 .. loop_start - 1.
        prelude_specs = [(self.layers[i], i, None) for i in range(0, self.loop_start)]
        h_a, h_b, topk_a, len_a, topk_b, len_b, _, _ = self._run_pipelined_segment(
            prelude_specs,
            h_a,
            h_b,
            meta_a,
            meta_b,
            indexed=indexed,
            dcp_prefill=dcp_prefill,
            linear_latent_slab=linear_latent_slab,
            linear_index_slab=linear_index_slab,
            linear_index_raw=linear_index_raw,
            recon_end_sp=recon_end_sp,
        )

        # 2. Loop cycle 0 over physical layers loop_start .. loop_end - 1.
        cycle0_in_a = h_a.clone()
        cycle0_in_b = h_b.clone()
        beta0_a = self.loop_gates[0].compute_beta(cycle0_in_a)
        beta0_b = self.loop_gates[0].compute_beta(cycle0_in_b)
        cycle0_specs = [(self.layers[i], i, None) for i in range(self.loop_start, self.loop_end)]
        h_a, h_b, topk_a, len_a, topk_b, len_b, first_cycle_topk_a, first_cycle_topk_b = (
            self._run_pipelined_segment(
                cycle0_specs,
                h_a,
                h_b,
                meta_a,
                meta_b,
                indexed=indexed,
                topk_a=topk_a,
                len_a=len_a,
                topk_b=topk_b,
                len_b=len_b,
                record_topk=True,
                dcp_prefill=dcp_prefill,
                linear_latent_slab=linear_latent_slab,
                linear_index_slab=linear_index_slab,
                linear_index_raw=linear_index_raw,
                recon_end_sp=recon_end_sp,
                save_cycle0_latents=cycle0_current_latents,
            )
        )
        h_a = self.loop_gates[0].apply_residual(cycle0_in_a, h_a, beta0_a)
        h_b = self.loop_gates[0].apply_residual(cycle0_in_b, h_b, beta0_b)

        # 3. Loop cycle 1 over shared-weight dual-bank loop views.
        cycle1_in_a = h_a.clone()
        cycle1_in_b = h_b.clone()
        beta1_a = self.loop_gates[1].compute_beta(cycle1_in_a)
        beta1_b = self.loop_gates[1].compute_beta(cycle1_in_b)
        chunk_swa_cache = None
        chunk_swa_slots_a = chunk_swa_slots_b = None
        if self._use_ring_swa_staging:
            chunk_swa_slots = torch.empty((self.tokens,), dtype=torch.int64, device=hidden.device)
            chunk_swa_indices = torch.empty(
                (self.tokens, self.loop_swa_window), dtype=torch.int32, device=hidden.device
            )
            chunk_swa_lengths = torch.empty((self.tokens,), dtype=torch.int32, device=hidden.device)
            _build_chunk_swa_slots_op(
                indexed.positions,
                indexed.requests,
                indexed.query_start_loc,
                chunk_swa_slots,
                chunk_swa_indices,
                chunk_swa_lengths,
                self.loop_swa_window,
            )
            chunk_swa_cache = torch.empty(
                (self._chunk_swa_blocks, self._extra_page_size, LATENT_RECORD_BYTES),
                dtype=torch.uint8,
                device=hidden.device,
            )
            chunk_swa_slots_a = chunk_swa_slots[:half]
            chunk_swa_slots_b = chunk_swa_slots[half:]
            swa_indices_a = chunk_swa_indices[:half]
            swa_indices_b = chunk_swa_indices[half:]
            swa_lengths_a = chunk_swa_lengths[:half]
            swa_lengths_b = chunk_swa_lengths[half:]
        else:
            assert self.swa_slot_builder is not None
            swa_indices_a, swa_lengths_a = self.swa_slot_builder(
                meta_a.positions,
                meta_a.requests,
                meta_a.swa_block_table,
            )
            swa_indices_b, swa_lengths_b = self.swa_slot_builder(
                meta_b.positions,
                meta_b.requests,
                meta_b.swa_block_table,
            )

        cycle1_specs = [
            (cycle1_layer, self.loop_start + offset, offset)
            for offset, cycle1_layer in enumerate(self.cycle1_layers)
        ]
        h_a, h_b, _, _, _, _, _, _ = self._run_pipelined_segment(
            cycle1_specs,
            h_a,
            h_b,
            meta_a,
            meta_b,
            indexed=indexed,
            first_cycle_topk_a=first_cycle_topk_a,
            first_cycle_topk_b=first_cycle_topk_b,
            dcp_prefill=dcp_prefill,
            linear_latent_slab=linear_latent_slab,
            recon_end_sp=recon_end_sp,
            restore_cycle0_latents=cycle0_current_latents,
            chunk_swa_cache=chunk_swa_cache,
            chunk_swa_slots_a=chunk_swa_slots_a,
            chunk_swa_slots_b=chunk_swa_slots_b,
            swa_indices_a=swa_indices_a,
            swa_lengths_a=swa_lengths_a,
            swa_indices_b=swa_indices_b,
            swa_lengths_b=swa_lengths_b,
        )
        h_a = self.loop_gates[1].apply_residual(cycle1_in_a, h_a, beta1_a)
        h_b = self.loop_gates[1].apply_residual(cycle1_in_b, h_b, beta1_b)

        # 4. Coda layers loop_end .. num_hidden_layers - 1 resume cycle 0's IndexShare chain.
        topk_a, len_a = first_cycle_topk_a[-1]
        topk_b, len_b = first_cycle_topk_b[-1]
        coda_specs = [(self.layers[i], i, None) for i in range(self.loop_end, len(self.layers))]
        h_a, h_b, _, _, _, _, _, _ = self._run_pipelined_segment(
            coda_specs,
            h_a,
            h_b,
            meta_a,
            meta_b,
            indexed=indexed,
            topk_a=topk_a,
            len_a=len_a,
            topk_b=topk_b,
            len_b=len_b,
            dcp_prefill=dcp_prefill,
            linear_latent_slab=linear_latent_slab,
            linear_index_slab=linear_index_slab,
            linear_index_raw=linear_index_raw,
            recon_end_sp=recon_end_sp,
            skip_last_tail=not self.need_final_norm,
        )

        if not self.need_final_norm:
            return hidden, None
        return torch.cat((h_a, h_b), dim=0), None

    def __call__(
        self,
        metadata: DecoderMetadata,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        return self.forward(metadata)

    def forward(
        self,
        metadata: DecoderMetadata,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Run the full looped forward and return ``(sampled_hidden, logits, full_hidden, swa_records)``."""
        if getattr(self.weights, "steering", None) is not None and metadata.steering_scale is None:
            raise ValueError("steering-enabled GLM-5.4 decoder requires per-token steering_scale metadata")

        indexed = metadata.indexed
        if self._use_index_active_width:
            if self._functional:
                if indexed.active_width is None:
                    indexed = replace(indexed, active_width=compute_active_width(indexed.positions))
                else:
                    _validate_active_width(indexed.active_width, self.device, label="metadata")
            elif self._index_active_width is not None:
                width = (
                    _validate_active_width(indexed.active_width, self.device, label="metadata")
                    if indexed.active_width is not None
                    else compute_active_width(indexed.positions)
                )
                if width is not self._index_active_width:
                    self._index_active_width.copy_(width)
                indexed = replace(indexed, active_width=self._index_active_width)
        num_valid_tokens = indexed.num_tokens
        token_scale = metadata.steering_scale

        hidden = self._embed(metadata)
        if self._tiered_moe is not None and self.mode == "decode":
            self._tiered_moe.embed_prefetch(hidden, num_valid_tokens)
        if self.vision is not None:
            self.vision.inject(metadata, hidden)

        dcp_prefill = self.dcp is not None and self.mode == "prefill"
        dcp_decode = self.dcp is not None and self.mode == "decode"
        linear_latent_slab: torch.Tensor | None = None
        linear_index_slab: torch.Tensor | None = None
        linear_index_raw: torch.Tensor | None = None
        recon_end_sp: torch.Tensor | None = None
        cycle0_current_latents: torch.Tensor | None = None
        if dcp_prefill:
            assert self.dcp is not None
            total_linear_blocks = self.dcp.max_superpages * self.dcp_size
            linear_latent_slab = torch.empty(
                (total_linear_blocks, PAGE_RECORDS, LATENT_RECORD_BYTES),
                dtype=torch.uint8,
                device=hidden.device,
            )
            linear_index_slab = torch.empty(
                (total_linear_blocks, PAGE_RECORDS, INDEX_RECORD_BYTES),
                dtype=torch.uint8,
                device=hidden.device,
            )
            linear_index_raw = torch.empty_like(linear_index_slab)
            start_pos = indexed.positions[:1].clamp_min(0)
            recon_end_sp = (
                ((start_pos + self.page_tokens - 1) // self.page_tokens)
                .clamp(0, self.dcp.max_superpages)
                .to(torch.int32)
            )
            loop_count = getattr(self, "loop_count", self.loop_end - self.loop_start)
            chunk_tokens = getattr(self, "tokens", int(hidden.shape[0]))
            if loop_count > 0:
                cycle0_current_latents = torch.empty(
                    (loop_count, chunk_tokens, LATENT_RECORD_BYTES),
                    dtype=torch.uint8,
                    device=hidden.device,
                )

        def _reconstruct_for_layer(layer_idx: int, dep: torch.Tensor):
            if not dcp_prefill:
                return None, None
            assert (
                self.dcp is not None
                and linear_latent_slab is not None
                and linear_index_slab is not None
                and linear_index_raw is not None
                and recon_end_sp is not None
            )
            layer_state = self.state.layers[layer_idx]
            lat = self.dcp.kv_reconstruct.reconstruct_latent(
                layer_state.cache,
                indexed.block_table,
                recon_end_sp,
                linear_latent_slab,
                dependencies=(dep,),
            )
            idx = None
            if layer_state.index is not None and self.layers[layer_idx].attention.indexer is not None:
                idx = self.dcp.kv_reconstruct.reconstruct_index(
                    layer_state.index.cache,
                    indexed.block_table,
                    recon_end_sp,
                    linear_index_raw,
                    linear_index_slab,
                    dependencies=(lat,),
                )
            return lat, idx

        # 1. Prelude layers 0 .. loop_start - 1.
        if getattr(self, "pipelined_prefill", False) and getattr(self, "_functional", False):
            hidden, swa_records = self._run_pipelined_stack(
                hidden,
                indexed,
                dcp_prefill=dcp_prefill,
                linear_latent_slab=linear_latent_slab,
                linear_index_slab=linear_index_slab,
                linear_index_raw=linear_index_raw,
                recon_end_sp=recon_end_sp,
                cycle0_current_latents=cycle0_current_latents,
            )
        else:
            topk_indices: torch.Tensor | None = None
            selected_lengths: torch.Tensor | None = None
            for index in range(0, self.loop_start):
                lin_lat, lin_idx = _reconstruct_for_layer(index, hidden)
                hidden, topk_indices, selected_lengths = self.layers[index](
                    hidden,
                    indexed,
                    prev_topk_indices=topk_indices,
                    prev_selected_lengths=selected_lengths,
                    num_valid_tokens=num_valid_tokens,
                    token_scale=token_scale,
                    linear_latent_cache=lin_lat,
                    linear_index_cache=lin_idx,
                )

            # 2. Loop cycle 0 over physical layers loop_start .. loop_end - 1.
            # Clone cycle entry state so fused in-place residual reductions inside the loop
            # cannot overwrite the damping gate's cycle-input anchor.
            cycle0_in = hidden.clone()
            beta0 = self.loop_gates[0].compute_beta(cycle0_in)
            first_cycle_topk: list[tuple[torch.Tensor, torch.Tensor]] = []
            for index in range(self.loop_start, self.loop_end):
                lin_lat, lin_idx = _reconstruct_for_layer(index, hidden)
                hidden, topk_indices, selected_lengths = self.layers[index](
                    hidden,
                    indexed,
                    prev_topk_indices=topk_indices,
                    prev_selected_lengths=selected_lengths,
                    num_valid_tokens=num_valid_tokens,
                    token_scale=token_scale,
                    linear_latent_cache=lin_lat,
                    linear_index_cache=lin_idx,
                )
                if cycle0_current_latents is not None and lin_lat is not None:
                    gather_current_latents_op(
                        lin_lat,
                        indexed.positions,
                        cycle0_current_latents[index - self.loop_start],
                        [hidden],
                    )
                assert topk_indices is not None and selected_lengths is not None
                first_cycle_topk.append((topk_indices, selected_lengths))
            hidden = self.loop_gates[0].apply_residual(cycle0_in, hidden, beta0)

            # 3. Loop cycle 1 over shared-weight dual-bank loop views.
            cycle1_in = hidden.clone()
            beta1 = self.loop_gates[1].compute_beta(cycle1_in)
            swa_records: torch.Tensor | None = None
            if self._use_ring_swa_staging:
                hidden, swa_records = self._run_cycle1_ring_staged(
                    hidden,
                    indexed,
                    first_cycle_topk,
                    num_valid_tokens=num_valid_tokens,
                    token_scale=token_scale,
                    linear_latent_slab=linear_latent_slab,
                    recon_end_sp=recon_end_sp,
                    cycle0_current_latents=cycle0_current_latents,
                )
            else:
                if dcp_decode:
                    assert self.dcp is not None
                    swa_indices, swa_lengths = build_dcp_swa_indices(
                        indexed.positions,
                        indexed.requests,
                        indexed.state_slots,
                        dcp_rank=self.dcp.rank_tensor,
                        dcp_size=self.dcp_size,
                        window_size=self.loop_swa_window,
                        ring_capacity=int(self.state.layers[self.loop_start].loop.ring_capacity),
                    )
                else:
                    swa_indices, swa_lengths = self.swa_slot_builder(
                        indexed.positions,
                        indexed.requests,
                        indexed.swa_block_table,
                    )
                for offset, cycle1_layer in enumerate(self.cycle1_layers):
                    prev_topk, prev_len = first_cycle_topk[offset]
                    lin_lat = None
                    if dcp_prefill:
                        assert self.dcp is not None and linear_latent_slab is not None and recon_end_sp is not None
                        lin_lat = self.dcp.kv_reconstruct.reconstruct_latent(
                            self.state.layers[self.loop_start + offset].cache,
                            indexed.block_table,
                            recon_end_sp,
                            linear_latent_slab,
                            dependencies=(hidden,),
                        )
                        if cycle0_current_latents is not None:
                            scatter_current_latents_op(
                                cycle0_current_latents[offset],
                                indexed.positions,
                                lin_lat,
                                [],
                            )
                    hidden, _, _ = cycle1_layer(
                        hidden,
                        indexed,
                        prev_topk_indices=prev_topk,
                        prev_selected_lengths=prev_len,
                        swa_selected_indices=swa_indices,
                        swa_selected_lengths=swa_lengths,
                        num_valid_tokens=num_valid_tokens,
                        token_scale=token_scale,
                        linear_latent_cache=lin_lat,
                    )
            hidden = self.loop_gates[1].apply_residual(cycle1_in, hidden, beta1)

            # 4. Coda layers loop_end .. num_hidden_layers - 1 resume cycle 0's IndexShare chain.
            topk_indices, selected_lengths = first_cycle_topk[-1]
            for index in range(self.loop_end, len(self.layers)):
                lin_lat, lin_idx = _reconstruct_for_layer(index, hidden)
                hidden, topk_indices, selected_lengths = self.layers[index](
                    hidden,
                    indexed,
                    prev_topk_indices=topk_indices,
                    prev_selected_lengths=selected_lengths,
                    num_valid_tokens=num_valid_tokens,
                    token_scale=token_scale,
                    linear_latent_cache=lin_lat,
                    linear_index_cache=lin_idx,
                )

        if not self.need_final_norm:
            return None, None, None, swa_records

        # 5. Final RMSNorm and optional prompt scoring / vocabulary projection.
        full_hidden: torch.Tensor | None = None
        if self.full_feedback or self.scoring is not None:
            normalized = torch.empty_like(hidden)
            rms_norm(hidden, self.norm_weight, normalized, self.norm_eps, round_before_weight=True)
            if self.scoring is not None:
                self.scoring(normalized)
            if self.full_feedback:
                full_hidden = normalized
            sampled_hidden = normalized[metadata.sample_indices]
        else:
            selected = hidden[metadata.sample_indices]
            sampled_hidden = torch.empty_like(selected)
            rms_norm(selected, self.norm_weight, sampled_hidden, self.norm_eps, round_before_weight=True)

        if not self.sample:
            return sampled_hidden, None, full_hidden, swa_records
        assert self.lm_head is not None
        logits = self.lm_head(sampled_hidden)
        if self.full_feedback and self.scoring is None and full_hidden is not None:
            order_barrier(full_hidden, [logits])
        return sampled_hidden, logits, full_hidden, swa_records


PreparedDecoder = PreparedGlm54Stack

__all__ = [
    "DecoderScratch",
    "PreparedDecoder",
    "PreparedGlm54Stack",
]
