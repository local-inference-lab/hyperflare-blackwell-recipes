# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Complete GLM-5.4 looped text forward (prelude, 2-cycle damped loop with SWA staging, coda, head)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from b12x.attention._shared.mrope import compute_inv_freq
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.embedding import PreparedEmbedding, PreparedShardedEmbedding
from hyperflare_recipes.components.loop_gate import PreparedLoopDampGate
from hyperflare_recipes.components.mlp import MLPScratch
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.swa_slot_builder import PreparedSwaSlotBuilder
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import warmup_triton

from .contract import INDEX_RECORD_BYTES, LATENT_RECORD_BYTES, LOOP_SWA_WINDOW, PAGE_RECORDS, VOCABULARY
from .dcp import DCP_SWA_EXTRA_WIDTH, build_dcp_chunk_swa_slots_op, build_dcp_swa_indices_op
from .decoder import (
    DEFAULT_DENSE_INTERMEDIATE_SIZE,
    LayerScratch,
    PreparedGlm54DecoderLayer,
    _apply_steering,
    _glm54_add_rms_norm_op,
)
from .indexer import IndexMetadata
from .mla import HIDDEN_SIZE, QK_ROPE_HEAD_DIM, MLAScratch, _projection_activation_mode
from .model import Glm54Config, Glm54TextConfig
from .moe import MoeScratch
from .prefill_multiwave import (
    AsyncDmaAllReduce,
    PreparedCsfLayerExpander,
    drain_multiwave_pending_mlp_last,
    resolve_multiwave_geometry,
    run_multiwave_layer_step,
    split_chunk_swa_views,
    split_prefill_index_metadata,
    write_multiwave_context_tap,
)
from .state import DecoderMetadata, DecoderState, resolve_page_geometry
from .weights import ModelWeights, MoEWeights

_RECORD_U64 = LATENT_RECORD_BYTES // 8
_BLOCK_U64 = 128
_SWA_STAGE_LAUNCH_OPTIONS: dict[str, int] = {
    "num_warps": 4,
    "num_ctas": 1,
    "num_stages": 2,
}


class _CaptureMetadata(NamedTuple):
    positions: torch.Tensor
    lengths: torch.Tensor
    query_start_loc: torch.Tensor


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


@triton.jit(
    do_not_specialize=(
        "total_tokens",
        "window_size",
        "ring_row_stride_u64",
        "chunk_layer_stride_u64",
    )
)
def _stage_swa_prior_batched_kernel(
    base_ring_u64_ptr,
    layer_offsets_u64_ptr,
    chunk_cache_u64_ptr,
    positions_ptr,
    query_start_loc_ptr,
    state_slots_ptr,
    memory_capacity_ptr,
    total_tokens,
    window_size,
    ring_row_stride_u64,
    chunk_layer_stride_u64,
    RECORD_U64: tl.constexpr,
    BLOCK_U64: tl.constexpr,
):
    """Batched 28-layer SWA ring prior staging in a single launch (replaces 28 launches)."""
    layer = tl.program_id(0).to(tl.int64)
    req = tl.program_id(1).to(tl.int64)
    j = tl.program_id(2).to(tl.int64)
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

    layer_off_u64 = tl.load(layer_offsets_u64_ptr + layer).to(tl.int64)
    prior_start_pos = tl.maximum(start_pos - window_size, 0)
    p = prior_start_pos + j
    src_base = layer_off_u64 + state_slot * ring_row_stride_u64 + (p % window_size) * RECORD_U64
    dst_base = layer * chunk_layer_stride_u64 + (req * window_size + j) * RECORD_U64
    offs = tl.arange(0, BLOCK_U64)
    mask = offs < RECORD_U64
    vals = tl.load(
        base_ring_u64_ptr + src_base + offs,
        mask=mask,
        other=0,
        eviction_policy="evict_first",
    )
    tl.store(chunk_cache_u64_ptr + dst_base + offs, vals, mask=mask)


@triton.jit(
    do_not_specialize=(
        "num_seqs",
        "total_tokens",
        "window_size",
        "ring_row_stride_u64",
        "chunk_layer_stride_u64",
    )
)
def _commit_swa_ring_batched_kernel(
    chunk_cache_u64_ptr,
    base_ring_u64_ptr,
    layer_offsets_u64_ptr,
    positions_ptr,
    query_start_loc_ptr,
    state_slots_ptr,
    memory_capacity_ptr,
    num_seqs,
    total_tokens,
    window_size,
    ring_row_stride_u64,
    chunk_layer_stride_u64,
    RECORD_U64: tl.constexpr,
    BLOCK_U64: tl.constexpr,
):
    """Batched 28-layer SWA ring commit for prefill in a single launch."""
    layer = tl.program_id(0).to(tl.int64)
    req = tl.program_id(1).to(tl.int64)
    j = tl.program_id(2).to(tl.int64)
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

    layer_off_u64 = tl.load(layer_offsets_u64_ptr + layer).to(tl.int64)
    local_idx = (seq_len - commit_count) + j
    p = start_pos + local_idx
    src_slot = num_seqs * window_size + q_start + local_idx
    src_base = layer * chunk_layer_stride_u64 + src_slot * RECORD_U64
    dst_base = layer_off_u64 + state_slot * ring_row_stride_u64 + (p % window_size) * RECORD_U64
    offs = tl.arange(0, BLOCK_U64)
    mask = offs < RECORD_U64
    vals = tl.load(
        chunk_cache_u64_ptr + src_base + offs,
        mask=mask,
        other=0,
        eviction_policy="evict_first",
    )
    tl.store(
        base_ring_u64_ptr + dst_base + offs,
        vals,
        mask=mask,
        eviction_policy="evict_first",
    )


@triton.jit(
    do_not_specialize=(
        "total_tokens",
        "chunk_base",
        "window_size",
        "ring_row_stride_u64",
        "chunk_layer_stride_u64",
    )
)
def _commit_spec_swa_ring_batched_kernel(
    chunk_cache_u64_ptr,
    base_ring_u64_ptr,
    layer_offsets_u64_ptr,
    positions_ptr,
    query_start_loc_ptr,
    state_slots_ptr,
    emitted_counts_ptr,
    memory_capacity_ptr,
    total_tokens,
    chunk_base,
    window_size,
    ring_row_stride_u64,
    chunk_layer_stride_u64,
    RECORD_U64: tl.constexpr,
    BLOCK_U64: tl.constexpr,
):
    """Batched 28-layer speculative SWA ring commit directly from 4D staging (zero clones)."""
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
    pos = tl.load(positions_ptr + src_idx).to(tl.int64)
    if pos < 0:
        return
    layer_off_u64 = tl.load(layer_offsets_u64_ptr + layer).to(tl.int64)
    src_base = layer * chunk_layer_stride_u64 + (chunk_base + src_idx) * RECORD_U64
    dst_base = layer_off_u64 + state_slot * ring_row_stride_u64 + (pos % window_size) * RECORD_U64
    offs = tl.arange(0, BLOCK_U64)
    mask = offs < RECORD_U64
    vals = tl.load(
        chunk_cache_u64_ptr + src_base + offs,
        mask=mask,
        other=0,
        eviction_policy="evict_first",
    )
    tl.store(
        base_ring_u64_ptr + dst_base + offs,
        vals,
        mask=mask,
        eviction_policy="evict_first",
    )


@torch.library.custom_op("flare::glm54_stage_swa_prior_batched", mutates_args=("chunk_cache",))
def _stage_swa_prior_batched_op(
    base_ring: torch.Tensor,
    layer_offsets_u64: torch.Tensor,
    chunk_cache: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    memory_capacity: torch.Tensor,
    window_size: int,
) -> None:
    num_layers = int(layer_offsets_u64.shape[0])
    num_seqs = int(state_slots.shape[0])
    total_tokens = int(positions.shape[0])
    if num_layers <= 0 or num_seqs <= 0 or total_tokens == 0:
        return
    ring_u64 = base_ring.view(torch.int64)
    chunk_u64 = chunk_cache.view(torch.int64)
    with torch.cuda.device(base_ring.device):
        _stage_swa_prior_batched_kernel[(num_layers, num_seqs, window_size)](
            ring_u64,
            layer_offsets_u64,
            chunk_u64,
            positions,
            query_start_loc,
            state_slots,
            memory_capacity,
            total_tokens,
            window_size,
            int(ring_u64.stride(0)),
            int(chunk_u64.stride(0)),
            RECORD_U64=_RECORD_U64,
            BLOCK_U64=_BLOCK_U64,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )


@_stage_swa_prior_batched_op.register_fake
def _stage_swa_prior_batched_fake(
    base_ring: torch.Tensor,
    layer_offsets_u64: torch.Tensor,
    chunk_cache: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    memory_capacity: torch.Tensor,
    window_size: int,
) -> None:
    pass


@torch.library.custom_op("flare::glm54_commit_swa_ring_batched", mutates_args=("base_ring",))
def _commit_swa_ring_batched_op(
    chunk_cache: torch.Tensor,
    base_ring: torch.Tensor,
    layer_offsets_u64: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    memory_capacity: torch.Tensor,
    window_size: int,
) -> None:
    num_layers = int(layer_offsets_u64.shape[0])
    num_seqs = int(state_slots.shape[0])
    total_tokens = int(positions.shape[0])
    if num_layers <= 0 or num_seqs <= 0 or total_tokens == 0:
        return
    ring_u64 = base_ring.view(torch.int64)
    chunk_u64 = chunk_cache.view(torch.int64)
    with torch.cuda.device(base_ring.device):
        _commit_swa_ring_batched_kernel[(num_layers, num_seqs, window_size)](
            chunk_u64,
            ring_u64,
            layer_offsets_u64,
            positions,
            query_start_loc,
            state_slots,
            memory_capacity,
            num_seqs,
            total_tokens,
            window_size,
            int(ring_u64.stride(0)),
            int(chunk_u64.stride(0)),
            RECORD_U64=_RECORD_U64,
            BLOCK_U64=_BLOCK_U64,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )


@_commit_swa_ring_batched_op.register_fake
def _commit_swa_ring_batched_fake(
    chunk_cache: torch.Tensor,
    base_ring: torch.Tensor,
    layer_offsets_u64: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    memory_capacity: torch.Tensor,
    window_size: int,
) -> None:
    pass


@torch.library.custom_op("flare::glm54_commit_spec_swa_ring_batched", mutates_args=("base_ring",))
def _commit_spec_swa_ring_batched_op(
    chunk_cache: torch.Tensor,
    base_ring: torch.Tensor,
    layer_offsets_u64: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    emitted_counts: torch.Tensor,
    memory_capacity: torch.Tensor,
    chunk_base: int,
    max_width: int,
    window_size: int,
) -> None:
    num_layers = int(layer_offsets_u64.shape[0])
    num_seqs = int(state_slots.shape[0])
    total_tokens = int(positions.shape[0])
    if num_layers <= 0 or num_seqs <= 0 or total_tokens == 0 or max_width <= 0:
        return
    ring_u64 = base_ring.view(torch.int64)
    chunk_u64 = chunk_cache.view(torch.int64)
    with torch.cuda.device(base_ring.device):
        _commit_spec_swa_ring_batched_kernel[(num_layers, num_seqs, max_width)](
            chunk_u64,
            ring_u64,
            layer_offsets_u64,
            positions,
            query_start_loc,
            state_slots,
            emitted_counts,
            memory_capacity,
            total_tokens,
            int(chunk_base),
            window_size,
            int(ring_u64.stride(0)),
            int(chunk_u64.stride(0)),
            RECORD_U64=_RECORD_U64,
            BLOCK_U64=_BLOCK_U64,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )


@_commit_spec_swa_ring_batched_op.register_fake
def _commit_spec_swa_ring_batched_fake(
    chunk_cache: torch.Tensor,
    base_ring: torch.Tensor,
    layer_offsets_u64: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slots: torch.Tensor,
    emitted_counts: torch.Tensor,
    memory_capacity: torch.Tensor,
    chunk_base: int,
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
    chunk_4d_u64 = torch.zeros((1, 1, window_size, _RECORD_U64), dtype=torch.int64, device=device)
    layer_offs_u64 = torch.zeros((1,), dtype=torch.int64, device=device)
    ring_row_stride_u64 = int(ring_u64.stride(0))
    chunk_layer_stride_u64 = int(chunk_4d_u64.stride(0))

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
        warmup_triton(
            _stage_swa_prior_batched_kernel,
            (
                ring_u64,
                layer_offs_u64,
                chunk_4d_u64,
                positions,
                query_start_loc,
                state_slots,
                memory_capacity,
                1,
                window_size,
                ring_row_stride_u64,
                chunk_layer_stride_u64,
            ),
            (1, 1, 1),
            RECORD_U64=_RECORD_U64,
            BLOCK_U64=_BLOCK_U64,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )
        warmup_triton(
            _commit_swa_ring_batched_kernel,
            (
                chunk_4d_u64,
                ring_u64,
                layer_offs_u64,
                positions,
                query_start_loc,
                state_slots,
                memory_capacity,
                1,
                1,
                window_size,
                ring_row_stride_u64,
                chunk_layer_stride_u64,
            ),
            (1, 1, 1),
            RECORD_U64=_RECORD_U64,
            BLOCK_U64=_BLOCK_U64,
            **_SWA_STAGE_LAUNCH_OPTIONS,
        )
        if include_spec_commit:
            records_u64 = torch.zeros((1, _RECORD_U64), dtype=torch.int64, device=device)
            emitted = torch.zeros((1,), dtype=torch.int32, device=device)
            warmup_triton(
                _commit_spec_swa_ring_kernel,
                (
                    records_u64,
                    ring_u64,
                    positions,
                    query_start_loc,
                    state_slots,
                    emitted,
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
                _commit_spec_swa_ring_batched_kernel,
                (
                    chunk_4d_u64,
                    ring_u64,
                    layer_offs_u64,
                    positions,
                    query_start_loc,
                    state_slots,
                    emitted,
                    memory_capacity,
                    1,
                    0,
                    window_size,
                    ring_row_stride_u64,
                    chunk_layer_stride_u64,
                ),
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
        dcp_size: int = 1,
        logit_rows: int | None = None,
        empty: bool = False,
    ) -> DecoderScratch:
        if type(sample_rows) is not int or not 0 < sample_rows <= tokens:
            raise ValueError("GLM-5.4 sampling capacity must be positive and fit within token capacity")
        full_logit_rows = sample_rows if logit_rows is None else logit_rows
        if type(full_logit_rows) is not int or not 0 <= full_logit_rows <= sample_rows:
            raise ValueError("GLM-5.4 full-logit capacity must be nonnegative and fit within sampling capacity")
        alloc = torch.empty if empty else torch.zeros

        def buf(*shape: int) -> torch.Tensor:
            return alloc(shape, dtype=torch.bfloat16, device=device)

        from .parallel import local_attention_heads, local_dense_intermediate

        local_dense = local_dense_intermediate(shard.world_size, dense_intermediate_size)
        vocab_first, vocab_last = shard.padded_partition(vocab_size, alignment=64)
        local_vocab = vocab_last - vocab_first

        mla = MLAScratch.allocate(
            tokens,
            local_attention_heads(shard.world_size),
            blocks,
            mode,
            device,
            page_tokens=page_tokens,
            loop_swa_window=loop_swa_window,
            dcp_size=dcp_size,
            has_indexer=True,
            has_swa=True,
            empty=empty,
        )
        dense = MLPScratch.allocate(tokens, HIDDEN_SIZE, local_dense, device)
        moe = MoeScratch.allocate(tokens, shard.world_size, device)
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
        reserve_sms: int = 0,
        context_capture=None,
        aux_taps: tuple[int, ...] = (),
        embedding_runtime=None,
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
        self.dcp = dcp
        self.dcp_size = dcp_size
        self.text_config = text
        self.scratch: DecoderScratch | None = scratch
        self.state = state
        self.metadata: DecoderMetadata | None = metadata
        self.mode = mode
        self.vision = vision
        self.sample = bool(sample)
        self.context_capture = context_capture
        self.aux_taps = tuple(aux_taps)
        self.hidden_size = int(text.hidden_size)
        self._total_effective_layers = (
            text.loop_prelude_layers + text.loop_cycles * text.loop_layers + text.loop_coda_layers
        )
        self.full_feedback = feedback is not None
        self.need_final_norm = (
            self.sample
            or self.full_feedback
            or scoring is not None
            or (self.context_capture is not None and self._total_effective_layers in self.aux_taps)
        )
        self._need_full_final_norm = (
            self.full_feedback
            or scoring is not None
            or (self.context_capture is not None and self._total_effective_layers in self.aux_taps)
        )
        self.feedback = feedback
        self.tokens = int(scratch.embedding.shape[0])
        self.sequences = int(metadata.indexed.state_slots.numel())
        self.sample_rows = int(scratch.hidden.shape[0])
        self.device = metadata.token_ids.device
        self.page_tokens = page_tokens
        self.blocks_per_page = blocks_per_page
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
        if self.dcp is not None and paged_swa:
            raise ValueError("GLM-5.4 Pure DCP=9 does not support --paged-swa; use fixed 128-token ring SWA")
        self._use_ring_swa_staging = (not paged_swa) and (
            mode == "prefill" or self.record_swa or self.tokens > self.sequences
        )
        self._chunk_swa_blocks = (
            _chunk_swa_blocks(self.sequences, self.tokens, self.loop_swa_window, self._extra_page_size)
            if self._use_ring_swa_staging
            else 0
        )
        self._multiwave_k = 1
        self._multiwave_tokens = self.tokens
        if (
            mode == "prefill"
            and self.sequences == 1
            and not paged_swa
            and getattr(workspace, "overlap", False)
            and runtime is not None
            and (
                getattr(runtime, "USES_DMA_COPY", False)
                or type(runtime).__name__ in ("PCIeDmaAllReduce", "DmaAllReduce")
            )
        ):
            geom = resolve_multiwave_geometry(self.tokens, world_size=weights.shard.world_size)
            if geom is not None:
                self._multiwave_k, self._multiwave_tokens = geom
        self._mw_ar_attn: list[AsyncDmaAllReduce] = []
        self._mw_ar_mlp: list[AsyncDmaAllReduce] = []
        self._mw_csf_expanders: list[PreparedCsfLayerExpander | None] = []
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
        elif getattr(weights, "embedding_sharded", False):
            if embedding_runtime is None and weights.shard.world_size > 1:
                raise ValueError("column-sharded GLM-5.4 embedding requires embedding_runtime")
            self.host_embedding = None
            local_embed_width = int(weights.embedding.shape[1])
            gathered_embed_width = local_embed_width * weights.shard.world_size
            local_embed_ex = torch.empty(
                (self.tokens, local_embed_width),
                dtype=scratch.embedding.dtype,
                device=self.device,
            )
            gathered_embed_ex = (
                scratch.embedding
                if gathered_embed_width == self.hidden_size
                else torch.empty(
                    (self.tokens, gathered_embed_width),
                    dtype=scratch.embedding.dtype,
                    device=self.device,
                )
            )
            self.embedding = PreparedShardedEmbedding(
                weights.embedding,
                metadata.token_ids,
                local_embed_ex,
                gathered_embed_ex,
                runtime=embedding_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.embedding",
                num_rows=metadata.indexed.num_tokens,
            )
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

        layer_scratch_src = (
            scratch.rows(self._multiwave_tokens, mode, sample_rows=1)
            if self._multiwave_k > 1
            else scratch
        )
        layer_indexed_ex = (
            split_prefill_index_metadata(
                metadata.indexed,
                wave_tokens=self._multiwave_tokens,
                num_waves=self._multiwave_k,
            )[0]
            if self._multiwave_k > 1
            else metadata.indexed
        )
        self.swa_slot_builder = (
            None
            if (self.dcp is not None and mode == "decode")
            else PreparedSwaSlotBuilder(
                page_size=swa_builder_page_size,
                window_size=self.loop_swa_window,
                max_window=int(layer_scratch_src.mla.swa_selected_indices.shape[1]),
                ring_capacity=ring_capacity,
                device=self.device,
                positions_dtype=metadata.indexed.positions.dtype,
                requests_dtype=metadata.indexed.requests.dtype,
                extra_selected_indices=layer_scratch_src.mla.swa_selected_indices,
                extra_selected_lengths=layer_scratch_src.mla.swa_selected_lengths,
                warmup=True,
            )
        )

        if self._use_ring_swa_staging:
            _warmup_ring_swa_staging(
                self.device,
                window_size=self.loop_swa_window,
                include_spec_commit=self.record_swa,
            )
        self._loop_ring_base: torch.Tensor | None = None
        self._loop_ring_offsets_u64: torch.Tensor | None = None
        self._refresh_loop_ring_batch_table()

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

        steering_layers = getattr(getattr(weights, "steering", None), "layers", None)
        self.layers: list[PreparedGlm54DecoderLayer] = []
        self.cycle1_layers: list[PreparedGlm54DecoderLayer] = []

        for index, (module, layer_weights, layer_state) in enumerate(
            zip(language.layers, weights.layers, state.layers, strict=True)
        ):
            sparse = isinstance(layer_weights.mlp, MoEWeights)
            layer_steering = None if steering_layers is None else steering_layers.get(index)
            # Fuse mlp_reduce with next layer's input_layernorm (D2) across contiguous
            # layer pairs that do not cross loop damping gates (25, 53). Physical loop
            # layers 26..52 share this fused reduction across both cycle 0 and cycle 1!
            next_norm_weight: torch.Tensor | None = None
            next_norm_eps: float | None = None
            next_qkv_a_weight: object | None = None
            if self._multiwave_k == 1:
                if index < self.loop_start - 1 or (self.loop_start <= index < self.loop_end - 1) or (
                    self.loop_end <= index < num_layers - 1
                ):
                    next_norm_weight = weights.layers[index + 1].input_layernorm
                    next_norm_eps = float(language.layers[index + 1].input_layernorm.variance_epsilon)
                    next_qkv_a_weight = weights.layers[index + 1].attention.get("qkv_a_proj")
                elif index == num_layers - 1 and self.need_final_norm and self._need_full_final_norm:
                    next_norm_weight = weights.norm
                    next_norm_eps = self.norm_eps
            layer = PreparedGlm54DecoderLayer(
                module,
                layer_weights,
                layer_scratch_src.embedding if index == 0 else layer_scratch_src.residual,
                layer_scratch_src.layer(sparse=sparse),
                layer_state,
                layer_indexed_ex,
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
                num_valid_tokens=layer_indexed_ex.num_tokens,
                reserve_sms=reserve_sms,
                world_size=weights.shard.world_size,
                steering=layer_steering,
                next_input_layernorm=next_norm_weight,
                next_input_eps=next_norm_eps,
                next_prefetch_qkv_a=next_qkv_a_weight,
                dcp=self.dcp,
            )
            self.layers.append(layer)
            if self._multiwave_k > 1:
                aux_stream_handle = workspace.auxiliary_stream.cuda_stream
                self._mw_ar_attn.append(
                    AsyncDmaAllReduce(
                        layer.attention_reduce,
                        stream_handle=aux_stream_handle,
                        num_waves=self._multiwave_k,
                    )
                )
                self._mw_ar_mlp.append(
                    AsyncDmaAllReduce(
                        layer.mlp_reduce,
                        stream_handle=aux_stream_handle,
                        num_waves=self._multiwave_k,
                    )
                )
                if layer.is_moe and not getattr(layer.mlp, "_is_bf16_experts", False):
                    self._mw_csf_expanders.append(PreparedCsfLayerExpander(layer.mlp.experts))
                else:
                    self._mw_csf_expanders.append(None)
            if self.loop_start <= index < self.loop_end:
                cycle1 = layer.prepare_cycle1(
                    session=session,
                    name=f"{name}.layer{index}.cycle1",
                    workspace=workspace,
                    scratch=layer_scratch_src.layer(sparse=sparse),
                    metadata=layer_indexed_ex,
                    swa_slot_builder=self.swa_slot_builder,
                    max_cache_pages=max_cache_pages,
                )
                self.cycle1_layers.append(cycle1)
            if progress is not None:
                progress(f"declared {mode} layer {index + 1}/{num_layers}")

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
        if self.context_capture is not None:
            self.context_capture.functional()
        self.scratch = None
        self.metadata = None
        self.feedback = None
        self._functional = True
        return self

    def _refresh_loop_ring_batch_table(self) -> None:
        """Build Helios-relocatable (base_ring, offsets_u64) table for batched 28L SWA ops."""
        if self.paged_swa or self.loop_count <= 0:
            self._loop_ring_base = None
            self._loop_ring_offsets_u64 = None
            return
        caches = []
        for offset in range(self.loop_count):
            loop_state = self.state.layers[self.loop_start + offset].loop
            if loop_state is None:
                self._loop_ring_base = None
                self._loop_ring_offsets_u64 = None
                return
            caches.append(loop_state.cache)
        base = caches[0]
        base_ptr = base.data_ptr()
        storage_ptr = base.untyped_storage().data_ptr()
        row_stride = base.stride(0)
        offsets_u64: list[int] = []
        for cache in caches:
            delta = cache.data_ptr() - base_ptr
            if (
                cache.untyped_storage().data_ptr() != storage_ptr
                or cache.stride(0) != row_stride
                or cache.stride(1) != LATENT_RECORD_BYTES
                or cache.stride(2) != 1
                or delta < 0
                or delta % 8 != 0
            ):
                self._loop_ring_base = None
                self._loop_ring_offsets_u64 = None
                return
            offsets_u64.append(delta // 8)
        self._loop_ring_base = base
        offs_tensor = torch.tensor(offsets_u64, dtype=torch.int64, device=self.device)
        if self._loop_ring_offsets_u64 is None:
            self._loop_ring_offsets_u64 = persistent_copy(offs_tensor)
        else:
            self._loop_ring_offsets_u64.copy_(offs_tensor)

    def rebind_pages(self) -> None:
        """Rebind all cycle-0 and cycle-1 layers after a KV/SWA pool replacement."""
        for layer in self.layers:
            layer.rebind_pages()
        for layer in self.cycle1_layers:
            layer.rebind_pages()
        self._refresh_loop_ring_batch_table()

    def commit_swa_records(
        self,
        swa_records: tuple[torch.Tensor, ...] | None,
        emitted_counts: torch.Tensor,
        metadata: DecoderMetadata,
    ) -> None:
        """Commit only accepted speculative verification records into each loop layer's SWA ring."""
        if swa_records is None or self.paged_swa:
            return
        indexed = metadata.indexed
        counts_i32 = emitted_counts.to(torch.int32)
        if (
            len(swa_records) == 1
            and swa_records[0].ndim == 4
            and int(swa_records[0].shape[0]) == self.loop_count
            and self._loop_ring_base is not None
            and self._loop_ring_offsets_u64 is not None
        ):
            _commit_spec_swa_ring_batched_op(
                swa_records[0],
                self._loop_ring_base,
                self._loop_ring_offsets_u64,
                indexed.positions,
                indexed.query_start_loc,
                indexed.state_slots,
                counts_i32,
                self.memory_capacity,
                self.sequences * self.loop_swa_window,
                self.verification_width,
                self.loop_swa_window,
            )
            return
        if len(swa_records) != self.loop_count:
            raise ValueError(
                f"commit_swa_records expected {self.loop_count} loop layer records, got {len(swa_records)}"
            )
        for offset, records in enumerate(swa_records):
            loop_state = self.state.layers[self.loop_start + offset].loop
            assert loop_state is not None
            _commit_spec_swa_ring_op(
                records,
                loop_state.cache,
                indexed.positions,
                indexed.query_start_loc,
                indexed.state_slots,
                counts_i32,
                self.memory_capacity,
                self.verification_width,
                self.loop_swa_window,
            )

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
        hidden = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.indexed.num_tokens)
        if hidden.shape[-1] != self.hidden_size:
            hidden = hidden[:, : self.hidden_size].contiguous()
        return hidden

    def _run_cycle1_ring_staged(
        self,
        hidden: torch.Tensor,
        indexed: IndexMetadata,
        first_cycle_topk: list[tuple[torch.Tensor, torch.Tensor]],
        *,
        num_valid_tokens: torch.Tensor,
        token_scale: torch.Tensor | None,
        linear_latent_slab: torch.Tensor | None = None,
        full_end_sp: torch.Tensor | None = None,
        dcp_visible: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        if not self._functional:
            raise RuntimeError(
                "ring-SWA multi-token staging requires PreparedGlm54Stack.functional(session=...) before execution"
            )
        chunk_swa_slots = torch.empty((self.tokens,), dtype=torch.int64, device=hidden.device)
        dcp_decode = self.dcp is not None and self.mode == "decode"
        swa_width = DCP_SWA_EXTRA_WIDTH if dcp_decode else self.loop_swa_window
        chunk_swa_indices = torch.empty(
            (self.tokens, swa_width), dtype=torch.int32, device=hidden.device
        )
        chunk_swa_lengths = torch.empty((self.tokens,), dtype=torch.int32, device=hidden.device)
        if dcp_decode:
            assert self.dcp is not None
            build_dcp_chunk_swa_slots_op(
                indexed.positions,
                indexed.requests,
                indexed.query_start_loc,
                self.dcp.rank_i32_tensor,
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

        if self._loop_ring_base is not None and self._loop_ring_offsets_u64 is not None:
            chunk_swa_cache = torch.empty(
                (self.loop_count, self._chunk_swa_blocks, self._extra_page_size, LATENT_RECORD_BYTES),
                dtype=torch.uint8,
                device=hidden.device,
            )
            _stage_swa_prior_batched_op(
                self._loop_ring_base,
                self._loop_ring_offsets_u64,
                chunk_swa_cache,
                indexed.positions,
                indexed.query_start_loc,
                indexed.state_slots,
                self.memory_capacity,
                self.loop_swa_window,
            )
            pre_normed: torch.Tensor | None = None
            for offset, cycle1_layer in enumerate(self.cycle1_layers):
                if self.dcp is not None and self.mode == "prefill":
                    assert linear_latent_slab is not None and full_end_sp is not None
                    self.dcp.kv_reconstruct.reconstruct_latent(
                        self.state.layers[self.loop_start + offset].cache,
                        indexed.block_table,
                        full_end_sp,
                        linear_latent_slab,
                        dependencies=(hidden,),
                    )
                prev_topk, prev_len = first_cycle_topk[offset]
                hidden, _, _, pre_normed = cycle1_layer(
                    hidden,
                    indexed,
                    prev_topk_indices=prev_topk,
                    prev_selected_lengths=prev_len,
                    swa_selected_indices=chunk_swa_indices,
                    swa_selected_lengths=chunk_swa_lengths,
                    extra_cache=chunk_swa_cache[offset],
                    extra_slots=chunk_swa_slots,
                    linear_latent_cache=linear_latent_slab,
                    dcp_visible=dcp_visible,
                    num_valid_tokens=num_valid_tokens,
                    token_scale=token_scale,
                    pre_normed=pre_normed,
                    return_next_norm=True,
                )
            if self.record_swa:
                return hidden, (chunk_swa_cache,)
            _commit_swa_ring_batched_op(
                chunk_swa_cache,
                self._loop_ring_base,
                self._loop_ring_offsets_u64,
                indexed.positions,
                indexed.query_start_loc,
                indexed.state_slots,
                self.memory_capacity,
                self.loop_swa_window,
            )
            return hidden, None

        # Fallback: non-shared loop ring buffers (standalone unit tests).
        chunk_swa_cache = torch.empty(
            (self._chunk_swa_blocks, self._extra_page_size, LATENT_RECORD_BYTES),
            dtype=torch.uint8,
            device=hidden.device,
        )
        chunk_base = self.sequences * self.loop_swa_window
        recorded: list[torch.Tensor] | None = [] if self.record_swa else None

        pre_normed = None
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
            if self.dcp is not None and self.mode == "prefill":
                assert linear_latent_slab is not None and full_end_sp is not None
                self.dcp.kv_reconstruct.reconstruct_latent(
                    self.state.layers[self.loop_start + offset].cache,
                    indexed.block_table,
                    full_end_sp,
                    linear_latent_slab,
                    dependencies=(hidden,),
                )
            prev_topk, prev_len = first_cycle_topk[offset]
            hidden, _, _, pre_normed = cycle1_layer(
                hidden,
                indexed,
                prev_topk_indices=prev_topk,
                prev_selected_lengths=prev_len,
                swa_selected_indices=chunk_swa_indices,
                swa_selected_lengths=chunk_swa_lengths,
                extra_cache=chunk_swa_cache,
                extra_slots=chunk_swa_slots,
                linear_latent_cache=linear_latent_slab,
                dcp_visible=dcp_visible,
                num_valid_tokens=num_valid_tokens,
                token_scale=token_scale,
                pre_normed=pre_normed,
                return_next_norm=True,
            )
            if recorded is not None:
                flat = chunk_swa_cache.view(-1, LATENT_RECORD_BYTES)
                recorded.append(flat[chunk_base : chunk_base + self.tokens].clone())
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

        return hidden, (None if recorded is None else tuple(recorded))

    def _gather_multiwave_rows(
        self,
        waves: list[torch.Tensor],
        indices: torch.Tensor,
        wave_tokens: int,
    ) -> torch.Tensor:
        """Gather ``indices`` rows across ``K`` wave tensors without allocating a full ``torch.cat``."""
        w_id = torch.div(indices, wave_tokens, rounding_mode="floor")
        local = (indices - w_id * wave_tokens).clamp(0, wave_tokens - 1)
        out = waves[0][local]
        for w in range(1, len(waves)):
            out = torch.where((w_id == w)[:, None], waves[w][local], out)
        return out

    def _forward_multiwave(
        self,
        metadata: DecoderMetadata,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, tuple[torch.Tensor, ...] | None]:
        """Layer-major wave-interleaved ``K x 3840`` prefill hiding PCIe DMA AllReduce behind compute."""
        indexed = metadata.indexed
        k_waves = self._multiwave_k
        wt = self._multiwave_tokens
        capture = None
        if self.context_capture is not None:
            capture_meta = _CaptureMetadata(
                positions=indexed.positions,
                lengths=indexed.query_start_loc[1:] - indexed.query_start_loc[:-1],
                query_start_loc=indexed.query_start_loc,
            )
            capture = self.context_capture.begin(capture_meta)

        hidden = self._embed(metadata)
        if self.vision is not None:
            self.vision.inject(metadata, hidden)

        hidden_waves: list[torch.Tensor | None] = [
            hidden[w * wt : (w + 1) * wt] for w in range(k_waves)
        ]
        wave_metas = split_prefill_index_metadata(
            indexed, wave_tokens=wt, num_waves=k_waves
        )
        token_scale_waves = (
            None
            if metadata.steering_scale is None
            else tuple(metadata.steering_scale[w * wt : (w + 1) * wt] for w in range(k_waves))
        )
        channel_token = torch.zeros((1,), dtype=torch.int32, device=hidden.device)

        linear_latent_slab: torch.Tensor | None = None
        linear_index_slab: torch.Tensor | None = None
        history_end_sp: torch.Tensor | None = None
        full_end_sp: torch.Tensor | None = None
        if self.dcp is not None:
            linear_pages = self.dcp.max_superpages * self.dcp_size
            linear_latent_slab = torch.empty(
                (linear_pages, PAGE_RECORDS, LATENT_RECORD_BYTES),
                dtype=torch.uint8,
                device=hidden.device,
            )
            linear_index_slab = torch.empty(
                (linear_pages, PAGE_RECORDS, INDEX_RECORD_BYTES),
                dtype=torch.uint8,
                device=hidden.device,
            )
            has_live = indexed.num_tokens[0] > 0
            first_pos = indexed.positions[0].clamp_min(0)
            last_pos = (first_pos + indexed.num_tokens[0].to(torch.int64) - 1).clamp_min(0)
            history_end_sp = torch.where(
                has_live & (first_pos > 0),
                (first_pos + self.page_tokens - 1) // self.page_tokens,
                0,
            ).clamp(0, self.dcp.max_superpages).to(torch.int32).view(1)
            full_end_sp = torch.where(
                has_live,
                (last_pos + self.page_tokens) // self.page_tokens,
                0,
            ).clamp(0, self.dcp.max_superpages).to(torch.int32).view(1)

        def _reconstruct_cycle0_layer(layer_idx: int, deps: tuple[torch.Tensor, ...]) -> None:
            if self.dcp is None:
                return
            assert linear_latent_slab is not None and linear_index_slab is not None and history_end_sp is not None
            self.dcp.kv_reconstruct.reconstruct_latent(
                self.state.layers[layer_idx].cache,
                indexed.block_table,
                history_end_sp,
                linear_latent_slab,
                dependencies=deps,
            )
            if self.state.layers[layer_idx].index is not None:
                self.dcp.kv_reconstruct.reconstruct_index(
                    self.state.layers[layer_idx].index.cache,
                    indexed.block_table,
                    history_end_sp,
                    linear_index_slab,
                    dependencies=deps,
                )

        def _live_wave_deps(waves, pending_last) -> tuple[torch.Tensor, ...]:
            items = [t for t in waves if t is not None]
            if pending_last is not None:
                items.append(pending_last[2])
            items.append(channel_token)
            return tuple(items)

        # 1. Prelude layers 0 .. loop_start - 1.
        topk_waves: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        pre_normed_waves: list[torch.Tensor | None] | None = None
        pending_mlp_last = None
        prev_mlp_res_last: torch.Tensor | None = None
        for index in range(0, self.loop_start):
            assert hidden_waves[0] is not None
            _reconstruct_cycle0_layer(index, _live_wave_deps(hidden_waves, pending_mlp_last))
            has_next = index < self.loop_start - 1
            next_w = self.layers[index + 1].input_layernorm_weight if has_next else None
            next_eps = self.layers[index + 1].eps if has_next else None
            hidden_waves, pre_normed_waves, topk_waves, pending_mlp_last, prev_mlp_res_last = (
                run_multiwave_layer_step(
                    self.layers[index],
                    hidden_waves,
                    wave_metas,
                    ar_attn=self._mw_ar_attn[index],
                    ar_mlp=self._mw_ar_mlp[index],
                    csf_expander=self._mw_csf_expanders[index],
                    channel_token=channel_token,
                    pending_prev_mlp_last=pending_mlp_last,
                    prev_mlp_residual_last=prev_mlp_res_last,
                    pre_normed_waves=pre_normed_waves,
                    next_input_layernorm_weight=next_w,
                    next_input_eps=next_eps,
                    prev_topk_waves=topk_waves,
                    linear_latent_cache=linear_latent_slab,
                    linear_index_cache=linear_index_slab,
                    add_rms_norm_fn=_glm54_add_rms_norm_op,
                    rms_norm_fn=rms_norm,
                    apply_steering_fn=_apply_steering,
                    token_scale_waves=token_scale_waves,
                )
            )
        resolved_waves, _ = drain_multiwave_pending_mlp_last(
            hidden_waves,
            pre_normed_waves if pre_normed_waves is not None else [None] * k_waves,
            pending_mlp_last,
            prev_mlp_res_last,
        )

        # 2. Loop cycle 0 over physical layers loop_start .. loop_end - 1.
        cycle0_in_waves = [h.clone() for h in resolved_waves]
        beta0_waves = [self.loop_gates[0].compute_beta(c) for c in cycle0_in_waves]
        hidden_waves = list(resolved_waves)
        pre_normed_waves = None
        pending_mlp_last = None
        prev_mlp_res_last = None
        first_cycle_topk_waves: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        for index in range(self.loop_start, self.loop_end):
            assert hidden_waves[0] is not None
            _reconstruct_cycle0_layer(index, _live_wave_deps(hidden_waves, pending_mlp_last))
            has_next = index < self.loop_end - 1
            next_w = self.layers[index + 1].input_layernorm_weight if has_next else None
            next_eps = self.layers[index + 1].eps if has_next else None
            hidden_waves, pre_normed_waves, topk_waves, pending_mlp_last, prev_mlp_res_last = (
                run_multiwave_layer_step(
                    self.layers[index],
                    hidden_waves,
                    wave_metas,
                    ar_attn=self._mw_ar_attn[index],
                    ar_mlp=self._mw_ar_mlp[index],
                    csf_expander=self._mw_csf_expanders[index],
                    channel_token=channel_token,
                    pending_prev_mlp_last=pending_mlp_last,
                    prev_mlp_residual_last=prev_mlp_res_last,
                    pre_normed_waves=pre_normed_waves,
                    next_input_layernorm_weight=next_w,
                    next_input_eps=next_eps,
                    prev_topk_waves=topk_waves,
                    linear_latent_cache=linear_latent_slab,
                    linear_index_cache=linear_index_slab,
                    add_rms_norm_fn=_glm54_add_rms_norm_op,
                    rms_norm_fn=rms_norm,
                    apply_steering_fn=_apply_steering,
                    token_scale_waves=token_scale_waves,
                )
            )
            first_cycle_topk_waves.append(topk_waves)
        resolved_waves, _ = drain_multiwave_pending_mlp_last(
            hidden_waves,
            pre_normed_waves if pre_normed_waves is not None else [None] * k_waves,
            pending_mlp_last,
            prev_mlp_res_last,
        )
        resolved_waves = [
            self.loop_gates[0].apply_residual(cycle0_in_waves[w], resolved_waves[w], beta0_waves[w])
            for w in range(k_waves)
        ]

        # 3. Loop cycle 1 over shared-weight dual-bank loop views with batched ring-SWA staging.
        cycle1_in_waves = [h.clone() for h in resolved_waves]
        beta1_waves = [self.loop_gates[1].compute_beta(c) for c in cycle1_in_waves]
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
        swa_views = split_chunk_swa_views(
            chunk_swa_slots,
            chunk_swa_indices,
            chunk_swa_lengths,
            wave_tokens=wt,
            num_waves=k_waves,
        )
        chunk_swa_cache = torch.empty(
            (self.loop_count, self._chunk_swa_blocks, self._extra_page_size, LATENT_RECORD_BYTES),
            dtype=torch.uint8,
            device=hidden.device,
        )
        if self._loop_ring_base is not None and self._loop_ring_offsets_u64 is not None:
            _stage_swa_prior_batched_op(
                self._loop_ring_base,
                self._loop_ring_offsets_u64,
                chunk_swa_cache,
                indexed.positions,
                indexed.query_start_loc,
                indexed.state_slots,
                self.memory_capacity,
                self.loop_swa_window,
            )
        else:
            for offset in range(self.loop_count):
                loop_state = self.state.layers[self.loop_start + offset].loop
                assert loop_state is not None
                _stage_swa_prior_op(
                    loop_state.cache,
                    chunk_swa_cache[offset],
                    indexed.positions,
                    indexed.query_start_loc,
                    indexed.state_slots,
                    self.memory_capacity,
                    self.loop_swa_window,
                )

        hidden_waves = list(resolved_waves)
        pre_normed_waves = None
        pending_mlp_last = None
        prev_mlp_res_last = None
        for offset, cycle1_layer in enumerate(self.cycle1_layers):
            phys_idx = self.loop_start + offset
            if self.dcp is not None:
                assert linear_latent_slab is not None and full_end_sp is not None and hidden_waves[0] is not None
                self.dcp.kv_reconstruct.reconstruct_latent(
                    self.state.layers[phys_idx].cache,
                    indexed.block_table,
                    full_end_sp,
                    linear_latent_slab,
                    dependencies=_live_wave_deps(hidden_waves, pending_mlp_last),
                )
            has_next = offset < self.loop_count - 1
            next_w = self.cycle1_layers[offset + 1].input_layernorm_weight if has_next else None
            next_eps = self.cycle1_layers[offset + 1].eps if has_next else None
            hidden_waves, pre_normed_waves, _, pending_mlp_last, prev_mlp_res_last = (
                run_multiwave_layer_step(
                    cycle1_layer,
                    hidden_waves,
                    wave_metas,
                    ar_attn=self._mw_ar_attn[phys_idx],
                    ar_mlp=self._mw_ar_mlp[phys_idx],
                    csf_expander=self._mw_csf_expanders[phys_idx],
                    channel_token=channel_token,
                    pending_prev_mlp_last=pending_mlp_last,
                    prev_mlp_residual_last=prev_mlp_res_last,
                    pre_normed_waves=pre_normed_waves,
                    next_input_layernorm_weight=next_w,
                    next_input_eps=next_eps,
                    prev_topk_waves=first_cycle_topk_waves[offset],
                    swa_views=swa_views,
                    extra_cache=chunk_swa_cache[offset],
                    linear_latent_cache=linear_latent_slab,
                    add_rms_norm_fn=_glm54_add_rms_norm_op,
                    rms_norm_fn=rms_norm,
                    apply_steering_fn=_apply_steering,
                    token_scale_waves=token_scale_waves,
                )
            )
        resolved_waves, _ = drain_multiwave_pending_mlp_last(
            hidden_waves,
            pre_normed_waves if pre_normed_waves is not None else [None] * k_waves,
            pending_mlp_last,
            prev_mlp_res_last,
        )
        if self._loop_ring_base is not None and self._loop_ring_offsets_u64 is not None:
            _commit_swa_ring_batched_op(
                chunk_swa_cache,
                self._loop_ring_base,
                self._loop_ring_offsets_u64,
                indexed.positions,
                indexed.query_start_loc,
                indexed.state_slots,
                self.memory_capacity,
                self.loop_swa_window,
            )
        else:
            for offset in range(self.loop_count):
                loop_state = self.state.layers[self.loop_start + offset].loop
                assert loop_state is not None
                _commit_swa_ring_op(
                    chunk_swa_cache[offset],
                    loop_state.cache,
                    indexed.positions,
                    indexed.query_start_loc,
                    indexed.state_slots,
                    self.memory_capacity,
                    self.loop_swa_window,
                )
        resolved_waves = [
            self.loop_gates[1].apply_residual(cycle1_in_waves[w], resolved_waves[w], beta1_waves[w])
            for w in range(k_waves)
        ]
        eff_after_loop = self.loop_end + self.loop_count
        if capture is not None and eff_after_loop in self.aux_taps:
            write_multiwave_context_tap(
                self.context_capture,
                capture,
                resolved_waves,
                self.aux_taps.index(eff_after_loop) * self.hidden_size,
            )

        # 4. Coda layers loop_end .. num_hidden_layers - 1.
        topk_waves = first_cycle_topk_waves[-1]
        hidden_waves = list(resolved_waves)
        pre_normed_waves = None
        pending_mlp_last = None
        prev_mlp_res_last = None
        need_full_norm = (
            self.full_feedback
            or self.scoring is not None
            or (capture is not None and self._total_effective_layers in self.aux_taps)
        )
        for index in range(self.loop_end, len(self.layers)):
            assert hidden_waves[0] is not None
            _reconstruct_cycle0_layer(index, _live_wave_deps(hidden_waves, pending_mlp_last))
            eff = eff_after_loop + (index - self.loop_end) + 1
            needs_tap = (
                capture is not None
                and eff < self._total_effective_layers
                and eff in self.aux_taps
            )
            is_last = index == len(self.layers) - 1
            if is_last:
                next_w = self.norm_weight if (self.need_final_norm and need_full_norm) else None
                next_eps = self.norm_eps if (self.need_final_norm and need_full_norm) else None
            else:
                next_w = self.layers[index + 1].input_layernorm_weight
                next_eps = self.layers[index + 1].eps
            hidden_waves, pre_normed_waves, topk_waves, pending_mlp_last, prev_mlp_res_last = (
                run_multiwave_layer_step(
                    self.layers[index],
                    hidden_waves,
                    wave_metas,
                    ar_attn=self._mw_ar_attn[index],
                    ar_mlp=self._mw_ar_mlp[index],
                    csf_expander=self._mw_csf_expanders[index],
                    channel_token=channel_token,
                    pending_prev_mlp_last=pending_mlp_last,
                    prev_mlp_residual_last=prev_mlp_res_last,
                    pre_normed_waves=pre_normed_waves,
                    next_input_layernorm_weight=next_w,
                    next_input_eps=next_eps,
                    prev_topk_waves=topk_waves,
                    linear_latent_cache=linear_latent_slab,
                    linear_index_cache=linear_index_slab,
                    add_rms_norm_fn=_glm54_add_rms_norm_op,
                    rms_norm_fn=rms_norm,
                    apply_steering_fn=_apply_steering,
                    token_scale_waves=token_scale_waves,
                )
            )
            if needs_tap:
                drained_waves, pre_normed_waves = drain_multiwave_pending_mlp_last(
                    hidden_waves,
                    pre_normed_waves if pre_normed_waves is not None else [None] * k_waves,
                    pending_mlp_last,
                    prev_mlp_res_last,
                    next_input_layernorm_weight=next_w,
                    next_input_eps=next_eps,
                    add_rms_norm_fn=_glm54_add_rms_norm_op,
                    rms_norm_fn=rms_norm,
                )
                write_multiwave_context_tap(
                    self.context_capture,
                    capture,
                    drained_waves,
                    self.aux_taps.index(eff) * self.hidden_size,
                )
                hidden_waves = list(drained_waves)
                pending_mlp_last = None
                prev_mlp_res_last = None

        final_norm_w = self.norm_weight if (self.need_final_norm and need_full_norm) else None
        final_norm_eps = self.norm_eps if (self.need_final_norm and need_full_norm) else None
        resolved_waves, final_norm_waves_opt = drain_multiwave_pending_mlp_last(
            hidden_waves,
            pre_normed_waves if pre_normed_waves is not None else [None] * k_waves,
            pending_mlp_last,
            prev_mlp_res_last,
            next_input_layernorm_weight=final_norm_w,
            next_input_eps=final_norm_eps,
            add_rms_norm_fn=_glm54_add_rms_norm_op,
            rms_norm_fn=rms_norm,
        )

        if not self.need_final_norm:
            return None, None, (None if capture is None else capture[0]), None

        full_hidden: torch.Tensor | None = None
        if need_full_norm:
            norm_waves: list[torch.Tensor] = []
            for w in range(k_waves):
                nw = final_norm_waves_opt[w]
                if nw is None:
                    nw = torch.empty_like(resolved_waves[w])
                    rms_norm(
                        resolved_waves[w],
                        self.norm_weight,
                        nw,
                        self.norm_eps,
                        round_before_weight=True,
                    )
                norm_waves.append(nw)
            if self.scoring is not None:
                self.scoring(torch.cat(norm_waves, dim=0))
            if capture is not None and self._total_effective_layers in self.aux_taps:
                write_multiwave_context_tap(
                    self.context_capture,
                    capture,
                    norm_waves,
                    self.aux_taps.index(self._total_effective_layers) * self.hidden_size,
                )
            if capture is not None:
                full_hidden = capture[0]
            elif self.full_feedback:
                full_hidden = torch.cat(norm_waves, dim=0)
            sampled_hidden = self._gather_multiwave_rows(norm_waves, metadata.sample_indices, wt)
        else:
            if capture is not None:
                full_hidden = capture[0]
            selected = self._gather_multiwave_rows(resolved_waves, metadata.sample_indices, wt)
            sampled_hidden = torch.empty_like(selected)
            rms_norm(selected, self.norm_weight, sampled_hidden, self.norm_eps, round_before_weight=True)

        if not self.sample:
            return sampled_hidden, None, full_hidden, None
        assert self.lm_head is not None
        logits = self.lm_head(sampled_hidden)
        if (self.full_feedback or capture is not None) and self.scoring is None and full_hidden is not None:
            order_barrier(full_hidden, [logits])
        return sampled_hidden, logits, full_hidden, None

    def __call__(
        self,
        metadata: DecoderMetadata,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, tuple[torch.Tensor, ...] | None]:
        return self.forward(metadata)

    def forward(
        self,
        metadata: DecoderMetadata,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, tuple[torch.Tensor, ...] | None]:
        """Run the full looped forward and return ``(sampled_hidden, logits, full_hidden, swa_records)``."""
        if getattr(self.weights, "steering", None) is not None and metadata.steering_scale is None:
            raise ValueError("steering-enabled GLM-5.4 decoder requires per-token steering_scale metadata")

        if self._multiwave_k > 1 and self._functional:
            return self._forward_multiwave(metadata)

        indexed = metadata.indexed
        num_valid_tokens = indexed.num_tokens
        token_scale = metadata.steering_scale
        capture = None
        if self.context_capture is not None:
            capture_meta = _CaptureMetadata(
                positions=indexed.positions,
                lengths=indexed.query_start_loc[1:] - indexed.query_start_loc[:-1],
                query_start_loc=indexed.query_start_loc,
            )
            capture = self.context_capture.begin(capture_meta)

        hidden = self._embed(metadata)
        if self._tiered_moe is not None and self.mode == "decode":
            self._tiered_moe.embed_prefetch(hidden, num_valid_tokens)
        if self.vision is not None:
            self.vision.inject(metadata, hidden)

        linear_latent_slab: torch.Tensor | None = None
        linear_index_slab: torch.Tensor | None = None
        history_end_sp: torch.Tensor | None = None
        full_end_sp: torch.Tensor | None = None
        if self.dcp is not None and self.mode == "prefill" and self._functional:
            linear_pages = self.dcp.max_superpages * self.dcp_size
            linear_latent_slab = torch.empty(
                (linear_pages, PAGE_RECORDS, LATENT_RECORD_BYTES),
                dtype=torch.uint8,
                device=hidden.device,
            )
            linear_index_slab = torch.empty(
                (linear_pages, PAGE_RECORDS, INDEX_RECORD_BYTES),
                dtype=torch.uint8,
                device=hidden.device,
            )
            has_live = indexed.num_tokens[0] > 0
            first_pos = indexed.positions[0].clamp_min(0)
            last_pos = (first_pos + indexed.num_tokens[0].to(torch.int64) - 1).clamp_min(0)
            history_end_sp = torch.where(
                has_live & (first_pos > 0),
                (first_pos + self.page_tokens - 1) // self.page_tokens,
                0,
            ).clamp(0, self.dcp.max_superpages).to(torch.int32).view(1)
            full_end_sp = torch.where(
                has_live,
                (last_pos + self.page_tokens) // self.page_tokens,
                0,
            ).clamp(0, self.dcp.max_superpages).to(torch.int32).view(1)

        def _reconstruct_single_cycle0(layer_idx: int, dep: torch.Tensor) -> None:
            if linear_latent_slab is None:
                return
            assert self.dcp is not None and linear_index_slab is not None and history_end_sp is not None
            self.dcp.kv_reconstruct.reconstruct_latent(
                self.state.layers[layer_idx].cache,
                indexed.block_table,
                history_end_sp,
                linear_latent_slab,
                dependencies=(dep,),
            )
            if self.state.layers[layer_idx].index is not None:
                self.dcp.kv_reconstruct.reconstruct_index(
                    self.state.layers[layer_idx].index.cache,
                    indexed.block_table,
                    history_end_sp,
                    linear_index_slab,
                    dependencies=(dep,),
                )

        # Hoist per-token DCP local visible count once per decode step (saves 126 pointwise launches).
        dcp_visible: torch.Tensor | None = None
        if self.dcp is not None and self.mode == "decode" and self._functional:
            from .dcp import compute_dcp_local_visible

            dcp_visible = compute_dcp_local_visible(
                indexed.positions,
                dcp_rank=self.dcp.rank_tensor,
                dcp_size=self.dcp_size,
            )

        # 1. Prelude layers 0 .. loop_start - 1.
        topk_indices: torch.Tensor | None = None
        selected_lengths: torch.Tensor | None = None
        pre_normed: torch.Tensor | None = None
        for index in range(0, self.loop_start):
            _reconstruct_single_cycle0(index, hidden)
            hidden, topk_indices, selected_lengths, pre_normed = self.layers[index](
                hidden,
                indexed,
                prev_topk_indices=topk_indices,
                prev_selected_lengths=selected_lengths,
                linear_latent_cache=linear_latent_slab,
                linear_index_cache=linear_index_slab,
                dcp_visible=dcp_visible,
                num_valid_tokens=num_valid_tokens,
                token_scale=token_scale,
                pre_normed=pre_normed,
                return_next_norm=True,
            )

        # 2. Loop cycle 0 over physical layers loop_start .. loop_end - 1.
        # Clone cycle entry state so fused in-place residual reductions inside the loop
        # cannot overwrite the damping gate's cycle-input anchor.
        cycle0_in = hidden.clone()
        beta0 = self.loop_gates[0].compute_beta(cycle0_in)
        first_cycle_topk: list[tuple[torch.Tensor, torch.Tensor]] = []
        pre_normed = None
        for index in range(self.loop_start, self.loop_end):
            _reconstruct_single_cycle0(index, hidden)
            hidden, topk_indices, selected_lengths, pre_normed = self.layers[index](
                hidden,
                indexed,
                prev_topk_indices=topk_indices,
                prev_selected_lengths=selected_lengths,
                linear_latent_cache=linear_latent_slab,
                linear_index_cache=linear_index_slab,
                dcp_visible=dcp_visible,
                num_valid_tokens=num_valid_tokens,
                token_scale=token_scale,
                pre_normed=pre_normed,
                return_next_norm=True,
            )
            assert topk_indices is not None and selected_lengths is not None
            first_cycle_topk.append((topk_indices, selected_lengths))
        hidden = self.loop_gates[0].apply_residual(cycle0_in, hidden, beta0)

        # 3. Loop cycle 1 over shared-weight dual-bank loop views.
        cycle1_in = hidden.clone()
        beta1 = self.loop_gates[1].compute_beta(cycle1_in)
        swa_records: tuple[torch.Tensor, ...] | None = None
        if self._use_ring_swa_staging:
            hidden, swa_records = self._run_cycle1_ring_staged(
                hidden,
                indexed,
                first_cycle_topk,
                num_valid_tokens=num_valid_tokens,
                token_scale=token_scale,
                linear_latent_slab=linear_latent_slab,
                full_end_sp=full_end_sp,
                dcp_visible=dcp_visible,
            )
        else:
            if self.dcp is not None and self.mode == "decode":
                swa_indices = torch.empty(
                    (self.tokens, DCP_SWA_EXTRA_WIDTH), dtype=torch.int32, device=hidden.device
                )
                swa_lengths = torch.empty((self.tokens,), dtype=torch.int32, device=hidden.device)
                build_dcp_swa_indices_op(
                    indexed.positions,
                    indexed.requests,
                    indexed.state_slots,
                    self.memory_capacity,
                    self.dcp.rank_i32_tensor,
                    swa_indices,
                    swa_lengths,
                    self.dcp_size,
                    self.loop_swa_window,
                    self.loop_swa_window,
                )
            else:
                swa_indices, swa_lengths = self.swa_slot_builder(
                    indexed.positions,
                    indexed.requests,
                    indexed.swa_block_table,
                )
            pre_normed = None
            for offset, cycle1_layer in enumerate(self.cycle1_layers):
                prev_topk, prev_len = first_cycle_topk[offset]
                hidden, _, _, pre_normed = cycle1_layer(
                    hidden,
                    indexed,
                    prev_topk_indices=prev_topk,
                    prev_selected_lengths=prev_len,
                    swa_selected_indices=swa_indices,
                    swa_selected_lengths=swa_lengths,
                    dcp_visible=dcp_visible,
                    num_valid_tokens=num_valid_tokens,
                    token_scale=token_scale,
                    pre_normed=pre_normed,
                    return_next_norm=True,
                )
        hidden = self.loop_gates[1].apply_residual(cycle1_in, hidden, beta1)
        eff_after_loop = self.loop_end + self.loop_count
        if capture is not None and eff_after_loop in self.aux_taps:
            self.context_capture(
                capture, hidden, self.aux_taps.index(eff_after_loop) * self.hidden_size
            )

        # 4. Coda layers loop_end .. num_hidden_layers - 1 resume cycle 0's IndexShare chain.
        topk_indices, selected_lengths = first_cycle_topk[-1]
        pre_normed = None
        for index in range(self.loop_end, len(self.layers)):
            _reconstruct_single_cycle0(index, hidden)
            hidden, topk_indices, selected_lengths, pre_normed = self.layers[index](
                hidden,
                indexed,
                prev_topk_indices=topk_indices,
                prev_selected_lengths=selected_lengths,
                linear_latent_cache=linear_latent_slab,
                linear_index_cache=linear_index_slab,
                dcp_visible=dcp_visible,
                num_valid_tokens=num_valid_tokens,
                token_scale=token_scale,
                pre_normed=pre_normed,
                return_next_norm=True,
            )
            if capture is not None:
                eff = eff_after_loop + (index - self.loop_end) + 1
                if eff < self._total_effective_layers and eff in self.aux_taps:
                    if pre_normed is not None:
                        order_barrier(hidden, [pre_normed])
                    self.context_capture(
                        capture, hidden, self.aux_taps.index(eff) * self.hidden_size
                    )

        if not self.need_final_norm:
            return None, None, (None if capture is None else capture[0]), swa_records

        # 5. Final RMSNorm and optional prompt scoring / vocabulary projection.
        full_hidden: torch.Tensor | None = None
        need_full_norm = (
            self.full_feedback
            or self.scoring is not None
            or (capture is not None and self._total_effective_layers in self.aux_taps)
        )
        if need_full_norm:
            if pre_normed is not None:
                normalized = pre_normed
            else:
                normalized = torch.empty_like(hidden)
                rms_norm(hidden, self.norm_weight, normalized, self.norm_eps, round_before_weight=True)
            if self.scoring is not None:
                self.scoring(normalized)
            if capture is not None and self._total_effective_layers in self.aux_taps:
                self.context_capture(
                    capture,
                    normalized,
                    self.aux_taps.index(self._total_effective_layers) * self.hidden_size,
                )
            if capture is not None:
                full_hidden = capture[0]
            elif self.full_feedback:
                full_hidden = normalized
            sampled_hidden = normalized[metadata.sample_indices]
        else:
            if capture is not None:
                full_hidden = capture[0]
            selected = hidden[metadata.sample_indices]
            sampled_hidden = torch.empty_like(selected)
            rms_norm(selected, self.norm_weight, sampled_hidden, self.norm_eps, round_before_weight=True)

        if not self.sample:
            return sampled_hidden, None, full_hidden, swa_records
        assert self.lm_head is not None
        logits = self.lm_head(sampled_hidden)
        if (self.full_feedback or capture is not None) and self.scoring is None and full_hidden is not None:
            order_barrier(full_hidden, [logits])
        return sampled_hidden, logits, full_hidden, swa_records


PreparedDecoder = PreparedGlm54Stack

__all__ = [
    "DecoderScratch",
    "PreparedDecoder",
    "PreparedGlm54Stack",
]
