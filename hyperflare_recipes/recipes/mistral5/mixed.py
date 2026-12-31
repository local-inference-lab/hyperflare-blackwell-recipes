# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mixed prompt-prefill and decode/speculative-verify execution for Mistral 5.

Combines one prompt lane (up to ``prefill`` tokens) with up to ``batch - 1`` decode or
speculative-verify lanes (up to ``width`` tokens each, or up to ``batch`` decode lanes when
``prefill_row == -1``) through one packed ``PreparedMistral5Decoder`` pass of
``T = prefill + (batch - 1) * width`` tokens. Embedding, 3-stream wide residual, dense FFNs,
Shortcut Latent MoEs, Sparse MQA + DSA indexer, and GDP dense projections remain packed over
all ``T`` tokens; only GDP short convolution and recurrence partition into ``gdp_prefill``
(prompt) vs ``gdp_decode`` (decode or speculative verify).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import (
    PreparedAllGather,
    PreparedAllReduce,
    prepare_sampling_broadcast,
)
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.mixed_batch import mixed_sample_rows, mixed_token_capacity
from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
)
from hyperflare_recipes.components.steering import gather_token_steering_scale
from hyperflare_recipes.components.token_state import PreparedTokenState
from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import ERROR, RUNNING, DeviceRequestState, PreparedSampling
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.triton import launch_triton, prepare_triton

from .dcp import ContextParallel, ContextShards
from .decoder import DecoderScratch, DecoderWorkspaces, Mistral5Metadata, PreparedMistral5Decoder
from .gdp import (
    GDPMetadata,
    MixedGDPPacking,
    MixedGDPPartitions,
    MixedGDPScratch,
)
from .mtp import MTPMetadata
from .pool import PAGE_TOKENS, Mistral5StatePool
from .recipe import RECIPE
from .wide_residual import _num_warps_for_block


@triton.jit
def _pack_prompt_shifted_mtp_kernel(
    final_hidden_ptr,
    prompt_indices_ptr,
    prompt_tokens_ptr,
    prompt_previous_ptr,
    before_ptr,
    dst_tokens_ptr,
    dst_hidden_ptr,
    final_hidden_stride: tl.constexpr,
    dst_hidden_stride: tl.constexpr,
    PACKED_TOKENS: tl.constexpr,
    PROMPT_TOKENS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Pack lag-1 shifted ``(token[t+1], hidden[t])`` pairs for the prompt lane into contiguous MTP staging."""
    row = tl.program_id(0).to(tl.int64)
    before = tl.load(before_ptr).to(tl.int64)
    skip = tl.where(before == 0, 1, 0)
    src_p = tl.minimum(row + skip, PROMPT_TOKENS - 1)
    tok = tl.load(prompt_tokens_ptr + src_p)
    tl.store(dst_tokens_ptr + row, tok)

    cols = tl.arange(0, BLOCK_D)
    mask = cols < DIM
    use_prev = (row == 0) & (before > 0)
    if use_prev:
        h = tl.load(prompt_previous_ptr + cols, mask=mask, other=0.0)
    else:
        prev_p = tl.maximum(src_p - 1, 0)
        packed_idx = tl.load(prompt_indices_ptr + prev_p).to(tl.int64)
        ok = (packed_idx >= 0) & (packed_idx < PACKED_TOKENS)
        safe_idx = tl.where(ok, packed_idx, 0)
        h = tl.load(final_hidden_ptr + safe_idx * final_hidden_stride + cols, mask=mask & ok, other=0.0)
    tl.store(dst_hidden_ptr + row * dst_hidden_stride + cols, h, mask=mask)


@dataclass(frozen=True)
class MixedPromptMTPScratch:
    """Shared fixed-address MTP staging buffers reused across serialized MIXED graphs."""

    shifted_tokens: torch.Tensor
    shifted_hidden: torch.Tensor
    prompt_previous: torch.Tensor
    decode_previous: torch.Tensor

    @classmethod
    def allocate(
        cls,
        max_prefill_tokens: int,
        max_batch: int,
        dim: int,
        device: torch.device | str,
    ) -> MixedPromptMTPScratch:
        if any(type(v) is not int or v <= 0 for v in (max_prefill_tokens, max_batch, dim)):
            raise ValueError("MixedPromptMTPScratch dimensions must be positive integers")
        return cls(
            shifted_tokens=torch.zeros((max_prefill_tokens,), dtype=torch.int64, device=device),
            shifted_hidden=torch.zeros((max_prefill_tokens, dim), dtype=torch.bfloat16, device=device),
            prompt_previous=torch.zeros((1, dim), dtype=torch.bfloat16, device=device),
            decode_previous=torch.zeros((max_batch, dim), dtype=torch.bfloat16, device=device),
        )

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.shifted_tokens, self.shifted_hidden, self.prompt_previous, self.decode_previous)


def _prepare_pack_prompt_mtp(
    *,
    final_hidden: torch.Tensor,
    prompt_indices: torch.Tensor,
    prompt_token_ids: torch.Tensor,
    prompt_positions: torch.Tensor,
    prompt_mtp_scratch: MixedPromptMTPScratch,
    tokens: int,
    prefill: int,
    dim: int,
) -> tuple[object, dict[str, object]]:
    """Precompile the zero-alloc prompt shifted-MTP staging Triton kernel."""
    block_d = triton.next_power_of_2(dim)
    opts: dict[str, object] = dict(
        final_hidden_stride=int(final_hidden.stride(0)),
        dst_hidden_stride=int(prompt_mtp_scratch.shifted_hidden.stride(0)),
        PACKED_TOKENS=tokens,
        PROMPT_TOKENS=prefill,
        DIM=dim,
        BLOCK_D=block_d,
        num_warps=_num_warps_for_block(block_d),
    )
    prog = prepare_triton(
        _pack_prompt_shifted_mtp_kernel,
        (
            final_hidden,
            prompt_indices,
            prompt_token_ids[:prefill],
            prompt_mtp_scratch.prompt_previous,
            prompt_positions,
            prompt_mtp_scratch.shifted_tokens[:prefill],
            prompt_mtp_scratch.shifted_hidden[:prefill],
        ),
        (prefill, 1, 1),
        **opts,
    ).compiled
    return prog, opts


def _allocate_role_inputs(inputs, *, rows: int, tokens: int):
    """Allocate fixed-address role-scoped ``BatchInputs`` sharing request tables."""
    device = inputs.token_ids.device
    return replace(
        inputs,
        row_slot_ids=torch.full((rows,), -1, dtype=torch.int32, device=device),
        row_generations=torch.zeros((rows,), dtype=torch.int64, device=device),
        live_rows=torch.zeros((1,), dtype=torch.int32, device=device),
        query_lengths=torch.zeros((rows,), dtype=torch.int32, device=device),
        token_ids=torch.zeros((tokens,), dtype=torch.int64, device=device),
        sample_enabled=torch.zeros((rows,), dtype=torch.int32, device=device),
        steering_scales=(
            None
            if inputs.steering_scales is None
            else torch.zeros((rows,), dtype=torch.float32, device=device)
        ),
        prefill_row=None,
    )


def split_and_validate_mixed_submission(
    inputs,
    requests,
    prompt_inputs,
    decode_inputs,
    *,
    batch: int,
    width: int,
    prefill: int,
    pages: torch.Tensor,
    page_tokens: int = PAGE_TOKENS,
    draft_tables: torch.Tensor | None = None,
    state_capacity: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate a ``MIXED(batch, width, prefill)`` submission and populate role-split inputs.

    Enforces framing bounds (``live_rows in [0, batch]``, ``prefill_row == -1`` or
    ``0 <= prefill_row < live_rows``, non-negative query lengths summing to at most
    ``prefill + (batch - 1) * width``), rejects within-role and cross-role duplicate
    physical slots before any state mutation, validates target and shifted draft page
    tables plus prompt token vocabulary bounds, and masks the prompt lane out of
    ``decode_inputs`` (``row_slot_ids[p_row] = -1``, ``query_lengths[p_row] = 0``).

    Returns ``(validation_input, present_slots, p_row, present)``.
    """
    if inputs.prefill_row is None:
        raise ValueError("MIXED submission validation requires BatchInputs allocated with mixed=True")
    device = requests.generation.device
    capacity = int(requests.capacity)
    blocks = int(inputs.page_tables.shape[1])
    tokens = mixed_token_capacity(batch, width, prefill)
    rows = torch.arange(batch, device=device)
    slot_ids = torch.arange(capacity, device=device)
    block_ids = torch.arange(blocks, device=device)

    live_rows_1d = inputs.live_rows.reshape(1)
    prefill_row_1d = inputs.prefill_row.reshape(1)
    live_rows_ok = (live_rows_1d >= 0) & (live_rows_1d <= batch)
    prefill_row_ok = (prefill_row_1d == -1) | (
        (prefill_row_1d >= 0) & (prefill_row_1d < live_rows_1d) & (prefill_row_1d < batch)
    )
    raw_submitted = rows < live_rows_1d
    submitted = live_rows_ok & raw_submitted
    raw_lengths = inputs.query_lengths[:batch]
    raw_lengths_i64 = raw_lengths.long()
    nonneg_lengths = torch.where(submitted, raw_lengths_i64.clamp_min(0), 0)
    raw_ends = nonneg_lengths.cumsum(0)
    raw_cu = torch.cat((torch.zeros(1, dtype=torch.int64, device=device), raw_ends))
    framing_ok = (
        live_rows_ok
        & prefill_row_ok
        & ~(submitted & (raw_lengths_i64 < 0)).any()
        & (raw_ends[-1:] <= tokens)
    )

    raw_slots = inputs.row_slot_ids[:batch].long()
    safe_raw = raw_slots.clamp(0, capacity - 1)
    raw_resident = (
        raw_submitted
        & (raw_slots >= 0)
        & (raw_slots < capacity)
        & (inputs.row_generations[:batch] == requests.generation.index_select(0, safe_raw))
    )
    # Catch both within-role and cross-role duplicate physical slots.
    raw_dup = (
        (raw_slots[:, None] == raw_slots[None, :]) & raw_resident[:, None] & raw_resident[None, :]
    ).sum(1) > 1
    raw_present = raw_resident & (requests.status.index_select(0, safe_raw) == RUNNING)

    present = framing_ok & (prefill_row_1d >= 0)
    p_row = prefill_row_1d.long().clamp(0, batch - 1)
    is_prompt_row = present & (rows == p_row)

    p_offsets = torch.arange(prefill, device=device)
    prompt_length = torch.where(present, nonneg_lengths.index_select(0, p_row), 0)
    prompt_gather_idx = (raw_cu.index_select(0, p_row) + p_offsets).clamp(0, tokens - 1)
    prompt_tok_valid = present & (p_offsets < prompt_length)
    prompt_tokens = torch.where(prompt_tok_valid, inputs.token_ids.index_select(0, prompt_gather_idx), 0)

    prompt_resident = present & raw_resident.index_select(0, p_row)
    prompt_inputs.row_slot_ids[:1].copy_(
        torch.where(prompt_resident, inputs.row_slot_ids.index_select(0, p_row), -1).reshape(1).to(torch.int32)
    )
    prompt_inputs.row_generations[:1].copy_(inputs.row_generations.index_select(0, p_row).reshape(1))
    prompt_inputs.live_rows.copy_(present.to(torch.int32).reshape(1))
    prompt_inputs.query_lengths[:1].copy_(prompt_length.clamp(0, prefill).to(torch.int32).reshape(1))
    prompt_inputs.token_ids[:prefill].copy_(prompt_tokens)
    prompt_inputs.sample_enabled[:1].copy_(
        torch.where(present, inputs.sample_enabled.index_select(0, p_row), 0).reshape(1).to(torch.int32)
    )
    if prompt_inputs.steering_scales is not None and inputs.steering_scales is not None:
        prompt_inputs.steering_scales[:1].copy_(inputs.steering_scales.index_select(0, p_row).reshape(1))

    decode_lengths = torch.where(is_prompt_row, 0, torch.where(raw_submitted, raw_lengths.clamp(0, width), 0))
    decode_inputs.row_slot_ids[:batch].copy_(torch.where(is_prompt_row, -1, inputs.row_slot_ids[:batch]).to(torch.int32))
    decode_inputs.row_generations[:batch].copy_(inputs.row_generations[:batch])
    # Retain clamped live_rows on framing failure so error completion records still publish.
    decode_inputs.live_rows.copy_(inputs.live_rows.clamp(0, batch).to(torch.int32))
    decode_inputs.query_lengths[:batch].copy_(decode_lengths.to(torch.int32))
    decode_inputs.sample_enabled[:batch].copy_(inputs.sample_enabled[:batch])
    if decode_inputs.steering_scales is not None and inputs.steering_scales is not None:
        decode_inputs.steering_scales[:batch].copy_(inputs.steering_scales[:batch])

    pos_req = requests.consumed_tokens.index_select(0, safe_raw)
    pending = requests.pending_token.index_select(0, safe_raw)
    req_pages = inputs.page_tables.index_select(0, safe_raw)
    state_rows_req = inputs.request_state_rows[:, 0].index_select(0, safe_raw)
    state_row_ok = state_rows_req > 0
    if state_capacity is not None:
        state_row_ok = state_row_ok & (state_rows_req < state_capacity)

    # Prompt row checks (evaluated on rows where is_prompt_row is True).
    p_end = pos_req + raw_lengths_i64
    p_valid = (
        state_row_ok
        & (raw_lengths_i64 > 0)
        & (raw_lengths_i64 <= prefill)
        & (pos_req >= 0)
        & (p_end <= blocks * page_tokens)
    )
    p_valid &= (
        ((req_pages >= 0) & (req_pages < pages))
        | (block_ids >= (p_end[:, None] + page_tokens - 1) // page_tokens)
    ).all(1)
    p_bad_tok = ((prompt_tokens < 0) | (prompt_tokens >= requests.vocab_size)) & prompt_tok_valid
    p_valid &= (pending < 0) & ~p_bad_tok.any()
    if draft_tables is not None:
        p_skip = (pos_req == 0).long()
        p_draft_len = (raw_lengths_i64 - p_skip).clamp_min(0)
        p_draft_start = (pos_req - 1).clamp_min(0)
        p_draft_end = p_draft_start + p_draft_len
        p_valid &= p_draft_end <= draft_tables.shape[1] * page_tokens
        draft_pages = draft_tables.index_select(0, safe_raw)
        p_valid &= (
            ((draft_pages >= 0) & (draft_pages < pages))
            | (block_ids >= (p_draft_end[:, None] + page_tokens - 1) // page_tokens)
        ).all(1)

    # Decode/verify row checks (evaluated on rows where is_prompt_row is False).
    d_len_ok = (raw_lengths_i64 == 1) if width == 1 else ((raw_lengths_i64 >= 1) & (raw_lengths_i64 <= width))
    d_end = pos_req + raw_lengths_i64
    d_valid = (
        state_row_ok
        & d_len_ok
        & (pos_req >= 0)
        & (d_end <= blocks * page_tokens)
    )
    d_valid &= (
        ((req_pages >= 0) & (req_pages < pages))
        | (block_ids >= (d_end[:, None] + page_tokens - 1) // page_tokens)
    ).all(1)
    d_valid &= (pending >= 0) & (pending < requests.vocab_size)
    if draft_tables is not None:
        d_draft_start = (pos_req - 1).clamp_min(0)
        d_draft_end = d_draft_start + raw_lengths_i64
        d_valid &= d_draft_end <= draft_tables.shape[1] * page_tokens
        draft_pages = draft_tables.index_select(0, safe_raw)
        d_valid &= (
            ((draft_pages >= 0) & (draft_pages < pages))
            | (block_ids >= (d_draft_end[:, None] + page_tokens - 1) // page_tokens)
        ).all(1)

    row_valid = torch.where(is_prompt_row, p_valid, d_valid)
    raw_bad = raw_present & (~framing_ok | raw_dup | ~row_valid)
    bad_slots = ((slot_ids[:, None] == raw_slots[None, :]) & raw_bad[None, :]).any(1)
    present_slots = ((slot_ids[:, None] == raw_slots[None, :]) & raw_present[None, :]).any(1)

    validation_input = torch.zeros((1, max(8, 2 * capacity)), dtype=torch.bfloat16, device=device)
    validation_input[0, :capacity].copy_(bad_slots)
    validation_input[0, capacity : 2 * capacity].copy_(present_slots)
    return validation_input, present_slots, p_row, present


def populate_mixed_metadata(
    mixed_meta: Mistral5Metadata,
    prompt_gdp: GDPMetadata,
    decode_gdp: GDPMetadata,
    packing: MixedGDPPacking,
    *,
    inputs,
    prompt_inputs,
    decode_inputs,
    prompt_active: torch.Tensor,
    prompt_before: torch.Tensor,
    prompt_safe: torch.Tensor,
    decode_active: torch.Tensor,
    decode_before: torch.Tensor,
    decode_safe: torch.Tensor,
    decode_limits: torch.Tensor,
    decode_candidates: torch.Tensor,
    p_row: torch.Tensor,
    batch: int,
    width: int,
    prefill: int,
    shards: ContextShards | None = None,
) -> None:
    """Populate unified mixed decoder metadata, role-split GDP metadata, and gather/combine maps.

    Guarantees:
    - Prompt row is masked out of ``decode_gdp`` (``length=0, state_slot=-1,
      initial_state_index=0, final_state_index=0``) so decode/verify operators,
      ``ConvSpeculativeState``, and ``commit_gdp_speculation`` never touch prompt state.
    - When ``prompt_active`` is False (including ``prefill_row == -1``), ``prompt_gdp``
      carries ``num_seqs=0, num_tokens=0, state_slot=-1, initial_state_index=0,
      final_state_index=0``.
    - Padded and inactive token rows receive ``sparse_mqa.request_ids = -1``.
    - ``logit_row_indices`` packs ``batch * width`` decode candidate rows followed by the
      single trailing prompt last-token row.
    """
    device = mixed_meta.token_ids.device
    tokens = mixed_token_capacity(batch, width, prefill)
    decode_cap = batch * width
    blocks = int(inputs.page_tables.shape[1])
    rows = torch.arange(batch, device=device)

    prompt_state_row = inputs.request_state_rows[:, 0].index_select(0, prompt_safe)
    decode_state_rows = inputs.request_state_rows[:, 0].index_select(0, decode_safe)

    # Prompt GDP partition (1 seq, up to prefill tokens).
    p_len_act = torch.where(prompt_active, prompt_inputs.query_lengths[:1], 0).to(torch.int32)
    p_fresh = (prompt_before == 0).view(1)
    prompt_gdp.query_start_loc[0].zero_()
    prompt_gdp.query_start_loc[1:].copy_(p_len_act)
    prompt_gdp.state_slot_ids.copy_(torch.where(prompt_active, prompt_state_row, -1))
    prompt_gdp.state_is_fresh.copy_(p_fresh)
    prompt_gdp.num_accepted_tokens.fill_(1)
    prompt_gdp.initial_state_indices.copy_(torch.where(prompt_active & ~p_fresh, prompt_state_row, 0))
    prompt_gdp.final_state_indices.copy_(torch.where(prompt_active, prompt_state_row, 0))
    prompt_gdp.num_seqs.copy_(prompt_active.to(torch.int32))
    prompt_gdp.num_tokens.copy_(p_len_act)

    # Decode/verify GDP partition (B seqs, prompt row explicitly masked out).
    d_lens = torch.where(decode_active, decode_limits, 0).to(torch.int32)
    d_ends = d_lens.cumsum(0, dtype=torch.int32)
    d_starts = d_ends - d_lens
    d_fresh = decode_before == 0
    decode_gdp.query_start_loc[0].zero_()
    decode_gdp.query_start_loc[1:].copy_(d_ends)
    decode_gdp.state_slot_ids.copy_(torch.where(decode_active, decode_state_rows, -1))
    decode_gdp.state_is_fresh.copy_(d_fresh)
    decode_gdp.num_accepted_tokens.fill_(1)
    decode_gdp.initial_state_indices.copy_(torch.where(decode_active & ~d_fresh, decode_state_rows, 0))
    decode_gdp.final_state_indices.copy_(torch.where(decode_active, decode_state_rows, 0))
    decode_gdp.num_seqs.copy_(decode_inputs.live_rows.clamp(0, batch))
    decode_gdp.num_tokens.copy_(d_ends[-1:])

    # Combined native row framing over all T packed tokens (strictly 1-D index_select/gather, zero D2H syncs).
    p_row_1d = p_row.reshape(1).long().clamp(0, batch - 1)
    is_active_prompt_row = prompt_active[:1] & (rows == p_row_1d)
    comb_lengths = torch.where(is_active_prompt_row, p_len_act[:1], d_lens)
    comb_starts_pos = torch.where(is_active_prompt_row, prompt_before[:1], decode_before)
    comb_ends = comb_lengths.cumsum(0, dtype=torch.int32)
    comb_starts = comb_ends - comb_lengths

    mixed_meta.gdp.query_start_loc[0].zero_()
    mixed_meta.gdp.query_start_loc[1:].copy_(comb_ends)
    mixed_meta.gdp.state_slot_ids.copy_(
        torch.where(is_active_prompt_row, prompt_gdp.state_slot_ids[:1], decode_gdp.state_slot_ids)
    )
    mixed_meta.gdp.state_is_fresh.copy_(
        torch.where(is_active_prompt_row, prompt_gdp.state_is_fresh[:1], decode_gdp.state_is_fresh)
    )
    mixed_meta.gdp.num_accepted_tokens.fill_(1)
    mixed_meta.gdp.initial_state_indices.copy_(
        torch.where(is_active_prompt_row, prompt_gdp.initial_state_indices[:1], decode_gdp.initial_state_indices)
    )
    mixed_meta.gdp.final_state_indices.copy_(
        torch.where(is_active_prompt_row, prompt_gdp.final_state_indices[:1], decode_gdp.final_state_indices)
    )
    mixed_meta.gdp.num_seqs.copy_(decode_inputs.live_rows.clamp(0, batch))
    mixed_meta.gdp.num_tokens.copy_(comb_ends[-1:])

    t_offsets = torch.arange(tokens, dtype=torch.int32, device=device)
    row_idx = (t_offsets[:, None] >= comb_ends[None, :]).sum(1).clamp_max(batch - 1)
    row_idx_l = row_idx.long()
    live = t_offsets < comb_ends[-1:]
    within = (t_offsets - comb_starts.index_select(0, row_idx_l)).long()
    t_is_prompt = live & is_active_prompt_row.index_select(0, row_idx_l)
    t_prompt_src = within.clamp(0, prefill - 1)
    t_decode_src = (d_starts.index_select(0, row_idx_l).long() + within).clamp(0, decode_cap - 1)

    p_offsets = torch.arange(prefill, dtype=torch.int64, device=device)
    packing.prompt_indices.copy_(
        (comb_starts.index_select(0, p_row_1d).long() + p_offsets).clamp(0, tokens - 1)
    )
    packing.prompt_valid.copy_(prompt_active[:1] & (p_offsets < p_len_act[:1].long()))

    d_offsets = torch.arange(decode_cap, dtype=torch.int32, device=device)
    d_row_idx = (d_offsets[:, None] >= d_ends[None, :]).sum(1).clamp_max(batch - 1)
    d_row_idx_l = d_row_idx.long()
    d_within = (d_offsets - d_starts.index_select(0, d_row_idx_l)).long()
    d_live = d_offsets < d_ends[-1:]
    packing.decode_indices.copy_(
        (comb_starts.index_select(0, d_row_idx_l).long() + d_within).clamp(0, tokens - 1)
    )
    packing.decode_valid.copy_(d_live)
    packing.is_prompt.copy_(t_is_prompt)
    packing.prompt_source.copy_(t_prompt_src)
    packing.decode_source.copy_(t_decode_src)

    # Populate packed decode tokens for width-1 PreparedTokenState.consume() verification.
    if width == 1:
        d_packed_tok = torch.where(d_live, decode_candidates[:, 0].index_select(0, d_row_idx_l), 0)
        decode_inputs.token_ids[:decode_cap].copy_(d_packed_tok)

    # Combined Sparse MQA + DSA metadata (padded/inactive tokens strictly get request_ids = -1).
    comb_safe = torch.where(is_active_prompt_row, prompt_safe[:1], decode_safe)
    mixed_meta.sparse_mqa.page_table.copy_(inputs.page_tables.index_select(0, comb_safe))
    mixed_meta.sparse_mqa.token_page_table.copy_(mixed_meta.sparse_mqa.page_table.index_select(0, row_idx_l))
    pos = comb_starts_pos.index_select(0, row_idx_l) + within
    if shards is None:
        page_col = (pos // PAGE_TOKENS).clamp(0, blocks - 1)
        phys_page = mixed_meta.sparse_mqa.token_page_table.gather(1, page_col.unsqueeze(1)).squeeze(1).to(torch.int64)
        valid_pos = live & (phys_page >= 0)
        global_pos = torch.where(valid_pos, pos, -1)
        mixed_meta.sparse_mqa.request_ids.copy_(torch.where(valid_pos, row_idx, -1).to(torch.int32))
        mixed_meta.sparse_mqa.positions.copy_(global_pos)
        mixed_meta.sparse_mqa.slots.copy_(
            torch.where(valid_pos, phys_page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
        )
        mixed_meta.sparse_mqa.cache_lengths.copy_(torch.where(valid_pos, (pos + 1).to(torch.int32), 0))
        if mixed_meta.sparse_mqa.local_positions is not None:
            mixed_meta.sparse_mqa.local_positions.copy_(global_pos)
    else:
        page_col = torch.div(pos.clamp(min=0), shards.page_tokens, rounding_mode="trunc").clamp(0, blocks - 1)
        phys_page = mixed_meta.sparse_mqa.token_page_table.gather(1, page_col.unsqueeze(1)).squeeze(1).to(torch.int64)
        valid_pos = live & (phys_page >= 0)
        global_pos = torch.where(valid_pos, pos, -1)
        mixed_meta.sparse_mqa.request_ids.copy_(torch.where(valid_pos, row_idx, -1).to(torch.int32))
        mixed_meta.sparse_mqa.positions.copy_(global_pos)
        mixed_meta.sparse_mqa.slots.copy_(shards.token_slots(global_pos, mixed_meta.sparse_mqa.token_page_table))
        local_lens = torch.where(valid_pos, shards.local_tokens(pos + 1).to(torch.int32), 0)
        mixed_meta.sparse_mqa.cache_lengths.copy_(local_lens)
        if mixed_meta.sparse_mqa.local_positions is not None:
            mixed_meta.sparse_mqa.local_positions.copy_(local_lens.to(torch.int64) - 1)

    flat_cand = (row_idx_l * width + within.clamp(0, width - 1)).clamp(0, decode_cap - 1)
    decode_tok_at_t = decode_candidates.reshape(-1).index_select(0, flat_cand)
    tok_i64 = torch.where(
        valid_pos,
        torch.where(t_is_prompt, prompt_inputs.token_ids.index_select(0, t_prompt_src), decode_tok_at_t),
        0,
    )
    mixed_meta.token_ids.copy_(tok_i64.to(torch.int32))

    assert mixed_meta.logit_row_indices is not None
    cols = torch.arange(width, dtype=torch.int64, device=device)
    decode_logit_idx = (comb_starts[:, None].long() + cols).clamp(0, tokens - 1).reshape(-1)
    prompt_logit_idx = (comb_ends.index_select(0, p_row_1d).long() - 1).clamp(0, tokens - 1).reshape(1)
    mixed_meta.logit_row_indices[:decode_cap].copy_(decode_logit_idx)
    mixed_meta.logit_row_indices[decode_cap:].copy_(prompt_logit_idx)

    if mixed_meta.steering_scale is not None:
        assert inputs.steering_scales is not None
        mixed_meta.steering_scale.copy_(
            gather_token_steering_scale(inputs.steering_scales[:batch], row_idx, valid_mask=valid_pos)
        )


def _apply_validation_totals(
    requests: DeviceRequestState,
    totals: torch.Tensor,
    present_slots: torch.Tensor,
    *,
    world_size: int,
) -> None:
    capacity = int(requests.capacity)
    participants = totals[0, capacity : 2 * capacity]
    mismatch = (participants > 0) & (participants < world_size)
    bad_slots = present_slots & ((totals[0, :capacity] > 0) | mismatch)
    requests.status.copy_(torch.where(bad_slots, ERROR, requests.status))
    requests.error_code.copy_(torch.where(bad_slots, 32, requests.error_code))


class PreparedMixedW1Core:
    """Shared decoder, metadata, and samplers reused across width-1 non-MTP and MTP MIXED graphs."""

    def __init__(
        self,
        *,
        weights,
        pool: Mistral5StatePool,
        requests: DeviceRequestState,
        inputs,
        workspaces: DecoderWorkspaces,
        shared_prefill_scratch: DecoderScratch,
        shared_mixed_gdp_scratch: MixedGDPScratch,
        completion: CompletionOutputs,
        prompt_completion: CompletionOutputs,
        decode_completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        session,
        runtime,
        prefill_runtime,
        vocabulary_runtime,
        coordinator,
        context: ContextParallel | None,
        batch: int,
        prefill: int,
        stream_overlap: bool,
        indexer_supertile_k: int,
        page_tokens: int,
        name: str,
        shared_token_page_table: torch.Tensor | None = None,
        embedding_runtime=None,
    ) -> None:
        device = pool.backing.device
        blocks = int(inputs.page_tables.shape[1])
        tokens = mixed_token_capacity(batch, 1, prefill)
        sample_rows = mixed_sample_rows(batch, 1)
        has_steering = inputs.steering_scales is not None

        self.weights = weights
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.completion = completion
        self.prompt_completion = prompt_completion
        self.decode_completion = decode_completion
        self.frame = frame
        self.sequence = sequence
        self.batch = batch
        self.prefill = prefill
        self.tokens = tokens
        self.page_tokens = page_tokens
        self.shards: ContextShards | None = None if context is None else context.shards
        self.world_size = int(weights.shard.world_size)

        self.prompt_inputs = _allocate_role_inputs(inputs, rows=1, tokens=prefill)
        self.decode_inputs = _allocate_role_inputs(inputs, rows=batch, tokens=batch)
        self.prompt_gdp = GDPMetadata.allocate(1, device)
        self.decode_gdp = GDPMetadata.allocate(batch, device)
        self.packing = MixedGDPPacking.allocate(prefill, batch, tokens, device)
        self.mixed_metadata = Mistral5Metadata.allocate(
            tokens,
            batch,
            blocks,
            device,
            shared_page_table=False,
            token_page_table=None if shared_token_page_table is None else shared_token_page_table[:tokens],
            use_local_positions=context is not None,
            logit_rows=sample_rows,
            steering=has_steering,
        )
        partitions = MixedGDPPartitions(
            prompt_metadata=self.prompt_gdp,
            decode_metadata=self.decode_gdp,
            decode_mode="decode",
            scratch=shared_mixed_gdp_scratch.slice(prefill, batch),
            packing=self.packing,
        )
        self.mixed_decoder = PreparedMistral5Decoder(
            weights,
            pool,
            self.mixed_metadata,
            mode="mixed",
            session=session,
            workspace=workspaces.main,
            moe_workspace=workspaces.moe if stream_overlap else workspaces.main,
            scratch=shared_prefill_scratch.rows(tokens, logit_rows=sample_rows, gather_logits=True),
            name=name,
            stream_overlap=stream_overlap,
            max_width=1,
            mixed_gdp_partitions=partitions,
            gather_logits=True,
            indexer_supertile_k=indexer_supertile_k,
            runtime=prefill_runtime,
            embedding_runtime=embedding_runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
            context=context,
        )
        self.prompt_token_state = PreparedTokenState(
            requests,
            self.prompt_inputs.token_ids,
            self.prompt_gdp.query_start_loc,
            self.prompt_inputs.row_slot_ids[:1],
            self.prompt_inputs.row_generations[:1],
            self.prompt_inputs.live_rows,
        )
        self.prompt_token_state.prepare()
        self.decode_token_state = PreparedTokenState(
            requests,
            self.decode_inputs.token_ids,
            self.decode_gdp.query_start_loc,
            self.decode_inputs.row_slot_ids[:batch],
            self.decode_inputs.row_generations[:batch],
            self.decode_inputs.live_rows,
        )
        self.decode_token_state.prepare()

        val_buf = torch.zeros((1, max(8, 2 * requests.capacity)), dtype=torch.bfloat16, device=device)
        self.validation = PreparedAllReduce(
            val_buf,
            torch.empty_like(val_buf),
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )
        self.validation.functional(session=session)

        assert self.mixed_decoder.scratch.logits is not None
        logits = self.mixed_decoder.scratch.logits
        self.decode_sampler = PreparedSampling(
            logits[:batch],
            requests,
            self.decode_inputs.row_slot_ids[:batch],
            self.decode_inputs.row_generations[:batch],
            self.decode_inputs.live_rows,
            decode_completion,
            frame,
            sequence,
            sample_enabled=self.decode_inputs.sample_enabled[:batch],
            grammar_delivery=False,
        )
        self.prompt_sampler = PreparedSampling(
            logits[batch:],
            requests,
            self.prompt_inputs.row_slot_ids[:1],
            self.prompt_inputs.row_generations[:1],
            self.prompt_inputs.live_rows,
            prompt_completion,
            frame,
            sequence,
            sample_enabled=self.prompt_inputs.sample_enabled[:1],
            grammar_delivery=False,
        )
        self.decode_sampler.prepare()
        self.prompt_sampler.prepare()
        prepare_sampling_broadcast(
            self.decode_sampler,
            runtime=vocabulary_runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.decode.sampling",
        )
        prepare_sampling_broadcast(
            self.prompt_sampler,
            runtime=vocabulary_runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.prompt.sampling",
        )
        self.decode_sampler.functional(session=session)
        self.prompt_sampler.functional(session=session)

    def run(
        self,
        *,
        spec_ctx=None,
        prompt_mtp_scratch: MixedPromptMTPScratch | None = None,
        pack_prompt_mtp_prog=None,
        pack_prompt_mtp_opts: dict[str, object] | None = None,
    ) -> None:
        draft_tables = None if spec_ctx is None else spec_ctx.draft_tables
        validation_input, present_slots, p_row, _ = split_and_validate_mixed_submission(
            self.inputs,
            self.requests,
            self.prompt_inputs,
            self.decode_inputs,
            batch=self.batch,
            width=1,
            prefill=self.prefill,
            pages=self.pool.memory_capacity[1:],
            page_tokens=self.page_tokens,
            draft_tables=draft_tables,
            state_capacity=self.pool.memory_capacity[:1],
        )
        totals = self.validation(validation_input)
        _apply_validation_totals(self.requests, totals, present_slots, world_size=self.world_size)

        self.prompt_token_state.gather()
        self.decode_token_state.gather()
        prompt_active = self.prompt_token_state.active != 0
        prompt_before = self.prompt_token_state.positions
        decode_active = self.decode_token_state.active != 0
        decode_before = self.decode_token_state.positions
        decode_pending = self.decode_token_state.pending_tokens

        capacity = self.requests.capacity
        prompt_safe = self.prompt_inputs.row_slot_ids[:1].long().clamp(0, capacity - 1)
        decode_safe = self.decode_inputs.row_slot_ids[: self.batch].long().clamp(0, capacity - 1)

        if spec_ctx is not None:
            assert prompt_mtp_scratch is not None
            prompt_state_row = torch.where(
                prompt_active, self.inputs.request_state_rows[:, 0].index_select(0, prompt_safe), 0
            )
            decode_state_rows = torch.where(
                decode_active, self.inputs.request_state_rows[:, 0].index_select(0, decode_safe), 0
            )
            gather_rows(
                self.pool.last_hidden,
                prompt_state_row,
                prompt_mtp_scratch.prompt_previous,
            )
            gather_rows(
                self.pool.last_hidden,
                decode_state_rows,
                prompt_mtp_scratch.decode_previous[: self.batch],
            )

        populate_mixed_metadata(
            self.mixed_metadata,
            self.prompt_gdp,
            self.decode_gdp,
            self.packing,
            inputs=self.inputs,
            prompt_inputs=self.prompt_inputs,
            decode_inputs=self.decode_inputs,
            prompt_active=prompt_active,
            prompt_before=prompt_before,
            prompt_safe=prompt_safe,
            decode_active=decode_active,
            decode_before=decode_before,
            decode_safe=decode_safe,
            decode_limits=self.decode_inputs.query_lengths[: self.batch],
            decode_candidates=decode_pending[:, None],
            p_row=p_row,
            batch=self.batch,
            width=1,
            prefill=self.prefill,
            shards=self.shards,
        )

        logits, final_hidden = self.mixed_decoder()
        assert logits is not None
        b = self.batch
        sel_hidden = self.mixed_decoder.scratch.selected_hidden

        # Prompt commit and sampling.
        save_hidden(
            sel_hidden[b:],
            self.pool.last_hidden,
            self.prompt_gdp.final_state_indices,
            prompt_active.to(torch.int32),
        )
        self.prompt_token_state.consume()
        self.prompt_sampler.run(logits[b:])

        # Decode commit and sampling.
        save_hidden(
            sel_hidden[:b],
            self.pool.last_hidden,
            self.decode_gdp.final_state_indices,
            decode_active.to(torch.int32),
        )
        self.decode_token_state.consume()
        self.decode_sampler.run(logits[:b])

        # MTP cache absorption for both roles when speculation is enabled.
        if spec_ctx is not None:
            assert prompt_mtp_scratch is not None
            assert pack_prompt_mtp_prog is not None and pack_prompt_mtp_opts is not None
            decode_counts = torch.where(decode_active & (decode_before > 0), 1, 0).to(torch.int32)
            spec_ctx.mtp.absorb_batch(
                decode_pending[:, None],
                prompt_mtp_scratch.decode_previous[:b, None, :],
                start_positions=(decode_before - 1).clamp_min(0),
                counts=decode_counts,
                page_tables=spec_ctx.draft_tables.index_select(0, decode_safe),
            )
            p_len = self.prompt_gdp.num_tokens[:1].long()
            p_before = prompt_before[:1]
            p_skip = (p_before == 0).long()
            p_draft_len = torch.where(prompt_active[:1], (p_len - p_skip).clamp_min(0), 0)
            p_draft_start = (p_before - 1).clamp_min(0)
            dst_tokens = prompt_mtp_scratch.shifted_tokens[: self.prefill]
            dst_hidden = prompt_mtp_scratch.shifted_hidden[: self.prefill]
            launch_triton(
                _pack_prompt_shifted_mtp_kernel,
                pack_prompt_mtp_prog,
                (
                    final_hidden,
                    self.packing.prompt_indices,
                    self.prompt_inputs.token_ids[: self.prefill],
                    prompt_mtp_scratch.prompt_previous,
                    prompt_before,
                    dst_tokens,
                    dst_hidden,
                ),
                (self.prefill, 1, 1),
                **pack_prompt_mtp_opts,
            )
            spec_ctx.mtp.absorb_batch(
                dst_tokens.unsqueeze(0),
                dst_hidden.unsqueeze(0),
                start_positions=p_draft_start.view(1),
                counts=p_draft_len.view(1).to(torch.int32),
                page_tables=spec_ctx.draft_tables.index_select(0, prompt_safe),
            )

        if self.decode_completion.speculative_survival is not None:
            self.decode_completion.speculative_survival.fill_(-1.0)
        self.completion.merge(
            self.prompt_completion,
            self.decode_completion,
            self.prompt_inputs.row_slot_ids[0],
            self.frame,
        )


class PreparedMixedW1Round:
    """Callable entry point for ``MIXED(batch, 1, prefill)`` in either plain or MTP mode."""

    def __init__(
        self,
        core: PreparedMixedW1Core,
        *,
        spec_ctx=None,
        prompt_mtp_scratch: MixedPromptMTPScratch | None = None,
    ) -> None:
        self.core = core
        self.spec_ctx = spec_ctx
        self.prompt_mtp_scratch = prompt_mtp_scratch
        self.mixed_decoder = core.mixed_decoder
        self._pack_prog = None
        self._pack_opts: dict[str, object] | None = None
        if spec_ctx is not None:
            assert prompt_mtp_scratch is not None
            self._pack_prog, self._pack_opts = _prepare_pack_prompt_mtp(
                final_hidden=core.mixed_decoder.scratch.final_hidden,
                prompt_indices=core.packing.prompt_indices,
                prompt_token_ids=core.prompt_inputs.token_ids,
                prompt_positions=core.prompt_token_state.positions,
                prompt_mtp_scratch=prompt_mtp_scratch,
                tokens=core.tokens,
                prefill=core.prefill,
                dim=core.weights.config.dim,
            )

    def close(self) -> None:
        pass

    def disposable_tensors(self) -> tuple[torch.Tensor, ...]:
        return ()

    def __call__(self) -> None:
        self.core.run(
            spec_ctx=self.spec_ctx,
            prompt_mtp_scratch=self.prompt_mtp_scratch,
            pack_prompt_mtp_prog=self._pack_prog,
            pack_prompt_mtp_opts=self._pack_opts,
        )


class PreparedMixedSpeculativeRound:
    """Speculative ``MIXED(batch, width > 1, prefill)`` round with exact 10-step isolation.

    Runs MTP draft rollout, ``ConvSpeculativeState`` snapshot/rollback, speculative
    verification/commit, and ``commit_gdp_speculation`` strictly on decode lanes while the
    prompt lane commits in-place through ``gdp_prefill`` and ``prompt_sampler``.
    """

    def __init__(
        self,
        ctx,
        *,
        batch: int,
        width: int,
        prefill: int,
        name: str,
        shared_prefill_scratch: DecoderScratch,
        shared_mixed_gdp_scratch: MixedGDPScratch,
        prompt_mtp_scratch: MixedPromptMTPScratch,
        prompt_completion: CompletionOutputs,
        decode_completion: CompletionOutputs,
        prefill_runtime,
        stream_overlap: bool,
        indexer_supertile_k: int,
        shared_token_page_table: torch.Tensor | None = None,
    ) -> None:
        if width <= 1:
            raise ValueError("PreparedMixedSpeculativeRound requires width > 1")
        self.ctx = ctx
        self.batch = batch
        self.width = width
        self.prefill = prefill
        self.tokens = mixed_token_capacity(batch, width, prefill)
        self.sample_rows = mixed_sample_rows(batch, width)
        self.name = name
        self.vocabulary_parallel = bool(ctx.vocabulary_parallel)
        self.prompt_completion = prompt_completion
        self.decode_completion = decode_completion
        self.prompt_mtp_scratch = prompt_mtp_scratch

        device = ctx.pool.backing.device
        blocks = int(ctx.inputs.page_tables.shape[1])
        vocab = ctx.requests.vocab_size
        cfg = ctx.weights.config
        self.local_vocab = cfg.local_vocab_size(ctx.weights.shard) if self.vocabulary_parallel else vocab
        has_steering = ctx.inputs.steering_scales is not None

        self.prompt_inputs = _allocate_role_inputs(ctx.inputs, rows=1, tokens=prefill)
        self.decode_inputs = _allocate_role_inputs(ctx.inputs, rows=batch, tokens=batch * width)
        self.prompt_gdp = GDPMetadata.allocate(1, device)
        self.decode_gdp = GDPMetadata.allocate(batch, device)
        self.packing = MixedGDPPacking.allocate(prefill, batch * width, self.tokens, device)
        self.gdp_records = ctx.gdp_records_for(batch, width)
        self.conv_state = ctx.conv_state_for_batch(batch, width)
        self._draft_hidden_buf = torch.zeros((batch, cfg.dim), dtype=torch.bfloat16, device=device)

        self.mixed_metadata = Mistral5Metadata.allocate(
            self.tokens,
            batch,
            blocks,
            device,
            shared_page_table=False,
            token_page_table=None if shared_token_page_table is None else shared_token_page_table[: self.tokens],
            use_local_positions=ctx.context is not None,
            logit_rows=self.sample_rows,
            steering=has_steering,
        )
        partitions = MixedGDPPartitions(
            prompt_metadata=self.prompt_gdp,
            decode_metadata=self.decode_gdp,
            decode_mode="verify",
            scratch=shared_mixed_gdp_scratch.slice(prefill, batch * width),
            packing=self.packing,
        )
        self.mixed_decoder = PreparedMistral5Decoder(
            ctx.weights,
            ctx.pool,
            self.mixed_metadata,
            mode="mixed",
            session=ctx.session,
            workspace=ctx.workspaces.main,
            moe_workspace=ctx.workspaces.moe if stream_overlap else ctx.workspaces.main,
            scratch=shared_prefill_scratch.rows(
                self.tokens,
                logit_rows=self.sample_rows,
                gather_logits=not self.vocabulary_parallel,
            ),
            name=f"{name}.target",
            stream_overlap=stream_overlap,
            max_width=width,
            gdp_records=self.gdp_records,
            mixed_gdp_partitions=partitions,
            gather_logits=not self.vocabulary_parallel,
            indexer_supertile_k=indexer_supertile_k,
            runtime=prefill_runtime,
            embedding_runtime=ctx.embedding_runtime,
            vocabulary_runtime=ctx.vocabulary_runtime,
            coordinator=ctx.coordinator,
            context=ctx.context,
        )

        self.prompt_token_state = PreparedTokenState(
            ctx.requests,
            self.prompt_inputs.token_ids,
            self.prompt_gdp.query_start_loc,
            self.prompt_inputs.row_slot_ids[:1],
            self.prompt_inputs.row_generations[:1],
            self.prompt_inputs.live_rows,
        )
        self.prompt_token_state.prepare()
        self.decode_token_state = PreparedTokenState(
            ctx.requests,
            self.decode_inputs.token_ids,
            self.decode_gdp.query_start_loc,
            self.decode_inputs.row_slot_ids[:batch],
            self.decode_inputs.row_generations[:batch],
            self.decode_inputs.live_rows,
        )
        self.decode_token_state.prepare()

        val_buf = torch.zeros((1, max(8, 2 * ctx.requests.capacity)), dtype=torch.bfloat16, device=device)
        self.validation = PreparedAllReduce(
            val_buf,
            torch.empty_like(val_buf),
            runtime=ctx.runtime,
            coordinator=ctx.coordinator,
            session=ctx.session,
            name=f"{name}.validation",
        )
        self.validation.functional(session=ctx.session)

        # Prompt sampler (always full-vocab; on TP>1 gather only the single prompt logit row).
        logits_dtype = torch.float32 if cfg.unemb_logits_in_fp32 else torch.bfloat16
        self.prompt_vocab_gather: PreparedAllGather | None = None
        self._prompt_full_logits: torch.Tensor | None = None
        if self.vocabulary_parallel:
            assert self.mixed_decoder.scratch.local_logits is not None
            prompt_local = self.mixed_decoder.scratch.local_logits[batch * width :]
            self._prompt_full_logits = torch.zeros((1, vocab), dtype=logits_dtype, device=device)
            self.prompt_vocab_gather = PreparedAllGather(
                prompt_local,
                self._prompt_full_logits,
                runtime=ctx.vocabulary_runtime,
                coordinator=ctx.coordinator,
                session=ctx.session,
                name=f"{name}.prompt.vocab_ag",
            )
            self.prompt_vocab_gather.functional(session=ctx.session)
            prompt_logits_example = self._prompt_full_logits
        else:
            assert self.mixed_decoder.scratch.logits is not None
            prompt_logits_example = self.mixed_decoder.scratch.logits[batch * width :]

        self.prompt_sampler = PreparedSampling(
            prompt_logits_example,
            ctx.requests,
            self.prompt_inputs.row_slot_ids[:1],
            self.prompt_inputs.row_generations[:1],
            self.prompt_inputs.live_rows,
            prompt_completion,
            ctx.frame,
            ctx.sequence,
            sample_enabled=self.prompt_inputs.sample_enabled[:1],
            grammar_delivery=False,
        )
        self.prompt_sampler.prepare()
        prepare_sampling_broadcast(
            self.prompt_sampler,
            runtime=ctx.vocabulary_runtime,
            session=ctx.session,
            coordinator=ctx.coordinator,
            name=f"{name}.prompt.sampling",
        )
        self.prompt_sampler.functional(session=ctx.session)

        # Decode speculative proposal, verification, and commit bound to decode_inputs.
        drafts_example = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
        candidates_example = torch.zeros((batch, width), dtype=torch.int64, device=device)
        valid_example = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        seed_example = torch.zeros((batch,), dtype=torch.int64, device=device)
        offset_example = torch.zeros((batch,), dtype=torch.int64, device=device)
        decode_row_args = (
            ctx.requests,
            self.decode_inputs.row_slot_ids[:batch],
            self.decode_inputs.row_generations[:batch],
            self.decode_inputs.live_rows,
        )
        decode_limits = self.decode_inputs.query_lengths[:batch]

        self.sharded_proposal = None
        self.sharded_logprobs: PreparedVocabularyParallelLogprobs | None = None
        self._has_raw_lse = False
        if self.vocabulary_parallel:
            from hyperflare_recipes.components.vocabulary_sampling import (
                NORM_STATS_WORDS,
                PreparedVocabularyBlockVerification,
                PreparedVocabularySoftmax,
                sampling_policy_uses_filters,
            )

            self._norm_stats_words = NORM_STATS_WORDS
            self.sampling_layouts = {}
            assert self.mixed_decoder.scratch.local_logits is not None
            local_vocab = self.local_vocab
            start = ctx.weights.shard.rank * local_vocab
            logits_bw = self.mixed_decoder.scratch.local_logits[: batch * width].view(batch, width, local_vocab)
            probs_example = torch.zeros((batch, width - 1, local_vocab), dtype=torch.float32, device=device)
            draft_norm_stats_example = torch.zeros(
                (batch, width - 1, NORM_STATS_WORDS), dtype=torch.float32, device=device
            )
            target_probs_example = torch.empty((batch, width, local_vocab), dtype=torch.float32, device=device)
            target_valid_example = torch.empty((batch, width), dtype=torch.bool, device=device)
            target_norm_stats_example = torch.empty(
                (batch, width, NORM_STATS_WORDS), dtype=torch.float32, device=device
            )
            raw_lse_example = (
                torch.empty((batch, width), dtype=torch.float32, device=device)
                if decode_completion.logprobs is not None
                else None
            )
            self._has_raw_lse = raw_lse_example is not None
            sharded_options = dict(
                start=start,
                runtime=ctx.sampling_runtime,
                session=ctx.session,
                coordinator=ctx.coordinator,
                token_limits=decode_limits,
            )
            self.proposals = ()
            assert ctx.mtp._decode.logits is not None
            draft_logits_example = ctx.mtp._decode.logits[:batch, None, :].expand(batch, width - 1, -1)
            self.sharded_proposal = PreparedVocabularySoftmax(
                draft_logits_example,
                probs_example,
                valid_example,
                *decode_row_args,
                drafts_example,
                seeds=seed_example,
                offsets=offset_example,
                tokens=drafts_example,
                norm_stats=draft_norm_stats_example,
                grammar_delivery=False,
                name=f"{name}.proposal",
                **sharded_options,
            )
            self.sharded_proposal.prepare()
            self.target_dist = PreparedVocabularySoftmax(
                logits_bw,
                target_probs_example,
                target_valid_example,
                *decode_row_args,
                drafts_example,
                apply_filters=sampling_policy_uses_filters(RECIPE.sampling_defaults),
                norm_stats=target_norm_stats_example,
                raw_lse=raw_lse_example,
                logprob_requested=decode_completion.requested if raw_lse_example is not None else None,
                grammar_delivery=False,
                name=f"{name}.target",
                **sharded_options,
            )
            self.target_dist.prepare()
            self.verify_op = PreparedVocabularyBlockVerification(
                probs_example,
                drafts_example,
                target_probs_example,
                *decode_row_args,
                rng=ctx.rng,
                draft_valid=valid_example,
                target_valid=target_valid_example,
                draft_norm_stats=draft_norm_stats_example,
                target_norm_stats=target_norm_stats_example,
                name=f"{name}.verification",
                **sharded_options,
            )
            self.verify_op.prepare()
            self.sharded_logprobs = PreparedVocabularyParallelLogprobs(
                logits_bw,
                decode_completion,
                *decode_row_args[1:],
                ctx.frame,
                vocabulary=vocab,
                offset=start,
                runtime=ctx.logprob_runtime,
                session=ctx.session,
                coordinator=ctx.coordinator,
                name=f"{name}.logprobs",
                raw_lse=raw_lse_example,
            )
            self.commit_op = PreparedSpeculativeCommit(
                ctx.requests,
                self.verify_op.output,
                candidates_example,
                *decode_row_args[1:],
                decode_completion,
                ctx.frame,
                ctx.sequence,
                logprobs=self.sharded_logprobs,
                rng=ctx.rng,
                token_limits=decode_limits,
                grammar_delivery=False,
            )
            self.commit_op.prepare()
            self.sharded_proposal.functional(session=ctx.session)
            self.target_dist.functional(session=ctx.session)
            self.verify_op.functional(session=ctx.session)
            self.commit_op.functional(session=ctx.session)
        else:
            self._norm_stats_words = 0
            self.sampling_layouts = {
                "target": PreparedSpeculativeDistributions.scratch_layout(batch, width, vocab),
                "verify": PreparedStochasticVerification.scratch_layout(batch, width, vocab),
                "proposal": PreparedDraftDistribution.scratch_layout(batch, 1, vocab),
            }
            draft_logits_example = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)
            probs_example = torch.zeros((batch, width - 1, vocab), dtype=torch.float32, device=device)
            sampled_example = torch.zeros((batch,), dtype=torch.int64, device=device)
            sampling_scratch = self._sampling_scratch(device)

            assert self.mixed_decoder.scratch.logits is not None
            logits_bw = self.mixed_decoder.scratch.logits[: batch * width].view(batch, width, vocab)

            self.target_dist = PreparedSpeculativeDistributions(
                logits_bw,
                *decode_row_args,
                drafts_example,
                token_limits=decode_limits,
                workspace=sampling_scratch["target"],
                grammar_delivery=False,
            )
            self.proposals = tuple(
                PreparedDraftDistribution(
                    draft_logits_example,
                    *decode_row_args,
                    drafts_example,
                    prefix_offset=step,
                    seed=seed_example,
                    offset=offset_example,
                    sampled=sampled_example,
                    workspace=sampling_scratch["proposal"],
                )
                for step in range(width - 1)
            )
            self.target_dist.prepare()
            for proposal in self.proposals:
                proposal.prepare()
            self.verify_op = PreparedStochasticVerification(
                probs_example,
                drafts_example,
                self.target_dist.probabilities,
                *decode_row_args,
                rng=ctx.rng,
                draft_valid=valid_example,
                target_valid=self.target_dist.valid,
                token_limits=decode_limits,
                workspace=sampling_scratch["verify"],
            )
            self.verify_op.prepare()
            prepare_sampling_broadcasts(
                self.proposals,
                self.verify_op,
                collectives=ctx.collectives,
                session=ctx.session,
                name=name,
            )
            self.commit_op = PreparedSpeculativeCommit(
                ctx.requests,
                self.verify_op.output,
                candidates_example,
                *decode_row_args[1:],
                decode_completion,
                ctx.frame,
                ctx.sequence,
                logits=logits_bw,
                rng=ctx.rng,
                token_limits=decode_limits,
                grammar_delivery=False,
            )
            self.commit_op.prepare()
            self.target_dist.functional(session=ctx.session)
            for proposal in self.proposals:
                proposal.functional(session=ctx.session)
            self.verify_op.functional(session=ctx.session)
            self.commit_op.functional(session=ctx.session)

        self._pack_prog, self._pack_opts = _prepare_pack_prompt_mtp(
            final_hidden=self.mixed_decoder.scratch.final_hidden,
            prompt_indices=self.packing.prompt_indices,
            prompt_token_ids=self.prompt_inputs.token_ids,
            prompt_positions=self.prompt_token_state.positions,
            prompt_mtp_scratch=prompt_mtp_scratch,
            tokens=self.tokens,
            prefill=self.prefill,
            dim=cfg.dim,
        )

    def close(self) -> None:
        pass

    def disposable_tensors(self) -> tuple[torch.Tensor, ...]:
        if self._prompt_full_logits is None:
            return (self._draft_hidden_buf,)
        return (self._draft_hidden_buf, self._prompt_full_logits)

    def _sampling_scratch(self, device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
        return {
            role: {
                key: torch.empty(shape, dtype=dtype, device=device)
                for key, (shape, dtype) in layout.items()
            }
            for role, layout in self.sampling_layouts.items()
        }

    def _run_mtp_draft_step(
        self,
        tokens: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        page_tables: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one MTP decode step on ``decode_lane(batch)`` for active decode lanes only."""
        mtp = self.ctx.mtp
        b = self.batch
        d = mtp.decode_lane(b)
        src_pages = int(page_tables.shape[1])
        meta = MTPMetadata.for_decode_batch(
            positions, page_tables, active_mask=active_mask, shards=self.ctx.shards
        )

        d.token_ids[:b].copy_(tokens)
        d.input_hidden[:b].copy_(hidden)
        d.metadata.positions[:b].copy_(meta.positions)
        d.metadata.slot_mapping[:b].copy_(meta.slot_mapping)
        d.metadata.cache_lengths[:b].copy_(meta.cache_lengths)
        d.metadata.page_table[:b, :src_pages].copy_(meta.page_table)
        if src_pages < d.max_pages:
            d.metadata.page_table[:b, src_pages:].fill_(-1)
        if b < d.rows:
            d.token_ids[b:].zero_()
            d.input_hidden[b:].zero_()
            d.metadata.positions[b:].fill_(-1)
            d.metadata.slot_mapping[b:].fill_(-1)
            d.metadata.cache_lengths[b:].zero_()
            d.metadata.page_table[b:].fill_(-1)

        d.run_full(compute_logits=True)
        assert d.logits is not None
        self._draft_hidden_buf.copy_(d.output_hidden[:b])
        if not self.vocabulary_parallel and mtp.vocab_all_gather is not None:
            full_logits = mtp.vocab_all_gather(d.logits, mtp.full_logits_buffer(d.rows))
            return self._draft_hidden_buf, full_logits[:b]
        return self._draft_hidden_buf, d.logits[:b]

    def __call__(self) -> None:
        ctx = self.ctx
        b, w, prefill = self.batch, self.width, self.prefill
        dim = ctx.weights.config.dim
        vocab = ctx.requests.vocab_size
        device = ctx.inputs.token_ids.device

        # 1. Split inputs via prefill_row and validate both roles with one collective reduction.
        scratch = self._sampling_scratch(device)
        validation_input, present_slots, p_row, _ = split_and_validate_mixed_submission(
            ctx.inputs,
            ctx.requests,
            self.prompt_inputs,
            self.decode_inputs,
            batch=b,
            width=w,
            prefill=prefill,
            pages=ctx.pool.memory_capacity[1:],
            page_tokens=ctx.page_tokens,
            draft_tables=ctx.draft_tables,
            state_capacity=ctx.pool.memory_capacity[:1],
        )
        totals = self.validation(validation_input)
        _apply_validation_totals(ctx.requests, totals, present_slots, world_size=ctx.weights.shard.world_size)

        self.prompt_token_state.gather()
        self.decode_token_state.gather()
        prompt_active = self.prompt_token_state.active != 0
        prompt_before = self.prompt_token_state.positions
        decode_active = self.decode_token_state.active != 0
        decode_before = self.decode_token_state.positions
        decode_pending = self.decode_token_state.pending_tokens

        capacity = ctx.requests.capacity
        prompt_slots = self.prompt_inputs.row_slot_ids[:1].long()
        prompt_safe = prompt_slots.clamp(0, capacity - 1)
        decode_slots = self.decode_inputs.row_slot_ids[:b].long()
        decode_safe = decode_slots.clamp(0, capacity - 1)
        decode_limits = self.decode_inputs.query_lengths[:b]
        prompt_state_row = ctx.inputs.request_state_rows[:, 0].index_select(0, prompt_safe)
        decode_state_rows = ctx.inputs.request_state_rows[:, 0].index_select(0, decode_safe)
        slot_ids = torch.arange(capacity, device=device)

        # 2. Snapshot prompt_previous[1, dim] and decode_previous[B, dim] before target forward overwrites pool.last_hidden.
        prompt_previous = self.prompt_mtp_scratch.prompt_previous
        decode_previous = self.prompt_mtp_scratch.decode_previous[:b]
        gather_rows(ctx.pool.last_hidden, torch.where(prompt_active, prompt_state_row, 0), prompt_previous)
        gather_rows(ctx.pool.last_hidden, torch.where(decode_active, decode_state_rows, 0), decode_previous)

        # 3. Run W - 1 MTP draft rollout steps on decode lanes only (prompt row is masked inactive).
        base_offset = torch.where(
            ctx.draft_generation.index_select(0, decode_safe) == ctx.requests.generation.index_select(0, decode_safe),
            ctx.draft_offset.index_select(0, decode_safe),
            0,
        )
        seed = ctx.requests.seed.view(torch.int64).index_select(0, decode_safe) ^ DRAFT_RNG_DOMAIN
        decode_draft_tables = ctx.draft_tables.index_select(0, decode_safe)
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros((b, w - 1, self.local_vocab), dtype=torch.float32, device=device)
        valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        draft_norm_stats = (
            torch.zeros((b, w - 1, self._norm_stats_words), dtype=torch.float32, device=device)
            if self.vocabulary_parallel
            else None
        )
        gates = None
        if self.vocabulary_parallel and self.sharded_proposal is not None:
            gates = self.sharded_proposal.prepare_proposal_step_gates(decode_limits, valid=valid, tokens=drafts)
        else:
            sampled = torch.zeros_like(decode_before)

        draft_hidden = decode_previous
        for step in range(w - 1):
            proposing = decode_active & (step < decode_limits - 1)
            raw_token = decode_pending if step == 0 else drafts[:, step - 1]
            token = torch.where(proposing, raw_token, 0)
            draft_pos = decode_before - 1 + step
            draft_hidden, draft_logits = self._run_mtp_draft_step(
                token,
                draft_hidden,
                draft_pos,
                decode_draft_tables,
                proposing,
            )
            if self.vocabulary_parallel:
                assert self.sharded_proposal is not None
                self.sharded_proposal.run_step(
                    step,
                    draft_logits[:, None, :].expand(b, w - 1, -1),
                    drafts,
                    seeds=seed,
                    offsets=base_offset,
                    tokens=drafts,
                    probabilities=probabilities,
                    valid=valid,
                    norm_stats=draft_norm_stats,
                    token_limits=decode_limits,
                    step_gates=gates,
                )
            else:
                self.proposals[step].run(
                    scratch["proposal"],
                    draft_logits.view(b, 1, vocab),
                    candidates=drafts,
                    seed=seed,
                    offset=base_offset + 4 * step,
                    sampled=sampled,
                )
                probabilities[:, step].copy_(scratch["proposal"]["probabilities"][:, 0])
                drafts[:, step].copy_(sampled)
                valid[:, step].copy_(scratch["proposal"]["valid"][:, 0] & proposing)

        match = decode_active[None, :] & (decode_slots[None, :] == slot_ids[:, None])
        matched = match.any(1)
        base = torch.where(match, base_offset[None, :], 0).sum(1)
        ctx.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), ctx.draft_offset))
        ctx.draft_generation.copy_(torch.where(matched, ctx.requests.generation, ctx.draft_generation))

        # 4. Pack unified mixed metadata + role-split GDP metadata (prompt masked out of decode_gdp).
        candidates = torch.cat((decode_pending[:, None], drafts), dim=1)
        populate_mixed_metadata(
            self.mixed_metadata,
            self.prompt_gdp,
            self.decode_gdp,
            self.packing,
            inputs=ctx.inputs,
            prompt_inputs=self.prompt_inputs,
            decode_inputs=self.decode_inputs,
            prompt_active=prompt_active,
            prompt_before=prompt_before,
            prompt_safe=prompt_safe,
            decode_active=decode_active,
            decode_before=decode_before,
            decode_safe=decode_safe,
            decode_limits=decode_limits,
            decode_candidates=candidates,
            p_row=p_row,
            batch=b,
            width=w,
            prefill=prefill,
            shards=ctx.shards,
        )

        # 5. Snapshot ConvSpeculativeState for decode lanes only (prompt row carries null slot 0).
        self.conv_state.snapshot_history(
            self.decode_gdp.initial_state_indices,
            self.decode_gdp.num_seqs,
            batch_limit=b,
        )

        # 6. Run unified packed decoder (partitioned GDP prefill + verify).
        verify_logits, final_hidden = self.mixed_decoder()
        assert verify_logits is not None
        sel_hidden = self.mixed_decoder.scratch.selected_hidden

        # 7. Save prompt last_hidden, advance prompt consumed_tokens, and sample prompt lane into prompt_completion.
        save_hidden(
            sel_hidden[b * w :],
            ctx.pool.last_hidden,
            self.prompt_gdp.final_state_indices,
            prompt_active.to(torch.int32),
        )
        self.prompt_token_state.consume()
        if self.vocabulary_parallel:
            assert self.prompt_vocab_gather is not None and self._prompt_full_logits is not None
            prompt_logits = self.prompt_vocab_gather(verify_logits[b * w :], self._prompt_full_logits)
        else:
            prompt_logits = verify_logits[b * w :]
        self.prompt_sampler.run(prompt_logits)

        # 8. Verify + commit decode lanes into decode_completion, commit GDP + rollback conv for decode lanes only,
        # and save accepted decode last_hidden.
        if self.vocabulary_parallel:
            logits_bw = verify_logits[: b * w].view(b, w, self.local_vocab)
            target_norm_stats = torch.empty((b, w, self._norm_stats_words), dtype=torch.float32, device=device)
            raw_lse = torch.empty((b, w), dtype=torch.float32, device=device) if self._has_raw_lse else None
            target_probs, target_valid, _ = self.target_dist.run(
                logits_bw,
                drafts,
                norm_stats=target_norm_stats,
                token_limits=decode_limits,
                raw_lse=raw_lse,
            )
            acceptance = self.verify_op.run(
                probabilities,
                drafts,
                target_probs,
                valid,
                target_valid,
                token_limits=decode_limits,
                draft_norm_stats=draft_norm_stats,
                target_norm_stats=target_norm_stats,
            )
            committed = self.commit_op(logits_bw, acceptance=acceptance, inputs=candidates, raw_lse=raw_lse)
        else:
            logits_bw = verify_logits[: b * w].view(b, w, vocab)
            self.target_dist.run(scratch["target"], logits_bw, candidates=drafts)
            acceptance = self.verify_op.run(
                scratch["verify"],
                probabilities,
                scratch["target"]["probabilities"],
                scratch["target"]["valid"],
                drafts=drafts,
                draft_valid=valid,
            )
            committed = self.commit_op(logits_bw, acceptance=acceptance, inputs=candidates)

        emitted = committed.emitted_count.to(torch.int32)
        self.mixed_decoder.commit_gdp_speculation(
            source_state_indices=self.decode_gdp.initial_state_indices,
            accepted_lens=emitted,
            num_seqs=self.decode_gdp.num_seqs,
            final_state_indices=self.decode_gdp.final_state_indices,
        )
        self.conv_state.rollback_speculative_tail(
            self.decode_gdp.state_slot_ids,
            emitted,
            self.decode_gdp.num_seqs,
            final_state_indices=self.decode_gdp.final_state_indices,
            batch_limit=b,
        )

        hidden_bw = sel_hidden[: b * w].view(b, w, dim)
        last_col = (emitted - 1).clamp_min(0).long().view(b, 1, 1).expand(b, 1, dim)
        last_hidden = hidden_bw.gather(1, last_col).squeeze(1)
        decode_emitted = decode_active & (emitted > 0)
        save_hidden(
            last_hidden,
            ctx.pool.last_hidden,
            torch.where(decode_emitted, decode_state_rows, 0),
            decode_emitted.to(torch.int32),
        )

        # 9. Serialize MTP absorption on shared MTPPool: accepted decode rows, then shifted prompt rows.
        context_bw = torch.cat((decode_previous[:, None, :], hidden_bw[:, :-1, :]), dim=1)
        ctx.mtp.absorb_batch(
            candidates,
            context_bw,
            start_positions=(decode_before - 1).clamp_min(0),
            counts=torch.where(decode_active, emitted, 0),
            page_tables=decode_draft_tables,
        )

        p_len = self.prompt_gdp.num_tokens[:1].long()
        p_before = prompt_before[:1]
        p_skip = (p_before == 0).long()
        p_draft_len = torch.where(prompt_active[:1], (p_len - p_skip).clamp_min(0), 0)
        p_draft_start = (p_before - 1).clamp_min(0)
        dst_tokens = self.prompt_mtp_scratch.shifted_tokens[:prefill]
        dst_hidden = self.prompt_mtp_scratch.shifted_hidden[:prefill]
        launch_triton(
            _pack_prompt_shifted_mtp_kernel,
            self._pack_prog,
            (
                final_hidden,
                self.packing.prompt_indices,
                self.prompt_inputs.token_ids[:prefill],
                prompt_previous,
                prompt_before,
                dst_tokens,
                dst_hidden,
            ),
            (prefill, 1, 1),
            **self._pack_opts,
        )
        ctx.mtp.absorb_batch(
            dst_tokens.unsqueeze(0),
            dst_hidden.unsqueeze(0),
            start_positions=p_draft_start.view(1),
            counts=p_draft_len.view(1).to(torch.int32),
            page_tables=ctx.draft_tables.index_select(0, prompt_safe),
        )

        # 10. Merge role-private completions into the active frame's shared completion buffers.
        ctx.completion.merge(
            self.prompt_completion,
            self.decode_completion,
            self.prompt_inputs.row_slot_ids[0],
            ctx.frame,
        )


__all__ = [
    "MixedPromptMTPScratch",
    "PreparedMixedSpeculativeRound",
    "PreparedMixedW1Core",
    "PreparedMixedW1Round",
    "populate_mixed_metadata",
    "split_and_validate_mixed_submission",
]
