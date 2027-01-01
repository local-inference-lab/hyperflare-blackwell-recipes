# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU GLM-5.4 Layer-78 MTP speculative proposals, verification, and cache commits.

Cycle-1 128-token SWA uses a 256-slot continuation ring per looped layer (128-token live
window + 128-slot rollback headroom). Writing up to ``W <= 6`` speculative tokens into
``pos & 255 .. (pos + W - 1) & 255`` never overwrites any live window token in
``[pos - 128 .. pos - 1]``, so advancing ``consumed_tokens`` by ``accepted_count`` retires
rejected Cycle-1 ring entries with zero rollback copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.paged_batch import (
    Metadata,
    gather_rotary_offset,
    prepare_batch,
)
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from ignition.components.grammar_delivery import publish_grammar_proposals
from ignition.components.state import gather_rows, save_hidden

from .config import Glm54Config, PAGE_TOKENS
from .decoder import Glm54DecoderScratch, PreparedGlm54Decoder
from .generation import Glm54LmHeadScratch
from .mtp import Glm54MtpScratch, PreparedGlm54Mtp
from .pool import ContinuationPool
from .weights import Glm54ModelWeights


# ---------------------------------------------------------------------------
# Zero-alloc Triton packers for MTP draft steps, target verify, and MTP absorb
# ---------------------------------------------------------------------------


@triton.jit
def _pack_draft_step_kernel(
    ActivePtr,
    LimitsPtr,
    BeforePtr,
    RotaryOffsetPtr,
    StateRowsPtr,
    DraftPageTablePtr,
    SeqPosOutPtr,
    Pos1dOutPtr,
    SlotMapOutPtr,
    StateSlotOutPtr,
    ReqOutPtr,
    SeqLensOutPtr,
    STEP_IDX: tl.constexpr,
    BATCH: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Pack one autoregressive Layer-78 MTP draft step (``B`` tokens at ``before - 1 + STEP_IDX``)."""
    row = tl.program_id(0)
    if row >= BATCH:
        return
    act = tl.load(ActivePtr + row) != 0
    lim = tl.load(LimitsPtr + row).to(tl.int64)
    before = tl.load(BeforePtr + row).to(tl.int64)
    delta = tl.load(RotaryOffsetPtr + row).to(tl.int64)
    state_row = tl.load(StateRowsPtr + row).to(tl.int32)

    dpos = before - 1 + STEP_IDX
    proposing = act & (STEP_IDX < lim - 1) & (dpos >= 0)
    tl.store(SeqPosOutPtr + row, tl.where(proposing, dpos, -1).to(tl.int32))
    tl.store(Pos1dOutPtr + row, tl.where(proposing, tl.maximum(dpos + delta, 0), 0))
    tl.store(StateSlotOutPtr + row, tl.where(proposing, state_row, -1))
    tl.store(ReqOutPtr + row, row.to(tl.int32))
    tl.store(SeqLensOutPtr + row, tl.where(proposing, dpos + 1, 0).to(tl.int32))

    lpage = dpos // PAGE_SIZE
    in_table = proposing & (lpage < TABLE_WIDTH)
    phys_page = tl.load(DraftPageTablePtr + row * TABLE_WIDTH + lpage, mask=in_table, other=-1).to(tl.int64)
    slot_ok = in_table & (phys_page >= 0)
    slot = tl.where(slot_ok, phys_page * PAGE_SIZE + (dpos - lpage * PAGE_SIZE), -1).to(tl.int32)
    tl.store(SlotMapOutPtr + row, slot)


@triton.jit
def _pack_verify_or_absorb_kernel(
    ActivePtr,
    CountsPtr,
    BeforePtr,
    RotaryOffsetPtr,
    StateRowsPtr,
    PageTablePtr,
    SeqPosOutPtr,
    Pos1dOutPtr,
    SlotMapOutPtr,
    StateSlotOutPtr,
    ReqOutPtr,
    SeqLensOutPtr,
    POS_SHIFT: tl.constexpr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Pack ``B x W`` candidate positions for target verification (``POS_SHIFT=0``) or MTP absorb (``POS_SHIFT=-1``)."""
    tid = tl.program_id(0)
    row = tid // WIDTH
    col = tid % WIDTH
    if row >= BATCH:
        return
    act = tl.load(ActivePtr + row) != 0
    cnt = tl.load(CountsPtr + row).to(tl.int64)
    before = tl.load(BeforePtr + row).to(tl.int64)
    delta = tl.load(RotaryOffsetPtr + row).to(tl.int64)
    state_row = tl.load(StateRowsPtr + row).to(tl.int32)

    if col == 0:
        end_len = tl.where(act & (cnt > 0), tl.maximum(before + POS_SHIFT + cnt, 0), 0)
        tl.store(SeqLensOutPtr + row, end_len.to(tl.int32))

    pos = before + POS_SHIFT + col
    live = act & (col < cnt) & (pos >= 0)
    tl.store(SeqPosOutPtr + tid, tl.where(live, pos, -1).to(tl.int32))
    tl.store(Pos1dOutPtr + tid, tl.where(live, tl.maximum(pos + delta, 0), 0))
    tl.store(StateSlotOutPtr + tid, tl.where(live, state_row, -1))
    tl.store(ReqOutPtr + tid, row.to(tl.int32))

    lpage = pos // PAGE_SIZE
    in_table = live & (lpage < TABLE_WIDTH)
    phys_page = tl.load(PageTablePtr + row * TABLE_WIDTH + lpage, mask=in_table, other=-1).to(tl.int64)
    slot_ok = in_table & (phys_page >= 0)
    slot = tl.where(slot_ok, phys_page * PAGE_SIZE + (pos - lpage * PAGE_SIZE), -1).to(tl.int32)
    tl.store(SlotMapOutPtr + tid, slot)


class Glm54SpeculativePreparation:
    """Shared state and reusable scratch for GLM-5.4 Layer-78 MTP speculative rounds."""

    def __init__(
        self,
        weights: Glm54ModelWeights,
        pool: ContinuationPool,
        requests,
        inputs,
        *,
        decode_scratch: Glm54DecoderScratch,
        mtp_decode_scratch: Glm54MtpScratch,
        mtp_prefill_scratch: Glm54MtpScratch,
        lm_head_scratch: Glm54LmHeadScratch,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        session,
        shard,
        kernel_cache: Path,
        queue_header: torch.Tensor | None = None,
        shared_stream: torch.cuda.Stream | None = None,
        compute_sms: int | None = None,
        shadow_heads=None,
        shadow_next_heads=None,
        mla_workspace: torch.Tensor | None = None,
        max_batch: int = 16,
        max_width: int = 4,
    ) -> None:
        self.weights = weights
        self.config: Glm54Config = weights.config
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.decode_scratch = decode_scratch
        self.mtp_decode_scratch = mtp_decode_scratch
        self.mtp_prefill_scratch = mtp_prefill_scratch
        self.lm_head_scratch = lm_head_scratch
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.session = session
        self.shard = shard
        self.kernel_cache = kernel_cache
        self.queue_header = queue_header
        self.shared_stream = shared_stream
        self.compute_sms = compute_sms
        self.shadow_heads = shadow_heads
        self.shadow_next_heads = shadow_next_heads
        self.mla_workspace = mla_workspace

        device = pool.backing.device
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_tables = torch.full_like(inputs.page_tables, -1)
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

        # Shared disposable round buffers sliced across every (B, W) speculative graph (~1.3 GiB HBM saved).
        mb = int(max_batch)
        mw = int(max_width)
        mbw = mb * mw
        h = self.config.hidden_size
        v = requests.vocab_size
        self.shared_previous = torch.empty((mb, h), dtype=torch.bfloat16, device=device)
        self.shared_draft_hidden = torch.empty((mb, h), dtype=torch.bfloat16, device=device)
        self.shared_draft_logits = torch.empty((mb, v), dtype=torch.bfloat16, device=device)
        self.shared_probabilities = torch.zeros((mb, max(mw - 1, 1), v), dtype=torch.float32, device=device)
        self.shared_target_embeds = torch.empty((mbw, h), dtype=torch.bfloat16, device=device)
        self.shared_target_hidden = torch.empty((mbw, h), dtype=torch.bfloat16, device=device)
        self.shared_absorb_context = torch.empty((mbw, h), dtype=torch.bfloat16, device=device)
        self.shared_target_ws = {
            k: torch.empty(shape, dtype=dtype, device=device)
            for k, (shape, dtype) in PreparedSpeculativeDistributions.scratch_layout(mb, mw, v).items()
        }
        self.shared_verify_ws = {
            k: torch.empty(shape, dtype=dtype, device=device)
            for k, (shape, dtype) in PreparedStochasticVerification.scratch_layout(mb, mw, v).items()
        }
        self.shared_proposal_ws = (
            {
                k: torch.empty(shape, dtype=dtype, device=device)
                for k, (shape, dtype) in PreparedDraftDistribution.scratch_layout(mb, 1, v).items()
            }
            if mw > 1
            else {}
        )

    def disposable_tensors(self) -> list[torch.Tensor]:
        return [
            self.shared_previous,
            self.shared_draft_hidden,
            self.shared_draft_logits,
            self.shared_probabilities,
            self.shared_target_embeds,
            self.shared_target_hidden,
            self.shared_absorb_context,
            *self.shared_target_ws.values(),
            *self.shared_verify_ws.values(),
            *self.shared_proposal_ws.values(),
        ]

    def build_prefill_absorb(self, tokens: int) -> PreparedGlm54Mtp:
        scratch = self.mtp_prefill_scratch.slice(tokens, self.config, batch_size=1, is_prefill=True, cache_only=True)
        return PreparedGlm54Mtp(
            self.weights,
            scratch,
            kernel_cache=self.kernel_cache,
            is_prefill=True,
            cache_only=True,
            shared_stream=self.shared_stream,
            compute_sms=self.compute_sms,
        )

    def build_target_decoder(self, batch: int, width: int) -> PreparedGlm54Decoder:
        tokens = batch * width
        scratch = self.decode_scratch.slice(tokens, self.config, batch_size=batch, is_prefill=False)
        return PreparedGlm54Decoder(
            self.weights,
            scratch,
            kernel_cache=self.kernel_cache,
            is_prefill=False,
            queue_header=self.queue_header,
            shared_stream=self.shared_stream,
            compute_sms=self.compute_sms,
            shadow_heads=self.shadow_heads,
            shadow_next_heads=self.shadow_next_heads,
            mla_workspace=self.mla_workspace,
        )

    def build_draft_mtp(self, batch: int) -> PreparedGlm54Mtp:
        scratch = self.mtp_decode_scratch.slice(batch, self.config, batch_size=batch, is_prefill=False, cache_only=False)
        return PreparedGlm54Mtp(
            self.weights,
            scratch,
            kernel_cache=self.kernel_cache,
            is_prefill=False,
            cache_only=False,
            shared_stream=self.shared_stream,
            compute_sms=self.compute_sms,
            mla_workspace=self.mla_workspace,
        )

    def build_absorb_mtp(self, batch: int, width: int) -> PreparedGlm54Mtp:
        tokens = batch * width
        scratch = self.mtp_decode_scratch.slice(tokens, self.config, batch_size=batch, is_prefill=False, cache_only=True)
        return PreparedGlm54Mtp(
            self.weights,
            scratch,
            kernel_cache=self.kernel_cache,
            is_prefill=False,
            cache_only=True,
            shared_stream=self.shared_stream,
            compute_sms=self.compute_sms,
        )


class PreparedGlm54SpeculativeRound:
    """Captured single-GPU GLM-5.4 Layer-78 MTP draft -> 106L target verify -> commit -> absorb round."""

    def __init__(self, owner: Glm54SpeculativePreparation, batch: int, width: int, name: str) -> None:
        self.owner = owner
        self.batch = int(batch)
        self.width = int(width)
        self.name = name

        o, b, w = owner, self.batch, self.width
        device = o.pool.backing.device
        blocks = int(o.inputs.page_tables.shape[1])
        h = o.config.hidden_size
        v = o.requests.vocab_size
        bw = b * w

        self.validator = prepare_batch(
            o.inputs,
            o.requests,
            Metadata.allocate(b, b, blocks, device, max_query_tokens=1),
            mode="decode",
            shard=o.shard,
            pool=o.pool,
            page_tokens=PAGE_TOKENS,
        )
        self.validation = PreparedAllReduce(
            self.validator.validation_input,
            self.validator.validation_sum,
            runtime=None,
            coordinator=None,
            session=o.session,
            name=f"{name}.validation",
        )
        self.decoder = o.build_target_decoder(b, w)
        self.draft = o.build_draft_mtp(b) if w > 1 else None
        self.absorb = o.build_absorb_mtp(b, w)

        # Zero-copy sliced shared round buffers (never execute concurrently across graphs)
        self.previous = o.shared_previous[:b]
        self.draft_hidden = o.shared_draft_hidden[:b]
        self.draft_logits = o.shared_draft_logits[:b]
        self.drafts = torch.zeros((b, max(w - 1, 1)), dtype=torch.int64, device=device)
        self.probabilities = o.shared_probabilities.reshape(-1)[: b * max(w - 1, 1) * v].view(b, max(w - 1, 1), v)
        self.valid = torch.zeros((b, max(w - 1, 1)), dtype=torch.bool, device=device)
        self.sampled = torch.zeros((b,), dtype=torch.int64, device=device)
        self.candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        self.target_tok_idx = torch.zeros((bw,), dtype=torch.int64, device=device)
        self.target_embeds = o.shared_target_embeds[:bw]
        self.target_hidden = o.shared_target_hidden[:bw]
        self.absorb_context = o.shared_absorb_context[:bw]

        # Per-step / per-round MLA packed int32 buffers
        self.draft_seq_pos = torch.empty((b,), dtype=torch.int32, device=device)
        self.draft_pos_1d = torch.empty((b,), dtype=torch.int64, device=device)
        self.draft_slot_map = torch.empty((b,), dtype=torch.int32, device=device)
        self.draft_state_slots = torch.empty((b,), dtype=torch.int32, device=device)
        self.draft_req = torch.empty((b,), dtype=torch.int32, device=device)
        self.draft_seq_lens = torch.empty((b,), dtype=torch.int32, device=device)

        self.target_seq_pos = torch.empty((bw,), dtype=torch.int32, device=device)
        self.target_pos_1d = torch.empty((bw,), dtype=torch.int64, device=device)
        self.target_slot_map = torch.empty((bw,), dtype=torch.int32, device=device)
        self.target_state_slots = torch.empty((bw,), dtype=torch.int32, device=device)
        self.target_req = torch.empty((bw,), dtype=torch.int32, device=device)
        self.target_seq_lens = torch.empty((b,), dtype=torch.int32, device=device)

        # Sampling & verification scratch sliced from shared buffers (zero per-graph VRAM duplication)
        def _slice_ws(shared_ws: dict[str, torch.Tensor], layout: dict[str, tuple[tuple[int, ...], torch.dtype]]):
            out = {}
            for k, (shape, dtype) in layout.items():
                numel = 1
                for dim in shape:
                    numel *= int(dim)
                out[k] = shared_ws[k].reshape(-1)[:numel].view(*shape)
                assert out[k].dtype == dtype
            return out

        self.sampling_layouts = {
            "target": PreparedSpeculativeDistributions.scratch_layout(b, w, v),
            "verify": PreparedStochasticVerification.scratch_layout(b, w, v),
        }
        if w > 1:
            self.sampling_layouts["proposal"] = PreparedDraftDistribution.scratch_layout(b, 1, v)
        self.sampling_scratch = {
            "target": _slice_ws(o.shared_target_ws, self.sampling_layouts["target"]),
            "verify": _slice_ws(o.shared_verify_ws, self.sampling_layouts["verify"]),
        }
        if w > 1:
            self.sampling_scratch["proposal"] = _slice_ws(o.shared_proposal_ws, self.sampling_layouts["proposal"])

        row_args = (o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)
        limits = o.inputs.query_lengths[:b]
        target_logits = o.lm_head_scratch.logits[:bw].view(b, w, v)
        draft_slice = self.drafts[:, : max(w - 1, 0)]
        prob_slice = self.probabilities[:, : max(w - 1, 0), :]
        valid_slice = self.valid[:, : max(w - 1, 0)]
        row_offsets = torch.arange(0, bw, w, dtype=torch.int32, device=device)
        self._row_offsets = row_offsets

        self.target_dist = PreparedSpeculativeDistributions(
            target_logits,
            *row_args,
            draft_slice,
            token_limits=limits,
            row_offsets=row_offsets,
            workspace=self.sampling_scratch["target"],
        )
        self.target_dist.prepare()

        seed_dummy = torch.zeros((b,), dtype=torch.int64, device=device)
        offset_dummy = torch.zeros((b,), dtype=torch.int64, device=device)
        self.proposals = tuple(
            PreparedDraftDistribution(
                self.draft_logits.view(b, 1, v),
                *row_args,
                draft_slice,
                prefix_offset=i,
                seed=seed_dummy,
                offset=offset_dummy,
                sampled=self.sampled,
                workspace=self.sampling_scratch["proposal"],
            )
            for i in range(w - 1)
        )
        for p in self.proposals:
            p.prepare()

        self.verify = PreparedStochasticVerification(
            prob_slice,
            draft_slice,
            self.target_dist.probabilities,
            *row_args,
            rng=o.rng,
            draft_valid=valid_slice,
            target_valid=self.target_dist.valid,
            token_limits=limits,
            workspace=self.sampling_scratch["verify"],
        )
        self.verify.prepare()

        self.commit = PreparedSpeculativeCommit(
            o.requests,
            self.verify.output,
            self.candidates,
            *row_args[1:],
            o.completion,
            o.frame,
            o.sequence,
            logits=target_logits,
            rng=o.rng,
            token_limits=limits,
        )
        self.commit.prepare()

        self.target_dist.functional(session=o.session)
        for p in self.proposals:
            p.functional(session=o.session)
        self.verify.functional(session=o.session)
        self.commit.functional(session=o.session)
        self.validation.functional(session=o.session)
        self.validator.functional()

        self.compilation_variant = (
            "grammar"
            if getattr(self.target_dist, "grammar_delivery", None) is not None
            or getattr(self.commit, "grammar_delivery", None) is not None
            else "shared"
        )

    def __call__(self) -> None:
        self.forward()

    def forward(self) -> None:
        o, b, w = self.owner, self.batch, self.width
        bw = b * w
        device = o.inputs.token_ids.device
        slots = o.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        limits = o.inputs.query_lengths[:b]

        # 1. Validate active rows & page table bounds for [before, before + limits)
        validation, present = self.validator.validate()
        before = o.requests.consumed_tokens[safe]
        end = before + limits
        pages = o.inputs.page_tables[safe]
        block_ids = torch.arange(pages.shape[1], device=device)
        required = block_ids < (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
        bad = (limits < 1) | (limits > w) | (end > pages.shape[1] * PAGE_TOKENS)
        bad |= (required & ((pages < 0) | (pages >= o.pool.memory_capacity[1]))).any(1)
        slot_ids = torch.arange(o.requests.capacity, device=device)
        bad_slots = ((slot_ids[:, None] == slots[None]) & bad[None]).any(1)
        validation[0, : o.requests.capacity].add_(bad_slots)

        validated = self.validator.begin(self.validation(validation), present=present)
        active = validated.lengths > 0
        state_rows = o.inputs.request_state_rows[safe, 0]
        pending = o.requests.pending_token[safe]
        draft_pages = o.draft_tables[safe]
        rotary_offset = gather_rotary_offset(o.pool.rotary_offset, state_rows)
        gather_rows(o.pool.last_hidden, state_rows, self.previous)

        # 2. Autoregressive Layer-78 MTP draft loop (W - 1 steps at M = B)
        base_offset = torch.where(o.draft_generation[safe] == o.requests.generation[safe], o.draft_offset[safe], 0)
        seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        draft_slice = self.drafts[:, : max(w - 1, 0)]
        prob_slice = self.probabilities[:, : max(w - 1, 0), :]
        valid_slice = self.valid[:, : max(w - 1, 0)]
        if w > 1:
            draft_slice.zero_()
            prob_slice.zero_()
            valid_slice.zero_()
            self.draft_hidden.copy_(self.previous)
            assert self.draft is not None
            for i in range(w - 1):
                tok_in = pending if i == 0 else self.drafts[:, i - 1]
                _pack_draft_step_kernel[(b,)](
                    active,
                    limits,
                    before,
                    rotary_offset,
                    state_rows,
                    draft_pages,
                    self.draft_seq_pos,
                    self.draft_pos_1d,
                    self.draft_slot_map,
                    self.draft_state_slots,
                    self.draft_req,
                    self.draft_seq_lens,
                    STEP_IDX=i,
                    BATCH=b,
                    TABLE_WIDTH=int(draft_pages.shape[1]),
                    PAGE_SIZE=PAGE_TOKENS,
                    num_warps=4,
                )
                _, head_normed = self.draft.forward(
                    tok_in,
                    self.draft_hidden,
                    o.pool,
                    positions=self.draft_pos_1d,
                    seq_positions=self.draft_seq_pos,
                    slot_mapping=self.draft_slot_map,
                    block_table=draft_pages,
                    requests=self.draft_req,
                    state_slots=self.draft_state_slots,
                    seq_lens=self.draft_seq_lens,
                    cache_only=False,
                )
                self.draft_hidden.copy_(head_normed)
                o.lm_head_scratch.project(head_normed, o.weights.lm_head, out=self.draft_logits)
                self.proposals[i].run(
                    self.sampling_scratch["proposal"],
                    self.draft_logits.view(b, 1, -1),
                    candidates=draft_slice,
                    seed=seed,
                    offset=base_offset + 4 * i,
                    sampled=self.sampled,
                )
                proposing = active & (i < limits - 1) & (before - 1 + i >= 0)
                prob_slice[:, i].copy_(self.sampling_scratch["proposal"]["probabilities"][:, 0])
                draft_slice[:, i].copy_(self.sampled)
                valid_slice[:, i].copy_(self.sampling_scratch["proposal"]["valid"][:, 0] & proposing)

            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            o.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), o.draft_offset))
            o.draft_generation.copy_(torch.where(matched, o.requests.generation, o.draft_generation))

        # 3. Target 106L LoopLM verification (M = B * W)
        self.candidates[:, 0].copy_(pending)
        if w > 1:
            self.candidates[:, 1:].copy_(draft_slice)

        gd = getattr(self.target_dist, "grammar_delivery", None)
        if gd is not None:
            row_counts = torch.where(active, limits, 0).to(torch.int32)
            num_tokens_t = row_counts.sum().view(1)
            publish_grammar_proposals(
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                self._row_offsets,
                row_counts,
                o.inputs.live_rows,
                num_tokens_t,
                draft_slice,
                o.requests.generation,
                o.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                o.sequence,
            )

        _pack_verify_or_absorb_kernel[(bw,)](
            active,
            limits,
            before,
            rotary_offset,
            state_rows,
            pages,
            self.target_seq_pos,
            self.target_pos_1d,
            self.target_slot_map,
            self.target_state_slots,
            self.target_req,
            self.target_seq_lens,
            POS_SHIFT=0,
            BATCH=b,
            WIDTH=w,
            TABLE_WIDTH=int(pages.shape[1]),
            PAGE_SIZE=PAGE_TOKENS,
            num_warps=4,
        )
        self.target_tok_idx.copy_(self.candidates.reshape(-1))
        self.target_tok_idx.clamp_(0, o.config.vocab_size - 1)
        torch.index_select(o.weights.embedding, 0, self.target_tok_idx, out=self.target_embeds)
        self.decoder.forward(
            self.target_embeds,
            o.pool,
            positions=self.target_pos_1d,
            seq_positions=self.target_seq_pos,
            slot_mapping=self.target_slot_map,
            block_table=pages,
            requests=self.target_req,
            state_slots=self.target_state_slots,
            seq_lens=self.target_seq_lens,
            out_hidden=self.target_hidden,
            apply_final_norm=True,
        )
        target_logits = o.lm_head_scratch.project(self.target_hidden, o.weights.lm_head).view(b, w, -1)

        # 4. Stochastic chain verification & request-state commit
        self.target_dist.run(
            self.sampling_scratch["target"],
            target_logits,
            candidates=draft_slice,
            **({"row_offsets": self._row_offsets} if gd is not None else {}),
        )
        acceptance = self.verify.run(
            self.sampling_scratch["verify"],
            prob_slice,
            self.sampling_scratch["target"]["probabilities"],
            self.sampling_scratch["target"]["valid"],
            drafts=draft_slice,
            draft_valid=valid_slice,
        )
        committed = self.commit(target_logits, acceptance=acceptance, inputs=self.candidates)
        counts = committed.emitted_count

        # Save endpoint normalized hidden state for the accepted prefix into pool.last_hidden.
        # Cycle-1 256-slot SWA ring requires zero rollback because W <= 6 << 128 headroom.
        row_arange = torch.arange(b, device=device)
        endpoint_idx = row_arange * w + (counts - 1).clamp(0, w - 1).long()
        selected_h = self.target_hidden.index_select(0, endpoint_idx)
        save_hidden(selected_h, o.pool.last_hidden, state_rows, (counts > 0).int())

        # 5. Absorb accepted target (token, prev_hidden) pairs into Layer-78 MTP draft KV & index cache
        ctx_view = self.absorb_context.view(b, w, o.config.hidden_size)
        ctx_view[:, 0, :].copy_(self.previous)
        if w > 1:
            ctx_view[:, 1:, :].copy_(self.target_hidden.view(b, w, o.config.hidden_size)[:, :-1, :])
        _pack_verify_or_absorb_kernel[(bw,)](
            active,
            counts,
            before,
            rotary_offset,
            state_rows,
            draft_pages,
            self.target_seq_pos,
            self.target_pos_1d,
            self.target_slot_map,
            self.target_state_slots,
            self.target_req,
            self.target_seq_lens,
            POS_SHIFT=-1,
            BATCH=b,
            WIDTH=w,
            TABLE_WIDTH=int(draft_pages.shape[1]),
            PAGE_SIZE=PAGE_TOKENS,
            num_warps=4,
        )
        self.absorb.forward(
            self.candidates.reshape(-1),
            self.absorb_context,
            o.pool,
            positions=self.target_pos_1d,
            seq_positions=self.target_seq_pos,
            slot_mapping=self.target_slot_map,
            block_table=draft_pages,
            requests=self.target_req,
            state_slots=self.target_state_slots,
            seq_lens=self.target_seq_lens,
            cache_only=True,
        )


__all__ = ["Glm54SpeculativePreparation", "PreparedGlm54SpeculativeRound"]
