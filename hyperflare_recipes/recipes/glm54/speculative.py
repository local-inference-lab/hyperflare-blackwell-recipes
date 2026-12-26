# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured GLM-5.4 MTP proposals, IndexShare draft iteration, packed verification, and SWA commits."""

from __future__ import annotations

import torch
import triton

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from ignition.components.state import gather_rows, scatter_rows

from .batch import PreparedBatch, gather_mrope_delta, pack_speculative_metadata
from .contract import LOOP_SWA_WINDOW
from .mla import HIDDEN_SIZE
from .mtp import DraftMetadata, MTPScratch, PreparedGlm54MTP
from .stack import PreparedGlm54Stack
from .state import LAST_MROPE_POSITION_REGION, MROPE_DELTA_REGION, DecoderMetadata


def _append_draft_slot(
    topk: tuple[torch.Tensor, torch.Tensor],
    new_slots: torch.Tensor,
    active: torch.Tensor,
    *,
    step_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extend iteration-0 MTP top-k slots with the current draft token's physical slot.

    When ``selected_lengths < width`` (history shorter than 2,048 tokens), the
    new slot appends at ``selected_lengths`` and increments the length so the
    drafter attends over the complete causal prefix. When already saturated at
    ``width``, the new slot replaces column ``width - step_index`` so every
    consecutive draft token in the round remains visible alongside the top
    history slots from iteration 0.
    """
    indices, lengths = topk
    width = int(indices.shape[1])
    valid = active & (new_slots >= 0)
    fallback_col = max(0, width - step_index)
    insert_col = torch.where(lengths < width, lengths.to(torch.int64), fallback_col).clamp(0, width - 1)
    updated_indices = indices.clone()
    rows = torch.arange(indices.shape[0], device=indices.device)
    current = updated_indices[rows, insert_col]
    updated_indices[rows, insert_col] = torch.where(valid, new_slots.to(torch.int32), current)
    updated_lengths = torch.where(valid, (lengths + 1).clamp_max(width), lengths)
    return updated_indices, updated_lengths


class SpeculativePreparation:
    """Shared resources, draft page tables, and RNG state for GLM-5.4 MTP speculation."""

    def __init__(
        self,
        weights,
        pool,
        requests,
        inputs,
        scratch,
        prefill_scratch,
        *,
        session,
        workspace,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        runtime,
        vocabulary_runtime,
        coordinator,
        max_cache_pages: int | None = None,
        prefill_tokens: int | None = None,
        decode_tokens: int | None = None,
        sampling_runtime=None,
        logprob_runtime=None,
        sampling_defaults=None,
        dcp=None,
    ) -> None:
        if weights.mtp is None or pool.draft is None:
            raise ValueError("GLM-5.4 speculative preparation requires loaded MTP weights and draft pool")
        self.weights = weights
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.max_cache_pages = max_cache_pages
        self.page_tokens = pool.page_tokens
        self.dcp = dcp
        self.dcp_size = 1 if dcp is None else int(dcp.dcp_size)
        self.dcp_rank = None if dcp is None else dcp.rank_tensor
        first_loop = next(iter(pool.decoder.loop_layers.values()), None)
        self.loop_swa_window = LOOP_SWA_WINDOW if first_loop is None else int(first_loop.window_tokens)
        blocks = int(inputs.page_tables.shape[1])
        device = pool.backing.device

        self.draft_scratch: dict[str, MTPScratch] = {}
        if prefill_tokens:
            prefill_view = prefill_scratch.rows(prefill_tokens, "prefill", sample_rows=1)
            self.draft_scratch["prefill"] = MTPScratch(
                embedded=prefill_view.embedding,
                joined=torch.zeros((prefill_tokens, 2 * HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
                residual=prefill_view.attention_output,
                normalized=prefill_view.mlp_output,
                attention_output=prefill_view.attention_output,
                mlp_output=prefill_view.mlp_output,
                hidden=prefill_view.embedding,
                attention=prefill_view.mla,
                moe=None,
            )
        if decode_tokens:
            self.draft_scratch["decode"] = MTPScratch.allocate(
                decode_tokens,
                weights.shard.world_size,
                blocks,
                "decode",
                device,
                page_tokens=self.page_tokens,
                moe=True,
                dcp_size=self.dcp_size,
            )

        self.scratch = scratch
        self.session = session
        self.workspace = workspace
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.collectives = dict(
            runtime=runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
        )
        self.sampling_runtime = sampling_runtime
        self.logprob_runtime = logprob_runtime
        self.vocabulary_parallel = sampling_runtime is not None
        self.sampling_defaults = sampling_defaults
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_tables = torch.full_like(inputs.page_tables, -1)
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

    def release_examples(self) -> None:
        """Release declaration-only scratch examples after graph catalog construction."""
        self.scratch = None
        self.draft_scratch = {}

    def draft(
        self,
        metadata: DraftMetadata,
        name: str,
        *,
        cache_only: bool = False,
        mode: str = "decode",
    ) -> PreparedGlm54MTP:
        shared = self.draft_scratch.get(mode)
        scratch = None if shared is None else shared.rows(int(metadata.token_ids.numel()), mode)
        return PreparedGlm54MTP(
            self.weights,
            self.pool.draft,
            metadata,
            mode=mode,
            session=self.session,
            name=name,
            workspace=self.workspace,
            cache_only=cache_only,
            max_cache_pages=self.max_cache_pages,
            page_tokens=self.page_tokens,
            scratch=scratch,
            vocabulary_parallel=self.vocabulary_parallel,
            dcp=self.dcp,
            **self.collectives,
        )


class PreparedPrefill:
    """Run target prefill and absorb prompt ``(token, prev_hidden)`` pairs into MTP layer 78."""

    def __init__(self, owner: SpeculativePreparation, generation, name: str) -> None:
        self.owner = owner
        self.generation = generation
        self.compilation_variant = getattr(generation, "compilation_variant", "shared")
        self.tokens = int(generation.batch.tokens)
        device = owner.inputs.token_ids.device
        metadata = DraftMetadata(
            self.tokens,
            1,
            int(owner.inputs.page_tables.shape[1]),
            device,
            page_tokens=owner.page_tokens,
        )
        self.absorb = owner.draft(metadata, f"{name}.absorb", cache_only=True, mode="prefill")
        self.absorb.functional(session=owner.session)

    def rebind_pages(self, pages=None) -> None:
        self.absorb.rebind_pages()
        self.generation.rebind_pages(pages)

    def __call__(self) -> None:
        self.forward()

    def forward(self):
        o, g = self.owner, self.generation
        device = o.inputs.token_ids.device
        slot = o.inputs.row_slot_ids[:1].to(torch.int64).clamp(0, o.requests.capacity - 1)
        state_row = o.inputs.request_state_rows[slot, 0].to(torch.int64)
        before = o.requests.consumed_tokens[slot]
        previous = torch.empty((1, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        gather_rows(o.pool.reserved_region("last_hidden"), state_row, previous)
        prev_pos = torch.empty((1, 3), dtype=torch.int64, device=device)
        gather_rows(o.pool.reserved_region(LAST_MROPE_POSITION_REGION), state_row, prev_pos)

        target = g.forward()
        target_metadata, feedback = target.metadata, target.feedback
        if feedback is None:
            raise RuntimeError("MTP prefill absorption requires target decoder full_feedback")

        length = target_metadata.indexed.num_tokens.to(torch.int64)
        skip = (before == 0).to(torch.int64)
        draft_length = (length - skip).clamp_min(0)
        start_pos = (before - 1).clamp_min(0)
        rows = torch.arange(self.tokens, device=device)
        indices = (rows + skip[0]).clamp_max(self.tokens - 1)
        hidden = feedback[(indices - 1).clamp_min(0)]
        hidden = torch.where(((rows == 0) & (before[0] > 0))[:, None], previous, hidden)

        target_mrope = target_metadata.indexed.mrope_positions
        shifted_mrope = target_mrope[:, (indices - 1).clamp_min(0)]
        prev_mrope = prev_pos[0].reshape(3, 1).expand(3, self.tokens)
        draft_mrope = torch.where(((rows == 0) & (before[0] > 0))[None, :], prev_mrope, shifted_mrope)

        metadata = DraftMetadata.pack(
            o.inputs.row_slot_ids[:1],
            draft_length,
            start_pos,
            target_metadata.token_ids[indices],
            hidden,
            o.draft_tables,
            capacity=self.tokens,
            state_rows=o.inputs.request_state_rows,
            page_tokens=o.page_tokens,
            mrope_positions=draft_mrope,
            dcp_rank=o.dcp_rank,
            dcp_size=o.dcp_size,
        )
        self.absorb.absorb(metadata)
        return target


class PreparedSpeculativeDecode:
    """Execute multi-step GLM-5.4 MTP drafting, packed target verification, and SWA/MTP commits.

    Draft iterations ``0 .. width - 2`` run MTP layer 78 sequentially with
    ``index_share_for_mtp_iteration=True`` reusing iteration 0's physical top-k
    indices extended with newly drafted token slots. Target verification runs
    ``PreparedGlm54Stack`` over all ``batch * width`` packed candidates; in
    ring-SWA mode (``not pool.paged_swa`` and ``width > 1``), cycle-1 SWA writes
    stage through a transient chunk buffer and commit only the accepted prefix
    after rejection sampling so rejected drafts never corrupt live ring slots.
    """

    def __init__(self, owner: SpeculativePreparation, batch: int, width: int, name: str) -> None:
        self.owner = owner
        self.batch = batch
        self.width = width
        self.name = name

        o, b, w = owner, batch, width
        device = o.pool.backing.device
        blocks = int(o.inputs.page_tables.shape[1])
        self.swa_blocks = blocks if o.pool.paged_swa else 1
        self.vocabulary_parallel = o.vocabulary_parallel
        self.columns = (
            int(o.scratch.local_logits.shape[1])
            if self.vocabulary_parallel
            else int(o.requests.vocab_size)
        )
        self.sampling_layouts = (
            {}
            if self.vocabulary_parallel
            else {
                "target": PreparedSpeculativeDistributions.scratch_layout(b, w, o.requests.vocab_size),
                "verify": PreparedStochasticVerification.scratch_layout(b, w, o.requests.vocab_size),
            }
        )
        if w > 1 and not self.vocabulary_parallel:
            self.sampling_layouts["proposal"] = PreparedDraftDistribution.scratch_layout(
                b, 1, o.requests.vocab_size
            )
        self.sampling_scratch = self._sampling_scratch(device)

        has_steering = o.inputs.steering_scales is not None
        self.metadata = DecoderMetadata.allocate(
            b * w,
            b,
            blocks,
            device,
            samples=b * w,
            swa_blocks=self.swa_blocks,
            steering=has_steering,
        )
        self.metadata = DecoderMetadata(
            token_ids=self.metadata.token_ids,
            sample_indices=torch.arange(b * w, dtype=torch.int64, device=device),
            indexed=self.metadata.indexed,
            steering_scale=self.metadata.steering_scale,
        )

        self.validator = PreparedBatch(
            o.inputs,
            o.requests,
            self.metadata,
            mode="speculative",
            shard=o.weights.shard,
            pool=o.pool,
            dcp_rank=o.dcp_rank,
            dcp_size=o.dcp_size,
            verification_width=w,
        )
        validation = torch.empty(
            (1, max(8, 2 * o.requests.capacity)), dtype=torch.bfloat16, device=device
        )
        self.validation = PreparedAllReduce(
            validation,
            torch.empty_like(validation),
            runtime=o.collectives["runtime"],
            coordinator=o.collectives["coordinator"],
            session=o.session,
            name=f"{name}.validation",
        )

        self.decoder = PreparedGlm54Stack(
            o.weights,
            o.scratch.rows(b * w, "decode", sample_rows=b * w),
            o.pool.decoder,
            self.metadata,
            mode="decode",
            session=o.session,
            name=f"{name}.target",
            workspace=o.workspace,
            page_tokens=o.page_tokens,
            max_cache_pages=o.max_cache_pages,
            vocabulary_parallel=self.vocabulary_parallel,
            record_swa=bool(w > 1 and not o.pool.paged_swa),
            verification_width=w,
            memory_capacity=o.pool.memory_capacity,
            dcp=o.dcp,
            **o.collectives,
        )

        self.draft_metadata = DraftMetadata(b, b, blocks, device, page_tokens=o.page_tokens)
        self.draft = o.draft(self.draft_metadata, f"{name}.draft") if w > 1 else None
        self.draft_logits = None if self.draft is None else self.draft.logits
        self.absorb_metadata = DraftMetadata(b * w, b, blocks, device, page_tokens=o.page_tokens)
        self.absorb = o.draft(self.absorb_metadata, f"{name}.absorb", cache_only=True)

        self.before = torch.zeros(b, dtype=torch.int64, device=device)
        self.candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        self.drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        self.probabilities = torch.zeros((b, w - 1, self.columns), dtype=torch.float32, device=device)
        self.valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        self.seed, self.offset, self.base_offset, self.sampled = (
            torch.zeros_like(self.before) for _ in range(4)
        )
        self.operations = None
        self.compilation_variant = "shared"

    def _prepare_sharded_sampling(self):
        from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
        from hyperflare_recipes.components.vocabulary_sampling import (
            PreparedVocabularyBlockVerification,
            PreparedVocabularySoftmax,
            sampling_policy_uses_filters,
        )

        o, b, w = self.owner, self.batch, self.width
        rows = (o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)
        limits = o.inputs.query_lengths[:b]
        start = o.weights.shard.rank * self.columns
        shared = dict(session=o.session, coordinator=o.collectives["coordinator"])
        options = dict(start=start, runtime=o.sampling_runtime, token_limits=limits, **shared)
        assert self.decoder.scratch is not None
        logits = self.decoder.scratch.local_logits.view(b, w, -1)
        blocks = triton.cdiv(self.columns, 256)
        draft_tile_masses = torch.zeros((b, w - 1, blocks), dtype=torch.float32, device=logits.device)
        target_tile_masses = torch.empty((b, w, blocks), dtype=torch.float32, device=logits.device)

        proposals = ()
        if w > 1:
            assert self.draft_logits is not None
            proposal = PreparedVocabularySoftmax(
                self.draft_logits[:, None, :].expand(b, w - 1, -1),
                self.probabilities,
                self.valid,
                o.requests,
                *rows,
                self.drafts,
                seeds=self.seed,
                offsets=self.base_offset,
                tokens=self.drafts,
                tile_masses=draft_tile_masses,
                name=f"{self.name}.proposal",
                **options,
            )
            proposal.prepare()
            proposals = (proposal,)

        row_offsets = (
            self.metadata.indexed.query_start_loc[:b]
            if getattr(o.requests, "grammar_delivery", None) is not None
            else None
        )
        apply_filters = (
            True
            if o.sampling_defaults is None
            else sampling_policy_uses_filters(o.sampling_defaults)
        )
        target = PreparedVocabularySoftmax(
            logits,
            torch.empty_like(logits, dtype=torch.float32),
            torch.empty((b, w), dtype=torch.bool, device=logits.device),
            o.requests,
            *rows,
            self.drafts,
            apply_filters=apply_filters,
            tile_masses=target_tile_masses,
            row_offsets=row_offsets,
            name=f"{self.name}.target",
            **options,
        )
        target.prepare()
        verify = PreparedVocabularyBlockVerification(
            self.probabilities,
            self.drafts,
            target.probabilities,
            o.requests,
            *rows,
            rng=o.rng,
            draft_valid=self.valid,
            target_valid=target.valid,
            draft_tile_masses=draft_tile_masses,
            target_tile_masses=target_tile_masses,
            name=f"{self.name}.verification",
            **options,
        )
        verify.prepare()
        logprobs = PreparedVocabularyParallelLogprobs(
            logits,
            o.completion,
            *rows,
            o.frame,
            vocabulary=o.requests.vocab_size,
            offset=start,
            runtime=o.logprob_runtime,
            name=f"{self.name}.logprobs",
            **shared,
        )
        commit = PreparedSpeculativeCommit(
            o.requests,
            verify.output,
            self.candidates,
            *rows,
            o.completion,
            o.frame,
            o.sequence,
            logprobs=logprobs,
            rng=o.rng,
            token_limits=limits,
        )
        return target, proposals, verify, commit

    def _prepare_replicated_sampling(self):
        o, b, w = self.owner, self.batch, self.width
        args = (o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)
        assert self.decoder.scratch is not None
        target_logits = self.decoder.scratch.logits.view(b, w, -1)
        target = PreparedSpeculativeDistributions(
            target_logits,
            *args,
            self.drafts,
            token_limits=o.inputs.query_lengths[:b],
            row_offsets=self.metadata.indexed.query_start_loc[:b],
            workspace=self.sampling_scratch["target"],
        )
        proposals = tuple(
            PreparedDraftDistribution(
                self.draft_logits.view(b, 1, -1),
                *args,
                self.drafts,
                prefix_offset=i,
                seed=self.seed,
                offset=self.offset,
                sampled=self.sampled,
                workspace=self.sampling_scratch["proposal"],
            )
            for i in range(w - 1)
        )
        target.prepare()
        for proposal in proposals:
            proposal.prepare()
        verify = PreparedStochasticVerification(
            self.probabilities,
            self.drafts,
            target.probabilities,
            *args,
            rng=o.rng,
            draft_valid=self.valid,
            target_valid=target.valid,
            token_limits=o.inputs.query_lengths[:b],
            workspace=self.sampling_scratch["verify"],
        )
        verify.prepare()
        prepare_sampling_broadcasts(
            proposals,
            verify,
            collectives=o.collectives,
            session=o.session,
            name=self.name,
        )
        commit = PreparedSpeculativeCommit(
            o.requests,
            verify.output,
            self.candidates,
            o.inputs.row_slot_ids[:b],
            o.inputs.row_generations[:b],
            o.inputs.live_rows,
            o.completion,
            o.frame,
            o.sequence,
            logits=target_logits,
            rng=o.rng,
            token_limits=o.inputs.query_lengths[:b],
        )
        return target, proposals, verify, commit

    def prepare(self) -> None:
        """Prepare sampling kernels and functionalize all sub-operators before capture."""
        if self.operations is not None:
            return
        o = self.owner
        target, proposals, verify, commit = (
            self._prepare_sharded_sampling()
            if self.vocabulary_parallel
            else self._prepare_replicated_sampling()
        )
        commit.prepare()
        self.operations = (target, proposals, verify, commit)
        self.compilation_variant = (
            "grammar"
            if getattr(target, "grammar_delivery", None) is not None
            or getattr(commit, "grammar_delivery", None) is not None
            else "shared"
        )
        target.functional(session=o.session)
        for proposal in proposals:
            proposal.functional(session=o.session)
        verify.functional(session=o.session)
        commit.functional(session=o.session)
        self.validation.functional(session=o.session)
        self.validator.functional()
        self.decoder.functional(session=o.session)
        if self.draft is not None:
            self.draft.functional(session=o.session)
        self.absorb.functional(session=o.session)
        for attr in (
            "sampling_scratch",
            "metadata",
            "draft_metadata",
            "absorb_metadata",
            "draft_logits",
            "before",
            "candidates",
            "drafts",
            "probabilities",
            "valid",
            "seed",
            "offset",
            "base_offset",
            "sampled",
        ):
            setattr(self, attr, None)

    def rebind_pages(self, pages=None) -> None:
        """Rebind target decoder, draft MTP layers, and validator limits after KV pool resize."""
        del pages
        self.decoder.rebind_pages()
        for draft in (self.draft, self.absorb):
            if draft is not None:
                draft.rebind_pages()
        self.validator.rebind_pages()

    def _sampling_scratch(self, device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
        return {
            role: {
                key: torch.empty(shape, dtype=dtype, device=device)
                for key, (shape, dtype) in layout.items()
            }
            for role, layout in self.sampling_layouts.items()
        }

    def commit_state(
        self,
        slots: torch.Tensor,
        counts: torch.Tensor,
        swa_records: torch.Tensor | tuple[torch.Tensor, ...] | None,
        metadata: DecoderMetadata,
        hidden: torch.Tensor,
    ) -> None:
        """Commit accepted cycle-1 SWA records and persist endpoint ``last_hidden``."""
        o, w = self.owner, self.width
        self.decoder.commit_swa_records(swa_records, counts, metadata)
        safe = slots.clamp(0, o.requests.capacity - 1)
        state_rows = o.inputs.request_state_rows[safe, 0].to(torch.int64)
        live = torch.where(counts > 0, state_rows, 0)
        rows = torch.arange(self.batch, device=slots.device)
        selected_hidden = hidden.view(self.batch, w, HIDDEN_SIZE)[
            rows, (counts - 1).clamp_min(0).to(torch.int64)
        ]
        scatter_rows(
            selected_hidden,
            live,
            o.pool.reserved_region("last_hidden"),
            (counts > 0).to(torch.int32),
            memory_capacity=o.pool.memory_capacity,
        )
        # Packed speculative metadata places each row's active candidates at starts[row] + col.
        row_starts = metadata.indexed.query_start_loc[:-1].to(torch.int64)
        endpoint_idx = (row_starts + (counts - 1).clamp_min(0).to(torch.int64)).clamp(
            0, metadata.indexed.mrope_positions.shape[1] - 1
        )
        selected_mrope = metadata.indexed.mrope_positions[:, endpoint_idx].transpose(0, 1).contiguous()
        scatter_rows(
            selected_mrope,
            live,
            o.pool.reserved_region(LAST_MROPE_POSITION_REGION),
            (counts > 0).to(torch.int32),
            memory_capacity=o.pool.memory_capacity,
        )

    def __call__(self) -> None:
        self.forward()

    def step(self):
        """Execute one speculative draft-and-verify step and return the commit outputs."""
        return self.forward()

    def forward(self):
        if self.operations is None:
            raise RuntimeError("PreparedSpeculativeDecode.prepare() must complete before execution")
        o, b, w = self.owner, self.batch, self.width
        _, proposals, _, _ = self.operations
        device = o.inputs.token_ids.device
        scratch = self._sampling_scratch(device)

        slots = o.inputs.row_slot_ids[:b].to(torch.int64)
        safe = slots.clamp(0, o.requests.capacity - 1)
        limits = o.inputs.query_lengths[:b]
        slot_ids = torch.arange(o.requests.capacity, device=device)

        validation_input, present = self.validator.validate()
        validated = self.validator.begin(self.validation(validation_input), present)
        active = validated.indexed.state_slots > 0

        before = o.requests.consumed_tokens[safe]
        pending = o.requests.pending_token[safe]
        state_rows = o.inputs.request_state_rows[safe, 0].to(torch.int64)
        previous = torch.empty((b, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        gather_rows(o.pool.reserved_region("last_hidden"), state_rows, previous)
        mrope_delta = gather_mrope_delta(
            o.pool.reserved_region(MROPE_DELTA_REGION),
            validated.indexed.state_slots,
        )

        base_offset = torch.where(
            o.draft_generation[safe] == o.requests.generation[safe],
            o.draft_offset[safe],
            0,
        )
        seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros((b, w - 1, self.columns), dtype=torch.float32, device=device)
        valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        draft_tile_masses = (
            torch.zeros((b, w - 1, triton.cdiv(self.columns, 256)), dtype=torch.float32, device=device)
            if self.vocabulary_parallel
            else None
        )
        if self.vocabulary_parallel and w > 1:
            gates = proposals[0].prepare_proposal_step_gates(limits, valid=valid, tokens=drafts)
        else:
            sampled = torch.zeros_like(before)

        draft_hidden = previous
        req_topk: tuple[torch.Tensor, torch.Tensor] | None = None
        share_mtp_index = bool(self.draft is not None and self.draft.index_share_for_mtp_iteration)

        for i in range(w - 1):
            assert self.draft is not None
            token = pending if i == 0 else drafts[:, i - 1]
            proposing = active & (i < limits - 1)
            draft_metadata = DraftMetadata.pack(
                o.inputs.row_slot_ids[:b],
                proposing.to(torch.int64),
                before - 1 + i,
                token,
                draft_hidden,
                o.draft_tables,
                capacity=1,
                state_rows=o.inputs.request_state_rows,
                page_tokens=o.page_tokens,
                mrope_delta=mrope_delta,
                dcp_rank=o.dcp_rank,
                dcp_size=o.dcp_size,
            )
            if share_mtp_index and i == 0:
                hidden, logits, step_topk = self.draft(draft_metadata, return_topk=True)
                req_topk = (
                    step_topk[0][draft_metadata.output_indices],
                    step_topk[1][draft_metadata.output_indices],
                )
            elif share_mtp_index and req_topk is not None:
                req_of_tok = draft_metadata.indexed.requests.to(torch.int64)
                tok_active = draft_metadata.indexed.positions >= 0
                step_topk = (req_topk[0][req_of_tok], req_topk[1][req_of_tok])
                step_topk = _append_draft_slot(
                    step_topk,
                    draft_metadata.indexed.positions
                    if o.dcp_size > 1
                    else draft_metadata.indexed.token_slots,
                    tok_active,
                    step_index=i,
                )
                hidden, logits = self.draft(draft_metadata, reuse_topk=step_topk)
                req_topk = (
                    torch.where(
                        proposing[:, None],
                        step_topk[0][draft_metadata.output_indices],
                        req_topk[0],
                    ),
                    torch.where(
                        proposing,
                        step_topk[1][draft_metadata.output_indices],
                        req_topk[1],
                    ),
                )
            else:
                hidden, logits = self.draft(draft_metadata)

            draft_hidden = hidden[draft_metadata.output_indices]
            draft_logits = logits[draft_metadata.output_indices].view(b, 1, -1)
            if self.vocabulary_parallel:
                proposals[0].run_step(
                    i,
                    draft_logits.expand(b, w - 1, -1),
                    drafts,
                    seeds=seed,
                    offsets=base_offset,
                    tokens=drafts,
                    probabilities=probabilities,
                    valid=valid,
                    tile_masses=draft_tile_masses,
                    token_limits=limits,
                    step_gates=gates,
                )
            else:
                proposals[i].run(
                    scratch["proposal"],
                    draft_logits,
                    candidates=drafts,
                    seed=seed,
                    offset=base_offset + 4 * i,
                    sampled=sampled,
                )
                probabilities[:, i].copy_(scratch["proposal"]["probabilities"][:, 0])
                drafts[:, i].copy_(sampled)
                valid[:, i].copy_(scratch["proposal"]["valid"][:, 0] & proposing)

        if w > 1:
            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            o.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), o.draft_offset))
            o.draft_generation.copy_(torch.where(matched, o.requests.generation, o.draft_generation))

        candidates = torch.cat((pending[:, None], drafts), dim=1)
        committed, hidden, swa_records, metadata = self._verify(
            o.inputs.row_slot_ids[:b],
            limits,
            active,
            before,
            candidates,
            drafts,
            probabilities,
            valid,
            scratch,
            draft_tile_masses=draft_tile_masses,
        )
        self.commit_state(slots, committed.emitted_count, swa_records, metadata, hidden)
        self._absorb(o.inputs.row_slot_ids[:b], before, previous, candidates, hidden, committed, mrope_delta)
        return committed

    def _verify(
        self,
        slots: torch.Tensor,
        limits: torch.Tensor,
        active: torch.Tensor,
        before: torch.Tensor,
        candidates: torch.Tensor,
        drafts: torch.Tensor,
        probabilities: torch.Tensor,
        valid: torch.Tensor,
        scratch: dict[str, dict[str, torch.Tensor]],
        *,
        draft_tile_masses: torch.Tensor | None = None,
    ):
        o, b, w = self.owner, self.batch, self.width
        assert self.operations is not None
        target, _, verify, commit = self.operations
        metadata = pack_speculative_metadata(
            slots,
            limits,
            active,
            before,
            candidates,
            o.inputs,
            mrope_delta=o.pool.reserved_region(MROPE_DELTA_REGION),
            page_tokens=o.page_tokens,
            loop_swa_window=o.loop_swa_window,
            paged_swa=o.pool.paged_swa,
            swa_blocks=self.swa_blocks,
            dcp_rank=o.dcp_rank,
            dcp_size=o.dcp_size,
        )
        gd = getattr(target, "grammar_delivery", None)
        cu_i32 = metadata.indexed.query_start_loc[:b]
        if gd is not None:
            from ignition.components.grammar_delivery import publish_grammar_proposals

            row_counts = metadata.indexed.query_start_loc[1 : b + 1] - cu_i32
            publish_grammar_proposals(
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                cu_i32,
                row_counts,
                o.inputs.live_rows,
                metadata.indexed.num_tokens,
                drafts,
                o.requests.generation,
                o.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                o.sequence,
            )

        hidden, logits, _, swa_records = self.decoder(metadata)
        assert hidden is not None and logits is not None
        if self.vocabulary_parallel:
            local = logits.view(b, w, -1)
            target_tile_masses = torch.empty(
                (b, w, triton.cdiv(self.columns, 256)), dtype=torch.float32, device=local.device
            )
            p, target_valid, _ = target.run(
                local,
                drafts,
                tile_masses=target_tile_masses,
                token_limits=limits,
                **({"row_offsets": cu_i32} if gd is not None else {}),
            )
            acceptance = verify.run(
                probabilities,
                drafts,
                p,
                valid,
                target_valid,
                token_limits=limits,
                draft_tile_masses=draft_tile_masses,
                target_tile_masses=target_tile_masses,
            )
            committed = commit(local, acceptance=acceptance, inputs=candidates)
            return committed, hidden, swa_records, metadata

        logits_3d = logits.view(b, w, -1)
        target.run(
            scratch["target"],
            logits_3d,
            candidates=drafts,
            **({"row_offsets": cu_i32} if gd is not None else {}),
        )
        acceptance = verify.run(
            scratch["verify"],
            probabilities,
            scratch["target"]["probabilities"],
            scratch["target"]["valid"],
            drafts=drafts,
            draft_valid=valid,
        )
        committed = commit(logits_3d, acceptance=acceptance, inputs=candidates)
        return committed, hidden, swa_records, metadata

    def _absorb(
        self,
        slots: torch.Tensor,
        before: torch.Tensor,
        previous: torch.Tensor,
        candidates: torch.Tensor,
        hidden: torch.Tensor,
        committed,
        mrope_delta: torch.Tensor,
    ) -> None:
        o, b, w = self.owner, self.batch, self.width
        context = torch.cat((previous[:, None], hidden.view(b, w, HIDDEN_SIZE)[:, :-1]), dim=1)
        absorb_metadata = DraftMetadata.pack(
            slots,
            committed.emitted_count.to(torch.int64),
            before - 1,
            candidates,
            context,
            o.draft_tables,
            capacity=w,
            state_rows=o.inputs.request_state_rows,
            page_tokens=o.page_tokens,
            mrope_delta=mrope_delta,
            dcp_rank=o.dcp_rank,
            dcp_size=o.dcp_size,
        )
        self.absorb.absorb(absorb_metadata)


PreparedRound = PreparedSpeculativeDecode

__all__ = [
    "PreparedPrefill",
    "PreparedRound",
    "PreparedSpeculativeDecode",
    "SpeculativePreparation",
]
