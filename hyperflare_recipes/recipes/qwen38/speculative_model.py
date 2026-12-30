# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured MTP proposals, target verification, and commit rounds."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from ignition.components.grammar_delivery import (
    publish_grammar_proposals,
    publish_single_token_grammar_proposals,
)
from ignition.components.state import gather_rows

from .decoder import PreparedDecoder
from .draft_state import DRAFT_RAW_FIELDS, DraftMetadata
from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit
from .mtp import MTPScratch, PreparedMTP
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN, PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions, PreparedStochasticVerification, SpeculativeRngState,
)
from .speculative_state import PreparedVerificationState


class SpeculativePreparation:
    """Shared persistent owners for all prepared speculative graph capacities."""

    def __init__(self, *, weights, mtp_weights, pool, requests, inputs, scratch,
                 workspaces, rotary, cache, table, session, completion, frame, sequence,
                 context, prefill_capacity, max_cache_pages,
                 runtime=None, vocabulary_runtime=None, result_runtime=None, qsa_gather_runtime=None,
                 coordinator=None, verification_width=8, sampling_workspace=None, max_packed_tokens=None,
                 grammar_delivery=None):
        self.collectives = dict(runtime=runtime, vocabulary_runtime=vocabulary_runtime, coordinator=coordinator)
        self.result_runtime = result_runtime
        self.qsa_gather_runtime = qsa_gather_runtime
        self.grammar_delivery = grammar_delivery
        self.weights, self.mtp_weights, self.pool, self.requests = weights, mtp_weights, pool, requests
        self.inputs, self.scratch, self.workspaces, self.rotary = inputs, scratch, workspaces, rotary
        self.cache, self.table, self.session = cache, table, session
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.context, self.max_cache_pages = context, max_cache_pages
        self.geometry = g = pool.layout.geometry
        self.mtp_layer_idx = g.mtp_layer_idx
        self.residual_width = g.residual_width
        device = pool.backing.device
        if type(verification_width) is not int or not 1 <= verification_width <= 8:
            raise ValueError("verification width must be between one and eight")
        self.verification_width = verification_width
        self.sampling_workspace = sampling_workspace
        b, w = requests.capacity, verification_width
        residual_tokens = b * w if max_packed_tokens is None else max(b, int(max_packed_tokens))
        self.verification_residual = torch.zeros((residual_tokens, g.residual_width), dtype=torch.bfloat16, device=device)
        self.mtp_scratch = MTPScratch.allocate(prefill_capacity, requests.capacity, device, world_size=weights.shard.world_size,
            hyperconnection_lowrank=mtp_weights.module.hyper_connection_mixer.input_mix_weight_down.weight.shape[0],
            geometry=g)
        # Feedback is consumed before the MTP mixer writes normalized activations.
        self.feedback_hidden = self.mtp_scratch.hyperconnection.normalized
        self.prefill_residual = scratch.residual
        self.raw_backup = {name: torch.empty_like(getattr(cache[g.mtp_layer_idx], name)) for name in DRAFT_RAW_FIELDS}
        self.previous_accepted = torch.ones(requests.capacity, dtype=torch.int32, device=device)
        self.candidates = torch.zeros((requests.capacity, 8), dtype=torch.int64, device=device)
        self.draft_tables = torch.full((requests.capacity, context // 64), -1, dtype=torch.int32, device=device)
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_rng_generation = torch.zeros(requests.capacity, dtype=torch.int64, device=device)
        self.draft_rng_offset = torch.zeros(requests.capacity, dtype=torch.int64, device=device)
        # Verification records of every target GDN layer, indexed by model slot.
        heads = next(iter(pool.gdn.values())).recurrent.shape[1] if pool.gdn else 0
        key_heads = g.linear_num_key_heads // weights.shard.world_size if pool.gdn else 0
        self.gdn_records = (GDNLayerRecords.allocate(pool.gdn, requests.capacity, device,
                                                     key_heads=key_heads, value_heads=heads)
                            if pool.gdn else None)
        self.owners, self.decoders, self.mtp_modules = [], [], []

    def draft_metadata(self, tokens, rows):
        return DraftMetadata(tokens=tokens, rows=rows, context=self.context, device=self.pool.backing.device,
                             hidden=self.feedback_hidden[:tokens])

    def buffers(self):
        return {"draft_page_tables": self.draft_tables}

    def mtp(self, metadata, name, *, cache_only=False, allow_triton_gate=False):
        module = PreparedMTP(self.mtp_weights, self.mtp_scratch.rows(metadata.tokens, metadata.rows),
            metadata.token_ids, metadata.hidden, self.cache[self.mtp_layer_idx], metadata.qsa, self.rotary,
            self.workspaces, output_indices=metadata.output_indices, session=self.session,
            name=name, draft_tokens=7, max_cache_pages=self.max_cache_pages, cache_only=cache_only,
            allow_triton_gate=allow_triton_gate, **self.collectives)
        self.mtp_modules.append(module)
        return module

    def prefill(self, decoder, name):
        operation = PreparedPrefillAbsorption(self, decoder, name)
        self.owners.append(operation)
        return operation

    def resume(self, resume):
        return resume

    def round(self, batch, width, name, *, target_token_capacity=None):
        operation = PreparedSpeculativeRound(self, batch, width, name, decoder_factory=PreparedDecoder,
            target_token_capacity=target_token_capacity)
        self.owners.append(operation)
        return operation

    def rebind_pages_for_preparation(self, cache):
        self.cache = cache
        for module in self.mtp_modules:
            module.rebind_pages_for_preparation(cache[self.mtp_layer_idx])

    def release_examples(self):
        self.scratch = self.mtp_scratch = self.feedback_hidden = self.prefill_residual = None
        self.verification_residual = self.raw_backup = self.gdn_records = self.candidates = None
        self.sampling_workspace = None

    def __copy__(self):
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        return clone

    def __getstate__(self):
        # Forward tracing never reads catalog registries; omit them so compiler
        # serialization does not pull every sibling graph into each forward payload.
        state = dict(self.__dict__)
        state["owners"] = []
        state["decoders"] = []
        state["mtp_modules"] = []
        return state


class PreparedPrefillAbsorption:
    """Absorb exactly P-1 target-derived pairs before publishing a P-token prefix."""

    def __init__(self, owner, decoder, name, *, residual_output=None):
        self.owner, self.decoder = owner, decoder
        self.compilation_variant = "grammar" if getattr(decoder, "grammar_delivery", None) is not None else "shared"
        tokens, device = decoder.state.tokens, owner.pool.backing.device
        self.metadata = owner.draft_metadata(tokens, 1)
        self.mtp = owner.mtp(self.metadata, f"{name}.mtp_absorb", cache_only=True, allow_triton_gate=True)
        self.target_residual = (owner.prefill_residual[:tokens]
                                if residual_output is None else residual_output)
        decoder.residual_output = self.target_residual
        self.previous = torch.zeros((1, owner.residual_width), dtype=torch.bfloat16, device=device)
        self.previous_rope = torch.zeros((1, 3), dtype=torch.int64, device=device)
        self.before = torch.zeros(1, dtype=torch.int64, device=device)
        self.indices = torch.arange(tokens, device=device)

    def functional(self, *, session):
        self.decoder.functional(session=session)
        self.mtp.functional(session=session)
        self.metadata.functional()
        self.before = self.previous = self.previous_rope = self.indices = self.target_residual = None
        self.decoder.release_outputs()
        self.mtp.release_outputs()
        return self

    def _compiled_stages_with_pre_begin(self, pre_begin=None):
        from .staged import build_decoder_stages

        return build_decoder_stages(
            self.decoder,
            pre_begin=pre_begin,
            absorption=self,
            variant=getattr(self, "compilation_variant", "shared"),
        )

    def compiled_stages(self):
        return self._compiled_stages_with_pre_begin()

    def __call__(self):
        o, decoder = self.owner, self.decoder
        slots = o.inputs.row_slot_ids[:1]
        safe = slots.long().clamp(0, o.requests.capacity - 1)
        before = o.requests.consumed_tokens[safe]
        previous = torch.empty((1, o.residual_width), dtype=torch.bfloat16, device=slots.device)
        previous_rope = torch.empty((1, 3), dtype=torch.int64, device=slots.device)
        state_rows = o.inputs.request_state_rows[safe, 0]
        gather_rows(o.pool.region("target_residual"), state_rows, previous)
        gather_rows(o.pool.region("target_residual_position"), state_rows, previous_rope)
        errors = None if decoder.embedding_injection is None else decoder.embedding_injection.validate()
        runtime = decoder.state.begin_runtime()
        gd = getattr(decoder, "grammar_delivery", None)
        if gd is not None:
            inputs = decoder.state.inputs
            rows = decoder.state.rows
            publish_single_token_grammar_proposals(
                decoder.state.requests,
                inputs.row_slot_ids[:rows],
                inputs.row_generations[:rows],
                inputs.live_rows,
                decoder._submission_sequence,
                grammar_delivery=gd,
            )
        runtime.injection_errors = errors
        _, _, auxiliary, _ = decoder(runtime)
        self.finish_runtime(o.inputs, runtime, auxiliary.residual, before, previous, previous_rope)

    def finish_runtime(self, inputs, runtime, residual, before, previous, previous_rope):
        o = self.owner
        slots = inputs.row_slot_ids[:1]
        active = runtime.values["active"].bool()
        length = (runtime.gdn.query_start_loc[1:] - runtime.gdn.query_start_loc[:-1]).long()
        indices = torch.arange(runtime.ple.token_ids.shape[0], device=slots.device)
        shift = (before == 0).long()
        indices = (indices + shift[0]).clamp_max(indices.numel() - 1)
        hidden = residual[(indices - 1).clamp_min(0)]
        rope = runtime.qsa.rope_positions[(indices - 1).clamp_min(0)]
        first = (torch.arange(runtime.ple.token_ids.shape[0], device=slots.device) == 0) & (before[0] > 0)
        hidden = torch.where(first[:, None], previous, hidden)
        rope = torch.where(first[:, None], previous_rope, rope)
        lengths = torch.where(active, (length - shift).clamp_min(0), 0)
        metadata = self.metadata.set(slots, lengths, (before - 1).clamp_min(0),
            runtime.ple.token_ids[indices], hidden, rope, o.draft_tables, capacity=indices.numel())
        self.mtp(metadata.token_ids, metadata.hidden, metadata.qsa, metadata.output_indices)



class PreparedSpeculativeRound:
    """One graph contains every draft, all target rows, acceptance and state commit."""

    def __init__(self, owner, batch, width, name, *, decoder_factory, residual_output=None,
                 target_token_capacity=None):
        self.owner, self.batch, self.width = owner, batch, width
        if not 1 <= width <= owner.verification_width:
            raise ValueError("round exceeds prepared verification scratch capacity")
        tokens = batch * width if target_token_capacity is None else target_token_capacity
        if type(tokens) is not int or not batch <= tokens <= batch * width:
            raise ValueError("packed verification capacity must cover the request batch within its width bounds")
        self.target_token_capacity = tokens
        self.effective_width = min(width, tokens)
        self.use_compact_logits = batch > 1
        device = owner.pool.backing.device
        self.token_limits = owner.inputs.query_lengths[:batch]
        self.state = PreparedVerificationState(owner.inputs, owner.requests, owner.pool,
            owner.candidates, owner.previous_accepted, width=width, rows=batch, token_limits=self.token_limits,
            target_token_capacity=tokens)
        scratch = owner.scratch.rows(tokens, tokens)
        self.target_residual = (owner.verification_residual[:tokens]
                                if residual_output is None else residual_output)
        qsa_shard = (
            dict(qsa_gather_runtime=owner.qsa_gather_runtime, qsa_shard_mode="group")
            if (residual_output is None
                and getattr(owner, "qsa_gather_runtime", None) is not None
                and tokens <= 128
                and owner.context % (64 * owner.weights.shard.world_size) == 0)
            else {}
        )
        self.decoder = decoder_factory(owner.weights, scratch, self.state, owner.cache, owner.rotary,
            owner.table, owner.workspaces, owner.completion, owner.frame, owner.sequence,
            session=owner.session, name=f"{name}.target", max_cache_pages=owner.max_cache_pages,
            residual_output=self.target_residual, verification=True,
            gdn_records=owner.gdn_records if width > 1 else None,
            gdn_in_place=width == 1 and owner.gdn_records is not None, **qsa_shard, **owner.collectives)
        owner.decoders.append(getattr(self.decoder, "forward", self.decoder))
        self.draft_metadata = owner.draft_metadata(batch, batch)
        self.draft = owner.mtp(self.draft_metadata, f"{name}.draft") if self.effective_width > 1 else None
        self.absorb_metadata = owner.draft_metadata(tokens, batch)
        self.absorb = owner.mtp(self.absorb_metadata, f"{name}.absorb", cache_only=True)
        self.before = torch.zeros(batch, dtype=torch.int64, device=device)
        self.pending = torch.zeros(batch, dtype=torch.int64, device=device)
        self.previous = torch.zeros((batch, owner.residual_width), dtype=torch.bfloat16, device=device)
        self.previous_rope = torch.zeros((batch, 3), dtype=torch.int64, device=device)
        self.rope_delta = torch.zeros(batch, dtype=torch.int64, device=device)
        self.active = torch.zeros(batch, dtype=torch.bool, device=device)
        self.drafts = torch.zeros((batch, self.effective_width - 1), dtype=torch.int64, device=device)
        self.draft_probabilities = torch.zeros((batch, self.effective_width - 1, owner.requests.vocab_size),
                                               dtype=torch.float32, device=device)
        self.draft_valid = torch.zeros((batch, self.effective_width - 1), dtype=torch.bool, device=device)
        self.offered = torch.full((batch,), self.effective_width - 1, dtype=torch.int32, device=device)
        self.raw_backup = owner.raw_backup
        self.rows = torch.arange(batch, device=device)
        self.columns = torch.arange(self.effective_width, device=device)
        self.seed = torch.zeros(batch, dtype=torch.int64, device=device)
        self.offset = torch.zeros(batch, dtype=torch.int64, device=device)
        self.base_offset = torch.zeros(batch, dtype=torch.int64, device=device)
        self.sampled = torch.zeros(batch, dtype=torch.int64, device=device)
        self.name = name
        from hyperflare_recipes.components.grammar_delivery import resolve_grammar_delivery

        self.grammar_delivery = resolve_grammar_delivery(owner.requests, getattr(owner, "grammar_delivery", None))
        self.compilation_variant = "grammar" if self.grammar_delivery is not None else "shared"
        self.operations = None

    def prepare(self):
        if self.operations is not None:
            return
        o, b, w, ew = self.owner, self.batch, self.width, self.effective_width
        device = o.pool.backing.device
        slots, epochs = o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b]
        if self.use_compact_logits:
            logits_example = self.decoder.scratch.logits
            tokens_example = torch.zeros((b, ew), dtype=torch.int64, device=device)
            compact_kwargs = dict(sample_indices=torch.zeros((b * ew,), dtype=torch.int64, device=device), batch=b, width=ew)
        else:
            logits_example = self.decoder.scratch.logits.view(b, ew, -1)
            tokens_example = self.state.token_ids.view(b, ew)
            compact_kwargs = {}
        gd_arg = self.grammar_delivery if self.grammar_delivery is not None else False
        target = PreparedSpeculativeDistributions(logits_example,
            o.requests, slots, epochs, o.inputs.live_rows, self.drafts, token_limits=self.token_limits,
            **compact_kwargs,
            row_offsets=self.state.gdn.query_start_loc[:b],
            grammar_delivery=gd_arg)
        proposals = tuple(PreparedDraftDistribution(self.draft.scratch.logits.view(b, 1, -1),
            o.requests, slots, epochs, o.inputs.live_rows, self.drafts, prefix_offset=index,
            seed=self.seed, offset=self.offset, sampled=self.sampled) for index in range(ew - 1))
        target.prepare()
        for proposal in proposals:
            proposal.prepare()
        verify = PreparedStochasticVerification(self.draft_probabilities, self.drafts, target.probabilities,
            o.requests, slots, epochs, o.inputs.live_rows, rng=o.rng,
            draft_valid=self.draft_valid, target_valid=target.valid, token_limits=self.token_limits)
        verify.prepare()
        from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
        prepare_sampling_broadcasts(proposals, verify, collectives=o.collectives, session=o.session,
                                    name=self.name, result_runtime=getattr(o, "result_runtime", None))
        commit = PreparedSpeculativeCommit(o.requests, verify.output,
            tokens_example, slots, epochs, o.inputs.live_rows,
            o.completion, o.frame, o.sequence, logits=logits_example,
            compact_logits=self.use_compact_logits, rng=o.rng,
            draft_context_lag=1, token_limits=self.token_limits,
            verification_width=w, grammar_delivery=gd_arg)
        commit.prepare()
        self.state.prepare_commit(commit.emitted_count, commit.consumed_before,
                                  self.target_residual, self.decoder.scratch.sample_hidden)
        model_commit = tuple(self.state._commit)
        if o.gdn_records is not None and w > 1:
            heads = o.gdn_records.delta.shape[2]
            key_heads = o.geometry.linear_num_key_heads // o.weights.shard.world_size
            model_commit += (PreparedGDNCommit(o.pool.backing,
                {layer: state.recurrent for layer, state in o.pool.gdn.items()}, o.gdn_records, self.state.gdn,
                commit.emitted_count, key_heads=key_heads, value_heads=heads),)
        self.operations = (target, proposals, verify, commit, model_commit)

    def functional(self, *, session, dynamic_inputs=False):
        if self.operations is None:
            raise RuntimeError("speculative round prepare() must complete before functional conversion")
        target, proposals, verify, commit, model_commit = self.operations
        target.functional(session=session, dynamic_inputs=dynamic_inputs)
        for proposal in proposals:
            proposal.functional(session=session, dynamic_inputs=dynamic_inputs)
        verify.functional(session=session, dynamic_inputs=dynamic_inputs)
        commit.functional(session=session, dynamic_inputs=dynamic_inputs)
        self.decoder.functional(session=session)
        if self.draft is not None:
            self.draft.functional(session=session)
        self.absorb.functional(session=session)
        self.draft_metadata.functional()
        self.absorb_metadata.functional()
        self.gdn_commit = None
        if len(model_commit) > len(self.state._commit):
            self.gdn_commit = model_commit[-1].functional(session=session, dynamic_metadata=True)
        self.state.functional(dynamic_inputs=dynamic_inputs)
        self.decoder.scratch = self.decoder.residual_output = None
        self.decoder.auxiliary = self.decoder.local_logits = None
        self.decoder._runtime = self.decoder._barrier_runtime = self.decoder._coordinator = None
        if self.draft is not None:
            self.draft.release_outputs()
        self.absorb.release_outputs()
        self.operations = (target, proposals, verify, commit)
        self.draft_probabilities = None
        self.before = self.pending = self.previous = self.previous_rope = self.rope_delta = self.active = None
        self.drafts = self.draft_valid = self.offered = self.raw_backup = None
        self.rows = self.columns = self.seed = self.offset = self.base_offset = self.sampled = None
        self.target_residual = None
        if dynamic_inputs:
            self.token_limits = None
        return self

    def run(self, inputs=None, packing=None):
        from ignition.preparation.scratch import bind_scratch

        o, b, ew = self.owner, self.batch, self.effective_width
        inputs = o.inputs if inputs is None else inputs
        token_limits = inputs.query_lengths[:b]
        target, proposals, verify, commit = self.operations
        slots = inputs.row_slot_ids[:b]
        safe = slots.long().clamp(0, o.requests.capacity - 1)
        rows, columns = torch.arange(b, device=slots.device), torch.arange(ew, device=slots.device)
        active = ((rows < inputs.live_rows[0]) & (slots >= 0) & (slots < o.requests.capacity)
            & (o.requests.generation[safe] == inputs.row_generations[:b]) & (o.requests.status[safe] == 1))
        before, pending = o.requests.consumed_tokens[safe], o.requests.pending_token[safe]
        residual_width = getattr(o, "residual_width", 10240)
        mtp_layer_idx = getattr(o, "mtp_layer_idx", 48)
        previous = torch.empty((b, residual_width), dtype=torch.bfloat16, device=slots.device)
        previous_rope = torch.empty((b, 3), dtype=torch.int64, device=slots.device)
        rope_delta = torch.empty((b,), dtype=torch.int64, device=slots.device)
        gather_rows(o.pool.region("target_residual"), inputs.request_state_rows[safe, 0], previous)
        gather_rows(o.pool.region("target_residual_position"), inputs.request_state_rows[safe, 0], previous_rope)
        delta = gather_rows(o.pool.rope_delta, inputs.request_state_rows[safe, 0], rope_delta)
        raw_backup = {name: getattr(o.cache[mtp_layer_idx], name).clone() for name in DRAFT_RAW_FIELDS}
        drafts = torch.zeros((b, ew - 1), dtype=torch.int64, device=slots.device)
        draft_valid = torch.zeros((b, ew - 1), dtype=torch.bool, device=slots.device)
        draft_probabilities = torch.empty((b, ew - 1, o.requests.vocab_size), dtype=torch.float32, device=slots.device)
        base_offset = torch.where(o.draft_rng_generation[safe] == o.requests.generation[safe],
                                  o.draft_rng_offset[safe], 0)
        seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        draft_result = draft_metadata = None
        for index, proposal in enumerate(proposals):
            hidden = previous if index == 0 else draft_result.residual[draft_metadata.output_indices]
            tokens = pending if index == 0 else drafts[:, index - 1]
            rope = previous_rope if index == 0 else (before + index - 1 + delta)[:, None].expand(-1, 3)
            draft_active = active if token_limits is None else active & (index < token_limits - 1)
            draft_metadata = self.draft_metadata.set(slots, draft_active.long(), before - 1 + index,
                tokens, hidden, rope, o.draft_tables, capacity=1)
            draft_result = self.draft(draft_metadata.token_ids, draft_metadata.hidden,
                                      draft_metadata.qsa, draft_metadata.output_indices)
            sampled = torch.empty((b,), dtype=torch.int64, device=slots.device)
            proposal_scratch = bind_scratch(proposal.layout, device=slots.device)
            probabilities = proposal.run(proposal_scratch, draft_result.logits.view(b, 1, -1),
                candidates=drafts, seed=seed, offset=base_offset + 4 * index, sampled=sampled,
                slots=slots, generations=inputs.row_generations[:b], live_rows=inputs.live_rows)
            draft_probabilities[:, index].copy_(probabilities[:, 0])
            drafts[:, index].copy_(sampled)
            draft_valid[:, index].copy_(proposal_scratch["valid"][:, 0])
        if ew > 1:
            slot_ids = torch.arange(o.requests.capacity, device=slots.device)
            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            o.draft_rng_offset.copy_(torch.where(matched, base + 4 * (ew - 1), o.draft_rng_offset))
            o.draft_rng_generation.copy_(torch.where(matched, o.requests.generation, o.draft_rng_generation))
        if token_limits is not None:
            drafts.masked_fill_(columns[None, :-1] >= token_limits[:, None] - 1, 0)
        candidates = torch.zeros((b, 8), dtype=torch.int64, device=slots.device)
        candidates[:, 0].copy_(pending)
        candidates[:, 1:ew].copy_(drafts)
        runtime = self.state.begin_runtime(candidates, inputs)
        gd = getattr(self, "grammar_delivery", None)
        if gd is not None:
            cu_i32 = runtime.gdn.query_start_loc[:b]
            row_counts = runtime.gdn.query_start_loc[1 : b + 1] - cu_i32
            publish_grammar_proposals(
                slots,
                inputs.row_generations[:b],
                cu_i32,
                row_counts,
                inputs.live_rows,
                runtime.gdn.num_tokens,
                drafts,
                o.requests.generation,
                o.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                o.sequence,
            )
        hidden, logits, auxiliary, records = (self.decoder(runtime) if packing is None
                                               else self.decoder(runtime, packing))
        cu_i32 = runtime.gdn.query_start_loc[:b]
        cu = cu_i32.long()
        raw_idx = cu[:, None] + columns[None, :]
        idx = raw_idx.clamp(0, self.target_token_capacity - 1)
        tokens_bw = runtime.ple.token_ids[idx]
        target_scratch = bind_scratch(target.layout, device=slots.device)
        target_logits = logits if self.use_compact_logits else logits.view(b, ew, -1)
        sample_indices = raw_idx.reshape(-1) if self.use_compact_logits else None
        target_probs = target.run(target_scratch, target_logits, candidates=drafts, slots=slots,
            generations=inputs.row_generations[:b], live_rows=inputs.live_rows,
            token_limits=token_limits, sample_indices=sample_indices,
            **({"row_offsets": cu_i32} if gd is not None else {}))
        verify_scratch = bind_scratch(
            PreparedStochasticVerification.scratch_layout(b, ew, o.requests.vocab_size, consume_inputs=True),
            device=slots.device)
        acceptance = verify.run(verify_scratch, draft_probabilities, target_probs, target_scratch["valid"],
                                consume_inputs=True, drafts=drafts, draft_valid=draft_valid, slots=slots,
                                generations=inputs.row_generations[:b], live_rows=inputs.live_rows, token_limits=token_limits)
        committed = commit(target_logits, acceptance=acceptance,
                           inputs=tokens_bw,
                           slots=slots, generations=inputs.row_generations[:b],
                           live_rows=inputs.live_rows, token_limits=token_limits,
                           sample_indices=sample_indices)
        self.state.commit_runtime(runtime, hidden, auxiliary.residual, committed.emitted_count)
        if self.gdn_commit is not None:
            self.gdn_commit(committed.emitted_count, records=records, metadata=runtime.gdn)
        for name, backup in raw_backup.items():
            getattr(o.cache[mtp_layer_idx], name).copy_(backup)
        residual_bw = auxiliary.residual[idx]
        rope_bw = runtime.qsa.rope_positions[idx]
        absorb_hidden = torch.cat((previous[:, None, :], residual_bw[:, :-1]), dim=1)
        absorb_rope = torch.cat((previous_rope[:, None, :], rope_bw[:, :-1]), dim=1)
        metadata = self.absorb_metadata.set(slots, committed.emitted_count.long(), before - 1,
            tokens_bw, absorb_hidden, absorb_rope, o.draft_tables, capacity=ew)
        self.absorb(metadata.token_ids, metadata.hidden, metadata.qsa, metadata.output_indices)
        if packing is not None:
            return auxiliary.mixed

    def compiled_stages(self):
        from .staged import build_speculative_stages

        return build_speculative_stages(self, variant=getattr(self, "compilation_variant", "shared"))

    def __call__(self):
        return self.run()
