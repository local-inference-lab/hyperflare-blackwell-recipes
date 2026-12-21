# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Collective text execution and request completion."""

from hyperflare_recipes.components.collectives import PreparedAllReduce, prepare_sampling_broadcast
from hyperflare_recipes.components.think_close_guard import (
    THINK_CLOSE_STATE_REGION,
    advance_think_close_decode,
    advance_think_close_prefill,
    apply_think_close_guard_slots,
)
from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
from ignition.components.sampling import PreparedSampling
from ignition.components.state import save_hidden


class PreparedGeneration:
    _think_close_guard = None

    def __init__(
        self,
        decoder,
        batch,
        records,
        frame,
        sequence,
        *,
        runtime,
        coordinator,
        session,
        name,
        workspace,
        context_factory=None,
        sample=True,
        absorb_context=None,
    ):
        self.decoder, self.batch = decoder, batch
        self.sequence = sequence
        self._rows = batch.rows
        self.sample = bool(sample)
        self.absorb_context = self.sample if absorb_context is None else bool(absorb_context)
        self.validation = PreparedAllReduce(
            batch.validation_input,
            batch.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".validation",
        )
        b, rows = batch.inputs, batch.rows
        args = (
            batch.requests,
            b.row_slot_ids[:rows],
            b.row_generations[:rows],
            b.live_rows,
            records,
            frame,
            sequence,
        )
        self.completion = PreparedSampling(
            decoder.scratch.logits,
            *args,
            sample_enabled=b.sample_enabled[:rows],
            grammar_delivery=None if self.sample else False,
        )
        self.completion.prepare()
        if self.sample:
            prepare_sampling_broadcast(self.completion, runtime=decoder.head.gather.runtime, session=session,
                coordinator=coordinator, name=name + ".sampling")
        self.completion.functional(session=session)
        self.context = None
        if self.absorb_context and decoder.weights.draft is not None:
            if context_factory is None:
                raise ValueError("speculative generation requires a draft context factory")
            self.context = context_factory(
                decoder.weights,
                decoder.auxiliary,
                batch.metadata,
                decoder.pool,
                session=session,
                name=name + ".context",
                workspace=workspace,
            )
        self._think_close_guard = getattr(decoder.weights, "think_close_guard", None)
        if self._think_close_guard is not None:
            decoder.pool.layout.region(THINK_CLOSE_STATE_REGION)
        self.compilation_variant = (
            ("sample.g" if getattr(self.completion, "grammar_delivery", None) is not None else "sample")
            if self.sample
            else ("record_context" if self.context is not None else "record")
        )
        decoder.release_outputs()
        self.validation.functional(session=session)
        if self.context is not None:
            self.context.functional()
        self.batch.functional()

    def __call__(self):
        self._run()

    def observe(self):
        """Return forward-local outputs and packed metadata for diagnostic consumers."""
        return self._run(observe=True)

    def _advance_think_close(self, metadata) -> None:
        pool = self.decoder.pool
        tc_state = pool.region(THINK_CLOSE_STATE_REGION)
        if self.batch.mode == "prefill":
            advance_think_close_prefill(
                metadata.token_ids,
                metadata.lengths,
                metadata.state_rows,
                tc_state,
                pool.memory_capacity,
                self._think_close_guard,
                max_tokens=self.batch.tokens,
            )
        else:
            advance_think_close_decode(
                metadata.token_ids,
                metadata.query_start_loc,
                metadata.lengths,
                metadata.state_rows,
                tc_state,
                pool.memory_capacity,
                self._think_close_guard,
                rows=self.batch.rows,
                tokens=self.batch.tokens,
            )

    def _run(self, *, observe=False):
        validation, present = self.batch.validate()
        metadata = self.batch.begin(self.validation(validation), present=present)
        if self.sample:
            b = self.batch.inputs
            publish_single_token_grammar_proposals(
                self.batch.requests,
                b.row_slot_ids[:self._rows],
                b.row_generations[:self._rows],
                b.live_rows,
                self.sequence,
            )
        hidden, logits, auxiliary, _ = self.decoder(metadata)
        if self.sample:
            save_hidden(
                hidden,
                self.decoder.pool.last_hidden,
                metadata.state_rows,
                metadata.lengths > 0,
            )
            self.batch.finish(metadata)
            if self._think_close_guard is not None:
                self._advance_think_close(metadata)
                b = self.batch.inputs
                apply_think_close_guard_slots(
                    logits[:self._rows],
                    self.decoder.pool.region(THINK_CLOSE_STATE_REGION),
                    self.decoder.pool.memory_capacity,
                    self._think_close_guard,
                    self.batch.requests,
                    metadata.state_rows,
                    b.row_slot_ids[:self._rows],
                    b.row_generations[:self._rows],
                    b.live_rows,
                    sample_enabled=b.sample_enabled[:self._rows],
                    index_state_by_slot=False,
                )
            self.completion.run(logits)
        else:
            self.batch.finish(metadata)
            if self._think_close_guard is not None:
                self._advance_think_close(metadata)
            self.completion.record_completion()
        if self.context is not None:
            self.context(auxiliary, metadata.lengths, metadata)
        if observe:
            observed = {"target." + name: getattr(metadata, name) for name in
                        ("live_counts", "starts", "lengths", "query_start_loc", "token_ids", "positions")}
            if self.sample:
                observed["target.hidden"] = hidden
                observed["target.logits"] = logits
            return observed
