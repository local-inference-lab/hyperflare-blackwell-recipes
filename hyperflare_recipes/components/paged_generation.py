# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Collective text execution and request completion."""

from hyperflare_recipes.components.bf12_csr import with_bf12_csr_compilation_variant
from hyperflare_recipes.components.bpe_shadow_guard import apply_bpe_shadow_guard_slots
from hyperflare_recipes.components.collectives import PreparedAllReduce, prepare_sampling_broadcast
from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
from ignition.components.sampling import PreparedSampling
from ignition.components.state import save_hidden


class PreparedGeneration:
    bpe_shadow_guard = None
    _bpe_shadow_grammar_wait = None
    completion_hook = None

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
        bpe_shadow_guard=None,
        completion_hook=None,
    ):
        self.decoder, self.batch = decoder, batch
        self.sequence = sequence
        self._rows = batch.rows
        self.sample = bool(sample)
        self.absorb_context = self.sample if absorb_context is None else bool(absorb_context)
        self.bpe_shadow_guard = (
            bpe_shadow_guard
            if (self.sample and bpe_shadow_guard is not None and bpe_shadow_guard.enabled)
            else None
        )
        self.completion_hook = completion_hook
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
        self._bpe_shadow_grammar_wait = None
        if self.bpe_shadow_guard is not None and getattr(self.completion, "_grammar_wait", None) is not None:
            self._bpe_shadow_grammar_wait = self.completion._grammar_wait
            self.completion._grammar_wait = None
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
        base_variant = (
            ("sample.g" if getattr(self.completion, "grammar_delivery", None) is not None else "sample")
            if self.sample
            else ("record_context" if self.context is not None else "record")
        )
        head = getattr(decoder, "head", None)
        if head is None:
            head = getattr(decoder, "lm_head", None)
        self.compilation_variant = with_bf12_csr_compilation_variant(base_variant, head)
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
            if self.bpe_shadow_guard is not None:
                b = self.batch.inputs
                if self._bpe_shadow_grammar_wait is not None:
                    self._bpe_shadow_grammar_wait(logits)
                apply_bpe_shadow_guard_slots(
                    logits,
                    self.bpe_shadow_guard,
                    self.batch.requests,
                    b.row_slot_ids[: self._rows],
                    b.row_generations[: self._rows],
                    b.live_rows,
                    sample_enabled=b.sample_enabled[: self._rows],
                    grammar_delivery=getattr(self.completion, "grammar_delivery", None),
                )
            if self.completion_hook is not None:
                self.completion_hook.on_generation(
                    metadata,
                    logits[:self._rows],
                    batch=self.batch,
                    sample=True,
                )
            self.completion.run(logits)
        else:
            self.batch.finish(metadata)
            if self.completion_hook is not None:
                self.completion_hook.on_generation(
                    metadata,
                    None,
                    batch=self.batch,
                    sample=False,
                )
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
