# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compose a GLM rank's text forward, request consumption, and completion."""

import torch
from dataclasses import dataclass

from hyperflare_recipes.components.collectives import PreparedAllReduce
from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
from ignition.components.sampling import PreparedSampling
from ignition.components.state import save_hidden

from .batch import PreparedBatch
from .stack import PreparedDecoder
from .state import DecoderMetadata


@dataclass(frozen=True)
class GenerationOutput:
    metadata: DecoderMetadata
    hidden: torch.Tensor | None
    logits: torch.Tensor | None
    feedback: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None


class PreparedGeneration:
    """Gather GPU-owned tokens and commit root-broadcast sampling results on every rank.

    Native execution waits for every rank before retiring a step or reusing its
    cache pages.
    """

    def __init__(self, decoder: PreparedDecoder, batch: PreparedBatch, completion,
                 frame_index, submission_sequence, *, pool, runtime, coordinator, session, name,
                 result_runtime=None, sample=True):
        if decoder.metadata is not batch.metadata or decoder.weights.shard != batch.shard:
            raise ValueError("GLM generation requires the decoder's metadata and rank")
        if decoder.state is not pool.decoder:
            raise ValueError("GLM generation requires the decoder's continuation pool")
        if sample and not getattr(decoder, "sample", True):
            raise ValueError("GLM sampling generation requires a sampling decoder")
        self.decoder, self.batch, self.pool = decoder, batch, pool
        self.sequence = submission_sequence
        self._rows = batch.rows
        self.sample = bool(sample)
        validation = torch.empty((1, max(8, 2 * batch.capacity)), dtype=torch.bfloat16,
                                 device=decoder.metadata.token_ids.device)
        self.validation = PreparedAllReduce(validation, torch.empty_like(validation),
            runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.validation")
        b, rows = batch.inputs, batch.rows
        arguments = (batch.requests, b.row_slot_ids[:rows], b.row_generations[:rows], b.live_rows,
                     completion, frame_index, submission_sequence)
        self.completion = PreparedSampling(
            decoder.scratch.logits,
            *arguments,
            sample_enabled=b.sample_enabled[:rows],
            grammar_delivery=None if self.sample else False,
        )
        self.completion.prepare()
        if self.sample:
            from hyperflare_recipes.components.collectives import prepare_sampling_broadcast

            broadcast_runtime = decoder.lm_head.gather.runtime if result_runtime is None else result_runtime
            prepare_sampling_broadcast(self.completion, runtime=broadcast_runtime, session=session,
                coordinator=coordinator, name=name + ".sampling")
        self.validation.functional(session=session)
        self.completion.functional(session=session)
        self.batch.functional()
        self.decoder.functional(session=session)
        self.compilation_variant = (
            ("sample.g" if getattr(self.completion, "grammar_delivery", None) is not None else "sample")
            if self.sample
            else ("record_feedback" if decoder.full_feedback else "record")
        )

    def rebind_pages(self, pages):
        self.decoder.rebind_pages()
        self.batch.pages = self.pool.memory_capacity[1:]

    def __call__(self):
        self.forward()

    def _finish_step(self, metadata, hidden, logits):
        if hidden is not None:
            save_hidden(hidden, self.pool.last_hidden, metadata.recurrent.convolution_slots,
                        metadata.recurrent.convolution_slots >= 0)
        self.batch.finish(metadata)
        if self.sample:
            self.completion.run(logits)
        else:
            self.completion.record_completion()

    def _publish_grammar_proposals(self):
        if self.sample:
            b = self.batch.inputs
            publish_single_token_grammar_proposals(
                self.batch.requests,
                b.row_slot_ids[:self._rows],
                b.row_generations[:self._rows],
                b.live_rows,
                self.sequence,
            )

    def forward(self):
        validation_input, present = self.batch.validate()
        metadata = self.batch.begin(self.validation(validation_input), present)
        self._publish_grammar_proposals()
        hidden, logits, feedback, _ = self.decoder(metadata)
        self._finish_step(metadata, hidden, logits)
        return GenerationOutput(metadata, hidden, logits, feedback)
