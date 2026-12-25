# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compose a GLM-5.4 rank's text forward, request consumption, and sampling completion."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce, prepare_sampling_broadcast
from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
from ignition.components.sampling import PreparedSampling
from ignition.components.state import scatter_rows

from .batch import PreparedBatch
from .stack import PreparedGlm54Stack
from .state import LAST_MROPE_POSITION_REGION, DecoderMetadata


@dataclass(frozen=True)
class GenerationOutput:
    """Outputs produced by one GLM-5.4 generation forward."""

    metadata: DecoderMetadata
    hidden: torch.Tensor | None
    logits: torch.Tensor | None
    feedback: torch.Tensor | None


class PreparedGeneration:
    """Validate uploads, execute the GLM-5.4 looped stack, save feedback, and commit sampling.

    Coordinates rank-wide batch validation, single-token grammar proposal
    publication, looped decoder execution (with optional prompt logprob
    scoring configured on the stack), continuation ``last_hidden`` persistence,
    request token consumption, and FlashInfer sampling with root broadcast.
    """

    def __init__(
        self,
        decoder: PreparedGlm54Stack,
        batch: PreparedBatch,
        completion,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        *,
        pool,
        runtime,
        coordinator,
        session,
        name: str,
        sample: bool = True,
    ) -> None:
        if decoder.metadata is not batch.metadata or decoder.weights.shard != batch.shard:
            raise ValueError("GLM-5.4 generation requires the decoder's metadata and rank")
        if decoder.state is not pool.decoder:
            raise ValueError("GLM-5.4 generation requires the decoder's continuation pool")
        if sample and decoder.lm_head is None:
            raise ValueError("sampling GLM-5.4 generation requires a decoder prepared with sample=True")

        self.decoder = decoder
        self.batch = batch
        self.pool = pool
        self._has_last_mrope = any(
            region.name == LAST_MROPE_POSITION_REGION for region in pool.layout.regions
        )
        self.sequence = submission_sequence
        self._rows = batch.rows
        self.sample = bool(sample)

        device = decoder.metadata.token_ids.device
        validation = torch.empty((1, max(8, 2 * batch.capacity)), dtype=torch.bfloat16, device=device)
        self.validation = PreparedAllReduce(
            validation,
            torch.empty_like(validation),
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )

        b, rows = batch.inputs, batch.rows
        assert decoder.scratch is not None
        self.completion = PreparedSampling(
            decoder.scratch.logits,
            batch.requests,
            b.row_slot_ids[:rows],
            b.row_generations[:rows],
            b.live_rows,
            completion,
            frame_index,
            submission_sequence,
            sample_enabled=b.sample_enabled[:rows],
            grammar_delivery=None if self.sample else False,
        )
        self.completion.prepare()
        if self.sample:
            assert decoder.lm_head is not None
            broadcast_runtime = (
                None if decoder.lm_head.local_only else decoder.lm_head.gather.runtime
            )
            prepare_sampling_broadcast(
                self.completion,
                runtime=broadcast_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.sampling",
            )

        self.validation.functional(session=session)
        self.completion.functional(session=session)
        self.batch.functional()
        self.decoder.functional(session=session)
        self.compilation_variant = (
            ("sample.g" if getattr(self.completion, "grammar_delivery", None) is not None else "sample")
            if self.sample
            else ("record_feedback" if (decoder.full_feedback or decoder.context_capture is not None) else "record")
        )

    def rebind_pages(self, pages=None) -> None:
        """Rebind decoder caches and batch page limits after a KV pool replacement."""
        del pages
        self.decoder.rebind_pages()
        self.batch.rebind_pages()

    def __call__(self) -> None:
        self.forward()

    def step(self) -> GenerationOutput:
        """Execute one generation step and return its metadata, hidden, logits, and feedback."""
        return self.forward()

    def forward(self) -> GenerationOutput:
        """Execute validation, looped stack forward, hidden-state save, and sampling/completion."""
        validation_input, present = self.batch.validate()
        metadata = self.batch.begin(self.validation(validation_input), present)
        if self.sample:
            b = self.batch.inputs
            publish_single_token_grammar_proposals(
                self.batch.requests,
                b.row_slot_ids[: self._rows],
                b.row_generations[: self._rows],
                b.live_rows,
                self.sequence,
            )

        hidden, logits, feedback, _ = self.decoder(metadata)
        if hidden is not None:
            state_slots = metadata.indexed.state_slots
            scatter_rows(
                hidden,
                state_slots,
                self.pool.reserved_region("last_hidden"),
                (state_slots > 0).to(torch.int32),
                memory_capacity=self.pool.memory_capacity,
            )
        if self._has_last_mrope:
            state_slots = metadata.indexed.state_slots
            last_mrope = (
                metadata.indexed.mrope_positions[:, metadata.sample_indices].transpose(0, 1).contiguous()
            )
            scatter_rows(
                last_mrope,
                state_slots,
                self.pool.reserved_region(LAST_MROPE_POSITION_REGION),
                (state_slots > 0).to(torch.int32),
                memory_capacity=self.pool.memory_capacity,
            )
        self.batch.finish(metadata)
        if self.sample:
            self.completion.run(logits)
        else:
            self.completion.record_completion()
        return GenerationOutput(metadata=metadata, hidden=hidden, logits=logits, feedback=feedback)


__all__ = [
    "GenerationOutput",
    "PreparedGeneration",
]
