# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Muse Spark DFlash2 composition and speculative preparation."""

from dataclasses import dataclass
from functools import partial

from hyperflare_recipes.components.dflash2 import (
    DraftScratch,
    PreparedContext,
    PreparedDraft as _PreparedDraft,
)
from hyperflare_recipes.components.speculation import SpeculativeRngState
from ignition.preparation.persistent import persistent_zeros

from .pool import PAGE_TOKENS


class PreparedDraft(_PreparedDraft):
    def __init__(self, weights, *args, **kwargs):
        options = weights.config.draft.text["dflash_config"]
        super().__init__(weights, *args, embedding=weights.embedding, head=weights.head,
            output_multiplier=options["output_multiplier"],
            final_logit_softcapping=options["final_logit_softcapping"], **kwargs)


@dataclass(frozen=True)
class DraftForwards:
    decoder: object
    context: object
    draft: object
    markov: object = None


def _target_decoder(weights, tables, scratch, metadata, pool, **kwargs):
    del tables
    from .decoder import PreparedDecoder

    return PreparedDecoder(weights, scratch, metadata, pool, **kwargs)


class SpeculativePreparation:
    def __init__(self, weights, pool, requests, inputs, scratch, *, completion, frame, sequence,
                 session, workspace, runtime, vocabulary_runtime, context_runtime, embedding_runtime,
                 preexpert_runtime, coordinator):
        self.page_tokens = PAGE_TOKENS
        self.weights, self.tables, self.pool = weights, None, pool
        self.requests, self.inputs, self.scratch = requests, inputs, scratch
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace = session, workspace
        self.collectives = dict(runtime=runtime, vocabulary_runtime=vocabulary_runtime, coordinator=coordinator)
        self.markov_runtime = None
        self.examples = {}
        self.forwards = DraftForwards(
            partial(_target_decoder, embedding_runtime=embedding_runtime, preexpert_runtime=preexpert_runtime),
            partial(PreparedContext, runtime=context_runtime, coordinator=coordinator, examples=self.examples),
            partial(PreparedDraft, embedding_runtime=embedding_runtime, examples=self.examples),
        )
        device = pool.backing.device
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.generation = persistent_zeros(requests.generation.shape, requests.generation.dtype, device)
        self.offset = persistent_zeros(requests.generation.shape, requests.generation.dtype, device)
        self.block_size, self.logit_offset = weights.config.draft.block_size, 1
        self.draft_scratch = DraftScratch.allocate(
            weights.config.draft, weights.shard, requests.capacity * self.block_size, device
        )
