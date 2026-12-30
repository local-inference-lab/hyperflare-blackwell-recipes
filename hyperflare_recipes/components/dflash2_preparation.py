# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared parallel draft preparation owners for captured target-verification rounds."""

from functools import partial
from types import SimpleNamespace

import torch

from .dflash2 import DraftScratch, PreparedContext, PreparedDraft
from .dflash2_geometry import conv_geometry
from .parallel_draft import PreparedParallelDraftRound
from .speculation import SpeculativeRngState


class PreparedDFlash2Round(PreparedParallelDraftRound):
    """Prepared parallel-draft round that forwards page rebinding to its target decoder."""

    def rebind_pages(self, _pages=None):
        """Rebind KV page storage on the target decoder when it implements ``rebind_pages``."""
        if self.decoder is None:
            return
        rebind = getattr(self.decoder, "rebind_pages", None)
        if rebind is not None:
            rebind()


class ParallelDraftPreparation:
    """Common owner state, round factory, and serialization hooks for parallel drafters."""

    _label = "Parallel draft"

    def __init__(self, weights, pool, requests, inputs, scratch, *, decoder, embedding, head,
                 page_tokens, completion, frame, sequence, session, workspace,
                 verification_width=8, study_width=None, runtime=None,
                 vocabulary_runtime=None, coordinator=None, block_size=None, gather_runtime=None, examples=None,
                 result_runtime=None, shortlist_runtime=None, block_proposal_broadcast=False, shortlist_only=False,
                 vocabulary_top_k=None, target_topk_runtime=None, logprob_runtime=None,
                 final_logit_softcapping=None, selector_softcap_mode="before_correction",
                 valid_vocabulary=None, embedding_norm_weight=None,
                 head_activation_mode="a16", convolution_runtime=None, shortlist_top_k=None):
        width = verification_width if study_width is None else study_width
        if type(width) is not int or not 1 <= width <= 16:
            raise ValueError(f"{self._label} verification capacity must be an integer in [1,16]")
        self.study_width, self.page_tokens = study_width, page_tokens
        self.examples = {} if examples is None else examples
        self.weights, self.tables, self.pool = weights, None, pool
        self.requests, self.inputs, self.scratch = requests, inputs, scratch
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace = session, workspace
        self.collectives = dict(runtime=runtime, vocabulary_runtime=vocabulary_runtime, coordinator=coordinator)
        self.gather_runtime = gather_runtime
        self.result_runtime = result_runtime
        self.block_proposal_broadcast = block_proposal_broadcast
        self.vocabulary_top_k = vocabulary_top_k
        self.target_topk_runtime = target_topk_runtime
        self.logprob_runtime = logprob_runtime
        self.markov_runtime = None
        self.owners = []
        self.rng = SpeculativeRngState.allocate(pool.backing.device, capacity=requests.capacity)
        self.generation, self.offset = torch.zeros_like(requests.generation), torch.zeros_like(requests.generation)
        block_size = width if block_size is None else block_size
        if type(block_size) is not int or not width <= block_size <= 16:
            raise ValueError(f"{self._label} proposal block must cover the verification width through sixteen tokens")
        self.block_size, self.logit_offset = block_size, 1
        self.forwards, self.draft_scratch = self._configure_draft(
            weights=weights,
            pool=pool,
            requests=requests,
            decoder=decoder,
            embedding=embedding,
            head=head,
            page_tokens=page_tokens,
            width=width,
            block_size=block_size,
            coordinator=coordinator,
            gather_runtime=gather_runtime,
            shortlist_runtime=shortlist_runtime,
            shortlist_only=shortlist_only,
            final_logit_softcapping=final_logit_softcapping,
            selector_softcap_mode=selector_softcap_mode,
            valid_vocabulary=valid_vocabulary,
            embedding_norm_weight=embedding_norm_weight,
            head_activation_mode=head_activation_mode,
            convolution_runtime=convolution_runtime,
            shortlist_top_k=shortlist_top_k,
        )

    def _configure_draft(self, **kwargs):
        raise NotImplementedError

    def round(self, batch, width, name, *, target_token_capacity=None):
        operation = PreparedDFlash2Round(self, batch, width, name,
            target_token_capacity=target_token_capacity, forwards=self.forwards)
        operation.prepare()
        self.owners.append(operation)
        return operation

    def release_examples(self):
        self.scratch = self.draft_scratch = None
        if self.examples is not None:
            self.examples.clear()
        self.examples = None

    def __copy__(self):
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        return clone

    def __getstate__(self):
        # Forward tracing never reads catalog registries or constructor closures.
        state = dict(self.__dict__)
        state["owners"] = []
        state["forwards"] = None
        return state


def configure_dflash2_draft(
    *,
    examples,
    weights,
    pool,
    requests,
    decoder,
    embedding,
    head,
    width,
    block_size,
    coordinator,
    gather_runtime,
    shortlist_runtime,
    shortlist_only,
    final_logit_softcapping,
    selector_softcap_mode,
    valid_vocabulary,
    embedding_norm_weight,
    head_activation_mode,
    convolution_runtime=None,
    shortlist_top_k=None,
    **_unused,
):
    """Build DFlash2 forward factories and scratch after validating window and conv bounds."""
    if block_size > weights.config.draft.attention.window:
        raise ValueError("DFlash2 proposal block must not exceed the draft sliding window")
    conv_kernel_size, _ = conv_geometry(weights.config.draft)
    if width > 1 and block_size < conv_kernel_size:
        raise ValueError("DFlash2 proposal block must cover the draft convolution kernel size")
    forwards = SimpleNamespace(
        decoder=decoder,
        context=partial(PreparedContext, runtime=gather_runtime, coordinator=coordinator, examples=examples),
        draft=partial(
            PreparedDraft,
            embedding=embedding,
            head=head,
            output_multiplier=1.,
            final_logit_softcapping=final_logit_softcapping,
            selector_softcap_mode=selector_softcap_mode,
            valid_vocabulary=valid_vocabulary,
            embedding_norm_weight=embedding_norm_weight,
            embedding_runtime=gather_runtime,
            examples=examples,
            shortlist_only=shortlist_only,
            shortlist_runtime=shortlist_runtime,
            head_activation_mode=head_activation_mode,
            convolution_runtime=convolution_runtime,
            shortlist_top_k=shortlist_top_k,
        ),
        markov=None,
    )
    draft_scratch = DraftScratch.allocate(
        weights.config.draft,
        weights.shard,
        requests.capacity * block_size,
        pool.backing.device,
        block_size=block_size,
    )
    return forwards, draft_scratch


class DFlash2Preparation(ParallelDraftPreparation):
    _label = "DFlash2"

    def _configure_draft(self, **kwargs):
        return configure_dflash2_draft(examples=self.examples, **kwargs)


class PreparedContextAbsorption:
    """Absorb consumed target rows after a prefill forward."""

    def __init__(self, decoder, context, metadata=None):
        self.decoder, self.context = decoder, context.functional()
        decoder.release_outputs()

    def __call__(self, metadata):
        result = self.decoder(metadata)
        self.context(result[2], metadata.lengths, metadata)
        return result
