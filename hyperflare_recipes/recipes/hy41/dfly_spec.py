# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DFly2.1 speculative preparation owner for Hy4.1-flash.

Carries the shared state ``PreparedParallelDraftRound`` (from
``hyperflare_recipes.components.parallel_draft``) reads for each speculative
round: the target decoder factory, the draft body factory (``PreparedDFly``),
the context updater (saves the anchor-layer selections), the RNG/generation
couner, and the draft scratch. The 5-layer DFly body itself lives in
``dfly_gpu.py``; this module only wires the round protocol and the per-round
verification width.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import torch

from hyperflare_recipes.components.speculation import SpeculativeRngState
from ignition.preparation.persistent import persistent_zeros

from .dfly_gpu import DFlyDraftWeights, PreparedDFly, PreparedDFlyContext

__all__ = ["DFlySpeculationPreparation", "DFlyForwards"]


def _speculative_decoder(weights, tables, scratch, metadata, pool, *, mode, session, name,
                         workspace, shared_expert_overlap=False, **kwargs):
    """Target decoder factory for a speculative round (mode ``decode`` or ``verify``)."""
    del tables, kwargs
    from .model import PreparedHy41Decoder

    return PreparedHy41Decoder(
        weights, scratch, metadata, pool, mode=mode, session=session, name=name,
        workspace=workspace, sample=True, shared_expert_overlap=shared_expert_overlap)


def _draft_factory(weights, scratch, metadata, pool, *, session, name, workspace, **kwargs):
    del kwargs
    # ``weights`` here is the target Hy41ModelWeights; the DFly2.1 draft bundle is
    # attached as ``weights.draft`` by bootstrap (also accept the bundle directly).
    bundle = getattr(weights, "draft", None)
    if bundle is None or not hasattr(bundle, "draft"):
        bundle = weights
    return PreparedDFly(
        bundle, metadata=metadata, pool=pool, session=session, name=name,
        workspace=workspace, examples=scratch.examples if scratch is not None else None).functional(
        session=session)


def _context_factory(weights, auxiliary, metadata, pool, *, session, name, workspace):
    del weights, auxiliary
    return PreparedDFlyContext(None, None, metadata, pool, session=session, name=name,
                               workspace=workspace)


class DFlyForwards:
    """Forward factories consumed by ``PreparedParallelDraftRound``."""

    decoder = staticmethod(_speculative_decoder)
    context = staticmethod(_context_factory)
    draft = staticmethod(_draft_factory)
    markov = None

    def __init__(self, *, shared_expert_overlap: bool = False):
        # The target decoder factory is per-preparation: bind the layout knob.
        self.decoder = partial(_speculative_decoder,
                               shared_expert_overlap=bool(shared_expert_overlap))


class DFlySpeculationPreparation:
    """Shared DFly2.1 draft state consumed by every ``PreparedParallelDraftRound``."""

    def __init__(self, weights, tables, pool, requests, inputs, scratch, *, draft_weights,
                 completion, frame, sequence, session, workspace, collectives, draft_tokens,
                 page_tokens, shared_expert_overlap=False):
        self.weights, self.tables, self.pool = weights, tables, pool
        self.requests, self.inputs, self.scratch = requests, inputs, scratch
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace = session, workspace
        self.collectives = dict(collectives)
        self.draft_weights = draft_weights
        self.page_tokens = page_tokens
        # The DFly2.1 draft implements the recurrent (recurrent_only) proposal
        # protocol, which PreparedParallelDraftRound only drives on the
        # vocabulary-parallel path; with it off the draft logits are never
        # produced.  TP=1 means local vocabulary == full vocabulary.
        self.vocabulary_parallel_sampling = True
        # The recipe declares a top_p range (0.01-1.0), so the frozen-protocol
        # requests can filter. Without this the vocabulary-parallel target path
        # rejects any top_p != 1 with INVALID_DISTRIBUTION (device error 1).
        self.vocabulary_filter_targets = True
        self.block_proposal_broadcast = False
        self.result_runtime = None
        self.sampling_runtime = None
        self.logprob_runtime = None
        self.markov_runtime = None
        self.target_weights = weights
        # The anchor predicts the first draft (`sample_from_anchor`), so a block
        # holds one position per verified token (width tokens => width-1 drafts).
        self.block_size = max(1, int(draft_tokens))
        self.logit_offset = 0
        self.forwards = DFlyForwards(shared_expert_overlap=shared_expert_overlap)
        self.rng = SpeculativeRngState.allocate(pool.backing.device, capacity=requests.capacity)
        self.generation, self.offset = (
            persistent_zeros(requests.generation.shape, requests.generation.dtype,
                             requests.generation.device) for _ in range(2))
        self.draft_scratch = scratch

    def verification_sampling_runtime(self, summary_words: int):
        del summary_words
        return None
