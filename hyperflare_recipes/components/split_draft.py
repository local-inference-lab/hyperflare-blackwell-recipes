# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Causal confidence heads and prefix budget selection."""

import math
import heapq

import torch

from .linear import UnquantizedProjection


def causal_prefix(confidences, threshold):
    """Admit position i using only confidence through i and stop at the first failure.

    Confidence i must depend only on history and proposals preceding i. Looking
    ahead to a later confidence when deciding whether to admit i biases sampling.
    """
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("confidence threshold must be finite and in (0, 1]")
    product, count = 1., 0
    for confidence in confidences:
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be finite and in [0, 1]")
        product *= confidence
        if product < threshold:
            break
        count += 1
    return count


def lagged_budget(confidences, costs):
    """Choose a width from a completed previous round's confidence snapshot.

    Costs cover widths one through len(confidences)+1 and include the entire
    proposal, verification and feedback step. Current sampled drafts must not
    influence this decision.
    """
    if len(costs) != len(confidences) + 1 or any(not math.isfinite(c) or c <= 0 for c in costs):
        raise ValueError("positive complete-step costs must cover every verification width")
    expected, survival = 1., 1.
    utilities = [expected / costs[0]]
    for confidence, cost in zip(confidences, costs[1:], strict=True):
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be finite and in [0, 1]")
        survival *= confidence
        expected += survival
        utilities.append(expected / cost)
    return max(range(len(utilities)), key=utilities.__getitem__) + 1


def allocate_draft_budget(confidences, budget):
    """Allocate a fixed draft count across causal request prefixes.

    The caller chooses the budget independently of these sampled proposals.
    A request's next confidence enters the frontier only after its preceding
    position has been admitted. Ties prefer the earlier position, then request.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("draft budget must be a nonnegative integer")
    rows = [tuple(row) for row in confidences]
    if any(not math.isfinite(p) or not 0 <= p <= 1 for row in rows for p in row):
        raise ValueError("confidence must be finite and in [0, 1]")
    frontier = [(-row[0], 0, slot) for slot, row in enumerate(rows) if row]
    heapq.heapify(frontier)
    counts = [0] * len(rows)
    for _ in range(min(budget, sum(map(len, rows)))):
        probability, position, slot = heapq.heappop(frontier)
        counts[slot] += 1
        if position + 1 < len(rows[slot]):
            heapq.heappush(frontier, (probability * rows[slot][position + 1], position + 1, slot))
    return tuple(counts)


class PreparedDraftConfidence:
    """Compute FP32 confidence from proposal hidden and predecessor Markov features."""

    def __init__(self, source, weight, output, *, name, bias=None):
        from .embedding import PreparedEmbedding

        owner, batch, width = source.owner, source.batch, source.width
        hidden_width = source.draft.head_hidden_shape[-1]
        embedding = source.markov.embed.weight
        if weight.shape != (1, hidden_width + embedding.shape[1]):
            raise ValueError("confidence weight must cover hidden and preceding-token Markov features")
        tokens = torch.empty((batch * (width - 1),), dtype=torch.int64, device=embedding.device)
        markov = torch.empty((tokens.numel(), embedding.shape[1]), dtype=embedding.dtype, device=embedding.device)
        features = torch.empty((tokens.numel(), weight.shape[1]), dtype=weight.dtype, device=embedding.device)
        logits = torch.empty((tokens.numel(), 1), dtype=torch.float32, device=embedding.device)
        full_proposal = getattr(source, "full_proposal", None)
        head_hidden_pre_sliced = bool(getattr(source.draft, "head_hidden_pre_sliced", False))
        if head_hidden_pre_sliced:
            expected_slice = (owner.logit_offset, owner.logit_offset + width - 1)
            actual_slice = getattr(source.draft, "logit_slice", None)
            if actual_slice != expected_slice:
                raise ValueError(
                    f"pre-sliced draft head_hidden slice {actual_slice} does not match expected {expected_slice}"
                )
            offset = 0
        else:
            offset = owner.logit_offset
        self.use_staged = (
            full_proposal is not None
            and getattr(full_proposal, "stage_rows", False)
            and getattr(full_proposal, "batched_finish", False)
            and offset == 0
            and getattr(full_proposal, "active_steps", width - 1) == width - 1
        )
        self.embedding = None if self.use_staged else PreparedEmbedding(
            embedding, tokens, markov, session=owner.session,
            name=name + ".canonical_predecessors").functional(session=owner.session, dynamic_inputs=True)
        self.projection = UnquantizedProjection(features, weight, logits,
            session=owner.session, name=name, bias=bias).functional(session=owner.session)
        self.batch, self.depth, self.offset = batch, width - 1, offset
        self.feature_dtype = weight.dtype

    def __call__(self, proposal):
        hidden = proposal.features["head_hidden"][:, self.offset:self.offset + self.depth]
        staged = None if proposal.features is None else proposal.features.get("markov_staged")
        if staged is not None and self.offset == 0 and staged.shape[0] == self.depth:
            embedded = staged.transpose(0, 1)
        else:
            if self.embedding is None:
                if staged is not None and self.offset == 0:
                    raise ValueError(
                        f"PreparedDraftConfidence expected markov_staged depth {self.depth}, got {staged.shape[0]}"
                    )
                raise ValueError(
                    "PreparedDraftConfidence requires proposal features['markov_staged'] when use_staged=True"
                )
            preceding = torch.cat((torch.where(proposal.active[:, None], proposal.candidates[:, :1], 0),
                                   proposal.drafts[:, :self.depth - 1]), dim=1)
            embedded = self.embedding(token_ids=preceding.reshape(-1)).view(self.batch, self.depth, -1)
        features = torch.cat((hidden, embedded), dim=-1).to(self.feature_dtype)
        return self.projection(features.view(self.batch * self.depth, -1)).view(self.batch, self.depth).sigmoid()
