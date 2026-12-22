# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native 1-step MTP proposal head and speculative round for Nemotron-3.5-Parse.

Exact model math:
    tok_emb = embed_tokens[pending_token] * sqrt(1024)
    mtp_h   = extra_heads[0](last_normed_hidden + extra_proj[0](tok_emb))
    logits  = lm_head(mtp_h)

The 1-step MTP head uses no KV cache, attention, or extra continuation state beyond
``pool.last_hidden``. It plugs into ``PreparedCausalDraftRound`` so repetition penalty,
temperature, top_k, and top_p match non-speculative decoding.
"""

from __future__ import annotations

import torch

from hyperflare_recipes.components.causal_draft import PreparedCausalDraftRound
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.components.state import gather_rows

from .config import EMBED_SCALE, HIDDEN, VOCABULARY
from .decoder import PreparedDecoder


class _NoopAcceptedContext:
    """Stateless 1-step MTP needs no teacher-forcing context beyond `pool.last_hidden`."""

    def functional(self):
        return self

    def __call__(self, auxiliary, counts, metadata=None):
        del auxiliary, counts, metadata

    def scratch_tensors(self):
        return ()


class PreparedNemotronMTPProposal:
    """Single-step stateless MTP proposer (`depth` in {0, 1}) for `PreparedCausalDraftRound`."""

    def __init__(
        self,
        weights,
        pool,
        draft_scratch,
        batch: int,
        depth: int,
        *,
        session,
        workspace,
        name: str,
        **extra_collectives,
    ):
        del draft_scratch, extra_collectives
        if depth > 1:
            raise ValueError(f"Nemotron-3.5-Parse supports at most 1-step MTP (got depth={depth})")
        self.weights = weights
        self.pool = pool
        self.batch = int(batch)
        self.depth = int(depth)
        self.logit_shape = (self.batch, VOCABULARY)
        self.logit_dtype = torch.bfloat16

        device = pool.backing.device
        if self.depth == 0:
            self.embedding = self.extra_proj = self.extra_head = self.lm_head = None
            return

        draft_w = weights.draft
        if draft_w is None:
            raise ValueError("MTP proposal requires loaded `weights.draft`")

        tok_example = torch.zeros((self.batch,), dtype=torch.int64, device=device)
        emb_example = torch.zeros((self.batch, HIDDEN), dtype=torch.bfloat16, device=device)
        proj_example = torch.zeros((self.batch, HIDDEN), dtype=torch.bfloat16, device=device)
        head_example = torch.zeros((self.batch, HIDDEN), dtype=torch.bfloat16, device=device)
        local_logits = torch.zeros((self.batch, VOCABULARY), dtype=torch.bfloat16, device=device)
        logits = torch.zeros((self.batch, VOCABULARY), dtype=torch.bfloat16, device=device)

        self.embedding = PreparedEmbedding(
            weights.embedding,
            tok_example,
            emb_example,
            session=session,
            name=f"{name}.embed",
        ).functional(session=session, dynamic_inputs=True)
        self.extra_proj = UnquantizedProjection(
            emb_example,
            draft_w.extra_proj_w,
            proj_example,
            bias=draft_w.extra_proj_b,
            session=session,
            name=f"{name}.extra_proj",
        ).functional(session=session)
        self.extra_head = UnquantizedProjection(
            proj_example,
            draft_w.extra_head_w,
            head_example,
            bias=draft_w.extra_head_b,
            session=session,
            name=f"{name}.extra_head",
        ).functional(session=session)
        self.lm_head = PreparedVocabularyProjection(
            head_example,
            weights.head,
            local_logits,
            logits,
            runtime=None,
            coordinator=None,
            session=session,
            name=f"{name}.lm_head",
            activation_mode="auto",
            workspace=workspace,
        ).functional(session=session)

    def begin(self, state_rows: torch.Tensor) -> torch.Tensor | None:
        if self.depth == 0:
            return None
        h_prev = torch.empty((self.batch, HIDDEN), dtype=torch.bfloat16, device=state_rows.device)
        gather_rows(self.pool.last_hidden, state_rows, h_prev)
        return h_prev

    def step(
        self,
        draft_state: torch.Tensor,
        step_index: int,
        tokens: torch.Tensor,
        before: torch.Tensor,
        states: torch.Tensor,
        active: torch.Tensor,
        proposing: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del step_index, before, states, active, proposing
        tok_emb = (
            self.embedding(token_ids=tokens.clamp(0, VOCABULARY - 1).contiguous()).float() * EMBED_SCALE
        ).to(torch.bfloat16)
        proj = self.extra_proj(tok_emb)
        mtp_h = self.extra_head(draft_state + proj)
        logits = self.lm_head(mtp_h)
        return logits, mtp_h

    def finish(self, draft_state, before, states, active) -> None:
        del draft_state, before, states, active

    def release_outputs(self) -> None:
        pass

    def scratch_tensors(self):
        return ()


class PreparedNemotronSpeculativeRound(PreparedCausalDraftRound):
    """Causal 1-step MTP speculative round (`width=1` decode or `width=2` draft+verify)."""

    def __init__(self, owner, batch: int, width: int, name: str, *, megakernel_scratch: torch.Tensor | None = None):
        def decoder_factory(weights, scratch, metadata, pool, *, mode, name, overlap=False, **common):
            return PreparedDecoder(
                weights,
                scratch,
                metadata,
                pool,
                mode=mode,
                width=width,
                name=name,
                overlap=overlap,
                sample=True,
                megakernel_scratch=megakernel_scratch,
                **common,
            )

        def context_factory(weights, metadata, pool, **common):
            del weights, metadata, pool, common
            return _NoopAcceptedContext()

        super().__init__(
            owner,
            batch,
            width,
            name,
            decoder_factory=decoder_factory,
            context_factory=context_factory,
            proposal_factory=PreparedNemotronMTPProposal,
            draft_context_lag=0,
        )
