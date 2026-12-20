# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse-Glimmer functional DFlash-2 composition and speculative preparation."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import torch

from hyperflare_recipes.components.dflash2 import (
    DraftAttention,
    DraftScratch,
    PreparedContext,
    PreparedDraft,
)
from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
from hyperflare_recipes.components.vocabulary_topk import bounded_vocabulary_top_k

from .config import PAGE_TOKENS
from .recipe import RECIPE


def _target_decoder(weights, tables, scratch, metadata, pool, **kwargs):
    del tables
    from .decoder import PreparedDecoder

    return PreparedDecoder(weights, scratch, metadata, pool, **kwargs)


class SpeculativePreparation(DFlash2Preparation):
    """Functional DFlash-2 speculative owner for Muse-Glimmer-1.5-30B (EXL3/BF16 target + MXFP8/NVFP4/BF16 draft)."""

    def __init__(
        self,
        weights,
        pool,
        requests,
        inputs,
        scratch,
        *,
        completion,
        frame,
        sequence,
        session,
        workspace,
        runtime,
        vocabulary_runtime,
        context_runtime,
        embedding_runtime,
        coordinator,
        verification_width: int = 8,
        block_size: int | None = None,
        examples=None,
    ) -> None:
        del context_runtime
        # Read draft head scaling from dflash_config (Muse-Glimmer-1.5-30B-assistant omits both,
        # so unary logits stay unscaled at output_multiplier=1.0 with no softcap to match the
        # candidate_selector codebook scale).
        draft_options = weights.config.draft.text.get("dflash_config", {})
        draft_softcap = draft_options.get("final_logit_softcapping")
        draft_output_multiplier = float(draft_options.get("output_multiplier", 1.0))
        # Target embed_tokens has RMS ~0.0625 and draft.layers.0.input_layernorm.weight has RMS ~0.0446
        # (vs ~0.31 in layers 1-4), so DFlash-2 consumes raw unnormalized target embeddings (matching muse_spark).
        use_sparse = weights.shard.world_size == 1
        vocab_top_k = bounded_vocabulary_top_k(RECIPE.sampling_defaults, capacity=64) if use_sparse else None
        super().__init__(
            weights,
            pool,
            requests,
            inputs,
            scratch,
            decoder=partial(_target_decoder, embedding_runtime=embedding_runtime),
            embedding=weights.embedding,
            head=weights.head,
            page_tokens=PAGE_TOKENS,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            workspace=workspace,
            verification_width=verification_width,
            runtime=runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
            block_size=weights.config.draft.block_size if block_size is None else block_size,
            gather_runtime=embedding_runtime,
            examples=examples,
            block_proposal_broadcast=use_sparse and vocab_top_k is not None,
            shortlist_only=True,
            vocabulary_top_k=vocab_top_k,
            final_logit_softcapping=None if draft_softcap is None else float(draft_softcap),
            valid_vocabulary=weights.config.vocabulary,
            embedding_norm_weight=None,
            head_activation_mode="a16",
            output_multiplier=draft_output_multiplier,
        )
        # Align draft local_vocabulary_size to the EXL3 128-aligned lm_head shard (202112 vs 202048 valid).
        _, _, local_vocab_width = weights.config.vocabulary_partition(weights.shard)
        self.draft_scratch = replace(self.draft_scratch, local_vocabulary_size=local_vocab_width)


__all__ = [
    "DraftAttention",
    "DraftScratch",
    "PreparedContext",
    "PreparedDraft",
    "SpeculativePreparation",
]
