# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DFlash2 context projection and block proposal for the Glimmer 1.5 text decoder."""

from functools import partial

from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
from hyperflare_recipes.components.vocabulary_topk import bounded_vocabulary_top_k

from .config import PAGE_TOKENS
from .recipe import RECIPE


def _target_decoder(weights, tables, scratch, metadata, pool, **kwargs):
    from .decoder import PreparedDecoder

    return PreparedDecoder(weights, scratch, metadata, pool, **kwargs)


class SpeculativePreparation(DFlash2Preparation):
    def __init__(
        self,
        weights,
        pool,
        requests,
        inputs,
        scratch,
        *,
        embedding_runtime,
        shortlist_runtime=None,
        target_topk_runtime=None,
        logprob_runtime=None,
        result_runtime=None,
        **kwargs,
    ):
        top_k = bounded_vocabulary_top_k(RECIPE.sampling_defaults, capacity=64)
        super().__init__(
            weights, pool, requests, inputs, scratch,
            decoder=partial(_target_decoder, embedding_runtime=embedding_runtime),
            embedding=weights.embedding,
            head=weights.head,
            page_tokens=PAGE_TOKENS,
            gather_runtime=embedding_runtime,
            shortlist_runtime=embedding_runtime if shortlist_runtime is None else shortlist_runtime,
            target_topk_runtime=embedding_runtime if target_topk_runtime is None else target_topk_runtime,
            logprob_runtime=embedding_runtime if logprob_runtime is None else logprob_runtime,
            result_runtime=embedding_runtime if result_runtime is None else result_runtime,
            block_proposal_broadcast=top_k is not None,
            shortlist_only=True,
            vocabulary_top_k=top_k,
            valid_vocabulary=weights.config.vocabulary,
            head_activation_mode="a16",
            **kwargs,
        )
