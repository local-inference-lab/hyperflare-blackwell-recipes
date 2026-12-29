# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Step-5 causal predictors bound to shared stochastic speculative rounds."""

from functools import partial

from hyperflare_recipes.components.causal_draft import PreparedCausalDraftRound

from .decoder import PreparedDecoder
from .mtp import PreparedAcceptedContext, PreparedProposals


class PreparedRound(PreparedCausalDraftRound):
    def __init__(self, owner, batch, width, name):
        super().__init__(
            owner,
            batch,
            width,
            name,
            decoder_factory=partial(
                PreparedDecoder,
                return_embedded=True,
                tune_overlap=getattr(owner, "tune_overlap", True),
            ),
            context_factory=lambda weights, metadata, pool, **kwargs: PreparedAcceptedContext(weights, metadata, pool),
            proposal_factory=PreparedProposals,
        )
