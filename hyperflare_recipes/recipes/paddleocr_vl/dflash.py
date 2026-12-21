# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PaddleOCR-VL target verification and DFlash2 proposals (2L GQA, block_size=8)."""

from __future__ import annotations

from types import SimpleNamespace

from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation

from .config import PAGE_TOKENS
from .decoder import PreparedDecoder
from .draft_config import DRAFT_BLOCK_SIZE, DRAFT_SELECTOR_TOP_K


class SpeculativePreparation(DFlash2Preparation):
    """Pure dense-GQA DFlash2 speculative preparation without recurrent rollback state."""

    def __init__(
        self,
        weights,
        pool,
        requests,
        inputs,
        scratch,
        *,
        inv_freq,
        completion,
        frame,
        sequence,
        session,
        workspace,
        verification_width: int = DRAFT_BLOCK_SIZE,
        study_width: int | None = None,
        vocabulary_top_k: int | None = DRAFT_SELECTOR_TOP_K,
    ):
        tap_layers = tuple(weights.config.draft.target_layers)

        def decoder(
            weights,
            tables,
            scratch,
            metadata,
            pool,
            *,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            vocabulary_parallel: bool = False,
            **kwargs,
        ):
            del tables, runtime, vocabulary_runtime, coordinator
            mode = kwargs.get("mode", "verify")
            width = metadata.max_query_tokens if mode == "verify" else 1
            return PreparedDecoder(
                weights,
                scratch,
                metadata,
                pool,
                inv_freq=inv_freq,
                width=width,
                tap_layers=tap_layers,
                vocabulary_parallel=vocabulary_parallel,
                **kwargs,
            )

        draft_head = weights.head if weights.draft_head is None else weights.draft_head
        # Enable fused single-warp Triton decode prologue (_draft_propose_prologue_kernel) on RotaryBatch.
        self.policy = SimpleNamespace(decode=SimpleNamespace(fuse_decode_prologue=True))
        super().__init__(
            weights,
            pool,
            requests,
            inputs,
            scratch,
            decoder=decoder,
            embedding=weights.embedding,
            head=draft_head,
            page_tokens=PAGE_TOKENS,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            workspace=workspace,
            verification_width=verification_width,
            study_width=study_width,
            block_size=weights.config.draft.block_size,
            block_proposal_broadcast=True,
            shortlist_only=True,
            vocabulary_top_k=vocabulary_top_k,
            head_activation_mode="a16",
        )
