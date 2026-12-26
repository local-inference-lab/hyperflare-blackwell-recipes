# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Runtime continuation, KV/index state containers, and canonical step metadata for Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.recurrent import DeltaState
from ignition.preparation.examples import declaration_tensor

from .config import (
    INDEX_POOLS_PER_PAGE,
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
)


def shared_decl(
    session,
    role: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Return a session-shared declaration tensor (avoids multi-GiB per-layer example allocations)."""
    cache = getattr(session, "_ling33_decls", None)
    if cache is None:
        cache = {}
        try:
            setattr(session, "_ling33_decls", cache)
        except AttributeError:
            pass
    return declaration_tensor(cache, role, shape, dtype, device)


@dataclass(frozen=True)
class CSAIndexState:
    """Paged FP8 C4-pooled indexer cache plus per-sequence partial 4-token tail buffer."""

    cache: torch.Tensor
    tail: torch.Tensor
    tail_positions: torch.Tensor

    @classmethod
    def allocate(
        cls, pages: int, slots: int, device: torch.device | str
    ) -> CSAIndexState:
        if pages <= 0 or slots <= 0:
            raise ValueError("CSAIndexState requires positive pages and slots")
        return cls(
            cache=torch.zeros(
                (pages, INDEX_POOLS_PER_PAGE, INDEX_RECORD_BYTES),
                dtype=torch.uint8,
                device=device,
            ),
            tail=torch.zeros((slots, 2, 4, 128), dtype=torch.bfloat16, device=device),
            tail_positions=torch.zeros((slots, 4, 3), dtype=torch.int64, device=device),
        )


@dataclass(frozen=True)
class MLAState:
    """Per-layer Sparse MLA 656B GLM_NSA KV cache and CSA C4 indexer state."""

    cache: torch.Tensor
    index: CSAIndexState

    @classmethod
    def allocate(cls, pages: int, slots: int, device: torch.device | str) -> MLAState:
        return cls(
            cache=torch.zeros(
                (pages * 4, 64, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device
            ),
            index=CSAIndexState.allocate(pages, slots, device),
        )


@dataclass(frozen=True)
class DecoderState:
    """Hybrid decoder layer states (63 ``DeltaState`` + 9 ``MLAState``)."""

    layers: tuple[DeltaState | MLAState, ...]


@dataclass
class StepMetadata:
    """Canonical per-step metadata shared across CSA indexing, Sparse MLA, and ``bootstrap.py``."""

    positions: torch.Tensor
    requests: torch.Tensor
    state_slots: torch.Tensor
    query_start_loc: torch.Tensor
    block_table: torch.Tensor
    live_tokens: torch.Tensor
    live_sequences: torch.Tensor
    token_block_table: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        sequences: int,
        max_pages: int,
        device: torch.device | str,
        *,
        token_table: bool = False,
    ) -> StepMetadata:
        return cls(
            positions=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            requests=torch.zeros((tokens,), dtype=torch.int32, device=device),
            state_slots=torch.zeros((sequences,), dtype=torch.int64, device=device),
            query_start_loc=torch.zeros(
                (sequences + 1,), dtype=torch.int32, device=device
            ),
            block_table=torch.full(
                (sequences, max_pages), -1, dtype=torch.int32, device=device
            ),
            live_tokens=torch.zeros((1,), dtype=torch.int32, device=device),
            live_sequences=torch.zeros((1,), dtype=torch.int32, device=device),
            token_block_table=(
                torch.full((tokens, max_pages), -1, dtype=torch.int32, device=device)
                if token_table
                else None
            ),
        )


__all__ = [
    "CSAIndexState",
    "DecoderState",
    "DeltaState",
    "LATENT_RECORD_BYTES",
    "MLAState",
    "StepMetadata",
    "shared_decl",
]
