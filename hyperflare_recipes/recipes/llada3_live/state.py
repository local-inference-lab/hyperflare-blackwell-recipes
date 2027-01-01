# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Runtime continuation state containers and step metadata for LLaDA3.0-Live Thinker."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.recurrent import DeltaState
from ignition.preparation.examples import declaration_tensor

from .config import LATENT_DIM, PAGE_TOKENS


def shared_decl(
    session,
    role: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Return a session-shared declaration tensor to bound preparation example allocations."""
    cache = getattr(session, "_llada3_live_decls", None)
    if cache is None:
        cache = {}
        try:
            setattr(session, "_llada3_live_decls", cache)
        except AttributeError:
            pass
    return declaration_tensor(cache, role, shape, dtype, device)


@dataclass(frozen=True)
class MLAState:
    """Per-layer Dense MLA paged BF16 ``[pages, 64, 576]`` latent+RoPE KV cache."""

    cache: torch.Tensor

    @classmethod
    def allocate(cls, pages: int, device: torch.device | str) -> MLAState:
        if pages <= 0:
            raise ValueError("MLAState requires positive page count")
        return cls(
            cache=torch.zeros((pages, PAGE_TOKENS, LATENT_DIM), dtype=torch.bfloat16, device=device)
        )


@dataclass(frozen=True)
class DecoderState:
    """Hybrid decoder layer states (``DeltaState`` on KDA layers, ``MLAState`` on MLA layers)."""

    layers: tuple[DeltaState | MLAState, ...]


@dataclass
class StepMetadata:
    """Per-step metadata shared across Dense MLA layers and ``bootstrap.py``."""

    positions: torch.Tensor  # [tokens] int64
    lengths: torch.Tensor  # [sequences] int32 (total visible KV length per sequence)
    query_start_loc: torch.Tensor  # [sequences + 1] int32
    page_table: torch.Tensor  # [sequences, max_pages] int32
    token_page_table: torch.Tensor  # [tokens, max_pages] int32
    live_tokens: torch.Tensor  # [1] int32
    live_sequences: torch.Tensor  # [1] int32

    @classmethod
    def allocate(
        cls,
        tokens: int,
        sequences: int,
        max_pages: int,
        device: torch.device | str,
    ) -> StepMetadata:
        return cls(
            positions=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            lengths=torch.zeros((sequences,), dtype=torch.int32, device=device),
            query_start_loc=torch.zeros((sequences + 1,), dtype=torch.int32, device=device),
            page_table=torch.full((sequences, max_pages), -1, dtype=torch.int32, device=device),
            token_page_table=torch.full((tokens, max_pages), -1, dtype=torch.int32, device=device),
            live_tokens=torch.zeros((1,), dtype=torch.int32, device=device),
            live_sequences=torch.zeros((1,), dtype=torch.int32, device=device),
        )


__all__ = [
    "DecoderState",
    "DeltaState",
    "MLAState",
    "StepMetadata",
    "shared_decl",
]
