# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-layer runtime state views and step metadata for Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass

import torch


from hyperflare_recipes.components.recurrent import DeltaState
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tuning import register_finalizer

LATENT_RECORD_BYTES = 656


@dataclass(frozen=True)
class CSAIndexState:
    """Paged C4 FP8 index cache and per-sequence incomplete-block pooling tails.

    - ``cache``: ``[pages, 64, 132]`` uint8 (64 C4-pooled keys/page, 128B FP8 + 4B FP32 scale).
    - ``tail``: ``[slots, 2, 4, 128]`` BF16 storing buffered ``(wk, wk_gate)`` for up to 3
      tokens of an unfinished 4-token CSA block.
    - ``tail_positions``: ``[slots, 4, 3]`` int64 storing 3D MRoPE ``(T, H, W)`` coordinates
      of the buffered tokens so block completion rotates using slot-0's exact frequencies.
    """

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
            cache=torch.zeros((pages, 64, 132), dtype=torch.uint8, device=device),
            tail=torch.zeros((slots, 2, 4, 128), dtype=torch.bfloat16, device=device),
            tail_positions=torch.zeros((slots, 4, 3), dtype=torch.int64, device=device),
        )


@dataclass(frozen=True)
class MLAState:
    """Paged 656-byte GLM_NSA FP8-latent + BF16-RoPE KV cache ``[pages * 4, 64, 656]`` plus paired CSA index state."""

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
class DSparkState:
    """Fixed-window SWA=2048 BF16 latent ring cache and tapped target hidden states."""

    swa_latent: torch.Tensor  # [slots, 3, swa_window, 576] BF16
    target_hidden: torch.Tensor  # [slots, 3, 4096] BF16


@dataclass(frozen=True)
class DecoderState:
    """Ordered per-layer states: ``DeltaState`` for KDA layers and ``MLAState`` for CSA MLA."""

    layers: tuple[DeltaState | MLAState, ...]


@dataclass(frozen=True)
class StepMetadata:
    """Step-level batch addressing shared by KDA and CSA Sparse MLA layers."""

    positions: torch.Tensor  # [tokens] int64 logical positions (-1 = inactive)
    mrope_positions: (
        torch.Tensor | None
    )  # [3, tokens] int64 (T, H, W) or None for text-only
    requests: torch.Tensor  # [tokens] int32 request index per token
    state_slots: (
        torch.Tensor
    )  # [sequences] int64 continuation state row per sequence (-1 = inactive)
    query_start_loc: torch.Tensor  # [sequences + 1] int32 cumulative token offsets
    block_table: torch.Tensor  # [sequences, max_pages] int32 paged KV page table
    live_tokens: torch.Tensor  # [1] int32 count of active tokens
    live_sequences: torch.Tensor  # [1] int32 count of active sequences

    @classmethod
    def allocate(
        cls,
        tokens: int,
        sequences: int,
        max_pages: int,
        device: torch.device | str,
        *,
        multimodal: bool = False,
    ) -> StepMetadata:
        return cls(
            positions=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            mrope_positions=torch.zeros((3, tokens), dtype=torch.int64, device=device)
            if multimodal
            else None,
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
        )


def shared_decl(
    session,
    role: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Reuse a shared declaration tensor per ``(role, shape, dtype, device)`` across all layers in ``session``."""
    examples = None
    if session is not None:
        examples = getattr(session, "_ling33_examples", None)
        if examples is None:
            examples = {}
            setattr(session, "_ling33_examples", examples)
            register_finalizer(session, examples.clear)
    return declaration_tensor(examples, role, shape, dtype, device)
