# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-request audio feature arena and token-position injection for FishOmni."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import AUDIO_FEATURES_PER_REQUEST


@dataclass
class FishAudioState:
    """Generation-scoped audio feature arena compatible with ignition PreparedFeaturePublication."""

    requests: object
    prefill: object
    arena: torch.Tensor          # [feature_slots, features_per_request, hidden] BF16
    generation: torch.Tensor     # [request_capacity] int64
    count: torch.Tensor          # [request_capacity] int32
    feature_slot: torch.Tensor   # [1] int32 (shared with prefill.audio_feature_slot)
    audio_pad_token_id: int

    @classmethod
    def allocate(
        cls,
        requests,
        prefill,
        *,
        feature_slots: int,
        hidden_size: int,
        audio_pad_token_id: int,
        features_per_request: int = AUDIO_FEATURES_PER_REQUEST,
        device,
    ) -> "FishAudioState":
        cap = requests.capacity
        return cls(
            requests=requests,
            prefill=prefill,
            arena=torch.zeros((feature_slots, features_per_request, hidden_size), dtype=torch.bfloat16, device=device),
            generation=torch.zeros((cap,), dtype=torch.int64, device=device),
            count=torch.zeros((cap,), dtype=torch.int32, device=device),
            feature_slot=prefill.audio_feature_slot,
            audio_pad_token_id=audio_pad_token_id,
        )

    def inject(self, metadata, hidden: torch.Tensor) -> None:
        index = self.prefill.audio_token_indices[: hidden.shape[0]]
        slot_buf = self.feature_slot
        audio_mask = (
            (metadata.positions >= 0)
            & (index >= 0)
            & (index < self.arena.shape[1])
            & (slot_buf >= 0)
            & (slot_buf < self.arena.shape[0])
        )
        slot = slot_buf.long().clamp(0, self.arena.shape[0] - 1)
        indices = index.long().clamp(0, self.arena.shape[1] - 1)
        hidden.copy_(torch.where(audio_mask[:, None], self.arena[slot, indices], hidden))
