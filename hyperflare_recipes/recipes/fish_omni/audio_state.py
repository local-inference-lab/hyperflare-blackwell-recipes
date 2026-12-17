# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-request audio feature arena and token-position injection for FishOmni."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .config import AUDIO_FEATURES_PER_REQUEST


@triton.jit
def _inject_audio_features_kernel(
    Hidden, AudioArena, TokenIds, AudioFeatureIdx, AudioSlot,
    hidden_stride, arena_slot_stride, arena_feat_stride,
    AUDIO_PAD_ID: tl.constexpr, HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tid = tl.load(TokenIds + row)
    if tid != AUDIO_PAD_ID:
        return
    fidx = tl.load(AudioFeatureIdx + row).to(tl.int64)
    slot = tl.load(AudioSlot + row).to(tl.int64)
    if fidx < 0 or slot < 0:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    val = tl.load(AudioArena + slot * arena_slot_stride + fidx * arena_feat_stride + cols, mask=mask, other=0.0)
    tl.store(Hidden + row * hidden_stride + cols, val, mask=mask)


@dataclass
class FishAudioState:
    """Generation-scoped audio feature arena compatible with ignition PreparedFeaturePublication."""

    requests: object
    arena: torch.Tensor          # [feature_slots, features_per_request, hidden] BF16
    generation: torch.Tensor     # [request_capacity] int64
    count: torch.Tensor          # [request_capacity] int32
    feature_slot: torch.Tensor   # [1] int32
    audio_pad_token_id: int

    @classmethod
    def allocate(cls, requests, *, feature_slots: int, hidden_size: int, audio_pad_token_id: int,
                 features_per_request: int = AUDIO_FEATURES_PER_REQUEST, device) -> "FishAudioState":
        cap = requests.capacity
        return cls(
            requests=requests,
            arena=torch.zeros((feature_slots, features_per_request, hidden_size), dtype=torch.bfloat16, device=device),
            generation=torch.zeros((cap,), dtype=torch.int64, device=device),
            count=torch.zeros((cap,), dtype=torch.int32, device=device),
            feature_slot=torch.zeros((1,), dtype=torch.int32, device=device),
            audio_pad_token_id=audio_pad_token_id,
        )

    def inject(self, metadata, hidden: torch.Tensor) -> None:
        if not hasattr(metadata, "audio_feature_index") or metadata.audio_feature_index is None:
            return
        rows, h = hidden.shape
        block = triton.next_power_of_2(h)
        torch.library.wrap_triton(_inject_audio_features_kernel)[(rows,)](
            hidden, self.arena, metadata.token_ids, metadata.audio_feature_index, metadata.audio_feature_slot,
            hidden.stride(0), self.arena.stride(0), self.arena.stride(1),
            AUDIO_PAD_ID=self.audio_pad_token_id, HIDDEN=h, BLOCK=block, num_warps=8,
        )
