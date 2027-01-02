# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash patch uploads, newline injection, and feature publication."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.components.vision_state import VisionState

PATCH_CAPACITIES = (256, 1024, 4096, 16384)
MAX_PATCHES = 16384
FEATURES_PER_REQUEST = 4096
MAX_IMAGES = 8
PATCH_DIM = 768
POSITION_SIDE = 128


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor  # [MAX_PATCHES, 768] float32
    vision_interpolation_indices: torch.Tensor  # [MAX_PATCHES, 4] int64
    vision_interpolation_weights: torch.Tensor  # [MAX_PATCHES, 4] float32
    vision_position_ids: torch.Tensor  # [MAX_PATCHES, 2] int64
    vision_cu_seqlens: torch.Tensor  # [2] int32
    vision_num_patches: torch.Tensor  # [1] int32
    vision_slot: torch.Tensor  # [1] int32
    vision_generation: torch.Tensor  # [1] int64
    vision_feature_offset: torch.Tensor  # [1] int32

    @classmethod
    def allocate(cls, device) -> "VisionInputs":
        patches = MAX_PATCHES
        return cls(
            torch.zeros((patches, PATCH_DIM), dtype=torch.float32, device=device),
            torch.zeros((patches, 4), dtype=torch.int64, device=device),
            torch.zeros((patches, 4), dtype=torch.float32, device=device),
            torch.zeros((patches, 2), dtype=torch.int64, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.full((1,), -1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class Hy4VisionState(VisionState):
    """VisionState that also carries the learned ``image_newline`` feature."""

    def __init__(self, inputs, prefill, requests, *, image_newline: torch.Tensor,
                 image_token: int, newline_token: int, features: int, hidden: int,
                 image_slots: int | None = None):
        super().__init__(inputs, prefill, requests, image_token=image_token,
                         features=features, hidden=hidden, image_slots=image_slots)
        if image_newline.dtype != torch.bfloat16:
            raise ValueError("Hy4 image_newline must be bfloat16")
        self.image_newline = image_newline
        self.newline_token = newline_token

    def inject(self, metadata, embedding):
        super().inject(metadata, embedding)
        tokens = metadata.token_ids
        newline = tokens == self.newline_token
        embedding.copy_(torch.where(newline[:, None], self.image_newline,
                                    embedding))


class PreparedHy4VisionGeneration:
    """Validate host-staged patches, run the Hy4 vision encoder, and publish features."""

    compilation_namespace_exclude = ("tiered_moe_offload", "tiered_moe_weights")

    def __init__(self, encoder, inputs: VisionInputs, state: Hy4VisionState,
                 completion, frame, sequence):
        self.encoder, self.inputs, self.state = encoder, inputs, state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def __call__(self):
        return self.forward()

    def forward(self):
        from .vision_gpu import VisionMetadata

        encoder, inputs, state = self.encoder, self.inputs, self.state
        requests, capacity = state.requests, encoder.capacity
        slot = inputs.vision_slot.long().clamp(0, requests.capacity - 1)
        count = inputs.vision_num_patches
        offset = inputs.vision_feature_offset
        features = count // 4
        current = (inputs.vision_slot >= 0) & (inputs.vision_slot < requests.capacity)
        current &= (inputs.vision_generation > 0) & (inputs.vision_generation == requests.generation[slot])
        current &= requests.status[slot] == 1
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        valid &= (offset >= 0) & (offset + features <= state.arena.shape[1])
        valid &= (offset == 0) | ((state.generation[slot] == inputs.vision_generation)
                                  & (state.count[slot] == offset))
        valid &= (inputs.vision_cu_seqlens[0] == 0) & (inputs.vision_cu_seqlens[1] == count)
        valid &= (state.feature_slot >= 0) & (state.feature_slot < state.arena.shape[0])

        live = torch.arange(capacity, device=count.device) < count
        pixels = inputs.vision_pixel_values[:capacity]
        indices = inputs.vision_interpolation_indices[:capacity]
        weights = inputs.vision_interpolation_weights[:capacity]
        positions = inputs.vision_position_ids[:capacity]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((indices >= 0) & (indices < POSITION_SIDE * POSITION_SIDE))).all()
        valid &= (~live[:, None] | (torch.isfinite(weights) & (weights >= 0) & (weights <= 1))).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < MAX_PATCHES))).all()
        errors = (~valid).to(torch.int32)

        usable = valid & live[:, None]
        metadata = VisionMetadata(
            interpolation_indices=torch.where(usable, indices, 0),
            interpolation_weights=torch.where(usable, weights, 0.0),
            position_ids=torch.where(usable, positions, 0),
            cu_seqlens=torch.where(valid, inputs.vision_cu_seqlens, 0),
            num_patches=torch.where(valid, count, 0),
        )
        output = encoder(torch.where(usable, pixels, 0.0), metadata)
        feature_live = torch.arange(capacity // 4, device=count.device) < metadata.num_patches // 4
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).int() * 64
        self.publish(output, metadata.num_patches // 4, errors)
        return output, errors


__all__ = [
    "FEATURES_PER_REQUEST",
    "Hy4VisionState",
    "MAX_IMAGES",
    "MAX_PATCHES",
    "PATCH_CAPACITIES",
    "PATCH_DIM",
    "POSITION_SIDE",
    "PreparedHy4VisionGeneration",
    "VisionInputs",
]
