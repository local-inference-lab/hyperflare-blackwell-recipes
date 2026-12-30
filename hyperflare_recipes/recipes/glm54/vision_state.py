# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 patch uploads and generation-scoped image feature publication."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.components.vision_delivery import PreparedFeaturePublication

FEATURES = 8192
PATCH_CAPACITIES = (64, 256, 1024, 4096, 16384, 32768)
VISION_OUTPUT_HIDDEN = 6144


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device) -> VisionInputs:
        patches = max(PATCH_CAPACITIES)
        return cls(
            torch.zeros((patches, 1176), dtype=torch.float32, device=device),
            torch.zeros((patches, 2), dtype=torch.int64, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.full((1,), -1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedVisionGeneration:
    """Validate host-staged patches, run the GLM-5.4 vision encoder, and publish 6144-wide features."""

    compilation_namespace_exclude = ("tiered_moe_offload", "tiered_moe_weights")

    def __init__(self, encoder, inputs: VisionInputs, state, completion, frame, sequence):
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def __call__(self):
        self.forward()

    def forward(self):
        encoder, inputs, state = self.encoder, self.inputs, self.state
        from .vision import VisionMetadata

        requests, capacity = state.requests, encoder.capacity
        slot = inputs.vision_slot.long().clamp(0, requests.capacity - 1)
        count, offset = inputs.vision_num_patches, inputs.vision_feature_offset
        features = count // 4
        current = (inputs.vision_slot >= 0) & (inputs.vision_slot < requests.capacity)
        current &= (inputs.vision_generation == requests.generation[slot]) & (requests.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        valid &= (offset >= 0) & (offset + features <= state.arena.shape[1])
        valid &= (offset == 0) | ((state.generation[slot] == inputs.vision_generation) & (state.count[slot] == offset))
        valid &= (inputs.vision_cu_seqlens[0] == 0) & (inputs.vision_cu_seqlens[1] == count)
        valid &= (state.feature_slot >= 0) & (state.feature_slot < state.arena.shape[0])
        live = torch.arange(capacity, device=count.device) < count
        pixels = inputs.vision_pixel_values[:capacity]
        positions = inputs.vision_position_ids[:capacity]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < capacity))).all()
        errors = (~valid).to(torch.int32)
        metadata = VisionMetadata(
            torch.where(valid & live[:, None], positions, 0),
            torch.where(valid, inputs.vision_cu_seqlens, 0),
            torch.where(valid, count, 0),
        )
        output = encoder(torch.where(valid & live[:, None], pixels, 0).to(torch.bfloat16), metadata)
        feature_live = torch.arange(capacity // 4, device=count.device) < features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).int() * 64
        self.publish(output, metadata.num_patches // 4, errors)
        return output, errors
