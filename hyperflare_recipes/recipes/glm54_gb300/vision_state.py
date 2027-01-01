# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 patch uploads and generation-scoped image/video feature publication."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.components.vision_delivery import PreparedFeaturePublication

from .vision import VISION_PATCH_WIDTH, VisionMetadata

# Sized for high-resolution multi-image and multi-frame video prompts (up to 256 frame-pairs
# = 512 sampled frames at 2 fps, 32,768 visual tokens per request).
FEATURES = 32768
MAX_VISUAL_GRIDS = 256
PATCH_CAPACITIES = (64, 256, 1024, 4096, 16384, 32768)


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
    def allocate(cls, device: torch.device | str) -> VisionInputs:
        patches = max(PATCH_CAPACITIES)
        return cls(
            vision_pixel_values=torch.zeros((patches, VISION_PATCH_WIDTH), dtype=torch.float32, device=device),
            vision_position_ids=torch.zeros((patches, 2), dtype=torch.int64, device=device),
            vision_cu_seqlens=torch.zeros(2, dtype=torch.int32, device=device),
            vision_num_patches=torch.zeros(1, dtype=torch.int32, device=device),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=torch.zeros(1, dtype=torch.int64, device=device),
            vision_feature_offset=torch.zeros(1, dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedVisionGeneration:
    """Captured GLM-5.4 vision graph validating image or video frame-pair uploads and publishing features."""

    compilation_namespace_exclude = ("tiered_moe_offload", "tiered_moe_weights")

    def __init__(self, encoder, inputs: VisionInputs, state, completion, frame, sequence) -> None:
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def __call__(self):
        self.forward()

    def forward(self):
        e, i, s = self.encoder, self.inputs, self.state
        r, capacity = s.requests, e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // 4
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        valid &= (offset >= 0) & (offset + features <= s.arena.shape[1])
        valid &= (offset == 0) | ((s.generation[slot] == i.vision_generation) & (s.count[slot] == offset))
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        positions = i.vision_position_ids[:capacity]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < capacity))).all()
        errors = (~valid).to(torch.int32)
        m = VisionMetadata(
            torch.where(valid & live[:, None], positions, 0),
            torch.where(valid, i.vision_cu_seqlens, 0),
            torch.where(valid, count, 0),
        )
        output = e(torch.where(valid & live[:, None], pixels, 0).to(torch.bfloat16), m)
        feature_live = torch.arange(capacity // 4, device=count.device) < features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).int() * 64
        self.publish(output, m.num_patches // 4, errors)
        return output, errors


__all__ = ["FEATURES", "MAX_VISUAL_GRIDS", "PATCH_CAPACITIES", "PreparedVisionGeneration", "VisionInputs"]
