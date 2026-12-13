# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 patch uploads and generation-scoped image feature publication."""

from dataclasses import dataclass

import torch

from ignition.components.vision_delivery import PreparedFeaturePublication

from .config import (
    VISION_FEATURES as FEATURES,
    VISION_MAX_POSITION_ID,
    VISION_PATCH_CAPACITIES as PATCH_CAPACITIES,
    VISION_PATCH_FEATURES as PATCH_FEATURES,
    VISION_POOLING as POOLING,
)
from .vision import VisionMetadata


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
    def allocate(cls, device):
        patches = max(PATCH_CAPACITIES)
        return cls(
            torch.zeros((patches, PATCH_FEATURES), dtype=torch.float32, device=device),
            torch.full((patches, 2), -1, dtype=torch.int64, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.full((1,), -1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )

    def buffers(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedVisionGeneration:
    def __init__(self, encoder, inputs, state, completion, frame, sequence):
        self.encoder, self.inputs, self.state = encoder, inputs, state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def __call__(self):
        e, i, s = self.encoder, self.inputs, self.state
        r = s.requests
        capacity = e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // (POOLING * POOLING)
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % (POOLING * POOLING) == 0)
        valid &= (offset >= 0) & (offset + features <= s.arena.shape[1])
        valid &= (offset == 0) | ((s.generation[slot] == i.vision_generation) & (s.count[slot] == offset))
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        live = torch.arange(capacity, device=count.device) < count
        pixels, positions = i.vision_pixel_values[:capacity], i.vision_position_ids[:capacity]
        pos_limit = min(capacity, VISION_MAX_POSITION_ID)
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < pos_limit))).all()
        errors = (~valid).to(torch.int32)
        usable = valid & live[:, None]
        masked_pixels = torch.where(usable, pixels, 0)
        metadata = VisionMetadata(
            position_ids=torch.where(usable, positions, -1),
            cu_seqlens=torch.where(valid, i.vision_cu_seqlens, 0),
            num_patches=torch.where(valid, count, 0),
        )
        output = e(masked_pixels, metadata)
        valid_features = metadata.num_patches // (POOLING * POOLING)
        feature_live = torch.arange(capacity // (POOLING * POOLING), device=count.device) < valid_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).int() * 64
        self.publish(output, valid_features, errors)
