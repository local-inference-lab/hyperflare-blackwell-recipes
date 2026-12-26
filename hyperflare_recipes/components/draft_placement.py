# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0


import torch
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor


def pinned_draft_bias(correction: torch.Tensor, layer: int, pinned_ids: tuple[int, ...]) -> torch.Tensor:
    """Prepare a selection-only bias in checkpoint order for a three-layer shared directory row."""
    if correction.shape != (128,) or correction.dtype != torch.float32 or not 0 <= layer < 3:
        raise ValueError("pinned DSpark routing requires 128 FP32 corrections per draft layer")
    allowed = {e % 128 for e in pinned_ids if e // 128 == layer}
    if len(allowed) != (100, 64, 36)[layer]:
        raise ValueError("pinned DSpark routing requires 100, 64 and 36 distinct experts")
    # The route plan normalizes unmodified selected logits. Never rewrite checkpoint
    # weights or inspect slot readiness: the startup graph owns both loads and reloads.
    denied = torch.tensor([e not in allowed for e in range(128)], device=correction.device)
    bias = persistent_copy(correction.masked_fill(denied, -torch.inf))
    record_numeric_tensor(bias)
    return bias
