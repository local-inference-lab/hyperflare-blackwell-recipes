# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-resident 10-layer paged NoPE GQA KV pool & continuation layout for Nemotron-3.5-Parse."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import HEAD_DIM, KV_HEADS, NUM_LAYERS, PAGE_TOKENS


def page_specs(config):
    """Per-layer K/V page sizes in bytes across all 10 decoder layers."""
    size = PAGE_TOKENS * KV_HEADS * HEAD_DIM * config.kv_element_bytes
    for index in range(NUM_LAYERS):
        for field in ("key", "value"):
            yield f"layer{index}.{field}", (size,)


def page_bytes(config) -> int:
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(config) -> StateLayout:
    """Continuation row layout: 10 partial KV pages + final normed last_hidden + consumed_tokens.

    Note: Nemotron's 1-step MTP head is completely stateless (depends ONLY on `last_hidden`
    and `pending_token`), so zero extra `draft.*` state bytes are needed!
    """
    regions = [(name, shape, torch.uint8) for name, shape in page_specs(config)]
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    return StateLayout.from_specs(regions)


class ContinuationPool(PagedStateStorage):
    @classmethod
    def for_model(
        cls,
        config,
        slots: int,
        pages: int,
        device: torch.device,
        **kwargs,
    ) -> ContinuationPool:
        return cls.allocate(
            continuation_layout(config),
            page_specs(config),
            slots,
            pages,
            device,
            **kwargs,
        )

    def attention(self, layer: int, config) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (-1, PAGE_TOKENS, KV_HEADS, HEAD_DIM)
        dtype = config.kv_torch_dtype
        prefix = f"layer{layer}"
        return (
            self.pages[f"{prefix}.key"].view(dtype).view(shape),
            self.pages[f"{prefix}.value"].view(dtype).view(shape),
        )
