# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-resident GatedDeltaNet (16H FP32 state + 6144ch BF16 conv) and paged 2-KVH attention pool."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.gated_delta import GDNState
from hyperflare_recipes.components.paged_batch import ROTARY_OFFSET
from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import (
    GDN_CONV_DIM,
    GDN_HEAD_DIM,
    GDN_V_HEADS,
    HEAD_DIM,
    KV_HEADS,
    PAGE_TOKENS,
)


def page_specs(config):
    """Per full-attention layer K/V page sizes in bytes (6 full-attention layers)."""
    size = PAGE_TOKENS * KV_HEADS * HEAD_DIM * config.kv_element_bytes
    for index, kind in enumerate(config.layers):
        if kind == "full_attention":
            for field in ("key", "value"):
                yield f"layer{index}.{field}", (size,)


def page_bytes(config) -> int:
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(config, *, rotary_offset: bool = True) -> StateLayout:
    """Continuation row layout: 18 GDN conv/FP32 states + 6 partial KV pages + last_hidden + rotary_offset."""
    regions = []
    for index, kind in enumerate(config.layers):
        if kind == "linear_attention":
            regions.extend((
                (f"layer{index}.convolution", (GDN_CONV_DIM, 3), torch.bfloat16),
                (f"layer{index}.recurrent", (GDN_V_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM), torch.float32),
            ))
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    if rotary_offset:
        regions.append((ROTARY_OFFSET, (1,), torch.int64))
    return StateLayout.from_specs(regions, rotary_region=ROTARY_OFFSET if rotary_offset else None)


class ContinuationPool(PagedStateStorage):
    @classmethod
    def for_model(
        cls,
        config,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        rotary_offset: bool = True,
        **kwargs,
    ) -> ContinuationPool:
        return cls.allocate(
            continuation_layout(config, rotary_offset=rotary_offset),
            page_specs(config),
            slots,
            pages,
            device,
            **kwargs,
        )

    def partial_pages(self):
        return tuple(self.pages.items())

    def recurrent(self, layer: int) -> GDNState:
        return GDNState(
            self.reserved_region(f"layer{layer}.convolution"),
            self.reserved_region(f"layer{layer}.recurrent"),
        )

    def attention(self, layer: int, config) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (-1, PAGE_TOKENS, KV_HEADS, HEAD_DIM)
        dtype = config.kv_torch_dtype
        prefix = f"layer{layer}"
        return (
            self.pages[f"{prefix}.key"].view(dtype).view(shape),
            self.pages[f"{prefix}.value"].view(dtype).view(shape),
        )
