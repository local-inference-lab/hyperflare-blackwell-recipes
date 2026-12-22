# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged GQA KV cache storage (BF16 or FP8 E4M3) and exact partial-page continuations."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import PAGE_TOKENS


def page_specs(config):
    nbytes = PAGE_TOKENS * config.num_kv_heads * config.head_dim * config.kv_element_bytes
    for layer in range(config.layers):
        for kind in ("key", "value"):
            yield f"layer{layer}.{kind}", (nbytes,)


def page_bytes(config) -> int:
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(config) -> StateLayout:
    regions = [(name, shape, torch.uint8) for name, shape in page_specs(config)]
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    return StateLayout.from_specs(regions)


class ContinuationPool(PagedStateStorage):
    @classmethod
    def for_model(cls, config, slots: int, pages: int, device: torch.device, **kwargs) -> ContinuationPool:
        return cls.allocate(
            continuation_layout(config),
            page_specs(config),
            slots,
            pages,
            device,
            **kwargs,
        )

    def partial_pages(self):
        return tuple(self.pages.items())

    def attention(self, layer: int, config) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (-1, PAGE_TOKENS, config.num_kv_heads, config.head_dim)
        prefix = f"layer{layer}"
        dtype = config.kv_torch_dtype
        return (
            self.pages[f"{prefix}.key"].view(dtype).view(shape),
            self.pages[f"{prefix}.value"].view(dtype).view(shape),
        )
