# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged 18-layer GQA KV cache (2 KVH x 128D, BF16 or FP8) + optional 2L DFlash2 rings + 3D MRoPE offset."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.paged_batch import ROTARY_OFFSET
from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import HEAD_DIM, KV_HEADS, PAGE_TOKENS


def page_specs(config):
    nbytes = PAGE_TOKENS * KV_HEADS * HEAD_DIM * config.kv_element_bytes
    for layer in range(config.layers):
        for kind in ("key", "value"):
            yield f"layer{layer}.{kind}", (nbytes,)


def page_bytes(config) -> int:
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(config, *, mtp: bool = False, rotary_offset: bool = True) -> StateLayout:
    regions = [(name, shape, torch.uint8) for name, shape in page_specs(config)]
    if mtp:
        from hyperflare_recipes.components.dflash2_geometry import draft_context_specs
        from hyperflare_recipes.components.parallel import TensorParallelShard

        if config.draft is None:
            raise ValueError("continuation_layout(mtp=True) requires config.draft to be populated")
        regions.extend(draft_context_specs(config.draft, TensorParallelShard(0, 1)))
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
        mtp: bool = False,
        rotary_offset: bool = True,
        **kwargs,
    ) -> ContinuationPool:
        return cls.allocate(
            continuation_layout(config, mtp=mtp, rotary_offset=rotary_offset),
            page_specs(config),
            slots,
            pages,
            device,
            **kwargs,
        )

    def partial_pages(self):
        return tuple(self.pages.items())

    def attention(self, layer: int, config) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (-1, PAGE_TOKENS, KV_HEADS, HEAD_DIM)
        prefix = f"layer{layer}"
        dtype = config.kv_torch_dtype
        return (
            self.pages[f"{prefix}.key"].view(dtype).view(shape),
            self.pages[f"{prefix}.value"].view(dtype).view(shape),
        )
