# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged GQA KV cache storage (FP8 E4M3 or BF16) and partial-page continuation pool for MiniCPM5-MoE."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import ModelConfig, PAGE_TOKENS, validate_kv_cache_dtype


def page_specs(config: ModelConfig):
    nbytes = PAGE_TOKENS * config.num_kv_heads * config.head_dim * config.kv_element_bytes
    for layer in range(config.num_layers):
        for kind in ("key", "value"):
            yield f"layer{layer}.{kind}", (nbytes,)


def page_bytes(config: ModelConfig) -> int:
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(config: ModelConfig) -> StateLayout:
    regions = [(name, shape, torch.uint8) for name, shape in page_specs(config)]
    regions.extend(
        (
            ("last_hidden", (config.hidden,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        )
    )
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    kv_cache_dtype: str
    kv_heads: int

    @property
    def kv_dtype(self) -> torch.dtype:
        return torch.float8_e4m3fn if self.kv_cache_dtype == "fp8" else torch.bfloat16

    @classmethod
    def for_model(cls, config: ModelConfig, slots: int, pages: int, device, **kwargs) -> ContinuationPool:
        validate_kv_cache_dtype(config.kv_cache_dtype)
        pool = PagedStateStorage.allocate(
            continuation_layout(config),
            page_specs(config),
            slots,
            pages,
            device,
            **kwargs,
        )
        return cls(
            pool.backing,
            pool.layout,
            pool.memory_capacity,
            pool.pages,
            pool.reserved_backing,
            config.kv_cache_dtype,
            config.num_kv_heads,
        )

    def partial_pages(self):
        return tuple(self.pages.items())

    def attention(self, layer: int, config: ModelConfig) -> tuple[torch.Tensor, torch.Tensor]:
        if validate_kv_cache_dtype(config.kv_cache_dtype) != self.kv_cache_dtype:
            raise ValueError("MiniCPM5-MoE attention precision differs from the allocated KV pool")
        if config.num_kv_heads != self.kv_heads:
            raise ValueError("MiniCPM5-MoE attention head count differs from the allocated KV pool")
        shape = (-1, PAGE_TOKENS, config.num_kv_heads, config.head_dim)
        prefix = f"layer{layer}"
        dtype = self.kv_dtype
        return (
            self.pages[f"{prefix}.key"].view(dtype).view(shape),
            self.pages[f"{prefix}.value"].view(dtype).view(shape),
        )
