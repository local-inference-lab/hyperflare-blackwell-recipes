# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gated DeltaNet continuations and paged FP8/NVFP4 key/value histories for FishOmni."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.gated_delta import GDNState
from hyperflare_recipes.components.paged_state import (
    PagedStateStorage,
    nvfp4_kv_page_specs,
    validate_kv_cache_dtype,
)
from ignition.components.state import StateLayout

from .config import FishOmniConfig, PAGE_TOKENS


def page_specs(config: FishOmniConfig, shard=None, *, kv_cache_dtype: str = "fp8"):
    kv_cache_dtype = validate_kv_cache_dtype(kv_cache_dtype)
    kv_heads, head_dim = config.local_kv_heads(shard), config.head_dim
    width = kv_heads * head_dim
    for index, kind in enumerate(config.layers):
        if kind == "full_attention":
            if kv_cache_dtype == "nvfp4":
                yield from nvfp4_kv_page_specs(
                    f"layer{index}", page_tokens=PAGE_TOKENS, kv_heads=kv_heads, head_dim=head_dim
                )
            else:
                for field in ("key", "value"):
                    yield f"layer{index}.{field}", (PAGE_TOKENS * width,)


def page_bytes(config: FishOmniConfig, shard=None, *, kv_cache_dtype: str = "fp8") -> int:
    return sum(shape[0] for _, shape in page_specs(config, shard, kv_cache_dtype=kv_cache_dtype))


def continuation_layout(config: FishOmniConfig, shard=None, *, kv_cache_dtype: str = "fp8", speculative_tokens: int = 0):
    c = config.text
    regions = []
    v_heads = config.local_gdn_v_heads(shard)
    k_dim = int(c["linear_key_head_dim"])
    v_dim = int(c["linear_value_head_dim"])
    conv_width = config.local_gdn_conv_dim(shard)
    conv_cols = int(c["linear_conv_kernel_dim"]) - 1 + speculative_tokens
    for index, kind in enumerate(config.layers):
        if kind == "linear_attention":
            regions.append((f"layer{index}.convolution", (conv_width, conv_cols), torch.bfloat16))
            regions.append((f"layer{index}.recurrent", (v_heads, k_dim, v_dim), torch.float32))
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config, shard, kv_cache_dtype=kv_cache_dtype))
    regions.append(("last_hidden", (config.hidden,), torch.bfloat16))
    regions.append(("consumed_tokens", (1,), torch.int64))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    kv_cache_dtype: str = "fp8"

    @classmethod
    def for_model(cls, config: FishOmniConfig, slots: int, pages: int, device, *, shard=None,
                  kv_cache_dtype: str = "fp8", speculative_tokens: int = 0, **kwargs):
        kv_cache_dtype = validate_kv_cache_dtype(kv_cache_dtype)
        backing = PagedStateStorage.allocate(
            continuation_layout(config, shard, kv_cache_dtype=kv_cache_dtype, speculative_tokens=speculative_tokens),
            page_specs(config, shard, kv_cache_dtype=kv_cache_dtype),
            slots, pages, device, **kwargs,
        )
        return cls(
            backing.backing, backing.layout, backing.memory_capacity,
            backing.pages, backing.reserved_backing, kv_cache_dtype,
        )

    def gdn(self, layer: int) -> GDNState:
        return GDNState(
            self.reserved_region(f"layer{layer}.convolution"),
            self.reserved_region(f"layer{layer}.recurrent"),
        )

    def attention(self, layer: int, config: FishOmniConfig, shard=None):
        kv_heads, head_dim = config.local_kv_heads(shard), config.head_dim
        if self.kv_cache_dtype == "nvfp4":
            k_cache, _, v_cache, _ = self.nvfp4_kv_views(
                f"layer{layer}", page_tokens=PAGE_TOKENS, kv_heads=kv_heads, head_dim=head_dim
            )
            return k_cache, v_cache
        return tuple(
            self.pages[f"layer{layer}.{field}"].view(torch.float8_e4m3fn).view(-1, PAGE_TOKENS, kv_heads, head_dim)
            for field in ("key", "value")
        )

    def attention_scales(self, layer: int, config: FishOmniConfig, shard=None):
        if self.kv_cache_dtype != "nvfp4":
            return None, None
        _, k_scales, _, v_scales = self.nvfp4_kv_views(
            f"layer{layer}", page_tokens=PAGE_TOKENS,
            kv_heads=config.local_kv_heads(shard), head_dim=config.head_dim,
        )
        return k_scales, v_scales

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.reserved_region("last_hidden")
