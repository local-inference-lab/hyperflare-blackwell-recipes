# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-resolution GQA/index histories and exact partial-page continuations."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage, nvfp4_kv_page_specs, validate_kv_cache_dtype
from ignition.components.state import StateLayout

from .config import PAGE_TOKENS


def page_specs(config, shard, *, kv_cache_dtype="fp8"):
    dtype = validate_kv_cache_dtype(kv_cache_dtype)
    heads = config.text["num_key_value_heads"] // shard.world_size
    for layer in range(config.layers):
        if dtype == "nvfp4":
            yield from nvfp4_kv_page_specs(f"layer{layer}", page_tokens=PAGE_TOKENS,
                                          kv_heads=heads, head_dim=config.text["head_dim"])
        else:
            for kind in ("key", "value"):
                yield f"layer{layer}.{kind}", (PAGE_TOKENS * heads * config.text["head_dim"],)
        if config.sparse(layer):
            yield f"layer{layer}.index", (PAGE_TOKENS * config.text["sparse_attention_config"]["sparse_index_dim"],)


def page_bytes(config, shard, *, kv_cache_dtype="fp8"):
    return sum(shape[0] for _, shape in page_specs(config, shard, kv_cache_dtype=kv_cache_dtype))


def continuation_layout(config, shard, *, kv_cache_dtype="fp8"):
    regions = [(name, shape, torch.uint8) for name, shape in page_specs(config, shard, kv_cache_dtype=kv_cache_dtype)]
    regions.extend((("last_hidden", (config.hidden,), torch.bfloat16), ("consumed_tokens", (1,), torch.int64)))
    if config.target_layers:
        regions.append(("target_hidden", (len(config.target_layers), config.hidden), torch.bfloat16))
    if config.draft is not None:
        from .draft import continuation_specs

        regions.extend(continuation_specs(config, shard))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    config: object
    shard: object
    kv_cache_dtype: str = "fp8"

    @classmethod
    def for_model(cls, config, shard, slots, pages, device, *, kv_cache_dtype="fp8", **kwargs):
        config.validate_shard(shard)
        specs = tuple(page_specs(config, shard, kv_cache_dtype=kv_cache_dtype))
        backing = PagedStateStorage.allocate(
            continuation_layout(config, shard, kv_cache_dtype=kv_cache_dtype), specs, slots, pages, device,
            pinned_pages=(name for name, _ in specs if name.endswith(".index")), **kwargs,
        )
        return cls(backing.backing, backing.layout, backing.memory_capacity, backing.pages,
                   backing.reserved_backing, config, shard, kv_cache_dtype)

    def cache(self, layer, kind):
        value = self.pages[f"layer{layer}.{kind}"]
        if kind == "index":
            dim = self.config.text["sparse_attention_config"]["sparse_index_dim"]
            return value.view(torch.float8_e4m3fn).view(-1, PAGE_TOKENS, dim)
        if self.kv_cache_dtype == "nvfp4":
            raise ValueError("MiniMax NVFP4 attention requires the paired data and scale views")
        heads = self.config.text["num_key_value_heads"] // self.shard.world_size
        return value.view(torch.float8_e4m3fn).view(-1, PAGE_TOKENS, heads, self.config.text["head_dim"])
