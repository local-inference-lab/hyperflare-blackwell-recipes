# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-resident continuation state and paged KV storage for Gemma 4."""

from dataclasses import dataclass, replace

import torch

from hyperflare_recipes.components.paged_state import (
    PagedStateStorage,
    nvfp4_kv_page_specs,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.state import StateLayout

from .config import PAGE_TOKENS

_KV_NAME_TO_DTYPE = {
    "fp8": torch.float8_e4m3fn,
    "nvfp4": torch.float8_e4m3fn,  # Sliding rings stay FP8; only global pages are packed.
    "bf16": torch.bfloat16,
}


def resolve_kv_dtype(kv_dtype: torch.dtype | str = torch.float8_e4m3fn) -> torch.dtype:
    """Resolve a canonical lowercase Gemma 4 KV dtype name or torch.dtype."""
    if isinstance(kv_dtype, str):
        mapped = _KV_NAME_TO_DTYPE.get(kv_dtype)
        if mapped is not None:
            return mapped
    elif kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
        return kv_dtype
    raise ValueError(f"Gemma 4 unsupported kv_cache_dtype: {kv_dtype!r}; expected fp8, bf16 or nvfp4")


def _is_nvfp4(config, kv_dtype: torch.dtype | str) -> bool:
    return config.kv_cache_dtype == "nvfp4" or kv_dtype == "nvfp4"


def page_specs(
    config,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
    *,
    kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
):
    dtype = resolve_kv_dtype(kv_dtype)
    elem_bytes = dtype.itemsize
    use_nvfp4 = _is_nvfp4(config, kv_dtype)
    for index in range(config.first_kv_shared_layer):
        if config.is_sliding(index):
            continue
        kv_heads = config.local_kv_heads(index, shard)
        dim = config.layer_head_dim(index)
        if use_nvfp4:
            yield from nvfp4_kv_page_specs(
                f"layer{index}", page_tokens=PAGE_TOKENS, kv_heads=kv_heads, head_dim=dim
            )
            continue
        key_size = PAGE_TOKENS * kv_heads * dim * elem_bytes
        half_value_size = PAGE_TOKENS * kv_heads * (dim // 2) * elem_bytes
        yield f"layer{index}.key", (key_size,)
        yield f"layer{index}.value_lo", (half_value_size,)
        yield f"layer{index}.value_hi", (half_value_size,)


def page_bytes(
    config,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
    *,
    kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
):
    return sum(shape[0] for _, shape in page_specs(config, shard, kv_dtype=kv_dtype))


def continuation_layout(
    config,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
    *,
    kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
):
    dtype = resolve_kv_dtype(kv_dtype)
    regions = []
    for index in range(config.first_kv_shared_layer):
        if config.is_sliding(index):
            kv_heads = config.local_kv_heads(index, shard)
            dim = config.layer_head_dim(index)
            for field in ("key", "value"):
                regions.append(
                    (f"layer{index}.{field}", (config.sliding_window, kv_heads, dim), dtype)
                )
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config, shard, kv_dtype=kv_dtype))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    kv_dtype: torch.dtype = torch.float8_e4m3fn
    kv_cache_dtype: str = "fp8"

    @classmethod
    def for_model(
        cls,
        config,
        slots,
        pages,
        device,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
        **kwargs,
    ):
        dtype = resolve_kv_dtype(kv_dtype)
        cache_dtype = "nvfp4" if _is_nvfp4(config, kv_dtype) else config.kv_cache_dtype
        return replace(
            cls.allocate(
                continuation_layout(config, shard, kv_dtype=kv_dtype),
                page_specs(config, shard, kv_dtype=kv_dtype),
                slots,
                pages,
                device,
                **kwargs,
            ),
            kv_dtype=dtype,
            kv_cache_dtype=cache_dtype,
        )

    def has_packed_kv(self, layer, config):
        return f"layer{config.kv_source_layer(layer)}.key_scales" in self.pages

    def attention(self, layer, config, shard: TensorParallelShard = TensorParallelShard(0, 1)):
        donor = config.kv_source_layer(layer)
        if config.is_sliding(layer):
            return (
                self.reserved_region(f"layer{donor}.key"),
                self.reserved_region(f"layer{donor}.value"),
            )
        kv_dtype = self.kv_dtype
        kv_heads = config.local_kv_heads(layer, shard)
        dim = config.layer_head_dim(layer)
        if self.has_packed_kv(layer, config):
            return self.nvfp4_kv_views(
                f"layer{donor}", page_tokens=PAGE_TOKENS, kv_heads=kv_heads, head_dim=dim
            )
        key_shape = (-1, PAGE_TOKENS, kv_heads, dim)
        value_shape = (-1, PAGE_TOKENS, kv_heads, dim // 2)
        return (
            self.pages[f"layer{donor}.key"].view(kv_dtype).view(key_shape),
            self.pages[f"layer{donor}.value_lo"].view(kv_dtype).view(value_shape),
            self.pages[f"layer{donor}.value_hi"].view(kv_dtype).view(value_shape),
        )
