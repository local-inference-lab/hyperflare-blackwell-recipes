# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-resident Gated DeltaNet continuation state and FP8/BF16 paged full-attention KV."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.gated_delta import GDNState
from hyperflare_recipes.components.paged_batch import ROTARY_OFFSET
from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import ModelConfig, PAGE_TOKENS, kv_itemsize, validate_kv_cache_dtype

_KV_NAME_TO_DTYPE = {
    "fp8": torch.float8_e4m3fn,
    "bf16": torch.bfloat16,
}


def resolve_kv_dtype(kv_cache_dtype: str | torch.dtype = "fp8") -> torch.dtype:
    """Resolve a MiniCPM-o KV cache precision name or ``torch.dtype``."""
    if isinstance(kv_cache_dtype, str):
        validate_kv_cache_dtype(kv_cache_dtype)
        return _KV_NAME_TO_DTYPE[kv_cache_dtype]
    if kv_cache_dtype in (torch.float8_e4m3fn, torch.bfloat16):
        return kv_cache_dtype
    raise ValueError(f"MiniCPM-o KV cache dtype must be fp8 or bf16, got {kv_cache_dtype!r}")


def page_specs(config: ModelConfig):
    """Yield byte-plane specs for each full-attention layer's paged key and value cache."""
    itemsize = kv_itemsize(config.kv_cache_dtype)
    heads = config.text["num_key_value_heads"]
    dim = config.text["head_dim"]
    plane_bytes = PAGE_TOKENS * heads * dim * itemsize
    for index, kind in enumerate(config.layers):
        if kind != "full_attention":
            continue
        for field in ("key", "value"):
            yield f"layer{index}.{field}", (plane_bytes,)


def page_bytes(config: ModelConfig) -> int:
    """Total physical bytes across one 128-token KV page."""
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(config: ModelConfig, *, rotary_offset: bool = False) -> StateLayout:
    """Build the 256-byte-aligned continuation state layout for MiniCPM-o 5.5."""
    if type(rotary_offset) is not bool:
        raise TypeError("rotary_offset must be a boolean")
    regions: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    for index, kind in enumerate(config.layers):
        if kind == "linear_attention":
            regions.extend(
                (
                    (f"layer{index}.convolution", (config.gdn_conv_dim, 3), torch.bfloat16),
                    (f"layer{index}.recurrent", (config.gdn_value_heads, 128, 128), torch.float32),
                )
            )
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config))
    regions.extend(
        (
            ("last_hidden", (config.hidden,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        )
    )
    if rotary_offset:
        regions.append((ROTARY_OFFSET, (1,), torch.int64))
    return StateLayout.from_specs(regions, rotary_region=ROTARY_OFFSET if rotary_offset else None)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    kv_cache_dtype: str
    kv_heads: int

    @property
    def kv_dtype(self) -> torch.dtype:
        return resolve_kv_dtype(self.kv_cache_dtype)

    @classmethod
    def for_model(
        cls,
        config: ModelConfig,
        slots: int,
        pages: int,
        device,
        *,
        rotary_offset: bool = False,
        **kwargs,
    ) -> ContinuationPool:
        validate_kv_cache_dtype(config.kv_cache_dtype)
        layout = continuation_layout(config, rotary_offset=rotary_offset)
        pool = PagedStateStorage.allocate(
            layout,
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
            config.text["num_key_value_heads"],
        )

    def partial_pages(self):
        return tuple(self.pages.items())

    def recurrent(self, layer: int) -> GDNState:
        return GDNState(
            self.reserved_region(f"layer{layer}.convolution"),
            self.reserved_region(f"layer{layer}.recurrent"),
        )

    def attention(self, layer: int, config: ModelConfig) -> tuple[torch.Tensor, torch.Tensor]:
        if validate_kv_cache_dtype(config.kv_cache_dtype) != self.kv_cache_dtype:
            raise ValueError("MiniCPM-o attention precision differs from the allocated KV pool")
        heads = config.text["num_key_value_heads"]
        dim = config.text["head_dim"]
        if heads != self.kv_heads:
            raise ValueError("MiniCPM-o attention head count differs from the allocated KV pool")
        prefix = f"layer{layer}"
        dtype = self.kv_dtype
        return tuple(
            self.pages[f"{prefix}.{field}"].view(dtype).view(-1, PAGE_TOKENS, heads, dim)
            for field in ("key", "value")
        )  # type: ignore[return-value]
