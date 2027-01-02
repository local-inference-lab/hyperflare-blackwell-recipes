# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged GQA KV cache storage (FP8 E4M3 or BF16) and continuation layout for Voxtral."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.state import StateLayout

from .config import PAGE_TOKENS, VoxtralConfig


def resolve_kv_dtype(kv_dtype: torch.dtype | str) -> torch.dtype:
    """Resolve a Voxtral KV cache dtype specifier to ``torch.float8_e4m3fn`` or ``torch.bfloat16``."""
    if kv_dtype in (torch.float8_e4m3fn, "fp8", "float8_e4m3fn"):
        return torch.float8_e4m3fn
    if kv_dtype in (torch.bfloat16, "bf16", "bfloat16"):
        return torch.bfloat16
    raise ValueError(f"Voxtral KV cache dtype must be fp8 or bf16, got {kv_dtype!r}")


def page_specs(
    config: VoxtralConfig,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
    *,
    kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
):
    """Yield per-layer paged KV byte plane specifications for one TP shard."""
    resolved = resolve_kv_dtype(kv_dtype)
    local_kv = config.local_kv_heads(shard)
    plane_bytes = PAGE_TOKENS * local_kv * config.head_dim * resolved.itemsize
    for layer in range(config.num_layers):
        for field in ("key", "value"):
            yield f"layer{layer}.{field}", (plane_bytes,)


def page_bytes(
    config: VoxtralConfig,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
    *,
    kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
) -> int:
    """Return total byte footprint of one 128-token KV page across all decoder layers."""
    return sum(shape[0] for _, shape in page_specs(config, shard, kv_dtype=kv_dtype))


def continuation_layout(
    config: VoxtralConfig,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
    *,
    kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
) -> StateLayout:
    """Return the exact continuation state row layout (partial KV pages + last_hidden + consumed_tokens)."""
    regions = [(name, shape, torch.uint8) for name, shape in page_specs(config, shard, kv_dtype=kv_dtype)]
    regions.extend(
        (
            ("last_hidden", (config.hidden,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        )
    )
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    """Device-resident continuation state rows and paged GQA KV planes."""

    kv_dtype: torch.dtype
    local_kv_heads: int

    @classmethod
    def for_model(
        cls,
        config: VoxtralConfig,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
        **kwargs,
    ) -> ContinuationPool:
        resolved = resolve_kv_dtype(kv_dtype)
        layout = continuation_layout(config, shard, kv_dtype=resolved)
        specs = tuple(page_specs(config, shard, kv_dtype=resolved))
        pool = PagedStateStorage.allocate(layout, specs, slots, pages, device, **kwargs)
        return cls(
            pool.backing,
            pool.layout,
            pool.memory_capacity,
            pool.pages,
            pool.reserved_backing,
            resolved,
            config.local_kv_heads(shard),
        )

    def partial_pages(self):
        return tuple(self.pages.items())

    def attention(
        self,
        layer: int,
        config: VoxtralConfig,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        local_kv = config.local_kv_heads(shard)
        if local_kv != self.local_kv_heads:
            raise ValueError(
                f"Voxtral attention local_kv_heads ({local_kv}) differs from pool ({self.local_kv_heads})"
            )
        shape = (-1, PAGE_TOKENS, local_kv, config.head_dim)
        prefix = f"layer{layer}"
        return (
            self.pages[f"{prefix}.key"].view(self.kv_dtype).view(shape),
            self.pages[f"{prefix}.value"].view(self.kv_dtype).view(shape),
        )
