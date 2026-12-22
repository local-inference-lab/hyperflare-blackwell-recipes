# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FP8 and BF16 paged global histories and bounded circular SWA-2048 continuation rows for Muse-Glimmer."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import PAGE_TOKENS

_KV_NAME_TO_DTYPE = {
    "fp8": torch.float8_e4m3fn,
    "bf16": torch.bfloat16,
}


def resolve_kv_dtype(kv_dtype: torch.dtype | str = torch.float8_e4m3fn) -> torch.dtype:
    """Resolve a Muse-Glimmer KV cache dtype name or torch.dtype (fp8 or bf16)."""
    if isinstance(kv_dtype, str):
        mapped = _KV_NAME_TO_DTYPE.get(kv_dtype.strip().lower())
        if mapped is not None:
            return mapped
    elif kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
        return kv_dtype
    raise ValueError(f"Muse-Glimmer KV cache dtype must be fp8 or bf16, got {kv_dtype!r}")


def page_specs(config, shard, *, kv_dtype: torch.dtype | str = torch.float8_e4m3fn):
    dtype = resolve_kv_dtype(kv_dtype)
    for layer in range(config.layers):
        geometry = config.attention(layer)
        if geometry.window < 0:
            _, heads = geometry.local(shard)
            for kind, dim in (("key", geometry.key_dim), ("value", geometry.value_dim)):
                yield f"layer{layer}.{kind}", (PAGE_TOKENS * heads * dim * dtype.itemsize,)


def page_bytes(config, shard, *, kv_dtype: torch.dtype | str = torch.float8_e4m3fn) -> int:
    return sum(shape[0] for _, shape in page_specs(config, shard, kv_dtype=kv_dtype))


def continuation_layout(
    config,
    shard,
    *,
    kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
    dflash: bool = True,
) -> StateLayout:
    dtype = resolve_kv_dtype(kv_dtype)
    regions = []
    for layer in range(config.layers):
        geometry = config.attention(layer)
        if geometry.window > 0:
            _, heads = geometry.local(shard)
            for kind, dim in (("key", geometry.key_dim), ("value", geometry.value_dim)):
                regions.append((f"layer{layer}.{kind}", (geometry.window, heads, dim), dtype))
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config, shard, kv_dtype=dtype))
    draft = getattr(config, "draft", None)
    if dflash and draft is not None:
        a = draft.attention
        _, heads = a.local(shard)
        for layer in range(draft.layers):
            for kind, dim in (("key", a.key_dim), ("value", a.value_dim)):
                regions.append((f"draft{layer}.{kind}", (a.window, heads, dim), torch.float8_e4m3fn))
    regions.extend(
        (
            ("last_hidden", (config.text["hidden_size"],), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        )
    )
    layout = StateLayout.from_specs(regions)
    # TMA stages divide the stride between circular histories in adjacent rows.
    alignment = math.lcm(
        256,
        *(
            math.prod(shape) * region_dtype.itemsize
            for name, shape, region_dtype in regions
            if name.startswith("layer") and region_dtype == dtype
        ),
    )
    return StateLayout(layout.regions, (layout.row_bytes + alignment - 1) // alignment * alignment)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    config: object
    shard: object
    kv_dtype_name: str = "fp8"

    @property
    def kv_dtype(self) -> torch.dtype:
        return resolve_kv_dtype(self.kv_dtype_name)

    @classmethod
    def allocate(
        cls,
        config,
        shard,
        slots: int,
        pages: int,
        device,
        *,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
        kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
        dflash: bool = True,
    ) -> ContinuationPool:
        dtype = resolve_kv_dtype(kv_dtype)
        layout = continuation_layout(config, shard, kv_dtype=dtype, dflash=dflash)
        backing = PagedStateStorage.allocate(
            layout,
            page_specs(config, shard, kv_dtype=dtype),
            slots,
            pages,
            device,
            storage=storage,
            maximum_pages=maximum_pages,
            maximum_rows=maximum_rows,
            backed_slots=backed_slots,
        )
        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            backing.pages,
            backing.reserved_backing,
            config,
            shard,
            "fp8" if dtype == torch.float8_e4m3fn else "bf16",
        )

    def cache(self, layer: int, kind: str) -> torch.Tensor:
        geometry = self.config.attention(layer)
        name = f"layer{layer}.{kind}"
        if geometry.window > 0:
            return self.reserved_region(name)
        _, heads = geometry.local(self.shard)
        dim = geometry.key_dim if kind == "key" else geometry.value_dim
        return self.pages[name].view(self.kv_dtype).view(-1, PAGE_TOKENS, heads, dim)

    def window_page_stride(self, layer: int) -> int:
        geometry = self.config.attention(layer)
        _, heads = geometry.local(self.shard)
        record = PAGE_TOKENS * heads * geometry.key_dim * self.kv_dtype.itemsize
        if self.layout.row_bytes % record:
            raise ValueError("circular continuation rows must align to physical KV pages")
        return self.layout.row_bytes // record

    def window_pages(self, layer: int, kind: str) -> torch.Tensor:
        """Expose circular regions as pages with the continuation row stride intact."""
        geometry = self.config.attention(layer)
        _, heads = geometry.local(self.shard)
        dim = geometry.key_dim if kind == "key" else geometry.value_dim
        region = self.layout.region(f"layer{layer}.{kind}")
        row_pages = self.window_page_stride(layer)
        pages = (self.reserved_backing.shape[0] - 1) * row_pages + geometry.window // PAGE_TOKENS
        return self.reserved_backing.view(self.kv_dtype).as_strided(
            (pages, PAGE_TOKENS, heads, dim),
            (PAGE_TOKENS * heads * dim, heads * dim, dim, 1),
            storage_offset=region.offset // self.kv_dtype.itemsize,
        )
