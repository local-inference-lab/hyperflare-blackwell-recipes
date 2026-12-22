# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FP8 or NVFP4 paged global KV histories and FP8 circular sliding-window continuations for Ergo."""

from dataclasses import dataclass
import math

import torch

from hyperflare_recipes.components.paged_state import (
    PagedStateStorage,
    nvfp4_kv_page_specs,
    validate_kv_cache_dtype,
)
from ignition.components.state import StateLayout

PAGE_TOKENS = 128
KV_DTYPE = torch.float8_e4m3fn
DRAFT_KV_DTYPE = torch.float8_e4m3fn


def page_specs(config, shard, *, kv_cache_dtype: str = "fp8"):
    """Yield physical KV page region specs for global full-attention layers and optional DSpark draft layers."""
    kv_cache_dtype = validate_kv_cache_dtype(kv_cache_dtype)
    for layer in range(config.layers):
        geometry = config.attention(layer)
        if geometry.window < 0:
            _, heads = geometry.local(shard)
            if kv_cache_dtype == "nvfp4":
                if geometry.key_dim != geometry.value_dim:
                    raise ValueError("nvfp4_4o6k paged KV requires equal key and value head dimensions")
                yield from nvfp4_kv_page_specs(
                    f"layer{layer}",
                    page_tokens=PAGE_TOKENS,
                    kv_heads=heads,
                    head_dim=geometry.key_dim,
                )
            else:
                for kind, dim in (("key", geometry.key_dim), ("value", geometry.value_dim)):
                    yield f"layer{layer}.{kind}", (PAGE_TOKENS * heads * dim * KV_DTYPE.itemsize,)
    draft = config.draft
    if draft is not None:
        _, heads = draft.local_heads(shard)
        for layer in range(draft.layers):
            for kind in ("key", "value"):
                yield f"draft{layer}.{kind}", (PAGE_TOKENS * heads * draft.head_dim * DRAFT_KV_DTYPE.itemsize,)


def page_bytes(config, shard, *, kv_cache_dtype: str = "fp8"):
    return sum(shape[0] for _, shape in page_specs(config, shard, kv_cache_dtype=kv_cache_dtype))


def continuation_layout(config, shard, *, kv_cache_dtype: str = "fp8"):
    """Describe per-request circular sliding-window KV rings, partial global pages, and continuation state."""
    kv_cache_dtype = validate_kv_cache_dtype(kv_cache_dtype)
    regions = []
    for layer in range(config.layers):
        geometry = config.attention(layer)
        if geometry.window > 0:
            _, heads = geometry.local(shard)
            for kind, dim in (("key", geometry.key_dim), ("value", geometry.value_dim)):
                regions.append((f"layer{layer}.{kind}", (geometry.window, heads, dim), KV_DTYPE))
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config, shard, kv_cache_dtype=kv_cache_dtype))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    layout = StateLayout.from_specs(regions)
    # Align continuation rows to physical KV page size so decode attention can view rings as pages directly.
    page_alignments = [
        PAGE_TOKENS * geometry.local(shard)[1] * geometry.key_dim * KV_DTYPE.itemsize
        for layer in range(config.layers)
        if (geometry := config.attention(layer)).window > 0
    ]
    alignment = math.lcm(256, *page_alignments)
    return StateLayout(layout.regions, (layout.row_bytes + alignment - 1) // alignment * alignment)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    config: object
    shard: object
    kv_cache_dtype: str = "fp8"

    @classmethod
    def allocate(
        cls,
        config,
        shard,
        slots,
        pages,
        device,
        *,
        storage=None,
        maximum_pages=None,
        maximum_rows=None,
        backed_slots=None,
        kv_cache_dtype: str = "fp8",
    ):
        kv_cache_dtype = validate_kv_cache_dtype(kv_cache_dtype)
        layout = continuation_layout(config, shard, kv_cache_dtype=kv_cache_dtype)
        backing = PagedStateStorage.allocate(
            layout,
            page_specs(config, shard, kv_cache_dtype=kv_cache_dtype),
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
            kv_cache_dtype,
        )

    def _nvfp4_views(self, layer, geometry):
        if geometry.key_dim != geometry.value_dim:
            raise ValueError("nvfp4_4o6k paged KV requires equal key and value head dimensions")
        _, heads = geometry.local(self.shard)
        return self.nvfp4_kv_views(
            f"layer{layer}", page_tokens=PAGE_TOKENS, kv_heads=heads, head_dim=geometry.key_dim
        )

    def cache(self, layer, kind):
        geometry = self.config.attention(layer)
        name = f"layer{layer}.{kind}"
        if geometry.window > 0:
            return self.reserved_region(name)
        if self.kv_cache_dtype == "nvfp4":
            k_cache, _, v_cache, _ = self._nvfp4_views(layer, geometry)
            if kind == "key":
                return k_cache
            if kind == "value":
                return v_cache
            raise ValueError(f"unsupported KV plane kind: {kind!r}")
        _, heads = geometry.local(self.shard)
        dim = geometry.key_dim if kind == "key" else geometry.value_dim
        return self.pages[name].view(KV_DTYPE).view(-1, PAGE_TOKENS, heads, dim)

    def cache_scales(self, layer, kind):
        geometry = self.config.attention(layer)
        if geometry.window > 0 or self.kv_cache_dtype != "nvfp4":
            return None
        _, k_scales, _, v_scales = self._nvfp4_views(layer, geometry)
        if kind == "key":
            return k_scales
        if kind == "value":
            return v_scales
        raise ValueError(f"unsupported KV plane kind: {kind!r}")

    def draft_cache(self, layer, kind):
        draft = self.config.draft
        if draft is None:
            raise ValueError("Ergo ContinuationPool has no allocated DSpark draft KV pages")
        _, heads = draft.local_heads(self.shard)
        return self.pages[f"draft{layer}.{kind}"].view(DRAFT_KV_DTYPE).view(-1, PAGE_TOKENS, heads, draft.head_dim)

    def window_page_stride(self, layer):
        geometry = self.config.attention(layer)
        _, heads = geometry.local(self.shard)
        record = PAGE_TOKENS * heads * geometry.key_dim * KV_DTYPE.itemsize
        if self.layout.row_bytes % record:
            raise ValueError("circular continuation rows must align to physical KV pages")
        return self.layout.row_bytes // record

    def window_pages(self, layer, kind):
        """Expose circular sliding-window rings as 128-token pages with continuation row stride intact."""
        geometry = self.config.attention(layer)
        _, heads = geometry.local(self.shard)
        dim = geometry.key_dim if kind == "key" else geometry.value_dim
        region = self.layout.region(f"layer{layer}.{kind}")
        row_pages = self.window_page_stride(layer)
        pages = (self.reserved_backing.shape[0] - 1) * row_pages + geometry.window // PAGE_TOKENS
        return self.reserved_backing.view(KV_DTYPE).as_strided(
            (pages, PAGE_TOKENS, heads, dim),
            (PAGE_TOKENS * heads * dim, heads * dim, dim, 1),
            storage_offset=region.offset // KV_DTYPE.itemsize,
        )
