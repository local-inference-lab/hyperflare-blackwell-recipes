# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 continuation pool and paged native FP8 D576 MLA / IndexShare caches for GLM-5.4.

Memory layout (no FP4 KV cache):
  - 78 paged full-context MLA latent caches ``layer{i}.kv`` (64 tokens x 576 B = 36,864 B/page)
  - 21 pinned full-indexer planar caches ``layer{i}.index`` (64 tokens x 132 B = 8,448 B/page)
  - 28 per-request Cycle-1 sliding-window rings ``layer{i}.c1_ring`` in ``state_pool``
    (256 tokens x 576 B FP8 E4M3FN = 144 KiB per looped layer per request slot)
  - Optional MTP Layer-78 ``draft.kv`` (36,864 B/page) and pinned ``draft.index`` (8,448 B/page)
"""

from __future__ import annotations

from dataclasses import dataclass

import math
import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import (
    CYCLE1_RING_TOKENS,
    Glm54Config,
    INDEX_RECORD_BYTES,
    KV_ROW_BYTES,
    PAGE_TOKENS,
)


def page_specs(config: Glm54Config, *, mtp: bool = False):
    """Yield ``(plane_name, (page_bytes,))`` uint8 planes per 64-token logical KV page."""
    kv_page_bytes = PAGE_TOKENS * KV_ROW_BYTES  # 64 * 576 = 36,864 B
    idx_page_bytes = PAGE_TOKENS * INDEX_RECORD_BYTES  # 64 * 132 = 8,448 B
    for idx in range(config.num_hidden_layers):
        yield f"layer{idx}.kv", (kv_page_bytes,)
        if config.is_full_indexer(idx):
            yield f"layer{idx}.index", (idx_page_bytes,)
    if mtp:
        yield "draft.kv", (kv_page_bytes,)
        yield "draft.index", (idx_page_bytes,)


def page_bytes(config: Glm54Config, *, mtp: bool = False) -> int:
    return sum(shape[0] for _, shape in page_specs(config, mtp=mtp))


def pinned_index_page_bytes(config: Glm54Config, *, mtp: bool = False) -> int:
    idx_page_bytes = PAGE_TOKENS * INDEX_RECORD_BYTES
    return (len(config.full_indexer_layers) + int(mtp)) * idx_page_bytes


def continuation_layout(config: Glm54Config, *, mtp: bool = False, dflash_config=None) -> StateLayout:
    """Build Helios ``CONTINUATION_STATE`` row layout for Cycle-1 SWA rings, DFlash2 rings, and partial pages."""
    regions: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    # Cycle-1 128-token SWA uses a 256-slot FP8 E4M3FN ring per looped layer (128-tok window + 128 rollback headroom).
    for idx in config.loop_layer_indices:
        regions.append((f"layer{idx}.c1_ring", (CYCLE1_RING_TOKENS, KV_ROW_BYTES), torch.float8_e4m3fn))

    kv_page_bytes = PAGE_TOKENS * KV_ROW_BYTES
    idx_page_bytes = PAGE_TOKENS * INDEX_RECORD_BYTES
    for idx in range(config.num_hidden_layers):
        regions.append((f"layer{idx}.kv_page", (kv_page_bytes,), torch.uint8))
        if config.is_full_indexer(idx):
            regions.append((f"layer{idx}.index_page", (idx_page_bytes,), torch.uint8))
    if mtp:
        regions.append(("draft.kv_page", (2, kv_page_bytes), torch.uint8))
        regions.append(("draft.index_page", (2, idx_page_bytes), torch.uint8))
    if dflash_config is not None:
        from hyperflare_recipes.components.dflash2_geometry import draft_context_specs
        from hyperflare_recipes.components.parallel import TensorParallelShard

        regions.extend(draft_context_specs(dflash_config, TensorParallelShard(0, 1)))

    regions.append(("last_hidden", (config.hidden_size,), torch.bfloat16))
    regions.append(("rotary_offset", (1,), torch.int64))
    regions.append(("consumed_tokens", (1,), torch.int64))
    layout = StateLayout.from_specs(regions)
    # Align continuation row stride to lcm(256, KV_ROW_BYTES=576) = 2304 B so every Cycle-1 ring
    # exposes a zero-copy contiguous [total_rows, 1, 576] view over state_pool with stride ring_row_tokens.
    alignment = math.lcm(256, KV_ROW_BYTES)
    aligned_bytes = ((layout.row_bytes + alignment - 1) // alignment) * alignment
    return StateLayout(layout.regions, aligned_bytes)


class ContinuationPool(PagedStateStorage):
    """Unified Helios continuation pool + paged native FP8 D576 MLA and pinned 21L IndexShare caches."""

    config: Glm54Config
    has_mtp: bool
    has_dflash: bool

    @classmethod
    def for_model(
        cls,
        config: Glm54Config,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        mtp: bool = False,
        dflash_config=None,
        pin_index: bool = True,
        **kwargs,
    ) -> ContinuationPool:
        specs = tuple(page_specs(config, mtp=mtp))
        if pin_index and kwargs.get("storage") is not None and "pinned_pages" not in kwargs:
            kwargs = {
                **kwargs,
                "pinned_pages": tuple(name for name, _ in specs if name.endswith(".index")),
            }
        pool = cls.allocate(
            continuation_layout(config, mtp=mtp, dflash_config=dflash_config),
            specs,
            slots,
            pages,
            device,
            **kwargs,
        )
        pool.config = config
        pool.has_mtp = bool(mtp)
        pool.has_dflash = dflash_config is not None
        return pool

    def mla_kv_cache(self, layer_idx: int) -> torch.Tensor:
        """Paged native FP8 D576 MLA cache ``[pages, 64, 576]`` (float8_e4m3fn)."""
        return self.pages[f"layer{layer_idx}.kv"].view(torch.float8_e4m3fn).view(-1, PAGE_TOKENS, KV_ROW_BYTES)

    def mla_kv_bytes(self, layer_idx: int) -> torch.Tensor:
        """Raw uint8 paged MLA cache ``[pages, 64, 576]`` for adaptive VMM KV staging."""
        return self.pages[f"layer{layer_idx}.kv"].view(-1, PAGE_TOKENS, KV_ROW_BYTES)

    def index_cache(self, layer_idx: int) -> torch.Tensor:
        """Planar FP8 DSA index cache ``[pages, 64 * 132]`` uint8 (only for full-indexer layers)."""
        return self.pages[f"layer{layer_idx}.index"]

    @property
    def ring_row_tokens(self) -> int:
        """Stride in 576-byte KV rows between consecutive continuation slots in ``state_pool``."""
        if self.layout.row_bytes % KV_ROW_BYTES != 0:
            raise ValueError("continuation row_bytes must be divisible by KV_ROW_BYTES (576)")
        return self.layout.row_bytes // KV_ROW_BYTES

    def cycle1_ring(self, layer_idx: int) -> torch.Tensor:
        """Zero-copy contiguous FP8 view ``[total_rows, 1, 576]`` over ``state_pool`` for Cycle-1 SWA.

        Continuation slot ``s`` and token position ``pos`` map to storage row
        ``s * pool.ring_row_tokens + (pos & (CYCLE1_RING_TOKENS - 1))``.
        """
        region = self.layout.region(f"layer{layer_idx}.c1_ring")
        n_slots = int(self.reserved_backing.shape[0])
        total_rows = (n_slots - 1) * self.ring_row_tokens + CYCLE1_RING_TOKENS
        return self.reserved_backing.view(torch.float8_e4m3fn).as_strided(
            (total_rows, 1, KV_ROW_BYTES),
            (KV_ROW_BYTES, KV_ROW_BYTES, 1),
            storage_offset=region.offset,
        )

    @property
    def rotary_offset(self) -> torch.Tensor:
        return self.region("rotary_offset")

    def draft_kv_cache(self) -> torch.Tensor:
        return self.pages["draft.kv"].view(torch.float8_e4m3fn).view(-1, PAGE_TOKENS, KV_ROW_BYTES)

    def draft_index_cache(self) -> torch.Tensor:
        return self.pages["draft.index"]

    def partial_pages(self):
        for idx in range(self.config.num_hidden_layers):
            yield f"layer{idx}.kv_page", self.pages[f"layer{idx}.kv"]
            if self.config.is_full_indexer(idx):
                yield f"layer{idx}.index_page", self.pages[f"layer{idx}.index"]

    def draft_pages(self):
        if not self.has_mtp:
            return
        yield "draft.kv_page", self.pages["draft.kv"]
        yield "draft.index_page", self.pages["draft.index"]
