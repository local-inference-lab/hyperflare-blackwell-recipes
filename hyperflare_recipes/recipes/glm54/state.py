# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-local persistent GLM-5.4 cache state, continuation layout, and text metadata."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from ignition.components.state import StateLayout

from .contract import (
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    LOOP_SWA_WINDOW,
    PAGE_RECORDS,
)
from .indexer import IndexMetadata, IndexState
from .model import Glm54Config, Glm54TextConfig, is_full_indexer_layer

DEFAULT_PAGE_TOKENS = PAGE_RECORDS
MROPE_DELTA_REGION = "mrope_delta"
LAST_MROPE_POSITION_REGION = "last_mrope_position"


def _resolve_text_config(config: Glm54Config | Glm54TextConfig | None) -> Glm54TextConfig:
    if config is None:
        return Glm54TextConfig()
    if isinstance(config, Glm54Config):
        return config.text_config
    if isinstance(config, Glm54TextConfig):
        return config
    raise TypeError(f"expected Glm54Config, Glm54TextConfig, or None, got {type(config).__name__}")


def resolve_page_geometry(
    page_tokens: int,
    *,
    loop_swa_window: int = LOOP_SWA_WINDOW,
    dcp_size: int = 1,
) -> tuple[int, int, int]:
    """Validate logical page size and return ``(blocks_per_page, swa_pages_per_slot, swa_blocks_per_slot)``."""
    if type(dcp_size) is not int or dcp_size <= 0:
        raise ValueError(f"GLM-5.4 dcp_size must be a positive integer, got {dcp_size!r}")
    stride = PAGE_RECORDS * dcp_size
    if type(page_tokens) is not int or page_tokens <= 0 or page_tokens % stride != 0:
        raise ValueError(
            f"GLM-5.4 page_tokens must be a positive multiple of {stride} (PAGE_RECORDS * dcp_size), got {page_tokens!r}"
        )
    if type(loop_swa_window) is not int or loop_swa_window <= 0:
        raise ValueError(f"GLM-5.4 loop_swa_window must be a positive integer, got {loop_swa_window!r}")
    blocks_per_page = (page_tokens // dcp_size) // PAGE_RECORDS
    swa_pages_per_slot = max(1, math.ceil(loop_swa_window / page_tokens))
    swa_blocks_per_slot = swa_pages_per_slot * blocks_per_page
    return blocks_per_page, swa_pages_per_slot, swa_blocks_per_slot


def continuation_layout(
    config: Glm54Config | Glm54TextConfig | None = None,
    *,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    mtp: bool = False,
    paged_swa: bool = False,
    dflash_config=None,
    draft_shard=None,
    dcp_size: int = 1,
) -> StateLayout:
    """Build the per-request continuation byte layout for GLM-5.4.

    GLM-5.4 carries no recurrent linear-attention state and no pooled-indexer
    tail ring. Each continuation row stores:
      - Partial logical latent pages for all 78 full-context MLA layers.
      - Partial logical index pages for the 21 full-indexer layers only.
      - Cycle-1 sliding-window latent storage for the 28 loop layers (26..53):
        a complete ``(loop_swa_window, 656)`` ring stored directly in the
        continuation row in ring mode (``paged_swa=False``), or one partial
        logical page in paged mode (``paged_swa=True``).
      - Two trailing draft latent and index pages when MTP speculation is enabled.
      - Per-request ``last_hidden`` (BF16 ``[6144]``), ``consumed_tokens``
        (int64 ``[1]``), and ``mrope_delta`` (int64 ``[1]``).
    """
    text = _resolve_text_config(config)
    blocks_per_page, _, _ = resolve_page_geometry(
        page_tokens,
        loop_swa_window=text.loop_swa_window,
        dcp_size=dcp_size,
    )
    latent_page_shape = (
        (PAGE_RECORDS, LATENT_RECORD_BYTES)
        if blocks_per_page == 1
        else (blocks_per_page, PAGE_RECORDS, LATENT_RECORD_BYTES)
    )
    index_page_shape = (
        (PAGE_RECORDS, INDEX_RECORD_BYTES)
        if blocks_per_page == 1
        else (blocks_per_page, PAGE_RECORDS, INDEX_RECORD_BYTES)
    )
    regions: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    for layer_idx in range(text.num_hidden_layers):
        regions.append((f"layer{layer_idx}.latent_page", latent_page_shape, torch.uint8))
        if is_full_indexer_layer(text, layer_idx):
            regions.append((f"layer{layer_idx}.index_page", index_page_shape, torch.uint8))
        if text.loop_start_layer <= layer_idx < text.loop_end_layer:
            if paged_swa:
                regions.append((f"layer{layer_idx}.loop1.latent_page", latent_page_shape, torch.uint8))
            else:
                regions.append(
                    (
                        f"layer{layer_idx}.loop1.latent",
                        (text.loop_swa_window, LATENT_RECORD_BYTES),
                        torch.uint8,
                    )
                )
    if mtp and dflash_config is None:
        regions.append(("draft.latent_page", (2, *latent_page_shape), torch.uint8))
        regions.append(("draft.index_page", (2, *index_page_shape), torch.uint8))
    if dflash_config is not None:
        from hyperflare_recipes.components.dflash2_geometry import draft_context_specs
        from hyperflare_recipes.components.parallel import TensorParallelShard

        b_shard = TensorParallelShard(0, 1) if draft_shard is None else draft_shard
        regions.extend(draft_context_specs(dflash_config, b_shard, dtype=torch.bfloat16))
    regions.extend(
        (
            ("last_hidden", (text.hidden_size,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
            (MROPE_DELTA_REGION, (1,), torch.int64),
        )
    )
    if mtp and dflash_config is None:
        regions.append((LAST_MROPE_POSITION_REGION, (3,), torch.int64))
    return StateLayout.from_specs(regions, rotary_region=MROPE_DELTA_REGION)


@dataclass(frozen=True)
class LoopMLAState:
    """Cycle-1 sliding-window latent cache for one physical loop layer (26..53).

    In ring mode (``ring_capacity > 0``), ``cache`` has shape
    ``(state_rows, window_tokens, 656)`` uint8—either a strided view directly
    into ``state_pool`` (stride ``(layout.row_bytes, 656, 1)`` spanning Helios's
    dynamic ``STATE_ROWS`` extent) or a contiguous standalone tensor. In paged
    mode (``ring_capacity == 0``), ``cache`` has shape
    ``(pages * blocks_per_page, 64, 656)`` uint8 inside ``KV_PAGES``.
    """

    cache: torch.Tensor
    window_tokens: int = LOOP_SWA_WINDOW
    pages_per_slot: int = 1
    ring_capacity: int = LOOP_SWA_WINDOW

    @property
    def latent(self) -> torch.Tensor:
        return self.cache

    @classmethod
    def allocate_ring(
        cls,
        slots: int,
        device,
        *,
        window_tokens: int = LOOP_SWA_WINDOW,
    ) -> LoopMLAState:
        if type(slots) is not int or slots <= 0:
            raise ValueError(f"GLM-5.4 ring SWA state requires positive slot capacity, got {slots!r}")
        if type(window_tokens) is not int or window_tokens <= 0:
            raise ValueError(f"GLM-5.4 loop SWA window_tokens must be positive, got {window_tokens!r}")
        return cls(
            cache=torch.zeros(
                (slots, window_tokens, LATENT_RECORD_BYTES),
                dtype=torch.uint8,
                device=device,
            ),
            window_tokens=window_tokens,
            pages_per_slot=1,
            ring_capacity=window_tokens,
        )

    @classmethod
    def allocate(
        cls,
        pages: int,
        device,
        *,
        page_tokens: int = DEFAULT_PAGE_TOKENS,
        window_tokens: int = LOOP_SWA_WINDOW,
        pages_per_slot: int | None = None,
        ring_capacity: int = 0,
        dcp_size: int = 1,
    ) -> LoopMLAState:
        if type(pages) is not int or pages <= 0:
            raise ValueError(f"GLM-5.4 loop SWA state requires positive page capacity, got {pages!r}")
        blocks_per_page, default_pages_per_slot, _ = resolve_page_geometry(
            page_tokens,
            loop_swa_window=window_tokens,
            dcp_size=dcp_size,
        )
        resolved_pages_per_slot = default_pages_per_slot if pages_per_slot is None else pages_per_slot
        return cls(
            cache=torch.zeros(
                (pages * blocks_per_page, PAGE_RECORDS, LATENT_RECORD_BYTES),
                dtype=torch.uint8,
                device=device,
            ),
            window_tokens=window_tokens,
            pages_per_slot=resolved_pages_per_slot,
            ring_capacity=ring_capacity,
        )


@dataclass(frozen=True)
class MLAState:
    """One physical or MTP layer's full-context latent cache, optional indexer cache, and optional cycle-1 SWA cache."""

    cache: torch.Tensor
    index: IndexState | None = None
    loop: LoopMLAState | None = None

    @property
    def latent(self) -> torch.Tensor:
        return self.cache

    @property
    def loop_cache(self) -> torch.Tensor | None:
        return None if self.loop is None else self.loop.cache

    @property
    def swa_cache(self) -> torch.Tensor | None:
        return self.loop_cache

    @classmethod
    def allocate(
        cls,
        pages: int,
        device,
        *,
        page_tokens: int = DEFAULT_PAGE_TOKENS,
        full_indexer: bool = True,
        loop_pages: int | None = None,
        loop_slots: int | None = None,
        loop_window_tokens: int = LOOP_SWA_WINDOW,
        dcp_size: int = 1,
    ) -> MLAState:
        if type(pages) is not int or pages <= 0:
            raise ValueError(f"GLM-5.4 MLA state requires positive page capacity, got {pages!r}")
        if loop_pages is not None and loop_slots is not None:
            raise ValueError("GLM-5.4 MLA state accepts either loop_pages (paged SWA) or loop_slots (ring SWA)")
        blocks_per_page, _, _ = resolve_page_geometry(
            page_tokens,
            loop_swa_window=loop_window_tokens,
            dcp_size=dcp_size,
        )
        cache = torch.zeros(
            (pages * blocks_per_page, PAGE_RECORDS, LATENT_RECORD_BYTES),
            dtype=torch.uint8,
            device=device,
        )
        index = (
            IndexState.allocate(pages, device, page_tokens=page_tokens // dcp_size)
            if full_indexer
            else None
        )
        if loop_slots is not None:
            loop = LoopMLAState.allocate_ring(loop_slots, device, window_tokens=loop_window_tokens)
        elif loop_pages is not None:
            loop = LoopMLAState.allocate(
                loop_pages,
                device,
                page_tokens=page_tokens,
                window_tokens=loop_window_tokens,
                ring_capacity=0,
                dcp_size=dcp_size,
            )
        else:
            loop = None
        return cls(cache=cache, index=index, loop=loop)


@dataclass(frozen=True)
class DecoderState:
    """All 78 physical GLM-5.4 decoder layers' KV, SWA, and full-indexer cache states."""

    layers: tuple[MLAState, ...]
    loop_start: int = 26
    loop_end: int = 54

    @property
    def loop_layers(self) -> dict[int, LoopMLAState]:
        return {idx: state.loop for idx, state in enumerate(self.layers) if state.loop is not None}

    @property
    def full_indexer_layers(self) -> tuple[int, ...]:
        return tuple(idx for idx, state in enumerate(self.layers) if state.index is not None)

    @classmethod
    def allocate(
        cls,
        config: Glm54Config | Glm54TextConfig | None,
        pages: int,
        device,
        *,
        page_tokens: int = DEFAULT_PAGE_TOKENS,
        slots: int = 2,
        paged_swa: bool = False,
        dcp_size: int = 1,
    ) -> DecoderState:
        text = _resolve_text_config(config)
        resolve_page_geometry(page_tokens, loop_swa_window=text.loop_swa_window, dcp_size=dcp_size)
        if not paged_swa and (type(slots) is not int or slots <= 0):
            raise ValueError(f"GLM-5.4 ring SWA requires positive slot count, got {slots!r}")
        layers = []
        for idx in range(text.num_hidden_layers):
            in_loop = text.loop_start_layer <= idx < text.loop_end_layer
            layers.append(
                MLAState.allocate(
                    pages,
                    device,
                    page_tokens=page_tokens,
                    full_indexer=is_full_indexer_layer(text, idx),
                    loop_pages=(pages if in_loop and paged_swa else None),
                    loop_slots=(slots if in_loop and not paged_swa else None),
                    loop_window_tokens=text.loop_swa_window,
                    dcp_size=dcp_size,
                )
            )
        return cls(
            layers=tuple(layers),
            loop_start=text.loop_start_layer,
            loop_end=text.loop_end_layer,
        )

    def named_tensors(self):
        for index, state in enumerate(self.layers):
            yield f"layer{index}.latent_cache", state.cache
            if state.loop is not None:
                yield f"layer{index}.loop1_latent_cache", state.loop.cache
            if state.index is not None:
                yield f"layer{index}.index_cache", state.index.cache

    def clear_for_preparation(self) -> None:
        for _, tensor in self.named_tensors():
            tensor.zero_()


@dataclass(frozen=True)
class DecoderMetadata:
    """Invocation-local token, sampling, MRoPE, SWA, and sparse-MLA metadata."""

    token_ids: torch.Tensor
    sample_indices: torch.Tensor
    indexed: IndexMetadata
    steering_scale: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        sequences: int,
        blocks: int,
        device,
        *,
        samples: int | None = None,
        swa_blocks: int = 1,
        steering: bool = False,
    ) -> DecoderMetadata:
        sample_count = sequences if samples is None else samples
        if type(sample_count) is not int or sample_count <= 0:
            raise ValueError(f"GLM-5.4 decoder metadata requires positive sample count, got {sample_count!r}")
        indexed = IndexMetadata.allocate(tokens, sequences, blocks, device, swa_blocks=swa_blocks)
        steering_scale = (
            torch.zeros((tokens, 1), dtype=torch.float32, device=device) if steering else None
        )
        return cls(
            token_ids=torch.zeros(tokens, dtype=torch.int64, device=device),
            sample_indices=torch.zeros(sample_count, dtype=torch.int64, device=device),
            indexed=indexed,
            steering_scale=steering_scale,
        )


__all__ = [
    "DEFAULT_PAGE_TOKENS",
    "INDEX_RECORD_BYTES",
    "LATENT_RECORD_BYTES",
    "LAST_MROPE_POSITION_REGION",
    "LOOP_SWA_WINDOW",
    "MROPE_DELTA_REGION",
    "PAGE_RECORDS",
    "DecoderMetadata",
    "DecoderState",
    "IndexMetadata",
    "IndexState",
    "LoopMLAState",
    "MLAState",
    "continuation_layout",
    "resolve_page_geometry",
]
