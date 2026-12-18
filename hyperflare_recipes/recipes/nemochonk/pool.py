# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hybrid continuation state pool (GDP recurrent + conv1d) and paged Sparse MQA / DSA caches."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import FP8_MQA_ROW_BYTES, INDEX_RECORD_BYTES, ModelConfig, PAGE_TOKENS


def page_specs(config: ModelConfig, *, mtp: bool = False):
    """Yield ``(plane_name, (page_bytes,))`` uint8 page planes per 64-token logical page."""
    kv_page_bytes = PAGE_TOKENS * FP8_MQA_ROW_BYTES  # 64 * 528 = 33,792 B
    idx_page_bytes = PAGE_TOKENS * INDEX_RECORD_BYTES  # 64 * 132 = 8,448 B
    for layer in config.attention_layers:
        yield f"layer{layer.checkpoint_index}.kv", (kv_page_bytes,)
        yield f"layer{layer.checkpoint_index}.index", (idx_page_bytes,)
    if mtp:
        # MTP uses the same 528 B/tok FP8 MQA KV page + 132 B/tok FP8 indexer as trunk attention.
        yield "draft.kv", (kv_page_bytes,)
        yield "draft.index", (idx_page_bytes,)


def page_bytes(config: ModelConfig, *, mtp: bool = False) -> int:
    return sum(shape[0] for _, shape in page_specs(config, mtp=mtp))


def continuation_layout(config: ModelConfig, *, mtp: bool = False) -> StateLayout:
    """Build Helios ``CONTINUATION_STATE`` row layout for GDP, partial pages, and MTP trailing pages.

    Every partial-page region is declared as ``uint8`` matching ``PreparedStateTransfer``.
    GDP ``convolution`` uses coalesced tap-major ``[3, CONV_DIM]`` BF16 matching
    ``PreparedGdpDecodePrep`` and ``PreparedGdpPrefillPrep``.
    """
    regions: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    for layer in config.gdp_layers:
        idx = layer.checkpoint_index
        regions.append(
            (
                f"layer{idx}.recurrent",
                (config.gdp_n_v_heads, config.gdp_v_head_dim, config.gdp_qk_head_dim),
                torch.float32,
            )
        )
        regions.append((f"layer{idx}.convolution", (3, config.conv_dim), torch.bfloat16))

    kv_page_bytes = PAGE_TOKENS * FP8_MQA_ROW_BYTES
    idx_page_bytes = PAGE_TOKENS * INDEX_RECORD_BYTES
    for layer in config.attention_layers:
        idx = layer.checkpoint_index
        regions.append((f"layer{idx}.kv_page", (kv_page_bytes,), torch.uint8))
        regions.append((f"layer{idx}.index_page", (idx_page_bytes,), torch.uint8))

    if mtp:
        regions.append(("draft.kv_page", (2, kv_page_bytes), torch.uint8))
        regions.append(("draft.index_page", (2, idx_page_bytes), torch.uint8))

    regions.append(("last_hidden", (config.dim,), torch.bfloat16))
    regions.append(("consumed_tokens", (1,), torch.int64))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class GdpLayerState:
    """Views into one GDP layer's coalesced conv1d and FP32 recurrent state pools."""

    convolution: torch.Tensor  # [slots, 3, conv_dim] bf16
    recurrent: torch.Tensor  # [slots, H_V, 64, 128] fp32


class ContinuationPool(PagedStateStorage):
    """Unified Helios continuation pool + paged FP8 MQA, planar FP8 indexer, and FP8 MTP caches."""

    @classmethod
    def for_model(
        cls,
        config: ModelConfig,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        mtp: bool = False,
        **kwargs,
    ) -> ContinuationPool:
        pool = cls.allocate(
            continuation_layout(config, mtp=mtp),
            tuple(page_specs(config, mtp=mtp)),
            slots,
            pages,
            device,
            **kwargs,
        )
        pool.config = config
        pool.has_mtp = mtp
        return pool

    def gdp_state(self, checkpoint_index: int) -> GdpLayerState:
        return GdpLayerState(
            convolution=self.reserved_region(f"layer{checkpoint_index}.convolution"),
            recurrent=self.reserved_region(f"layer{checkpoint_index}.recurrent"),
        )

    def sparse_mqa_cache(self, checkpoint_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(kv_u8 [pages, 64, 528], index_u8 [pages, 8448])`` for one ``*`` layer."""
        kv = self.pages[f"layer{checkpoint_index}.kv"].view(-1, PAGE_TOKENS, FP8_MQA_ROW_BYTES)
        idx = self.pages[f"layer{checkpoint_index}.index"]
        return kv, idx

    def draft_cache(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(kv_u8 [pages, 64, 528], index_u8 [pages, 8448])`` for the MTP drafter."""
        kv = self.pages["draft.kv"].view(-1, PAGE_TOKENS, FP8_MQA_ROW_BYTES)
        idx = self.pages["draft.index"]
        return kv, idx

    def partial_pages(self):
        for layer in self.config.attention_layers:
            idx = layer.checkpoint_index
            yield f"layer{idx}.kv_page", self.pages[f"layer{idx}.kv"]
            yield f"layer{idx}.index_page", self.pages[f"layer{idx}.index"]

    def draft_pages(self):
        if not self.has_mtp:
            return
        yield "draft.kv_page", self.pages["draft.kv"]
        yield "draft.index_page", self.pages["draft.index"]
