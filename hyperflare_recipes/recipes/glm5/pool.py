# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged 656-byte GLM_NSA latent caches, selective 132-byte FP8 index caches, and continuation state."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout, StateStorage

from .config import INDEX_RECORD_BYTES, MLA_RECORD_BYTES, PAGE_TOKENS, Glm5Config

MLA_PAGE_BYTES = PAGE_TOKENS * MLA_RECORD_BYTES      # 64 * 656 = 41,984 B
INDEX_PAGE_BYTES = PAGE_TOKENS * INDEX_RECORD_BYTES  # 64 * 132 = 8,448 B


def target_page_specs(config: Glm5Config):
    """Yield 2D-compatible ``(page_bytes,)`` specs for all 78 target layers on Rank 0."""
    schedule = config.schedule_for(mtp=False)
    for layer in range(config.num_hidden_layers):
        yield f"layer{layer}.latent_page", (MLA_PAGE_BYTES,)
        if schedule.allocates_index_cache(layer):
            yield f"layer{layer}.index_page", (INDEX_PAGE_BYTES,)


def draft_page_specs(
    config: Glm5Config,
    *,
    mtp: bool = True,
    index_share_for_mtp_iteration: bool | None = None,
):
    """Yield shifted trailing draft page specs for ``L=78`` MTP when ``mtp=True``."""
    schedule = config.schedule_for(mtp=mtp, index_share_for_mtp_iteration=index_share_for_mtp_iteration)
    if schedule.mtp_type is not None:
        yield "draft.latent_page", (MLA_PAGE_BYTES,)
        if schedule.mtp_type == "full":
            yield "draft.index_page", (INDEX_PAGE_BYTES,)


def page_specs(
    config: Glm5Config,
    *,
    mtp: bool = True,
    index_share_for_mtp_iteration: bool | None = None,
    draft_config=None,
):
    """Yield all Rank-0 page tensor specs (target + optional ``L=78`` MTP; DFlash2 uses target pages only)."""
    yield from target_page_specs(config)
    if draft_config is None:
        yield from draft_page_specs(
            config,
            mtp=mtp,
            index_share_for_mtp_iteration=index_share_for_mtp_iteration,
        )


def page_bytes(
    config: Glm5Config,
    *,
    mtp: bool = True,
    index_share_for_mtp_iteration: bool | None = None,
    draft_config=None,
) -> int:
    return sum(
        shape[0]
        for _, shape in page_specs(
            config,
            mtp=mtp,
            index_share_for_mtp_iteration=index_share_for_mtp_iteration,
            draft_config=draft_config,
        )
    )


def continuation_layout(
    config: Glm5Config,
    *,
    mtp: bool = True,
    index_share_for_mtp_iteration: bool | None = None,
    draft_config=None,
) -> StateLayout:
    """Continuation row layout: target partial pages, optional L=78 MTP or DFlash2 rings, and endpoint state."""
    share_mtp = (
        config.index_share_for_mtp_iteration
        if index_share_for_mtp_iteration is None
        else bool(index_share_for_mtp_iteration)
    )
    regions = [(name, shape, torch.uint8) for name, shape in target_page_specs(config)]
    if draft_config is not None:
        from hyperflare_recipes.components.dflash2_geometry import draft_context_specs
        from hyperflare_recipes.components.parallel import TensorParallelShard

        regions.extend(draft_context_specs(draft_config, TensorParallelShard(0, 1)))
    else:
        # PreparedStateTransfer requires 2 saved pages per shifted trailing draft cache plane.
        for name, (pbytes,) in draft_page_specs(config, mtp=mtp, index_share_for_mtp_iteration=share_mtp):
            regions.append((name, (2 * pbytes,), torch.uint8))
        if mtp and config.num_nextn_predict_layers > 0 and share_mtp:
            regions.extend(
                (
                    ("draft_topk_positions", (config.index_topk,), torch.int32),
                    ("draft_topk_lengths", (1,), torch.int32),
                )
            )
    regions.extend(
        (
            ("last_hidden", (config.hidden_size,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        )
    )
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    """Single-GPU KV page pools and prefix-snapshot continuation storage."""

    config: Glm5Config
    mtp: bool
    index_share_for_mtp_iteration: bool
    is_dflash2: bool = False

    @classmethod
    def allocate(
        cls,
        config: Glm5Config,
        slots: int,
        pages: int,
        device,
        *,
        mtp: bool = True,
        index_share_for_mtp_iteration: bool | None = None,
        draft_config=None,
        storage=None,
        virtual=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> ContinuationPool:
        share_mtp = (
            config.index_share_for_mtp_iteration
            if index_share_for_mtp_iteration is None
            else bool(index_share_for_mtp_iteration)
        )
        specs = tuple(
            page_specs(
                config,
                mtp=mtp,
                index_share_for_mtp_iteration=share_mtp,
                draft_config=draft_config,
            )
        )
        layout = continuation_layout(
            config,
            mtp=mtp,
            index_share_for_mtp_iteration=share_mtp,
            draft_config=draft_config,
        )
        if storage is None and virtual is not None:
            if type(pages) is not int or pages <= 0:
                raise ValueError("cache requires positive logical page capacity")
            if type(maximum_pages) is not int or maximum_pages < pages:
                raise ValueError("virtual cache extent must cover prepared physical pages")
            state = StateStorage.allocate(layout, slots, device, storage=None)
            regions = {
                name: virtual.device_allocate(
                    name,
                    (maximum_pages, *shape),
                    torch.uint8,
                    group="KV_PAGES",
                    maximum=maximum_pages,
                    units=pages,
                )
                for name, shape in specs
            }
            state.memory_capacity[1] = pages
            return cls(
                state.backing,
                state.layout,
                state.memory_capacity,
                regions,
                state.backing,
                config,
                bool(mtp),
                share_mtp,
                draft_config is not None,
            )
        backing = PagedStateStorage.allocate(
            layout,
            specs,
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
            bool(mtp),
            share_mtp,
            draft_config is not None,
        )

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.region("last_hidden")

    @property
    def consumed_tokens(self) -> torch.Tensor:
        return self.region("consumed_tokens")

    @property
    def draft_topk_positions(self) -> torch.Tensor | None:
        if (
            not self.is_dflash2
            and self.mtp
            and self.index_share_for_mtp_iteration
            and self.config.num_nextn_predict_layers > 0
        ):
            return self.region("draft_topk_positions")
        return None

    @property
    def draft_topk_lengths(self) -> torch.Tensor | None:
        if (
            not self.is_dflash2
            and self.mtp
            and self.index_share_for_mtp_iteration
            and self.config.num_nextn_predict_layers > 0
        ):
            return self.region("draft_topk_lengths")
        return None

    def partial_pages(self):
        return tuple((name, tensor) for name, tensor in self.pages.items() if not name.startswith("draft."))

    def trailing_pages(self):
        return tuple((name, tensor) for name, tensor in self.pages.items() if name.startswith("draft."))

    def latent_cache(self, layer_idx: int) -> torch.Tensor:
        key = "draft.latent_page" if layer_idx == self.config.mtp_layer_index else f"layer{layer_idx}.latent_page"
        return self.pages[key].view(-1, PAGE_TOKENS, MLA_RECORD_BYTES)

    def index_cache(self, layer_idx: int) -> torch.Tensor | None:
        if layer_idx == self.config.mtp_layer_index:
            if "draft.index_page" in self.pages:
                return self.pages["draft.index_page"].view(-1, PAGE_TOKENS, INDEX_RECORD_BYTES)
            return None
        key = f"layer{layer_idx}.index_page"
        if key in self.pages:
            return self.pages[key].view(-1, PAGE_TOKENS, INDEX_RECORD_BYTES)
        return None
