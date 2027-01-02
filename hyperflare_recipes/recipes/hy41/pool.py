# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-request continuation state and FP16 latent / pooled-index pages."""

from dataclasses import dataclass

import torch

from ignition.components.state import StateLayout
from hyperflare_recipes.components.paged_state import PagedStateStorage

from .config import (
    PAGE_TOKENS,
    continuation_region_specs,
    page_bytes,
    page_specs,
    state_row_bytes,
)

__all__ = [
    "PAGE_TOKENS",
    "ContinuationPool",
    "continuation_layout",
    "page_bytes",
    "page_specs",
    "state_row_bytes",
]

_TORCH_DTYPES = {
    "uint8": torch.uint8,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "int32": torch.int32,
    "int64": torch.int64,
}


def continuation_layout(config=None, *, dfly: bool = False, vision: bool = False) -> StateLayout:
    return StateLayout.from_specs(
        [(name, shape, _TORCH_DTYPES[dtype])
         for name, shape, dtype in continuation_region_specs(config, dfly=dfly, vision=vision)],
        rotary_region="rotary_offset" if vision else None,
    )


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    config: object

    @classmethod
    def allocate(cls, config, slots, pages, device, *, storage=None, maximum_pages=None,
                 maximum_rows=None, backed_slots=None, dfly: bool = False, vision: bool = False):
        specs = page_specs(config)
        backing = PagedStateStorage.allocate(
            continuation_layout(config, dfly=dfly, vision=vision),
            specs,
            slots,
            pages,
            device,
            storage=storage,
            maximum_pages=maximum_pages,
            maximum_rows=maximum_rows,
            backed_slots=backed_slots,
            pinned_pages=(name for name, _ in specs if name.endswith(".index_page")),
        )
        return cls(backing.backing, backing.layout, backing.memory_capacity,
                   backing.pages, backing.reserved_backing, config)

    def window(self, layer):
        return self.reserved_region(f"layer{layer}.window")

    def indexer_tail(self, layer):
        return self.reserved_region(f"layer{layer}.indexer_tail")

    def draft_index(self, ordinal):
        return self.region(f"draft_index{ordinal}")
