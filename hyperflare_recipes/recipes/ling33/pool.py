# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Continuation state pool and paged KV/index allocation for Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.recurrent import DeltaState
from ignition.components.state import StateLayout, StateStorage

from .config import (
    INDEX_POOLS_PER_PAGE,
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    PAGE_RECORDS,
)
from .state import (
    CSAIndexState,
    DecoderState,
    MLAState,
)

SUPPORTED_POOL_WORLD_SIZES = (1, 2, 4, 8, 16)


def continuation_layout(
    layer_types: tuple[str, ...],
    world_size: int,
    *,
    num_heads: int = 64,
    head_dim: int = 128,
    conv_kernel: int = 4,
    hidden_size: int = 4096,
) -> StateLayout:
    """Build the exact per-request continuation ``StateLayout`` for Ling-3.3-flash."""
    if world_size not in SUPPORTED_POOL_WORLD_SIZES or num_heads % world_size != 0:
        raise ValueError(
            f"Unsupported world_size={world_size} for {num_heads}-head Ling-3.3-flash"
        )
    local_heads = num_heads // world_size
    local_width = local_heads * head_dim
    conv_hist = conv_kernel - 1

    specs: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    for index, kind in enumerate(layer_types):
        if kind == "kda":
            specs.append(
                (
                    f"layer{index}.convolution",
                    (3 * local_width, conv_hist),
                    torch.bfloat16,
                )
            )
            specs.append(
                (
                    f"layer{index}.recurrent",
                    (local_heads, head_dim, head_dim),
                    torch.float32,
                )
            )
        else:
            specs.append(
                (f"layer{index}.latent_page", (4, 64, LATENT_RECORD_BYTES), torch.uint8)
            )
            specs.append(
                (
                    f"layer{index}.index_page",
                    (INDEX_POOLS_PER_PAGE, INDEX_RECORD_BYTES),
                    torch.uint8,
                )
            )
            specs.append((f"layer{index}.index_tail", (2, 4, 128), torch.bfloat16))
            specs.append((f"layer{index}.index_tail_pos", (4, 3), torch.int64))

    specs.append(("last_hidden", (hidden_size,), torch.bfloat16))
    specs.append(("consumed_tokens", (1,), torch.int64))
    return StateLayout.from_specs(specs)


def page_bytes(layer_types: tuple[str, ...]) -> int:
    """Device bytes per logical rank KV page across all CSA Sparse MLA layers."""
    mla_layers = sum(1 for kind in layer_types if kind == "csa_mla")
    return mla_layers * (
        PAGE_RECORDS * LATENT_RECORD_BYTES + INDEX_POOLS_PER_PAGE * INDEX_RECORD_BYTES
    )


@dataclass
class Ling33Pool:
    """Allocated continuation state + paged KV/index pool for one Ling-3.3-flash rank."""

    layout: StateLayout
    backing: torch.Tensor
    reserved_backing: torch.Tensor
    pages: dict[str, torch.Tensor]
    decoder: DecoderState
    last_hidden: torch.Tensor
    consumed_tokens: torch.Tensor
    page_capacity: int
    page_bytes: int
    memory_capacity: torch.Tensor
    _base: StateStorage

    @property
    def slots(self) -> int:
        return int(self.backing.shape[0])

    def region(self, name: str) -> torch.Tensor:
        return self._base.region(name)

    def reserved_region(self, name: str) -> torch.Tensor:
        """Return a view of ``name`` spanning the full reserved ``STATE_ROWS`` extent."""
        region = self.layout.region(name)
        return (
            self.reserved_backing[:, region.offset : region.offset + region.nbytes]
            .view(region.dtype)
            .view(self.reserved_backing.shape[0], *region.shape)
        )

    def partial_pages(self) -> tuple[tuple[str, torch.Tensor], ...]:
        """Pair each paged continuation region with its live ``[pages, page_bytes]`` uint8 plane."""
        pairs: list[tuple[str, torch.Tensor]] = []
        for index, layer in enumerate(self.decoder.layers):
            if isinstance(layer, MLAState):
                pages = layer.cache.shape[0] // 4
                pairs.append((f"layer{index}.latent_page", layer.cache.view(pages, -1)))
                pairs.append(
                    (f"layer{index}.index_page", layer.index.cache.view(pages, -1))
                )
        return tuple(pairs)

    def clear_for_preparation(self) -> None:
        """Zero physically backed continuation rows and active KV/index pages."""
        backed_rows = int(self.memory_capacity[0].item())
        self.backing[:backed_rows].zero_()
        active_pages = int(self.memory_capacity[1].item())
        for tensor in self.pages.values():
            tensor[:active_pages].zero_()

    def history_regions(
        self, buffers: dict, *, page_tokens: int, replicated: bool
    ) -> list[dict]:
        from .contract import mla_history_regions

        return mla_history_regions(
            buffers,
            self.decoder.layers,
            page_tokens=page_tokens,
            replicated=replicated,
        )

    @classmethod
    def allocate(
        cls,
        layer_types: tuple[str, ...],
        world_size: int,
        slots: int,
        pages: int,
        device: torch.device | str,
        *,
        num_heads: int = 64,
        head_dim: int = 128,
        hidden_size: int = 4096,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
        virtual=None,
    ) -> Ling33Pool:
        if type(pages) is not int or pages <= 0:
            raise ValueError("Ling33Pool requires positive page capacity")
        layout = continuation_layout(
            layer_types,
            world_size,
            num_heads=num_heads,
            head_dim=head_dim,
            hidden_size=hidden_size,
        )
        base = StateStorage.allocate(
            layout,
            slots,
            device,
            storage=storage,
            maximum_slots=maximum_rows,
            backed_slots=backed_slots,
        )
        reserved_backing = base.backing
        if storage is not None:
            from ignition.preparation.storage_views import (
                tensor_from_pointer as _tensor_from_pointer,
            )

            region = next(
                r
                for r in storage.dynamic_regions
                if r.address == base.backing.data_ptr()
            )
            reserved_backing = _tensor_from_pointer(
                region.address,
                shape=(region.maximum, layout.row_bytes),
                dtype=torch.uint8,
                device=base.backing.device,
                nbytes=region.maximum * layout.row_bytes,
            )

        def reserved_view(name: str) -> torch.Tensor:
            field = layout.region(name)
            return (
                reserved_backing[:, field.offset : field.offset + field.nbytes]
                .view(field.dtype)
                .view(reserved_backing.shape[0], *field.shape)
            )

        page_storage = storage if storage is not None else virtual
        maximum = pages if page_storage is None else maximum_pages
        if page_storage is not None and (maximum is None or maximum < pages):
            raise ValueError("maximum_pages must cover prepared pages")

        def alloc_pages(
            name: str, shape: tuple[int, ...], dtype: torch.dtype, *, pin: bool = False
        ) -> torch.Tensor:
            if page_storage is not None:
                return page_storage.device_allocate(
                    name,
                    (maximum, *shape),
                    dtype,
                    group="KV_PAGES",
                    maximum=maximum,
                    units=pages,
                    pin_in_device=pin,
                )
            return torch.zeros((pages, *shape), dtype=dtype, device=device)

        layer_states: list[DeltaState | MLAState] = []
        page_map: dict[str, torch.Tensor] = {}
        for index, kind in enumerate(layer_types):
            if kind == "kda":
                layer_states.append(
                    DeltaState(
                        convolution=reserved_view(f"layer{index}.convolution"),
                        recurrent=reserved_view(f"layer{index}.recurrent"),
                    )
                )
            else:
                latent = alloc_pages(
                    f"cache.{index}.latent",
                    (4, 64, LATENT_RECORD_BYTES),
                    torch.uint8,
                )
                idx_cache = alloc_pages(
                    f"cache.{index}.index",
                    (INDEX_POOLS_PER_PAGE, INDEX_RECORD_BYTES),
                    torch.uint8,
                )
                page_map[f"cache.{index}.latent"] = latent
                page_map[f"cache.{index}.index"] = idx_cache
                layer_states.append(
                    MLAState(
                        cache=latent.view(-1, 64, LATENT_RECORD_BYTES),
                        index=CSAIndexState(
                            cache=idx_cache,
                            tail=reserved_view(f"layer{index}.index_tail"),
                            tail_positions=reserved_view(
                                f"layer{index}.index_tail_pos"
                            ),
                        ),
                    )
                )

        per_page = page_bytes(layer_types)
        base.memory_capacity[1] = pages
        return cls(
            layout=layout,
            backing=base.backing,
            reserved_backing=reserved_backing,
            pages=page_map,
            decoder=DecoderState(layers=tuple(layer_states)),
            last_hidden=reserved_view("last_hidden"),
            consumed_tokens=reserved_view("consumed_tokens"),
            page_capacity=pages,
            page_bytes=per_page,
            memory_capacity=base.memory_capacity,
            _base=base,
        )


__all__ = [
    "Ling33Pool",
    "continuation_layout",
    "page_bytes",
]
