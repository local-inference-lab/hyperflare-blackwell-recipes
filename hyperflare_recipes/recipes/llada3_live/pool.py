# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Continuation state pool and paged Dense MLA LATENT_576 allocation for LLaDA3.0-Live Thinker."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.recurrent import DeltaState
from ignition.components.state import StateLayout, StateStorage

from .config import LATENT_DIM, LATENT_PAGE_BYTES, PAGE_TOKENS
from .state import DecoderState, MLAState


def continuation_layout(
    layer_types: tuple[str, ...],
    *,
    num_heads: int = 16,
    head_dim: int = 128,
    conv_kernel: int = 4,
    hidden_size: int = 1536,
) -> StateLayout:
    """Build the per-request continuation ``StateLayout`` for LLaDA3.0-Live Thinker.

    KDA layers store their 3-token BF16 short-convolution history and FP32
    ``[heads, 128, 128]`` delta matrix; Dense MLA layers store their 64-token
    ``LATENT_576`` BF16 partial page (73,728 bytes).
    """
    width = num_heads * head_dim
    conv_hist = conv_kernel - 1
    specs: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    for index, kind in enumerate(layer_types):
        if kind == "kda":
            specs.append((f"layer{index}.convolution", (3 * width, conv_hist), torch.bfloat16))
            specs.append((f"layer{index}.recurrent", (num_heads, head_dim, head_dim), torch.float32))
        else:
            specs.append((f"layer{index}.latent_page", (LATENT_PAGE_BYTES,), torch.uint8))
    specs.append(("last_hidden", (hidden_size,), torch.bfloat16))
    specs.append(("consumed_tokens", (1,), torch.int64))
    return StateLayout.from_specs(specs)


def page_bytes(layer_types: tuple[str, ...]) -> int:
    """Device bytes per 64-token logical KV page across all Dense MLA layers."""
    mla_layers = sum(1 for kind in layer_types if kind == "mla")
    return mla_layers * LATENT_PAGE_BYTES


@dataclass
class LLaDA3LivePool:
    """Allocated continuation state and paged Dense MLA KV cache for LLaDA3.0-Live Thinker."""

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
        """Pair each paged Dense MLA continuation field with its live ``[pages, 73728]`` uint8 plane."""
        pairs: list[tuple[str, torch.Tensor]] = []
        for index, layer in enumerate(self.decoder.layers):
            if isinstance(layer, MLAState):
                pages = layer.cache.shape[0]
                pairs.append((f"layer{index}.latent_page", layer.cache.view(torch.uint8).view(pages, -1)))
        return tuple(pairs)

    def clear_for_preparation(self) -> None:
        """Zero physically backed continuation rows and active Dense MLA KV pages."""
        backed_rows = int(self.memory_capacity[0].item())
        self.backing[:backed_rows].zero_()
        active_pages = int(self.memory_capacity[1].item())
        for tensor in self.pages.values():
            tensor[:active_pages].zero_()

    @classmethod
    def allocate(
        cls,
        layer_types: tuple[str, ...],
        slots: int,
        pages: int,
        device: torch.device | str,
        *,
        num_heads: int = 16,
        head_dim: int = 128,
        hidden_size: int = 1536,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> LLaDA3LivePool:
        if type(pages) is not int or pages <= 0:
            raise ValueError("LLaDA3LivePool requires positive page capacity")
        layout = continuation_layout(
            layer_types,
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
            from ignition.preparation.storage_views import tensor_from_pointer as _tensor_from_pointer

            region = next(
                r for r in storage.dynamic_regions if r.address == base.backing.data_ptr()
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

        maximum = pages if storage is None else maximum_pages
        if storage is not None and (maximum is None or maximum < pages):
            raise ValueError("maximum_pages must cover prepared pages")

        def alloc_pages(name: str) -> torch.Tensor:
            if storage is not None:
                return storage.device_allocate(
                    name,
                    (maximum, LATENT_PAGE_BYTES),
                    torch.uint8,
                    group="KV_PAGES",
                    maximum=maximum,
                    units=pages,
                )
            return torch.zeros((pages, LATENT_PAGE_BYTES), dtype=torch.uint8, device=device)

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
                raw_pages = alloc_pages(f"layer{index}.latent")
                page_map[f"layer{index}.latent"] = raw_pages
                layer_states.append(
                    MLAState(
                        cache=raw_pages.view(torch.bfloat16).view(-1, PAGE_TOKENS, LATENT_DIM),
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


__all__ = ["LLaDA3LivePool", "continuation_layout", "page_bytes"]
