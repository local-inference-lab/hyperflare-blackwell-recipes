# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact continuation-state layout and paged KV/index pool for Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.recurrent import DeltaState
from ignition.components.state import StateLayout, StateStorage

from .config import SUPPORTED_WORLD_SIZES
from .dcp import PAGE_RECORDS
from .state import (
    LATENT_RECORD_BYTES,
    CSAIndexState,
    DecoderState,
    DSparkState,
    MLAState,
)


def continuation_layout(
    layer_types: tuple[str, ...],
    world_size: int,
    *,
    dspark: bool = False,
    dspark_swa_window: int = 2048,
    dspark_layers: int = 3,
    num_heads: int = 64,
    dspark_kv_dim: int = 576,
    dspark_taps: int = 3,
    head_dim: int = 128,
    conv_kernel: int = 4,
    hidden_size: int = 4096,
    multimodal: bool = False,
) -> StateLayout:
    """Build the exact per-request continuation ``StateLayout`` for Ling-3.3-flash."""
    if world_size not in SUPPORTED_WORLD_SIZES or num_heads % world_size != 0:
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
            specs.append((f"layer{index}.index_page", (64, 132), torch.uint8))
            specs.append((f"layer{index}.index_tail", (2, 4, 128), torch.bfloat16))
            specs.append((f"layer{index}.index_tail_pos", (4, 3), torch.int64))

    if dspark:
        specs.append(
            (
                "draft.swa_latent",
                (dspark_layers, dspark_swa_window, dspark_kv_dim),
                torch.bfloat16,
            )
        )
        specs.append(
            ("draft.target_hidden", (dspark_taps, hidden_size), torch.bfloat16)
        )
        specs.append(("draft.swa_len", (1,), torch.int32))

    specs.append(("last_hidden", (hidden_size,), torch.bfloat16))
    specs.append(("consumed_tokens", (1,), torch.int64))
    specs.append(("mrope_delta", (1,), torch.int64))
    return StateLayout.from_specs(
        specs,
        rotary_region="mrope_delta" if multimodal else None,
    )


def page_bytes(layer_types: tuple[str, ...]) -> int:
    """Device bytes per logical rank KV page across all CSA Sparse MLA layers."""
    mla_layers = sum(1 for kind in layer_types if kind == "csa_mla")
    return mla_layers * (PAGE_RECORDS * LATENT_RECORD_BYTES + 64 * 132)


@dataclass
class Ling33Pool:
    """Allocated continuation state + paged KV/index pool for one Ling-3.3-flash rank."""

    layout: StateLayout
    backing: torch.Tensor
    pages: dict[str, torch.Tensor]
    decoder: DecoderState
    dspark: DSparkState | None
    last_hidden: torch.Tensor
    consumed_tokens: torch.Tensor
    mrope_delta: torch.Tensor
    page_capacity: int
    page_bytes: int
    memory_capacity: torch.Tensor
    _base: StateStorage

    @property
    def slots(self) -> int:
        return int(self.backing.shape[0])

    def region(self, name: str) -> torch.Tensor:
        return self._base.region(name)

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
        dspark: bool = False,
        dspark_layers: int = 3,
        dspark_swa_window: int = 2048,
        dspark_kv_dim: int = 576,
        dspark_taps: int = 3,
        num_heads: int = 64,
        head_dim: int = 128,
        hidden_size: int = 4096,
        multimodal: bool = False,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        virtual=None,
    ) -> Ling33Pool:
        if type(pages) is not int or pages <= 0:
            raise ValueError("Ling33Pool requires positive page capacity")
        layout = continuation_layout(
            layer_types,
            world_size,
            dspark=dspark,
            dspark_layers=dspark_layers,
            dspark_swa_window=dspark_swa_window,
            dspark_kv_dim=dspark_kv_dim,
            dspark_taps=dspark_taps,
            num_heads=num_heads,
            head_dim=head_dim,
            hidden_size=hidden_size,
            multimodal=multimodal,
        )
        base = StateStorage.allocate(
            layout,
            slots,
            device,
            storage=storage,
            maximum_slots=maximum_rows,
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
                        base.region(f"layer{index}.convolution"),
                        base.region(f"layer{index}.recurrent"),
                    )
                )
            else:
                latent = alloc_pages(
                    f"kv-{index}-latent", (4, 64, LATENT_RECORD_BYTES), torch.uint8
                )
                idx_cache = alloc_pages(
                    f"kv-{index}-index", (64, 132), torch.uint8, pin=True
                )
                page_map[f"cache.{index}.latent"] = latent
                page_map[f"cache.{index}.index"] = idx_cache
                layer_states.append(
                    MLAState(
                        cache=latent.view(-1, 64, LATENT_RECORD_BYTES),
                        index=CSAIndexState(
                            cache=idx_cache,
                            tail=base.region(f"layer{index}.index_tail"),
                            tail_positions=base.region(f"layer{index}.index_tail_pos"),
                        ),
                    )
                )

        dspark_state = (
            DSparkState(
                swa_latent=base.region("draft.swa_latent"),
                target_hidden=base.region("draft.target_hidden"),
            )
            if dspark
            else None
        )
        per_page = page_bytes(layer_types)
        base.memory_capacity[1] = pages
        return cls(
            layout=layout,
            backing=base.backing,
            pages=page_map,
            decoder=DecoderState(layers=tuple(layer_states)),
            dspark=dspark_state,
            last_hidden=base.region("last_hidden"),
            consumed_tokens=base.region("consumed_tokens"),
            mrope_delta=base.region("mrope_delta"),
            page_capacity=pages,
            page_bytes=per_page,
            memory_capacity=base.memory_capacity,
            _base=base,
        )
