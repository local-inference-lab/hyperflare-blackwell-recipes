# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared compressed pages and complete per-request continuation state."""

from dataclasses import dataclass

import torch

from ignition.components.state import StateLayout
from hyperflare_recipes.components.paged_state import PagedStateStorage

PAGE_TOKENS = 128
SWA_RECORD_BYTES = 528
COMPRESSED_RECORD_BYTES = 288
INDEX_RECORD_BYTES = 68
INTERLEAVED_KV_SLAB_NAME = "kv_pages"
INTERLEAVED_KV_PLANE_ALIGNMENT = 256


@dataclass(frozen=True)
class PagePlaneLayout:
    """Byte offset and size of one compressed KV plane inside a shared page slab."""

    name: str
    offset: int
    nbytes: int


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def page_specs(config):
    """One logical page covers the same token span in every source region."""
    for source in config.sources:
        records = source.records(PAGE_TOKENS)
        yield f"layer{source.layer}.latent_page", (records * COMPRESSED_RECORD_BYTES,)
        yield f"layer{source.layer}.index_page", (records * INDEX_RECORD_BYTES,)


def interleaved_page_layout(config) -> tuple[tuple[PagePlaneLayout, ...], int]:
    """Pack all compressed KV planes into one 256B-aligned per-page row."""
    planes = []
    offset = 0
    for name, shape in page_specs(config):
        nbytes = shape[0]
        offset = _align_up(offset, INTERLEAVED_KV_PLANE_ALIGNMENT)
        planes.append(PagePlaneLayout(name=name, offset=offset, nbytes=nbytes))
        offset += nbytes
    return tuple(planes), _align_up(offset, INTERLEAVED_KV_PLANE_ALIGNMENT)


def page_bytes(config, *, interleaved_kv_pages=False):
    if interleaved_kv_pages:
        _, stride = interleaved_page_layout(config)
        return stride
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(config, *, dspark=False, dfly2=False, interleaved_kv_pages=False):
    if dspark and dfly2:
        raise ValueError("continuation layout cannot enable both DSpark and DFly2 regions")
    if type(interleaved_kv_pages) is not bool:
        raise TypeError("interleaved_kv_pages must be a boolean")
    regions = [(f"layer{i}.window", (config.text["sliding_window"] * SWA_RECORD_BYTES,), torch.uint8)
               for i in range(config.layers)]
    for source in config.sources:
        if source.ratio == 2:
            regions.extend((
                (f"layer{source.layer}.pending_values", (512,), torch.float32),
                (f"layer{source.layer}.pending_gates", (512,), torch.float32),
                (f"layer{source.layer}.pending_position", (1,), torch.int64),
            ))
    if interleaved_kv_pages:
        _, slab_bytes = interleaved_page_layout(config)
        regions.append((INTERLEAVED_KV_SLAB_NAME, (slab_bytes,), torch.uint8))
    else:
        regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config))
    if dspark:
        regions.extend((f"draft{i}.window", (128 * SWA_RECORD_BYTES,), torch.uint8)
                       for i in range(config.draft.layers))
    elif dfly2:
        regions.extend((f"draft_index{i}", (config.draft.index_topk,), torch.int32)
                       for i in range(len(config.draft.target_index_layers)))
    regions.extend((
        ("last_hidden", (config.text["hidden_size"],), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
        ("engram_history", (3,), torch.int64),
    ))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    config: object
    kv_slab: torch.Tensor | None = None
    page_planes: tuple[PagePlaneLayout, ...] = ()

    @classmethod
    def allocate(cls, config, slots, pages, device, *, storage=None, maximum_pages=None, maximum_rows=None,
                 backed_slots=None, dspark=False, dfly2=False, interleaved_kv_pages=False):
        """Allocate continuation rows and compressed KV page backing.

        When ``interleaved_kv_pages=True``, ``pool.pages`` remains keyed by the
        eight logical plane names (``layer{L}.{latent,index}_page``) as strided
        views into ``pool.kv_slab``, while ``pool.layout`` exposes only the
        single physical slab region ``INTERLEAVED_KV_SLAB_NAME`` (``"kv_pages"``).
        Callers that pair tensors with ``pool.layout.region(name)`` must iterate
        ``pool.partial_pages()`` rather than ``pool.pages``.
        """
        if type(interleaved_kv_pages) is not bool:
            raise TypeError("interleaved_kv_pages must be a boolean")
        layout = continuation_layout(
            config, dspark=dspark, dfly2=dfly2, interleaved_kv_pages=interleaved_kv_pages,
        )
        if interleaved_kv_pages:
            planes, slab_bytes = interleaved_page_layout(config)
            backing = PagedStateStorage.allocate(
                layout, ((INTERLEAVED_KV_SLAB_NAME, (slab_bytes,)),),
                slots, pages, device, storage=storage, maximum_pages=maximum_pages, maximum_rows=maximum_rows,
                backed_slots=backed_slots,
            )
            kv_slab = backing.pages[INTERLEAVED_KV_SLAB_NAME]
            plane_views = {
                plane.name: kv_slab[:, plane.offset : plane.offset + plane.nbytes]
                for plane in planes
            }
            return cls(backing.backing, backing.layout, backing.memory_capacity,
                       plane_views, backing.reserved_backing, config,
                       kv_slab=kv_slab, page_planes=planes)
        backing = PagedStateStorage.allocate(layout, page_specs(config),
            slots, pages, device, storage=storage, maximum_pages=maximum_pages, maximum_rows=maximum_rows,
            backed_slots=backed_slots)
        return cls(backing.backing, backing.layout, backing.memory_capacity,
                   backing.pages, backing.reserved_backing, config)

    def partial_pages(self):
        """Return ``(layout_region_name, storage_tensor)`` pairs for snapshot transfer.

        In interleaved mode this yields only ``(INTERLEAVED_KV_SLAB_NAME, self.kv_slab)``,
        matching ``self.layout.region(INTERLEAVED_KV_SLAB_NAME)`` instead of the
        eight logical plane names in ``self.pages``.
        """
        if self.kv_slab is not None:
            return ((INTERLEAVED_KV_SLAB_NAME, self.kv_slab),)
        return super().partial_pages()

    def clear_for_preparation(self):
        if self.kv_slab is not None:
            self.backing[:int(self.memory_capacity[0].item())].zero_()
            self.kv_slab[:int(self.memory_capacity[1].item())].zero_()
            return
        super().clear_for_preparation()

    def window(self, layer, *, draft=False):
        """Expose the reserved row extent to cache writers; admission bounds physical rows."""
        return self.reserved_region(f"{'draft' if draft else 'layer'}{layer}.window")

    def draft_index(self, ordinal):
        return self.region(f"draft_index{ordinal}")


def supports_interleaved_kv_pages() -> bool:
    """Return True when the installed b12x build supports strided interleaved KV slabs."""
    from hyperflare_recipes.components.compressed_mla import supports_strided_kv_pages

    return supports_strided_kv_pages()


def require_interleaved_kv_pages_support(error_cls=RuntimeError) -> None:
    """Raise ``error_cls`` when the installed b12x build lacks strided interleaved KV support."""
    if not supports_interleaved_kv_pages():
        raise error_cls(
            "--interleaved-kv-pages requires a b12x build with strided interleaved KV slab support"
        )
