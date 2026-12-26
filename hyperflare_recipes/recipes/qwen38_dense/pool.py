# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-resident Gated DeltaNet histories and paged full-attention KV."""

import torch

from hyperflare_recipes.components.gated_delta import GDNState
from hyperflare_recipes.components.paged_batch import ROTARY_OFFSET
from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import PAGE_TOKENS


def _has_full_attention_draft(config) -> bool:
    return config.draft is not None and bool(getattr(config.draft, "is_full_attention", False))


def page_specs(config, *, mtp=False):
    size = PAGE_TOKENS * config.text["num_key_value_heads"] * config.text["head_dim"]
    for index, kind in enumerate(config.layers):
        if kind == "full_attention":
            for field in ("key", "value"):
                yield f"layer{index}.{field}", (size,)
    if mtp and _has_full_attention_draft(config):
        from hyperflare_recipes.components.dflash import draft_page_specs
        from hyperflare_recipes.components.parallel import TensorParallelShard

        yield from draft_page_specs(config.draft, TensorParallelShard(0, 1), page_tokens=PAGE_TOKENS)


def page_bytes(config, *, mtp=False):
    return sum(shape[0] for _, shape in page_specs(config, mtp=mtp))


def continuation_layout(config, *, mtp=False, verification_width=8, rotary_offset=False):
    """Continuation regions; ``rotary_offset`` adds a request's three-axis offset.

    A text-only preparation has no per-axis prompt positions, so every position
    is its token index and no continuation region stores an offset. The region
    exists only for a preparation that declares three-axis positions.
    """
    if type(verification_width) is not int or not 1 <= verification_width <= 16:
        raise ValueError("Qwen verification capacity must be an integer in [1,16]")
    if type(rotary_offset) is not bool:
        raise TypeError("rotary offset selection must be a boolean")
    regions = []
    for index, kind in enumerate(config.layers):
        if kind == "linear_attention":
            regions.extend(((f"layer{index}.convolution", (config.gdn_conv_dim, 2 + verification_width if mtp else 3), torch.bfloat16),
                            (f"layer{index}.recurrent", (config.gdn_value_heads, 128, 128), torch.float32)))
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config, mtp=mtp))
    if mtp and not _has_full_attention_draft(config):
        from hyperflare_recipes.components.dflash2_geometry import draft_context_specs
        from hyperflare_recipes.components.parallel import TensorParallelShard

        regions.extend(draft_context_specs(config.draft, TensorParallelShard(0, 1)))
    regions.extend((("last_hidden", (config.hidden,), torch.bfloat16),
                    ("consumed_tokens", (1,), torch.int64)))
    if rotary_offset:
        regions.append((ROTARY_OFFSET, (1,), torch.int64))
    # The layout declares which region its batch and draft rounds read for
    # per-row positions; a text-only layout declares none.
    return StateLayout.from_specs(regions,
        rotary_region=ROTARY_OFFSET if rotary_offset else None)


class ContinuationPool(PagedStateStorage):
    @classmethod
    def for_model(cls, config, slots, pages, device, *, mtp=False, verification_width=8,
                  rotary_offset=False, **kwargs):
        return cls.allocate(continuation_layout(config, mtp=mtp, verification_width=verification_width,
            rotary_offset=rotary_offset), page_specs(config, mtp=mtp), slots, pages, device, **kwargs)

    def partial_pages(self):
        return tuple(self.pages.items())

    def recurrent(self, layer):
        return GDNState(self.reserved_region(f"layer{layer}.convolution"),
                        self.reserved_region(f"layer{layer}.recurrent"))

    def attention(self, layer, config):
        shape = (-1, PAGE_TOKENS, config.text["num_key_value_heads"], config.text["head_dim"])
        prefix = f"layer{layer}"
        return tuple(self.pages[f"{prefix}.{field}"].view(torch.float8_e4m3fn).view(shape)
                     for field in ("key", "value"))

    def draft_attention(self, layer, config):
        attention = config.draft.attention
        prefix = f"draft{layer}"
        key_shape = (-1, PAGE_TOKENS, attention.kv_heads, attention.key_dim)
        value_shape = (-1, PAGE_TOKENS, attention.kv_heads, attention.value_dim)
        return (
            self.pages[f"{prefix}.key"].view(torch.float8_e4m3fn).view(key_shape),
            self.pages[f"{prefix}.value"].view(torch.float8_e4m3fn).view(value_shape),
        )
