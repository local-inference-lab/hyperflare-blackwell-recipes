# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash single-card token budget with optional two-tier host KV spill."""

from __future__ import annotations

from dataclasses import dataclass

from ignition import planning

from .config import PAGE_TOKENS, page_bytes

__all__ = ["Hy41TokenBudget", "token_budget"]

# Minimum headroom Inductor/Ignition reserves before weights, graphs, and pages.
_DEFAULT_HEADROOM_BYTES = 1 << 30


@dataclass(frozen=True)
class Hy41TokenBudget:
    """Device page capacity for one single-GPU Hy4.1-flash core and host KV spill."""

    free_bytes: int
    concurrency: int
    context: int
    weights_bytes: int
    graph_bytes: int
    live_bytes: int
    headroom_bytes: int
    page_bytes: int
    page_tokens: int
    needed_pages: int
    device_pages: int
    device_tokens: int
    host_spill_pages: int
    host_spill_bytes: int
    fits: bool

    @property
    def fixed_bytes(self) -> int:
        return self.weights_bytes + self.graph_bytes + self.live_bytes + self.headroom_bytes

    @property
    def device_pages_bytes(self) -> int:
        return self.device_pages * self.page_bytes

    def to_dict(self) -> dict:
        return {
            "free_bytes": self.free_bytes,
            "concurrency": self.concurrency,
            "context": self.context,
            "weights_bytes": self.weights_bytes,
            "graph_bytes": self.graph_bytes,
            "live_bytes": self.live_bytes,
            "headroom_bytes": self.headroom_bytes,
            "fixed_bytes": self.fixed_bytes,
            "page_bytes": self.page_bytes,
            "page_tokens": self.page_tokens,
            "needed_pages": self.needed_pages,
            "device_pages": self.device_pages,
            "device_tokens": self.device_tokens,
            "host_spill_pages": self.host_spill_pages,
            "host_spill_bytes": self.host_spill_bytes,
        }


def token_budget(free_bytes: int, *, concurrency: int = 4, context: int | None = None,
                 reserve_bytes: int = 0) -> Hy41TokenBudget:
    """Size one GPU's resident pages, and the pages a full context spills to host VMM.

    Uses the registered recipe's weights/graph/row costs through ``ignition.planning.fit``:
    ``device_pages`` is what fits in VRAM after 1 GiB headroom; the remaining pages
    for ``context`` are the host-VMM spill that ``flare run --kv-cache-extend`` backs
    outside VRAM.
    """
    from dataclasses import replace

    from .recipe import RECIPE

    if not isinstance(free_bytes, int) or free_bytes < 0:
        raise ValueError("free_bytes must be a nonnegative integer")
    if concurrency < 1 or concurrency > RECIPE.parameters.max_concurrency_limit:
        raise ValueError(f"concurrency must be 1 through {RECIPE.parameters.max_concurrency_limit}")
    target_context = RECIPE.context if context is None else context
    if target_context % PAGE_TOKENS or target_context < PAGE_TOKENS:
        raise ValueError(f"context must be a positive multiple of {PAGE_TOKENS}")
    gpu = planning.Gpu(0, "RTX PRO 6000 Blackwell", "GPU-0", free_bytes, free_bytes, (12, 0))
    params = replace(RECIPE.parameters, max_concurrency=concurrency)
    plan = planning.fit(RECIPE, RECIPE.checkpoints[0], (gpu,), parameters=params, reserve_bytes=reserve_bytes)
    needed = target_context // PAGE_TOKENS
    spill_pages = max(0, needed - plan.pages)
    return Hy41TokenBudget(
        free_bytes=free_bytes,
        concurrency=concurrency,
        context=target_context,
        weights_bytes=plan.weights_bytes,
        graph_bytes=plan.graph_bytes,
        live_bytes=plan.live_bytes,
        headroom_bytes=plan.headroom_bytes,
        page_bytes=plan.costs.page_bytes,
        page_tokens=plan.page_tokens,
        needed_pages=needed,
        device_pages=plan.pages,
        device_tokens=min(target_context, plan.tokens),
        host_spill_pages=spill_pages,
        host_spill_bytes=spill_pages * page_bytes(),
        fits=plan.fits,
    )
