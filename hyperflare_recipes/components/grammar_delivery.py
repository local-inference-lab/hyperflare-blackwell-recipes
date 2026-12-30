# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared recipe helper for allocating and binding asynchronous grammar delivery."""

from __future__ import annotations

from ignition.components.grammar_delivery import GrammarDeliveryState


def resolve_grammar_delivery(requests, grammar_delivery=None, *, enabled: bool = True):
    """Resolve tri-state grammar delivery binding (``False`` opts out, ``None`` inherits ``requests``)."""
    if not enabled or grammar_delivery is False:
        return None
    if grammar_delivery is None:
        return getattr(requests, "grammar_delivery", None)
    return grammar_delivery


def recipe_max_packed_rows(capacity: int, config, *, min_packed_rows: int = 0) -> int:
    """Derive the maximum packed verification row count across a recipe's shape catalogs."""
    max_rows = max(int(capacity), int(min_packed_rows))
    round_shapes = getattr(config, "speculative_round_shapes", None)
    if round_shapes is not None:
        for shape in round_shapes:
            rows = int(shape[2]) if len(shape) >= 3 else int(shape[0]) * int(shape[1])
            if rows > max_rows:
                max_rows = rows
    else:
        for shape in getattr(config, "speculative_shapes", None) or ():
            rows = int(shape[2]) if len(shape) >= 3 else int(shape[0]) * int(shape[1])
            if rows > max_rows:
                max_rows = rows
    for attr in (
        "packed_speculative_shapes",
        "packed_speculative_depth_shapes",
        "packed_speculative_round_shapes",
    ):
        if attr == "packed_speculative_depth_shapes" and not getattr(config, "packed_speculative_depths", True):
            continue
        for shape in getattr(config, attr, None) or ():
            rows = int(shape[-1])
            if rows > max_rows:
                max_rows = rows
    return max_rows


def grammar_delivery_enabled(*, shard=None) -> bool:
    """Return whether this rank attaches asynchronous grammar delivery.

    Helios supports ``Execution.grammar_delivery`` on single-rank cores,
    single-host multi-rank tensor-parallel cores (up to 16 local ranks sharing
    one coordinator worker and portable mapped-host staging), and multi-host
    tensor-parallel cores (rank 0 evaluates grammars and replicates compact
    masks to peer ranks). Every tensor-parallel rank attaches an identical
    descriptor so cross-rank manifest validation succeeds.
    """
    if shard is not None and int(shard.world_size) < 1:
        raise ValueError(f"grammar_delivery requires shard.world_size >= 1, got {shard.world_size!r}")
    return True


def attach_recipe_grammar_delivery(
    requests,
    config,
    completion,
    *,
    frame=None,
    timings=None,
    readiness_interval: int | None = None,
    min_packed_rows: int = 0,
    shard=None,
) -> GrammarDeliveryState:
    """Allocate and bind ``GrammarDeliveryState`` sized to a recipe's graph catalog.

    Derives ``max_packed_rows`` from the recipe's speculative round and packed shape
    catalogs plus request capacity, and ``commit_token_capacity`` from
    ``completion.token_capacity`` so exported manifests never under-size packed
    grammar buffers. Every rank in a single-rank, single-host TP, or multi-host
    TP topology attaches the same ``Execution.grammar_delivery`` descriptor so
    Helios's cross-rank topology check agrees across ranks.
    """
    grammar_delivery_enabled(shard=shard)
    max_rows = recipe_max_packed_rows(requests.capacity, config, min_packed_rows=min_packed_rows)
    return GrammarDeliveryState.attach(
        requests,
        max_packed_rows=max_rows,
        commit_token_capacity=int(completion.token_capacity),
        frame=frame,
        timings=timings,
        readiness_interval=readiness_interval,
    )
