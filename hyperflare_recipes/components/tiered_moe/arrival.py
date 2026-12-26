# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Immutable expert bindings captured before transfer retirement."""

import torch

from .ops import _kernel_mod


@torch.library.custom_op("flare::tiered_moe_arrivals", mutates_args=("w13", "w2", "table"))
def _op_arrivals(
    meta: torch.Tensor,
    control: torch.Tensor,
    completions: torch.Tensor,
    count: torch.Tensor,
    active: list[torch.Tensor],
    unpack: torch.Tensor,
    offsets: torch.Tensor,
    rates: torch.Tensor,
    sizes: torch.Tensor,
    pool_bytes: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    pred_order_dep: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    table: torch.Tensor,
    layer: int,
    cache_dir: str,
    resident: torch.Tensor | None = None,
) -> None:
    del ids, weights, pred_order_dep
    _kernel_mod(cache_dir).tiered_moe_arrivals(
        meta, control, completions, count, *active, unpack, offsets, rates, sizes, pool_bytes,
        w13, w2, table, layer, resident,
    )


@_op_arrivals.register_fake
def _fake_arrivals(
    meta, control, completions, count, active, unpack, offsets, rates, sizes, pool_bytes,
    ids, weights, pred_order_dep, w13, w2, table, layer, cache_dir, resident=None,
) -> None:
    pass


def prepare_arrivals(rt, layer_handle, ids, weights, *, resident=None):
    """Snapshot demand before the wait can retire slots or rewrite the layer's ordinary bases."""
    experts = rt.config.num_experts
    w13 = torch.empty((experts, 2), dtype=torch.int64, device=ids.device)
    w2 = torch.empty((experts,), dtype=torch.int64, device=ids.device)
    table = torch.empty((experts, 8), dtype=torch.int64, device=ids.device)
    _op_arrivals(
        rt.dir_meta, rt.control_tensor, rt.device_completions, rt.active_count, rt._active_reads,
        rt.vram_slot_needs_unpack, rt.vram_slot_byte_off, rt.expert_rate_all, rt.rate_bytes,
        rt.trellis_pool_bytes, ids, weights, rt.feat_scratch, w13, w2, table, layer_handle, rt.cache_dir,
        resident,
    )
    return w13, w2, table
