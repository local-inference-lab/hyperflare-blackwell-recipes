# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lightweight torch-free topology admission predicates for GLM-5.4 TP=4 pure DCP=4."""

from __future__ import annotations

DCP_DEGREE = 4


def dcp_topology_error(
    *,
    world_size: int | None,
    multi_host: bool = False,
    gpus=(),
    paged_swa: bool = False,
) -> str | None:
    """Return an admission error message when a topology cannot run GLM-5.4 TP=4 pure DCP=4."""
    for gpu in gpus:
        cap = getattr(gpu, "capability", None)
        if cap is None:
            continue
        if cap == (10, 3):
            return (
                "GLM-5.4 --dcp is not supported on SM103 topologies "
                "(Sm103SparseIndexer does not emit DCP merge scores)"
            )
        if cap == (12, 1):
            return "GLM-5.4 --dcp is not supported on SM121 integrated topologies"
        if cap != (12, 0):
            return f"GLM-5.4 --dcp requires SM120 GPUs (got SM{cap[0] * 10 + cap[1]})"
    if multi_host:
        return "GLM-5.4 --dcp currently requires a single-host PCIe TP=4 topology"
    if paged_swa:
        return "GLM-5.4 --dcp requires ring cycle-1 SWA (incompatible with --paged-swa)"
    if world_size is not None and world_size != DCP_DEGREE:
        return f"GLM-5.4 --dcp requires TP={DCP_DEGREE} (got world_size={world_size})"
    return None
