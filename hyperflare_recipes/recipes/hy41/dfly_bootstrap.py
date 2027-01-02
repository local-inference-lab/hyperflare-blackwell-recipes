# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DFly2.1 draft shard resolution and weight bring-up for the hy41 preparation path."""

from __future__ import annotations

from pathlib import Path

import torch

from .dfly import DEFAULT_GEOMETRY
from .dfly_gpu import DFlyDraftWeights
from .dfly_spec import DFlySpeculationPreparation
from .dfly_weights import DFLY_SHARD_FILE, load_dfly_weights

__all__ = ["build_speculation", "prepare_dfly_weights", "resolve_dfly_shard"]


def resolve_dfly_shard(draft_checkpoint: str | None) -> Path:
    """Return the DFly2.1 companion shard path resolved from the declared draft checkpoint."""
    if not draft_checkpoint:
        raise ValueError(
            "Hy4.1-flash DFly2.1 speculation requires the companion shard; the "
            f"preparation plan resolved no draft checkpoint for {DFLY_SHARD_FILE}"
        )
    path = Path(draft_checkpoint)
    if path.is_dir():
        path = path / DFLY_SHARD_FILE
    if not path.is_file():
        raise FileNotFoundError(f"DFly2.1 shard not found: {path}")
    return path


def prepare_dfly_weights(draft_checkpoint, model_config, weights, pool, device, *, progress=None) -> DFlyDraftWeights:
    """Load the DFly2.1 draft shard and build the draft weight bundle."""
    del progress
    path = resolve_dfly_shard(draft_checkpoint)
    draft_cfg = model_config.draft
    if draft_cfg is None:
        raise ValueError("Hy4.1-flash DFly2.1 preparation requires dfly_* config fields")
    draft = load_dfly_weights(path, config=draft_cfg, device=device)
    # The continuation draft_index regions carry logical selections; the draft head
    # reads the 5 anchor layers' saved selections (shape [layers, topk]).
    topk = int(draft_cfg.target_index_topk)
    layers_n = int(draft_cfg.layers)
    draft_index = torch.full((layers_n, topk), -1, dtype=torch.int64, device=device)
    bundle = DFlyDraftWeights(
        config=model_config, draft=draft, embed_tokens=weights.embed_tokens, lm_head=weights.lm_head,
        last_hidden=pool.last_hidden, draft_index=draft_index, geometry=DEFAULT_GEOMETRY)
    return bundle


def build_speculation(draft_weights: DFlyDraftWeights, weights, tables, pool, requests, inputs,
                      scratch, completion, frame, sequence, *, session, workspace, draft_tokens,
                      page_tokens, shared_expert_overlap=False):
    """Create the DFly2.1 speculative-round owner consumed by ``PreparedParallelDraftRound``."""
    collectives = dict(runtime=None, vocabulary_runtime=None, coordinator=None)
    return DFlySpeculationPreparation(
        weights, tables, pool, requests, inputs, scratch, draft_weights=draft_weights,
        completion=completion, frame=frame, sequence=sequence, session=session,
        workspace=workspace, collectives=collectives, draft_tokens=draft_tokens,
        page_tokens=page_tokens, shared_expert_overlap=shared_expert_overlap)
