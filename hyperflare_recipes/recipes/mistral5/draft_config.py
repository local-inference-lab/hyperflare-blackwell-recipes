# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DFlash2-v12 draft checkpoint geometry, config normalization, and tap resolution for Mistral 5 Nano."""

from __future__ import annotations

import json
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from .config import blocks_of_sublayers

DRAFT_DIRECTORY = "dflash2"
REPOSITORY = "andginja/NemoChonk-Nano-95B-A7B-DFlash2-v12"
REVISION = "4afc550a34ad3ccc8af2ae3c1f937b8ce724abbf"
WEIGHT_BYTES = 1_119_685_920

EXPECTED: dict[str, Any] = {
    "hidden_size": 3072,
    "intermediate_size": 6144,
    "num_hidden_layers": 5,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 262144,
    "num_target_layers": 72,
    "rms_norm_eps": 1e-6,
    "sliding_window": 2048,
    "is_causal": True,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "dflash_config": {
        "block_size": 16,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 32,
        "mask_token_id": 999,
        "tap_mode": "readout",
        "target_layer_ids": [5, 21, 39, 57, 72],
    },
}

_QWEN3_OMITTED_DEFAULTS: dict[str, Any] = {
    "hidden_act": "silu",
    "dtype": "bfloat16",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "tie_word_embeddings": False,
}


def normalize_dflash2_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize DFlash2-v12 config.json to the schema expected by DFlash2Config.from_dict."""
    normalized = deepcopy(raw)
    options = normalized.get("dflash_config")
    if not isinstance(options, dict):
        raise ValueError("DFlash2 checkpoint requires a dflash_config mapping")
    if options.get("tap_mode") != "readout":
        raise ValueError(
            f"Mistral 5 DFlash2 requires dflash_config.tap_mode='readout', got {options.get('tap_mode')!r}"
        )
    if "rope_parameters" not in normalized and "rope_theta" in normalized:
        theta = normalized["rope_theta"]
        if isinstance(theta, bool) or not isinstance(theta, (int, float)) or float(theta) <= 0:
            raise ValueError(f"DFlash2 rope_theta must be a positive number, got {theta!r}")
        normalized["rope_parameters"] = {
            "rope_type": "default",
            "rope_theta": float(theta),
        }
    for key, default in _QWEN3_OMITTED_DEFAULTS.items():
        if key not in normalized:
            normalized[key] = default
    return normalized


def resolve_dflash2_taps(
    pattern: str,
    target_layer_ids: Sequence[int],
) -> tuple[dict[int, int], int | None]:
    """Map sublayer ``tap_mode='readout'`` indices to fused Mistral 5 block indices and final readout slot.

    For NemoChonk Nano's 72-sublayer pattern, ``[5, 21, 39, 57, 72]`` maps to
    ``({3: 0, 12: 1, 22: 2, 32: 3}, 4)`` where each interior entry captures the
    normalized mixer input of that block and ``len(pattern)`` captures the final
    readout hidden state feeding ``lm_head``.
    """
    blocks = blocks_of_sublayers(pattern)
    n_sublayers = len(pattern)
    taps = list(target_layer_ids)
    if not taps:
        raise ValueError("DFlash2 target_layer_ids must be non-empty")
    if any(type(tap) is not int or not 0 <= tap <= n_sublayers for tap in taps):
        raise ValueError(
            f"DFlash2 target_layer_ids must be integers in [0, {n_sublayers}], got {taps!r}"
        )
    if taps != sorted(set(taps)):
        raise ValueError(f"DFlash2 target_layer_ids must be strictly ascending, got {taps!r}")

    block_tap_slots: dict[int, int] = {}
    final_tap_slot: int | None = None
    for slot, tap in enumerate(taps):
        if tap == n_sublayers:
            final_tap_slot = slot
            continue
        symbol = pattern[tap]
        if symbol not in ("M", "*"):
            raise ValueError(
                f"DFlash2 tap_mode='readout' tap {tap} selects FFN sublayer {symbol!r}; "
                "expected a mixer sublayer ('M' or '*') or final readout "
                f"{n_sublayers}"
            )
        block_idx = blocks[tap]
        if block_idx in block_tap_slots:
            raise ValueError(f"DFlash2 target_layer_ids maps multiple taps to fused block {block_idx}")
        block_tap_slots[block_idx] = slot
    return block_tap_slots, final_tap_slot


def resolve_draft_snapshot(
    snapshot: Path | str | None = None,
    *,
    draft_model: Path | str | None = None,
    cache_dir: Path | str | None = None,
    rank: int = 0,
    hosts: tuple[str, ...] | None = None,
    draft_snapshot: Path | str | None = None,
    expect_local_subdir: bool = False,
    allow_sharded: bool = False,
) -> Path:
    """Resolve a pinned Mistral 5 DFlash2 draft snapshot using the shared multi-host resolver."""
    from hyperflare_recipes.components.draft_snapshot import (
        SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
        has_draft_checkpoint_files,
    )
    from hyperflare_recipes.components.draft_snapshot import (
        resolve_draft_snapshot as resolve_shared,
    )

    repository = REPOSITORY
    revision = REVISION
    local_subdir = None if snapshot is None else Path(snapshot).expanduser().resolve() / DRAFT_DIRECTORY
    if draft_model is not None:
        candidate = Path(draft_model).expanduser()
        if candidate.is_dir() and has_draft_checkpoint_files(candidate, allow_sharded=allow_sharded):
            return resolve_shared(
                candidate.resolve(),
                repository=repository,
                revision=revision,
                rank=rank,
                hosts=hosts,
                cache_dir=cache_dir,
                allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
                allow_sharded=allow_sharded,
                local_subdir=candidate.resolve(),
                expect_local_subdir=True,
            )
        repository = str(draft_model)
    if rank == 0 and local_subdir is not None and has_draft_checkpoint_files(local_subdir, allow_sharded=allow_sharded):
        return local_subdir
    if draft_model is None and rank == 0:
        from huggingface_hub import snapshot_download

        initial = Path(
            snapshot_download(
                repository,
                revision=revision,
                cache_dir=None if cache_dir is None else str(cache_dir),
                allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            )
        )
    elif rank == 0:
        from huggingface_hub import snapshot_download

        initial = Path(
            snapshot_download(
                repository,
                revision=revision if repository == REPOSITORY else None,
                cache_dir=None if cache_dir is None else str(cache_dir),
                allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            )
        )
    else:
        initial = Path(draft_snapshot) if draft_snapshot is not None else (Path(snapshot) if snapshot is not None else Path("."))
    return resolve_shared(
        initial,
        repository=repository,
        revision=revision,
        rank=rank,
        hosts=hosts,
        cache_dir=cache_dir,
        allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
        allow_sharded=allow_sharded,
        local_subdir=local_subdir,
        expect_local_subdir=expect_local_subdir,
    )


def load(snapshot: Path | str):
    """Load and validate a Mistral 5 Nano DFlash2-v12 draft configuration."""
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

    raw = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
    normalized = normalize_dflash2_config(raw)
    return DFlash2Config.from_dict(
        normalized,
        target_hidden=EXPECTED["hidden_size"],
        target_vocabulary=EXPECTED["vocab_size"],
        target_layers=EXPECTED["num_target_layers"],
        expected=EXPECTED,
        allow_final_norm_tap=True,
    )


__all__ = [
    "DRAFT_DIRECTORY",
    "EXPECTED",
    "REPOSITORY",
    "REVISION",
    "WEIGHT_BYTES",
    "load",
    "normalize_dflash2_config",
    "resolve_dflash2_taps",
    "resolve_draft_snapshot",
]
