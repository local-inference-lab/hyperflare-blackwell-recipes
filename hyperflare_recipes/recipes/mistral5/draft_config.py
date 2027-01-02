# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DFlash2-v12 draft checkpoint geometry, config normalization, and tap resolution for Mistral 5 Nano."""

from __future__ import annotations

import json
import os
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


def draft_source(draft_model: Path | str | None) -> tuple[str, str | None]:
    """Return ``(repository, revision)`` for a Hub DFlash2 draft model."""
    if draft_model is None or str(draft_model) == REPOSITORY:
        return REPOSITORY, REVISION
    return str(draft_model), None


def resolve_rank0_draft_snapshot(
    snapshot: Path | str,
    *,
    draft_model: Path | str | None = None,
    cache_dir: Path | str | None = None,
    allow_sharded: bool = False,
) -> tuple[Path, bool]:
    """Resolve ``(draft_snapshot, is_local)`` once on rank 0 before multi-host dispatch.

    Local filesystem paths (explicit ``--draft-model`` directories, or embedded
    ``snapshot/dflash2`` when ``--draft-model`` is omitted) return ``is_local=True``
    so remote peers resolve their matching local directory or fail fast instead of
    silently substituting a Hub download.
    """
    from hyperflare_recipes.components.draft_snapshot import (
        SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
        has_draft_checkpoint_files,
    )

    if draft_model is not None:
        raw = str(draft_model)
        candidate = Path(raw).expanduser()
        if candidate.is_dir():
            resolved = candidate.resolve()
            if not has_draft_checkpoint_files(resolved, allow_sharded=allow_sharded):
                raise FileNotFoundError(
                    f"local --draft-model directory is missing draft checkpoint files: {resolved}"
                )
            return resolved, True
        if raw.startswith(("/", ".", "~")) or os.sep in raw:
            raise FileNotFoundError(f"local --draft-model directory does not exist: {candidate}")
        repository, revision = draft_source(raw)
    else:
        embedded = Path(snapshot).expanduser().resolve() / DRAFT_DIRECTORY
        if has_draft_checkpoint_files(embedded, allow_sharded=allow_sharded):
            return embedded, True
        repository, revision = REPOSITORY, REVISION

    from huggingface_hub import snapshot_download

    downloaded = Path(
        snapshot_download(
            repository,
            revision=revision,
            cache_dir=None if cache_dir is None else str(cache_dir),
            allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
        )
    )
    return downloaded, False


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
    "draft_source",
    "load",
    "normalize_dflash2_config",
    "resolve_dflash2_taps",
    "resolve_rank0_draft_snapshot",
]
