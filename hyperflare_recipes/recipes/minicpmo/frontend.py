# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verified tokenizer, end-of-sequence IDs, and message-boundary chat template assets for MiniCPM-o 5.5."""

from __future__ import annotations

from pathlib import Path

from hyperflare_recipes.components.frontend_assets import (
    resolve_snapshot_eos_token_ids,
    verified_chat_template_asset,
    verified_chat_template_patch,
    verified_file_asset,
)

PATCH_PATH = Path(__file__).with_name("assets") / "chat_template.patch.json"


def chat_template_patch(source: bytes) -> Path:
    """Return the bundled boundary patch matching the checkpoint template SHA-256."""
    return verified_chat_template_patch(source, PATCH_PATH, label="MiniCPM-o 5.5")


def chat_template_asset(snapshot: Path) -> dict[str, str]:
    """Load and annotate ``chat_template.jinja`` with root-level closed-turn boundary marks."""
    return verified_chat_template_asset(snapshot, PATCH_PATH, label="MiniCPM-o 5.5")


def runtime_assets(snapshot: Path) -> dict[str, dict[str, str]]:
    """Return verified tokenizer and annotated chat template descriptors for Helios."""
    snapshot_dir = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(snapshot_dir / "tokenizer.json"),
        "chat_template": chat_template_asset(snapshot_dir),
    }


def resolve_eos_token_ids(snapshot: Path, model_config) -> list[int]:
    """Collect deduplicated end-of-sequence token IDs including spoken-turn ``<|tts_eos|>``."""
    return resolve_snapshot_eos_token_ids(
        snapshot,
        model_config.text.get("eos_token_id"),
        extra_eos_tokens=("<|tts_eos|>",),
    )
