# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Annotate and verify frontend assets for Ling-3.3-flash checkpoints."""

from __future__ import annotations

from pathlib import Path

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.frontend import annotated_template_asset

ASSETS = Path(__file__).with_name("assets")


def chat_template_asset(snapshot: str | Path, *, cache_dir=None) -> dict[str, str]:
    """Return the message-boundary-annotated chat template asset for a Ling-3.3-flash snapshot."""
    del cache_dir
    template_path = Path(snapshot) / "chat_template.jinja"
    if not template_path.is_file():
        raise FileNotFoundError(
            f"Ling-3.3-flash snapshot is missing chat_template.jinja: {template_path}"
        )
    return annotated_template_asset(
        template_path.read_bytes(), ASSETS / "chat_template.patch.json"
    )


def runtime_assets(
    snapshot: str | Path, *, cache_dir=None
) -> dict[str, dict[str, str]]:
    """Return verified tokenizer and annotated chat template descriptors for native core export."""
    root = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(root / "tokenizer.json"),
        "chat_template": chat_template_asset(root, cache_dir=cache_dir),
    }
