# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Annotate and verify frontend assets for GLM-5.4 checkpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.frontend import annotated_template_asset

ASSETS = Path(__file__).with_name("assets")
# SHA-256 of the official zai-org/GLM-5.4 chat_template.jinja.
ZAI_TEMPLATE_SHA256 = "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4"


def chat_template_asset(snapshot: str | Path, *, cache_dir=None) -> dict[str, str]:
    """Return the message-boundary-annotated chat template asset for a GLM-5.4 snapshot."""
    del cache_dir
    template_path = Path(snapshot) / "chat_template.jinja"
    if not template_path.is_file():
        raise FileNotFoundError(f"GLM-5.4 snapshot is missing chat_template.jinja: {template_path}")
    source = template_path.read_bytes()
    patch_name = (
        "chat_template.zai.patch.json"
        if hashlib.sha256(source).hexdigest() == ZAI_TEMPLATE_SHA256
        else "chat_template.patch.json"
    )
    return annotated_template_asset(source, ASSETS / patch_name)


def runtime_assets(snapshot: str | Path, *, cache_dir=None) -> dict[str, dict[str, str]]:
    """Return verified tokenizer and annotated chat template descriptors for native core export."""
    root = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(root / "tokenizer.json"),
        "chat_template": chat_template_asset(root, cache_dir=cache_dir),
    }
