# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Resolve and annotate pinned GLM-5.3 NVFP4 chat templates for Helios."""

from __future__ import annotations

from pathlib import Path

from ignition.preparation.frontend import annotated_template_asset

ASSETS = Path(__file__).with_name("assets")


def chat_template_asset(snapshot: str | Path, *, cache_dir: Path | None = None) -> dict[str, str]:
    """Return the exact-source annotated ``{"text": ..., "sha256": ...}`` for a GLM-5.3 NVFP4 checkpoint.

    Fails closed if ``chat_template.jinja`` is missing or does not match the pinned
    patch digest under ``recipes/glm5/assets/``.
    """
    del cache_dir
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    return annotated_template_asset(source, ASSETS / "chat_template.patch.json")
