# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Annotate the Hy4.1 chat template with message-boundary marks for Helios."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ignition.preparation.frontend import annotated_template_asset

ASSETS = Path(__file__).with_name("assets")
# Two accepted source digests: the upstream Xylolabs template and the local copy
# carrying the xhigh->high reasoning_effort alias.
PATCH_FILES = ("chat_template.patch.json", "chat_template.xhigh.patch.json")


def chat_template_asset(snapshot):
    """Return the marked template for a Hy4.1 checkpoint snapshot (fail-closed)."""
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    for name in PATCH_FILES:
        path = ASSETS / name
        import json
        if json.loads(path.read_text())["source_sha256"] == digest:
            return annotated_template_asset(source, path)
    raise ValueError(
        f"Hy4.1 chat_template.jinja (sha256 {digest}) matches neither bundled patch: "
        f"{', '.join(PATCH_FILES)}")
