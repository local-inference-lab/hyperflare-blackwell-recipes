# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Annotate a Qwen dense checkpoint chat template with the bundled patch matching its digest."""

import hashlib
import json
from pathlib import Path

from ignition.preparation.frontend import annotated_template_asset

PATCHES = (
    Path(__file__).parents[1] / "qwen38" / "assets" / "chat_template.patch.json",
    Path(__file__).with_name("assets") / "chat_template.qwen35.patch.json",
    Path(__file__).with_name("assets") / "chat_template.qwen35_08b.patch.json",
)


def chat_template_patch(source: bytes) -> Path:
    """Return the bundled patch whose pinned source digest matches ``source``."""
    digest = hashlib.sha256(source).hexdigest()
    for path in PATCHES:
        if json.loads(path.read_text())["source_sha256"] == digest:
            return path
    raise ValueError(
        f"checkpoint chat template does not match any bundled Qwen dense patch (sha256={digest})"
    )


def chat_template_asset(snapshot):
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    return annotated_template_asset(source, chat_template_patch(source))
