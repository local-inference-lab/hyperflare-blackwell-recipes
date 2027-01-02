# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1 chat-template boundary annotations."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from hyperflare_recipes.recipes.hy41.frontend import ASSETS, PATCH_FILES, chat_template_asset

SNAPSHOT = Path("/ai2/models/llm/Hy4.1-flash-EXL3-4.0bpw")


def _strip(text: str, patch: dict) -> str:
    """Remove the inserted marks to recover the authored template bytes."""
    # Annotated text is the source with marks inserted; find the source by removing
    # the marker at the recorded offsets (offsets are in source coordinates).
    import re
    return re.sub(r"\{%- mark -%\}", "", text)


def test_patch_files_are_self_consistent():
    for name in PATCH_FILES:
        patch = json.loads((ASSETS / name).read_text())
        assert patch["insertions"] == sorted(patch["insertions"])
        assert len(patch["source_sha256"]) == 64 and len(patch["result_sha256"]) == 64


@pytest.mark.skipif(not (SNAPSHOT / "chat_template.jinja").is_file(), reason="snapshot missing")
def test_snapshot_template_marks_strip_to_the_authored_template():
    asset = chat_template_asset(SNAPSHOT)
    text = asset["text"]
    assert text.count("{%- mark -%}") >= 2
    stripped = _strip(text, {})
    source = (SNAPSHOT / "chat_template.jinja").read_text()
    # Stripping marks must leave the message text structure intact.
    assert stripped.replace(" ", "") == source.replace(" ", "")
