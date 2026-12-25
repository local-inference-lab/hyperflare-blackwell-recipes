# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 frontend asset preparation (chat template, tokenizer, image & video settings)."""

from __future__ import annotations

import inspect
from pathlib import Path

from hyperflare_recipes.components.image_specs import GLM54_IMAGE_SPEC
from ignition.preparation import frontend as f
from ignition.preparation.frontend import annotated_template_asset, verified_file_asset

from .config import EOS_TOKEN_IDS
from .contract import VIDEO_SETTINGS

ASSETS = Path(__file__).with_name("assets")


def chat_template_asset(snapshot: Path | str) -> dict[str, str]:
    """Return the Helios-annotated (``{%- mark -%}``) GLM-5.4 chat template asset."""
    source = (Path(snapshot).resolve() / "chat_template.jinja").read_bytes()
    return annotated_template_asset(source, ASSETS / "chat_template.patch.json")


def runtime_assets(snapshot: Path | str) -> dict[str, dict[str, str]]:
    """Return verified tokenizer and mark-annotated chat-template asset records for core export."""
    root = Path(snapshot).resolve()
    return {
        "tokenizer": verified_file_asset(root / "tokenizer.json"),
        "chat_template": chat_template_asset(root),
    }


def prepare_glm54_frontend(snapshot: Path | str, *, vision: bool = True) -> dict:
    """Validate and bundle GLM-5.4 frontend assets including image and timestamped video settings."""
    root = Path(snapshot).resolve()
    kwargs: dict = {"eos_token_ids": EOS_TOKEN_IDS}
    if vision:
        kwargs["image_spec"] = GLM54_IMAGE_SPEC
        params = inspect.signature(f.prepare_frontend).parameters
        if "video_spec" in params:
            kwargs["video_spec"] = VIDEO_SETTINGS
        elif "video" in params:
            kwargs["video"] = VIDEO_SETTINGS
    return f.prepare_frontend(root, **kwargs)
