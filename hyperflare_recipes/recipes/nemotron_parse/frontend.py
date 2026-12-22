# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-3.5-Parse Helios frontend configuration, image spec, and TokenSegments template."""

from __future__ import annotations

from pathlib import Path

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import ImageProcessorSpec, prepare_frontend, verified_text_asset

from .config import EOS_TOKEN_ID, IMAGE_TOKEN_ID

_CHAT_TEMPLATE_PATH = Path(__file__).resolve().parent / "assets" / "chat_template.jinja"


def nemotron_parse_image_spec() -> ImageProcessorSpec:
    """Helios `nemotron_parse` NaViT C-RADIOv4-SO400M image profile."""
    return ImageProcessorSpec(
        profile="nemotron_parse",
        label="NemotronParse",
        model_fields={"model_type": "nemotron_parse"},
        extract=lambda _image, _model: {},
    )


def frontend_contract(*, vision: bool = True) -> dict:
    """Helios FrontendContract for Nemotron-3.5-Parse (NoPE decoder, leading vision prefix)."""
    image_preparation = None
    image_layout = None
    if vision:
        image_preparation = getattr(p, "NEMOTRON_PARSE_IMAGE_PREPARATION", None)
        image_layout = getattr(p, "NEMOTRON_PARSE_IMAGE_LAYOUT", None)
        if image_preparation is None or image_layout is None:
            raise RuntimeError(
                "Nemotron-3.5-Parse vision contract requires Helios NEMOTRON_PARSE_IMAGE_PREPARATION "
                "and NEMOTRON_PARSE_IMAGE_LAYOUT protobuf definitions"
            )
    return dict(
        tools=None,
        reasoning=None,
        assistant_marker="<s>",
        message_end_markers=["</s>"],
        prefix_boundary=c.prefix_boundary(
            ["system", "developer"],
            append_role="user",
            minimum_messages=0,
            required_start="<s>",
            required_marker="</s>",
        ),
        rejected_tokens=[],
        position_dimensions=0,
        image_tokens=dict(feature_token=IMAGE_TOKEN_ID, span=None) if vision else None,
        image_preparation=image_preparation,
        image_layout=image_layout,
    )


def runtime_assets(snapshot: Path) -> dict[str, dict]:
    """Bundle `tokenizer.json` from snapshot and our TokenSegments `chat_template.jinja`."""
    snapshot = Path(snapshot)
    tok_path = snapshot / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"missing tokenizer.json in {snapshot}")
    template_text = _CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
    return {
        "tokenizer": verified_file_asset(tok_path),
        "chat_template": verified_text_asset(template_text),
    }


def prepare(snapshot: Path, *, vision: bool = True) -> dict:
    """Build serialized Helios FrontendSettings for Nemotron-3.5-Parse."""
    settings = prepare_frontend(
        snapshot,
        eos_token_ids=[EOS_TOKEN_ID],
        image_spec=nemotron_parse_image_spec() if vision else None,
    )
    # Use TokenSegments so prompt special tokens (`</s><s><predict_bbox>...`) encode with allow_special=true
    # and `<pad>` image placeholder is always placed before text tokens regardless of content part order.
    settings["template_encoding"] = int(p.TEMPLATE_TOKEN_SEGMENTS)
    return settings
