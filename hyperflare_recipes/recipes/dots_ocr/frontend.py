# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dots.OCR frontend configuration, PatchMerge image settings, and bracketed template."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import prepare_frontend, verified_file_asset, verified_text_asset

from .config import (
    IMAGE_END_TOKEN_ID,
    IMAGE_START_TOKEN_ID,
    IMAGE_TOKEN_ID,
    MAX_PIXELS_CAP,
    VIDEO_TOKEN_ID,
)

# Matches dots-studio/dots.mocr/generation_config.json (`eos_token_id`:
# `<|endoftext|>`, `<|assistant|>`, `<|endofassistant|>`).
EOS_TOKEN_IDS = (151643, 151672, 151673)

FRONTEND = dict(
    tools=None,
    reasoning=None,
    assistant_marker="<|assistant|>",
    message_end_markers=["<|endofassistant|>"],
    prefix_boundary=c.prefix_boundary(
        ["system", "developer"],
        append_role="user",
        minimum_messages=0,
        required_start="<|system|>",
        required_marker="<|endofsystem|>",
    ),
    rejected_tokens=[VIDEO_TOKEN_ID],
    position_dimensions=0,
    image_tokens=dict(feature_token=IMAGE_TOKEN_ID, span=None),
    image_preparation=p.PATCH_MERGE_IMAGE_PREPARATION,
    image_layout=p.BRACKETED_IMAGE_LAYOUT,
)


def prepare(snapshot: Path, *, vision: bool = True, max_pixels: int = MAX_PIXELS_CAP) -> dict:
    snapshot = Path(snapshot)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    expected_tokens = {
        "<|endoftext|>": 151643,
        "<|imgpad|>": IMAGE_TOKEN_ID,
        "<|img|>": IMAGE_START_TOKEN_ID,
        "<|endofimg|>": IMAGE_END_TOKEN_ID,
        "<|video_pad|>": VIDEO_TOKEN_ID,
        "<|user|>": 151670,
        "<|endofuser|>": 151671,
        "<|assistant|>": 151672,
        "<|endofassistant|>": 151673,
    }
    for token, expected_id in expected_tokens.items():
        actual = tokenizer.token_to_id(token)
        if actual != expected_id:
            raise ValueError(f"dots_ocr tokenizer {token!r} has id {actual!r}, expected {expected_id}")
    gen_config_path = snapshot / "generation_config.json"
    if not gen_config_path.is_file():
        raise ValueError("dots_ocr requires generation_config.json to verify eos_token_id")
    gen_config = json.loads(gen_config_path.read_text())
    raw_eos = gen_config.get("eos_token_id")
    actual_eos = (raw_eos,) if isinstance(raw_eos, int) else tuple(raw_eos) if isinstance(raw_eos, list) else None
    if actual_eos != EOS_TOKEN_IDS:
        raise ValueError(
            f"dots_ocr generation_config.json eos_token_id={raw_eos!r} != expected {list(EOS_TOKEN_IDS)!r}"
        )
    settings = prepare_frontend(snapshot, eos_token_ids=list(EOS_TOKEN_IDS))
    if vision:
        image = json.loads((snapshot / "preprocessor_config.json").read_text())
        if (
            image.get("patch_size") != 14
            or image.get("merge_size") != 2
            or image.get("temporal_patch_size") != 1
            or image.get("image_processor_type") != "Qwen2VLImageProcessor"
        ):
            raise ValueError(f"unsupported dots_ocr preprocessor_config.json: {image!r}")
        effective_max_pixels = min(int(image.get("max_pixels", max_pixels)), int(max_pixels))
        settings["image"] = {
            "patch_merge": dict(
                patch_size=14,
                min_pixels=int(image.get("min_pixels", 3136)),
                max_pixels=effective_max_pixels,
                image_mean=[float(x) for x in image["image_mean"]],
                image_std=[float(x) for x in image["image_std"]],
                image_token="<|imgpad|>",
                start_token="<|img|>",
                end_token="<|endofimg|>",
            )
        }
    return settings


def runtime_assets(snapshot: Path) -> dict[str, dict[str, str]]:
    """Build verified tokenizer and chat_template assets for Bracketed PatchMerge layout.

    Helios's Bracketed + PatchMerge layout replaces each `<|imgpad|>` emitted by
    the chat template with `<|img|> + N*<|imgpad|> + <|endofimg|>`, so the outer
    `<|img|>` / `<|endofimg|>` wrapper is removed from the checkpoint template's
    image branch while preserving all other template text identically.
    """
    snapshot = Path(snapshot)
    raw_template = json.loads((snapshot / "chat_template.json").read_text())["chat_template"]
    wrapped = "<|img|><|imgpad|><|endofimg|>"
    if wrapped not in raw_template:
        raise ValueError("dots_ocr chat_template.json does not contain expected <|img|><|imgpad|><|endofimg|> marker")
    patched = raw_template.replace(wrapped, "<|imgpad|>", 1)
    # Mark prefix-caching turn boundaries after each closed message envelope.
    for old, new in (
        ("'<|endofsystem|>\n' }}", "'<|endofsystem|>\n' }}{%- mark -%}"),
        ("'<|endofuser|>' }}", "'<|endofuser|>' }}{%- mark -%}"),
        ("'<|endofassistant|>' }}", "'<|endofassistant|>' }}{%- mark -%}"),
    ):
        if old not in patched:
            raise ValueError(f"dots_ocr chat_template.json does not contain expected message-end marker {old!r}")
        patched = patched.replace(old, new)
    return {
        "tokenizer": verified_file_asset(snapshot / "tokenizer.json"),
        "chat_template": verified_text_asset(patched),
    }
