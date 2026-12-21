# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PaddleOCR-VL Helios frontend configuration, PatchMerge 3D MRoPE spec, and chat template."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import prepare_frontend

from hyperflare_recipes.components.frontend_assets import verified_file_asset, verified_text_asset

from .config import (
    BOS_TOKEN_ID,
    END_OF_SENT_ID,
    EOS_TOKEN_ID,
    IMAGE_END_TOKEN_ID,
    IMAGE_START_TOKEN_ID,
    IMAGE_TOKEN_ID,
    MAX_PIXELS_CAP,
    VIDEO_TOKEN_ID,
)

EOS_TOKEN_IDS = (EOS_TOKEN_ID, END_OF_SENT_ID)


def frontend_contract(*, vision: bool = True) -> dict:
    images = {}
    if vision:
        images = dict(
            image_tokens=dict(feature_token=IMAGE_TOKEN_ID, span=None),
            image_preparation=p.PATCH_MERGE_IMAGE_PREPARATION,
            image_layout=p.BRACKETED_IMAGE_LAYOUT,
        )
    return dict(
        tools=None,
        reasoning=None,
        assistant_marker="Assistant:\n",
        message_end_markers=["</s>", "<|end_of_sentence|>"],
        prefix_boundary=c.prefix_boundary(
            ["system"],
            append_role="user",
            minimum_messages=0,
            required_start="<|begin_of_sentence|>",
            required_marker="\n",
        ),
        rejected_tokens=[VIDEO_TOKEN_ID],
        position_dimensions=3 if vision else 0,
        **images,
    )


def prepare(snapshot: Path, *, vision: bool = True, max_pixels: int = MAX_PIXELS_CAP) -> dict:
    snapshot = Path(snapshot)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    expected_tokens = {
        "<|begin_of_sentence|>": BOS_TOKEN_ID,
        "</s>": EOS_TOKEN_ID,
        "<|end_of_sentence|>": END_OF_SENT_ID,
        "<|IMAGE_PLACEHOLDER|>": IMAGE_TOKEN_ID,
        "<|IMAGE_START|>": IMAGE_START_TOKEN_ID,
        "<|IMAGE_END|>": IMAGE_END_TOKEN_ID,
    }
    for token, expected_id in expected_tokens.items():
        actual = tokenizer.token_to_id(token)
        if actual != expected_id:
            raise ValueError(f"paddleocr_vl tokenizer {token!r} has id {actual!r}, expected {expected_id}")

    settings = prepare_frontend(snapshot, eos_token_ids=list(EOS_TOKEN_IDS))
    if vision:
        image = json.loads((snapshot / "preprocessor_config.json").read_text(encoding="utf-8"))
        if (
            image.get("patch_size") != 14
            or image.get("merge_size") != 2
            or image.get("temporal_patch_size") != 1
        ):
            raise ValueError(f"unsupported paddleocr_vl preprocessor_config.json: {image!r}")
        effective_max_pixels = min(int(image.get("max_pixels", max_pixels)), int(max_pixels))
        settings["image"] = {
            "patch_merge": dict(
                patch_size=14,
                min_pixels=int(image.get("min_pixels", 112896)),
                max_pixels=effective_max_pixels,
                image_mean=[float(x) for x in image["image_mean"]],
                image_std=[float(x) for x in image["image_std"]],
                image_token="<|IMAGE_PLACEHOLDER|>",
                start_token="<|IMAGE_START|>",
                end_token="<|IMAGE_END|>",
            )
        }
    return settings


def runtime_assets(snapshot: Path) -> dict[str, dict[str, str]]:
    """Build verified tokenizer + marked chat_template matching PaddleOCR-VL / vLLM token-for-token.

    Helios's Bracketed + PatchMerge layout replaces each `<|IMAGE_PLACEHOLDER|>` emitted by
    the chat template with `<|IMAGE_START|> + N*<|IMAGE_PLACEHOLDER|> + <|IMAGE_END|>`, so we
    strip the outer `<|IMAGE_START|>` / `<|IMAGE_END|>` wrapper from the template's image branch.
    """
    snapshot = Path(snapshot)
    template_path = snapshot / "chat_template.jinja"
    if template_path.is_file():
        raw_template = template_path.read_text(encoding="utf-8")
    else:
        tok_cfg = json.loads((snapshot / "tokenizer_config.json").read_text(encoding="utf-8"))
        raw_template = tok_cfg.get("chat_template")
        if not isinstance(raw_template, str) or not raw_template:
            raise ValueError(f"missing chat_template.jinja in {snapshot}")

    wrapped = "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"
    if wrapped not in raw_template:
        raise ValueError("paddleocr_vl chat_template.jinja missing <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>")
    patched = raw_template.replace(wrapped, "<|IMAGE_PLACEHOLDER|>", 1)
    if "{%- mark" not in patched:
        for anchor in ('{{ "\\n" -}}', "{{ eos_token -}}"):
            if anchor not in patched:
                raise ValueError(
                    f"paddleocr_vl chat_template.jinja missing expected marker anchor {anchor!r}"
                )
            patched = patched.replace(anchor, f"{anchor}{{%- mark -%}}", 1)
    return {
        "tokenizer": verified_file_asset(snapshot / "tokenizer.json"),
        "chat_template": verified_text_asset(patched),
    }
