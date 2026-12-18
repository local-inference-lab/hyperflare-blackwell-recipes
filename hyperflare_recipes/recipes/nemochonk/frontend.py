# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios frontend settings and runtime asset declarations for NemoChonk."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from .config import (
    VISION_IMAGE_MEAN,
    VISION_IMAGE_STD,
    VISION_MAX_IMAGE_SIZE,
    VISION_PATCH_SIZE,
    VISION_SPATIAL_MERGE_SIZE,
    VOCAB_SIZE,
    ModelConfig,
)
from .tokenizer import NUM_SPECIAL_TOKENS, load_tekken, validate_tekken_metadata

CHAT_TEMPLATE_PATH = (
    Path(__file__).with_name("assets").joinpath("chat_template.jinja").resolve()
)
EOS_TOKEN_ID = 2
_STANDARD_SPECIAL_TOKENS = frozenset({"<unk>", "<s>", "</s>", "<pad>"})


def prepare_frontend(
    snapshot: str | Path,
    *,
    vision: bool = False,
    model_config: ModelConfig | None = None,
) -> dict[str, Any]:
    """Validate ``tekken.json`` and return Helios ``FrontendSettings`` metadata.

    NemoChonk checkpoints distribute tokenizer definitions in ``tekken.json``
    rather than ``tokenizer_config.json``, so frontend tokenizer settings are
    derived directly from validated Tekken v15 control tokens. When ``vision``
    is enabled, validates ``tekken.json["image"]`` against ``params.json`` and
    emits Helios's native ``pixtral`` image processor settings.
    """
    data = load_tekken(snapshot)
    _, _, _, ordered_special = validate_tekken_metadata(
        data,
        expected_vocab_size=VOCAB_SIZE,
        expected_num_special=NUM_SPECIAL_TOKENS,
    )
    additional = [
        token_str
        for _, token_str in ordered_special
        if token_str not in _STANDARD_SPECIAL_TOKENS
        and not token_str.startswith("<SPECIAL_")
    ]
    settings: dict[str, Any] = {
        "tokenizer": {
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
            "additional_special_tokens": {"values": additional},
        },
        "eos_token_ids": [EOS_TOKEN_ID],
    }
    if vision:
        cfg = model_config if model_config is not None else ModelConfig.load(snapshot)
        vcfg = cfg.vision
        if vcfg is None:
            raise ValueError("NemoChonk vision frontend requested but params.json lacks vision_encoder")
        image_meta = data.get("image")
        if isinstance(image_meta, dict):
            if int(image_meta.get("image_patch_size", vcfg.patch_size)) != vcfg.patch_size:
                raise ValueError("tekken.json image_patch_size disagrees with params.json vision_encoder")
            if int(image_meta.get("max_image_size", vcfg.max_image_size)) != vcfg.max_image_size:
                raise ValueError("tekken.json max_image_size disagrees with params.json vision_encoder")
            if int(image_meta.get("spatial_merge_size", vcfg.spatial_merge_size)) != vcfg.spatial_merge_size:
                raise ValueError("tekken.json spatial_merge_size disagrees with params.json vision_encoder")
        settings["image"] = {
            "max_side_patch_merge": {
                "patch_size": vcfg.patch_size,
                "spatial_merge_size": vcfg.spatial_merge_size,
                "max_image_size": vcfg.max_image_size,
                "image_mean": list(VISION_IMAGE_MEAN),
                "image_std": list(VISION_IMAGE_STD),
                "image_token": "[IMG]",
                "image_break_token": "[IMG_BREAK]",
                "image_end_token": "[IMG_END]",
            }
        }
    return settings


def runtime_assets(
    tokenizer: Tokenizer,
    *,
    template: str | Path | None = None,
) -> dict[str, dict[str, str]]:
    """Return runtime asset descriptors for the converted tokenizer and v15 template."""
    template_path = (
        CHAT_TEMPLATE_PATH if template is None else Path(template).resolve()
    )
    return {
        "tokenizer": {"text": tokenizer.to_str()},
        "chat_template": {"path": str(template_path)},
    }
