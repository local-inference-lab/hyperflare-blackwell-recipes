# SPDX-FileCopyrightText: Copyright (c) 2026 TechnoSmack
# SPDX-License-Identifier: Apache-2.0

"""Helios multimodal EncodeFrontend contract and tokenizer/image assets for Nemotron-3.5."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import ImageProcessorSpec, PromptEncoder, prepare_frontend

from .config import (
    IMAGE_BREAK_TOKEN_ID,
    IMAGE_END_TOKEN_ID,
    IMAGE_TOKEN_ID,
    NemotronRetrievalConfig,
    VISION_MAX_IMAGE_SIZE,
    VISION_PATCH_SIZE,
    VISION_SPATIAL_MERGE_SIZE,
)

def image_settings(cfg: NemotronRetrievalConfig) -> dict[str, Any]:
    """Derive Helios Pixtral image preprocessing settings from the loaded checkpoint config."""
    return {
        "patch_size": cfg.vision.patch_size,
        "spatial_merge_size": cfg.vision.spatial_merge_size,
        "max_image_size": cfg.vision.max_image_size,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "image_token": "[IMG]",
        "image_break_token": "[IMG_BREAK]",
        "image_end_token": "[IMG_END]",
    }


IMAGE_SETTINGS: dict[str, Any] = {
    "patch_size": VISION_PATCH_SIZE,
    "spatial_merge_size": VISION_SPATIAL_MERGE_SIZE,
    "max_image_size": VISION_MAX_IMAGE_SIZE,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
    "image_token": "[IMG]",
    "image_break_token": "[IMG_BREAK]",
    "image_end_token": "[IMG_END]",
}


def image_spec(cfg: NemotronRetrievalConfig) -> ImageProcessorSpec:
    settings = image_settings(cfg)
    return ImageProcessorSpec(
        profile="max_side_patch_merge",
        label="Nemotron 3.5 Retrieval",
        requires_preprocessor=False,
        extract=lambda _image, _model: settings,
    )


IMAGE_SPEC = ImageProcessorSpec(
    profile="max_side_patch_merge",
    label="Nemotron 3.5 Retrieval",
    requires_preprocessor=False,
    extract=lambda _image, _model: IMAGE_SETTINGS,
)


def frontend_contract(cfg: NemotronRetrievalConfig) -> dict[str, Any]:
    """Declarative multimodal EncodeFrontend contract (no BOS/EOS per NVIDIA training format)."""
    if cfg.mode == "embed":
        base = c.encode_frontend(
            single_prefix_tokens=(),
            single_suffix_tokens=(),
            allow_pretokenized=True,
        )
    else:
        base = c.encode_frontend(
            pair_prefix_tokens=(),
            pair_query_prefix_tokens=(),
            pair_doc_prefix_tokens=(),
            pair_suffix_tokens=(),
            default_instruction="",
            allow_pretokenized=False,
        )
    # Attach Pixtral MaxSidePatchMerge + RowBroken image preparation contract
    base["image_preparation"] = p.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION
    base["image_layout"] = p.ROW_BROKEN_IMAGE_LAYOUT
    base["image_tokens"] = dict(
        feature_token=cfg.image_token_id,
        span=dict(
            start_token=cfg.image_token_id,
            end_token=IMAGE_END_TOKEN_ID,
            interior_tokens=[IMAGE_BREAK_TOKEN_ID],
            max_tokens=cfg.vision.max_image_span_tokens,
        ),
    )
    return base


def runtime_assets(snapshot: Path) -> dict[str, dict]:
    """Bundle verified tokenizer.json from snapshot."""
    tok_path = Path(snapshot) / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"missing tokenizer.json in {snapshot}")
    return {"tokenizer": verified_file_asset(tok_path)}


def prepare(snapshot: Path, cfg: NemotronRetrievalConfig | None = None) -> dict[str, Any]:
    """Build serialized Helios FrontendSettings with raw-text tokenizer + Pixtral image settings."""
    spec = image_spec(cfg) if cfg is not None else IMAGE_SPEC
    settings = prepare_frontend(
        snapshot,
        eos_token_ids=(),
        prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT,
        encode_only=True,
        image_spec=spec,
    )
    return settings
