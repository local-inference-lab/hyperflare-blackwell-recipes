# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""OvisOCR3 / Qwen3.5-0.8B Helios frontend configuration, Qwen image spec, and chat template."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from hyperflare_recipes.components.image_specs import _QWEN_OPTIONAL_PROCESSOR_FIELDS
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import ImageProcessorSpec, annotated_template_asset, prepare_frontend

from .config import (
    EOS_TOKEN_ID,
    IM_END_TOKEN_ID,
    IMAGE_TOKEN_ID,
    MAX_PIXELS_CAP,
    VIDEO_TOKEN_ID,
    VISION_END_TOKEN_ID,
    VISION_IN_CHANNELS,
    VISION_MERGE_SIZE,
    VISION_PATCH_SIZE,
    VISION_POS_EMBEDS,
    VISION_POS_SIDE,
    VISION_START_TOKEN_ID,
    VISION_TEMPORAL_PATCH_SIZE,
)

CHAT_TEMPLATE_PATCH = Path(__file__).with_name("assets") / "chat_template.patch.json"


def _extract_ovis3_qwen_image(image: dict, model: dict, *, max_pixels: int = MAX_PIXELS_CAP) -> dict:
    proc_type = image.get("image_processor_type")
    if proc_type not in ("Qwen2VLImageProcessor", "Qwen2VLImageProcessorFast"):
        raise ValueError(f"unsupported OvisOCR3 image processor image_processor_type: {proc_type!r}")
    size = image.get("size") or {}
    min_px = int(size.get("shortest_edge", 65536))
    longest = int(size.get("longest_edge", 16777216))
    return {
        "min_pixels": min_px,
        "max_pixels": min(longest, int(max_pixels)),
        "position_side": VISION_POS_SIDE,
        "image_token_id": int(model["image_token_id"]),
        "video_token_id": int(model["video_token_id"]),
    }


def ovis_ocr3_image_spec(*, max_pixels: int = MAX_PIXELS_CAP) -> ImageProcessorSpec:
    """Build Qwen3.5 / OvisOCR3 ImageProcessorSpec capped to the captured patch capacity."""
    return ImageProcessorSpec(
        profile="qwen",
        label="OvisOCR3",
        image_processor_fields={
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "processor_class": "Qwen3VLProcessor",
            "patch_size": VISION_PATCH_SIZE,
            "temporal_patch_size": VISION_TEMPORAL_PATCH_SIZE,
            "merge_size": VISION_MERGE_SIZE,
        },
        image_processor_optional_fields=_QWEN_OPTIONAL_PROCESSOR_FIELDS,
        size_fields={"shortest_edge": 65536, "longest_edge": 16777216},
        model_fields={"model_type": "qwen3_5"},
        vision_fields={
            "patch_size": VISION_PATCH_SIZE,
            "temporal_patch_size": VISION_TEMPORAL_PATCH_SIZE,
            "spatial_merge_size": VISION_MERGE_SIZE,
            "in_channels": VISION_IN_CHANNELS,
            "num_position_embeddings": VISION_POS_EMBEDS,
        },
        extract=lambda image, model: _extract_ovis3_qwen_image(image, model, max_pixels=max_pixels),
    )


def frontend_contract(*, vision: bool = True) -> dict:
    """Helios FrontendContract for OvisOCR3 (Qwen3.5 chat + thinking tags + 3D mRoPE Qwen images)."""
    images = {}
    if vision:
        images = dict(
            image_tokens=dict(feature_token=IMAGE_TOKEN_ID, span=None),
            image_preparation=p.QWEN_IMAGE_PREPARATION,
            image_layout=p.QWEN_IMAGE_LAYOUT,
        )
    return c.frontend(
        tools=p.QWEN_CODER,
        wrapping_newlines=1,
        terminal_markers=["<tool_call>"],
        assistant_marker="<|im_start|>assistant\n",
        message_end_markers=["<|im_end|>"],
        prefix_boundary=c.prefix_boundary(
            ["system", "developer"],
            append_role="user",
            minimum_messages=0,
            required_start="<|im_start|>system\n",
            required_marker="<|im_end|>",
        ),
        position_dimensions=3 if vision else 0,
        **images,
    )


def chat_template_asset(snapshot: Path) -> dict[str, str]:
    """Annotate OvisOCR3's pinned chat_template.jinja with Helios turn marks."""
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    return annotated_template_asset(source, CHAT_TEMPLATE_PATCH)


def runtime_assets(snapshot: Path) -> dict[str, dict[str, str]]:
    """Build verified tokenizer and SHA-256-pinned chat_template assets."""
    snapshot = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(snapshot / "tokenizer.json"),
        "chat_template": chat_template_asset(snapshot),
    }


def prepare(snapshot: Path, *, vision: bool = True, max_pixels: int = MAX_PIXELS_CAP) -> dict:
    """Validate OvisOCR3 tokenizer & preprocessor config and emit Helios frontend settings."""
    snapshot = Path(snapshot)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    expected_tokens = {
        "<|endoftext|>": EOS_TOKEN_ID,
        "<|im_end|>": IM_END_TOKEN_ID,
        "<|vision_start|>": VISION_START_TOKEN_ID,
        "<|vision_end|>": VISION_END_TOKEN_ID,
        "<|image_pad|>": IMAGE_TOKEN_ID,
        "<|video_pad|>": VIDEO_TOKEN_ID,
    }
    for token, expected_id in expected_tokens.items():
        actual = tokenizer.token_to_id(token)
        if actual != expected_id:
            raise ValueError(f"OvisOCR3 tokenizer {token!r} has id {actual!r}, expected {expected_id}")

    eos_ids = [EOS_TOKEN_ID, IM_END_TOKEN_ID]
    spec = ovis_ocr3_image_spec(max_pixels=max_pixels) if vision else None
    return prepare_frontend(snapshot, eos_token_ids=eos_ids, image_spec=spec)
