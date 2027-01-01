# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe-owned ImageProcessorSpec definitions for official Hyperflare vision recipes."""

import json
from pathlib import Path

from ignition.preparation.frontend import ImageProcessorSpec, VideoInputSpec

_QWEN_OPTIONAL_PROCESSOR_FIELDS = {
    "resample": 3,
    "rescale_factor": 1 / 255,
    "do_resize": True,
    "do_rescale": True,
    "do_normalize": True,
    "do_convert_rgb": True,
}

INKLING2_IMAGE_SPEC = ImageProcessorSpec(
    profile="padded_grid",
    label="padded-grid",
    processor_fields={"processor_class": "Inkling2Processor"},
    image_processor_key="image_processor",
    image_processor_fields={
        "image_processor_type": "Inkling2ImageProcessor",
        "size": {"height": 40, "width": 40},
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "rescale_factor": 1 / 255,
        "do_rescale": True,
        "do_normalize": True,
        "do_convert_rgb": True,
    },
    image_processor_exact_keys=True,
    model_types=("inkling2", "inkling2_loop"),
    vision_fields={
        "native_patch_size": 20,
        "adapter_merge_size": 2,
        "posemb_grid_size": 32,
        "temporal_patch_size": 2,
    },
    default_preprocessor="processor_config.json",
)

GLM53_IMAGE_SPEC = ImageProcessorSpec(
    profile="glm",
    label="GLM",
    processor_fields={"processor_class": "Glm5NextProcessor"},
    image_processor_key="image_processor",
    image_processor_fields={
        "image_processor_type": "Glm5NextImageProcessor",
        "patch_size": 14,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "patch_expand_factor": 1,
        "min_image_tokens": 16,
        "max_image_tokens": 8000,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    },
    image_processor_optional_fields=_QWEN_OPTIONAL_PROCESSOR_FIELDS,
    model_fields={"model_type": "glm5_next", "image_token_id": 154854, "video_token_id": 154855},
    vision_fields={
        "patch_size": 14,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
    },
    default_preprocessor="processor_config.json",
)

GLM54_IMAGE_SPEC = ImageProcessorSpec(
    profile=GLM53_IMAGE_SPEC.profile,
    label=GLM53_IMAGE_SPEC.label,
    processor_fields=GLM53_IMAGE_SPEC.processor_fields,
    image_processor_key=GLM53_IMAGE_SPEC.image_processor_key,
    image_processor_fields=GLM53_IMAGE_SPEC.image_processor_fields,
    image_processor_optional_fields=GLM53_IMAGE_SPEC.image_processor_optional_fields,
    model_fields={**GLM53_IMAGE_SPEC.model_fields, "model_type": "glm_loop"},
    vision_fields=GLM53_IMAGE_SPEC.vision_fields,
    default_preprocessor=GLM53_IMAGE_SPEC.default_preprocessor,
)

# GLM-5.4 video preprocessing defaults matching Glm5NextVideoProcessor (2 fps, 2..2048 frames,
# 16..240,000 visual tokens at 2 * 28^2 = 1568 pixels/token, 2-frame chunks with timestamped
# `<|begin_of_image|>`/`<|end_of_image|>` framing).
GLM54_VIDEO_SPEC = VideoInputSpec(
    temporal_patch_size=2,
    chunk_frames=2,
    fps=2.0,
    min_frames=2,
    max_frames=2048,
    min_pixels=16 * 2 * 28 * 28,
    max_pixels=240_000 * 2 * 28 * 28,
    framing="timestamped_bracketed",
)

NEMOTRON_RADIO_IMAGE_SPEC = ImageProcessorSpec(
    profile="radio",
    label="RADIO",
    image_processor_fields={
        "image_processor_type": "NemotronH_Omni_Reasoning_V3ImageProcessor",
        "patch_size": 16,
        "downsample_ratio": 0.5,
        "max_model_len": 16384,
        "min_num_patches": 1024,
        "max_num_patches": 13312,
        "norm_mean": [0.48145466, 0.4578275, 0.40821073],
        "norm_std": [0.26862954, 0.26130258, 0.27577711],
    },
    model_fields={
        "patch_size": 16,
        "downsample_ratio": 0.5,
        "ps_version": "v2",
        "img_context_token_id": 18,
    },
    vision_fields={"max_img_size": 2048, "patch_size": 16},
)

KIMI_MOONVIT_IMAGE_SPEC = ImageProcessorSpec(
    profile="moonvit",
    label="MoonViT",
    image_processor_key="media_proc_cfg",
    image_processor_fields={
        "in_patch_limit": 65536,
        "patch_size": 14,
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "merge_kernel_size": 2,
        "fixed_output_tokens": None,
        "patch_limit_on_one_side": 512,
        "transparent_bg_fill_stage": "after_resize",
        "transparent_bg_config": {
            "pattern": "chessboard",
            "chessboard_square_size": 8,
            "chessboard_square_on_top_left": True,
            "chessboard_white_value": 255,
            "chessboard_gray_value": 180,
        },
    },
    vision_fields={
        "patch_size": 14,
        "init_pos_emb_height": 64,
        "init_pos_emb_width": 64,
        "pos_emb_interpolation_mode": "bilinear",
        "merge_kernel_size": [2, 2],
    },
)

DEEPSEEK4_IMAGE_SPEC = ImageProcessorSpec(
    profile="deepseek4",
    label="DeepSeek",
    image_processor_fields={
        "image_processor_type": "DeepSeekV4ImageProcessor",
        "patch_size": 14,
        "merge_size": 3,
        "max_image_tokens": 384,
        "min_pixels": 147456,
        "max_width_height_ratio": 8,
    },
    model_fields={
        "vision_patch_size": 14,
        "vision_downsample_ratio": 3,
        "vision_max_n_token": 384,
        "vision_min_pixels": 147456,
        "vision_max_wh_ratio": 8,
    },
)


def _extract_deepseek_row_major(_image, model):
    vision = model["vision_config"]
    return {"min_pixels": vision["min_pixels"], "max_tokens": vision["max_image_tokens"]}


DEEPSEEK41_IMAGE_SPEC = ImageProcessorSpec(
    profile="deepseek_row_major",
    label="DeepSeek row-major",
    vision_fields={
        "patch_size": 14,
        "downsample_ratio": 3,
        "max_image_tokens": 1024,
        "min_pixels": 295936,
        "max_wh_ratio": None,
    },
    requires_preprocessor=False,
    extract=_extract_deepseek_row_major,
)


def _extract_qwen(_image, model):
    return {
        "min_pixels": 65536,
        "max_pixels": 16777216,
        "position_side": 48,
        "image_token_id": model["image_token_id"],
        "video_token_id": model["video_token_id"],
    }


# Qwen3-VL / Qwen3.5 video preprocessing defaults (2 fps, 4..768 frames, 64*32^2..768*32^2 pixels,
# temporal_patch_size=2, 2-frame chunks with timestamped `<|vision_start|>`/`<|vision_end|>` framing).
QWEN_VIDEO_SPEC = VideoInputSpec(
    temporal_patch_size=2,
    chunk_frames=2,
    fps=2.0,
    min_frames=4,
    max_frames=768,
    min_pixels=65536,
    max_pixels=786432,
    framing="timestamped_bracketed",
)


def qwen_image_spec(
    model_type: str = "qwen4_exp",
    *,
    processor_class: str = "Qwen3VLProcessor",
) -> ImageProcessorSpec:
    """Build a recipe-owned Qwen VL ImageProcessorSpec requiring ``model_type``."""
    return ImageProcessorSpec(
        profile="qwen",
        label="",
        image_processor_fields={
            "image_mean": [0.5] * 3,
            "image_std": [0.5] * 3,
            "processor_class": processor_class,
            "image_processor_type": "Qwen2VLImageProcessorFast",
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
        },
        image_processor_optional_fields=_QWEN_OPTIONAL_PROCESSOR_FIELDS,
        size_fields={"shortest_edge": 65536, "longest_edge": 16777216},
        model_fields={"model_type": model_type},
        vision_fields={
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "num_position_embeddings": 2304,
        },
        extract=_extract_qwen,
    )


QWEN38_IMAGE_SPEC = qwen_image_spec("qwen4_exp")
QWEN4_IMAGE_SPEC = qwen_image_spec("qwen4_moe", processor_class="Qwen4VLProcessor")
QWEN38_DENSE_IMAGE_SPEC = qwen_image_spec("qwen3_5")


def _extract_mimo(image, _model):
    return {
        "min_pixels": image.get("min_pixels"),
        "max_pixels": image.get("max_pixels"),
        "image_mean": image.get("image_mean"),
        "image_std": image.get("image_std"),
    }


MIMO_V2_IMAGE_SPEC = ImageProcessorSpec(
    profile="mimo",
    label="",
    image_processor_fields={
        "processor_class": "Qwen2_5_VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessor",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
    },
    image_processor_optional_fields=_QWEN_OPTIONAL_PROCESSOR_FIELDS,
    model_fields={"model_type": "mimo_v2", "image_token_id": 151655},
    vision_fields={
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
    },
    extract=_extract_mimo,
)


def _gemma4_token_content(value):
    if isinstance(value, dict):
        value = value.get("content")
    if not isinstance(value, str):
        raise ValueError("special token must be a string or an object with string content")
    return value


GEMMA4_SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)
GEMMA4_IMAGE_TOKEN_ID = 258880
GEMMA4_BOI_TOKEN_ID = 255999
GEMMA4_EOI_TOKEN_ID = 258882
_GEMMA4_TOKEN_SPECS = (
    ("image_token", "image_token", "image_token_id", GEMMA4_IMAGE_TOKEN_ID),
    ("start_token", "boi_token", "boi_token_id", GEMMA4_BOI_TOKEN_ID),
    ("end_token", "eoi_token", "eoi_token_id", GEMMA4_EOI_TOKEN_ID),
)


def gemma4_image_spec(snapshot) -> ImageProcessorSpec:
    """Build a recipe-owned Gemma 4 ImageProcessorSpec anchored to ``snapshot``."""
    from tokenizers import Tokenizer

    snapshot = Path(snapshot)
    resolved_tokenizer_config = json.loads((snapshot / "tokenizer_config.json").read_text())

    def _extract(image, model):
        max_soft_tokens = image.get("max_soft_tokens")
        if type(max_soft_tokens) is not int or max_soft_tokens not in GEMMA4_SUPPORTED_SOFT_TOKENS:
            raise ValueError(
                f"Gemma 4 max_soft_tokens must be one of {GEMMA4_SUPPORTED_SOFT_TOKENS}, got {max_soft_tokens!r}"
            )
        tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
        for field, key, id_key, contract_id in _GEMMA4_TOKEN_SPECS:
            if resolved_tokenizer_config.get(key) is None:
                raise ValueError(f"missing Gemma 4 {key}")
            tok = _gemma4_token_content(resolved_tokenizer_config[key])
            token_id = tokenizer.token_to_id(tok)
            if token_id is None or tokenizer.encode(tok, add_special_tokens=False).ids != [token_id]:
                raise ValueError(f"Gemma 4 {field} must encode as a single vocabulary token")
            expected_id = model.get(id_key)
            if expected_id is not None and (type(expected_id) is not int or expected_id != token_id):
                raise ValueError(f"Gemma 4 {id_key} does not match tokenizer vocabulary")
            if token_id != contract_id:
                raise ValueError(
                    f"Gemma 4 {field} token ID {token_id} does not match contract token ID {contract_id}"
                )
        return {
            "patch_size": image["patch_size"],
            "pooling_kernel_size": image["pooling_kernel_size"],
            "max_soft_tokens": max_soft_tokens,
        }

    return ImageProcessorSpec(
        profile="area_budget",
        label="Gemma 4",
        processor_fields={"processor_class": "Gemma4Processor"},
        image_processor_key="image_processor",
        image_processor_fields={
            "image_processor_type": "Gemma4ImageProcessor",
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "do_resize": True,
            "do_rescale": True,
            "do_normalize": False,
            "image_mean": [0.0, 0.0, 0.0],
            "image_std": [1.0, 1.0, 1.0],
        },
        image_processor_optional_fields={"resample": 3, "rescale_factor": 1 / 255, "do_convert_rgb": True},
        model_types=("gemma4",),
        vision_fields={"model_type": "gemma4_vision", "patch_size": 16, "pooling_kernel_size": 3},
        default_preprocessor="processor_config.json",
        extract=_extract,
    )


MINICPMO_IMAGE_TOKEN_ID = 248_077
_MINICPMO_TOKEN_SPECS = (
    ("image_token", "unk", 248_077),
    ("image_start_token", "im_start", 248_078),
    ("image_end_token", "im_end", 248_079),
    ("slice_start_token", "slice_start", 248_088),
    ("slice_end_token", "slice_end", 248_089),
    ("image_id_start_token", "im_id_start", 248_090),
    ("image_id_end_token", "im_id_end", 248_091),
)


def minicpmo_image_spec(snapshot) -> ImageProcessorSpec:
    """Build a recipe-owned MiniCPM-o 5.5 sliced-canvas ImageProcessorSpec anchored to ``snapshot``."""
    from tokenizers import Tokenizer

    snapshot = Path(snapshot)

    def _extract(image, model):
        tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
        use_image_id = bool(image.get("use_image_id", model.get("use_image_id", True)))
        resolved_tokens: dict[str, str] = {}
        for field, key, expected_id in _MINICPMO_TOKEN_SPECS:
            is_id_delim = field in ("image_id_start_token", "image_id_end_token")
            if is_id_delim and not use_image_id:
                resolved_tokens[field] = ""
                continue
            tok = image.get(key)
            if not isinstance(tok, str) or not tok:
                raise ValueError(f"missing MiniCPM-o preprocessor token {key!r}")
            token_id = tokenizer.token_to_id(tok)
            if token_id is None or tokenizer.encode(tok, add_special_tokens=False).ids != [token_id]:
                raise ValueError(f"MiniCPM-o {field} ({tok!r}) must encode as a single vocabulary token")
            if token_id != expected_id:
                raise ValueError(
                    f"MiniCPM-o {field} token ID {token_id} does not match contract token ID {expected_id}"
                )
            resolved_tokens[field] = tok

        downsample_mode = image.get("downsample_mode", model.get("downsample_mode", "16x"))
        if downsample_mode != "16x":
            raise ValueError(f"MiniCPM-o vision preparation requires downsample_mode='16x', got {downsample_mode!r}")
        patch_size = int(image["patch_size"])
        vision_cfg = model["vision_config"]
        image_size = int(vision_cfg["image_size"])
        if image_size <= 0 or image_size % patch_size != 0:
            raise ValueError(
                f"MiniCPM-o vision_config.image_size ({image_size}) must be divisible by patch_size ({patch_size})"
            )
        return {
            "patch_size": patch_size,
            "spatial_merge_size": 4,
            "scale_resolution": int(image["scale_resolution"]),
            "max_slice_nums": int(image["max_slice_nums"]),
            "position_grid_size": image_size // patch_size,
            "image_mean": [float(v) for v in image["norm_mean"]],
            "image_std": [float(v) for v in image["norm_std"]],
            "placeholder_text": "<image>./</image>",
            **resolved_tokens,
        }

    return ImageProcessorSpec(
        profile="sliced_canvas",
        label="MiniCPM-o sliced canvas",
        image_processor_fields={
            "processor_class": "MiniCPMOProcessor",
            "image_processor_type": "MiniCPMVImageProcessor",
            "patch_size": 14,
            "scale_resolution": 448,
            "max_slice_nums": 9,
            "slice_mode": True,
            "downsample_mode": "16x",
            "norm_mean": [0.5, 0.5, 0.5],
            "norm_std": [0.5, 0.5, 0.5],
        },
        model_fields={
            "model_type": "minicpmo",
            "mrope_mode": "canvas",
            "drop_vision_last_layer": False,
        },
        vision_fields={
            "model_type": "minicpmv4_7_vision",
            "patch_size": 14,
            "image_size": 980,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_attention_heads": 16,
            "num_hidden_layers": 27,
            "num_channels": 3,
            "insert_layer_id": 6,
            "window_kernel_size": [2, 2],
        },
        extract=_extract,
    )
