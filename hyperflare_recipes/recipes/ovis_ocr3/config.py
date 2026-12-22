# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration contract for OvisOCR3 / Qwen3.5-0.8B (12L ViT + 18L GDN + 6L Full GQA)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

TEXT_PREFIX = "model.language_model"
VISION_PREFIX = "model.visual"
PAGE_TOKENS = 128

# Fixed OvisOCR3 (Qwen3_5ForConditionalGeneration 0.8B) geometry
NUM_LAYERS = 24
NUM_GDN_LAYERS = 18
NUM_FULL_LAYERS = 6
FULL_ATTENTION_LAYERS = (3, 7, 11, 15, 19, 23)
LAYER_TYPES = tuple(
    "full_attention" if i in FULL_ATTENTION_LAYERS else "linear_attention"
    for i in range(NUM_LAYERS)
)

HIDDEN = 1024
INTERMEDIATE = 3584
VOCABULARY = 248320
RMS_NORM_EPS = 1e-6

# Full GQA layers (layers 3, 7, 11, 15, 19, 23)
Q_HEADS = 8
KV_HEADS = 2
HEAD_DIM = 256
PARTIAL_ROTARY_FACTOR = 0.25
ROTARY_DIM = 64  # HEAD_DIM * 0.25
HALF_ROTARY_DIM = 32
MROPE_SECTIONS = (11, 11, 10)
ROPE_THETA = 10_000_000.0
Q_DIM = Q_HEADS * HEAD_DIM  # 2048
KV_DIM = KV_HEADS * HEAD_DIM  # 512
QGKV_DIM = 2 * Q_DIM + 2 * KV_DIM  # 5120

# Linear attention (GatedDeltaNet) layers (18 layers)
GDN_K_HEADS = 16
GDN_V_HEADS = 16
GDN_HEAD_DIM = 128
GDN_KEY_DIM = GDN_K_HEADS * GDN_HEAD_DIM  # 2048
GDN_VAL_DIM = GDN_V_HEADS * GDN_HEAD_DIM  # 2048
GDN_V_DIM = GDN_VAL_DIM
GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VAL_DIM  # 6144
GDN_CONV_KERNEL = 4
GDN_QKVZ_DIM = GDN_CONV_DIM + GDN_VAL_DIM  # 8192
GDN_BA_DIM = 2 * GDN_V_HEADS  # 32

# Vision tower (12L ViT, patch_size=16, temporal=2, 2x2 Spatial PatchMerger -> 1024)
VISION_DEPTH = 12
VISION_HIDDEN = 768
VISION_HEADS = 12
VISION_HEAD_DIM = 64
VISION_INTERMEDIATE = 3072
VISION_POS_EMBEDS = 2304
VISION_POS_SIDE = 48
VISION_PATCH_SIZE = 16
VISION_TEMPORAL_PATCH_SIZE = 2
VISION_MERGE_SIZE = 2
VISION_IN_CHANNELS = 3
VISION_PATCH_FEATURES = VISION_IN_CHANNELS * VISION_TEMPORAL_PATCH_SIZE * VISION_PATCH_SIZE * VISION_PATCH_SIZE  # 1536
VISION_MERGER_DIM = VISION_HIDDEN * (VISION_MERGE_SIZE**2)  # 3072

# Special token IDs
EOS_TOKEN_ID = 248044
IM_END_TOKEN_ID = 248046
VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054
IMAGE_TOKEN_ID = 248056
VIDEO_TOKEN_ID = 248057

# Tight OCR-tuned patch buckets: covers tiny crops (512 patches = 128 tok),
# 150-200 DPI A4 pages (6144..16384 patches = 1536..4096 tok), up to ~300 DPI A4
# (32768 patches = 8192 tok = 8.39M px) with minimal wasted ViT FLOPs.
PATCH_CAPACITIES = (512, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768)
MAX_PIXELS_CAP = PATCH_CAPACITIES[-1] * VISION_PATCH_SIZE * VISION_PATCH_SIZE  # 8,388,608
FEATURES_PER_REQUEST = 16384


def rotary_sections(rotary: Mapping[str, object]) -> tuple[int, int, int]:
    """Declared three-axis mRoPE section sizes (pair counts summing to 32)."""
    sections = rotary.get("mrope_section", MROPE_SECTIONS)
    if not isinstance(sections, (list, tuple)):
        raise ValueError("OvisOCR3 rotary geometry requires three position sections")
    sections = tuple(sections)
    if len(sections) != 3 or any(type(size) is not int or size <= 0 for size in sections):
        raise ValueError("OvisOCR3 rotary geometry requires positive integer position sections")
    return sections


def rotary_axes(rotary: Mapping[str, object], pairs: int = HALF_ROTARY_DIM) -> torch.Tensor:
    """Axis index (0=T, 1=H, 2=W) for each interleaved rotary frequency pair."""
    import torch

    sections = rotary_sections(rotary)
    if sum(sections) != pairs:
        raise ValueError(f"OvisOCR3 rotary sections {sections} must sum to {pairs}")
    axes = torch.zeros(pairs, dtype=torch.int64)
    for axis, size in enumerate(sections):
        axes[axis : size * 3 : 3] = axis
    return axes


@dataclass(frozen=True)
class OvisOCR3Config:
    text: dict
    vision: dict | None = None
    online_mxfp8: bool = False
    mxfp8_vision: bool = False
    mxfp8_head: bool = False
    fp8_vision_attn: bool = False
    kv_dtype: str = "bfloat16"

    @classmethod
    def load(
        cls,
        snapshot: Path,
        *,
        vision: bool = True,
        online_mxfp8: bool = False,
        mxfp8_vision: bool | None = None,
        mxfp8_head: bool = False,
        fp8_vision_attn: bool = False,
        kv_dtype: str = "bfloat16",
    ) -> OvisOCR3Config:
        raw = json.loads((Path(snapshot) / "config.json").read_text())
        if raw.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
            raise ValueError(f"OvisOCR3 requires Qwen3_5ForConditionalGeneration, got {raw.get('architectures')!r}")
        if raw.get("model_type") != "qwen3_5":
            raise ValueError(f"OvisOCR3 requires model_type='qwen3_5', got {raw.get('model_type')!r}")
        text = raw.get("text_config")
        if not isinstance(text, dict):
            raise ValueError("OvisOCR3 requires text_config in config.json")
        expected_text = {
            "model_type": "qwen3_5_text",
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": NUM_LAYERS,
            "num_attention_heads": Q_HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "hidden_act": "silu",
            "attention_bias": False,
            "attn_output_gate": True,
            "linear_conv_kernel_dim": GDN_CONV_KERNEL,
            "linear_key_head_dim": GDN_HEAD_DIM,
            "linear_num_key_heads": GDN_K_HEADS,
            "linear_num_value_heads": GDN_V_HEADS,
            "linear_value_head_dim": GDN_HEAD_DIM,
            "tie_word_embeddings": True,
            "vocab_size": VOCABULARY,
        }
        for key, expected in expected_text.items():
            if text.get(key) != expected:
                raise ValueError(f"OvisOCR3 text_config.{key}={text.get(key)!r} != expected {expected!r}")
        if tuple(text.get("layer_types", ())) != LAYER_TYPES:
            raise ValueError("OvisOCR3 layer_types must be 3x linear_attention + 1x full_attention repeated 6 times")
        rope = text.get("rope_parameters", {})
        if (
            rope.get("rope_type") != "default"
            or float(rope.get("partial_rotary_factor", 0.0)) != PARTIAL_ROTARY_FACTOR
            or rope.get("mrope_interleaved", True) is not True
        ):
            raise ValueError(f"unsupported OvisOCR3 rope_parameters: {rope!r}")
        if rotary_sections(rope) != MROPE_SECTIONS:
            raise ValueError(f"OvisOCR3 expects mrope_section={list(MROPE_SECTIONS)}, got {rope.get('mrope_section')!r}")
        if not (0.0 < float(rope.get("rope_theta", 0.0)) and 0.0 < float(text.get("rms_norm_eps", 0.0))):
            raise ValueError("OvisOCR3 rope_theta and rms_norm_eps must be positive")

        vision_cfg = raw.get("vision_config")
        if vision:
            if not isinstance(vision_cfg, dict):
                raise ValueError("OvisOCR3 vision mode requires vision_config in config.json")
            if vision_cfg.get("model_type") not in ("qwen3_5", "qwen3_5_vision"):
                raise ValueError(f"unsupported OvisOCR3 vision model_type: {vision_cfg.get('model_type')!r}")
            expected_vision = {
                "depth": VISION_DEPTH,
                "hidden_size": VISION_HIDDEN,
                "num_heads": VISION_HEADS,
                "intermediate_size": VISION_INTERMEDIATE,
                "hidden_act": "gelu_pytorch_tanh",
                "in_channels": VISION_IN_CHANNELS,
                "patch_size": VISION_PATCH_SIZE,
                "temporal_patch_size": VISION_TEMPORAL_PATCH_SIZE,
                "spatial_merge_size": VISION_MERGE_SIZE,
                "num_position_embeddings": VISION_POS_EMBEDS,
                "out_hidden_size": HIDDEN,
            }
            for key, expected in expected_vision.items():
                if vision_cfg.get(key) != expected:
                    raise ValueError(f"OvisOCR3 vision_config.{key}={vision_cfg.get(key)!r} != expected {expected!r}")
            if vision_cfg.get("deepstack_visual_indexes", []):
                raise ValueError("OvisOCR3 expects empty deepstack_visual_indexes")

        if kv_dtype not in ("bfloat16", "float8_e4m3fn"):
            raise ValueError(f"OvisOCR3 kv_dtype must be 'bfloat16' or 'float8_e4m3fn', got {kv_dtype!r}")
        use_mxfp8_vision = bool(online_mxfp8) if mxfp8_vision is None else bool(mxfp8_vision)
        return cls(
            text=text,
            vision=vision_cfg if vision else None,
            online_mxfp8=bool(online_mxfp8),
            mxfp8_vision=use_mxfp8_vision,
            mxfp8_head=bool(mxfp8_head),
            fp8_vision_attn=bool(fp8_vision_attn),
            kv_dtype=kv_dtype,
        )

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self.text["layer_types"])

    @property
    def num_layers(self) -> int:
        return NUM_LAYERS

    @property
    def hidden(self) -> int:
        return HIDDEN

    @property
    def intermediate(self) -> int:
        return INTERMEDIATE

    @property
    def vocabulary(self) -> int:
        return VOCABULARY

    @property
    def rms_norm_eps(self) -> float:
        return float(self.text.get("rms_norm_eps", RMS_NORM_EPS))

    @property
    def rope_theta(self) -> float:
        return float(self.text["rope_parameters"]["rope_theta"])

    @property
    def kv_torch_dtype(self) -> torch.dtype:
        import torch

        return torch.float8_e4m3fn if self.kv_dtype == "float8_e4m3fn" else torch.bfloat16

    @property
    def kv_element_bytes(self) -> int:
        return 1 if self.kv_dtype == "float8_e4m3fn" else 2
