# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration contract for dots-studio/dots.mocr (42L ViT + 28L Qwen2.5-1.5B)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch

PAGE_TOKENS = 128

# Vision geometry: 256..32,768 patches (64..8,192 merged tokens per image).
# 32,768 patches = 6,422,528 px (~255 DPI A4 page); fits comfortably on shared GPUs.
PATCH_CAPACITIES = (512, 2048, 4096, 6144, 8192, 12288, 16384, 20480, 24576, 32768)
MAX_PIXELS_CAP = PATCH_CAPACITIES[-1] * 14 * 14  # 6,422,528
FEATURES_PER_REQUEST = 16384
IMAGE_TOKEN_ID = 151665
IMAGE_START_TOKEN_ID = 151666
IMAGE_END_TOKEN_ID = 151667
VIDEO_TOKEN_ID = 151656


@dataclass(frozen=True)
class DotsOCRConfig:
    text: dict
    vision: dict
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
        online_mxfp8: bool = False,
        mxfp8_vision: bool | None = None,
        mxfp8_head: bool = False,
        fp8_vision_attn: bool = False,
        kv_dtype: str = "bfloat16",
    ) -> DotsOCRConfig:
        raw = json.loads((Path(snapshot) / "config.json").read_text())
        if raw.get("model_type") != "dots_ocr":
            raise ValueError(f"unsupported model_type for dots_ocr recipe: {raw.get('model_type')!r}")
        expected_text = {
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_hidden_layers": 28,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "hidden_act": "silu",
            "attention_bias": True,
            "tie_word_embeddings": False,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "image_token_id": IMAGE_TOKEN_ID,
        }
        for key, value in expected_text.items():
            if raw.get(key) != value:
                raise ValueError(f"dots_ocr text config {key}={raw.get(key)!r} != expected {value!r}")
        vision = raw.get("vision_config")
        if not isinstance(vision, dict):
            raise ValueError("dots_ocr requires vision_config in config.json")
        expected_vision = {
            "embed_dim": 1536,
            "hidden_size": 1536,
            "intermediate_size": 4224,
            "num_hidden_layers": 42,
            "num_attention_heads": 12,
            "num_channels": 3,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 1,
            "use_bias": False,
            "post_norm": True,
            "is_causal": False,
            "rms_norm_eps": 1e-5,
        }
        for key, value in expected_vision.items():
            if vision.get(key) != value:
                raise ValueError(f"dots_ocr vision config {key}={vision.get(key)!r} != expected {value!r}")
        if kv_dtype not in ("bfloat16", "float8_e4m3fn"):
            raise ValueError(f"dots_ocr kv_dtype must be 'bfloat16' or 'float8_e4m3fn', got {kv_dtype!r}")
        use_mxfp8_vision = bool(online_mxfp8) if mxfp8_vision is None else bool(mxfp8_vision)
        return cls(
            text=raw,
            vision=vision,
            online_mxfp8=bool(online_mxfp8),
            mxfp8_vision=use_mxfp8_vision,
            mxfp8_head=bool(mxfp8_head),
            fp8_vision_attn=bool(fp8_vision_attn),
            kv_dtype=kv_dtype,
        )

    @property
    def layers(self) -> int:
        return int(self.text["num_hidden_layers"])

    @property
    def hidden(self) -> int:
        return int(self.text["hidden_size"])

    @property
    def intermediate(self) -> int:
        return int(self.text["intermediate_size"])

    @property
    def num_heads(self) -> int:
        return int(self.text["num_attention_heads"])

    @property
    def num_kv_heads(self) -> int:
        return int(self.text["num_key_value_heads"])

    @property
    def head_dim(self) -> int:
        return self.hidden // self.num_heads

    @property
    def vocabulary(self) -> int:
        return int(self.text["vocab_size"])

    @property
    def rms_norm_eps(self) -> float:
        return float(self.text["rms_norm_eps"])

    @property
    def rope_theta(self) -> float:
        return float(self.text["rope_theta"])

    @property
    def kv_torch_dtype(self) -> torch.dtype:
        return torch.float8_e4m3fn if self.kv_dtype == "float8_e4m3fn" else torch.bfloat16

    @property
    def kv_element_bytes(self) -> int:
        return 1 if self.kv_dtype == "float8_e4m3fn" else 2
