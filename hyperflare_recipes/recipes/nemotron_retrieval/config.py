# SPDX-FileCopyrightText: Copyright (c) 2026 TechnoSmack
# SPDX-License-Identifier: Apache-2.0

"""Configuration and bucket defaults for Nemotron-3.5 Embed & Rerank NVFP4 models."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

MAX_BATCH = 8
MAX_SEQ_LEN = 16384
PAD_TOKEN_ID = 11
IMAGE_TOKEN_ID = 10
IMAGE_BREAK_TOKEN_ID = 12
IMAGE_END_TOKEN_ID = 13

# Vision geometry for PixtralImageProcessor with longest_edge=1120, patch=14, merge=2:
# max side = 1120 -> 80x80 = 6400 raw patches -> 40x40 = 1600 merged features per image.
VISION_PATCH_SIZE = 14
VISION_SPATIAL_MERGE_SIZE = 2
VISION_PATCHES_PER_FEATURE = VISION_SPATIAL_MERGE_SIZE * VISION_SPATIAL_MERGE_SIZE
VISION_PATCH_FEATURES = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE  # 588
VISION_MAX_IMAGE_SIZE = 1120
VISION_MAX_PATCHES_PER_SIDE = VISION_MAX_IMAGE_SIZE // VISION_PATCH_SIZE  # 80
VISION_MAX_PATCHES = VISION_MAX_PATCHES_PER_SIDE * VISION_MAX_PATCHES_PER_SIDE  # 6400
VISION_PATCH_CAPACITIES: tuple[int, ...] = (64, 256, 1024, 4096, VISION_MAX_PATCHES)
VISION_FEATURES_PER_REQUEST = 2048  # fits a full 1120x1120 image (1600 features) or four 560x560 images
VISION_MAX_IMAGES = 4

# Default packed (packed_tokens, max_batch, max_seq_len) buckets for ENCODE graphs.
DEFAULT_BUCKETS: tuple[tuple[int, int, int], ...] = (
    (512, 8, 512),
    (2048, 8, 2048),
    (8192, 8, 8192),
    (16384, 4, 16384),
)


@dataclass(frozen=True)
class NemotronVisionConfig:
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    head_dim: int = 64
    num_channels: int = 3
    patch_size: int = VISION_PATCH_SIZE
    spatial_merge_size: int = VISION_SPATIAL_MERGE_SIZE
    image_size: int = 1540
    max_image_size: int = VISION_MAX_IMAGE_SIZE
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    @property
    def patches_per_feature(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def patch_features(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def max_patches_per_side(self) -> int:
        return self.max_image_size // self.patch_size

    @property
    def max_image_span_tokens(self) -> int:
        merged_side = self.max_patches_per_side // self.spatial_merge_size
        return merged_side * (merged_side + 1)


@dataclass(frozen=True)
class NemotronRetrievalConfig:
    mode: Literal["embed", "rerank"]
    weight_prefix: str  # "" for Embed, "model." for Rerank
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    max_seq_len: int
    rope_theta: float
    rope_type: str
    rope_factor: float
    rope_beta_fast: float
    rope_beta_slow: float
    rope_original_max_pos: int
    rope_apply_yarn_scaling: bool
    llama_4_scaling_beta: float
    image_token_id: int
    pad_token_id: int
    vision: NemotronVisionConfig
    served_model_name: str
    rope_mscale: float = 1.0
    rope_mscale_all_dim: float = 1.0
    num_labels: int = 1

    @property
    def out_dim(self) -> int:
        return self.hidden_size if self.mode == "embed" else self.num_labels

    @classmethod
    def load(cls, snapshot: Path) -> NemotronRetrievalConfig:
        snapshot = Path(snapshot)
        raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        archs = [str(a) for a in (raw.get("architectures") or ())]
        is_rerank = any("SequenceClassification" in a for a in archs)
        mode: Literal["embed", "rerank"] = "rerank" if is_rerank else "embed"

        tc = raw["text_config"]
        vc = raw["vision_config"]
        rp = tc.get("rope_parameters") or {}

        max_image_size = VISION_MAX_IMAGE_SIZE
        proc_path = snapshot / "processor_config.json"
        if proc_path.is_file():
            proc = json.loads(proc_path.read_text(encoding="utf-8"))
            longest = proc.get("image_processor", {}).get("size", {}).get("longest_edge")
            if isinstance(longest, int) and longest > 0:
                max_image_size = longest

        # Detect whether safetensors keys start with "model." (Rerank) or not (Embed).
        idx_path = snapshot / "model.safetensors.index.json"
        st_path = snapshot / "model.safetensors"
        weight_prefix = "model." if is_rerank else ""
        if idx_path.is_file():
            wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            if any(k.startswith("model.language_model.") for k in wm):
                weight_prefix = "model."
            elif any(k.startswith("language_model.") for k in wm):
                weight_prefix = ""
        elif st_path.is_file():
            from safetensors import safe_open

            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                keys = list(f.keys())
            if any(k.startswith("model.language_model.") for k in keys):
                weight_prefix = "model."
            elif any(k.startswith("language_model.") for k in keys):
                weight_prefix = ""

        hidden_size = int(tc["hidden_size"])
        size_tag = "1B" if hidden_size <= 2048 else "8B"
        served = f"nvidia/Nemotron-3.5-{'Rerank' if is_rerank else 'Embed'}-{size_tag}-NVFP4"

        vision = NemotronVisionConfig(
            hidden_size=int(vc["hidden_size"]),
            intermediate_size=int(vc["intermediate_size"]),
            num_hidden_layers=int(vc["num_hidden_layers"]),
            num_attention_heads=int(vc["num_attention_heads"]),
            head_dim=int(vc.get("head_dim", int(vc["hidden_size"]) // int(vc["num_attention_heads"]))),
            num_channels=int(vc.get("num_channels", 3)),
            patch_size=int(vc.get("patch_size", VISION_PATCH_SIZE)),
            spatial_merge_size=int(raw.get("spatial_merge_size", VISION_SPATIAL_MERGE_SIZE)),
            image_size=int(vc.get("image_size", 1540)),
            max_image_size=max_image_size,
            rope_theta=float(vc.get("rope_theta", (vc.get("rope_parameters") or {}).get("rope_theta", 10000.0))),
            norm_eps=float(vc.get("norm_eps", tc.get("rms_norm_eps", 1e-5))),
        )

        return cls(
            mode=mode,
            weight_prefix=weight_prefix,
            hidden_size=hidden_size,
            intermediate_size=int(tc["intermediate_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc.get("head_dim", hidden_size // int(tc["num_attention_heads"]))),
            vocab_size=int(tc["vocab_size"]),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            max_seq_len=MAX_SEQ_LEN,
            rope_theta=float(rp.get("rope_theta", 1_000_000.0)),
            rope_type=str(rp.get("rope_type", "yarn")),
            rope_factor=float(rp.get("factor", 16.0)),
            rope_beta_fast=float(rp.get("beta_fast", 32.0)),
            rope_beta_slow=float(rp.get("beta_slow", 1.0)),
            rope_original_max_pos=int(rp.get("original_max_position_embeddings", 16384)),
            rope_apply_yarn_scaling=bool(rp.get("apply_yarn_scaling", False)),
            rope_mscale=float(rp.get("mscale", 1.0)),
            rope_mscale_all_dim=float(rp.get("mscale_all_dim", 1.0)),
            llama_4_scaling_beta=float(rp.get("llama_4_scaling_beta", 0.1)),
            image_token_id=int(raw.get("image_token_index", IMAGE_TOKEN_ID)),
            pad_token_id=PAD_TOKEN_ID,
            vision=vision,
            served_model_name=served,
        )


def matches_nemotron_retrieval_config(config_json: dict) -> bool:
    if config_json.get("model_type") != "mistral3":
        return False
    tc = config_json.get("text_config") or {}
    vc = config_json.get("vision_config") or {}
    if tc.get("model_type") != "ministral3" or vc.get("model_type") != "pixtral":
        return False
    archs = [str(a) for a in (config_json.get("architectures") or ())]
    return any(a in ("Mistral3Model", "Mistral3ForSequenceClassification") for a in archs)
