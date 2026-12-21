# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration contract for PaddleOCR-VL.

Architecture:
  - Vision: 27-layer NaViT / SigLIP-SO400M (H=1152, 16H, head_dim=72, I=4304 gelu_tanh,
            LN eps=1e-6, patch=14, merge=2, 27x27 bilinear pos_embed align_corners=False,
            2D RoPE dim=36 theta=10000, full bidirectional attn) + mlp_AR (LN 1e-5 -> 4608->4608 GELU -> 1024).
  - LLM:    18-layer Ernie4_5 dense GQA (H=1024, 16Q/2KV, head_dim=128, I=3072 SwiGLU,
            RMSNorm eps=1e-5, no bias, untied lm_head vocab=103424, 3D MRoPE theta=500000,
            contiguous mrope_section=(16, 24, 24)).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

PAGE_TOKENS = 128

# LLM constants
NUM_LAYERS = 18
HIDDEN = 1024
Q_HEADS = 16
KV_HEADS = 2
HEAD_DIM = 128
Q_OUT = Q_HEADS * HEAD_DIM  # 2048 (!= HIDDEN=1024)
KV_OUT = KV_HEADS * HEAD_DIM  # 256
QKV_OUT = Q_OUT + 2 * KV_OUT  # 2560
INTER = 3072
VOCABULARY = 103424
MROPE_SECTION = (16, 24, 24)

# Vision constants
VISION_LAYERS = 27
VISION_HIDDEN = 1152
VISION_HEADS = 16
VISION_HEAD_DIM = 72
VISION_HEAD_DIM_PAD = 128  # Zero-padded inside fused QKV+RoPE kernel for SM120 FlashAttn / FP8-TMA FMHA
VISION_INTER = 4304
VISION_INTER_PAD = 4352  # 128-aligned (34 * 128) for MXFP8 TMA GEMM (+48 zero rows/cols = exact!)
VISION_PATCH_SIZE = 14
VISION_MERGE_SIZE = 2
VISION_POS_SIDE = 27  # 384 // 14
VISION_POS_EMBEDS = VISION_POS_SIDE * VISION_POS_SIDE  # 729
VISION_MERGER_DIM = VISION_HIDDEN * 4  # 4608

# Vision geometry: 512..10,240 patches (128..2,560 merged tokens per image).
# Intermediate capacities (1536, 5120) reduce fixed-M padding overhead;
# 10,240 patches = 2,007,040 px supports full-page high-density document tables.
PATCH_CAPACITIES = (512, 1024, 1536, 2048, 3072, 4096, 5120, 6144, 8192, 10240)
MAX_PIXELS_CAP = 10240 * 14 * 14  # 2,007,040
FEATURES_PER_REQUEST = 2560
MAX_VISION_BATCH = 32
VISION_RAW_RGB_BYTES = 48 << 20  # 48 MiB raw RGB8 staging for GPU bicubic+patchify multi-image batches

# Packed multi-request terminal prefill shapes covering short OCR crops (B=32) through 10k-patch tables (W=3072).
PADDLE_PACKED_PREFILL_CANDIDATES: tuple[tuple[int, int, int], ...] = (
    (4, 1024, 2048),
    (8, 1024, 4096),
    (16, 1024, 6144),
    (32, 512, 8192),
    (8, 2048, 6144),
    (4, 3072, 8192),
)

# Special tokens (verified against tokenizer.json)
BOS_TOKEN_ID = 100273       # <|begin_of_sentence|>
EOS_TOKEN_ID = 2            # </s>
END_OF_SENT_ID = 100272     # <|end_of_sentence|>
IMAGE_TOKEN_ID = 100295     # <|IMAGE_PLACEHOLDER|>
IMAGE_START_TOKEN_ID = 101305  # <|IMAGE_START|>
IMAGE_END_TOKEN_ID = 101306    # <|IMAGE_END|>
VIDEO_TOKEN_ID = 101307


def matches_paddleocr_vl_config(raw: dict) -> bool:
    if raw.get("model_type") != "paddleocr_vl":
        return False
    vision = raw.get("vision_config")
    return (
        isinstance(vision, dict)
        and raw.get("hidden_size") == HIDDEN
        and raw.get("num_hidden_layers") == NUM_LAYERS
        and raw.get("num_attention_heads") == Q_HEADS
        and raw.get("num_key_value_heads") == KV_HEADS
        and raw.get("head_dim") == HEAD_DIM
        and raw.get("intermediate_size") == INTER
        and raw.get("vocab_size") == VOCABULARY
        and vision.get("hidden_size") == VISION_HIDDEN
        and vision.get("num_hidden_layers") == VISION_LAYERS
        and vision.get("num_attention_heads") == VISION_HEADS
        and vision.get("intermediate_size") == VISION_INTER
        and vision.get("patch_size") == VISION_PATCH_SIZE
    )


@dataclass(frozen=True)
class PaddleOCRVLConfig:
    text: dict
    vision: dict
    online_mxfp8: bool = False
    mxfp8_vision: bool = False
    mxfp8_head: bool = False
    fp8_vision_attn: bool = False
    kv_dtype: str = "bfloat16"
    draft: object = None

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
        draft_snapshot: Path | None = None,
    ) -> PaddleOCRVLConfig:
        raw = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
        if not matches_paddleocr_vl_config(raw):
            raise ValueError(f"unsupported config.json for paddleocr_vl recipe: model_type={raw.get('model_type')!r}")
        if raw.get("tie_word_embeddings") is not False:
            raise ValueError("paddleocr_vl requires untied lm_head (tie_word_embeddings=false)")
        if raw.get("use_bias", False):
            raise ValueError("paddleocr_vl LLM expects use_bias=false")
        if kv_dtype not in ("bfloat16", "float8_e4m3fn"):
            raise ValueError(f"paddleocr_vl kv_dtype must be 'bfloat16' or 'float8_e4m3fn', got {kv_dtype!r}")
        use_mxfp8_vision = bool(online_mxfp8) if mxfp8_vision is None else bool(mxfp8_vision)
        cfg = cls(
            text=raw,
            vision=raw["vision_config"],
            online_mxfp8=bool(online_mxfp8),
            mxfp8_vision=use_mxfp8_vision,
            mxfp8_head=bool(mxfp8_head),
            fp8_vision_attn=bool(fp8_vision_attn),
            kv_dtype=kv_dtype,
            draft=None,
        )
        if draft_snapshot is not None:
            from .draft_config import load as load_draft_config

            draft_cfg = load_draft_config(draft_snapshot, cfg)
            return cls(
                text=cfg.text,
                vision=cfg.vision,
                online_mxfp8=cfg.online_mxfp8,
                mxfp8_vision=cfg.mxfp8_vision,
                mxfp8_head=cfg.mxfp8_head,
                fp8_vision_attn=cfg.fp8_vision_attn,
                kv_dtype=cfg.kv_dtype,
                draft=draft_cfg,
            )
        return cfg

    @property
    def layers(self) -> int:
        return NUM_LAYERS

    @property
    def hidden(self) -> int:
        return HIDDEN

    @property
    def intermediate(self) -> int:
        return INTER

    @property
    def num_heads(self) -> int:
        return Q_HEADS

    @property
    def num_kv_heads(self) -> int:
        return KV_HEADS

    @property
    def head_dim(self) -> int:
        return HEAD_DIM

    @property
    def vocabulary(self) -> int:
        return VOCABULARY

    @property
    def rms_norm_eps(self) -> float:
        return float(self.text.get("rms_norm_eps", 1e-5))

    @property
    def rope_theta(self) -> float:
        return float(self.text.get("rope_theta", 500000.0))

    @property
    def vision_layer_norm_eps(self) -> float:
        return float(self.vision.get("layer_norm_eps", 1e-6))

    @property
    def kv_torch_dtype(self) -> torch.dtype:
        import torch

        return torch.float8_e4m3fn if self.kv_dtype == "float8_e4m3fn" else torch.bfloat16

    @property
    def kv_element_bytes(self) -> int:
        return 1 if self.kv_dtype == "float8_e4m3fn" else 2
