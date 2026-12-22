# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-3.5-Parse (C-RADIOv4-SO400M + 10L NoPE GQA + 1-step MTP) configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

# Decoder geometry (Nemotron-3.5-Parse)
NUM_LAYERS = 10
HIDDEN = 1024
INTERMEDIATE = 4096
Q_HEADS = 16
KV_HEADS = 8
HEAD_DIM = 64
Q_DIM = Q_HEADS * HEAD_DIM          # 1024
KV_DIM = KV_HEADS * HEAD_DIM        # 512
QKV_DIM = Q_DIM + 2 * KV_DIM        # 2048
VOCABULARY = 72512
PAGE_TOKENS = 128
LN_EPS = 1e-5
EMBED_SCALE = 32.0                  # sqrt(1024)
MAX_CONTEXT = 16384

# Special tokens
BOS_TOKEN_ID = 0
PAD_TOKEN_ID = 1
IMAGE_TOKEN_ID = 1                  # <pad> is the vision prefix placeholder token
EOS_TOKEN_ID = 2

# Vision encoder geometry (C-RADIOv4-SO400M + 4x horizontal neck + 1 summary token)
VISION_DEPTH = 27
VISION_HIDDEN = 1152
VISION_HEADS = 16
VISION_HEAD_DIM = 72
VISION_INTERMEDIATE = 4304
VISION_INTERMEDIATE_PAD = 4352      # 34 * 128 -> MXFP8 32-aligned (0-padded rows/cols)
VISION_PATCH_SIZE = 16
VISION_PATCH_FEATURES = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE  # 768
VISION_CLS_TOKENS = 10
VISION_POS_GRID = 128               # 128 x 128 = 16,384 learned positional embeddings
VISION_LN_EPS = 1e-6
VISION_SUMMARY_DIM = 2 * VISION_HIDDEN  # 2304 (summary_idxs = [0, 1])
VISION_NECK_CONV2_IN = 4 * HIDDEN       # 4096 (4 horizontally adjacent tokens)

# Tight NaViT patch capacities (max = 128 * 104 = 13,312; 150 DPI A4 = 8,800; 220 DPI A4 = 11,776)
PATCH_CAPACITIES = (1024, 2048, 4096, 6144, 8192, 9216, 12288, 13312)
# Max vision features = (2048/16)*(1664/64) + 1 = 128*26 + 1 = 3,329 -> rounded up cleanly to 4,096
FEATURES_PER_REQUEST = 4096
MAX_IMAGES = 1

SUPPORTED_KV_DTYPES = ("bfloat16", "float8_e4m3fn")


def _pick_int(*values: object) -> int:
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0
    return 0


def matches_nemotron_parse_config(raw: Mapping[str, object]) -> bool:
    """Identify Nemotron-3.5-Parse / RadioMBartPrefixForCausalLM decoder-only checkpoints."""
    if not isinstance(raw, Mapping):
        return False
    archs = raw.get("architectures") or ()
    model_type = raw.get("model_type")
    if model_type != "nemotron_parse" and not any(
        a in archs for a in ("RadioMBartPrefixForCausalLM", "NemotronParseForConditionalGeneration")
    ):
        return False
    dec_raw = raw.get("decoder")
    dec = dec_raw if isinstance(dec_raw, Mapping) else {}
    layers = _pick_int(raw.get("num_hidden_layers"), dec.get("decoder_layers"))
    hidden = _pick_int(raw.get("hidden_size"), dec.get("d_model"))
    q_heads = _pick_int(raw.get("num_attention_heads"), dec.get("decoder_attention_heads"))
    kv_heads = _pick_int(
        raw.get("num_key_value_heads"),
        raw.get("self_attention_kv_heads"),
        dec.get("decoder_kv_heads"),
        dec.get("self_attention_kv_heads"),
    )
    ffn = _pick_int(raw.get("intermediate_size"), dec.get("decoder_ffn_dim"))
    vocab = _pick_int(raw.get("vocab_size"), dec.get("vocab_size"))
    return (
        not bool(raw.get("is_encoder_decoder", False))
        and layers == NUM_LAYERS
        and hidden == HIDDEN
        and q_heads == Q_HEADS
        and kv_heads == KV_HEADS
        and ffn == INTERMEDIATE
        and vocab == VOCABULARY
    )


@dataclass(frozen=True)
class NemotronParseConfig:
    raw: dict
    text: dict
    vision: dict
    has_vision: bool = True
    has_mtp: bool = True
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
        mtp: bool = True,
        online_mxfp8: bool = False,
        mxfp8_vision: bool = False,
        mxfp8_head: bool = False,
        fp8_vision_attn: bool = False,
        kv_dtype: str = "bfloat16",
    ) -> NemotronParseConfig:
        raw = json.loads((Path(snapshot) / "config.json").read_text())
        if not matches_nemotron_parse_config(raw):
            raise ValueError(f"{snapshot} is not a supported Nemotron-3.5-Parse checkpoint")
        if kv_dtype not in SUPPORTED_KV_DTYPES:
            raise ValueError(f"unsupported kv_dtype {kv_dtype!r}; expected one of {SUPPORTED_KV_DTYPES}")
        dec = raw["decoder"]
        enc = raw["encoder"]
        extra_heads = int(raw.get("num_extra_heads", dec.get("num_extra_heads", 0)))
        has_mtp = bool(mtp and extra_heads >= 1)
        return cls(
            raw=raw,
            text=dec,
            vision=enc,
            has_vision=bool(vision),
            has_mtp=has_mtp,
            online_mxfp8=bool(online_mxfp8),
            mxfp8_vision=bool(mxfp8_vision),
            mxfp8_head=bool(mxfp8_head),
            fp8_vision_attn=bool(fp8_vision_attn),
            kv_dtype=kv_dtype,
        )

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
    def num_extra_heads(self) -> int:
        return 1 if self.has_mtp else 0

    @property
    def kv_torch_dtype(self) -> torch.dtype:
        import torch

        return torch.float8_e4m3fn if self.kv_dtype == "float8_e4m3fn" else torch.bfloat16

    @property
    def kv_element_bytes(self) -> int:
        return 1 if self.kv_dtype == "float8_e4m3fn" else 2
