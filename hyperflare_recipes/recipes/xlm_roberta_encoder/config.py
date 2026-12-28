# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration and bucket geometry for XLM-RoBERTa-Large SM120 encoder recipes (bge-m3 & bge-reranker-v2-m3)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

HIDDEN = 1024
INTERMEDIATE = 4096
NUM_LAYERS = 24
NUM_HEADS = 16
HEAD_DIM = 64
LAYER_NORM_EPS = 1e-5

# Matched (packed_token_capacity, batch_capacity, max_seq_len_cap) CUDA-graph buckets covering
# single-query inputs through 64-sequence batches and 8,192-token long documents. All buckets
# share one 16,384-token activation scratch arena and per-packed-width GEMM plans, so long-context
# buckets add no extra weight or scratch VRAM and do not affect short/medium (<= 512-token) latency.
ENCODE_BUCKETS_512: tuple[tuple[int, int, int], ...] = (
    (64, 2, 64),
    (128, 4, 128),
    (256, 4, 256),
    (512, 8, 512),
    (1024, 16, 512),
    (2048, 32, 512),
    (4096, 32, 512),
    (6144, 32, 512),
    (8192, 64, 512),
    (16384, 64, 512),
)

ENCODE_BUCKETS_1024_EXTRA: tuple[tuple[int, int, int], ...] = (
    (1024, 2, 1024),
    (4096, 8, 1024),
    (8192, 16, 1024),
    (16384, 32, 1024),
)

ENCODE_BUCKETS_2048_EXTRA: tuple[tuple[int, int, int], ...] = (
    (2048, 2, 2048),
    (8192, 16, 2048),
    (16384, 32, 2048),
)

ENCODE_BUCKETS_4096_EXTRA: tuple[tuple[int, int, int], ...] = (
    (4096, 2, 4096),
    (16384, 8, 4096),
)

ENCODE_BUCKETS_8192_EXTRA: tuple[tuple[int, int, int], ...] = (
    (8192, 2, 8192),
    (16384, 4, 8192),
)

ENCODE_BUCKETS = ENCODE_BUCKETS_512

MAX_TOKENS = max(p for p, _, _ in ENCODE_BUCKETS_512)
MAX_BATCH = max(b for _, b, _ in ENCODE_BUCKETS_512)


def default_buckets_for(max_seq_len: int) -> tuple[tuple[int, int, int], ...]:
    buckets = list(ENCODE_BUCKETS_512)
    if max_seq_len > 512:
        buckets.extend(ENCODE_BUCKETS_1024_EXTRA)
    if max_seq_len > 1024:
        buckets.extend(ENCODE_BUCKETS_2048_EXTRA)
    if max_seq_len > 2048:
        buckets.extend(ENCODE_BUCKETS_4096_EXTRA)
    if max_seq_len > 4096:
        buckets.extend(ENCODE_BUCKETS_8192_EXTRA)
    return tuple(buckets)


def matches_xlmr_encoder_config(config_json: dict) -> bool:
    """Match 24-layer XLM-RoBERTa-Large encoder and cross-encoder checkpoints."""
    if config_json.get("model_type") != "xlm-roberta":
        return False
    return (
        int(config_json.get("hidden_size", 0)) == HIDDEN
        and int(config_json.get("num_hidden_layers", 0)) == NUM_LAYERS
        and int(config_json.get("num_attention_heads", 0)) == NUM_HEADS
        and int(config_json.get("intermediate_size", 0)) == INTERMEDIATE
    )


@dataclass(frozen=True)
class XlmrEncoderConfig:
    """Validated checkpoint configuration for XLM-RoBERTa-Large embedder or reranker."""

    mode: str  # "embed" or "rerank"
    vocab_size: int
    max_position_embeddings: int
    max_seq_len: int
    pad_token_id: int
    bos_token_id: int
    eos_token_id: int
    layer_norm_eps: float
    hidden_size: int = HIDDEN
    intermediate_size: int = INTERMEDIATE
    num_layers: int = NUM_LAYERS
    num_heads: int = NUM_HEADS
    head_dim: int = HEAD_DIM
    num_labels: int = 1
    qkv_scales: tuple[tuple[float, float, float], ...] | None = None

    @classmethod
    def load(cls, snapshot: Path) -> XlmrEncoderConfig:
        cfg_path = Path(snapshot) / "config.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not matches_xlmr_encoder_config(raw):
            raise ValueError(
                f"checkpoint {snapshot} is not a supported 24-layer H=1024 XLM-RoBERTa-Large encoder"
            )
        archs = raw.get("architectures") or []
        is_rerank = any("SequenceClassification" in str(a) for a in archs)
        pad_id = int(raw.get("pad_token_id", 1))
        bos_id = int(raw.get("bos_token_id", 0))
        eos_id = int(raw.get("eos_token_id", 2))
        max_pos = int(raw.get("max_position_embeddings", 514))
        # XLM-R positions start at pad_token_id + 1 (i.e. 2); reserve 2 slots for pad/offset.
        usable_pos = max(1, max_pos - (pad_id + 1))
        # Support full checkpoint positional range up to 8192 tokens via dynamic per-request buckets.
        max_seq_len = min(usable_pos, 8192)

        scales_path = Path(snapshot) / "fp8_attn_scales.json"
        qkv_scales = None
        if scales_path.is_file():
            raw_scales = json.loads(scales_path.read_text(encoding="utf-8")).get("qkv_scales")
            if raw_scales and len(raw_scales) == NUM_LAYERS:
                qkv_scales = tuple((float(q), float(k), float(v)) for q, k, v in raw_scales)

        return cls(
            mode="rerank" if is_rerank else "embed",
            vocab_size=int(raw["vocab_size"]),
            max_position_embeddings=max_pos,
            max_seq_len=max_seq_len,
            pad_token_id=pad_id,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            layer_norm_eps=float(raw.get("layer_norm_eps", LAYER_NORM_EPS)),
            num_labels=int(raw.get("num_labels", 1)),
            qkv_scales=qkv_scales,
        )
