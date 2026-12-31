# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Voxtral configuration constants, checkpoint validation, and TP geometry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import mxfp8_linear_bytes

PAGE_TOKENS = 128
DEFAULT_CONTEXT = 32_768

# Whisper large-v3 audio encoder and Voxtral 4x temporal downsampling geometry.
AUDIO_SAMPLE_RATE = 16_000
AUDIO_CHANNELS = 1
AUDIO_CHUNK_SECONDS = 30
AUDIO_CHUNK_SAMPLES = AUDIO_SAMPLE_RATE * AUDIO_CHUNK_SECONDS  # 480,000 samples / 30 s
AUDIO_N_FFT = 400
AUDIO_HOP_LENGTH = 160
AUDIO_NUM_MEL_BINS = 128
AUDIO_MEL_FRAMES_PER_CHUNK = AUDIO_CHUNK_SAMPLES // AUDIO_HOP_LENGTH  # 3,000 mel frames
AUDIO_SOURCE_POSITIONS = AUDIO_MEL_FRAMES_PER_CHUNK // 2  # 1,500 after stride-2 conv2
AUDIO_DOWNSAMPLE_FACTOR = 4
AUDIO_TOKENS_PER_CHUNK = AUDIO_SOURCE_POSITIONS // AUDIO_DOWNSAMPLE_FACTOR  # 375 tokens / 30 s

AUDIO_ENCODER_LAYERS = 32
AUDIO_ENCODER_HIDDEN = 1_280
AUDIO_ENCODER_HEADS = 20
AUDIO_ENCODER_HEAD_DIM = 64
AUDIO_ENCODER_INTERMEDIATE = 5_120
AUDIO_PROJECTOR_INPUT_DIM = AUDIO_ENCODER_HIDDEN * AUDIO_DOWNSAMPLE_FACTOR  # 5,120

AUDIO_TOKEN_ID = 24
BEGIN_AUDIO_TOKEN_ID = 25
TRANSCRIBE_TOKEN_ID = 34

DEFAULT_MAX_AUDIO_CHUNKS = 2
MIN_MAX_AUDIO_CHUNKS = 1
MAX_MAX_AUDIO_CHUNKS = 60

# Exact Whisper large-v3 audio tower byte footprint in Voxtral checkpoints:
# BF16 conv1/conv2/layer_norm/32 transformer blocks excluding embed_positions (1,270,097,920 B)
# plus FP32 embed_positions [1500, 1280] (7,680,000 B) = 1,277,777,920 B.
AUDIO_TOWER_BYTES = 1_277_777_920


def validate_max_audio_chunks(max_chunks: int) -> int:
    """Validate and return an audio chunk capacity in ``[MIN_MAX_AUDIO_CHUNKS, MAX_MAX_AUDIO_CHUNKS]``."""
    if type(max_chunks) is not int or not (MIN_MAX_AUDIO_CHUNKS <= max_chunks <= MAX_MAX_AUDIO_CHUNKS):
        raise ValueError(
            f"max_audio_chunks must be an integer in [{MIN_MAX_AUDIO_CHUNKS}, {MAX_MAX_AUDIO_CHUNKS}], "
            f"got {max_chunks!r}"
        )
    return max_chunks


def audio_max_samples(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> int:
    """Maximum 16 kHz mono PCM samples accepted for ``max_chunks`` 30-second Whisper chunks."""
    return validate_max_audio_chunks(max_chunks) * AUDIO_CHUNK_SAMPLES


def audio_max_tokens(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> int:
    """Maximum projected audio tokens emitted for ``max_chunks`` 30-second Whisper chunks."""
    return validate_max_audio_chunks(max_chunks) * AUDIO_TOKENS_PER_CHUNK


def audio_upload_bytes(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> int:
    """Device staging bytes for the ``audio_encode`` PCM upload buffer and scalar metadata."""
    return audio_max_samples(max_chunks) * 4 + 64


def audio_projector_bytes(text_hidden: int) -> int:
    """BF16 byte footprint of Voxtral's 2-layer multimodal projector for ``text_hidden``."""
    if type(text_hidden) is not int or text_hidden <= 0:
        raise ValueError(f"text_hidden must be a positive integer, got {text_hidden!r}")
    return (text_hidden * AUDIO_PROJECTOR_INPUT_DIM + text_hidden * text_hidden) * 2


def audio_tower_bytes(text_hidden: int) -> int:
    """Replicated resident byte footprint of Voxtral's audio tower plus multimodal projector."""
    return AUDIO_TOWER_BYTES + audio_projector_bytes(text_hidden)


def online_mxfp8_device_bytes_for_geometry(
    *,
    num_layers: int,
    hidden: int,
    intermediate: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    base_device_bytes: int,
) -> int | None:
    """Resident sharded decoder device bytes after online MXFP8 conversion of decoder BF16 linears.

    Converts ``qkv``, ``o_proj``, ``gate_up``, and ``down_proj`` across all decoder layers while
    retaining ``embed_tokens``, ``lm_head``, RMSNorms, ``audio_tower``, and ``multi_modal_projector``
    in checkpoint BF16/FP32 precision. Returns ``None`` when any projection input width is not
    32-aligned or conversion does not reduce device bytes.
    """
    if any(
        type(v) is not int or v <= 0
        for v in (num_layers, hidden, intermediate, num_heads, num_kv_heads, head_dim, base_device_bytes)
    ):
        return None
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    shapes = (
        (q_dim + 2 * kv_dim, hidden),
        (hidden, q_dim),
        (2 * intermediate, hidden),
        (hidden, intermediate),
    )
    if any(rows <= 0 or cols <= 0 or cols % 32 != 0 for rows, cols in shapes):
        return None
    bf16_linear = num_layers * sum(rows * cols * 2 for rows, cols in shapes)
    mxfp8_linear = num_layers * sum(mxfp8_linear_bytes(rows, cols) for rows, cols in shapes)
    saving = bf16_linear - mxfp8_linear
    if saving <= 0 or bf16_linear > base_device_bytes:
        return None
    return base_device_bytes - saving


def online_mxfp8_linear_shapes(
    config: VoxtralConfig,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
) -> tuple[tuple[int, int], ...]:
    """Per-layer fused decoder linear weight shapes ``(rows, cols)`` on ``shard``."""
    q_dim = config.local_heads(shard) * config.head_dim
    kv_dim = config.local_kv_heads(shard) * config.head_dim
    i0, i1 = config.intermediate_range(shard)
    local_inter = i1 - i0
    return (
        (q_dim + 2 * kv_dim, config.hidden),
        (config.hidden, q_dim),
        (2 * local_inter, config.hidden),
        (config.hidden, local_inter),
    )


def online_mxfp8_device_bytes(config: VoxtralConfig, base_device_bytes: int) -> int | None:
    """Resident sharded decoder device bytes for ``config`` after online MXFP8 conversion."""
    return online_mxfp8_device_bytes_for_geometry(
        num_layers=config.num_layers,
        hidden=config.hidden,
        intermediate=config.intermediate,
        num_heads=config.num_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        base_device_bytes=base_device_bytes,
    )


def audio_chunk_count(audio_samples: int, *, max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> int:
    """Return the number of 30-second Whisper chunks covering ``audio_samples`` (clamped to ``max_chunks``)."""
    limit = validate_max_audio_chunks(max_chunks)
    if audio_samples <= 0:
        return 0
    chunks = (audio_samples - 1) // AUDIO_CHUNK_SAMPLES + 1
    return min(chunks, limit)


def audio_token_count(audio_samples: int, *, max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> int:
    """Return the number of `[AUDIO]` placeholder tokens for ``audio_samples``."""
    return audio_chunk_count(audio_samples, max_chunks=max_chunks) * AUDIO_TOKENS_PER_CHUNK


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _is_positive_finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value)) and float(value) > 0.0


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def matches_supported_audio_contract(audio_config: Any) -> bool:
    """Return whether ``audio_config`` matches the 32-layer 1280-dim Whisper Voxtral encoder contract."""
    if audio_config is None:
        return False
    if isinstance(audio_config, (str, bytes, int, float, bool, list, tuple)):
        return False
    return (
        _field(audio_config, "model_type", "voxtral_encoder") == "voxtral_encoder"
        and _field(audio_config, "hidden_size") == AUDIO_ENCODER_HIDDEN
        and _field(audio_config, "num_hidden_layers") == AUDIO_ENCODER_LAYERS
        and _field(audio_config, "num_attention_heads") == AUDIO_ENCODER_HEADS
        and _field(audio_config, "num_key_value_heads", AUDIO_ENCODER_HEADS) == AUDIO_ENCODER_HEADS
        and _field(audio_config, "head_dim", AUDIO_ENCODER_HEAD_DIM) == AUDIO_ENCODER_HEAD_DIM
        and _field(audio_config, "intermediate_size") == AUDIO_ENCODER_INTERMEDIATE
        and _field(audio_config, "num_mel_bins", AUDIO_NUM_MEL_BINS) == AUDIO_NUM_MEL_BINS
        and _field(audio_config, "max_source_positions", AUDIO_SOURCE_POSITIONS) == AUDIO_SOURCE_POSITIONS
        and _field(audio_config, "activation_function", "gelu") == "gelu"
        and not bool(_field(audio_config, "scale_embedding", False))
    )


def validate_modeling_overrides(raw: Mapping[str, Any]) -> None:
    """Reject unsupported checkpoint overrides or quantization schemes."""
    if not isinstance(raw, Mapping):
        raise ValueError("Voxtral config.json must be a JSON object")
    if raw.get("baseten_modeling_overrides"):
        raise ValueError("Voxtral recipe does not support baseten_modeling_overrides")
    if raw.get("quantization_config"):
        raise ValueError("Voxtral recipe supports unquantized BF16 checkpoints only")


@dataclass(frozen=True)
class VoxtralConfig:
    """Validated structural configuration for Voxtral Mini 3B and Voxtral Small 24B."""

    architecture: str
    text: dict[str, Any]
    audio: dict[str, Any]
    audio_token_id: int
    projector_hidden_act: str
    tie_word_embeddings: bool

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> VoxtralConfig:
        validate_modeling_overrides(raw)
        architectures = raw.get("architectures")
        if not isinstance(architectures, (list, tuple)) or "VoxtralForConditionalGeneration" not in architectures:
            raise ValueError(
                f"Voxtral recipe requires architecture VoxtralForConditionalGeneration, got {architectures!r}"
            )
        if raw.get("model_type") != "voxtral":
            raise ValueError(f"Voxtral recipe requires model_type='voxtral', got {raw.get('model_type')!r}")
        dtype = raw.get("torch_dtype") or raw.get("dtype")
        if dtype is not None and dtype != "bfloat16":
            raise ValueError(f"Voxtral recipe requires BF16 checkpoints, got torch_dtype={dtype!r}")

        projector_act = raw.get("projector_hidden_act", "gelu")
        if projector_act != "gelu":
            raise ValueError(f"Voxtral recipe requires projector_hidden_act='gelu', got {projector_act!r}")

        raw_audio = raw.get("audio_config")
        if not isinstance(raw_audio, Mapping) or not matches_supported_audio_contract(raw_audio):
            raise ValueError(
                "Voxtral audio_config must match the 32-layer 1280-dim 20-head Whisper encoder contract"
            )

        raw_text = raw.get("text_config")
        if not isinstance(raw_text, Mapping):
            raise ValueError("Voxtral config.json requires a text_config object")
        if raw_text.get("model_type") != "llama":
            raise ValueError(f"Voxtral text_config requires model_type='llama', got {raw_text.get('model_type')!r}")
        if raw_text.get("hidden_act", "silu") != "silu":
            raise ValueError(f"Voxtral text_config requires hidden_act='silu', got {raw_text.get('hidden_act')!r}")
        if bool(raw_text.get("attention_bias", False)):
            raise ValueError("Voxtral text_config does not support attention_bias=True")
        if bool(raw_text.get("mlp_bias", False)):
            raise ValueError("Voxtral text_config does not support mlp_bias=True")
        if raw_text.get("rope_scaling") is not None:
            raise ValueError(f"Voxtral text_config does not support rope_scaling={raw_text.get('rope_scaling')!r}")
        if raw_text.get("sliding_window") is not None:
            raise ValueError(f"Voxtral text_config does not support sliding_window={raw_text.get('sliding_window')!r}")

        for key in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "max_position_embeddings",
        ):
            if not _is_positive_int(raw_text.get(key)):
                raise ValueError(f"Voxtral text_config.{key} must be a positive integer, got {raw_text.get(key)!r}")
        if not _is_positive_finite(raw_text.get("rms_norm_eps")):
            raise ValueError("Voxtral text_config.rms_norm_eps must be a positive finite number")
        if not _is_positive_finite(raw_text.get("rope_theta")):
            raise ValueError("Voxtral text_config.rope_theta must be a positive finite number")

        num_heads = int(raw_text["num_attention_heads"])
        num_kv_heads = int(raw_text["num_key_value_heads"])
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"Voxtral num_attention_heads ({num_heads}) must be divisible by num_key_value_heads ({num_kv_heads})"
            )
        head_dim = int(raw_text["head_dim"])
        if head_dim % 2 != 0:
            raise ValueError(f"Voxtral head_dim ({head_dim}) must be even")

        vocab_size = int(raw_text["vocab_size"])
        top_vocab = raw.get("vocab_size")
        if top_vocab is not None and top_vocab != vocab_size:
            raise ValueError(f"Voxtral top-level vocab_size ({top_vocab}) differs from text_config ({vocab_size})")
        top_hidden = raw.get("hidden_size")
        if top_hidden is not None and top_hidden != int(raw_text["hidden_size"]):
            raise ValueError(
                f"Voxtral top-level hidden_size ({top_hidden}) differs from text_config ({raw_text['hidden_size']})"
            )

        audio_token_id = raw.get("audio_token_id")
        if not _is_int(audio_token_id) or audio_token_id != AUDIO_TOKEN_ID or not (0 <= audio_token_id < vocab_size):
            raise ValueError(
                f"Voxtral audio_token_id must be {AUDIO_TOKEN_ID} within vocabulary [0, {vocab_size}), "
                f"got {audio_token_id!r}"
            )
        tie = bool(raw.get("tie_word_embeddings", raw_text.get("tie_word_embeddings", False)))
        return cls(
            architecture="VoxtralForConditionalGeneration",
            text=dict(raw_text),
            audio=dict(raw_audio),
            audio_token_id=audio_token_id,
            projector_hidden_act=projector_act,
            tie_word_embeddings=tie,
        )

    @classmethod
    def load(cls, snapshot: str | Path) -> VoxtralConfig:
        path = Path(snapshot) / "config.json"
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @property
    def hidden(self) -> int:
        return int(self.text["hidden_size"])

    @property
    def intermediate(self) -> int:
        return int(self.text["intermediate_size"])

    @property
    def num_layers(self) -> int:
        return int(self.text["num_hidden_layers"])

    @property
    def num_heads(self) -> int:
        return int(self.text["num_attention_heads"])

    @property
    def num_kv_heads(self) -> int:
        return int(self.text["num_key_value_heads"])

    @property
    def head_dim(self) -> int:
        return int(self.text["head_dim"])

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
    def max_position_embeddings(self) -> int:
        return int(self.text["max_position_embeddings"])

    def q_head_range(self, shard: TensorParallelShard) -> tuple[int, int]:
        return shard.partition(self.num_heads)

    def kv_head_range(self, shard: TensorParallelShard) -> tuple[int, int]:
        return shard.partition(self.num_kv_heads)

    def local_heads(self, shard: TensorParallelShard) -> int:
        start, end = self.q_head_range(shard)
        return end - start

    def local_kv_heads(self, shard: TensorParallelShard) -> int:
        start, end = self.kv_head_range(shard)
        return end - start

    def intermediate_range(self, shard: TensorParallelShard) -> tuple[int, int]:
        return shard.partition(self.intermediate)

    def vocabulary_partition(self, shard: TensorParallelShard) -> tuple[int, int, int]:
        start, end = shard.partition(self.vocabulary)
        return start, end, end - start

    def validate_shard(self, shard: TensorParallelShard) -> None:
        self.q_head_range(shard)
        self.kv_head_range(shard)
        self.intermediate_range(shard)
        self.vocabulary_partition(shard)

    def validate_online_mxfp8_shard(self, shard: TensorParallelShard) -> None:
        """Verify that every sharded decoder linear projection on ``shard`` has 32-aligned input width."""
        self.validate_shard(shard)
        if self.hidden % 32 != 0:
            raise ValueError(
                f"Voxtral online MXFP8 requires hidden_size divisible by 32, got {self.hidden}"
            )
        local_q = self.local_heads(shard) * self.head_dim
        if local_q % 32 != 0:
            raise ValueError(
                f"Voxtral online MXFP8 at TP{shard.world_size} requires local attention input width "
                f"({local_q}) divisible by 32"
            )
        i0, i1 = self.intermediate_range(shard)
        local_inter = i1 - i0
        if local_inter % 32 != 0:
            raise ValueError(
                f"Voxtral online MXFP8 at TP{shard.world_size} requires local MLP intermediate width "
                f"({local_inter}) divisible by 32"
            )
