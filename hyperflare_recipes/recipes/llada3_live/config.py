# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration parsing and audio/hybrid geometry validation for LLaDA3.0-Live Thinker.

Imports no GPU, PyTorch, or Transformers modules so CLI resolution and planning
execute offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

PAGE_TOKENS = 64
LATENT_DIM = 576
LATENT_PAGE_BYTES = PAGE_TOKENS * LATENT_DIM * 2  # 73,728 bytes (64 BF16 records of width 576)

DEFAULT_CONTEXT = 32_768
MAX_DECLARED_CONTEXT = 262_144

AUDIO_SAMPLE_RATE = 16_000
AUDIO_CHANNELS = 1
AUDIO_N_FFT = 400
AUDIO_HOP_LENGTH = 160
AUDIO_MIN_SAMPLES = AUDIO_HOP_LENGTH  # 10 ms minimum for 1 valid mel frame
AUDIO_NUM_MEL_BINS = 128
AUDIO_MEL_WINDOW = 100  # 2 * n_window (n_window = 50)
AUDIO_TOKENS_PER_100_FRAMES = 13
AUDIO_ATTN_WINDOW = 104  # 13 * (n_window_infer // 100) where n_window_infer = 800

AUDIO_CHUNK_SECONDS = 30
AUDIO_CHUNK_SAMPLES = AUDIO_SAMPLE_RATE * AUDIO_CHUNK_SECONDS  # 480,000 samples
AUDIO_MEL_FRAMES_PER_CHUNK = AUDIO_CHUNK_SAMPLES // AUDIO_HOP_LENGTH  # 3,000 mel frames
AUDIO_TOKENS_PER_CHUNK = (AUDIO_MEL_FRAMES_PER_CHUNK // AUDIO_MEL_WINDOW) * AUDIO_TOKENS_PER_100_FRAMES  # 390 tokens

DEFAULT_MAX_AUDIO_CHUNKS = 2  # 60 s = 960,000 samples = 780 tokens
MIN_MAX_AUDIO_CHUNKS = 1
MAX_MAX_AUDIO_CHUNKS = 60

MIN_MAX_COMPUTE_SMS = 16
MAX_MAX_COMPUTE_SMS = 512

DEFAULT_AUDIO_TOKEN_ID = 157_168
DEFAULT_AUDIO_START_TOKEN_ID = 157_169
DEFAULT_AUDIO_END_TOKEN_ID = 157_170
DEFAULT_EOS_TOKEN_ID = 157_198


def validate_max_compute_sms(max_compute_sms: int | None) -> int | None:
    """Validate optional active compute SM cap for cross-SKU SM120 portability."""
    if max_compute_sms is None:
        return None
    if type(max_compute_sms) is not int or not (MIN_MAX_COMPUTE_SMS <= max_compute_sms <= MAX_MAX_COMPUTE_SMS):
        raise ValueError(
            f"max_compute_sms must be None or an integer in [{MIN_MAX_COMPUTE_SMS}, {MAX_MAX_COMPUTE_SMS}], "
            f"got {max_compute_sms!r}"
        )
    return max_compute_sms


def validate_max_audio_chunks(max_chunks: int) -> int:
    """Validate the number of 30-second audio chunks accepted per request."""
    if type(max_chunks) is not int or not (MIN_MAX_AUDIO_CHUNKS <= max_chunks <= MAX_MAX_AUDIO_CHUNKS):
        raise ValueError(
            f"max_audio_chunks must be an integer in [{MIN_MAX_AUDIO_CHUNKS}, {MAX_MAX_AUDIO_CHUNKS}], "
            f"got {max_chunks!r}"
        )
    return max_chunks


def audio_max_samples(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> int:
    """Return maximum PCM sample capacity at 16 kHz for ``max_chunks`` 30-second chunks."""
    return validate_max_audio_chunks(max_chunks) * AUDIO_CHUNK_SAMPLES


def audio_max_mel_frames(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> int:
    """Return maximum mel-spectrogram frame capacity for ``max_chunks`` 30-second chunks."""
    return validate_max_audio_chunks(max_chunks) * AUDIO_MEL_FRAMES_PER_CHUNK


def audio_max_tokens(max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS) -> int:
    """Return maximum projected audio token count for ``max_chunks`` 30-second chunks."""
    return validate_max_audio_chunks(max_chunks) * AUDIO_TOKENS_PER_CHUNK


def audio_padded_window_tokens(max_tokens: int, window: int = AUDIO_ATTN_WINDOW) -> int:
    """Round ``max_tokens`` up to a positive multiple of ``window`` for static block-diagonal attention."""
    if max_tokens <= 0 or window <= 0:
        raise ValueError("audio_padded_window_tokens requires positive max_tokens and window")
    return ((max_tokens + window - 1) // window) * window


def audio_tokens_for_samples(samples: int) -> int:
    """Return the exact ``<|audio_pad|>`` soft-token count for ``samples`` 16 kHz PCM samples.

    Matches ``WhisperFeatureExtractor(padding=False, truncation=False)`` followed by
    ``LLaDA3LiveAudioEncoder.forward``: ``mel_frames = samples // 160``, producing
    ``(mel_frames // 100) * 13 + ((mel_frames % 100 + 7) // 8)`` tokens when
    ``mel_frames > 0`` (for example, 6,400 samples = 400 ms -> 40 mel frames -> 5 tokens).
    """
    if samples < AUDIO_MIN_SAMPLES:
        return 0
    mel_frames = samples // AUDIO_HOP_LENGTH
    return (mel_frames // AUDIO_MEL_WINDOW) * AUDIO_TOKENS_PER_100_FRAMES + (
        (mel_frames % AUDIO_MEL_WINDOW + 7) // 8
    )


def resolve_thinker_dir(snapshot: str | Path) -> Path:
    """Resolve the Thinker subdirectory from either a unified root snapshot or a standalone Thinker path."""
    root = Path(snapshot).resolve()
    thinker_sub = root / "thinker"
    if (thinker_sub / "config.json").is_file():
        return thinker_sub
    return root


@dataclass(frozen=True)
class LLaDA3LiveAudioConfig:
    """Validated audio encoder and multimodal adapter geometry for LLaDA3.0-Live Thinker."""

    d_model: int
    num_mel_bins: int
    encoder_layers: int
    encoder_attention_heads: int
    encoder_ffn_dim: int
    downsample_hidden_size: int
    n_window: int
    n_window_infer: int
    max_position_embeddings: int
    adapter_hidden_dim: int
    adapter_output_dim: int

    @property
    def head_dim(self) -> int:
        return self.d_model // self.encoder_attention_heads

    @property
    def mel_chunk_frames(self) -> int:
        return 2 * self.n_window

    @property
    def cnn_out_features(self) -> int:
        return self.downsample_hidden_size * ((self.num_mel_bins + 7) // 8)

    @property
    def window_tokens(self) -> int:
        return self.max_position_embeddings * (self.n_window_infer // self.mel_chunk_frames)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, expected_output_dim: int) -> LLaDA3LiveAudioConfig:
        d_model = int(raw["d_model"])
        heads = int(raw["encoder_attention_heads"])
        if d_model <= 0 or heads <= 0 or d_model % heads != 0:
            raise ValueError(f"audio d_model={d_model} must be positive and divisible by heads={heads}")
        num_mel_bins = int(raw.get("num_mel_bins", AUDIO_NUM_MEL_BINS))
        if num_mel_bins != AUDIO_NUM_MEL_BINS:
            raise ValueError(f"LLaDA3.0-Live audio encoder requires num_mel_bins={AUDIO_NUM_MEL_BINS}, got {num_mel_bins}")
        n_window = int(raw.get("n_window", 50))
        n_window_infer = int(raw.get("n_window_infer", 800))
        max_pos = int(raw.get("max_position_embeddings", AUDIO_TOKENS_PER_100_FRAMES))
        if 2 * n_window != AUDIO_MEL_WINDOW or max_pos != AUDIO_TOKENS_PER_100_FRAMES:
            raise ValueError(
                f"LLaDA3.0-Live audio encoder requires n_window=50 and max_position_embeddings=13, "
                f"got n_window={n_window}, max_position_embeddings={max_pos}"
            )
        if n_window_infer <= 0 or n_window_infer % (2 * n_window) != 0:
            raise ValueError(f"n_window_infer={n_window_infer} must be a positive multiple of {2 * n_window}")
        if str(raw.get("activation_function", "gelu")) != "gelu" or str(raw.get("adapter_activation", "gelu")) != "gelu":
            raise ValueError("LLaDA3.0-Live audio encoder requires GELU encoder and projector activations")
        if int(raw.get("adapter_num_layers", 2)) != 2:
            raise ValueError("LLaDA3.0-Live audio projector requires adapter_num_layers=2")
        adapter_out = int(raw["adapter_output_dim"])
        if adapter_out != expected_output_dim:
            raise ValueError(
                f"audio adapter_output_dim={adapter_out} must match text hidden_size={expected_output_dim}"
            )
        return cls(
            d_model=d_model,
            num_mel_bins=num_mel_bins,
            encoder_layers=int(raw["encoder_layers"]),
            encoder_attention_heads=heads,
            encoder_ffn_dim=int(raw["encoder_ffn_dim"]),
            downsample_hidden_size=int(raw["downsample_hidden_size"]),
            n_window=n_window,
            n_window_infer=n_window_infer,
            max_position_embeddings=max_pos,
            adapter_hidden_dim=int(raw["adapter_hidden_dim"]),
            adapter_output_dim=adapter_out,
        )


@dataclass(frozen=True)
class LLaDA3LiveConfig:
    """Validated hybrid KDA + Dense MLA + MoE + Audio configuration for LLaDA3.0-Live Thinker."""

    raw: dict[str, Any]
    text: dict[str, Any]
    audio: LLaDA3LiveAudioConfig
    layer_types: tuple[str, ...]
    audio_token_id: int
    bos_token_id: int
    eos_token_ids: tuple[int, ...]
    pad_token_id: int
    mask_token_id: int | None
    valid_vocab_size: int

    @property
    def num_layers(self) -> int:
        return len(self.layer_types)

    @property
    def hidden_size(self) -> int:
        return int(self.text["hidden_size"])

    @property
    def vocab_size(self) -> int:
        return int(self.text["vocab_size"])

    @property
    def num_attention_heads(self) -> int:
        return int(self.text["num_attention_heads"])

    @property
    def head_dim(self) -> int:
        return int(self.text["head_dim"])

    @property
    def intermediate_size(self) -> int:
        return int(self.text["intermediate_size"])

    @property
    def q_lora_rank(self) -> int:
        return int(self.text["q_lora_rank"])

    @property
    def kv_lora_rank(self) -> int:
        return int(self.text["kv_lora_rank"])

    @property
    def qk_nope_head_dim(self) -> int:
        return int(self.text["qk_nope_head_dim"])

    @property
    def qk_rope_head_dim(self) -> int:
        return int(self.text["qk_rope_head_dim"])

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def v_head_dim(self) -> int:
        return int(self.text["v_head_dim"])

    @property
    def rope_theta(self) -> float:
        return float(self.text["rope_theta"])

    @property
    def max_position_embeddings(self) -> int:
        return int(self.text.get("max_position_embeddings", MAX_DECLARED_CONTEXT))

    @property
    def rms_norm_eps(self) -> float:
        return float(self.text.get("rms_norm_eps", 1e-6))

    @property
    def layer_group_size(self) -> int:
        return int(self.text.get("layer_group_size", 4))

    @property
    def short_conv_kernel_size(self) -> int:
        return int(self.text.get("short_conv_kernel_size", 4))

    @property
    def kda_lower_bound(self) -> float:
        return float(self.text.get("kda_lower_bound", -5.0))

    @property
    def first_k_dense_replace(self) -> int:
        return int(self.text.get("first_k_dense_replace", 1))

    @property
    def num_experts(self) -> int:
        return int(self.text.get("num_experts", 0))

    @property
    def num_experts_per_tok(self) -> int:
        return int(self.text.get("num_experts_per_tok", 8))

    @property
    def moe_intermediate_size(self) -> int:
        return int(self.text["moe_intermediate_size"])

    @property
    def shared_intermediate_size(self) -> int:
        return int(self.text["moe_shared_expert_intermediate_size"]) * int(
            self.text.get("num_shared_experts", 1)
        )

    @property
    def n_group(self) -> int:
        return int(self.text.get("n_group", 8))

    @property
    def topk_group(self) -> int:
        return int(self.text.get("topk_group", 4))

    @property
    def norm_topk_prob(self) -> bool:
        return bool(self.text.get("norm_topk_prob", True))

    @property
    def routed_scaling_factor(self) -> float:
        return float(self.text.get("routed_scaling_factor", 2.5))

    @property
    def tie_word_embeddings(self) -> bool:
        return bool(self.text.get("tie_word_embeddings", False))

    @property
    def kda_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.layer_types) if k == "kda")

    @property
    def mla_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.layer_types) if k == "mla")

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.num_experts > 0 and layer_idx >= self.first_k_dense_replace

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LLaDA3LiveConfig:
        thinker = raw.get("thinker_config", raw)
        if not isinstance(thinker, dict) or "text_config" not in thinker or "audio_config" not in thinker:
            raise ValueError("LLaDA3.0-Live Thinker config.json requires text_config and audio_config")
        text = dict(thinker["text_config"])
        num_layers = int(text["num_hidden_layers"])
        group_size = int(text.get("layer_group_size", 4))
        if num_layers <= 0 or group_size <= 1:
            raise ValueError(
                f"LLaDA3.0-Live requires positive num_hidden_layers={num_layers} and layer_group_size={group_size} > 1"
            )
        layer_types = tuple(
            "kda" if (idx + 1) % group_size != 0 else "mla"
            for idx in range(num_layers)
        )
        if int(text["head_dim"]) != 128:
            raise ValueError(f"LLaDA3.0-Live KDA requires head_dim=128, got {text['head_dim']}")
        if int(text["kv_lora_rank"]) != 512 or int(text["qk_rope_head_dim"]) != 64:
            raise ValueError(
                "LLaDA3.0-Live Dense MLA LATENT_576 cache requires kv_lora_rank=512 and qk_rope_head_dim=64"
            )
        if int(text["qk_nope_head_dim"]) != 128 or int(text["v_head_dim"]) != 128:
            raise ValueError("LLaDA3.0-Live Dense MLA requires qk_nope_head_dim=128 and v_head_dim=128")
        if not bool(text.get("rope_interleave", True)):
            raise ValueError("LLaDA3.0-Live Dense MLA requires rope_interleave=True")
        if not bool(text.get("no_kda_lora", True)) or not bool(text.get("kda_safe_gate", True)):
            raise ValueError("LLaDA3.0-Live KDA requires no_kda_lora=True and kda_safe_gate=True")
        if int(text.get("short_conv_kernel_size", 4)) != 4:
            raise ValueError("LLaDA3.0-Live KDA requires short_conv_kernel_size=4")
        if float(text.get("kda_lower_bound", -5.0)) >= 0.0:
            raise ValueError("LLaDA3.0-Live KDA requires negative kda_lower_bound")
        if str(text.get("score_function", text.get("scoring_func", "sigmoid"))) != "sigmoid":
            raise ValueError("LLaDA3.0-Live MoE router requires sigmoid scoring")

        hidden_size = int(text["hidden_size"])
        audio = LLaDA3LiveAudioConfig.from_dict(thinker["audio_config"], expected_output_dim=hidden_size)

        vocab_size = int(text["vocab_size"])
        audio_token_id = int(thinker.get("audio_token_id", raw.get("audio_token_id", DEFAULT_AUDIO_TOKEN_ID)))
        if not 0 <= audio_token_id < vocab_size:
            raise ValueError(f"audio_token_id={audio_token_id} is outside vocab_size={vocab_size}")
        bos_token_id = int(text.get("bos_token_id", thinker.get("bos_token_id", 156_891)))
        eos_raw = text.get("eos_token_id", thinker.get("eos_token_id", DEFAULT_EOS_TOKEN_ID))
        eos_token_ids = (
            tuple(int(x) for x in eos_raw)
            if isinstance(eos_raw, (list, tuple))
            else (int(eos_raw),)
        )
        pad_token_id = int(text.get("pad_token_id", thinker.get("pad_token_id", 156_892)))
        raw_mask = text.get("mask_token_id")
        mask_token_id = int(raw_mask) if raw_mask is not None and 0 <= int(raw_mask) < vocab_size else None
        spec_cfg = text.get("self_spec_config") or {}
        valid_vocab = int(spec_cfg.get("valid_vocab_size", vocab_size))
        if not 0 < valid_vocab <= vocab_size:
            valid_vocab = vocab_size

        return cls(
            raw=raw,
            text=text,
            audio=audio,
            layer_types=layer_types,
            audio_token_id=audio_token_id,
            bos_token_id=bos_token_id,
            eos_token_ids=eos_token_ids,
            pad_token_id=pad_token_id,
            mask_token_id=mask_token_id,
            valid_vocab_size=valid_vocab,
        )

    @classmethod
    def load(cls, snapshot: str | Path) -> LLaDA3LiveConfig:
        thinker_dir = resolve_thinker_dir(snapshot)
        raw = json.loads((thinker_dir / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)
