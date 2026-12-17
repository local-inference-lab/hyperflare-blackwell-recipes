# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration model for Qwen3-TTS-12Hz-1.7B-Base checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

SAMPLE_RATE = 24_000
FRAME_SAMPLES = 1920  # 12.5 Hz codec frame -> 80 ms @ 24 kHz
MAX_REF_SAMPLES = 24_000 * 15  # 15 seconds reference clip ceiling
AUDIO_FEATURE_SLOTS = 2
PAGE_TOKENS = 64

# Canonical language ordering declared in SpeechFrontendContract; index -> codec_language_id.
LANGUAGES = (
    "english",
    "chinese",
    "japanese",
    "korean",
    "french",
    "german",
    "spanish",
    "italian",
    "portuguese",
    "russian",
)


@dataclass(frozen=True)
class Qwen3TTSConfig:
    """Parsed checkpoint geometry for Qwen3-TTS-12Hz-Base (Talker + CodePredictor + SpeakerEncoder + 12Hz Decoder)."""

    raw: dict
    talker: dict
    code_predictor: dict
    speaker_encoder: dict
    speech_decoder: dict

    @classmethod
    def from_snapshot(cls, snapshot: str | Path) -> "Qwen3TTSConfig":
        root = Path(snapshot)
        raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
        st_cfg = json.loads((root / "speech_tokenizer" / "config.json").read_text(encoding="utf-8"))
        return cls(
            raw=raw,
            talker=raw["talker_config"],
            code_predictor=raw["talker_config"]["code_predictor_config"],
            speaker_encoder=raw.get("speaker_encoder_config", {"enc_dim": 2048, "sample_rate": SAMPLE_RATE}),
            speech_decoder=st_cfg["decoder_config"],
        )

    @property
    def hidden_size(self) -> int:
        return int(self.talker["hidden_size"])

    @property
    def text_hidden_size(self) -> int:
        return int(self.talker.get("text_hidden_size", self.hidden_size))

    @property
    def intermediate_size(self) -> int:
        return int(self.talker["intermediate_size"])

    @property
    def num_layers(self) -> int:
        return int(self.talker["num_hidden_layers"])

    @property
    def num_attention_heads(self) -> int:
        return int(self.talker["num_attention_heads"])

    @property
    def num_key_value_heads(self) -> int:
        return int(self.talker["num_key_value_heads"])

    @property
    def head_dim(self) -> int:
        return int(self.talker["head_dim"])

    @property
    def rms_norm_eps(self) -> float:
        return float(self.talker.get("rms_norm_eps", 1e-6))

    @property
    def rope_theta(self) -> float:
        return float(self.talker.get("rope_theta", 1_000_000.0))

    @property
    def codec_vocab_size(self) -> int:
        return int(self.talker["vocab_size"])

    @property
    def text_vocab_size(self) -> int:
        return int(self.talker["text_vocab_size"])

    @property
    def num_code_groups(self) -> int:
        return int(self.talker["num_code_groups"])

    @property
    def codec_bos_id(self) -> int:
        return int(self.talker["codec_bos_id"])

    @property
    def codec_eos_id(self) -> int:
        return int(self.talker["codec_eos_token_id"])

    @property
    def codec_pad_id(self) -> int:
        return int(self.talker["codec_pad_id"])

    @property
    def codec_think_id(self) -> int:
        return int(self.talker["codec_think_id"])

    @property
    def codec_nothink_id(self) -> int:
        return int(self.talker["codec_nothink_id"])

    @property
    def codec_think_bos_id(self) -> int:
        return int(self.talker["codec_think_bos_id"])

    @property
    def codec_think_eos_id(self) -> int:
        return int(self.talker["codec_think_eos_id"])

    @property
    def im_start_token_id(self) -> int:
        return int(self.raw["im_start_token_id"])

    @property
    def assistant_token_id(self) -> int:
        return int(self.raw["assistant_token_id"])

    @property
    def tts_bos_token_id(self) -> int:
        return int(self.raw["tts_bos_token_id"])

    @property
    def tts_eos_token_id(self) -> int:
        return int(self.raw["tts_eos_token_id"])

    @property
    def tts_pad_token_id(self) -> int:
        return int(self.raw["tts_pad_token_id"])

    @property
    def language_ids(self) -> tuple[int, ...]:
        mapping = self.talker["codec_language_id"]
        return tuple(int(mapping[lang]) for lang in LANGUAGES)

    @property
    def cp_hidden_size(self) -> int:
        return int(self.code_predictor["hidden_size"])

    @property
    def cp_intermediate_size(self) -> int:
        return int(self.code_predictor["intermediate_size"])

    @property
    def cp_num_layers(self) -> int:
        return int(self.code_predictor["num_hidden_layers"])

    @property
    def cp_num_heads(self) -> int:
        return int(self.code_predictor["num_attention_heads"])

    @property
    def cp_num_kv_heads(self) -> int:
        return int(self.code_predictor["num_key_value_heads"])

    @property
    def cp_head_dim(self) -> int:
        return int(self.code_predictor["head_dim"])

    @property
    def cp_vocab_size(self) -> int:
        return int(self.code_predictor["vocab_size"])

    @property
    def cp_rms_norm_eps(self) -> float:
        return float(self.code_predictor.get("rms_norm_eps", 1e-6))

    @property
    def cp_rope_theta(self) -> float:
        return float(self.code_predictor.get("rope_theta", 1_000_000.0))
