# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint configuration parsing for LLaDA3.0-Live Talker without heavy runtime imports."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import prod
from pathlib import Path

SAMPLE_RATE = 24_000
SAMPLES_PER_STEP = 1_920  # 80 ms per acoustic frame at 12.5 Hz -> 24 kHz
PAGE_TOKENS = 64
DEFAULT_CONTEXT = 8_192  # Matches talker/config.json "max_past": 8192
DEFAULT_PREFILL_CHUNK = 256
MAX_HEADER_TOKENS = 160

LANGUAGES: tuple[str, ...] = (
    "chinese",
    "english",
    "french",
    "german",
    "italian",
    "japanese",
    "korean",
    "portuguese",
    "russian",
    "spanish",
)


def resolve_talker_dir(snapshot: Path | str) -> Path:
    """Resolve the Talker component directory from either a root or component snapshot."""
    root = Path(snapshot)
    nested = root / "talker"
    if (nested / "config.json").is_file():
        return nested
    return root


@dataclass(frozen=True)
class TalkerBackboneConfig:
    """28-layer dual-track autoregressive Talker backbone dimensions."""

    vocab_size: int
    text_vocab_size: int
    hidden_size: int
    text_hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    attention_bias: bool
    num_code_groups: int
    codec_pad_id: int
    codec_bos_id: int
    codec_eos_token_id: int
    codec_seg_eos_id: int
    codec_think_id: int
    codec_nothink_id: int
    codec_think_bos_id: int
    codec_think_eos_id: int
    language_ids: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class TemporalMTPConfig:
    """19-layer (4 shared + 15 residual) across-frame Temporal Codebook MTP dimensions."""

    backbone_dim: int
    dim: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    shared_layers: int
    num_codebooks: int
    vocab_size: int
    norm_eps: float
    rope_theta: float
    attention_gate: bool
    residual_stream: bool

    @property
    def num_residual(self) -> int:
        return self.num_codebooks - 1

    @property
    def total_layers(self) -> int:
        return self.shared_layers + self.num_residual


@dataclass(frozen=True)
class Code2WavDecoderConfig:
    """12.5 Hz -> 24 kHz causal 1-frame FP32 Code2Wav vocoder dimensions."""

    codebook_size: int
    codebook_dim: int
    num_quantizers: int
    num_semantic_quantizers: int
    latent_dim: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int
    attention_bias: bool
    decoder_dim: int
    upsampling_ratios: tuple[int, ...]
    upsample_rates: tuple[int, ...]

    @property
    def samples_per_frame(self) -> int:
        return int(prod(self.upsampling_ratios) * prod(self.upsample_rates))


@dataclass(frozen=True)
class LLaDA3LiveTalkerConfig:
    """Complete LLaDA3.0-Live Talker checkpoint configuration."""

    talker: TalkerBackboneConfig
    mtp: TemporalMTPConfig
    decoder: Code2WavDecoderConfig
    sample_rate: int
    samples_per_frame: int
    feedback_codebooks: int
    default_speaker_id: int
    im_start_token_id: int
    im_end_token_id: int
    tts_pad_token_id: int
    tts_bos_token_id: int
    tts_eos_token_id: int
    seg_text_eos_token_id: int
    mtp_keep_recent_frames: int
    mtp_top_k: int
    sliding_seen: int
    pad_after: int

    @classmethod
    def from_snapshot(cls, snapshot: Path | str) -> LLaDA3LiveTalkerConfig:
        talker_dir = resolve_talker_dir(snapshot)
        raw = json.loads((talker_dir / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> LLaDA3LiveTalkerConfig:
        tc = raw["talker_config"]
        mc = raw["mtp_config"]
        dc = raw["decoder_config"]

        raw_langs = tc.get("codec_language_id", {})
        lang_pairs = tuple((name, int(raw_langs[name])) for name in LANGUAGES if name in raw_langs)
        if len(lang_pairs) != len(LANGUAGES):
            missing = [name for name in LANGUAGES if name not in raw_langs]
            raise ValueError(f"Talker config is missing codec_language_id entries: {missing}")

        talker_cfg = TalkerBackboneConfig(
            vocab_size=int(tc["vocab_size"]),
            text_vocab_size=int(tc["text_vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            text_hidden_size=int(tc.get("text_hidden_size", tc["hidden_size"])),
            intermediate_size=int(tc["intermediate_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc.get("head_dim", int(tc["hidden_size"]) // int(tc["num_attention_heads"]))),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(tc.get("rope_theta", 1_000_000.0)),
            attention_bias=bool(tc.get("attention_bias", False)),
            num_code_groups=int(tc.get("num_code_groups", 16)),
            codec_pad_id=int(tc.get("codec_pad_id", 2148)),
            codec_bos_id=int(tc.get("codec_bos_id", 2149)),
            codec_eos_token_id=int(tc.get("codec_eos_token_id", 2150)),
            codec_seg_eos_id=int(tc.get("codec_seg_eos_id", 2158)),
            codec_think_id=int(tc.get("codec_think_id", 2154)),
            codec_nothink_id=int(tc.get("codec_nothink_id", 2155)),
            codec_think_bos_id=int(tc.get("codec_think_bos_id", 2156)),
            codec_think_eos_id=int(tc.get("codec_think_eos_id", 2157)),
            language_ids=lang_pairs,
        )

        mtp_cfg = TemporalMTPConfig(
            backbone_dim=int(mc["backbone_dim"]),
            dim=int(mc["dim"]),
            intermediate_size=int(mc["intermediate_size"]),
            num_heads=int(mc["num_heads"]),
            num_kv_heads=int(mc["num_kv_heads"]),
            head_dim=int(mc["head_dim"]),
            shared_layers=int(mc["shared_layers"]),
            num_codebooks=int(mc["num_codebooks"]),
            vocab_size=int(mc["vocab_size"]),
            norm_eps=float(mc.get("norm_eps", 1e-6)),
            rope_theta=float(mc.get("rope_theta", 1_000_000.0)),
            attention_gate=bool(mc.get("attention_gate", True)),
            residual_stream=bool(mc.get("residual_stream", True)),
        )

        dec_cfg = Code2WavDecoderConfig(
            codebook_size=int(dc["codebook_size"]),
            codebook_dim=int(dc.get("codebook_dim", 512)),
            num_quantizers=int(dc["num_quantizers"]),
            num_semantic_quantizers=int(dc.get("num_semantic_quantizers", 1)),
            latent_dim=int(dc["latent_dim"]),
            hidden_size=int(dc["hidden_size"]),
            intermediate_size=int(dc["intermediate_size"]),
            num_hidden_layers=int(dc["num_hidden_layers"]),
            num_attention_heads=int(dc["num_attention_heads"]),
            num_key_value_heads=int(dc["num_key_value_heads"]),
            head_dim=int(dc.get("head_dim", int(dc["hidden_size"]) // int(dc["num_attention_heads"]))),
            rms_norm_eps=float(dc.get("rms_norm_eps", 1e-5)),
            rope_theta=float(dc.get("rope_theta", 10_000.0)),
            sliding_window=int(dc.get("sliding_window", 72)),
            attention_bias=bool(dc.get("attention_bias", False)),
            decoder_dim=int(dc["decoder_dim"]),
            upsampling_ratios=tuple(int(r) for r in dc["upsampling_ratios"]),
            upsample_rates=tuple(int(r) for r in dc["upsample_rates"]),
        )

        speakers = raw.get("speakers", {})
        default_spk_name = str(raw.get("default_speaker", "llada_female"))
        spk_entry = speakers.get(default_spk_name, speakers.get("default", {"id": 3011}))
        speaker_id = int(spk_entry["id"]) if isinstance(spk_entry, dict) else int(spk_entry)

        samples_per_frame = int(raw.get("samples_per_frame", dec_cfg.samples_per_frame))
        if samples_per_frame != dec_cfg.samples_per_frame:
            raise ValueError(
                f"samples_per_frame={samples_per_frame} disagrees with decoder upsample product "
                f"{dec_cfg.samples_per_frame}"
            )

        return cls(
            talker=talker_cfg,
            mtp=mtp_cfg,
            decoder=dec_cfg,
            sample_rate=int(raw.get("sample_rate", SAMPLE_RATE)),
            samples_per_frame=samples_per_frame,
            feedback_codebooks=int(raw.get("feedback_codebooks", 16)),
            default_speaker_id=speaker_id,
            im_start_token_id=int(raw.get("im_start_token_id", 151644)),
            im_end_token_id=int(raw.get("im_end_token_id", 151645)),
            tts_pad_token_id=int(raw.get("tts_pad_token_id", 151671)),
            tts_bos_token_id=int(raw.get("tts_bos_token_id", 151672)),
            tts_eos_token_id=int(raw.get("tts_eos_token_id", 151673)),
            seg_text_eos_token_id=int(raw.get("seg_text_eos_token_id", 151690)),
            mtp_keep_recent_frames=int(raw.get("default_mtp_keep_recent_frames", 32)),
            mtp_top_k=int(raw.get("default_mtp_top_k", 50)),
            sliding_seen=int(raw.get("default_sliding_seen", 128)),
            pad_after=int(raw.get("default_pad_after", 4)),
        )
