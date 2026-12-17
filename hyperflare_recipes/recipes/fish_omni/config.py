# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Model geometry and sharding configuration for FishOmni (realtime1-mini-thinker)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

PAGE_TOKENS = 64
AUDIO_MEL_BINS = 128
AUDIO_PAD_TOKEN_ID = 248076
AUDIO_FRAME_CAPACITIES = (100, 500, 3000)
AUDIO_FEATURES_PER_REQUEST = 390  # 3000 frames / 100 * 13 = 390 tokens (~30s)
AUDIO_MAX_CLIPS = 4
AUDIO_FRAMES_PER_FEATURE = 4  # divides 100, 500, 3000 cleanly for Helios AudioCapabilities::validate


def fish_omni_output_tokens(num_frames: int) -> int:
    """Exact Conv2d stride-2x3 output length per 100-frame block (13 tokens / 100 frames)."""
    leave = num_frames % 100
    if leave == 0:
        rem = 0
    else:
        f1 = (leave - 1) // 2 + 1
        f2 = (f1 - 1) // 2 + 1
        rem = (f2 - 1) // 2 + 1
    return (num_frames // 100) * 13 + rem


@dataclass(frozen=True)
class FishAudioEncoderConfig:
    d_model: int = 1280
    encoder_layers: int = 32
    encoder_attention_heads: int = 20
    encoder_ffn_dim: int = 5120
    downsample_hidden_size: int = 480
    num_mel_bins: int = 128
    output_dim: int = 2048
    n_window: int = 50
    rope_theta: float = 10000.0
    sliding_window_left: int = 255
    sliding_window_right: int = 0
    layer_norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.d_model // self.encoder_attention_heads

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FishAudioEncoderConfig":
        sw = raw.get("attention_window_size") or [255, 0]
        return cls(
            d_model=int(raw.get("d_model", 1280)),
            encoder_layers=int(raw.get("encoder_layers", 32)),
            encoder_attention_heads=int(raw.get("encoder_attention_heads", 20)),
            encoder_ffn_dim=int(raw.get("encoder_ffn_dim", 5120)),
            downsample_hidden_size=int(raw.get("downsample_hidden_size", 480)),
            num_mel_bins=int(raw.get("num_mel_bins", 128)),
            output_dim=int(raw.get("output_dim", 2048)),
            n_window=int(raw.get("n_window", 50)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            sliding_window_left=int(sw[0]),
            sliding_window_right=int(sw[1]),
        )


@dataclass(frozen=True)
class FishOmniConfig:
    text: dict[str, Any]
    audio: FishAudioEncoderConfig
    audio_pad_token_id: int = AUDIO_PAD_TOKEN_ID
    eos_token_id: int = 248044
    pad_token_id: int = 248044

    @classmethod
    def from_snapshot(cls, snapshot: Path | str) -> "FishOmniConfig":
        raw = json.loads((Path(snapshot) / "config.json").read_text())
        if raw.get("model_type") != "fish_omni":
            raise ValueError(f"expected model_type=fish_omni, got {raw.get('model_type')!r}")
        tc = dict(raw["text_config"])
        ac = FishAudioEncoderConfig.from_dict(raw["audio_encoder_config"])
        eos = raw.get("eos_token_id", tc.get("eos_token_id", 248044))
        if isinstance(eos, list):
            eos = int(eos[0])
        return cls(
            text=tc,
            audio=ac,
            audio_pad_token_id=int(raw.get("audio_pad_token_id", AUDIO_PAD_TOKEN_ID)),
            eos_token_id=int(eos),
            pad_token_id=int(raw.get("pad_token_id", eos)),
        )

    @property
    def hidden(self) -> int:
        return int(self.text["hidden_size"])

    @property
    def vocab_size(self) -> int:
        return int(self.text["vocab_size"])

    @property
    def num_layers(self) -> int:
        return int(self.text["num_hidden_layers"])

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self.text["layer_types"])

    @property
    def head_dim(self) -> int:
        return int(self.text["head_dim"])

    @property
    def rotary_dim(self) -> int:
        rp = self.text.get("rope_parameters") or {}
        factor = float(rp.get("partial_rotary_factor", 0.25))
        return int(round(self.head_dim * factor))

    @property
    def rope_theta(self) -> float:
        rp = self.text.get("rope_parameters") or {}
        return float(rp.get("rope_theta", 10000000.0))

    @property
    def rms_norm_eps(self) -> float:
        return float(self.text.get("rms_norm_eps", 1e-6))

    @property
    def num_experts(self) -> int:
        return int(self.text["num_experts"])

    @property
    def top_k(self) -> int:
        return int(self.text["num_experts_per_tok"])

    @property
    def moe_intermediate_size(self) -> int:
        return int(self.text["moe_intermediate_size"])

    @property
    def shared_expert_intermediate_size(self) -> int:
        return int(self.text["shared_expert_intermediate_size"])

    def _world(self, shard) -> int:
        return 1 if shard is None else int(shard.world_size)

    def local_attention_heads(self, shard=None) -> int:
        w = self._world(shard)
        n = int(self.text["num_attention_heads"])
        if n % w != 0:
            raise ValueError(f"num_attention_heads {n} not divisible by world_size {w}")
        return n // w

    def local_kv_heads(self, shard=None) -> int:
        w = self._world(shard)
        n = int(self.text["num_key_value_heads"])
        if n % w != 0:
            raise ValueError(f"num_key_value_heads {n} not divisible by world_size {w}")
        return n // w

    def local_gdn_k_heads(self, shard=None) -> int:
        w = self._world(shard)
        n = int(self.text["linear_num_key_heads"])
        if n % w != 0:
            raise ValueError(f"linear_num_key_heads {n} not divisible by world_size {w}")
        return n // w

    def local_gdn_v_heads(self, shard=None) -> int:
        w = self._world(shard)
        n = int(self.text["linear_num_value_heads"])
        if n % w != 0:
            raise ValueError(f"linear_num_value_heads {n} not divisible by world_size {w}")
        return n // w

    def local_gdn_conv_dim(self, shard=None) -> int:
        k_dim = self.local_gdn_k_heads(shard) * int(self.text["linear_key_head_dim"])
        v_dim = self.local_gdn_v_heads(shard) * int(self.text["linear_value_head_dim"])
        return 2 * k_dim + v_dim

    def local_shared_intermediate(self, shard=None) -> int:
        w = self._world(shard)
        return self.shared_expert_intermediate_size // w
