# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Text geometry and ModelOpt quantization for the Glimmer 1.5 30B checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from ignition.preparation.quantization import quantized_layers

from .draft_config import DraftConfig

PAGE_TOKENS = 128
PREFIX = "model.language_model"


@dataclass(frozen=True)
class AttentionGeometry:
    heads: int
    kv_heads: int
    key_dim: int
    value_dim: int
    rotary_dim: int
    theta: float
    window: int

    def local(self, shard) -> tuple[int, int]:
        shard.partition(self.heads)
        first, last = shard.replicated_partition(self.kv_heads)
        return self.heads // shard.world_size, last - first


@dataclass(frozen=True)
class ModelConfig:
    text: dict
    quantization: dict
    draft: DraftConfig | None = None

    @classmethod
    def load(cls, snapshot: str | Path) -> ModelConfig:
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()))

    @classmethod
    def from_dict(cls, config: dict) -> ModelConfig:
        if (
            config.get("model_type") != "muse_glimmer"
            or config.get("architectures") != ["MuseGlimmerForConditionalGeneration"]
        ):
            raise ValueError("Muse-Glimmer requires MuseGlimmerForConditionalGeneration")
        c = config.get("text_config")
        if not isinstance(c, dict):
            raise ValueError("Muse-Glimmer config.json requires a text_config mapping")
        if (
            c.get("model_type") != "muse_glimmer_text"
            or c.get("hidden_activation") != "silu"
            or c.get("attention_bias", False)
            or c.get("tie_word_embeddings", False)
        ):
            raise ValueError("unsupported Muse-Glimmer text projection or embedding arithmetic")
        geometry = dict(hidden_size=6656, intermediate_size=19968, num_attention_heads=32,
                        num_key_value_heads=2, head_dim=128, num_hidden_layers=52, vocab_size=202048,
                        sliding_window=2048)
        for key, expected in geometry.items():
            if type(c.get(key)) is not int or c[key] != expected:
                raise ValueError(f"Muse Glimmer 1.5 30B requires {key}={expected}")
        if c.get("layer_types") != (["sliding_attention"] * 3 + ["full_attention"]) * 13:
            raise ValueError("Muse Glimmer 1.5 requires a full attention layer after each three sliding layers")
        if c.get("layer_rope_theta") != [500000.0, 500000.0, 500000.0, 0] * 13:
            raise ValueError("Muse Glimmer 1.5 uses rotary positions only on the sliding layers")
        rope_params = c.get("rope_parameters", {})
        if rope_params and rope_params.get("rope_type") != "default":
            raise ValueError(f"unsupported Muse-Glimmer rope_type {rope_params.get('rope_type')!r}")
        for scalar in (
            "rms_norm_eps",
            "post_norm_eps",
            "qk_scale_factor",
            "output_multiplier",
            "final_logit_softcapping",
        ):
            val = c.get(scalar)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"Muse-Glimmer requires positive finite {scalar}, got {val!r}")

        quant = quantized_layers(config)
        expected = {PREFIX + ".embed_tokens": "W4A16_NVFP4", "lm_head": "W4A16_NVFP4"}
        for layer in range(c["num_hidden_layers"]):
            base = f"{PREFIX}.layers.{layer}"
            for name in ("q", "k", "v", "gate", "o"):
                expected[f"{base}.self_attn.{name}_proj"] = "W4A16_NVFP4"
            for name in ("gate", "up", "down"):
                expected[f"{base}.mlp.{name}_proj"] = "NVFP4"
        for name, algo in expected.items():
            if quant.get(name) != {"quant_algo": algo, "group_size": 16}:
                raise ValueError(f"{name} requires ModelOpt {algo} with group size 16")
        return cls(text=c, quantization=quant)

    @property
    def layers(self) -> int:
        return self.text["num_hidden_layers"]

    @property
    def hidden(self) -> int:
        return self.text["hidden_size"]

    @property
    def intermediate(self) -> int:
        return self.text["intermediate_size"]

    @property
    def vocabulary(self) -> int:
        return self.text["vocab_size"]

    def attention(self, layer: int) -> AttentionGeometry:
        c = self.text
        theta = float(c["layer_rope_theta"][layer])
        return AttentionGeometry(
            heads=c["num_attention_heads"],
            kv_heads=c["num_key_value_heads"],
            key_dim=c["head_dim"],
            value_dim=c["head_dim"],
            rotary_dim=c["head_dim"] if theta > 0.0 else 0,
            theta=theta,
            window=c["sliding_window"] if c["layer_types"][layer] == "sliding_attention" else -1,
        )

    def vocabulary_partition(self, shard):
        first, last = shard.padded_partition(self.vocabulary, alignment=64)
        return first, min(last, self.vocabulary), last - first
