# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Text geometry and ModelOpt quantization for the Glimmer 1.5 30B checkpoint."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .draft_config import DraftConfig

PAGE_TOKENS = 128
PREFIX = "model.language_model"
VISION_PATCH_CAPACITIES = (1024, 4096, 16384)
VISION_MAX_IMAGES = 4
VISION_FEATURES = VISION_MAX_IMAGES * (VISION_PATCH_CAPACITIES[-1] // 4)
VISION_WIDTH = 6656
VISION_PIXEL_WIDTH = 1176
FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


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


def glimmer_quantized_layers(config: Mapping) -> tuple[dict, str | None]:
    """Validate ModelOpt MIXED_PRECISION metadata for Muse-Glimmer, allowing optional FP8 KV."""
    quant = config.get("quantization_config")
    if (
        not isinstance(quant, Mapping)
        or quant.get("quant_method") not in ("modelopt", "modelopt_mixed")
        or quant.get("quant_algo") != "MIXED_PRECISION"
    ):
        raise ValueError("expected modelopt MIXED_PRECISION quantization_config")
    kv_algo = quant.get("kv_cache_quant_algo")
    if kv_algo not in (None, "FP8"):
        raise ValueError(f"Muse-Glimmer supports unquantized or FP8 kv_cache_quant_algo, got {kv_algo!r}")
    layers = quant.get("quantized_layers")
    if not isinstance(layers, Mapping):
        raise ValueError("missing quantized_layers mapping")
    return dict(layers), kv_algo


def _is_nvfp4_entry(entry: object, algo: str) -> bool:
    return (
        isinstance(entry, Mapping)
        and entry.get("quant_algo") == algo
        and entry.get("group_size") == 16
        and entry.get("weight_scale_encoding") is None
        and entry.get("weight_block_size") in (None, [1, 16])
    )


def _is_mxfp8_entry(entry: object) -> bool:
    if not isinstance(entry, Mapping) or entry.get("quant_algo") != "MXFP8":
        return False
    if entry.get("weight_scale_encoding") is not None:
        return False
    group = entry.get("group_size")
    block = entry.get("weight_block_size")
    if block is not None and block != [1, 32]:
        return False
    return group == 32 or (group is None and block == [1, 32])


def _is_tensor_fp8_entry(entry: object) -> bool:
    return (
        isinstance(entry, Mapping)
        and entry.get("quant_algo") == "FP8"
        and entry.get("group_size") is None
        and entry.get("weight_scale_encoding") is None
        and entry.get("weight_block_size") is None
    )


def _layer_format_tag(entry: object) -> str | None:
    if _is_nvfp4_entry(entry, "W4A16_NVFP4"):
        return "w4a16_nvfp4"
    if _is_mxfp8_entry(entry):
        return "mxfp8"
    return None


@dataclass(frozen=True)
class ModelConfig:
    text: dict
    quantization: dict
    vision: dict | None = None
    draft: DraftConfig | None = None
    kv_cache_quant_algo: str | None = None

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

        quant, kv_algo = glimmer_quantized_layers(config)
        embed_name = PREFIX + ".embed_tokens"
        if embed_name in quant and not (
            _is_nvfp4_entry(quant[embed_name], "W4A16_NVFP4")
            or _is_nvfp4_entry(quant[embed_name], "NVFP4")
        ):
            raise ValueError(
                f"{embed_name} requires ModelOpt W4A16_NVFP4 or NVFP4 (group size 16) or unquantized BF16"
            )
        if (
            "lm_head" in quant
            and _layer_format_tag(quant["lm_head"]) is None
            and not _is_tensor_fp8_entry(quant["lm_head"])
        ):
            raise ValueError(
                "lm_head requires ModelOpt W4A16_NVFP4 (group size 16), MXFP8 (group size 32), per-tensor FP8, or BF16"
            )
        for layer in range(c["num_hidden_layers"]):
            base = f"{PREFIX}.layers.{layer}"
            qkvg_tags = []
            for name in ("q", "k", "v", "gate"):
                qname = f"{base}.self_attn.{name}_proj"
                tag = _layer_format_tag(quant.get(qname))
                if tag is None:
                    raise ValueError(f"{qname} requires ModelOpt W4A16_NVFP4 (group size 16) or MXFP8 (group size 32)")
                qkvg_tags.append(tag)
            if len(set(qkvg_tags)) != 1:
                raise ValueError(f"{base}.self_attn q/k/v/gate projections must share one quantization format")
            oname = f"{base}.self_attn.o_proj"
            if _layer_format_tag(quant.get(oname)) is None:
                raise ValueError(f"{oname} requires ModelOpt W4A16_NVFP4 (group size 16) or MXFP8 (group size 32)")
            for name in ("gate", "up", "down"):
                mname = f"{base}.mlp.{name}_proj"
                if not _is_nvfp4_entry(quant.get(mname), "NVFP4"):
                    raise ValueError(f"{mname} requires ModelOpt NVFP4 with group size 16")

        vision = config.get("vision_config")
        if vision is not None:
            if not isinstance(vision, dict):
                raise ValueError("Muse-Glimmer vision_config must be a mapping")
            if (
                config.get("image_token_id") != 200092
                or config.get("video_token_id") != 200091
                or config.get("out_hidden_size") != 6144
                or config.get("projector_hidden_size") != 4096
                or config.get("projector_hidden_act") != "gelu"
            ):
                raise ValueError("unsupported Muse-Glimmer multimodal projector or media token geometry")
            vision_expected = dict(
                model_type="muse_glimmer_vision",
                hidden_size=1536,
                intermediate_size=8960,
                num_attention_heads=16,
                num_hidden_layers=50,
                patch_size=14,
                patch_temporal=2,
                merge_size=2,
                pos_emb_height=32,
                pos_emb_width=32,
                hidden_act="gelu",
            )
            for key, expected_val in vision_expected.items():
                if vision.get(key) != expected_val:
                    raise ValueError(f"Muse Glimmer 1.5 vision requires {key}={expected_val!r}")
            layer_types = vision.get("layer_types")
            if (
                not isinstance(layer_types, list)
                or len(layer_types) != vision["num_hidden_layers"]
                or any(kind not in ("window_attention", "full_attention") for kind in layer_types)
            ):
                raise ValueError("unsupported Muse-Glimmer vision layer_types")
            v_eps = vision.get("layer_norm_eps")
            if isinstance(v_eps, bool) or not isinstance(v_eps, (int, float)) or not math.isfinite(v_eps) or v_eps <= 0:
                raise ValueError("Muse-Glimmer vision requires positive finite layer_norm_eps")
            v_rope = vision.get("rope_parameters", {})
            if not isinstance(v_rope, dict) or float(v_rope.get("rope_theta", -1)) <= 0:
                raise ValueError("Muse-Glimmer vision requires positive rope_parameters.rope_theta")
            for layer in range(vision["num_hidden_layers"]):
                vbase = f"model.vision_tower.layers.{layer}"
                for role in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc2"):
                    qname = f"{vbase}.{role}"
                    if qname in quant and not _is_mxfp8_entry(quant[qname]):
                        raise ValueError(f"{qname} requires ModelOpt MXFP8 with group size 32")
                fc1_name = f"{vbase}.mlp.fc1"
                if fc1_name in quant and _layer_format_tag(quant[fc1_name]) is None:
                    raise ValueError(
                        f"{fc1_name} requires ModelOpt W4A16_NVFP4 (group size 16) or MXFP8 (group size 32)"
                    )
        return cls(text=c, quantization=quant, vision=vision, kv_cache_quant_algo=kv_algo)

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
