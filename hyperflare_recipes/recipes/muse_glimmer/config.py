# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse-Glimmer-1.5-30B text geometry, EXL3 quantization validation, and 128-aligned TP sharding."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .draft_config import DraftConfig

PAGE_TOKENS = 128
HADAMARD_ALIGNMENT = 128
# Untouched BF16 vision tower (`model.vision_tower.*`, `model.vision_adapter.*`,
# `model.vision_projection.*`, 809 tensors) preserved by `-vb 16` EXL3 conversion.
VISION_TOWER_BF16_BYTES = 3_843_691_520
VISION_PREFIXES: tuple[str, ...] = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)

_EXL3_NATIVE_CODEBOOKS = ("mul1", "mcg")
_EXL3_MUL1_BITS = (1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
_EXL3_MCG_BITS = (2, 3, 4, 5, 6)
_EXL3_VISION_BITS = (6, 16)


def _normalize_rate(value: object, codebook: str) -> int | float:
    """Validate an EXL3 bitrate without importing PyTorch."""
    allowed = _EXL3_MUL1_BITS if codebook == "mul1" else _EXL3_MCG_BITS
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"unsupported EXL3 {codebook} bitrate {value!r}; expected one of {allowed}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"unsupported EXL3 {codebook} bitrate {value!r}; expected one of {allowed}")
    doubled = fval * 2.0
    if not doubled.is_integer():
        raise ValueError(f"unsupported EXL3 {codebook} bitrate {value!r}; expected one of {allowed}")
    half = int(doubled)
    canonical: int | float = half // 2 if half % 2 == 0 else half / 2.0
    if not any(type(v) is type(canonical) and v == canonical for v in allowed):
        raise ValueError(f"unsupported EXL3 {codebook} bitrate {value!r}; expected one of {allowed}")
    return canonical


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
class Exl3Spec:
    """Validated ExLlamaV3 quantization configuration for Muse-Glimmer dense weights."""

    codebook: str
    bits: int | float
    head_bits: int | float
    version: str | None = None
    vision_bits: int = 16


@dataclass(frozen=True)
class ModelConfig:
    text: dict
    quantization: dict
    exl3: Exl3Spec | None = None
    vision: dict | None = None
    draft: DraftConfig | None = None

    @classmethod
    def load(cls, snapshot: str | Path, *, draft_snapshot: str | Path | None = None) -> ModelConfig:
        config = cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()))
        if draft_snapshot is not None:
            from .draft_config import DraftConfig

            config = replace(config, draft=DraftConfig.load(draft_snapshot, config))
        return config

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
            or c.get("hidden_act", "silu") != "silu"
            or c.get("attention_bias", False)
            or c.get("tie_word_embeddings", False)
        ):
            raise ValueError("unsupported Muse-Glimmer text projection or embedding arithmetic")
        layers = c.get("num_hidden_layers")
        if type(layers) is not int or layers <= 0:
            raise ValueError("Muse-Glimmer requires a positive num_hidden_layers")
        for name in ("layer_types", "layer_rope_theta"):
            if not isinstance(c.get(name), list) or len(c[name]) != layers:
                raise ValueError(f"{name} must describe every Muse-Glimmer decoder layer")
        if any(v not in ("sliding_attention", "full_attention") for v in c["layer_types"]):
            raise ValueError("unsupported Muse-Glimmer attention layer type")
        if (
            c["num_attention_heads"] % c["num_key_value_heads"]
            or c["head_dim"] != 128
            or c["sliding_window"] <= 0
            or c["sliding_window"] % PAGE_TOKENS
            or c["hidden_size"] % HADAMARD_ALIGNMENT
            or c["intermediate_size"] % HADAMARD_ALIGNMENT
        ):
            raise ValueError("unsupported Muse-Glimmer attention or MLP geometry")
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

        q = config.get("quantization_config") or {}
        if not isinstance(q, dict):
            raise ValueError("Muse-Glimmer quantization_config must be a mapping when present")
        exl3 = cls._parse_exl3(q) if q else None
        vision = config.get("vision_config") if isinstance(config.get("vision_config"), dict) else None
        return cls(text=c, quantization=q, exl3=exl3, vision=vision)

    @staticmethod
    def _parse_exl3(q: dict) -> Exl3Spec:
        if q.get("quant_method") != "exl3":
            raise ValueError(
                f"Muse-Glimmer supports native EXL3 or BF16 checkpoints, got quant_method={q.get('quant_method')!r}"
            )
        codebook = str(q.get("codebook", "mul1")).strip().lower()
        if codebook not in _EXL3_NATIVE_CODEBOOKS:
            raise ValueError(
                f"Muse-Glimmer EXL3 requires codebook in {_EXL3_NATIVE_CODEBOOKS}, got {codebook!r}"
            )
        raw_bits = q.get("bits", q.get("avg_bits"))
        if raw_bits is None:
            raise ValueError("Muse-Glimmer EXL3 quantization_config must declare 'bits' or 'avg_bits'")
        bits = _normalize_rate(raw_bits, codebook)
        raw_head_bits = q.get("head_bits", 6)
        head_bits = _normalize_rate(raw_head_bits, codebook)
        vision_bits = q.get("vision_bits", 16)
        if type(vision_bits) is not int or vision_bits not in _EXL3_VISION_BITS:
            raise ValueError(
                f"Muse-Glimmer EXL3 supports vision_bits in {_EXL3_VISION_BITS} (-vb 6 or -vb 16), got vision_bits={vision_bits!r}"
            )
        version = q.get("version")
        return Exl3Spec(
            codebook=codebook,
            bits=bits,
            head_bits=head_bits,
            version=None if version is None else str(version),
            vision_bits=vision_bits,
        )

    @property
    def is_exl3(self) -> bool:
        return self.exl3 is not None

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

    @property
    def padded_vocabulary(self) -> int:
        return ((self.vocabulary + HADAMARD_ALIGNMENT - 1) // HADAMARD_ALIGNMENT) * HADAMARD_ALIGNMENT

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

    def validate_shard(self, shard) -> None:
        for layer in range(self.layers):
            geom = self.attention(layer)
            local_q, local_kv = geom.local(shard)
            if (local_q * geom.key_dim) % HADAMARD_ALIGNMENT != 0:
                raise ValueError(
                    f"Muse-Glimmer layer {layer} local query width {local_q * geom.key_dim} is not 128-aligned"
                )
            if (local_kv * geom.key_dim) % HADAMARD_ALIGNMENT != 0:
                raise ValueError(
                    f"Muse-Glimmer layer {layer} local KV width {local_kv * geom.key_dim} is not 128-aligned"
                )
        for extent in (self.hidden, self.intermediate):
            shard.partition(extent, alignment=HADAMARD_ALIGNMENT)

    def vocabulary_partition(self, shard) -> tuple[int, int, int]:
        """Return ``(first, last, width)`` over logical ``vocab_size`` with 128-aligned shard width."""
        width = (
            (self.padded_vocabulary + shard.world_size * HADAMARD_ALIGNMENT - 1)
            // (shard.world_size * HADAMARD_ALIGNMENT)
            * HADAMARD_ALIGNMENT
        )
        first = shard.rank * width
        last = min((shard.rank + 1) * width, self.vocabulary)
        return first, last, width

    def exl3_vocabulary_partition(self, shard) -> tuple[int, int, int]:
        """Return 128-aligned ``(first, last, width)`` over ExLlamaV3's padded ``lm_head`` rows."""
        width = (
            (self.padded_vocabulary + shard.world_size * HADAMARD_ALIGNMENT - 1)
            // (shard.world_size * HADAMARD_ALIGNMENT)
            * HADAMARD_ALIGNMENT
        )
        first = shard.rank * width
        last = min((shard.rank + 1) * width, self.padded_vocabulary)
        return first, last, width


def estimate_exl3_text_bytes(config: ModelConfig, *, world_size: int = 1) -> int:
    """Exact rank-local text-only resident weight bytes for a native EXL3 Muse-Glimmer checkpoint."""
    if not config.is_exl3:
        raise ValueError("estimate_exl3_text_bytes requires an EXL3 ModelConfig")
    spec = config.exl3
    hb = spec.bits * 2 if type(spec.bits) is int else int(spec.bits * 2)
    head_hb = spec.head_bits * 2 if type(spec.head_bits) is int else int(spec.head_bits * 2)
    h = config.hidden
    inter = config.intermediate
    v = config.vocabulary
    v_pad = config.padded_vocabulary
    q_dim = config.text["num_attention_heads"] * config.text["head_dim"]
    kv_heads = config.text["num_key_value_heads"]
    local_kv = max(1, kv_heads // world_size)
    local_kv_dim = local_kv * config.text["head_dim"]
    local_q_dim = q_dim // world_size
    local_inter = inter // world_size
    local_h = h // world_size
    shard_vocab = (
        (v_pad + world_size * HADAMARD_ALIGNMENT - 1)
        // (world_size * HADAMARD_ALIGNMENT)
        * HADAMARD_ALIGNMENT
    )

    def _trellis_bytes(out_dim: int, in_dim: int, half_bits: int) -> int:
        # trellis int16 [K/16, N/16, 8*hb] = K*N*hb/16 bytes + suh(K*2) + svh(N*2) + marker(4) + dummy(8)
        return (in_dim * out_dim * half_bits) // 16 + (in_dim + out_dim) * 2 + 4

    layer_linears = (
        (local_q_dim, h),
        (local_kv_dim, h),
        (local_kv_dim, h),
        (local_q_dim, h),
        (h, local_q_dim),
        (local_inter, h),
        (local_inter, h),
        (h, local_inter),
    )
    per_layer = 4 * h * 2 + sum(_trellis_bytes(n, k, hb) for n, k in layer_linears)
    embed_bytes = v * local_h * 2
    norm_bytes = h * 2
    head_bytes = _trellis_bytes(shard_vocab, h, head_hb)
    return config.layers * per_layer + embed_bytes + norm_bytes + head_bytes


def estimate_bf16_text_bytes(config: ModelConfig, *, world_size: int = 1) -> int:
    """Exact rank-local text-only resident weight bytes for a BF16 Muse-Glimmer checkpoint."""
    h = config.hidden
    inter = config.intermediate
    v = config.vocabulary
    q_dim = config.text["num_attention_heads"] * config.text["head_dim"]
    kv_heads = config.text["num_key_value_heads"]
    local_kv_dim = max(1, kv_heads // world_size) * config.text["head_dim"]
    local_q_dim = q_dim // world_size
    local_inter = inter // world_size
    local_h = h // world_size
    shard_vocab = (
        (config.padded_vocabulary + world_size * HADAMARD_ALIGNMENT - 1)
        // (world_size * HADAMARD_ALIGNMENT)
        * HADAMARD_ALIGNMENT
    )
    per_layer = 4 * h * 2 + (
        (2 * local_q_dim + 2 * local_kv_dim) * h
        + h * local_q_dim
        + 2 * local_inter * h
        + h * local_inter
    ) * 2
    return config.layers * per_layer + v * local_h * 2 + h * 2 + shard_vocab * h * 2
