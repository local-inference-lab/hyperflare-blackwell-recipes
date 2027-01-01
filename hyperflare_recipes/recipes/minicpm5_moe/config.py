# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable geometry, checkpoint validation, and byte formulas for MiniCPM5-15B-A2.5B."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

MODEL_ID = "openbmb/MiniCPM5-15B-A2.5B"
REVISION = "060a32668a2363f99451509bac436c103e7c5268"
ARCHITECTURE = "MiniCPM5MoEForCausalLM"
ACCEPTED_ARCHITECTURES = frozenset({"MiniCPM5MoEForCausalLM", "MiniCPM5MoeForCausalLM"})
PAGE_TOKENS = 128
SUPPORTED_KV_CACHE_DTYPES = ("fp8", "bf16")


def validate_kv_cache_dtype(kv_cache_dtype: str) -> str:
    if kv_cache_dtype not in SUPPORTED_KV_CACHE_DTYPES:
        raise ValueError(
            f"unsupported MiniCPM5-MoE KV cache dtype {kv_cache_dtype!r}; "
            f"expected one of {SUPPORTED_KV_CACHE_DTYPES}"
        )
    return kv_cache_dtype


def _require_pos_int(raw: dict[str, Any], key: str, default: int | None = None) -> int:
    val = raw.get(key, default)
    if type(val) is not int or val <= 0:
        raise ValueError(f"MiniCPM5-MoE {key} must be a positive integer (got {val!r})")
    return val


@dataclass(frozen=True)
class ModelConfig:
    raw: dict[str, Any]
    hidden: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    moe_intermediate: int
    num_experts: int
    num_shared_experts: int
    top_k: int
    first_k_dense_replace: int
    routed_scaling_factor: float
    norm_topk_prob: bool
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    vocabulary: int
    tie_word_embeddings: bool
    mlp_layer_types: tuple[str, ...]
    kv_cache_dtype: str = "fp8"

    @property
    def shared_intermediate(self) -> int:
        return self.moe_intermediate * self.num_shared_experts

    @property
    def kv_element_bytes(self) -> int:
        return 1 if self.kv_cache_dtype == "fp8" else 2

    @property
    def kv_torch_dtype(self):
        import torch

        return torch.float8_e4m3fn if self.kv_cache_dtype == "fp8" else torch.bfloat16

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, kv_cache_dtype: str = "fp8") -> ModelConfig:
        validate_kv_cache_dtype(kv_cache_dtype)
        if not isinstance(raw, dict):
            raise ValueError("MiniCPM5-MoE config.json must be a JSON object")
        archs = raw.get("architectures")
        if not isinstance(archs, list) or not archs or not set(archs).issubset(ACCEPTED_ARCHITECTURES):
            raise ValueError(f"MiniCPM5-MoE architectures must belong to {sorted(ACCEPTED_ARCHITECTURES)} (got {archs!r})")
        if raw.get("model_type") != "minicpm5_moe":
            raise ValueError(f"MiniCPM5-MoE model_type must be 'minicpm5_moe' (got {raw.get('model_type')!r})")
        if raw.get("use_gated_attention", True) is not True:
            raise ValueError("MiniCPM5-MoE requires use_gated_attention=True")
        if raw.get("attention_bias", False) is not False:
            raise ValueError("MiniCPM5-MoE does not support attention_bias=True")
        if raw.get("hidden_act", "silu") != "silu":
            raise ValueError(f"MiniCPM5-MoE requires hidden_act='silu' (got {raw.get('hidden_act')!r})")
        if raw.get("rope_scaling") is not None:
            raise ValueError(f"MiniCPM5-MoE does not support scaled RoPE (got {raw.get('rope_scaling')!r})")
        if raw.get("quantization_config") is not None:
            raise ValueError("MiniCPM5-MoE pre-quantized quantization_config checkpoints are not supported")

        hidden = _require_pos_int(raw, "hidden_size")
        if hidden % 128 != 0:
            raise ValueError(f"MiniCPM5-MoE hidden_size ({hidden}) must be divisible by 128")
        num_layers = _require_pos_int(raw, "num_hidden_layers")
        heads = _require_pos_int(raw, "num_attention_heads")
        kv_heads = _require_pos_int(raw, "num_key_value_heads", heads)
        if heads % kv_heads != 0:
            raise ValueError(f"num_attention_heads ({heads}) must be divisible by num_key_value_heads ({kv_heads})")
        head_dim = _require_pos_int(raw, "head_dim", hidden // heads)
        if head_dim != 128:
            raise ValueError(f"MiniCPM5-MoE requires head_dim=128 (got {head_dim})")

        inter = _require_pos_int(raw, "intermediate_size")
        moe_inter = _require_pos_int(raw, "moe_intermediate_size")
        if inter % 32 != 0 or moe_inter % 32 != 0:
            raise ValueError("MiniCPM5-MoE intermediate sizes must be divisible by 32")
        num_experts = _require_pos_int(raw, "n_routed_experts")
        num_shared = _require_pos_int(raw, "n_shared_experts", 1)
        top_k = _require_pos_int(raw, "num_experts_per_tok")
        if top_k > num_experts:
            raise ValueError(f"num_experts_per_tok ({top_k}) cannot exceed n_routed_experts ({num_experts})")
        if raw.get("n_group", 1) != 1 or raw.get("topk_group", 1) != 1:
            raise ValueError("MiniCPM5-MoE requires n_group=1 and topk_group=1")

        first_k = raw.get("first_k_dense_replace", 1)
        if type(first_k) is not int or not 0 <= first_k <= num_layers:
            raise ValueError(f"first_k_dense_replace must be an integer in [0, {num_layers}]")
        raw_types = raw.get("mlp_layer_types")
        if raw_types is None:
            layer_types = tuple("dense" if i < first_k else "sparse" for i in range(num_layers))
        else:
            if not isinstance(raw_types, list) or len(raw_types) != num_layers or any(
                t not in ("dense", "sparse") for t in raw_types
            ):
                raise ValueError("mlp_layer_types must list 'dense' or 'sparse' for every layer")
            layer_types = tuple(raw_types)

        scaling = float(raw.get("routed_scaling_factor", 3.66))
        if scaling <= 0:
            raise ValueError("routed_scaling_factor must be positive")
        norm_topk = bool(raw.get("norm_topk_prob", True))
        eps = float(raw.get("rms_norm_eps", 1e-6))
        if eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        theta = float(raw.get("rope_theta", 5_000_000.0))
        if theta <= 0:
            raise ValueError("rope_theta must be positive")
        max_pos = _require_pos_int(raw, "max_position_embeddings")
        vocab = _require_pos_int(raw, "vocab_size")
        tie = bool(raw.get("tie_word_embeddings", False))

        return cls(
            raw=dict(raw),
            hidden=hidden,
            num_layers=num_layers,
            num_attention_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            intermediate_size=inter,
            moe_intermediate=moe_inter,
            num_experts=num_experts,
            num_shared_experts=num_shared,
            top_k=top_k,
            first_k_dense_replace=first_k,
            routed_scaling_factor=scaling,
            norm_topk_prob=norm_topk,
            rms_norm_eps=eps,
            rope_theta=theta,
            max_position_embeddings=max_pos,
            vocabulary=vocab,
            tie_word_embeddings=tie,
            mlp_layer_types=layer_types,
            kv_cache_dtype=kv_cache_dtype,
        )

    @classmethod
    def load(cls, snapshot: str | Path, *, kv_cache_dtype: str = "fp8") -> ModelConfig:
        raw = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw, kv_cache_dtype=kv_cache_dtype)


def kv_page_bytes(config: ModelConfig, *, kv_cache_dtype: str | None = None) -> int:
    dtype = config.kv_cache_dtype if kv_cache_dtype is None else validate_kv_cache_dtype(kv_cache_dtype)
    elem = 1 if dtype == "fp8" else 2
    return config.num_layers * 2 * PAGE_TOKENS * config.num_kv_heads * config.head_dim * elem


def state_row_bytes(config: ModelConfig, *, kv_cache_dtype: str | None = None) -> int:
    # Each 128-token KV plane (32,768 B in FP8, 65,536 B in BF16) and last_hidden (4,096 B)
    # are 256-byte aligned; trailing int64 consumed_tokens rounds up to 256 B.
    page = kv_page_bytes(config, kv_cache_dtype=kv_cache_dtype)
    hidden_bytes = ((config.hidden * 2 + 255) // 256) * 256
    return page + hidden_bytes + 256
