# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Amazon-FMR/Ergo text geometry, layer classification, and checkpoint quantization."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path


def _is_positive_int(value) -> bool:
    return type(value) is int and value > 0


def _is_nonnegative_int(value) -> bool:
    return type(value) is int and value >= 0


def _is_positive_finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class AttentionGeometry:
    """Per-layer grouped-query attention, rotary embedding, and sliding-window geometry."""

    heads: int
    kv_heads: int
    key_dim: int
    value_dim: int
    rotary_dim: int
    theta: float
    window: int
    global_attention_scale: float | None = None

    def local(self, shard) -> tuple[int, int]:
        shard.partition(self.heads)
        first, last = shard.replicated_partition(self.kv_heads)
        return self.heads // shard.world_size, last - first


@dataclass(frozen=True)
class ModelConfig:
    """Validated Amazon-FMR/Ergo checkpoint configuration."""

    text: dict
    quantization: dict | None
    expert_quantization: str
    draft: object | None = None

    @classmethod
    def load(cls, snapshot, *, draft_snapshot=None) -> ModelConfig:
        snapshot_path = Path(snapshot)
        config = cls.from_dict(
            json.loads((snapshot_path / "config.json").read_text()),
            snapshot=snapshot_path,
        )
        if draft_snapshot is not None:
            from .dspark_config import DSparkConfig

            config = replace(config, draft=DSparkConfig.load(draft_snapshot, config))
        return config

    @classmethod
    def from_dict(cls, config: dict, *, snapshot: Path | None = None) -> ModelConfig:
        if not isinstance(config, dict):
            raise ValueError("Ergo configuration must be a JSON object")
        if (
            config.get("model_type") != "ergo"
            or config.get("architectures") != ["ErgoForCausalLM"]
        ):
            raise ValueError("Ergo requires model_type='ergo' and architectures=['ErgoForCausalLM']")

        for field in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "moe_intermediate_size",
            "shared_intermediate_size",
            "num_experts",
            "num_experts_per_tok",
            "global_attention_every_n_layers",
            "max_position_embeddings",
            "vocab_size",
        ):
            if not _is_positive_int(config.get(field)):
                raise ValueError(f"Ergo requires a positive integer {field}")

        num_dense_blocks = config.get("num_dense_blocks")
        if not _is_nonnegative_int(num_dense_blocks) or num_dense_blocks > config["num_hidden_layers"]:
            raise ValueError("Ergo num_dense_blocks must be an integer within [0, num_hidden_layers]")
        if num_dense_blocks > 0 and not _is_positive_int(config.get("first_dense_intermediate_size")):
            raise ValueError("Ergo requires a positive integer first_dense_intermediate_size when num_dense_blocks > 0")
        if num_dense_blocks == 0 and config.get("first_dense_intermediate_size") is not None:
            if not _is_positive_int(config.get("first_dense_intermediate_size")):
                raise ValueError("Ergo first_dense_intermediate_size must be a positive integer when provided")

        if config["num_attention_heads"] % config["num_key_value_heads"]:
            raise ValueError("Ergo num_attention_heads must be divisible by num_key_value_heads")
        if config["num_experts_per_tok"] > config["num_experts"]:
            raise ValueError("Ergo num_experts_per_tok must not exceed num_experts")
        if not _is_positive_finite(config.get("moe_routed_scaling_factor")):
            raise ValueError("Ergo requires a positive finite moe_routed_scaling_factor")
        if config.get("moe_routing_method") != "sigmoid_topk":
            raise ValueError("Ergo requires moe_routing_method='sigmoid_topk'")
        if config.get("moe_expert_output_rms_norm") is not True:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=True")
        if config.get("moe_latent_size", 0) != 0:
            raise ValueError("Ergo does not support nonzero moe_latent_size")
        if config.get("tie_word_embeddings") is not False:
            raise ValueError("Ergo requires tie_word_embeddings=False")

        window = config.get("local_attention_window")
        if not _is_positive_int(window) or window % 128:
            raise ValueError("Ergo local_attention_window must be a positive multiple of 128")

        global_scale = config.get("global_attention_scale")
        if global_scale is not None and not _is_positive_finite(global_scale):
            raise ValueError("Ergo global_attention_scale must be None or a positive finite number")

        if not _is_positive_finite(config.get("rms_norm_eps")):
            raise ValueError("Ergo requires a positive finite rms_norm_eps")
        if not _is_positive_finite(config.get("rope_theta")):
            raise ValueError("Ergo requires a positive finite rope_theta")

        quant = config.get("quantization_config")
        quant_out = None
        if quant is None:
            expert_quantization = "bf16"
        elif isinstance(quant, dict):
            quant_out = dict(quant)
            method = quant.get("quant_method")
            if method == "mxfp4":
                expert_quantization = "mxfp4"
            elif method == "mxfp8":
                if (
                    quant.get("activation_scheme") != "dynamic"
                    or quant.get("weight_block_size") != [1, 32]
                ):
                    raise ValueError(
                        "Ergo MXFP8 requires activation_scheme='dynamic' and weight_block_size=[1, 32]"
                    )
                expert_quantization = "mxfp8"
            elif method == "exl3":
                from .exl3 import validate_ergoq2_quantization

                quant_out["widths"] = validate_ergoq2_quantization(config, snapshot=snapshot)
                expert_quantization = "exl3"
            else:
                raise ValueError(f"unsupported Ergo quantization_config quant_method: {method!r}")
        else:
            raise ValueError("Ergo quantization_config must be None or a JSON object")

        if expert_quantization in ("mxfp4", "mxfp8"):
            if config["hidden_size"] % 32 or config["moe_intermediate_size"] % 32:
                raise ValueError("Ergo MXFP4 and MXFP8 require hidden_size and moe_intermediate_size divisible by 32")
        elif expert_quantization == "exl3":
            checked = [
                config["hidden_size"],
                config["shared_intermediate_size"],
                config["moe_intermediate_size"],
            ]
            if config["num_dense_blocks"] > 0:
                checked.append(config["first_dense_intermediate_size"])
            if any(dim % 128 for dim in checked):
                raise ValueError(
                    "Ergo EXL3 requires hidden_size, first_dense_intermediate_size, "
                    "shared_intermediate_size, and moe_intermediate_size divisible by 128"
                )

        return cls(
            text=dict(config),
            quantization=quant_out,
            expert_quantization=expert_quantization,
        )

    @property
    def layers(self) -> int:
        return self.text["num_hidden_layers"]

    @property
    def hidden(self) -> int:
        return self.text["hidden_size"]

    @property
    def vocabulary(self) -> int:
        return self.text["vocab_size"]

    @property
    def head_dim(self) -> int:
        return self.text["head_dim"]

    @property
    def eps(self) -> float:
        return float(self.text["rms_norm_eps"])

    @property
    def rope_theta(self) -> float:
        return float(self.text["rope_theta"])

    @property
    def num_dense_blocks(self) -> int:
        return self.text["num_dense_blocks"]

    @property
    def first_dense_intermediate_size(self) -> int:
        return self.text["first_dense_intermediate_size"]

    @property
    def moe_intermediate_size(self) -> int:
        return self.text["moe_intermediate_size"]

    @property
    def shared_intermediate_size(self) -> int:
        return self.text["shared_intermediate_size"]

    @property
    def num_experts(self) -> int:
        return self.text["num_experts"]

    @property
    def top_k(self) -> int:
        return self.text["num_experts_per_tok"]

    @property
    def routed_scaling_factor(self) -> float:
        return float(self.text["moe_routed_scaling_factor"])

    @property
    def sliding_window(self) -> int:
        return self.text["local_attention_window"]

    @property
    def global_attention_every_n_layers(self) -> int:
        return self.text["global_attention_every_n_layers"]

    @property
    def global_attention_scale(self) -> float | None:
        scale = self.text.get("global_attention_scale")
        return None if scale is None else float(scale)

    @property
    def max_position_embeddings(self) -> int:
        return self.text["max_position_embeddings"]

    def _check_layer(self, layer: int) -> None:
        if type(layer) is not int or not 0 <= layer < self.layers:
            raise ValueError(f"Ergo layer index {layer!r} is outside [0, {self.layers})")

    def is_local_layer(self, layer: int) -> bool:
        self._check_layer(layer)
        return (layer + 1) % self.global_attention_every_n_layers != 0

    def is_moe_layer(self, layer: int) -> bool:
        self._check_layer(layer)
        return layer >= self.num_dense_blocks

    def attention(self, layer: int) -> AttentionGeometry:
        is_local = self.is_local_layer(layer)
        return AttentionGeometry(
            heads=self.text["num_attention_heads"],
            kv_heads=self.text["num_key_value_heads"],
            key_dim=self.head_dim,
            value_dim=self.head_dim,
            rotary_dim=self.head_dim if is_local else 0,
            theta=self.rope_theta if is_local else 0.0,
            window=self.sliding_window if is_local else -1,
            global_attention_scale=None if is_local else self.global_attention_scale,
        )

    def validate_shard(self, shard) -> None:
        for layer in range(self.layers):
            self.attention(layer).local(shard)
        extents = [self.hidden, self.shared_intermediate_size, self.moe_intermediate_size]
        if self.num_dense_blocks > 0:
            extents.append(self.first_dense_intermediate_size)
        for extent in extents:
            shard.partition(extent, alignment=64)
        if self.expert_quantization in ("mxfp4", "mxfp8"):
            local_moe = self.moe_intermediate_size // shard.world_size
            local_hidden = self.hidden // shard.world_size
            if local_moe % 32 or local_hidden % 32:
                raise ValueError("Ergo MXFP4 and MXFP8 rank partitions must align to 32-element blocks")
        elif self.expert_quantization == "exl3":
            local_heads, local_kv_heads = self.attention(0).local(shard)
            checks = {
                "local_q": local_heads * self.head_dim,
                "local_kv": local_kv_heads * self.head_dim,
                "local_hidden": self.hidden // shard.world_size,
                "local_shared": self.shared_intermediate_size // shard.world_size,
                "local_moe": self.moe_intermediate_size // shard.world_size,
            }
            if self.num_dense_blocks > 0:
                checks["local_dense"] = self.first_dense_intermediate_size // shard.world_size
            bad = [k for k, v in checks.items() if v <= 0 or v % 128]
            if bad:
                raise ValueError(
                    f"Ergo EXL3 rank partitions must align to 128-channel Hadamard blocks; invalid: {bad}"
                )
        if self.draft is not None:
            self.draft.validate_shard(shard)

    def vocabulary_partition(self, shard) -> tuple[int, int, int]:
        width = (self.vocabulary + shard.world_size * 64 - 1) // (shard.world_size * 64) * 64
        return shard.rank * width, min((shard.rank + 1) * width, self.vocabulary), width
