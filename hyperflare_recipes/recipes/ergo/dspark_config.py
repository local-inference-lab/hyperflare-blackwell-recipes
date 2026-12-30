# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Amazon-FMR/Ergo-dspark draft geometry, target-layer taps, and sharding validation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from hyperflare_recipes.components.exl3_mul1 import EXL3_NATIVE_BITS, _normalize_exl3_bits
from hyperflare_recipes.components.parallel import TensorParallelShard

PAGE_TOKENS = 128
DRAFT_DIRECTORY = "dspark"
DSPARK_REPOSITORY = "Amazon-FMR/Ergo-dspark"
DSPARK_REVISION = "dd6ea892381880c614a3b6167efb37ebd6dc781f"
DSPARK_ALLOW_PATTERNS = (
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
)
DSPARK_WEIGHT_BYTES = 6_476_228_114
_EXL3_REQUIRED_CLASSES = ("qkv", "o", "gate", "up", "down", "fc")
_EXL3_ALLOWED_CLASSES = frozenset((*_EXL3_REQUIRED_CLASSES, "head"))


@dataclass(frozen=True)
class DSparkConfig:
    """Five causal sliding-window Qwen3 draft layers with Markov and confidence heads."""

    raw: dict

    @classmethod
    def load(cls, snapshot: str | Path, target) -> DSparkConfig:
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()), target)

    @classmethod
    def from_dict(cls, raw: dict, target) -> DSparkConfig:
        if not isinstance(raw, dict):
            raise ValueError("Ergo DSpark draft configuration must be a JSON object")
        if raw.get("architectures") != ["DSparkDraftModel"]:
            raise ValueError(f"unsupported Ergo DSpark architectures: {raw.get('architectures')!r}")
        if raw.get("model_type") != "qwen3":
            raise ValueError(f"unsupported Ergo DSpark model_type: {raw.get('model_type')!r}")
        if raw.get("hidden_act") != "silu":
            raise ValueError(f"unsupported Ergo DSpark hidden_act: {raw.get('hidden_act')!r}")
        if raw.get("attention_bias") is not False:
            raise ValueError("Ergo DSpark requires attention_bias=false")
        if raw.get("tie_word_embeddings") is not False:
            raise ValueError("Ergo DSpark requires tie_word_embeddings=false")
        if raw.get("quantization_config") is not None:
            raise ValueError("Ergo DSpark does not support quantization_config; use BF16 or EXL3 'exl3' metadata")
        exl3_meta = raw.get("exl3")
        if exl3_meta is not None:
            if not isinstance(exl3_meta, dict):
                raise ValueError("Ergo DSpark 'exl3' metadata must be a JSON object")
            missing_cls = [k for k in _EXL3_REQUIRED_CLASSES if k not in exl3_meta]
            extra_cls = sorted(k for k in exl3_meta if k not in _EXL3_ALLOWED_CLASSES)
            if missing_cls or extra_cls:
                raise ValueError(
                    f"Ergo DSpark 'exl3' metadata invalid keys: missing={missing_cls}, unexpected={extra_cls}"
                )
            for cls_name, bits in exl3_meta.items():
                try:
                    _normalize_exl3_bits(bits, allowed=EXL3_NATIVE_BITS)
                except ValueError as exc:
                    raise ValueError(f"Ergo DSpark invalid exl3.{cls_name}={bits!r}") from exc
            # exl3_input_shift is an informational quantization record already folded into suh/svh;
            # no runtime shifting is applied during preparation or execution.
            input_shift = raw.get("exl3_input_shift")
            if input_shift is not None:
                if not isinstance(input_shift, dict) or not all(
                    isinstance(k, str) and type(v) is int for k, v in input_shift.items()
                ):
                    raise ValueError("Ergo DSpark 'exl3_input_shift' metadata must map layer names to integers")
        if raw.get("dtype") not in (None, "bfloat16") or raw.get("torch_dtype") not in (None, "bfloat16"):
            raise ValueError("Ergo DSpark requires BF16 checkpoint dtype")

        for field_name in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "draft_vocab_size",
            "num_target_layers",
            "block_size",
            "sliding_window",
            "markov_rank",
        ):
            value = raw.get(field_name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Ergo DSpark requires positive integer {field_name}, got {value!r}")

        if raw["hidden_size"] != target.hidden:
            raise ValueError(
                f"Ergo DSpark hidden_size ({raw['hidden_size']}) must match target hidden_size ({target.hidden})"
            )
        if raw["vocab_size"] != target.vocabulary:
            raise ValueError("Ergo DSpark vocab_size must match target vocabulary size")
        if not 0 < raw["draft_vocab_size"] <= target.vocabulary:
            raise ValueError(
                f"Ergo DSpark draft_vocab_size ({raw['draft_vocab_size']}) must be in [1, {target.vocabulary}]"
            )
        if raw["draft_vocab_size"] != raw["vocab_size"] and exl3_meta is None:
            raise ValueError("Ergo DSpark pruned draft_vocab_size is supported only for EXL3 draft checkpoints")
        if (
            raw["draft_vocab_size"] != raw["vocab_size"]
            and exl3_meta is not None
            and "head" not in exl3_meta
        ):
            raise ValueError("Ergo DSpark pruned draft_vocab_size requires EXL3 'head' metadata")
        if raw["num_target_layers"] != target.layers:
            raise ValueError(
                f"Ergo DSpark num_target_layers ({raw['num_target_layers']}) must match target layers ({target.layers})"
            )
        if raw["num_attention_heads"] % raw["num_key_value_heads"] != 0:
            raise ValueError("Ergo DSpark num_attention_heads must be divisible by num_key_value_heads")
        if raw["head_dim"] % 2 != 0:
            raise ValueError("Ergo DSpark head_dim must be even")
        if raw["layer_types"] != ["sliding_attention"] * raw["num_hidden_layers"]:
            raise ValueError("Ergo DSpark requires sliding_attention on every draft layer")
        if raw.get("use_sliding_window") is not True:
            raise ValueError("Ergo DSpark requires use_sliding_window=true")
        if raw["sliding_window"] % PAGE_TOKENS != 0:
            raise ValueError(f"Ergo DSpark sliding_window must be a multiple of {PAGE_TOKENS}")
        if raw.get("is_causal") is False:
            raise ValueError("Ergo DSpark sliding-attention layers require causal attention")

        dflash = raw.get("dflash_config")
        if not isinstance(dflash, dict):
            raise ValueError("Ergo DSpark requires a dflash_config object")
        if dflash.get("attention_mode") != "gqa":
            raise ValueError(f"unsupported Ergo DSpark attention_mode: {dflash.get('attention_mode')!r}")
        if dflash.get("projector_type") != "dspark":
            raise ValueError(f"unsupported Ergo DSpark projector_type: {dflash.get('projector_type')!r}")
        if raw["markov_rank"] % 64 != 0:
            raise ValueError(f"Ergo DSpark markov_rank must be divisible by 64, got {raw['markov_rank']}")
        if raw.get("markov_head_type") != "vanilla" or dflash.get("markov_head_type") not in (None, "vanilla"):
            raise ValueError("Ergo DSpark requires markov_head_type='vanilla'")
        if dflash.get("markov_rank") not in (None, raw["markov_rank"]):
            raise ValueError("Ergo DSpark dflash_config.markov_rank disagrees with top-level markov_rank")

        mask_token_id = dflash.get("mask_token_id", raw.get("mask_token_id"))
        if type(mask_token_id) is not int or not 0 <= mask_token_id < target.vocabulary:
            raise ValueError(f"invalid Ergo DSpark mask_token_id: {mask_token_id!r}")

        taps = dflash.get("target_layer_ids")
        if (
            not isinstance(taps, list)
            or not taps
            or any(type(i) is not int or not 0 <= i < target.layers for i in taps)
            or taps != sorted(set(taps))
        ):
            raise ValueError(f"Ergo DSpark target_layer_ids must be strictly increasing indices in [0, {target.layers})")

        rope = raw.get("rope_parameters")
        if rope is not None:
            if not isinstance(rope, dict) or rope.get("rope_type") != "default":
                raise ValueError(f"unsupported Ergo DSpark rope_parameters: {rope!r}")
            theta = rope.get("rope_theta", raw.get("rope_theta"))
        else:
            theta = raw.get("rope_theta")
        if not isinstance(theta, (int, float)) or isinstance(theta, bool) or float(theta) <= 0.0:
            raise ValueError(f"Ergo DSpark requires positive rope_theta, got {theta!r}")

        eps = raw.get("rms_norm_eps")
        if not isinstance(eps, (int, float)) or isinstance(eps, bool) or float(eps) <= 0.0:
            raise ValueError(f"Ergo DSpark requires positive rms_norm_eps, got {eps!r}")

        enable_conf = raw.get("enable_confidence_head", dflash.get("enable_confidence_head", False))
        conf_markov = raw.get("confidence_head_with_markov", dflash.get("confidence_head_with_markov", False))
        if type(enable_conf) is not bool or type(conf_markov) is not bool:
            raise ValueError("Ergo DSpark confidence head flags must be booleans")

        return cls(raw)

    @property
    def text(self) -> dict:
        return self.raw

    @property
    def layers(self) -> int:
        return self.raw["num_hidden_layers"]

    @property
    def hidden(self) -> int:
        return self.raw["hidden_size"]

    @property
    def intermediate(self) -> int:
        return self.raw["intermediate_size"]

    @property
    def heads(self) -> int:
        return self.raw["num_attention_heads"]

    @property
    def kv_heads(self) -> int:
        return self.raw["num_key_value_heads"]

    @property
    def head_dim(self) -> int:
        return self.raw["head_dim"]

    @property
    def window(self) -> int:
        return self.raw["sliding_window"]

    @property
    def block_size(self) -> int:
        return self.raw["block_size"]

    @property
    def eps(self) -> float:
        return float(self.raw["rms_norm_eps"])

    @property
    def theta(self) -> float:
        rope = self.raw.get("rope_parameters")
        if isinstance(rope, dict) and rope.get("rope_theta") is not None:
            return float(rope["rope_theta"])
        return float(self.raw["rope_theta"])

    @property
    def noise_token(self) -> int:
        dflash = self.raw["dflash_config"]
        return int(dflash.get("mask_token_id", self.raw.get("mask_token_id")))

    @property
    def markov_rank(self) -> int:
        return self.raw["markov_rank"]

    @property
    def auxiliary_layers(self) -> tuple[int, ...]:
        """Zero-based target decoder layer indices whose post-layer residual states feed the drafter."""
        return tuple(self.raw["dflash_config"]["target_layer_ids"])

    @property
    def enable_confidence_head(self) -> bool:
        dflash = self.raw["dflash_config"]
        return bool(self.raw.get("enable_confidence_head", dflash.get("enable_confidence_head", False)))

    @property
    def confidence_head_with_markov(self) -> bool:
        dflash = self.raw["dflash_config"]
        return bool(self.raw.get("confidence_head_with_markov", dflash.get("confidence_head_with_markov", False)))

    @property
    def exl3_bits(self) -> dict[str, int | float] | None:
        meta = self.raw.get("exl3")
        if meta is None:
            return None
        return {k: _normalize_exl3_bits(v, allowed=EXL3_NATIVE_BITS) for k, v in meta.items()}

    @property
    def draft_vocab_size(self) -> int:
        return int(self.raw["draft_vocab_size"])

    @property
    def has_pruned_vocab(self) -> bool:
        return self.draft_vocab_size != int(self.raw["vocab_size"])

    def local_heads(self, shard: TensorParallelShard) -> tuple[int, int]:
        """Return rank-local (query_heads, kv_heads), replicating KV heads when world_size > kv_heads."""
        if self.heads % shard.world_size != 0:
            raise ValueError(f"Ergo DSpark heads ({self.heads}) must divide by world_size ({shard.world_size})")
        if self.kv_heads >= shard.world_size:
            if self.kv_heads % shard.world_size != 0:
                raise ValueError(
                    f"Ergo DSpark kv_heads ({self.kv_heads}) must divide by world_size ({shard.world_size})"
                )
            local_kv = self.kv_heads // shard.world_size
        else:
            if shard.world_size % self.kv_heads != 0:
                raise ValueError(
                    f"Ergo DSpark world_size ({shard.world_size}) must divide by kv_heads ({self.kv_heads})"
                )
            local_kv = 1
        return self.heads // shard.world_size, local_kv

    def kv_head_range(self, shard: TensorParallelShard) -> tuple[int, int]:
        """Return rank-local [start, end) KV head indices, replicating when world_size > kv_heads."""
        _, local_kv = self.local_heads(shard)
        if self.kv_heads >= shard.world_size:
            start = shard.rank * local_kv
        else:
            replicas = shard.world_size // self.kv_heads
            start = shard.rank // replicas
        return start, start + local_kv

    def validate_shard(self, shard: TensorParallelShard) -> None:
        local_q, local_kv = self.local_heads(shard)
        shard.partition(self.hidden, alignment=64)
        shard.partition(self.intermediate, alignment=32)
        shard.padded_partition(self.raw["vocab_size"], alignment=64)
        if self.exl3_bits is not None:
            shard.partition(self.hidden, alignment=128)
            shard.partition(self.intermediate, alignment=128)
            if (local_q * self.head_dim) % 128 or (local_kv * self.head_dim) % 128:
                raise ValueError(
                    f"Ergo EXL3 DSpark requires 128-aligned local Q ({local_q * self.head_dim}) "
                    f"and KV ({local_kv * self.head_dim}) widths"
                )
            if self.has_pruned_vocab or "head" in self.exl3_bits:
                shard.partition(self.draft_vocab_size, alignment=128)
