# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse-Glimmer-1.5-30B DFlash-2 draft geometry and target-model compatibility."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry

REPOSITORY = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
NVFP4_REPOSITORY = REPOSITORY
BF16_REPOSITORY = "meta-models/Muse-Glimmer-1.5-30B-assistant"
REVISION = "29586efd3008f8df8f0c6fd573ec283e3cd85e43"
# Official QAT W4A16_NVFP4 (default), online MXFP8, and BF16 DFlash-2 draft sizes.
DRAFT_NVFP4_BYTES = 1_870_271_176
DRAFT_MXFP8_BYTES = 3_139_000_000
DRAFT_BF16_BYTES = 5_544_365_263
DRAFT_BYTES = DRAFT_NVFP4_BYTES


def _extract_rope_theta(text: dict) -> float:
    rope = text.get("rope_parameters")
    if isinstance(rope, dict) and "rope_theta" in rope:
        return float(rope["rope_theta"])
    if "rope_theta" in text:
        return float(text["rope_theta"])
    raise ValueError("Muse-Glimmer DFlash-2 config requires rope_parameters.rope_theta or rope_theta")


@dataclass(frozen=True)
class DraftConfig:
    text: dict

    @classmethod
    def load(cls, snapshot: str | Path, target) -> DraftConfig:
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()), target)

    @classmethod
    def from_dict(cls, text: dict, target) -> DraftConfig:
        d = text.get("dflash_config", {})
        dtype = text.get("dtype", text.get("torch_dtype"))
        required = dict(
            model_type="qwen3",
            architectures=["DFlash2DraftModel"],
            hidden_size=6656,
            num_hidden_layers=5,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            intermediate_size=19968,
            hidden_act="silu",
            attention_bias=False,
            tie_word_embeddings=False,
            sliding_window=2048,
            use_sliding_window=True,
            is_causal=False,
            layer_types=["sliding_attention"] * 5,
        )
        if dtype != "bfloat16" or any(name not in text or text[name] != value for name, value in required.items()):
            raise ValueError("unsupported Muse-Glimmer DFlash-2 decoder geometry or arithmetic")
        eps = float(text.get("rms_norm_eps", -1.0))
        if eps not in (1e-5, 1e-6):
            raise ValueError(f"unsupported Muse-Glimmer DFlash-2 rms_norm_eps={eps!r}")
        if _extract_rope_theta(text) != 500000.0:
            raise ValueError("unsupported Muse-Glimmer DFlash-2 rope_theta")
        options = dict(
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=256,
            selector_top_k=16,
            block_size=16,
            target_layer_ids=[1, 13, 25, 37, 49],
            mask_token_id=201818,
        )
        if any(name not in d or d[name] != value for name, value in options.items()):
            raise ValueError("unsupported Muse-Glimmer DFlash-2 projector, selector, or context geometry")
        qcfg = text.get("quantization_config")
        if qcfg is not None:
            if (
                not isinstance(qcfg, dict)
                or qcfg.get("quant_method") != "modelopt"
                or qcfg.get("quant_algo") != "W4A16_NVFP4"
                or qcfg.get("group_size") != 16
            ):
                raise ValueError(f"unsupported Muse-Glimmer DFlash-2 quantization_config: {qcfg!r}")
        if (
            text["hidden_size"] != target.hidden
            or text.get("vocab_size") != target.vocabulary
            or text.get("num_target_layers") != target.layers
            or max(d["target_layer_ids"]) >= target.layers
        ):
            raise ValueError("Muse-Glimmer DFlash-2 draft does not match the target model")
        return cls(text)

    @property
    def is_nvfp4(self) -> bool:
        qcfg = self.text.get("quantization_config")
        return isinstance(qcfg, dict) and qcfg.get("quant_algo") == "W4A16_NVFP4"

    @property
    def layers(self) -> int:
        return int(self.text["num_hidden_layers"])

    @property
    def target_layers(self) -> tuple[int, ...]:
        return tuple(self.text["dflash_config"]["target_layer_ids"])

    @property
    def block_size(self) -> int:
        return int(self.text["dflash_config"]["block_size"])

    @property
    def noise_token(self) -> int:
        return int(self.text["dflash_config"]["mask_token_id"])

    @property
    def is_causal(self) -> bool:
        return bool(self.text.get("is_causal", False))

    @property
    def attention(self) -> DraftAttentionGeometry:
        c = self.text
        return DraftAttentionGeometry(
            c["num_attention_heads"],
            c["num_key_value_heads"],
            c["head_dim"],
            c["head_dim"],
            c["head_dim"],
            _extract_rope_theta(c),
            c["sliding_window"],
        )

    def validate_shard(self, shard) -> None:
        self.attention.local(shard)
        shard.partition(self.text["hidden_size"], alignment=128)
        shard.partition(self.text["intermediate_size"], alignment=128)
