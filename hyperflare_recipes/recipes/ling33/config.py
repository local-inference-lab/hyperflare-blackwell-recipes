# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration parsing and structural validation for Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

PAGE_RECORDS = 256
CSA_COMPRESS_RATIO = 4
CSA_INDEX_HEADS = 32
CSA_INDEX_HEAD_DIM = 128
CSA_INDEX_TOPK = 2048
CSA_POOL_TOPK = CSA_INDEX_TOPK // CSA_COMPRESS_RATIO  # 512
CSA_MAX_SELECTED_TOKENS = CSA_INDEX_TOPK + (CSA_COMPRESS_RATIO - 1)  # 2051

SUPPORTED_WORLD_SIZES = (1, 2, 4, 8, 16)
SUPPORTED_DCP_SIZES = (1, 2, 4, 8, 16)


@dataclass(frozen=True)
class Ling33Config:
    """Validated text and quantization config for Ling-3.3-flash."""

    raw: dict[str, Any]
    text: dict[str, Any]
    layer_types: tuple[str, ...]
    expert_swiglu_limits: tuple[float | None, ...]
    shared_swiglu_limits: tuple[float | None, ...]
    quant_method: str | None
    weight_block_size: tuple[int, int] | None
    modules_to_not_convert: tuple[str, ...]

    @property
    def num_layers(self) -> int:
        return len(self.layer_types)

    @property
    def hidden_size(self) -> int:
        return int(self.text["hidden_size"])

    @property
    def intermediate_size(self) -> int:
        return int(self.text["intermediate_size"])

    @property
    def moe_intermediate_size(self) -> int:
        return int(self.text["moe_intermediate_size"])

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        eos = self.text.get("eos_token_id", self.raw.get("eos_token_id", 156892))
        return (
            tuple(int(x) for x in eos)
            if isinstance(eos, (list, tuple))
            else (int(eos),)
        )

    @property
    def shared_intermediate_size(self) -> int:
        return int(self.text["moe_shared_expert_intermediate_size"]) * int(
            self.text.get("num_shared_experts", 1)
        )

    @property
    def first_k_dense_replace(self) -> int:
        return int(self.text["first_k_dense_replace"])

    @property
    def num_attention_heads(self) -> int:
        return int(self.text["num_attention_heads"])

    @property
    def head_dim(self) -> int:
        return int(self.text["head_dim"])

    @property
    def q_lora_rank(self) -> int:
        return int(self.text["q_lora_rank"])

    @property
    def kv_lora_rank(self) -> int:
        return int(self.text["kv_lora_rank"])

    @property
    def qk_nope_head_dim(self) -> int:
        return int(self.text["qk_nope_head_dim"])

    @property
    def qk_rope_head_dim(self) -> int:
        return int(self.text["qk_rope_head_dim"])

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def v_head_dim(self) -> int:
        return int(self.text["v_head_dim"])

    @property
    def num_experts(self) -> int:
        return int(self.text["num_experts"])

    @property
    def num_experts_per_tok(self) -> int:
        return int(self.text["num_experts_per_tok"])

    @property
    def n_group(self) -> int:
        return int(self.text["n_group"])

    @property
    def topk_group(self) -> int:
        return int(self.text["topk_group"])

    @property
    def norm_topk_prob(self) -> bool:
        return bool(self.text.get("norm_topk_prob", True))

    @property
    def routed_scaling_factor(self) -> float:
        return float(self.text["routed_scaling_factor"])

    @property
    def vocab_size(self) -> int:
        return int(self.text["vocab_size"])

    @property
    def rms_norm_eps(self) -> float:
        return float(self.text["rms_norm_eps"])

    @property
    def rope_theta(self) -> float:
        return float(self.text["rope_theta"])

    @property
    def kda_lower_bound(self) -> float:
        return float(self.text.get("kda_lower_bound", -5.0))

    @property
    def short_conv_kernel_size(self) -> int:
        return int(self.text.get("short_conv_kernel_size", 4))

    @property
    def index_n_heads(self) -> int:
        return int(self.text.get("index_n_heads", CSA_INDEX_HEADS))

    @property
    def index_head_dim(self) -> int:
        return int(self.text.get("index_head_dim", CSA_INDEX_HEAD_DIM))

    @property
    def index_topk(self) -> int:
        return int(self.text.get("index_topk", CSA_INDEX_TOPK))

    @property
    def index_compress_ratio(self) -> int:
        return int(self.text.get("index_compress_ratio", CSA_COMPRESS_RATIO))

    @property
    def index_pool_topk(self) -> int:
        return self.index_topk // self.index_compress_ratio

    @property
    def index_k_norm_eps(self) -> float:
        return float(self.text.get("index_k_norm_eps", self.rms_norm_eps))

    @property
    def kda_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.layer_types) if k == "kda")

    @property
    def mla_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.layer_types) if k == "csa_mla")

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.num_experts > 0 and layer_idx >= self.first_k_dense_replace

    def validate_shard(self, world_size: int, *, dcp_size: int = 1) -> None:
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"Ling-3.3-flash supports world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
            )
        if dcp_size not in SUPPORTED_DCP_SIZES:
            raise ValueError(
                f"Ling-3.3-flash supports dcp_size in {SUPPORTED_DCP_SIZES}, got {dcp_size}"
            )
        if dcp_size > world_size or world_size % dcp_size != 0:
            raise ValueError(f"dcp_size={dcp_size} must divide world_size={world_size}")
        if self.num_attention_heads % world_size != 0:
            raise ValueError(
                f"num_attention_heads={self.num_attention_heads} not divisible by world_size={world_size}"
            )
        if self.num_experts % world_size != 0:
            raise ValueError(
                f"num_experts={self.num_experts} not divisible by world_size={world_size}"
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Ling33Config:
        text = raw.get("text_config", raw)
        num_layers = int(text["num_hidden_layers"])
        group_sizes = text.get("layer_group_size")
        if not isinstance(group_sizes, list) or len(group_sizes) != num_layers:
            raise ValueError(
                "Ling-3.3-flash text_config.layer_group_size must match num_hidden_layers"
            )
        layer_types = tuple("kda" if int(v) != 0 else "csa_mla" for v in group_sizes)

        def _limits(key: str) -> tuple[float | None, ...]:
            vals = text.get(key)
            if vals is None:
                return (None,) * num_layers
            if len(vals) != num_layers:
                raise ValueError(
                    f"{key} length {len(vals)} does not match num_hidden_layers={num_layers}"
                )
            return tuple(float(v) if v else None for v in vals)

        if not bool(text.get("no_kda_lora", True)):
            raise ValueError("Ling-3.3-flash recipe expects no_kda_lora=True")
        if not bool(text.get("kda_safe_gate", True)):
            raise ValueError("Ling-3.3-flash recipe expects kda_safe_gate=True")
        if float(text.get("kda_lower_bound", -5.0)) >= 0.0:
            raise ValueError("kda_lower_bound must be negative")
        if int(text.get("index_compress_ratio", 4)) != CSA_COMPRESS_RATIO:
            raise ValueError(
                f"Ling-3.3-flash CSA indexer requires index_compress_ratio={CSA_COMPRESS_RATIO}"
            )
        if not bool(text.get("index_weighted_pooling", True)):
            raise ValueError(
                "Ling-3.3-flash CSA indexer requires index_weighted_pooling=True"
            )
        if str(text.get("index_k_norm_type", "LayerNorm")) != "LayerNorm":
            raise ValueError("Ling-3.3-flash CSA indexer requires LayerNorm k_norm")
        if not bool(text.get("rope_interleave", True)) or not bool(
            text.get("indexer_rope_interleave", True)
        ):
            raise ValueError(
                "Ling-3.3-flash requires interleaved RoPE for both MLA and CSA indexer"
            )
        if bool(text.get("use_attention_residual", False)):
            raise ValueError(
                "Ling-3.3-flash recipe does not enable use_attention_residual"
            )
        if bool(text.get("use_latent_moe", False)) or bool(
            text.get("use_power_adaptive_activation", False)
        ):
            raise ValueError(
                "Ling-3.3-flash recipe does not enable latent MoE or PowLU"
            )

        quant = raw.get("quantization_config") or {}
        quant_method = quant.get("quant_method")
        block = quant.get("weight_block_size")
        weight_block_size = (
            (int(block[0]), int(block[1])) if block is not None else None
        )
        not_convert = tuple(str(x) for x in quant.get("modules_to_not_convert", ()))

        return cls(
            raw=raw,
            text=text,
            layer_types=layer_types,
            expert_swiglu_limits=_limits("expert_swiglu_limit_list"),
            shared_swiglu_limits=_limits("share_expert_swiglu_limit_list"),
            quant_method=quant_method,
            weight_block_size=weight_block_size,
            modules_to_not_convert=not_convert,
        )

    @classmethod
    def load(cls, path: Path) -> Ling33Config:
        raw = json.loads((Path(path) / "config.json").read_text())
        return cls.from_dict(raw)
