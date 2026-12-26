# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration parsing and structural validation for Ling-3.3-flash and DSpark."""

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
class VisionConfig:
    """Qwen3VLMoeVision tower parameters from ``vision_config``."""

    depth: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    in_channels: int
    patch_size: int
    spatial_merge_size: int
    temporal_patch_size: int
    num_position_embeddings: int
    out_hidden_size: int
    disable_merger_proj: bool
    image_token_id: int
    video_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def merged_hidden_size(self) -> int:
        return self.hidden_size * (self.spatial_merge_size**2)

    @property
    def position_grid_side(self) -> int:
        side = int(round(self.num_position_embeddings**0.5))
        if side * side != self.num_position_embeddings:
            raise ValueError(
                f"num_position_embeddings must be a perfect square, got {self.num_position_embeddings}"
            )
        return side

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VisionConfig:
        v = raw.get("vision_config")
        if not isinstance(v, dict):
            raise ValueError("Ling-3.3-flash config requires vision_config")
        cfg = cls(
            depth=int(v["depth"]),
            hidden_size=int(v["hidden_size"]),
            intermediate_size=int(v["intermediate_size"]),
            num_heads=int(v["num_heads"]),
            in_channels=int(v.get("in_channels", 3)),
            patch_size=int(v["patch_size"]),
            spatial_merge_size=int(v["spatial_merge_size"]),
            temporal_patch_size=int(v.get("temporal_patch_size", 2)),
            num_position_embeddings=int(v["num_position_embeddings"]),
            out_hidden_size=int(v["out_hidden_size"]),
            disable_merger_proj=bool(v.get("disable_merger_proj", True)),
            image_token_id=int(raw.get("image_token_id", 157157)),
            video_token_id=int(raw.get("video_token_id", 156909)),
            vision_start_token_id=int(raw.get("vision_start_token_id", 157158)),
            vision_end_token_id=int(raw.get("vision_end_token_id", 157159)),
        )
        if cfg.hidden_size % cfg.num_heads != 0:
            raise ValueError("vision hidden_size must be divisible by num_heads")
        if cfg.spatial_merge_size != 2:
            raise ValueError(f"unsupported spatial_merge_size {cfg.spatial_merge_size}")
        return cfg


@dataclass(frozen=True)
class DSparkConfig:
    """Ling-3.3-flash DSpark speculative drafter configuration."""

    num_hidden_layers: int
    num_attention_heads: int
    num_target_layers: int
    target_layer_ids: tuple[int, ...]
    block_size: int
    mask_token_id: int
    markov_rank: int
    markov_head_type: str
    confidence_head_with_markov: bool
    confidence_head_pre_norm: bool
    swa_window_size: int
    num_experts: int
    num_experts_per_tok: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    hidden_size: int
    moe_intermediate_size: int
    moe_shared_expert_intermediate_size: int
    num_shared_experts: int
    routed_scaling_factor: float
    rms_norm_eps: float
    rope_theta: float
    vocab_size: int
    n_group: int = 8
    topk_group: int = 4
    norm_topk_prob: bool = True
    gated_attention_proj_granularity_type: str | None = "head_wise"

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def confidence_in_features(self) -> int:
        return self.hidden_size + (
            self.markov_rank if self.confidence_head_with_markov else 0
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DSparkConfig:
        d = raw.get("dspark_config")
        if not isinstance(d, dict):
            raise ValueError("DSpark config requires a dspark_config mapping")
        text = raw.get("text_config", raw)
        cfg = cls(
            num_hidden_layers=int(d["num_hidden_layers"]),
            num_attention_heads=int(d["num_attention_heads"]),
            num_target_layers=int(d["num_target_layers"]),
            target_layer_ids=tuple(int(i) for i in d["target_layer_ids"]),
            block_size=int(d["block_size"]),
            mask_token_id=int(d["mask_token_id"]),
            markov_rank=int(d["markov_rank"]),
            markov_head_type=str(d.get("markov_head_type", "vanilla")),
            confidence_head_with_markov=bool(
                d.get("confidence_head_with_markov", True)
            ),
            confidence_head_pre_norm=bool(d.get("confidence_head_pre_norm", True)),
            swa_window_size=int(d["swa_window_size"]),
            num_experts=int(d["num_experts"]),
            num_experts_per_tok=int(d["num_experts_per_tok"]),
            q_lora_rank=int(d["q_lora_rank"]),
            kv_lora_rank=int(d["kv_lora_rank"]),
            qk_nope_head_dim=int(d["qk_nope_head_dim"]),
            qk_rope_head_dim=int(d["qk_rope_head_dim"]),
            v_head_dim=int(d["v_head_dim"]),
            hidden_size=int(text["hidden_size"]),
            moe_intermediate_size=int(text["moe_intermediate_size"]),
            moe_shared_expert_intermediate_size=int(
                text["moe_shared_expert_intermediate_size"]
            ),
            num_shared_experts=int(text.get("num_shared_experts", 1)),
            n_group=int(text.get("n_group", 8)),
            topk_group=int(text.get("topk_group", 4)),
            norm_topk_prob=bool(text.get("norm_topk_prob", True)),
            routed_scaling_factor=float(text.get("routed_scaling_factor", 2.5)),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            rope_theta=float(text.get("rope_theta", 20_000_000.0)),
            vocab_size=int(text["vocab_size"]),
            gated_attention_proj_granularity_type=text.get(
                "gated_attention_proj_granularity_type", "head_wise"
            ),
        )
        if not cfg.target_layer_ids:
            raise ValueError("dspark_config.target_layer_ids must be non-empty")
        if cfg.block_size <= 0 or cfg.swa_window_size <= 0:
            raise ValueError("DSpark block_size and swa_window_size must be positive")
        return cfg

    @classmethod
    def load(cls, path: Path) -> DSparkConfig:
        raw = json.loads((Path(path) / "config.json").read_text())
        return cls.from_dict(raw)


@dataclass(frozen=True)
class Ling33Config:
    """Validated text, quantization, vision, and optional DSpark config for Ling-3.3-flash."""

    raw: dict[str, Any]
    text: dict[str, Any]
    layer_types: tuple[str, ...]
    expert_swiglu_limits: tuple[float | None, ...]
    shared_swiglu_limits: tuple[float | None, ...]
    mrope_section: tuple[int, int, int]
    quant_method: str | None
    weight_block_size: tuple[int, int] | None
    modules_to_not_convert: tuple[str, ...]
    vision: VisionConfig | None = None
    dspark: DSparkConfig | None = None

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

        mrope_raw = text.get("mrope_section", [8, 12, 12])
        if len(mrope_raw) != 3 or 2 * sum(int(x) for x in mrope_raw) != int(
            text["qk_rope_head_dim"]
        ):
            raise ValueError(
                f"invalid mrope_section {mrope_raw} for qk_rope_head_dim={text['qk_rope_head_dim']}"
            )
        mrope_section = (int(mrope_raw[0]), int(mrope_raw[1]), int(mrope_raw[2]))

        quant = raw.get("quantization_config") or {}
        quant_method = quant.get("quant_method")
        block = quant.get("weight_block_size")
        weight_block_size = (
            (int(block[0]), int(block[1])) if block is not None else None
        )
        not_convert = tuple(str(x) for x in quant.get("modules_to_not_convert", ()))

        vision = VisionConfig.from_dict(raw) if "vision_config" in raw else None
        dspark = DSparkConfig.from_dict(raw) if "dspark_config" in raw else None
        return cls(
            raw=raw,
            text=text,
            layer_types=layer_types,
            expert_swiglu_limits=_limits("expert_swiglu_limit_list"),
            shared_swiglu_limits=_limits("share_expert_swiglu_limit_list"),
            mrope_section=mrope_section,
            quant_method=quant_method,
            weight_block_size=weight_block_size,
            modules_to_not_convert=not_convert,
            vision=vision,
            dspark=dspark,
        )

    @classmethod
    def load(cls, path: Path) -> Ling33Config:
        raw = json.loads((Path(path) / "config.json").read_text())
        return cls.from_dict(raw)
