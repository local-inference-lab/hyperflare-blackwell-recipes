# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 configuration schema and lightweight meta-device module tree."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

EXPECTED_MODEL_TYPE = "glm_loop"
EXPECTED_ARCHITECTURE = "GlmLoopForConditionalGeneration"
DEFAULT_TEXT_ROPE_THETA = 8_000_000.0
DEFAULT_VISION_ROPE_THETA = 10_000.0
DEFAULT_MROPE_SECTION = (8, 12, 12)
DEFAULT_EOS_TOKEN_IDS = (154820, 154827, 154829)


def _default_indexer_types(num_hidden_layers: int) -> tuple[str, ...]:
    """Return the default IndexShare schedule: layers 0..2 full, then full every four layers from 2."""
    return tuple("full" if i < 3 or i % 4 == 2 else "shared" for i in range(num_hidden_layers))


def _normalize_eos(value: int | list[int] | tuple[int, ...] | None) -> tuple[int, ...]:
    if value is None:
        return DEFAULT_EOS_TOKEN_IDS
    if isinstance(value, int):
        return (value,)
    return tuple(int(token) for token in value)


def _normalize_int_scalar(value: int | list[int] | tuple[int, ...], name: str) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, int) for v in value):
        if len(set(value)) != 1:
            raise ValueError(f"GLM-5.4 vision {name} requires equal spatial dimensions, got {value!r}")
        return int(value[0])
    raise ValueError(f"GLM-5.4 vision {name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class Glm54TextConfig:
    """Validated text-backbone configuration for GLM-5.4 (`glm_loop_text`)."""

    model_type: str = "glm_loop_text"
    vocab_size: int = 154880
    hidden_size: int = 6144
    intermediate_size: int = 12288
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 78
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    n_shared_experts: int = 1
    n_routed_experts: int = 256
    routed_scaling_factor: float = 2.5
    kv_lora_rank: int = 512
    q_lora_rank: int = 2048
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    qk_head_dim: int = 256
    v_head_dim: int = 256
    head_dim: int = 64
    n_group: int = 1
    topk_group: int = 1
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    hidden_act: str = "silu"
    max_position_embeddings: int = 1_048_576
    rms_norm_eps: float = 1e-5
    pad_token_id: int | None = 154820
    bos_token_id: int | None = None
    eos_token_id: tuple[int, ...] = DEFAULT_EOS_TOKEN_IDS
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    attention_dropout: float = 0.0
    first_k_dense_replace: int = 3
    index_topk: int = 2048
    index_head_dim: int = 128
    index_n_heads: int = 32
    loop_prelude_layers: int = 26
    loop_layers: int = 28
    loop_cycles: int = 2
    loop_coda_layers: int = 24
    loop_swa_window: int = 128
    num_nextn_predict_layers: int = 1
    index_share_for_mtp_iteration: bool = True
    position_embedding_type: str = "mrope-interleave"
    rope_interleave: bool = True
    indexer_rope_interleave: bool = True
    moe_router_dtype: str = "float32"
    scoring_func: str = "sigmoid"
    topk_method: str = "noaux_tc"
    rope_parameters: Mapping[str, Any] = field(
        default_factory=lambda: {
            "rope_type": "default",
            "rope_theta": DEFAULT_TEXT_ROPE_THETA,
            "partial_rotary_factor": 1.0,
            "mrope_section": list(DEFAULT_MROPE_SECTION),
        }
    )
    indexer_types: tuple[str, ...] = field(default_factory=lambda: _default_indexer_types(78))
    layer_types: tuple[str, ...] = field(default_factory=lambda: ("indexed_attention",) * 78)
    mlp_layer_types: tuple[str, ...] = field(
        default_factory=lambda: ("dense",) * 3 + ("sparse",) * 75
    )

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Enforce GLM-5.4 loop-region, IndexShare, MLA, and MRoPE invariants."""
        if self.model_type != "glm_loop_text":
            raise ValueError(f"GLM-5.4 text config requires model_type='glm_loop_text', got {self.model_type!r}")
        if self.loop_prelude_layers < 0 or self.loop_layers <= 0 or self.loop_coda_layers < 0:
            raise ValueError("GLM-5.4 loop region counts must be nonnegative with positive loop_layers")
        if self.loop_prelude_layers + self.loop_layers + self.loop_coda_layers != self.num_hidden_layers:
            raise ValueError(
                "GLM-5.4 loop_prelude_layers + loop_layers + loop_coda_layers must equal "
                f"num_hidden_layers ({self.num_hidden_layers}), got "
                f"{self.loop_prelude_layers} + {self.loop_layers} + {self.loop_coda_layers}"
            )
        if self.loop_cycles < 2:
            raise ValueError(f"GLM-5.4 requires loop_cycles >= 2, got {self.loop_cycles}")
        if self.loop_swa_window <= 0:
            raise ValueError(f"GLM-5.4 requires positive loop_swa_window, got {self.loop_swa_window}")
        if self.qk_nope_head_dim + self.qk_rope_head_dim != self.qk_head_dim:
            raise ValueError(
                f"GLM-5.4 qk_head_dim ({self.qk_head_dim}) must equal "
                f"qk_nope_head_dim ({self.qk_nope_head_dim}) + qk_rope_head_dim ({self.qk_rope_head_dim})"
            )
        if self.index_head_dim < self.qk_rope_head_dim or (self.index_head_dim & (self.index_head_dim - 1)) != 0:
            raise ValueError(
                f"GLM-5.4 index_head_dim ({self.index_head_dim}) must be a power of two >= qk_rope_head_dim"
            )
        if len(self.indexer_types) != self.num_hidden_layers or any(
            kind not in ("full", "shared") for kind in self.indexer_types
        ):
            raise ValueError(
                f"GLM-5.4 indexer_types requires {self.num_hidden_layers} entries of 'full' or 'shared'"
            )
        if self.indexer_types[0] != "full":
            raise ValueError("GLM-5.4 layer 0 must use a 'full' indexer")
        if len(self.layer_types) != self.num_hidden_layers or any(
            kind != "indexed_attention" for kind in self.layer_types
        ):
            raise ValueError(
                f"GLM-5.4 layer_types requires {self.num_hidden_layers} 'indexed_attention' entries"
            )
        if len(self.mlp_layer_types) != self.num_hidden_layers or any(
            kind not in ("dense", "sparse") for kind in self.mlp_layer_types
        ):
            raise ValueError(
                f"GLM-5.4 mlp_layer_types requires {self.num_hidden_layers} entries of 'dense' or 'sparse'"
            )
        if self.position_embedding_type != "mrope-interleave" or not (
            self.rope_interleave and self.indexer_rope_interleave
        ):
            raise ValueError("GLM-5.4 requires interleaved MRoPE for attention and indexers")
        rope_type = self.rope_parameters.get("rope_type", "default")
        partial = float(self.rope_parameters.get("partial_rotary_factor", 1.0))
        if rope_type != "default" or partial != 1.0:
            raise ValueError("GLM-5.4 requires default RoPE over the full qk_rope_head_dim")
        sections = self.rope_parameters.get("mrope_section")
        if (
            not isinstance(sections, (list, tuple))
            or len(sections) != 3
            or any(type(s) is not int or s <= 0 for s in sections)
            or sum(sections) * 2 != self.qk_rope_head_dim
        ):
            raise ValueError(
                f"GLM-5.4 mrope_section must contain three positive ints summing to "
                f"{self.qk_rope_head_dim // 2}, got {sections!r}"
            )
        if self.scoring_func != "sigmoid" or self.topk_method != "noaux_tc":
            raise ValueError("GLM-5.4 routing requires scoring_func='sigmoid' and topk_method='noaux_tc'")

    @property
    def effective_num_hidden_layers(self) -> int:
        return self.loop_prelude_layers + self.loop_cycles * self.loop_layers + self.loop_coda_layers

    @property
    def loop_start_layer(self) -> int:
        return self.loop_prelude_layers

    @property
    def loop_end_layer(self) -> int:
        return self.loop_prelude_layers + self.loop_layers

    @property
    def mrope_section(self) -> tuple[int, int, int]:
        sections = self.rope_parameters["mrope_section"]
        return (int(sections[0]), int(sections[1]), int(sections[2]))

    @property
    def rope_theta(self) -> float:
        return float(self.rope_parameters["rope_theta"])

    @property
    def full_indexer_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.indexer_types) if kind == "full")

    @property
    def index_group_size(self) -> int:
        return 1

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Glm54TextConfig:
        num_layers = int(raw.get("num_hidden_layers", 78))
        first_dense = int(raw.get("first_k_dense_replace", 3))
        qk_nope = int(raw.get("qk_nope_head_dim", 192))
        qk_rope = int(raw.get("qk_rope_head_dim", 64))
        qk_head = int(raw.get("qk_head_dim", qk_nope + qk_rope))

        raw_indexer = raw.get("indexer_types")
        if raw_indexer is None:
            pattern = raw.get("index_topk_pattern")
            if pattern is not None:
                indexer_types = tuple(
                    {"F": "full", "S": "shared"}[c] if isinstance(pattern, str) else str(c)
                    for c in pattern
                )
            elif "index_topk_freq" in raw or "index_skip_topk_offset" in raw:
                freq = max(int(raw.get("index_topk_freq", 1)), 1)
                offset = int(raw.get("index_skip_topk_offset", 2))
                indexer_types = tuple(
                    "full" if (max(i - offset + 1, 0) % freq) == 0 else "shared"
                    for i in range(num_layers)
                )
            else:
                indexer_types = _default_indexer_types(num_layers)
        else:
            indexer_types = tuple(str(kind) for kind in raw_indexer)

        raw_layers = raw.get("layer_types")
        layer_types = ("indexed_attention",) * num_layers if raw_layers is None else tuple(str(x) for x in raw_layers)

        raw_mlp = raw.get("mlp_layer_types")
        if raw_mlp is None:
            n_dense = min(first_dense, num_layers)
            mlp_layer_types = ("dense",) * n_dense + ("sparse",) * (num_layers - n_dense)
        else:
            mlp_layer_types = tuple(str(x) for x in raw_mlp)

        raw_rope = dict(raw.get("rope_parameters") or {})
        raw_rope.setdefault("rope_type", "default")
        raw_rope.setdefault("rope_theta", float(raw.get("rope_theta", DEFAULT_TEXT_ROPE_THETA)))
        raw_rope.setdefault("partial_rotary_factor", 1.0)
        raw_rope.setdefault("mrope_section", list(DEFAULT_MROPE_SECTION))
        raw_rope["mrope_section"] = [int(s) for s in raw_rope["mrope_section"]]

        return cls(
            model_type=str(raw.get("model_type", "glm_loop_text")),
            vocab_size=int(raw.get("vocab_size", 154880)),
            hidden_size=int(raw.get("hidden_size", 6144)),
            intermediate_size=int(raw.get("intermediate_size", 12288)),
            moe_intermediate_size=int(raw.get("moe_intermediate_size", 2048)),
            num_hidden_layers=num_layers,
            num_attention_heads=int(raw.get("num_attention_heads", 64)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 64)),
            n_shared_experts=int(raw.get("n_shared_experts", 1)),
            n_routed_experts=int(raw.get("n_routed_experts", raw.get("num_experts", 256))),
            routed_scaling_factor=float(raw.get("routed_scaling_factor", 2.5)),
            kv_lora_rank=int(raw.get("kv_lora_rank", 512)),
            q_lora_rank=int(raw.get("q_lora_rank", 2048)),
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            qk_head_dim=qk_head,
            v_head_dim=int(raw.get("v_head_dim", 256)),
            head_dim=qk_rope,
            n_group=int(raw.get("n_group", 1)),
            topk_group=int(raw.get("topk_group", 1)),
            num_experts_per_tok=int(raw.get("num_experts_per_tok", 8)),
            norm_topk_prob=bool(raw.get("norm_topk_prob", True)),
            hidden_act=str(raw.get("hidden_act", "silu")),
            max_position_embeddings=int(raw.get("max_position_embeddings", 1_048_576)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
            pad_token_id=raw.get("pad_token_id", 154820),
            bos_token_id=raw.get("bos_token_id"),
            eos_token_id=_normalize_eos(raw.get("eos_token_id")),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            attention_bias=bool(raw.get("attention_bias", False)),
            attention_dropout=float(raw.get("attention_dropout", 0.0)),
            first_k_dense_replace=first_dense,
            index_topk=int(raw.get("index_topk", 2048)),
            index_head_dim=int(raw.get("index_head_dim", 128)),
            index_n_heads=int(raw.get("index_n_heads", 32)),
            loop_prelude_layers=int(raw.get("loop_prelude_layers", 26)),
            loop_layers=int(raw.get("loop_layers", 28)),
            loop_cycles=int(raw.get("loop_cycles", 2)),
            loop_coda_layers=int(raw.get("loop_coda_layers", 24)),
            loop_swa_window=int(raw.get("loop_swa_window", 128)),
            num_nextn_predict_layers=int(raw.get("num_nextn_predict_layers", 1)),
            index_share_for_mtp_iteration=bool(raw.get("index_share_for_mtp_iteration", True)),
            position_embedding_type=str(raw.get("position_embedding_type") or "mrope-interleave"),
            rope_interleave=bool(raw.get("rope_interleave", True)),
            indexer_rope_interleave=bool(raw.get("indexer_rope_interleave", True)),
            moe_router_dtype=str(raw.get("moe_router_dtype") or "float32"),
            scoring_func=str(raw.get("scoring_func", "sigmoid")),
            topk_method=str(raw.get("topk_method", "noaux_tc")),
            rope_parameters=raw_rope,
            indexer_types=indexer_types,
            layer_types=layer_types,
            mlp_layer_types=mlp_layer_types,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "moe_intermediate_size": self.moe_intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "n_shared_experts": self.n_shared_experts,
            "n_routed_experts": self.n_routed_experts,
            "routed_scaling_factor": self.routed_scaling_factor,
            "kv_lora_rank": self.kv_lora_rank,
            "q_lora_rank": self.q_lora_rank,
            "qk_nope_head_dim": self.qk_nope_head_dim,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "qk_head_dim": self.qk_head_dim,
            "v_head_dim": self.v_head_dim,
            "head_dim": self.head_dim,
            "n_group": self.n_group,
            "topk_group": self.topk_group,
            "num_experts_per_tok": self.num_experts_per_tok,
            "norm_topk_prob": self.norm_topk_prob,
            "hidden_act": self.hidden_act,
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": list(self.eos_token_id),
            "tie_word_embeddings": self.tie_word_embeddings,
            "attention_bias": self.attention_bias,
            "attention_dropout": self.attention_dropout,
            "first_k_dense_replace": self.first_k_dense_replace,
            "index_topk": self.index_topk,
            "index_head_dim": self.index_head_dim,
            "index_n_heads": self.index_n_heads,
            "loop_prelude_layers": self.loop_prelude_layers,
            "loop_layers": self.loop_layers,
            "loop_cycles": self.loop_cycles,
            "loop_coda_layers": self.loop_coda_layers,
            "loop_swa_window": self.loop_swa_window,
            "num_nextn_predict_layers": self.num_nextn_predict_layers,
            "index_share_for_mtp_iteration": self.index_share_for_mtp_iteration,
            "position_embedding_type": self.position_embedding_type,
            "rope_interleave": self.rope_interleave,
            "indexer_rope_interleave": self.indexer_rope_interleave,
            "moe_router_dtype": self.moe_router_dtype,
            "scoring_func": self.scoring_func,
            "topk_method": self.topk_method,
            "rope_parameters": dict(self.rope_parameters),
            "indexer_types": list(self.indexer_types),
            "layer_types": list(self.layer_types),
            "mlp_layer_types": list(self.mlp_layer_types),
        }


@dataclass(frozen=True)
class Glm54VisionConfig:
    """Validated vision-encoder configuration for GLM-5.4 (`glm_loop_vision`)."""

    model_type: str = "glm_loop_vision"
    depth: int = 24
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_heads: int = 16
    in_channels: int = 3
    image_size: int = 448
    patch_size: int = 14
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    out_hidden_size: int = 6144
    projection_intermediate_size: int = 10240
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"
    attention_bias: bool = True
    attention_dropout: float = 0.0
    swiglu_limit: float | None = None
    rope_parameters: Mapping[str, Any] = field(
        default_factory=lambda: {"rope_type": "axial", "rope_theta": DEFAULT_VISION_ROPE_THETA}
    )

    def __post_init__(self):
        if self.model_type != "glm_loop_vision":
            raise ValueError(
                f"GLM-5.4 vision config requires model_type='glm_loop_vision', got {self.model_type!r}"
            )
        if self.hidden_size <= 0 or self.num_heads <= 0 or self.hidden_size % self.num_heads != 0:
            raise ValueError("GLM-5.4 vision hidden_size must be divisible by num_heads")
        if self.depth <= 0 or self.spatial_merge_size <= 0 or self.patch_size <= 0 or self.temporal_patch_size <= 0:
            raise ValueError("GLM-5.4 vision depth, patch_size, temporal_patch_size, and merge size must be positive")
        if self.rope_parameters.get("rope_type") != "axial":
            raise ValueError(
                f"GLM-5.4 vision requires axial RoPE, got {self.rope_parameters.get('rope_type')!r}"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Glm54VisionConfig:
        raw_rope = dict(raw.get("rope_parameters") or {})
        raw_rope.setdefault("rope_type", "axial")
        raw_rope.setdefault("rope_theta", float(raw.get("rope_theta", DEFAULT_VISION_ROPE_THETA)))
        swiglu_limit = raw.get("swiglu_limit")
        if swiglu_limit is not None:
            swiglu_limit = float(swiglu_limit)
            if swiglu_limit <= 0.0:
                swiglu_limit = None
        return cls(
            model_type=str(raw.get("model_type", "glm_loop_vision")),
            depth=int(raw.get("depth", 24)),
            hidden_size=int(raw.get("hidden_size", 1024)),
            intermediate_size=int(raw.get("intermediate_size", 4096)),
            num_heads=int(raw.get("num_heads", 16)),
            in_channels=int(raw.get("in_channels", 3)),
            image_size=_normalize_int_scalar(raw.get("image_size", 448), "image_size"),
            patch_size=_normalize_int_scalar(raw.get("patch_size", 14), "patch_size"),
            temporal_patch_size=_normalize_int_scalar(raw.get("temporal_patch_size", 2), "temporal_patch_size"),
            spatial_merge_size=int(raw.get("spatial_merge_size", 2)),
            out_hidden_size=int(raw.get("out_hidden_size", 6144)),
            projection_intermediate_size=int(raw.get("projection_intermediate_size", 10240)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
            hidden_act=str(raw.get("hidden_act", "silu")),
            attention_bias=bool(raw.get("attention_bias", True)),
            attention_dropout=float(raw.get("attention_dropout", 0.0)),
            swiglu_limit=swiglu_limit,
            rope_parameters=raw_rope,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "depth": self.depth,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_heads": self.num_heads,
            "in_channels": self.in_channels,
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "temporal_patch_size": self.temporal_patch_size,
            "spatial_merge_size": self.spatial_merge_size,
            "out_hidden_size": self.out_hidden_size,
            "projection_intermediate_size": self.projection_intermediate_size,
            "rms_norm_eps": self.rms_norm_eps,
            "hidden_act": self.hidden_act,
            "attention_bias": self.attention_bias,
            "attention_dropout": self.attention_dropout,
            "swiglu_limit": self.swiglu_limit,
            "rope_parameters": dict(self.rope_parameters),
        }


@dataclass(frozen=True)
class Glm54Config:
    """Top-level multimodal configuration for GLM-5.4 (`GlmLoopForConditionalGeneration`)."""

    text_config: Glm54TextConfig = field(default_factory=Glm54TextConfig)
    vision_config: Glm54VisionConfig = field(default_factory=Glm54VisionConfig)
    model_type: str = EXPECTED_MODEL_TYPE
    architectures: tuple[str, ...] = (EXPECTED_ARCHITECTURE,)
    image_token_id: int = 154854
    video_token_id: int = 154855
    image_start_token_id: int = 154830
    image_end_token_id: int = 154831
    video_start_token_id: int = 154832
    video_end_token_id: int = 154833
    tie_word_embeddings: bool = False
    eos_token_id: tuple[int, ...] = DEFAULT_EOS_TOKEN_IDS
    draft: Any = None

    def __post_init__(self):
        if self.model_type != EXPECTED_MODEL_TYPE or self.architectures != (EXPECTED_ARCHITECTURE,):
            raise ValueError(f"GLM-5.4 preparation requires {EXPECTED_ARCHITECTURE} ({EXPECTED_MODEL_TYPE})")
        if self.vision_config.out_hidden_size != self.text_config.hidden_size:
            raise ValueError(
                f"GLM-5.4 vision out_hidden_size ({self.vision_config.out_hidden_size}) must equal "
                f"text hidden_size ({self.text_config.hidden_size})"
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Glm54Config:
        if raw.get("model_type") != EXPECTED_MODEL_TYPE or raw.get("architectures") != [EXPECTED_ARCHITECTURE]:
            raise ValueError(f"GLM-5.4 preparation requires {EXPECTED_ARCHITECTURE}")
        raw_text = raw.get("text_config")
        raw_vision = raw.get("vision_config")
        if not isinstance(raw_text, Mapping) or not isinstance(raw_vision, Mapping):
            raise ValueError("GLM-5.4 config.json must provide text_config and vision_config mappings")
        text_config = Glm54TextConfig.from_dict(raw_text)
        vision_config = Glm54VisionConfig.from_dict(raw_vision)
        eos = raw.get("eos_token_id")
        return cls(
            text_config=text_config,
            vision_config=vision_config,
            model_type=str(raw["model_type"]),
            architectures=tuple(str(arch) for arch in raw["architectures"]),
            image_token_id=int(raw.get("image_token_id", 154854)),
            video_token_id=int(raw.get("video_token_id", 154855)),
            image_start_token_id=int(raw.get("image_start_token_id", 154830)),
            image_end_token_id=int(raw.get("image_end_token_id", 154831)),
            video_start_token_id=int(raw.get("video_start_token_id", 154832)),
            video_end_token_id=int(raw.get("video_end_token_id", 154833)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", text_config.tie_word_embeddings)),
            eos_token_id=text_config.eos_token_id if eos is None else _normalize_eos(eos),
        )

    @classmethod
    def load(cls, snapshot: str | Path) -> Glm54Config:
        raw = json.loads((Path(snapshot) / "config.json").read_text())
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "architectures": list(self.architectures),
            "text_config": self.text_config.to_dict(),
            "vision_config": self.vision_config.to_dict(),
            "image_token_id": self.image_token_id,
            "video_token_id": self.video_token_id,
            "image_start_token_id": self.image_start_token_id,
            "image_end_token_id": self.image_end_token_id,
            "video_start_token_id": self.video_start_token_id,
            "video_end_token_id": self.video_end_token_id,
            "tie_word_embeddings": self.tie_word_embeddings,
            "eos_token_id": list(self.eos_token_id),
        }


def _text_config(config: Glm54Config | Glm54TextConfig) -> Glm54TextConfig:
    return config.text_config if isinstance(config, Glm54Config) else config


def is_full_indexer_layer(config: Glm54Config | Glm54TextConfig, layer_idx: int) -> bool:
    """Return True when physical decoder layer ``layer_idx`` (or MTP layer 78) owns a full DSA indexer."""
    text = _text_config(config)
    if type(layer_idx) is not int:
        raise TypeError(f"layer_idx must be an int, got {type(layer_idx).__name__}")
    if 0 <= layer_idx < text.num_hidden_layers:
        return text.indexer_types[layer_idx] == "full"
    if text.num_nextn_predict_layers > 0 and layer_idx == text.num_hidden_layers:
        return True
    raise ValueError(f"GLM-5.4 layer_idx {layer_idx} is out of range for {text.num_hidden_layers} layers")


def indexer_owner_layer(config: Glm54Config | Glm54TextConfig, layer_idx: int) -> int:
    """Return the physical layer index whose full DSA indexer supplies top-k indices for ``layer_idx``."""
    text = _text_config(config)
    if is_full_indexer_layer(text, layer_idx):
        return layer_idx
    for candidate in range(layer_idx - 1, -1, -1):
        if text.indexer_types[candidate] == "full":
            return candidate
    raise ValueError(f"GLM-5.4 shared layer {layer_idx} has no preceding full indexer layer")


class Glm54RMSNorm(nn.Module):
    """RMSNorm matching GLM-5.4 precision semantics: FP32 variance, cast before gain."""

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        values = hidden_states.to(torch.float32)
        variance = values.pow(2).mean(-1, keepdim=True)
        values = values * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * values.to(input_dtype)


class Glm54IndexerLayerNorm(nn.LayerNorm):
    """LayerNorm matching GLM-5.4 indexer key normalization: FP32 statistics and parameters."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6):
        super().__init__(normalized_shape, eps=eps, dtype=torch.float32)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = F.layer_norm(
            hidden_states.float(),
            self.normalized_shape,
            self.weight.float(),
            self.bias.float(),
            self.eps,
        )
        return out.to(hidden_states.dtype)


class Glm54Indexer(nn.Module):
    """Structural container for a full DSA indexer layer."""

    def __init__(self, config: Glm54TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.softmax_scale = self.head_dim**-0.5
        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.k_norm = Glm54IndexerLayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(self.hidden_size, self.n_heads, bias=False)


class Glm54Attention(nn.Module):
    """Structural container for a GLM-5.4 MLA attention block with optional full indexer."""

    def __init__(self, config: Glm54TextConfig, layer_idx: int, *, full_indexer: bool | None = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.scaling = self.qk_head_dim**-0.5
        self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=config.attention_bias)
        self.q_a_layernorm = Glm54RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = Glm54RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=config.attention_bias)
        is_full = is_full_indexer_layer(config, layer_idx) if full_indexer is None else bool(full_indexer)
        self.skip_topk = not is_full
        self.indexer = Glm54Indexer(config, layer_idx) if is_full else None


class Glm54DenseMLP(nn.Module):
    """Structural container for a dense SwiGLU MLP block (layers 0..2 and shared experts)."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)


class Glm54TopkRouter(nn.Module):
    """Structural container for the sigmoid top-k MoE router."""

    def __init__(self, config: Glm54TextConfig):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts, dtype=torch.float32))


class Glm54MoE(nn.Module):
    """Structural container for a GLM-5.4 MoE block without per-expert meta submodule overhead."""

    def __init__(self, config: Glm54TextConfig):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.moe_intermediate_size = config.moe_intermediate_size
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gate = Glm54TopkRouter(config)
        self.shared_experts = Glm54DenseMLP(
            config.hidden_size,
            config.n_shared_experts * config.moe_intermediate_size,
        )


class Glm54DecoderLayer(nn.Module):
    """Structural container for one physical GLM-5.4 decoder layer."""

    def __init__(self, config: Glm54TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = Glm54Attention(config, layer_idx)
        self.is_moe = config.mlp_layer_types[layer_idx] == "sparse"
        self.mlp = (
            Glm54MoE(config)
            if self.is_moe
            else Glm54DenseMLP(config.hidden_size, config.intermediate_size)
        )
        self.input_layernorm = Glm54RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Glm54RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Glm54DampGate(nn.Linear):
    """Per-cycle scalar damping gate applied to loop-region residual updates."""

    def __init__(self, config: Glm54TextConfig):
        super().__init__(config.hidden_size, 1, bias=True)
        self.loop_cycles = config.loop_cycles


class Glm54TextModel(nn.Module):
    """Structural container for the GLM-5.4 text backbone."""

    def __init__(self, config: Glm54TextConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList([Glm54DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = Glm54RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.loop_damp_gates = nn.ModuleList([Glm54DampGate(config) for _ in range(config.loop_cycles)])


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 2D axial rotary embeddings to vision queries and keys in FP32."""
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q_f, k_f = q.float(), k.float()
    cos_f, sin_f = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q_f * cos_f) + (_rotate_half(q_f) * sin_f)
    k_embed = (k_f * cos_f) + (_rotate_half(k_f) * sin_f)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class Glm54VisionRotaryEmbedding(nn.Module):
    """2D axial rotary position embedding for the GLM-5.4 vision encoder."""

    def __init__(self, config: Glm54VisionConfig):
        super().__init__()
        self.config = config
        base = float(config.rope_parameters["rope_theta"])
        spatial_dim = config.head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float32)
        cos = self._recompose(freqs.cos())
        sin = self._recompose(freqs.sin())
        return cos, sin

    @staticmethod
    def _recompose(freq: torch.Tensor) -> torch.Tensor:
        flat = freq.flatten(1)
        return torch.cat((flat, flat), dim=-1)


class Glm54VisionPatchEmbed(nn.Module):
    """3D patch embedding convolution for GLM-5.4 images and video frames."""

    def __init__(self, config: Glm54VisionConfig):
        super().__init__()
        kernel_size = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.in_channels, config.hidden_size, kernel_size=kernel_size, stride=kernel_size)


class Glm54VisionAttention(nn.Module):
    """Structural container for a GLM-5.4 vision self-attention block."""

    def __init__(self, config: Glm54VisionConfig):
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.qkv = nn.Linear(config.hidden_size, config.hidden_size * 3, bias=config.attention_bias)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Glm54RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Glm54RMSNorm(self.head_dim, eps=config.rms_norm_eps)


class Glm54VisionMLP(nn.Module):
    """Unclamped SwiGLU MLP for a GLM-5.4 vision block."""

    def __init__(self, config: Glm54VisionConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.attention_bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.attention_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.attention_bias)
        self.act_fn = nn.SiLU()

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


class Glm54VisionBlock(nn.Module):
    """Pre-norm ViT transformer block matching GLM-5.4 vision parameter paths."""

    def __init__(self, config: Glm54VisionConfig):
        super().__init__()
        self.norm1 = Glm54RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = Glm54RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = Glm54VisionAttention(config)
        self.mlp = Glm54VisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Glm54VisionPatchMerger(nn.Module):
    """Post-downsample vision-to-text projection and unclamped SwiGLU merger."""

    def __init__(self, config: Glm54VisionConfig):
        super().__init__()
        dim = config.out_hidden_size
        context_dim = config.projection_intermediate_size
        self.proj = nn.Linear(dim, dim, bias=False)
        self.post_projection_norm = nn.LayerNorm(dim, eps=config.rms_norm_eps)
        self.gate_proj = nn.Linear(dim, context_dim, bias=False)
        self.up_proj = nn.Linear(dim, context_dim, bias=False)
        self.down_proj = nn.Linear(context_dim, dim, bias=False)
        self.act1 = nn.GELU()
        self.act_fn = nn.SiLU()

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.act1(self.post_projection_norm(self.proj(hidden_state)))
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


class Glm54VisionModel(nn.Module):
    """Structural container for the 24-layer GLM-5.4 vision encoder (`model.visual`)."""

    def __init__(self, config: Glm54VisionConfig):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.patch_embed = Glm54VisionPatchEmbed(config)
        self.rotary_pos_emb = Glm54VisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList([Glm54VisionBlock(config) for _ in range(config.depth)])
        self.post_layernorm = Glm54RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.downsample = nn.Conv2d(
            in_channels=config.hidden_size,
            out_channels=config.out_hidden_size,
            kernel_size=config.spatial_merge_size,
            stride=config.spatial_merge_size,
        )
        self.merger = Glm54VisionPatchMerger(config)


class Glm54MultimodalModel(nn.Module):
    """Structural container pairing ``visual`` and ``language_model`` under ``model``."""

    def __init__(self, config: Glm54Config):
        super().__init__()
        self.config = config
        self.visual = Glm54VisionModel(config.vision_config)
        self.language_model = Glm54TextModel(config.text_config)


class Glm54ForConditionalGeneration(nn.Module):
    """Canonical meta-device module tree for GLM-5.4 preparation."""

    def __init__(self, config: Glm54Config):
        super().__init__()
        self.config = config
        self.model = Glm54MultimodalModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)


def create_model_tree(snapshot: str | Path) -> Glm54ForConditionalGeneration:
    """Construct the GLM-5.4 module tree on meta storage without checkpoint transfers.

    Packed weight loading, tensor-parallel partitioning, and prepared component
    replacement must precede execution. This function does not initialize CUDA
    or provide a serving forward.
    """
    config = Glm54Config.load(snapshot)
    with torch.device("meta"):
        model = Glm54ForConditionalGeneration(config)
    return model.eval().requires_grad_(False)
