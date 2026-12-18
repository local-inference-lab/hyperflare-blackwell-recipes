# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""NemoChonk (Mistral 5 Nano 95B-A7B and Flash 422B-A24B) architecture configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from hyperflare_recipes.components.pixtral_vision_sm103 import PixtralVisionConfig

PAGE_TOKENS = 64
FP8_MQA_ROW_BYTES = 528
INDEX_RECORD_BYTES = 132
CLAMPED_RELU2_LIMIT = 16.0
VOCAB_SIZE = 262144
NUM_RESIDUAL_STREAMS = 3
WIDE_RESIDUAL_MAX_FORGET = 0.1

# Vision encoder serving defaults (14x14 patches, 2x2 merge, 1540 px max edge -> 12,100 patches).
VISION_PATCH_SIZE = 14
VISION_SPATIAL_MERGE_SIZE = 2
VISION_PATCH_FEATURES = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE  # 588
VISION_PATCHES_PER_FEATURE = VISION_SPATIAL_MERGE_SIZE * VISION_SPATIAL_MERGE_SIZE  # 4
VISION_MAX_IMAGE_SIZE = 1540
VISION_MAX_GRID = VISION_MAX_IMAGE_SIZE // VISION_PATCH_SIZE  # 110
VISION_PATCH_CAPACITIES = (256, 1024, 4096, 12100)
VISION_FEATURES_PER_REQUEST = 12100  # Up to 4 max-res 1540x1540 images (or more smaller images)
VISION_MAX_IMAGES = 16
VISION_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
VISION_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)

BlockKind = Literal["M", "-", "ME", "*E"]


@dataclass(frozen=True)
class LayerSpec:
    """One occupied Megatron checkpoint block in NemoChonk's hybrid trunk.

    In NemoChonk's consolidated checkpoint, a routed shortcut-MoE sublayer (``E``)
    shares the index of the immediately preceding mixer (``M`` or ``*``), while
    dense FFN sublayers (``-``) occupy their own index.
    """

    checkpoint_index: int
    block_index: int
    kind: BlockKind

    @property
    def is_gdp(self) -> bool:
        return self.kind in ("M", "ME")

    @property
    def is_attention(self) -> bool:
        return self.kind == "*E"

    @property
    def is_dense_ffn(self) -> bool:
        return self.kind == "-"

    @property
    def has_moe(self) -> bool:
        return self.kind in ("ME", "*E")


@dataclass(frozen=True)
class ModelConfig:
    """Validated NemoChonk text + MTP geometry parsed from ``params.json``."""

    dim: int
    hidden_dim: int
    n_layers: int
    vocab_size: int
    max_position_embeddings: int
    norm_eps: float
    hybrid_layer_pattern: str
    # Sparse MQA + DSA indexer geometry
    n_heads: int
    n_kv_heads: int
    head_dim: int
    dsa_topk: int
    dsa_n_heads: int
    dsa_head_dim: int
    dsa_norm_eps: float
    dsa_fp8_kv_cache: bool
    # GDP linear-attention geometry
    gdp_n_qk_heads: int
    gdp_n_v_heads: int
    gdp_qk_head_dim: int
    gdp_v_head_dim: int
    gdp_conv_kernel_size: int
    gdp_num_householder: int
    gdp_decay_lower_bound: float | None
    # Latent shortcut MoE geometry
    num_experts: int
    num_experts_per_tok: int
    expert_latent_dim: int
    expert_hidden_dim: int
    routed_scale: float
    router_bias_space: Literal["logit", "score"]
    shortcut_moe_pos1: bool
    clamp_scale: float
    # Wide residual geometry
    num_residual_streams: int
    wide_residual_max_forget: float
    # Precision & MTP
    has_mxfp8_dense: bool
    unemb_logits_in_fp32: bool
    mtp_n_layers: int
    mtp_depth: int
    mtp_shortcut_moe: bool
    mtp_dsa_n_heads: int
    mtp_dsa_topk: int
    mtp_fp8_kv_cache: bool
    # Parsed occupied blocks
    layers: tuple[LayerSpec, ...]
    # Optional Pixtral vision encoder + patch merger + adapter geometry
    vision: PixtralVisionConfig | None = None

    @property
    def conv_dim(self) -> int:
        q_dim = self.gdp_n_qk_heads * self.gdp_qk_head_dim
        k_dim = self.gdp_num_householder * self.gdp_n_qk_heads * self.gdp_qk_head_dim
        v_dim = self.gdp_num_householder * self.gdp_n_v_heads * self.gdp_v_head_dim
        return q_dim + k_dim + v_dim

    @property
    def gdp_layers(self) -> tuple[LayerSpec, ...]:
        return tuple(layer for layer in self.layers if layer.is_gdp)

    @property
    def attention_layers(self) -> tuple[LayerSpec, ...]:
        return tuple(layer for layer in self.layers if layer.is_attention)

    @property
    def dense_ffn_layers(self) -> tuple[LayerSpec, ...]:
        return tuple(layer for layer in self.layers if layer.is_dense_ffn)

    @property
    def moe_layers(self) -> tuple[LayerSpec, ...]:
        return tuple(layer for layer in self.layers if layer.has_moe)

    @classmethod
    def load(cls, snapshot: str | Path) -> ModelConfig:
        raw = json.loads((Path(snapshot) / "params.json").read_text())
        pattern = str(raw["hybrid_layer_pattern"])
        if len(pattern) != int(raw["n_layers"]):
            raise ValueError(
                f"hybrid_layer_pattern length ({len(pattern)}) != n_layers ({raw['n_layers']})"
            )

        specs: list[LayerSpec] = []
        i = 0
        block_idx = 0
        while i < len(pattern):
            ch = pattern[i]
            if ch in ("M", "*") and i + 1 < len(pattern) and pattern[i + 1] == "E":
                kind: BlockKind = "ME" if ch == "M" else "*E"
                specs.append(LayerSpec(checkpoint_index=i, block_index=block_idx, kind=kind))
                i += 2
            elif ch in ("M", "-"):
                kind = "M" if ch == "M" else "-"
                specs.append(LayerSpec(checkpoint_index=i, block_index=block_idx, kind=kind))
                i += 1
            else:
                raise ValueError(f"Unsupported hybrid_layer_pattern token {ch!r} at index {i}")
            block_idx += 1

        dsa = raw["dsa"]
        gdp = raw["gdp"]
        moe = raw["moe"]
        mtp = raw["mtp"]
        mtp_dsa = mtp["dsa"]
        wide = raw["residual"]["wide_residual"]

        if int(gdp["qk_head_dim"]) != 128 or int(gdp["v_head_dim"]) != 64:
            raise ValueError(f"Unsupported GDP head dims: {gdp}")
        if int(gdp["conv_kernel_size"]) != 4 or int(gdp["num_householder"]) != 3:
            raise ValueError(f"Unsupported GDP conv/householder config: {gdp}")
        if int(raw["head_dim"]) != 256 or int(raw["n_kv_heads"]) != 1:
            raise ValueError("NemoChonk SM103 kernels require MQA n_kv_heads=1, head_dim=256")
        if int(dsa["head_dim"]) != 128 or not bool(dsa["fp8_indexer"]):
            raise ValueError(f"Unsupported DSA indexer config: {dsa}")
        if int(wide["num_residuals"]) != NUM_RESIDUAL_STREAMS:
            raise ValueError(f"Expected {NUM_RESIDUAL_STREAMS} residual streams, got {wide['num_residuals']}")

        decay_lb = gdp["decay"].get("lower_bound")
        bias_space = str(moe["router_bias_space"])
        if bias_space not in ("logit", "score"):
            raise ValueError(f"Unsupported router_bias_space: {bias_space!r}")

        vision_cfg = (
            PixtralVisionConfig.from_params(raw)
            if isinstance(raw.get("vision_encoder"), dict)
            else None
        )

        return cls(
            dim=int(raw["dim"]),
            hidden_dim=int(raw["hidden_dim"]),
            n_layers=int(raw["n_layers"]),
            vocab_size=int(raw["vocab_size"]),
            max_position_embeddings=int(raw["max_position_embeddings"]),
            norm_eps=float(raw["norm_eps"]),
            hybrid_layer_pattern=pattern,
            n_heads=int(raw["n_heads"]),
            n_kv_heads=int(raw["n_kv_heads"]),
            head_dim=int(raw["head_dim"]),
            dsa_topk=int(dsa["topk"]),
            dsa_n_heads=int(dsa["n_heads"]),
            dsa_head_dim=int(dsa["head_dim"]),
            dsa_norm_eps=float(dsa["norm_eps"]),
            dsa_fp8_kv_cache=bool(dsa["fp8_kv_cache"]),
            gdp_n_qk_heads=int(gdp["n_qk_heads"]),
            gdp_n_v_heads=int(gdp["n_v_heads"]),
            gdp_qk_head_dim=int(gdp["qk_head_dim"]),
            gdp_v_head_dim=int(gdp["v_head_dim"]),
            gdp_conv_kernel_size=int(gdp["conv_kernel_size"]),
            gdp_num_householder=int(gdp["num_householder"]),
            gdp_decay_lower_bound=None if decay_lb is None else float(decay_lb),
            num_experts=int(moe["num_experts"]),
            num_experts_per_tok=int(moe["num_experts_per_tok"]),
            expert_latent_dim=int(moe["expert_latent_dim"]),
            expert_hidden_dim=int(moe["expert_hidden_dim"]),
            routed_scale=float(moe["routed_scale"]),
            router_bias_space=bias_space,
            shortcut_moe_pos1=bool(moe["shortcut_moe_pos1"]),
            clamp_scale=float(raw.get("squared_relu_tanh_clamp_scale", CLAMPED_RELU2_LIMIT)),
            num_residual_streams=int(wide["num_residuals"]),
            wide_residual_max_forget=float(wide["retention"]["max_forget"]),
            has_mxfp8_dense=raw.get("quantization") is not None,
            unemb_logits_in_fp32=bool(raw.get("unemb_logits_in_fp32", True)),
            mtp_n_layers=int(mtp["n_layers"]),
            mtp_depth=int(mtp["depth"]),
            mtp_shortcut_moe=bool(mtp.get("shortcut_moe", False)),
            mtp_dsa_n_heads=int(mtp_dsa["n_heads"]),
            mtp_dsa_topk=int(mtp_dsa["topk"]),
            mtp_fp8_kv_cache=bool(mtp_dsa["fp8_kv_cache"]),
            layers=tuple(specs),
            vision=vision_cfg,
        )
