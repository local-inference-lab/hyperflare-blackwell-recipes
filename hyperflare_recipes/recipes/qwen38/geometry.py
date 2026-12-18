# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared architecture geometry profiles for Qwen3.8-Flash-Next and Qwen4-35B-A3B."""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_VISION_GEOMETRIES = ((1152, 16, 4304, 27), (1024, 16, 4096, 24), (768, 12, 3072, 12))


@dataclass(frozen=True)
class QwenGeometry:
    """Architecture dimensions shared across Qwen hybrid GDN/QSA/HC/PLE/MoE models."""

    name: str
    architecture: str
    model_type: str
    text_model_type: str
    vision_model_type: str
    hidden_size: int
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    hc_count: int
    hc_lowrank: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    max_position_embeddings: int
    ple_embed_dim: int
    ple_table_planes: int
    ple_rows_per_plane: int
    ple_base_table_size: int
    ple_table_alignment: int
    vision_out_hidden_size: int
    norm_weight_dtypes: tuple[str, ...] = ("F32",)
    strict_frontend_hashes: bool = True
    dflash_capture_mixed_input: bool = False
    valid_vocab_size: int = 248077

    @property
    def residual_width(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def gdn_layers(self) -> tuple[int, ...]:
        return tuple(layer for layer in range(self.num_hidden_layers) if layer % 4 != 3)

    @property
    def qsa_layers(self) -> tuple[int, ...]:
        return tuple(range(3, self.num_hidden_layers, 4))

    @property
    def mtp_layer_idx(self) -> int:
        return self.num_hidden_layers

    @property
    def excluded_quantization_alias(self) -> str:
        return f"mtp.layers.{self.mtp_layer_idx}.mlp.experts"

    @property
    def gdn_k_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def gdn_v_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def gdn_conv_dim(self) -> int:
        return 2 * self.gdn_k_dim + self.gdn_v_dim

    @property
    def qsa_q_proj_width(self) -> int:
        return self.num_attention_heads * self.head_dim * 2

    @property
    def qsa_kv_proj_width(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def qsa_o_proj_width(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def ple_embedding_width(self) -> int:
        return self.ple_embed_dim // 16

    @property
    def ple_packed_width(self) -> int:
        return self.ple_embedding_width // 2

    @property
    def ple_scale_width(self) -> int:
        return self.ple_embedding_width // 16

    @property
    def ple_table_rows(self) -> int:
        return self.ple_table_planes * self.ple_rows_per_plane

    @property
    def ple_row_bytes(self) -> int:
        return self.ple_packed_width + self.ple_scale_width

    def ple_staging_bytes(self, tokens: int, *, fp8: bool) -> int:
        """Rows for 16 n-gram heads, their optional scale bytes and one INT64 hash per head."""
        row_bytes = self.ple_embedding_width if fp8 else self.ple_row_bytes
        return tokens * 16 * (row_bytes + 8)

    @property
    def ple_fp8_bytes(self) -> int:
        return self.ple_table_rows * self.ple_embedding_width

    @property
    def ple_table_bytes(self) -> int:
        return self.ple_table_rows * self.ple_row_bytes

    @property
    def valid_hc_lowranks(self) -> tuple[int, ...]:
        return tuple(self.hc_lowrank // ws for ws in (4, 2, 1))

    def expert_scale_scratch_shapes(self, world_size: int = 1) -> tuple[tuple[int, int], tuple[int, int]]:
        w13_rows = ((2 * self.moe_intermediate_size // world_size + 127) // 128) * 128
        w13_cols = self.hidden_size // 16
        w2_cols = ((self.moe_intermediate_size // (16 * world_size) + 3) // 4) * 4
        return (w13_rows, w13_cols), (self.hidden_size, w2_cols)

    def expert_scale_scratch_bytes_per_expert(self, world_size: int = 1) -> int:
        (w13_rows, w13_cols), (w2_rows, w2_cols) = self.expert_scale_scratch_shapes(world_size)
        return w13_rows * w13_cols + w2_rows * w2_cols

    @property
    def routed_expert_scale_bytes(self) -> int:
        return self.num_hidden_layers * self.num_experts * self.expert_scale_scratch_bytes_per_expert()

    @property
    def text_geometry(self) -> dict[str, object]:
        return {
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "hc_count": self.hc_count,
            "hc_lowrank": self.hc_lowrank,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "moe_intermediate_size": self.moe_intermediate_size,
            "shared_expert_intermediate_size": self.shared_expert_intermediate_size,
            "linear_num_key_heads": self.linear_num_key_heads,
            "linear_num_value_heads": self.linear_num_value_heads,
            "linear_key_head_dim": self.linear_key_head_dim,
            "linear_value_head_dim": self.linear_value_head_dim,
            "linear_conv_kernel_dim": self.linear_conv_kernel_dim,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "max_position_embeddings": self.max_position_embeddings,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "split_ngram_parts": self.ple_table_planes,
            "ple_embed_dim": self.ple_embed_dim,
            "ple_conv_kernel_size": 4,
            "ple_layer_ids": [2],
            "ple_embedding_dtype": "nvfp4",
            "mtp_num_hidden_layers": 1,
        }

    @property
    def vision_geometry(self) -> dict[str, object]:
        return {
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "out_hidden_size": self.vision_out_hidden_size,
            "in_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 2304,
        }


QWEN38_GEOMETRY = QwenGeometry(
    name="qwen38",
    architecture="Qwen4ExpForConditionalGeneration",
    model_type="qwen4_exp",
    text_model_type="qwen4_exp_text",
    vision_model_type="qwen4_exp_vision",
    hidden_size=2560,
    vocab_size=248320,
    num_hidden_layers=48,
    num_attention_heads=24,
    num_key_value_heads=2,
    head_dim=256,
    hc_count=4,
    hc_lowrank=320,
    num_experts=512,
    num_experts_per_tok=10,
    moe_intermediate_size=640,
    shared_expert_intermediate_size=640,
    linear_num_key_heads=16,
    linear_num_value_heads=48,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    max_position_embeddings=262144,
    ple_embed_dim=2560,
    ple_table_planes=128,
    ple_rows_per_plane=2500012,
    ple_base_table_size=20000000,
    ple_table_alignment=128,
    vision_out_hidden_size=2560,
    norm_weight_dtypes=("F32",),
    strict_frontend_hashes=True,
)

QWEN4_35B_GEOMETRY = QwenGeometry(
    name="qwen4_35b",
    architecture="Qwen4MoeForConditionalGeneration",
    model_type="qwen4_moe",
    text_model_type="qwen4_moe_text",
    vision_model_type="qwen4_moe_vision",
    hidden_size=2048,
    vocab_size=248320,
    num_hidden_layers=40,
    num_attention_heads=16,
    num_key_value_heads=2,
    head_dim=256,
    hc_count=4,
    hc_lowrank=256,
    num_experts=256,
    num_experts_per_tok=8,
    moe_intermediate_size=512,
    shared_expert_intermediate_size=512,
    linear_num_key_heads=16,
    linear_num_value_heads=32,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    max_position_embeddings=1048576,
    ple_embed_dim=2048,
    ple_table_planes=128,
    ple_rows_per_plane=1250028,
    ple_base_table_size=10000000,
    ple_table_alignment=512,
    vision_out_hidden_size=2048,
    norm_weight_dtypes=("F32", "BF16"),
    strict_frontend_hashes=False,
    dflash_capture_mixed_input=True,
)

GEOMETRIES = (QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY)
GEOMETRIES_BY_ARCHITECTURE = {g.architecture: g for g in GEOMETRIES}
GEOMETRIES_BY_HIDDEN_SIZE = {g.hidden_size: g for g in GEOMETRIES}


def geometry_for_config(config: dict) -> QwenGeometry:
    """Resolve the Qwen geometry profile from a parsed checkpoint config.json."""
    architectures = config.get("architectures") or ()
    model_type = config.get("model_type")
    for geometry in GEOMETRIES:
        if architectures == [geometry.architecture] and model_type == geometry.model_type:
            return geometry
    supported = ", ".join(g.architecture for g in GEOMETRIES)
    raise ValueError(f"unsupported Qwen architecture {architectures!r} / model_type {model_type!r}; expected one of {supported}")


def adapt_qwen4_config_dict(raw: dict) -> dict:
    """Adapt a qwen4_moe config dictionary for Transformers' Qwen4ExpConfig loader."""
    if raw.get("model_type") != "qwen4_moe":
        return raw
    adapted = dict(raw)
    adapted["model_type"] = "qwen4_exp"
    if isinstance(adapted.get("text_config"), dict):
        text = dict(adapted["text_config"])
        text["model_type"] = "qwen4_exp_text"
        adapted["text_config"] = text
    if isinstance(adapted.get("vision_config"), dict):
        vision = dict(adapted["vision_config"])
        vision["model_type"] = "qwen4_exp_vision"
        adapted["vision_config"] = vision
    return adapted
