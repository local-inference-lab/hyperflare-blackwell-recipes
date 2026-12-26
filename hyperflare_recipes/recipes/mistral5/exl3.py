# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face NemoChonk and ExLlamaV3 MUL1 checkpoint inspection, byte accounting, and weight loading for Mistral 5."""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from ignition.errors import UsageError
from ignition.preparation.checkpoint import (
    CheckpointError,
    _parse_json,
    _read_header,
    parse_safetensors_index,
)
from ignition.preparation.persistent import (
    active_core_storage,
    allocated_tensor_bytes,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.progress import phase

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import SteeringSidecarV2
from hyperflare_recipes.components.weights import (
    transient_storage_context,
    DirectWeightLoader,
    _aligned_range,
    prepare_experts_weights,
)
from hyperflare_recipes.parameters import mxfp8_packed_bytes

from .config import DSAConfig, Mistral5Config, parse_hybrid_layer_pattern
from .mlp import UngatedMLPWeights

if TYPE_CHECKING:
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.moe.fused_moe import PreparedExperts

    from .vision import PixtralVisionSpec, PixtralVisionWeights
    from .weights import (
        BlockWeights,
        DSAIndexerWeights,
        GDPWeights,
        HostWeightAllocator,
        LatentMoEWeights,
        Mistral5Checkpoint,
        Mistral5Weights,
        MTPWeights,
        SparseMQAWeights,
        WideResidualWeights,
    )

__all__ = [
    "EXL3_DENSE_BITS",
    "EXL3_EXPERT_BITS",
    "EXL3_HADAMARD_BLOCK_SIZE",
    "EXL3_MUL1_SENTINEL",
    "EXL3_SLOT_CHANNELS",
    "HF_VISION_PREFIXES",
    "Exl3DequantCache",
    "Mistral5Exl3Bytes",
    "dequantize_mul1_linear",
    "dequantize_mul1_source_slice",
    "dequantize_mul1_tiles",
    "estimate_mistral5_exl3_bytes",
    "hadamard_128_matrix",
    "is_exl3_quantization",
    "is_hf_nemochonk_config",
    "load_hf_mistral5_weights",
    "load_hf_routed_exl3_experts",
    "load_hf_vision_weights",
    "mistral5_config_dict_from_hf",
    "mul1_codebook_lut",
    "validate_hf_checkpoint_inventory",
    "validate_mistral5_exl3_quantization",
    "validate_mul1_sentinel",
]

from hyperflare_recipes.components.exl3_mul1 import (
    EXL3_DENSE_BITS,
    EXL3_EXPERT_BITS,
    EXL3_HADAMARD_BLOCK_SIZE,
    EXL3_MUL1_SENTINEL,
    EXL3_SLOT_CHANNELS,
    Exl3DequantCache,
    _apply_h128_and_scales,
    _exl3_bits_from_tile_i16,
    _exl3_half_bits,
    _normalize_exl3_bits,
    _quantize_fp32_to_mxfp8_blocks,
    dequantize_mul1_linear,
    dequantize_mul1_tiles,
    hadamard_128_matrix,
    is_exl3_quantization,
    mul1_codebook_lut,
    validate_mul1_sentinel,
)

HF_VISION_PREFIXES: tuple[str, ...] = (
    "model.vision_tower.",
    "model.multi_modal_projector.",
)
_DEFAULT_CHUNK_N = 4096
_EXPERT_COPY_BATCH = 64


def is_hf_nemochonk_config(raw: object) -> bool:
    """Return True when ``raw`` is a Hugging Face ``NemoChonkConfig`` JSON mapping."""
    if not isinstance(raw, Mapping):
        return False
    if raw.get("model_type") == "nemochonk":
        return True
    archs = raw.get("architectures")
    if isinstance(archs, Sequence) and not isinstance(archs, (str, bytes)):
        if "NemoChonkForConditionalGeneration" in archs:
            return True
    return isinstance(raw.get("text_config"), Mapping) and "hybrid_layer_pattern" in raw["text_config"]



def _validate_finite_bpw(value: object, *, field_name: str) -> float:
    min_bits = float(min(EXL3_DENSE_BITS))
    max_bits = float(max(EXL3_DENSE_BITS))
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(
            f"Mistral 5 EXL3 {field_name} must be a finite number in [{min_bits}, {max_bits}]; got {value!r}"
        )
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < min_bits or parsed > max_bits:
        raise ValueError(
            f"Mistral 5 EXL3 {field_name} must be a finite number in [{min_bits}, {max_bits}]; got {value!r}"
        )
    return parsed


def validate_mistral5_exl3_quantization(quant: object) -> None:
    """Validate Mistral 5 / NemoChonk EXL3 ``quantization_config`` metadata fail-closed."""
    if not is_exl3_quantization(quant):
        raise ValueError("expected EXL3 quantization_config with quant_method='exl3'")
    assert isinstance(quant, Mapping)
    codebook = str(quant.get("codebook", "")).strip().lower()
    if codebook != "mul1":
        raise ValueError(
            f"Mistral 5 EXL3 requires codebook='mul1'; got {quant.get('codebook')!r}"
        )
    out_scales = quant.get("out_scales")
    if out_scales not in (None, "never", "auto"):
        raise ValueError(
            f"unsupported Mistral 5 EXL3 out_scales setting {out_scales!r}; "
            "expected None, 'never', or 'auto'"
        )
    for rate_field in ("bpw", "avg_bits", "bits"):
        if quant.get(rate_field) is not None:
            _validate_finite_bpw(quant[rate_field], field_name=rate_field)
    if quant.get("mtp_bits") is not None:
        try:
            _normalize_exl3_bits(quant["mtp_bits"], allowed=EXL3_EXPERT_BITS)
        except ValueError as exc:
            raise ValueError(
                f"Mistral 5 EXL3 mtp_bits must be one of {EXL3_EXPERT_BITS}; got {quant['mtp_bits']!r}"
            ) from exc
    for dense_field in ("head_bits", "vision_bits"):
        if quant.get(dense_field) is not None:
            _normalize_exl3_bits(quant[dense_field], allowed=EXL3_DENSE_BITS)


def mistral5_config_dict_from_hf(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Translate a Hugging Face ``NemoChonkConfig`` JSON dict into canonical ``Mistral5Config`` dict form."""
    if not is_hf_nemochonk_config(raw):
        raise ValueError("expected Hugging Face NemoChonk config.json mapping")
    quant = raw.get("quantization_config")
    if quant is not None:
        if not is_exl3_quantization(quant):
            raise ValueError(
                f"unsupported Hugging Face NemoChonk quantization_config: {quant.get('quant_method')!r}"
            )
        validate_mistral5_exl3_quantization(quant)

    text = raw.get("text_config")
    if not isinstance(text, Mapping):
        raise ValueError("NemoChonk config.json requires a text_config object")
    pattern = text.get("hybrid_layer_pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("NemoChonk text_config requires a nonempty hybrid_layer_pattern")
    mixer_kinds, ffn_kinds = parse_hybrid_layer_pattern(pattern)
    num_blocks = len(mixer_kinds)
    declared_blocks = text.get("num_hidden_layers")
    if declared_blocks is not None and int(declared_blocks) != num_blocks:
        raise ValueError(
            f"NemoChonk text_config.num_hidden_layers={declared_blocks} disagrees with "
            f"{num_blocks} fused blocks in hybrid_layer_pattern"
        )
    first_dense = 0
    for ffn in ffn_kinds:
        if ffn == "none":
            continue
        if ffn == "dense_ffn":
            first_dense += 1
        else:
            break

    dsa_dict: dict[str, Any] = {
        "topk": int(text["dsa_topk"]),
        "n_heads": int(text["dsa_n_heads"]),
        "head_dim": int(text["dsa_head_dim"]),
        "rope_head_dim": int(text.get("dsa_rope_head_dim", 0)),
        "match_nope": bool(text.get("dsa_match_nope", True)),
        "ssmax_scaling": bool(text.get("dsa_ssmax_scaling", False)),
        "norm_eps": float(text["dsa_norm_eps"]),
        "sharing": text.get("dsa_sharing"),
        "fp8_indexer": bool(text.get("dsa_fp8_indexer", True)),
        "fp8_kv_cache": bool(text.get("dsa_fp8_kv_cache", True)),
    }

    vision_dict: dict[str, Any] | None = None
    vision_raw = raw.get("vision_config")
    if isinstance(vision_raw, Mapping):
        proj_act = str(raw.get("projector_hidden_act", "gelu_pytorch_tanh"))
        if proj_act not in ("gelu_pytorch_tanh", "gelu"):
            raise ValueError(f"Unsupported NemoChonk projector_hidden_act: {proj_act!r}")
        img_size = int(vision_raw.get("image_size", 1540))
        vision_dict = {
            "image_token_id": int(raw.get("image_token_id", 10)),
            "image_break_token_id": int(raw.get("image_break_token_id", 12)),
            "image_end_token_id": int(raw.get("image_end_token_id", 13)),
            "intermediate_size": int(vision_raw["intermediate_size"]),
            "num_hidden_layers": int(vision_raw["num_hidden_layers"]),
            "num_attention_heads": int(vision_raw["num_attention_heads"]),
            "mm_projector_id": str(raw.get("mm_projector_id", "patch_merge")),
            "spatial_merge_size": int(raw.get("spatial_merge_size", 2)),
            "hidden_size": int(vision_raw["hidden_size"]),
            "num_channels": int(vision_raw.get("num_channels", 3)),
            "image_size": img_size,
            "max_image_size": int(vision_raw.get("max_image_size", img_size)),
            "patch_size": int(vision_raw.get("patch_size", 14)),
            "rope_theta": float(vision_raw.get("rope_theta", 10000.0)),
            "add_pre_mm_projector_layer_norm": bool(raw.get("add_pre_mm_projector_layer_norm", True)),
            "adapter_bias": bool(raw.get("adapter_bias", False)),
            "projector_gelu_tanh_approximate": proj_act == "gelu_pytorch_tanh",
        }

    mtp_layers = int(text.get("mtp_num_hidden_layers", 0) or 0)
    mtp_dict: dict[str, Any] | None = None
    if mtp_layers > 0:
        mtp_dict = {
            "n_layers": mtp_layers,
            "depth": int(text.get("mtp_depth", 3)),
            "target_activation_layers": str(text.get("mtp_target_activation_layers", "-1")),
            "norm_strategy": str(text.get("mtp_norm_strategy", "megatron")),
            "is_moe": bool(text.get("mtp_is_moe", True)),
            "nope": str(text.get("mtp_nope", "nope")),
            "shortcut_moe": bool(text.get("mtp_shortcut_moe", True)),
            "dsa": {
                "topk": int(text.get("mtp_dsa_topk", dsa_dict["topk"])),
                "n_heads": int(text.get("mtp_dsa_n_heads", dsa_dict["n_heads"])),
                "head_dim": int(text.get("mtp_dsa_head_dim", dsa_dict["head_dim"])),
                "rope_head_dim": int(text.get("mtp_dsa_rope_head_dim", 0)),
                "match_nope": bool(text.get("mtp_dsa_match_nope", True)),
                "ssmax_scaling": bool(text.get("mtp_dsa_ssmax_scaling", False)),
                "norm_eps": float(text.get("mtp_dsa_norm_eps", dsa_dict["norm_eps"])),
                "sharing": None,
                "fp8_indexer": bool(text.get("mtp_dsa_fp8_indexer", True)),
                "fp8_kv_cache": bool(text.get("mtp_dsa_fp8_kv_cache", False)),
            },
        }

    return {
        "dim": int(text["hidden_size"]),
        "n_layers": len(pattern),
        "head_dim": int(text["head_dim"]),
        "hidden_dim": int(text["intermediate_size"]),
        "n_heads": int(text["num_attention_heads"]),
        "n_kv_heads": int(text["num_key_value_heads"]),
        "rope_theta": float(text.get("rope_theta", 10000.0)),
        "norm_eps": float(text["rms_norm_eps"]),
        "vocab_size": int(text.get("vocab_size", raw.get("vocab_size"))),
        "tied_embeddings": bool(text.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))),
        "max_position_embeddings": int(
            text.get("max_position_embeddings", raw.get("max_position_embeddings"))
        ),
        "nope": str(text.get("nope", "nope")),
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": str(text["ffn_type"]),
        "squared_relu_tanh_clamp_scale": float(text["squared_relu_tanh_clamp_scale"]),
        "unemb_logits_in_fp32": bool(text.get("unemb_logits_in_fp32", True)),
        "gdp": {
            "n_qk_heads": int(text["gdp_n_qk_heads"]),
            "n_v_heads": int(text["gdp_n_v_heads"]),
            "qk_head_dim": int(text["gdp_qk_head_dim"]),
            "v_head_dim": int(text["gdp_v_head_dim"]),
            "conv_kernel_size": int(text["gdp_conv_kernel_size"]),
            "output_gate": "mamba2",
            "decay": {
                "activation": "softplus",
                "lower_bound": text.get("gdp_decay_lower_bound"),
            },
            "num_householder": int(text["gdp_num_householder"]),
        },
        "dsa": dsa_dict,
        "moe": {
            "num_experts": int(text["moe_num_experts"]),
            "num_experts_per_tok": int(text["moe_num_experts_per_tok"]),
            "num_expert_groups": int(text.get("moe_num_expert_groups", 1)),
            "num_expert_groups_per_tok": int(text.get("moe_num_expert_groups_per_tok", 1)),
            "routed_scale": float(text["moe_routed_scale"]),
            "expert_hidden_dim": int(text["moe_expert_hidden_dim"]),
            "num_shared_experts": int(text["moe_num_shared_experts"]),
            "expert_latent_dim": int(text["moe_expert_latent_dim"]),
            "expert_latent_rms_norm": bool(text.get("moe_expert_latent_rms_norm", True)),
            "shortcut_moe_pos1": bool(text.get("moe_shortcut_pos1", True)),
            "experts_fake_quant": None,
            "renorm_strategy": str(text.get("moe_renorm_strategy", "NORMALIZED_SIGMOID")),
            "use_load_balancing_bias": bool(text.get("moe_use_load_balancing_bias", True)),
            "router_bias_space": str(text.get("moe_router_bias_space", "score")),
            "route_every_n": int(text.get("moe_route_every_n", 1)),
            "first_k_dense_replace": int(text.get("moe_first_k_dense_replace", first_dense)),
        },
        "residual": {
            "wide_residual": {
                "num_residuals": int(text.get("wide_residual_num_streams", 3)),
                "wide_embedding": bool(text.get("wide_residual_wide_embedding", False)),
                "write_init_scale": float(text.get("wide_residual_write_init_scale", 1.0)),
                "retention": {
                    "init": float(text.get("wide_residual_retention_init", 0.0)),
                    "max_forget": float(text.get("wide_residual_max_forget", 0.1)),
                },
            }
        },
        "quantization": None,
        "vision_encoder": vision_dict,
        "mtp": mtp_dict,
    }


def _nvfp4_head_bytes(rows: int, columns: int) -> int:
    scale_rows = -(-rows // 128) * 128
    scale_cols = -(-(columns // 16) // 4) * 4
    return rows * (columns // 2) + scale_rows * scale_cols + 4


@dataclass(frozen=True)
class _ExpertLayerEstimate:
    """Bitrate and tier membership summary for one 2-matrix EXL3 routed expert layer."""

    num_experts: int
    latent_dim: int
    inter_dim: int
    uniform_bits: int | float | None
    resolved_tiers: tuple[int | float, ...] | None
    w1_tier_counts: tuple[int, ...]
    w2_tier_counts: tuple[int, ...]
    estimated_avg_bpw: float | None = None

    def rank_bytes(self, world_size: int) -> int:
        if self.inter_dim % (world_size * EXL3_HADAMARD_BLOCK_SIZE) != 0:
            raise ValueError(
                f"Mistral 5 EXL3 requires world_size dividing expert_hidden_dim/128 "
                f"(expert_hidden_dim={self.inter_dim}, got TP={world_size})"
            )
        local_inter = self.inter_dim // world_size
        e = self.num_experts
        h = self.latent_dim
        if self.estimated_avg_bpw is not None:
            code_bytes = int(round(2 * e * h * local_inter * self.estimated_avg_bpw / 8.0))
            scale_bytes = (
                e * h * 2
                + e * 2 * local_inter * 2
                + e * h * 2
                + 2 * e * 4
                + 4
            )
            return code_bytes + scale_bytes
        if self.uniform_bits is not None:
            half = _exl3_half_bits(self.uniform_bits, allowed=EXL3_EXPERT_BITS)
            code_bytes = 2 * e * ((h * local_inter * half) // 16)
            scale_bytes = (
                e * h * 2  # gate_suh
                + e * 2 * local_inter * 2  # intermediate_rotations
                + e * h * 2  # down_svh
                + 2 * e * 4  # w13_global_scale + w2_global_scale
                + 4  # dummy_scale
            )
            return code_bytes + scale_bytes

        assert self.resolved_tiers is not None
        n_tiers = len(self.resolved_tiers)
        code_bytes = 0
        global_scale_elems = 0
        for bit, c1, c2 in zip(
            self.resolved_tiers, self.w1_tier_counts, self.w2_tier_counts, strict=True
        ):
            half = _exl3_half_bits(bit, allowed=EXL3_EXPERT_BITS)
            eff_c1 = max(c1, 1)
            eff_c2 = max(c2, 1)
            code_bytes += (eff_c1 + eff_c2) * ((h * local_inter * half) // 16)
            global_scale_elems += eff_c1 + eff_c2
        scale_bytes = (
            n_tiers * e * 2 * local_inter * 2  # rotations.intermediate
            + n_tiers * e * h * 2  # rotations.gate_suh
            + n_tiers * e * h * 2  # rotations.down_svh
            + e * 2 * 4  # global_to_combined
            + n_tiers * e * 2 * 4  # descriptor_map
            + global_scale_elems * 4  # combined w13_global_scale + w2_global_scale
            + 4  # dummy_scale
        )
        return code_bytes + scale_bytes


@dataclass(frozen=True)
class Mistral5Exl3Bytes:
    """Exact per-rank resident text backbone + MTP byte estimator for Mistral 5 EXL3 checkpoints.

    Pixtral vision weights are intentionally excluded here because Ignition adds
    ``RankCosts.vision_bytes`` separately (and zeros it under ``--language-model-only``).
    """

    config: Mistral5Config
    backbone_experts: tuple[_ExpertLayerEstimate, ...]
    mtp_experts: _ExpertLayerEstimate | None
    mtp_validation_error: str | None = None

    def _sparse_mqa_bytes(self, world_size: int, *, has_indexer: bool, dsa: DSAConfig) -> int:
        cfg = self.config
        q_local = (cfg.n_heads // world_size) * cfg.head_dim
        kv_rep = cfg.n_kv_heads * cfg.head_dim
        total = mxfp8_packed_bytes(q_local + 2 * kv_rep, cfg.dim) + mxfp8_packed_bytes(cfg.dim, q_local)
        if has_indexer:
            total += (
                2 * cfg.dim * 2
                + 2 * dsa.head_dim * 2
                + mxfp8_packed_bytes(dsa.n_heads * dsa.head_dim, cfg.dim)
                + (dsa.head_dim + dsa.n_heads) * cfg.dim * 2
            )
        return total

    def _gdp_bytes(self, world_size: int, *, gdp_quantization: str | None) -> int:
        cfg = self.config
        gdp = cfg.gdp
        local_heads = gdp.n_v_heads // world_size
        q_local = gdp.q_dim // world_size
        k_local = gdp.k_dim // world_size
        v_local = gdp.v_dim // world_size
        o_local = gdp.output_dim // world_size
        beta_local = gdp.beta_dim // world_size
        qkv_gate_rows = q_local + k_local + v_local + o_local
        if gdp_quantization == "mxfp8":
            proj_bytes = mxfp8_packed_bytes(qkv_gate_rows, cfg.dim) + mxfp8_packed_bytes(cfg.dim, o_local)
        else:
            proj_bytes = qkv_gate_rows * cfg.dim * 2 + cfg.dim * o_local * 2
        other = (
            (local_heads + beta_local) * cfg.dim * 2
            + (q_local + k_local + v_local) * gdp.conv_kernel_size * 2
            + 2 * local_heads * 4
            + o_local * 2
        )
        return proj_bytes + other

    def _moe_non_expert_bytes(
        self,
        world_size: int,
        *,
        with_wide_residual: bool,
        with_shortcut: bool,
    ) -> int:
        cfg = self.config
        moe = cfg.moe
        n_res = cfg.wide_residual.num_residuals
        shared_inter = moe.shared_intermediate_dim // world_size
        total = (
            moe.num_experts * cfg.dim * 2  # gate
            + (moe.num_experts * 4 if moe.use_load_balancing_bias else 0)  # router_biases
            + moe.expert_latent_dim * cfg.dim * 2  # down_proj
            + (moe.expert_latent_dim * 2 if moe.expert_latent_rms_norm else 0)  # latent_norm
            + cfg.dim * moe.expert_latent_dim * 2  # up_proj
            + mxfp8_packed_bytes(shared_inter, cfg.dim)
            + mxfp8_packed_bytes(cfg.dim, shared_inter)
        )
        if with_shortcut:
            total += cfg.dim * 2
            if with_wide_residual:
                total += n_res * 4
        return total

    def backbone_rank_bytes(self, world_size: int, *, gdp_quantization: str | None = None) -> int:
        cfg = self.config
        n_res = cfg.wide_residual.num_residuals
        # Shared LUTs (direct + value FP16 256-entry tables = 1,024 bytes).
        total = (
            cfg.vocab_size * cfg.dim * 2  # embedding (replicated)
            + n_res * 4  # readout_logit
            + cfg.dim * 2  # norm
            + (cfg.vocab_size // world_size) * cfg.dim * 2  # lm_head (sharded)
            + 1024
        )
        moe_idx = 0
        for block in cfg.blocks:
            total += cfg.dim * 2 + 3 * n_res * 4  # attention_norm + attention_connection
            if block.is_gdp:
                total += self._gdp_bytes(world_size, gdp_quantization=gdp_quantization)
            else:
                total += self._sparse_mqa_bytes(
                    world_size, has_indexer=block.has_indexer, dsa=cfg.dsa
                )
            if block.has_ffn:
                total += cfg.dim * 2 + 3 * n_res * 4  # ffn_norm + ffn_connection
                if block.is_dense_ffn:
                    dense_inter = cfg.hidden_dim // world_size
                    total += mxfp8_packed_bytes(dense_inter, cfg.dim) + mxfp8_packed_bytes(
                        cfg.dim, dense_inter
                    )
                else:
                    total += self._moe_non_expert_bytes(
                        world_size,
                        with_wide_residual=True,
                        with_shortcut=block.has_shortcut_moe,
                    )
                    total += self.backbone_experts[moe_idx].rank_bytes(world_size)
                    moe_idx += 1
        return total

    def mtp_rank_bytes(
        self,
        world_size: int,
        *,
        include_mtp_indexer: bool = True,
        draft_head_quantization: str | None = None,
        draft_vocab_size: int | None = None,
    ) -> int:
        cfg = self.config
        if cfg.mtp is None:
            return 0
        if self.mtp_validation_error is not None:
            raise ValueError(self.mtp_validation_error)
        mtp = cfg.mtp
        mtp_dsa = mtp.dsa if mtp.dsa is not None else cfg.dsa
        total = cfg.dim * 2  # mtp.norm
        if mtp.norm_strategy == "megatron":
            total += 2 * cfg.dim * 2  # norm_e + norm_h
        total += mxfp8_packed_bytes(cfg.dim, (2 * cfg.dim) // world_size)  # mtp.fc
        total += cfg.dim * 2  # attention_norm
        total += self._sparse_mqa_bytes(world_size, has_indexer=include_mtp_indexer, dsa=mtp_dsa)
        total += cfg.dim * 2  # ffn_norm
        if mtp.is_moe:
            assert self.mtp_experts is not None
            total += self._moe_non_expert_bytes(
                world_size,
                with_wide_residual=False,
                with_shortcut=mtp.shortcut_moe,
            )
            total += self.mtp_experts.rank_bytes(world_size)
        else:
            dense_inter = cfg.hidden_dim // world_size
            total += mxfp8_packed_bytes(dense_inter, cfg.dim) + mxfp8_packed_bytes(
                cfg.dim, dense_inter
            )
        eff_vocab = cfg.vocab_size if draft_vocab_size is None else draft_vocab_size
        if draft_vocab_size is not None:
            if world_size != 1:
                raise ValueError("--draft-vocab-size requires world_size == 1")
            total += draft_vocab_size * 8
        if draft_head_quantization == "nvfp4":
            total += _nvfp4_head_bytes(eff_vocab // world_size, cfg.dim)
        elif draft_head_quantization == "mxfp8":
            total += mxfp8_packed_bytes(eff_vocab // world_size, cfg.dim)
        elif draft_head_quantization is None:
            if draft_vocab_size is not None:
                total += (eff_vocab // world_size) * cfg.dim * 2
        else:
            raise ValueError(f"unsupported draft_head_quantization: {draft_head_quantization!r}")
        return total

    def rank_weights_bytes(
        self,
        world_size: int,
        *,
        include_mtp: bool = True,
        include_mtp_indexer: bool = True,
        gdp_quantization: str | None = None,
        draft_head_quantization: str | None = None,
        draft_vocab_size: int | None = None,
    ) -> int:
        if world_size < 1:
            raise ValueError(f"world_size must be positive, got {world_size}")
        self.config.validate_shard(TensorParallelShard(0, world_size))
        total = self.backbone_rank_bytes(world_size, gdp_quantization=gdp_quantization)
        if include_mtp and self.config.mtp is not None:
            total += self.mtp_rank_bytes(
                world_size,
                include_mtp_indexer=include_mtp_indexer,
                draft_head_quantization=draft_head_quantization,
                draft_vocab_size=draft_vocab_size,
            )
        return total

    @property
    def draft_bytes(self) -> int:
        if self.config.mtp is None or self.mtp_validation_error is not None:
            return 0
        return self.mtp_rank_bytes(1)

    @property
    def device_bytes(self) -> int:
        return self.backbone_rank_bytes(1) + self.draft_bytes


def _read_manifest_headers(snapshot_path: Path) -> tuple[Mapping[str, Any], bool]:
    """Read local safetensors headers, returning ``(tensors, all_shards_local)``."""
    for index_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        index_path = snapshot_path / index_name
        if index_path.is_file():
            index = _parse_json(index_path.read_bytes(), index_name)
            _, shard_names = parse_safetensors_index(
                index,
                index_name,
                require_shards=True,
                require_positive_total_size=False,
                require_tensor_names=True,
                shard_label="indexed shard",
            )
            weight_map = index["weight_map"]
            tensors: dict[str, Any] = {}
            all_local = True
            for shard in shard_names:
                shard_path = snapshot_path / shard
                if not shard_path.is_file():
                    all_local = False
                    continue
                _, entries = _read_header(shard_path, shard)
                tensors.update(
                    {name: entry for name, entry in entries.items() if weight_map.get(name) == shard}
                )
            return tensors, all_local
    for single_name in ("consolidated.safetensors", "model.safetensors"):
        single_path = snapshot_path / single_name
        if single_path.is_file():
            _, tensors = _read_header(single_path, single_name)
            return tensors, True
    return {}, False


def _summarize_expert_layer_from_headers(
    tensors: Mapping[str, Any],
    layer_prefix: str,
    *,
    num_experts: int,
    latent_dim: int,
    inter_dim: int,
) -> _ExpertLayerEstimate:
    latent_tiles = latent_dim // 16
    inter_tiles = inter_dim // 16
    w1_bits: list[int | float] = []
    w2_bits: list[int | float] = []
    for e in range(num_experts):
        for proj, dst_list, exp_k, exp_n in (
            ("w1", w1_bits, latent_tiles, inter_tiles),
            ("w2", w2_bits, inter_tiles, latent_tiles),
        ):
            t_key = f"{layer_prefix}.experts.{e}.{proj}.trellis"
            meta = tensors.get(t_key)
            if meta is None:
                raise CheckpointError(f"missing EXL3 expert tensor {t_key}")
            if meta.dtype != "I16" or len(meta.shape) != 3:
                raise CheckpointError(
                    f"{t_key}: expected 3D I16 trellis, got {meta.dtype} {meta.shape}"
                )
            if meta.shape[0] != exp_k or meta.shape[1] != exp_n:
                raise CheckpointError(
                    f"{t_key}: expected tile grid {(exp_k, exp_n)}, got {meta.shape[:2]}"
                )
            try:
                bit = _exl3_bits_from_tile_i16(
                    int(meta.shape[2]), allowed=EXL3_EXPERT_BITS, name=t_key
                )
            except ValueError as exc:
                raise CheckpointError(str(exc)) from exc
            dst_list.append(bit)

    unique = tuple(sorted(set(w1_bits) | set(w2_bits)))
    if len(unique) == 1:
        only = unique[0]
        return _ExpertLayerEstimate(
            num_experts=num_experts,
            latent_dim=latent_dim,
            inter_dim=inter_dim,
            uniform_bits=only,
            resolved_tiers=None,
            w1_tier_counts=(num_experts,),
            w2_tier_counts=(num_experts,),
        )
    if len(unique) > 4:
        raise CheckpointError(
            f"{layer_prefix}: mixed-width EXL3 routed experts support at most 4 distinct bitrates per layer, "
            f"got {len(unique)} ({unique})"
        )
    from b12x.moe.fused_moe.trellis import resolve_mixed_trellis_tiers

    resolved = resolve_mixed_trellis_tiers("mul1", unique)
    w1_counts = tuple(sum(1 for b in w1_bits if b == tier) for tier in resolved)
    w2_counts = tuple(sum(1 for b in w2_bits if b == tier) for tier in resolved)
    return _ExpertLayerEstimate(
        num_experts=num_experts,
        latent_dim=latent_dim,
        inter_dim=inter_dim,
        uniform_bits=None,
        resolved_tiers=resolved,
        w1_tier_counts=w1_counts,
        w2_tier_counts=w2_counts,
    )


def estimate_mistral5_exl3_bytes(
    snapshot: str | Path,
    raw: Mapping[str, Any] | None = None,
) -> Mistral5Exl3Bytes:
    """Inspect an EXL3 NemoChonk snapshot's headers and return exact per-rank byte accounting."""
    snapshot_path = Path(snapshot).expanduser().absolute()
    if raw is None:
        raw = json.loads((snapshot_path / "config.json").read_text(encoding="utf-8"))
    quant = raw.get("quantization_config")
    validate_mistral5_exl3_quantization(quant)
    assert isinstance(quant, Mapping)
    config = Mistral5Config.from_dict(raw)
    tensors, all_shards_local = _read_manifest_headers(snapshot_path)
    moe = config.moe

    avg_bpw: float | None = None
    for rate_field in ("avg_bits", "bpw", "bits"):
        if quant.get(rate_field) is not None:
            avg_bpw = _validate_finite_bpw(quant[rate_field], field_name=rate_field)
            break
    if avg_bpw is None and not all_shards_local:
        raise CheckpointError(
            "Mistral 5 EXL3 metadata-only estimation requires quantization_config "
            "to specify avg_bits, bpw, or bits when safetensors shards are not local"
        )
    fallback_layer = _ExpertLayerEstimate(
        num_experts=moe.num_experts,
        latent_dim=moe.expert_latent_dim,
        inter_dim=moe.expert_hidden_dim,
        uniform_bits=None,
        resolved_tiers=None,
        w1_tier_counts=(),
        w2_tier_counts=(),
        estimated_avg_bpw=3.0 if avg_bpw is None else avg_bpw,
    )

    backbone_experts: list[_ExpertLayerEstimate] = []
    for block in config.blocks:
        if block.is_moe:
            prefix = f"model.language_model.layers.{block.block_idx}.ffn"
            if not all_shards_local and f"{prefix}.experts.0.w1.trellis" not in tensors:
                backbone_experts.append(fallback_layer)
            else:
                try:
                    backbone_experts.append(
                        _summarize_expert_layer_from_headers(
                            tensors,
                            prefix,
                            num_experts=moe.num_experts,
                            latent_dim=moe.expert_latent_dim,
                            inter_dim=moe.expert_hidden_dim,
                        )
                    )
                except CheckpointError:
                    if all_shards_local:
                        raise
                    backbone_experts.append(fallback_layer)

    mtp_experts: _ExpertLayerEstimate | None = None
    mtp_error: str | None = None
    if config.mtp is not None and config.mtp.is_moe:
        if not all_shards_local and "mtp.layers.0.ffn.experts.0.w1.trellis" not in tensors:
            raw_mtp_bits = quant.get("mtp_bits")
            if raw_mtp_bits is not None:
                norm_mtp = _normalize_exl3_bits(raw_mtp_bits, allowed=EXL3_EXPERT_BITS)
                mtp_experts = _ExpertLayerEstimate(
                    num_experts=moe.num_experts,
                    latent_dim=moe.expert_latent_dim,
                    inter_dim=moe.expert_hidden_dim,
                    uniform_bits=norm_mtp,
                    resolved_tiers=None,
                    w1_tier_counts=(moe.num_experts,),
                    w2_tier_counts=(moe.num_experts,),
                )
            else:
                mtp_experts = fallback_layer
        else:
            try:
                mtp_experts = _summarize_expert_layer_from_headers(
                    tensors,
                    "mtp.layers.0.ffn",
                    num_experts=moe.num_experts,
                    latent_dim=moe.expert_latent_dim,
                    inter_dim=moe.expert_hidden_dim,
                )
            except (CheckpointError, ValueError) as exc:
                if not all_shards_local:
                    mtp_experts = fallback_layer
                else:
                    mtp_error = str(exc)

    return Mistral5Exl3Bytes(
        config=config,
        backbone_experts=tuple(backbone_experts),
        mtp_experts=mtp_experts,
        mtp_validation_error=mtp_error,
    )


def _check_tensor(
    tensors: Mapping[str, Any],
    consumed: set[str],
    name: str,
    *,
    expected_shape: tuple[int, ...],
    allowed_dtypes: tuple[str, ...],
) -> None:
    meta = tensors.get(name)
    if meta is None:
        raise CheckpointError(f"missing required checkpoint tensor {name}")
    if meta.dtype not in allowed_dtypes or tuple(meta.shape) != expected_shape:
        raise CheckpointError(
            f"{name}: expected dtype in {allowed_dtypes} with shape {expected_shape}, "
            f"got {meta.dtype} {tuple(meta.shape)}"
        )
    consumed.add(name)


def _check_linear_or_exl3(
    tensors: Mapping[str, Any],
    consumed: set[str],
    prefix: str,
    *,
    out_dim: int,
    in_dim: int,
    allowed_bits: tuple[int | float, ...] = EXL3_DENSE_BITS,
    allow_float: bool = True,
) -> bool:
    """Validate either a float ``.weight`` or an EXL3 ``{trellis,suh,svh,mul1}`` projection."""
    weight_key = f"{prefix}.weight"
    exl3_keys = tuple(f"{prefix}.{s}" for s in ("trellis", "suh", "svh", "mul1"))
    has_weight = weight_key in tensors
    present_exl3 = [k for k in exl3_keys if k in tensors]
    if has_weight and present_exl3:
        raise CheckpointError(
            f"{prefix}: conflicting dense {weight_key} and EXL3 tensor(s) {present_exl3}"
        )
    if has_weight:
        if not allow_float:
            raise CheckpointError(f"{prefix}: expected EXL3 tensors, found dense {weight_key}")
        _check_tensor(
            tensors,
            consumed,
            weight_key,
            expected_shape=(out_dim, in_dim),
            allowed_dtypes=("BF16", "F16", "F32"),
        )
        return False
    if len(present_exl3) != 4:
        missing = [k for k in exl3_keys if k not in tensors]
        raise CheckpointError(f"{prefix}: missing weight/EXL3 tensor(s): {missing}")
    if out_dim % EXL3_HADAMARD_BLOCK_SIZE != 0 or in_dim % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise CheckpointError(
            f"{prefix}: EXL3 projection dimensions {(out_dim, in_dim)} are not 128-aligned"
        )
    t_meta = tensors[f"{prefix}.trellis"]
    if t_meta.dtype != "I16" or len(t_meta.shape) != 3:
        raise CheckpointError(
            f"{prefix}.trellis: expected 3D I16, got {t_meta.dtype} {tuple(t_meta.shape)}"
        )
    if t_meta.shape[0] != in_dim // 16 or t_meta.shape[1] != out_dim // 16:
        raise CheckpointError(
            f"{prefix}.trellis: expected tile shape {(in_dim // 16, out_dim // 16)}, got {tuple(t_meta.shape[:2])}"
        )
    try:
        _exl3_bits_from_tile_i16(int(t_meta.shape[2]), allowed=allowed_bits, name=f"{prefix}.trellis")
    except ValueError as exc:
        raise CheckpointError(str(exc)) from exc
    consumed.add(f"{prefix}.trellis")
    _check_tensor(tensors, consumed, f"{prefix}.suh", expected_shape=(in_dim,), allowed_dtypes=("F16",))
    _check_tensor(tensors, consumed, f"{prefix}.svh", expected_shape=(out_dim,), allowed_dtypes=("F16",))
    m_meta = tensors[f"{prefix}.mul1"]
    if m_meta.dtype not in ("I32", "U32", "I64") or math.prod(m_meta.shape or (1,)) != 1:
        raise CheckpointError(
            f"{prefix}.mul1: expected scalar integer sentinel, got {m_meta.dtype} {tuple(m_meta.shape)}"
        )
    consumed.add(f"{prefix}.mul1")
    return True


def _validate_hf_sparse_mqa(
    cfg: Mistral5Config,
    tensors: Mapping[str, Any],
    consumed: set[str],
    mixer_prefix: str,
    *,
    has_indexer: bool,
    dsa: DSAConfig,
) -> None:
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    _check_linear_or_exl3(tensors, consumed, f"{mixer_prefix}.q_proj", out_dim=q_dim, in_dim=cfg.dim)
    _check_linear_or_exl3(tensors, consumed, f"{mixer_prefix}.k_proj", out_dim=kv_dim, in_dim=cfg.dim)
    _check_linear_or_exl3(tensors, consumed, f"{mixer_prefix}.v_proj", out_dim=kv_dim, in_dim=cfg.dim)
    _check_linear_or_exl3(tensors, consumed, f"{mixer_prefix}.o_proj", out_dim=cfg.dim, in_dim=q_dim)
    if has_indexer:
        for norm_name, width in (("indexer_q_input_norm", cfg.dim), ("indexer_k_norm", dsa.head_dim)):
            _check_tensor(
                tensors,
                consumed,
                f"{mixer_prefix}.{norm_name}.weight",
                expected_shape=(width,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
            _check_tensor(
                tensors,
                consumed,
                f"{mixer_prefix}.{norm_name}.bias",
                expected_shape=(width,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
        _check_linear_or_exl3(
            tensors,
            consumed,
            f"{mixer_prefix}.indexer_wq_b",
            out_dim=dsa.n_heads * dsa.head_dim,
            in_dim=cfg.dim,
        )
        _check_tensor(
            tensors,
            consumed,
            f"{mixer_prefix}.indexer_wk.weight",
            expected_shape=(dsa.head_dim, cfg.dim),
            allowed_dtypes=("BF16", "F16", "F32"),
        )
        _check_tensor(
            tensors,
            consumed,
            f"{mixer_prefix}.indexer_weights_proj.weight",
            expected_shape=(dsa.n_heads, cfg.dim),
            allowed_dtypes=("BF16", "F16", "F32"),
        )


def _validate_hf_moe(
    cfg: Mistral5Config,
    tensors: Mapping[str, Any],
    consumed: set[str],
    ffn_prefix: str,
    *,
    with_wide_residual: bool,
    with_shortcut: bool,
) -> None:
    moe = cfg.moe
    n_res = cfg.wide_residual.num_residuals
    if with_shortcut:
        _check_tensor(
            tensors,
            consumed,
            f"{ffn_prefix}.shortcut_moe_pre_norm.weight",
            expected_shape=(cfg.dim,),
            allowed_dtypes=("BF16", "F16", "F32"),
        )
        if with_wide_residual:
            _check_tensor(
                tensors,
                consumed,
                f"{ffn_prefix}.shortcut_moe_reader.read_logit",
                expected_shape=(n_res,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
    _check_tensor(
        tensors,
        consumed,
        f"{ffn_prefix}.gate.weight",
        expected_shape=(moe.num_experts, cfg.dim),
        allowed_dtypes=("BF16", "F16", "F32"),
    )
    if moe.use_load_balancing_bias:
        _check_tensor(
            tensors,
            consumed,
            f"{ffn_prefix}.router_biases",
            expected_shape=(moe.num_experts,),
            allowed_dtypes=("F32", "BF16", "F16"),
        )
    _check_linear_or_exl3(
        tensors,
        consumed,
        f"{ffn_prefix}.routed_expert_down_proj",
        out_dim=moe.expert_latent_dim,
        in_dim=cfg.dim,
    )
    if moe.expert_latent_rms_norm:
        _check_tensor(
            tensors,
            consumed,
            f"{ffn_prefix}.routed_expert_norm.weight",
            expected_shape=(moe.expert_latent_dim,),
            allowed_dtypes=("BF16", "F16", "F32"),
        )
    _check_linear_or_exl3(
        tensors,
        consumed,
        f"{ffn_prefix}.routed_expert_up_proj",
        out_dim=cfg.dim,
        in_dim=moe.expert_latent_dim,
    )
    _check_linear_or_exl3(
        tensors,
        consumed,
        f"{ffn_prefix}.shared_w1",
        out_dim=moe.shared_intermediate_dim,
        in_dim=cfg.dim,
    )
    _check_linear_or_exl3(
        tensors,
        consumed,
        f"{ffn_prefix}.shared_w2",
        out_dim=cfg.dim,
        in_dim=moe.shared_intermediate_dim,
    )
    for e in range(moe.num_experts):
        _check_linear_or_exl3(
            tensors,
            consumed,
            f"{ffn_prefix}.experts.{e}.w1",
            out_dim=moe.expert_hidden_dim,
            in_dim=moe.expert_latent_dim,
            allowed_bits=EXL3_EXPERT_BITS,
            allow_float=False,
        )
        _check_linear_or_exl3(
            tensors,
            consumed,
            f"{ffn_prefix}.experts.{e}.w2",
            out_dim=moe.expert_latent_dim,
            in_dim=moe.expert_hidden_dim,
            allowed_bits=EXL3_EXPERT_BITS,
            allow_float=False,
        )
    _summarize_expert_layer_from_headers(
        tensors,
        ffn_prefix,
        num_experts=moe.num_experts,
        latent_dim=moe.expert_latent_dim,
        inter_dim=moe.expert_hidden_dim,
    )


def validate_hf_checkpoint_inventory(
    manifest: Mistral5Checkpoint,
    *,
    include_mtp: bool = True,
    include_vision: bool = True,
) -> dict[str, int]:
    """Verify every Hugging Face / EXL3 NemoChonk checkpoint tensor fail-closed."""
    cfg = manifest.config
    n_res = cfg.wide_residual.num_residuals
    gdp = cfg.gdp

    filtered: dict[str, Any] = {}
    for name, meta in manifest.tensors.items():
        if not include_mtp and name.startswith(("mtp.", "mtp_")):
            continue
        if not include_vision and name.startswith(HF_VISION_PREFIXES):
            continue
        filtered[name] = meta

    consumed: set[str] = set()
    _check_tensor(
        filtered,
        consumed,
        "model.language_model.embed_tokens.weight",
        expected_shape=(cfg.vocab_size, cfg.dim),
        allowed_dtypes=("BF16", "F16", "F32"),
    )
    _check_tensor(
        filtered,
        consumed,
        "model.language_model.norm.weight",
        expected_shape=(cfg.dim,),
        allowed_dtypes=("BF16", "F16", "F32"),
    )
    _check_tensor(
        filtered,
        consumed,
        "model.language_model.wide_residual_readout.read_logit",
        expected_shape=(n_res,),
        allowed_dtypes=("BF16", "F16", "F32"),
    )
    _check_linear_or_exl3(
        filtered, consumed, "lm_head", out_dim=cfg.vocab_size, in_dim=cfg.dim
    )

    for block in cfg.blocks:
        bp = f"model.language_model.layers.{block.block_idx}"
        _check_tensor(
            filtered,
            consumed,
            f"{bp}.attention_norm.weight",
            expected_shape=(cfg.dim,),
            allowed_dtypes=("BF16", "F16", "F32"),
        )
        for logit_key in (
            "reader.read_logit",
            "writer.write_logit",
            "writer.retention_logit",
        ):
            _check_tensor(
                filtered,
                consumed,
                f"{bp}.attention_connection.{logit_key}",
                expected_shape=(n_res,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
        mp = f"{bp}.mixer"
        if block.is_gdp:
            _check_linear_or_exl3(filtered, consumed, f"{mp}.q_proj", out_dim=gdp.q_dim, in_dim=cfg.dim)
            _check_linear_or_exl3(filtered, consumed, f"{mp}.k_proj", out_dim=gdp.k_dim, in_dim=cfg.dim)
            _check_linear_or_exl3(filtered, consumed, f"{mp}.v_proj", out_dim=gdp.v_dim, in_dim=cfg.dim)
            _check_linear_or_exl3(
                filtered, consumed, f"{mp}.o_gate_proj", out_dim=gdp.output_dim, in_dim=cfg.dim
            )
            _check_linear_or_exl3(
                filtered, consumed, f"{mp}.o_proj", out_dim=cfg.dim, in_dim=gdp.output_dim
            )
            _check_tensor(
                filtered,
                consumed,
                f"{mp}.decay_proj.weight",
                expected_shape=(gdp.decay_dim, cfg.dim),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
            _check_tensor(
                filtered,
                consumed,
                f"{mp}.beta_proj.weight",
                expected_shape=(gdp.beta_dim, cfg.dim),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
            conv_key = f"{mp}.conv1d.weight"
            conv_meta = filtered.get(conv_key)
            if conv_meta is None:
                raise CheckpointError(f"missing required checkpoint tensor {conv_key}")
            if conv_meta.dtype not in ("BF16", "F16", "F32") or tuple(conv_meta.shape) not in (
                (gdp.conv_dim, 1, gdp.conv_kernel_size),
                (gdp.conv_dim, gdp.conv_kernel_size),
            ):
                raise CheckpointError(
                    f"{conv_key}: expected shape {(gdp.conv_dim, 1, gdp.conv_kernel_size)}, "
                    f"got {conv_meta.dtype} {tuple(conv_meta.shape)}"
                )
            consumed.add(conv_key)
            for vec_key in ("A_log", "dt_bias"):
                _check_tensor(
                    filtered,
                    consumed,
                    f"{mp}.{vec_key}",
                    expected_shape=(gdp.n_v_heads,),
                    allowed_dtypes=("BF16", "F16", "F32"),
                )
            _check_tensor(
                filtered,
                consumed,
                f"{mp}.o_norm.weight",
                expected_shape=(gdp.output_dim,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
        else:
            _validate_hf_sparse_mqa(
                cfg, filtered, consumed, mp, has_indexer=block.has_indexer, dsa=cfg.dsa
            )

        if block.has_ffn:
            _check_tensor(
                filtered,
                consumed,
                f"{bp}.ffn_norm.weight",
                expected_shape=(cfg.dim,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
            for logit_key in (
                "reader.read_logit",
                "writer.write_logit",
                "writer.retention_logit",
            ):
                _check_tensor(
                    filtered,
                    consumed,
                    f"{bp}.ffn_connection.{logit_key}",
                    expected_shape=(n_res,),
                    allowed_dtypes=("BF16", "F16", "F32"),
                )
            if block.is_dense_ffn:
                _check_linear_or_exl3(
                    filtered, consumed, f"{bp}.ffn.w1", out_dim=cfg.hidden_dim, in_dim=cfg.dim
                )
                _check_linear_or_exl3(
                    filtered, consumed, f"{bp}.ffn.w2", out_dim=cfg.dim, in_dim=cfg.hidden_dim
                )
            else:
                _validate_hf_moe(
                    cfg,
                    filtered,
                    consumed,
                    f"{bp}.ffn",
                    with_wide_residual=True,
                    with_shortcut=block.has_shortcut_moe,
                )

    backbone_count = len(consumed)
    mtp_count = 0
    if include_mtp and cfg.mtp is not None:
        before_mtp = len(consumed)
        mtp = cfg.mtp
        _check_tensor(
            filtered,
            consumed,
            "mtp.norm.weight",
            expected_shape=(cfg.dim,),
            allowed_dtypes=("BF16", "F16", "F32"),
        )
        if mtp.norm_strategy == "megatron":
            _check_tensor(
                filtered,
                consumed,
                "mtp.pre_fc_norm_embedding.weight",
                expected_shape=(cfg.dim,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
            _check_tensor(
                filtered,
                consumed,
                "mtp.pre_fc_norm_hidden.weight",
                expected_shape=(cfg.dim,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
        _check_linear_or_exl3(filtered, consumed, "mtp.fc", out_dim=cfg.dim, in_dim=2 * cfg.dim)
        mtp_dsa = mtp.dsa if mtp.dsa is not None else cfg.dsa
        for layer_idx in range(mtp.n_layers):
            lp = f"mtp.layers.{layer_idx}"
            _check_tensor(
                filtered,
                consumed,
                f"{lp}.attention_norm.weight",
                expected_shape=(cfg.dim,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
            _validate_hf_sparse_mqa(cfg, filtered, consumed, f"{lp}.mixer", has_indexer=True, dsa=mtp_dsa)
            _check_tensor(
                filtered,
                consumed,
                f"{lp}.ffn_norm.weight",
                expected_shape=(cfg.dim,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
            if mtp.is_moe:
                _validate_hf_moe(
                    cfg,
                    filtered,
                    consumed,
                    f"{lp}.ffn",
                    with_wide_residual=False,
                    with_shortcut=mtp.shortcut_moe,
                )
            else:
                _check_linear_or_exl3(
                    filtered, consumed, f"{lp}.ffn.w1", out_dim=cfg.hidden_dim, in_dim=cfg.dim
                )
                _check_linear_or_exl3(
                    filtered, consumed, f"{lp}.ffn.w2", out_dim=cfg.dim, in_dim=cfg.hidden_dim
                )
        mtp_count = len(consumed) - before_mtp

    vision_count = 0
    if include_vision and cfg.vision is not None:
        before_vis = len(consumed)
        v = cfg.vision
        merge_in = v.hidden_size * (v.spatial_merge_size**2)
        _check_tensor(
            filtered,
            consumed,
            "model.vision_tower.ln_pre.weight",
            expected_shape=(v.hidden_size,),
            allowed_dtypes=("BF16", "F16", "F32"),
        )
        _check_tensor(
            filtered,
            consumed,
            "model.vision_tower.patch_conv.weight",
            expected_shape=(v.hidden_size, v.num_channels, v.patch_size, v.patch_size),
            allowed_dtypes=("BF16", "F16", "F32"),
        )
        if v.add_pre_mm_projector_layer_norm:
            _check_tensor(
                filtered,
                consumed,
                "model.multi_modal_projector.pre_mm_projector_norm.weight",
                expected_shape=(v.hidden_size,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
        _check_linear_or_exl3(
            filtered,
            consumed,
            "model.multi_modal_projector.patch_merger",
            out_dim=v.hidden_size,
            in_dim=merge_in,
        )
        _check_linear_or_exl3(
            filtered,
            consumed,
            "model.multi_modal_projector.w_in",
            out_dim=cfg.dim,
            in_dim=v.hidden_size,
        )
        _check_linear_or_exl3(
            filtered,
            consumed,
            "model.multi_modal_projector.w_out",
            out_dim=cfg.dim,
            in_dim=cfg.dim,
        )
        for idx in range(v.num_hidden_layers):
            lp = f"model.vision_tower.layers.{idx}"
            _check_tensor(
                filtered,
                consumed,
                f"{lp}.attention_norm.weight",
                expected_shape=(v.hidden_size,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _check_linear_or_exl3(
                    filtered,
                    consumed,
                    f"{lp}.attention.{proj}",
                    out_dim=v.hidden_size,
                    in_dim=v.hidden_size,
                )
            _check_tensor(
                filtered,
                consumed,
                f"{lp}.ffn_norm.weight",
                expected_shape=(v.hidden_size,),
                allowed_dtypes=("BF16", "F16", "F32"),
            )
            _check_linear_or_exl3(
                filtered,
                consumed,
                f"{lp}.feed_forward.w1",
                out_dim=v.intermediate_size,
                in_dim=v.hidden_size,
            )
            _check_linear_or_exl3(
                filtered,
                consumed,
                f"{lp}.feed_forward.w2",
                out_dim=v.hidden_size,
                in_dim=v.intermediate_size,
            )
            _check_linear_or_exl3(
                filtered,
                consumed,
                f"{lp}.feed_forward.w3",
                out_dim=v.intermediate_size,
                in_dim=v.hidden_size,
            )
        vision_count = len(consumed) - before_vis

    extra = sorted(filtered.keys() - consumed)
    if extra:
        raise CheckpointError(
            f"Mistral 5 HF/EXL3 checkpoint has {len(extra)} unexpected tensor(s): {extra[:5]}"
        )
    return {
        "total": len(consumed),
        "backbone": backbone_count,
        "mtp": mtp_count,
        "vision": vision_count,
    }


def _loader_manifest_names(loader) -> Mapping[str, Any]:
    manifest = getattr(loader, "manifest", None)
    tensors = None if manifest is None else getattr(manifest, "tensors", None)
    return tensors if tensors is not None else loader._sources


def _inspect_exl3_linear_sources(loader, prefix: str, *, expected_shape: tuple[int, int] | None = None):
    names = _loader_manifest_names(loader)
    exl3_keys = tuple(f"{prefix}.{s}" for s in ("trellis", "suh", "svh", "mul1"))
    if f"{prefix}.weight" in names and any(k in names for k in exl3_keys):
        raise ValueError(f"{prefix}: conflicting dense {prefix}.weight and EXL3 companion tensors")
    missing = [k for k in exl3_keys if k not in loader._sources]
    if missing:
        raise ValueError(f"{prefix}: missing EXL3 tensor(s): {', '.join(missing)}")
    trellis_src, suh_src, svh_src, mul1_src = (loader._sources[k] for k in exl3_keys)
    if trellis_src.dtype != torch.int16 or len(trellis_src.shape) != 3:
        raise ValueError(
            f"{prefix}.trellis: expected 3D int16, got {trellis_src.dtype} {tuple(trellis_src.shape)}"
        )
    k_tiles, n_tiles, tile_i16 = trellis_src.shape
    _exl3_bits_from_tile_i16(int(tile_i16), allowed=EXL3_DENSE_BITS, name=f"{prefix}.trellis")
    k_dim, n_dim = k_tiles * 16, n_tiles * 16
    if expected_shape is not None and (n_dim, k_dim) != expected_shape:
        raise ValueError(f"{prefix}: expected global EXL3 shape {expected_shape}, got {(n_dim, k_dim)}")
    if k_dim % EXL3_HADAMARD_BLOCK_SIZE != 0 or n_dim % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(f"{prefix}: EXL3 MUL1 requires K and N divisible by 128, got K={k_dim}, N={n_dim}")
    if suh_src.dtype != torch.float16 or tuple(suh_src.shape) != (k_dim,):
        raise ValueError(f"{prefix}.suh: expected fp16[{k_dim}], got {suh_src.dtype} {tuple(suh_src.shape)}")
    if svh_src.dtype != torch.float16 or tuple(svh_src.shape) != (n_dim,):
        raise ValueError(f"{prefix}.svh: expected fp16[{n_dim}], got {svh_src.dtype} {tuple(svh_src.shape)}")
    if mul1_src.dtype not in (torch.int32, torch.uint32, torch.int64):
        raise ValueError(f"{prefix}.mul1: expected integer scalar, got {mul1_src.dtype}")
    return trellis_src, suh_src, svh_src, mul1_src, n_dim, k_dim, int(tile_i16)


def _validate_source_mul1(loader, mul1_src, *, prefix: str) -> None:
    buf = torch.empty(mul1_src.shape, dtype=mul1_src.dtype, device=loader.device)
    loader._copy(buf, mul1_src, numeric=False)
    loader._session.flush()
    validate_mul1_sentinel(buf, name=f"{prefix}.mul1")


@torch.no_grad()
def dequantize_mul1_source_slice(
    loader,
    prefix: str,
    *,
    rows: tuple[int, int] | None = None,
    columns: tuple[int, int] | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    temporary: bool = False,
    chunk_n: int = _DEFAULT_CHUNK_N,
    expected_shape: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Dequantize a ``(rows, columns)`` slice of an EXL3 MUL1 linear layer into dense GPU storage."""
    loader._require_open()
    trellis_src, suh_src, svh_src, mul1_src, n_dim, k_dim, tile_i16 = _inspect_exl3_linear_sources(
        loader, prefix, expected_shape=expected_shape
    )
    _validate_source_mul1(loader, mul1_src, prefix=prefix)
    r0, r1 = _aligned_range(rows, n_dim, 1)
    c0, c1 = _aligned_range(columns, k_dim, 1)
    alloc_zeros = torch.zeros if temporary else persistent_zeros
    out = alloc_zeros((r1 - r0, c1 - c0), dtype=out_dtype, device=loader.device)
    nr, nc = r1 - r0, c1 - c0
    if nr == 0 or nc == 0:
        return out

    kb0 = (c0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    kb1 = ((c0 + nc + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    kt0, kt1 = kb0 // 16, kb1 // 16
    nb0 = (r0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    nb1 = ((r0 + nr + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE

    suh_blk = torch.empty((kb1 - kb0,), dtype=torch.float16, device=loader.device)
    loader._copy(suh_blk, suh_src[kb0:kb1], numeric=False)
    loader._session.flush()

    cache = getattr(loader, "_exl3_cache", None)
    lut = mul1_codebook_lut(loader.device, cache=cache)
    h128 = hadamard_128_matrix(loader.device, cache=cache)
    col_off = c0 - kb0

    for cn0 in range(nb0, nb1, chunk_n):
        cn1 = min(cn0 + chunk_n, nb1)
        nt0, nt1 = cn0 // 16, cn1 // 16
        trellis_chunk = torch.empty((kt1 - kt0, nt1 - nt0, tile_i16), dtype=torch.int16, device=loader.device)
        svh_chunk = torch.empty((cn1 - cn0,), dtype=torch.float16, device=loader.device)
        loader._copy(trellis_chunk, trellis_src[kt0:kt1, nt0:nt1, :], numeric=False)
        loader._copy(svh_chunk, svh_src[cn0:cn1], numeric=False)
        loader._session.flush()

        q_kn = dequantize_mul1_tiles(trellis_chunk, lut=lut, cache=cache)
        del trellis_chunk
        w_nk = _apply_h128_and_scales(q_kn, suh_blk, svh_chunk, h128)
        del q_kn, svh_chunk

        ov0 = max(cn0, r0)
        ov1 = min(cn1, r0 + nr)
        if ov1 > ov0:
            out[ov0 - r0 : ov1 - r0, :nc].copy_(
                w_nk[ov0 - cn0 : ov1 - cn0, col_off : col_off + nc].to(out_dtype)
            )
        del w_nk

    del suh_blk
    if not temporary:
        record_numeric_tensor(out)
    return out



def _pack_mxfp8_blocks(
    values: torch.Tensor,
    scales_u8: torch.Tensor,
    *,
    temporary: bool = False,
) -> MXFP8LinearWeight:
    from b12x.gemm.blockscaled import pack_weight

    alloc = None if temporary else persistent_empty
    if alloc is not None:
        qweight = alloc(tuple(values.shape), dtype=torch.float8_e4m3fn, device=values.device)
        qweight.copy_(values)
        e8m0 = alloc(tuple(scales_u8.shape), dtype=torch.uint8, device=values.device)
        e8m0.copy_(scales_u8)
    else:
        qweight = values.contiguous()
        e8m0 = scales_u8.contiguous()
    packed = pack_weight(
        qweight,
        e8m0,
        recipe="mxfp8",
        allocate=alloc,
        retain_scale_rows=True,
    )
    if not temporary:
        for plane in (packed.weight.values, packed.weight.scale_rows, packed.weight.scale_mma):
            if plane is not None:
                record_numeric_tensor(plane)
    return packed


@torch.no_grad()
def _load_float_or_exl3_slice_bf16(
    loader,
    prefix: str,
    *,
    rows: tuple[int, int] | None = None,
    columns: tuple[int, int] | None = None,
    temporary: bool = False,
    expected_shape: tuple[int, int] | None = None,
) -> torch.Tensor:
    names = _loader_manifest_names(loader)
    weight_key = f"{prefix}.weight"
    has_exl3 = any(f"{prefix}.{s}" in names for s in ("trellis", "suh", "svh", "mul1"))
    if weight_key in loader._sources:
        if has_exl3:
            raise ValueError(f"{prefix}: conflicting dense {weight_key} and EXL3 companion tensors")
        src = loader._sources[weight_key]
        if len(src.shape) != 2 or src.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(
                f"{weight_key}: expected 2D float16/bfloat16/float32 weight, got {src.dtype} {tuple(src.shape)}"
            )
        n_dim, k_dim = int(src.shape[0]), int(src.shape[1])
        if expected_shape is not None and (n_dim, k_dim) != expected_shape:
            raise ValueError(f"{weight_key}: expected shape {expected_shape}, got {(n_dim, k_dim)}")
        r0, r1 = _aligned_range(rows, n_dim, 1)
        c0, c1 = _aligned_range(columns, k_dim, 1)
        if src.dtype == torch.bfloat16:
            alloc = torch.empty if temporary else persistent_empty
            out = alloc((r1 - r0, c1 - c0), dtype=torch.bfloat16, device=loader.device)
            loader._copy(out, src[r0:r1, c0:c1], numeric=not temporary)
            loader._session.flush()
            return out
        raw = torch.empty((r1 - r0, c1 - c0), dtype=src.dtype, device=loader.device)
        loader._copy(raw, src[r0:r1, c0:c1], numeric=False)
        loader._session.flush()
        bf16 = raw.to(torch.bfloat16).contiguous()
        del raw
        if temporary:
            return bf16
        out = persistent_copy(bf16)
        record_numeric_tensor(out)
        return out
    return dequantize_mul1_source_slice(
        loader,
        prefix,
        rows=rows,
        columns=columns,
        out_dtype=torch.bfloat16,
        temporary=temporary,
        expected_shape=expected_shape,
    )


@torch.no_grad()
def _load_float_or_exl3_mxfp8_blocks(
    loader,
    prefix: str,
    *,
    rows: tuple[int, int] | None = None,
    columns: tuple[int, int] | None = None,
    expected_shape: tuple[int, int] | None = None,
    chunk_n: int = _DEFAULT_CHUNK_N,
) -> tuple[torch.Tensor, torch.Tensor]:
    names = _loader_manifest_names(loader)
    weight_key = f"{prefix}.weight"
    has_exl3 = any(f"{prefix}.{s}" in names for s in ("trellis", "suh", "svh", "mul1"))
    if weight_key in loader._sources:
        if has_exl3:
            raise ValueError(f"{prefix}: conflicting dense {weight_key} and EXL3 companion tensors")
        src = loader._sources[weight_key]
        if len(src.shape) != 2 or src.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(
                f"{weight_key}: expected 2D float16/bfloat16/float32 weight, got {src.dtype} {tuple(src.shape)}"
            )
        n_dim, k_dim = int(src.shape[0]), int(src.shape[1])
        if expected_shape is not None and (n_dim, k_dim) != expected_shape:
            raise ValueError(f"{weight_key}: expected shape {expected_shape}, got {(n_dim, k_dim)}")
        r0, r1 = _aligned_range(rows, n_dim, 1)
        c0, c1 = _aligned_range(columns, k_dim, 32)
        out_rows, out_cols = r1 - r0, c1 - c0
        values = torch.empty((out_rows, out_cols), dtype=torch.float8_e4m3fn, device=loader.device)
        scales = torch.empty((out_rows, out_cols // 32), dtype=torch.uint8, device=loader.device)
        for cn0 in range(r0, r1, chunk_n):
            cn1 = min(cn0 + chunk_n, r1)
            raw_chunk = torch.empty((cn1 - cn0, out_cols), dtype=src.dtype, device=loader.device)
            loader._copy(raw_chunk, src[cn0:cn1, c0:c1], numeric=False)
            loader._session.flush()
            chunk_f32 = raw_chunk if raw_chunk.dtype == torch.float32 else raw_chunk.float()
            del raw_chunk
            qv, qs = _quantize_fp32_to_mxfp8_blocks(chunk_f32, name=weight_key)
            del chunk_f32
            values[cn0 - r0 : cn1 - r0].copy_(qv)
            scales[cn0 - r0 : cn1 - r0].copy_(qs)
            del qv, qs
        return values, scales

    trellis_src, suh_src, svh_src, mul1_src, n_dim, k_dim, tile_i16 = _inspect_exl3_linear_sources(
        loader, prefix, expected_shape=expected_shape
    )
    _validate_source_mul1(loader, mul1_src, prefix=prefix)
    r0, r1 = _aligned_range(rows, n_dim, 1)
    c0, c1 = _aligned_range(columns, k_dim, 32)
    out_rows, out_cols = r1 - r0, c1 - c0
    values = torch.empty((out_rows, out_cols), dtype=torch.float8_e4m3fn, device=loader.device)
    scales = torch.empty((out_rows, out_cols // 32), dtype=torch.uint8, device=loader.device)

    kb0 = (c0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    kb1 = ((c1 + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    kt0, kt1 = kb0 // 16, kb1 // 16
    nb0 = (r0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    nb1 = ((r1 + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE

    suh_blk = torch.empty((kb1 - kb0,), dtype=torch.float16, device=loader.device)
    loader._copy(suh_blk, suh_src[kb0:kb1], numeric=False)
    loader._session.flush()

    cache = getattr(loader, "_exl3_cache", None)
    lut = mul1_codebook_lut(loader.device, cache=cache)
    h128 = hadamard_128_matrix(loader.device, cache=cache)
    col_off = c0 - kb0

    for cn0 in range(nb0, nb1, chunk_n):
        cn1 = min(cn0 + chunk_n, nb1)
        nt0, nt1 = cn0 // 16, cn1 // 16
        trellis_chunk = torch.empty((kt1 - kt0, nt1 - nt0, tile_i16), dtype=torch.int16, device=loader.device)
        svh_chunk = torch.empty((cn1 - cn0,), dtype=torch.float16, device=loader.device)
        loader._copy(trellis_chunk, trellis_src[kt0:kt1, nt0:nt1, :], numeric=False)
        loader._copy(svh_chunk, svh_src[cn0:cn1], numeric=False)
        loader._session.flush()

        q_kn = dequantize_mul1_tiles(trellis_chunk, lut=lut, cache=cache)
        del trellis_chunk
        w_nk = _apply_h128_and_scales(q_kn, suh_blk, svh_chunk, h128)
        del q_kn, svh_chunk

        ov0 = max(cn0, r0)
        ov1 = min(cn1, r1)
        if ov1 > ov0:
            sub_f32 = w_nk[ov0 - cn0 : ov1 - cn0, col_off : col_off + out_cols].contiguous()
            del w_nk
            qv, qs = _quantize_fp32_to_mxfp8_blocks(sub_f32, name=prefix)
            del sub_f32
            values[ov0 - r0 : ov1 - r0].copy_(qv)
            scales[ov0 - r0 : ov1 - r0].copy_(qs)
            del qv, qs
        else:
            del w_nk

    del suh_blk
    return values, scales


@torch.no_grad()
def load_hf_routed_exl3_experts(
    loader,
    ffn_prefix: str,
    *,
    expert_ids: Sequence[int] | None = None,
    temporary: bool = False,
) -> tuple[PreparedExperts, object]:
    """Load uniform or mixed-width 2-matrix ungated EXL3 MUL1 routed experts into b12x."""
    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.trellis_codebooks import trellis_uniform_rate_byte
    from b12x.moe.fused_moe.trellis import resolve_mixed_trellis_tiers

    loader._require_open()
    cfg: Mistral5Config = loader.config
    moe_cfg = cfg.moe
    ids = tuple(range(moe_cfg.num_experts)) if expert_ids is None else tuple(expert_ids)
    if not ids:
        raise ValueError("expert_ids must be nonempty")
    num_experts = len(ids)
    latent = moe_cfg.expert_latent_dim
    inter = moe_cfg.expert_hidden_dim
    first, last = loader.shard.partition(inter, alignment=EXL3_HADAMARD_BLOCK_SIZE)
    local_inter = last - first
    if first % EXL3_HADAMARD_BLOCK_SIZE != 0 or local_inter % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(
            f"{ffn_prefix}: intermediate_range {(first, last)} must align to 128-channel Hadamard blocks"
        )

    latent_tiles = latent // 16
    global_inter_tiles = inter // 16
    first_tile, last_tile = first // 16, last // 16
    slots = local_inter // EXL3_SLOT_CHANNELS

    names = _loader_manifest_names(loader)
    bits_matrix: list[tuple[int | float, int | float]] = []
    for expert in ids:
        ep = f"{ffn_prefix}.experts.{expert}"
        pair_bits: list[int | float] = []
        for proj, exp_shape, exp_suh, exp_svh in (
            ("w1", (latent_tiles, global_inter_tiles), (latent,), (inter,)),
            ("w2", (global_inter_tiles, latent_tiles), (inter,), (latent,)),
        ):
            base = f"{ep}.{proj}"
            if f"{base}.weight" in names:
                raise ValueError(f"{base}: conflicting dense {base}.weight and EXL3 expert tensors")
            for suffix in ("trellis", "suh", "svh", "mul1"):
                if f"{base}.{suffix}" not in loader._sources:
                    raise ValueError(f"{ffn_prefix}: missing EXL3 expert tensor {base}.{suffix}")
            t_src = loader._sources[f"{base}.trellis"]
            suh_src = loader._sources[f"{base}.suh"]
            svh_src = loader._sources[f"{base}.svh"]
            m_src = loader._sources[f"{base}.mul1"]
            if t_src.dtype != torch.int16 or len(t_src.shape) != 3 or t_src.shape[:2] != exp_shape:
                raise ValueError(
                    f"{base}.trellis: expected 3D int16 with leading shape {exp_shape}, "
                    f"got {t_src.dtype} {tuple(t_src.shape)}"
                )
            bit = _exl3_bits_from_tile_i16(
                int(t_src.shape[2]), allowed=EXL3_EXPERT_BITS, name=f"{base}.trellis"
            )
            if suh_src.dtype != torch.float16 or tuple(suh_src.shape) != exp_suh:
                raise ValueError(f"{base}.suh: expected fp16{exp_suh}, got {suh_src.dtype} {tuple(suh_src.shape)}")
            if svh_src.dtype != torch.float16 or tuple(svh_src.shape) != exp_svh:
                raise ValueError(f"{base}.svh: expected fp16{exp_svh}, got {svh_src.dtype} {tuple(svh_src.shape)}")
            if m_src.dtype not in (torch.int32, torch.uint32, torch.int64):
                raise ValueError(f"{base}.mul1: expected integer scalar, got {m_src.dtype}")
            pair_bits.append(bit)
        bits_matrix.append((pair_bits[0], pair_bits[1]))

    unique_bits = tuple(sorted({b for pair in bits_matrix for b in pair}))
    is_uniform = len(unique_bits) == 1
    if not is_uniform and len(unique_bits) > 4:
        raise ValueError(
            f"{ffn_prefix}: mixed-width EXL3 routed experts support at most 4 distinct bitrates per layer, "
            f"got {len(unique_bits)} ({unique_bits})"
        )
    resolved_tiers = None if is_uniform else resolve_mixed_trellis_tiers("mul1", unique_bits)

    section_bytes: list[tuple[int, int]] = []
    total_row_bytes = 0
    for b1, b2 in bits_matrix:
        sb1 = latent_tiles * 32 * _exl3_half_bits(b1, allowed=EXL3_EXPERT_BITS)
        sb2 = latent_tiles * 32 * _exl3_half_bits(b2, allowed=EXL3_EXPERT_BITS)
        section_bytes.append((sb1, sb2))
        total_row_bytes += sb1 + sb2

    rate_desc = f"K{unique_bits[0]}" if is_uniform else f"mixed {resolved_tiers}"
    with phase(loader.progress, f"Load EXL3 MUL1 {rate_desc} experts ({ffn_prefix})"):
        codes = torch.empty((slots, total_row_bytes), dtype=torch.uint8, device="cpu")
        input_scales = torch.empty((num_experts, latent), dtype=torch.float16, device=loader.device)
        intermediate_scales = torch.empty(
            (num_experts, 2, local_inter), dtype=torch.float16, device=loader.device
        )
        output_scales = torch.empty((num_experts, latent), dtype=torch.float16, device=loader.device)

        byte_cursor = 0
        for start_e in range(0, num_experts, _EXPERT_COPY_BATCH):
            count = min(_EXPERT_COPY_BATCH, num_experts - start_e)
            w1_bufs: list[torch.Tensor] = []
            w2_bufs: list[torch.Tensor] = []
            mul1_dtype = loader._sources[f"{ffn_prefix}.experts.{ids[start_e]}.w1.mul1"].dtype
            sent_buf = torch.empty((count, 2), dtype=mul1_dtype, device=loader.device)

            for offset in range(count):
                e_idx = start_e + offset
                ep = f"{ffn_prefix}.experts.{ids[e_idx]}"
                b1, b2 = bits_matrix[e_idx]
                t1 = 8 * _exl3_half_bits(b1, allowed=EXL3_EXPERT_BITS)
                t2 = 8 * _exl3_half_bits(b2, allowed=EXL3_EXPERT_BITS)
                b_w1 = torch.empty(
                    (latent_tiles, 2 * slots, t1), dtype=torch.int16, device=loader.device
                )
                b_w2 = torch.empty(
                    (2 * slots, latent_tiles, t2), dtype=torch.int16, device=loader.device
                )
                loader._copy(
                    b_w1,
                    loader._sources[f"{ep}.w1.trellis"][:, first_tile:last_tile, :],
                    numeric=False,
                )
                loader._copy(
                    b_w2,
                    loader._sources[f"{ep}.w2.trellis"][first_tile:last_tile, :, :],
                    numeric=False,
                )
                m1_src = loader._sources[f"{ep}.w1.mul1"]
                m2_src = loader._sources[f"{ep}.w2.mul1"]
                loader._copy(sent_buf[offset, 0:1].reshape(m1_src.shape), m1_src, numeric=False)
                loader._copy(sent_buf[offset, 1:2].reshape(m2_src.shape), m2_src, numeric=False)
                loader._copy(input_scales[e_idx], loader._sources[f"{ep}.w1.suh"], numeric=False)
                loader._copy(
                    intermediate_scales[e_idx, 0],
                    loader._sources[f"{ep}.w1.svh"][first:last],
                    numeric=False,
                )
                loader._copy(
                    intermediate_scales[e_idx, 1],
                    loader._sources[f"{ep}.w2.suh"][first:last],
                    numeric=False,
                )
                loader._copy(output_scales[e_idx], loader._sources[f"{ep}.w2.svh"], numeric=False)
                w1_bufs.append(b_w1)
                w2_bufs.append(b_w2)
            loader._session.flush()

            sent_masked = sent_buf.to(torch.int64) & 0xFFFFFFFF
            if not bool(torch.all(sent_masked == EXL3_MUL1_SENTINEL)):
                bad_pos = torch.nonzero(sent_masked != EXL3_MUL1_SENTINEL, as_tuple=False)[0]
                bad_off, bad_proj_idx = int(bad_pos[0].item()), int(bad_pos[1].item())
                bad_proj = ("w1", "w2")[bad_proj_idx]
                bad_val = int(sent_masked[bad_off, bad_proj_idx].item())
                raise ValueError(
                    f"{ffn_prefix}.experts.{ids[start_e + bad_off]}.{bad_proj}.mul1: expected EXL3 MUL1 "
                    f"sentinel {EXL3_MUL1_SENTINEL:#010x}, got {bad_val:#010x}"
                )

            for offset in range(count):
                e_idx = start_e + offset
                sb1, sb2 = section_bytes[e_idx]
                w1_slot = (
                    w1_bufs[offset]
                    .reshape(latent_tiles, slots, 2, -1)
                    .permute(1, 2, 0, 3)
                    .contiguous()
                    .view(torch.uint8)
                    .reshape(slots, sb1)
                )
                w2_slot = (
                    w2_bufs[offset]
                    .reshape(slots, 2, latent_tiles, -1)
                    .contiguous()
                    .view(torch.uint8)
                    .reshape(slots, sb2)
                )
                codes[:, byte_cursor : byte_cursor + sb1].copy_(w1_slot.cpu())
                byte_cursor += sb1
                codes[:, byte_cursor : byte_cursor + sb2].copy_(w2_slot.cpu())
                byte_cursor += sb2
            del w1_bufs, w2_bufs, sent_buf

        if is_uniform:
            only_bits = unique_bits[0]
            rate = torch.tensor([trellis_uniform_rate_byte(only_bits)], dtype=torch.uint8)
            rate_granularity = "uniform"
        else:
            rate = torch.tensor(
                [[trellis_uniform_rate_byte(b1), trellis_uniform_rate_byte(b2)] for b1, b2 in bits_matrix],
                dtype=torch.uint8,
            )
            rate_granularity = "per_expert_projection"

        trellis_cfg = moe.TrellisConfig.from_dict(
            {
                "version": 2,
                "codebook": "mul1",
                "rate": {"granularity": rate_granularity},
                "scale": {
                    "input_scales": {"vectors": "per_expert", "gains": "none"},
                    "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                    "output_scales": {"vectors": "per_expert", "gains": "none"},
                },
                "transform": {
                    "projection": {
                        "kind": "scaled_hadamard",
                        "block_size": EXL3_HADAMARD_BLOCK_SIZE,
                    },
                    "expert": {"kind": "none"},
                },
            }
        )
        extent = moe.TrellisExtent(
            global_intermediate_size=inter,
            first_slot=first // EXL3_SLOT_CHANNELS,
            slot_count=slots,
        )
        source = (
            moe.TrellisSource(config=trellis_cfg, uniform_bits=unique_bits[0], extent=extent)
            if is_uniform
            else moe.TrellisSource(config=trellis_cfg, tier_bits=resolved_tiers, extent=extent)
        )
        clamp_scale = cfg.squared_relu_tanh_clamp_scale
        activation = (
            moe.ActivationSpec(
                mode="a16",
                nonlinearity="clamped_relu2",
                relu2_clamp_scale=clamp_scale,
                io_dtype=torch.bfloat16,
                rotation_dtype=torch.float16,
            )
            if clamp_scale is not None
            else moe.ActivationSpec(
                mode="a16",
                nonlinearity="relu2",
                io_dtype=torch.bfloat16,
                rotation_dtype=torch.float16,
            )
        )
        plan = moe.plan_weights(
            source=source,
            activation=activation,
            geometry=moe.MoEGeometry(
                num_experts=num_experts,
                hidden_size=latent,
                intermediate_size=local_inter,
            ),
        )
        weights = moe.TrellisWeights(
            codes=codes,
            rate=rate,
            input_scales=moe.ScaleFactors(vectors=input_scales),
            intermediate_scales=moe.ScaleFactors(vectors=intermediate_scales),
            output_scales=moe.ScaleFactors(vectors=output_scales),
        )
        prepared = prepare_experts_weights(
            plan=plan,
            weights=weights,
            device=loader.device,
            allocate=None if temporary else persistent_empty,
        )
        del codes, input_scales, intermediate_scales, output_scales

    rep = getattr(getattr(prepared, "_impl", prepared), "representation", None)
    rep_val = None if rep is None else getattr(rep, "value", None)
    if rep_val is None:
        raise ValueError(f"{ffn_prefix}: EXL3 MUL1 preparation did not retain representation metadata")
    if is_uniform:
        trellis_owner: object | None = getattr(rep_val, "trellis", None)
    else:
        trellis_owner = rep_val
    if trellis_owner is None:
        raise ValueError(f"{ffn_prefix}: EXL3 MUL1 preparation did not retain Trellis scale tables")
    return prepared, trellis_owner


class Mistral5HfExl3WeightLoader(DirectWeightLoader):
    """Streaming loader for Hugging Face NemoChonk / EXL3 MUL1 checkpoints."""

    def __init__(
        self,
        manifest: Mistral5Checkpoint,
        device: torch.device | str,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        include_mtp: bool = True,
        include_vision: bool = False,
        host_allocator: HostWeightAllocator | None = None,
        progress=None,
    ) -> None:
        super().__init__(manifest, device, progress=progress)
        self.config = manifest.config
        self.shard = shard
        self.config.validate_shard(shard)
        self.include_mtp = bool(include_mtp)
        self.include_vision = bool(include_vision)
        self.host_allocator: HostWeightAllocator | None = host_allocator
        self.mapped_host_bytes: int = 0
        self._exl3_cache = Exl3DequantCache()

    def __exit__(self, exc_type, exc, tb):
        self._exl3_cache.clear()
        return super().__exit__(exc_type, exc, tb)

    def _selected_names(self) -> set[str]:
        selected: set[str] = set()
        for name in self.manifest.tensors:
            if not self.include_mtp and name.startswith(("mtp.", "mtp_")):
                continue
            if not self.include_vision and name.startswith(HF_VISION_PREFIXES):
                continue
            selected.add(name)
        return selected

    def _load_bf16_vector(self, name: str, *, extent=None, temporary: bool = False) -> torch.Tensor:
        raw = self.load_tensor(name, extent=extent, temporary=True)
        vec = raw if raw.dtype == torch.bfloat16 else raw.to(torch.bfloat16)
        vec = vec.contiguous()
        if temporary:
            return vec
        out = persistent_copy(vec)
        record_numeric_tensor(out)
        return out

    def _load_fp32_vector(self, name: str, *, extent=None, temporary: bool = False) -> torch.Tensor:
        raw = self.load_tensor(name, extent=extent, temporary=True)
        vec = raw.float().contiguous()
        if temporary:
            return vec
        out = persistent_copy(vec)
        record_numeric_tensor(out)
        return out

    def load_bf16_linear(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        temporary: bool = False,
        expected_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        return _load_float_or_exl3_slice_bf16(
            self,
            prefix,
            rows=rows,
            columns=columns,
            temporary=temporary,
            expected_shape=expected_shape,
        )

    def load_bf16_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        temporary: bool = False,
        expected_shapes: Sequence[tuple[int, int] | None] | None = None,
    ) -> torch.Tensor:
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        exp_shapes = (None,) * len(prefixes) if expected_shapes is None else tuple(expected_shapes)
        parts = [
            _load_float_or_exl3_slice_bf16(
                self,
                p,
                rows=rr,
                columns=column_range,
                temporary=True,
                expected_shape=es,
            )
            for p, rr, es in zip(prefixes, ranges, exp_shapes, strict=True)
        ]
        cols = parts[0].shape[1]
        total_rows = sum(part.shape[0] for part in parts)
        alloc = torch.empty if temporary else persistent_empty
        out = alloc((total_rows, cols), dtype=torch.bfloat16, device=self.device)
        cursor = 0
        for part in parts:
            stop = cursor + part.shape[0]
            out[cursor:stop].copy_(part)
            cursor = stop
        del parts
        if not temporary:
            record_numeric_tensor(out)
        return out

    def load_mxfp8_linear(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        temporary: bool = False,
        expected_shape: tuple[int, int] | None = None,
    ) -> MXFP8LinearWeight:
        vals, scales = _load_float_or_exl3_mxfp8_blocks(
            self, prefix, rows=rows, columns=columns, expected_shape=expected_shape
        )
        packed = _pack_mxfp8_blocks(vals, scales, temporary=temporary)
        del vals, scales
        return packed

    def load_mxfp8_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        temporary: bool = False,
        expected_shapes: Sequence[tuple[int, int] | None] | None = None,
    ) -> MXFP8LinearWeight:
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        exp_shapes = (None,) * len(prefixes) if expected_shapes is None else tuple(expected_shapes)
        v_parts: list[torch.Tensor] = []
        s_parts: list[torch.Tensor] = []
        for p, rr, es in zip(prefixes, ranges, exp_shapes, strict=True):
            v, s = _load_float_or_exl3_mxfp8_blocks(
                self, p, rows=rr, columns=column_range, expected_shape=es
            )
            v_parts.append(v)
            s_parts.append(s)
        vals = torch.cat(v_parts, dim=0)
        scales = torch.cat(s_parts, dim=0)
        del v_parts, s_parts
        packed = _pack_mxfp8_blocks(vals, scales, temporary=temporary)
        del vals, scales
        return packed

    def load_embeddings(self, *, temporary: bool = False) -> torch.Tensor:
        name = "model.language_model.embed_tokens.weight"
        if self.host_allocator is not None and not temporary:
            from ignition.preparation import provenance
            from safetensors import safe_open

            entry = self.manifest.tensors[name]
            shard_path = self.manifest.snapshot / entry.shard
            if shard_path.is_file():
                with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                    cpu_tensor = handle.get_tensor(name)
                if cpu_tensor.dtype != torch.bfloat16:
                    cpu_tensor = cpu_tensor.to(torch.bfloat16)
                region = self.host_allocator(name, tuple(cpu_tensor.shape), torch.bfloat16)
                region.host_view.copy_(cpu_tensor)
                del cpu_tensor
                dest = region.device_view
                record_numeric_tensor(dest)
            else:
                raw = self._load_bf16_vector(name, temporary=True)
                region = self.host_allocator(name, tuple(raw.shape), torch.bfloat16)
                region.host_view.copy_(raw)
                del raw
                dest = region.device_view
                record_numeric_tensor(dest)
            provenance.record(
                dest,
                tensor_name=name,
                ranges=provenance.ranges_of(None, tuple(dest.shape)),
                packing=str(dest.dtype).removeprefix("torch."),
            )
            self.mapped_host_bytes += int(region.nbytes)
            return dest
        return self._load_bf16_vector(name, temporary=temporary)

    def load_readout(self) -> tuple[torch.Tensor, torch.Tensor]:
        read_logit = self._load_fp32_vector("model.language_model.wide_residual_readout.read_logit")
        norm = self._load_bf16_vector("model.language_model.norm.weight")
        return read_logit, norm

    def load_lm_head(self) -> torch.Tensor:
        rows = self.shard.partition(self.config.vocab_size)
        if self.host_allocator is not None:
            from ignition.preparation import provenance

            r0, r1 = rows
            region = self.host_allocator("lm_head.weight", (r1 - r0, self.config.dim), torch.bfloat16)
            for c0 in range(r0, r1, _DEFAULT_CHUNK_N):
                c1 = min(c0 + _DEFAULT_CHUNK_N, r1)
                chunk = self.load_bf16_linear(
                    "lm_head",
                    rows=(c0, c1),
                    temporary=True,
                    expected_shape=(self.config.vocab_size, self.config.dim),
                )
                region.host_view[c0 - r0 : c1 - r0].copy_(chunk)
                del chunk
            dest = region.device_view
            record_numeric_tensor(dest)
            if "lm_head.weight" in self.manifest.tensors:
                provenance.record(
                    dest,
                    tensor_name="lm_head.weight",
                    ranges=provenance.ranges_of(
                        (slice(rows[0], rows[1]), slice(None)),
                        (self.config.vocab_size, self.config.dim),
                    ),
                    packing="bfloat16",
                )
            elif all(f"lm_head.{s}" in self.manifest.tensors for s in ("trellis", "suh", "svh", "mul1")):
                tr_shape = tuple(self.manifest.tensors["lm_head.trellis"].shape)
                nb0 = (rows[0] // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
                nb1 = ((rows[1] + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
                provenance.record_sources(
                    dest,
                    [
                        {"tensor": "lm_head.trellis", "ranges": ((0, tr_shape[0]), (nb0 // 16, nb1 // 16), (0, tr_shape[2]))},
                        {"tensor": "lm_head.suh", "ranges": ((0, self.config.dim), )},
                        {"tensor": "lm_head.svh", "ranges": ((nb0, nb1), )},
                        {"tensor": "lm_head.mul1", "ranges": tuple((0, int(d)) for d in self.manifest.tensors["lm_head.mul1"].shape)},
                    ],
                    packing="bfloat16",
                )
            self.mapped_host_bytes += int(region.nbytes)
            return dest
        return self.load_bf16_linear(
            "lm_head",
            rows=rows,
            expected_shape=(self.config.vocab_size, self.config.dim),
        )

    def load_wide_residual(
        self,
        block_prefix: str,
        branch: Literal["attention", "ffn"],
    ) -> WideResidualWeights:
        from .weights import WideResidualWeights

        conn = f"{block_prefix}.{branch}_connection"
        return WideResidualWeights(
            read_logit=self._load_fp32_vector(f"{conn}.reader.read_logit"),
            write_logit=self._load_fp32_vector(f"{conn}.writer.write_logit"),
            retention_logit=self._load_fp32_vector(f"{conn}.writer.retention_logit"),
        )

    def load_gdp(self, mixer_prefix: str, *, quantize_mxfp8: bool = False) -> GDPWeights:
        from .weights import GDPWeights

        gdp = self.config.gdp
        dim = self.config.dim
        head_range = self.shard.partition(gdp.n_v_heads)
        local_heads = head_range[1] - head_range[0]
        q_range = self.shard.partition(gdp.q_dim, alignment=gdp.qk_head_dim)
        k_range = self.shard.partition(gdp.k_dim, alignment=gdp.num_householder * gdp.qk_head_dim)
        v_range = self.shard.partition(gdp.v_dim, alignment=gdp.num_householder * gdp.v_head_dim)
        o_range = self.shard.partition(gdp.output_dim, alignment=gdp.v_head_dim)
        beta_range = self.shard.partition(gdp.beta_dim, alignment=gdp.num_householder)

        local_qkv_rows = (
            (q_range[1] - q_range[0])
            + (k_range[1] - k_range[0])
            + (v_range[1] - v_range[0])
            + (o_range[1] - o_range[0])
        )
        local_o_cols = o_range[1] - o_range[0]
        if quantize_mxfp8 and (dim % 128 != 0 or local_qkv_rows % 128 != 0 or local_o_cols % 128 != 0):
            raise ValueError(
                f"GDP MXFP8 quantization requires 128-aligned per-rank dimensions "
                f"(dim={dim}, wqkv_gate_rows={local_qkv_rows}, wo_cols={local_o_cols})"
            )

        qkv_prefixes = (
            f"{mixer_prefix}.q_proj",
            f"{mixer_prefix}.k_proj",
            f"{mixer_prefix}.v_proj",
            f"{mixer_prefix}.o_gate_proj",
        )
        qkv_shapes = (
            (gdp.q_dim, dim),
            (gdp.k_dim, dim),
            (gdp.v_dim, dim),
            (gdp.output_dim, dim),
        )
        if quantize_mxfp8:
            wqkv_gate: MXFP8LinearWeight | torch.Tensor = self.load_mxfp8_linear_group(
                qkv_prefixes,
                row_ranges=(q_range, k_range, v_range, o_range),
                expected_shapes=qkv_shapes,
            )
            wo: MXFP8LinearWeight | torch.Tensor = self.load_mxfp8_linear(
                f"{mixer_prefix}.o_proj",
                columns=o_range,
                expected_shape=(dim, gdp.output_dim),
            )
        else:
            wqkv_gate = self.load_bf16_linear_group(
                qkv_prefixes,
                row_ranges=(q_range, k_range, v_range, o_range),
                expected_shapes=qkv_shapes,
            )
            wo = self.load_bf16_linear(
                f"{mixer_prefix}.o_proj",
                columns=o_range,
                expected_shape=(dim, gdp.output_dim),
            )

        w_decay_beta = self.load_bf16_linear_group(
            (f"{mixer_prefix}.decay_proj", f"{mixer_prefix}.beta_proj"),
            row_ranges=(head_range, beta_range),
            expected_shapes=((gdp.decay_dim, dim), (gdp.beta_dim, dim)),
        )

        conv_raw = self.load_tensor(f"{mixer_prefix}.conv1d.weight", temporary=True)
        if conv_raw.ndim == 3 and conv_raw.shape[1] == 1:
            conv_2d = conv_raw.squeeze(1)
        elif conv_raw.ndim == 2:
            conv_2d = conv_raw
        else:
            raise ValueError(
                f"{mixer_prefix}.conv1d.weight: unexpected shape {tuple(conv_raw.shape)}"
            )
        conv_bf16 = torch.cat(
            (
                conv_2d[q_range[0] : q_range[1]],
                conv_2d[gdp.q_dim + k_range[0] : gdp.q_dim + k_range[1]],
                conv_2d[gdp.q_dim + gdp.k_dim + v_range[0] : gdp.q_dim + gdp.k_dim + v_range[1]],
            ),
            dim=0,
        ).to(torch.bfloat16).contiguous()
        del conv_raw, conv_2d
        conv1d = persistent_copy(conv_bf16)
        record_numeric_tensor(conv1d)
        del conv_bf16

        a_log = self._load_fp32_vector(f"{mixer_prefix}.A_log", extent=slice(*head_range))
        dt_bias = self._load_fp32_vector(f"{mixer_prefix}.dt_bias", extent=slice(*head_range))
        o_norm = self._load_bf16_vector(f"{mixer_prefix}.o_norm.weight", extent=slice(*o_range))
        return GDPWeights(
            wqkv_gate=wqkv_gate,
            w_decay_beta=w_decay_beta,
            wo=wo,
            conv1d=conv1d,
            A_log=a_log,
            dt_bias=dt_bias,
            o_norm=o_norm,
            q_dim=q_range[1] - q_range[0],
            k_dim=k_range[1] - k_range[0],
            v_dim=v_range[1] - v_range[0],
            output_dim=o_range[1] - o_range[0],
            local_heads=local_heads,
        )

    def load_dsa_indexer(self, mixer_prefix: str, *, dsa: DSAConfig) -> DSAIndexerWeights:
        from .weights import DSAIndexerWeights

        dim = self.config.dim
        q_norm_w = self._load_bf16_vector(f"{mixer_prefix}.indexer_q_input_norm.weight")
        q_norm_b = self._load_bf16_vector(f"{mixer_prefix}.indexer_q_input_norm.bias")
        k_norm_w = self._load_bf16_vector(f"{mixer_prefix}.indexer_k_norm.weight")
        k_norm_b = self._load_bf16_vector(f"{mixer_prefix}.indexer_k_norm.bias")
        wq_b = self.load_mxfp8_linear(
            f"{mixer_prefix}.indexer_wq_b",
            expected_shape=(dsa.n_heads * dsa.head_dim, dim),
        )
        wk_weights_proj = self.load_bf16_linear_group(
            (f"{mixer_prefix}.indexer_wk", f"{mixer_prefix}.indexer_weights_proj"),
            expected_shapes=((dsa.head_dim, dim), (dsa.n_heads, dim)),
        )
        return DSAIndexerWeights(
            q_input_norm_weight=q_norm_w,
            q_input_norm_bias=q_norm_b,
            wq_b=wq_b,
            wk_weights_proj=wk_weights_proj,
            k_norm_weight=k_norm_w,
            k_norm_bias=k_norm_b,
            head_dim=dsa.head_dim,
            n_heads=dsa.n_heads,
        )

    def load_sparse_mqa(
        self,
        mixer_prefix: str,
        *,
        has_indexer: bool,
        dsa: DSAConfig,
    ) -> SparseMQAWeights:
        from .weights import SparseMQAWeights

        dim = self.config.dim
        head_dim = self.config.head_dim
        q_total = self.config.n_heads * head_dim
        kv_size = self.config.n_kv_heads * head_dim
        q_range = self.shard.partition(q_total, alignment=head_dim)
        kv_range = (0, kv_size)
        qkv_proj = self.load_mxfp8_linear_group(
            (
                f"{mixer_prefix}.q_proj",
                f"{mixer_prefix}.k_proj",
                f"{mixer_prefix}.v_proj",
            ),
            row_ranges=(q_range, kv_range, kv_range),
            expected_shapes=((q_total, dim), (kv_size, dim), (kv_size, dim)),
        )
        wo = self.load_mxfp8_linear(
            f"{mixer_prefix}.o_proj",
            columns=q_range,
            expected_shape=(dim, q_total),
        )
        indexer = self.load_dsa_indexer(mixer_prefix, dsa=dsa) if has_indexer else None
        q_size = q_range[1] - q_range[0]
        return SparseMQAWeights(
            qkv_proj=qkv_proj,
            wo=wo,
            indexer=indexer,
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=q_size // head_dim,
        )

    def load_dense_ffn(
        self,
        ffn_prefix: str,
        *,
        w1_name: str = "w1",
        w2_name: str = "w2",
        intermediate_size: int | None = None,
    ) -> UngatedMLPWeights:
        dim = self.config.dim
        inter = self.config.hidden_dim if intermediate_size is None else intermediate_size
        inter_range = self.shard.partition(inter, alignment=32)
        w1 = self.load_mxfp8_linear(
            f"{ffn_prefix}.{w1_name}",
            rows=inter_range,
            expected_shape=(inter, dim),
        )
        w2 = self.load_mxfp8_linear(
            f"{ffn_prefix}.{w2_name}",
            columns=inter_range,
            expected_shape=(dim, inter),
        )
        return UngatedMLPWeights(w1=w1, w2=w2)

    def load_latent_moe(
        self,
        ffn_prefix: str,
        *,
        with_wide_residual: bool,
        with_shortcut: bool,
    ) -> LatentMoEWeights:
        from .weights import LatentMoEWeights

        dim = self.config.dim
        moe = self.config.moe
        shortcut_read_logit = (
            self._load_fp32_vector(f"{ffn_prefix}.shortcut_moe_reader.read_logit")
            if (with_wide_residual and with_shortcut)
            else None
        )
        shortcut_norm = (
            self._load_bf16_vector(f"{ffn_prefix}.shortcut_moe_pre_norm.weight")
            if with_shortcut
            else None
        )
        gate = self.load_bf16_linear(
            f"{ffn_prefix}.gate",
            expected_shape=(moe.num_experts, dim),
        )
        router_biases = (
            self._load_fp32_vector(f"{ffn_prefix}.router_biases")
            if moe.use_load_balancing_bias
            else None
        )
        down_proj = self.load_bf16_linear(
            f"{ffn_prefix}.routed_expert_down_proj",
            expected_shape=(moe.expert_latent_dim, dim),
        )
        latent_norm = self._load_bf16_vector(f"{ffn_prefix}.routed_expert_norm.weight")
        up_proj = self.load_bf16_linear(
            f"{ffn_prefix}.routed_expert_up_proj",
            expected_shape=(dim, moe.expert_latent_dim),
        )
        shared = self.load_dense_ffn(
            ffn_prefix,
            w1_name="shared_w1",
            w2_name="shared_w2",
            intermediate_size=moe.shared_intermediate_dim,
        )
        experts, expert_trellis = load_hf_routed_exl3_experts(self, ffn_prefix)
        return LatentMoEWeights(
            shortcut_read_logit=shortcut_read_logit,
            shortcut_norm=shortcut_norm,
            gate=gate,
            router_biases=router_biases,
            routed_expert_down_proj=down_proj,
            routed_expert_norm=latent_norm,
            routed_expert_up_proj=up_proj,
            experts=experts,
            shared_experts=shared,
            expert_trellis=expert_trellis,
        )

    def load_block(self, block_idx: int, *, gdp_quantization: str | None = None) -> BlockWeights:
        from .weights import BlockWeights

        spec = self.config.blocks[block_idx]
        bp = f"model.language_model.layers.{block_idx}"
        attention_norm = self._load_bf16_vector(f"{bp}.attention_norm.weight")
        attention_conn = self.load_wide_residual(bp, "attention")
        if spec.is_gdp:
            mixer: GDPWeights | SparseMQAWeights = self.load_gdp(
                f"{bp}.mixer",
                quantize_mxfp8=(gdp_quantization == "mxfp8"),
            )
        else:
            mixer = self.load_sparse_mqa(
                f"{bp}.mixer",
                has_indexer=spec.has_indexer,
                dsa=self.config.dsa,
            )

        ffn_norm: torch.Tensor | None = None
        ffn_conn: WideResidualWeights | None = None
        ffn: UngatedMLPWeights | LatentMoEWeights | None = None
        if spec.has_ffn:
            ffn_norm = self._load_bf16_vector(f"{bp}.ffn_norm.weight")
            ffn_conn = self.load_wide_residual(bp, "ffn")
            if spec.is_dense_ffn:
                ffn = self.load_dense_ffn(f"{bp}.ffn")
            else:
                ffn = self.load_latent_moe(
                    f"{bp}.ffn",
                    with_wide_residual=True,
                    with_shortcut=spec.has_shortcut_moe,
                )
        return BlockWeights(
            spec=spec,
            attention_norm=attention_norm,
            attention_connection=attention_conn,
            mixer=mixer,
            ffn_norm=ffn_norm,
            ffn_connection=ffn_conn,
            ffn=ffn,
        )

    def load_mtp(self, layer_idx: int = 0, *, load_indexer: bool = True) -> MTPWeights:
        from .weights import MTPWeights

        if self.config.mtp is None:
            raise ValueError("Mistral 5 config does not declare an MTP drafter")
        mtp = self.config.mtp
        norm_e = (
            self._load_bf16_vector("mtp.pre_fc_norm_embedding.weight")
            if mtp.norm_strategy == "megatron"
            else None
        )
        norm_h = (
            self._load_bf16_vector("mtp.pre_fc_norm_hidden.weight")
            if mtp.norm_strategy == "megatron"
            else None
        )
        col_range = self.shard.partition(2 * self.config.dim, alignment=32)
        linear = self.load_mxfp8_linear(
            "mtp.fc",
            columns=col_range,
            expected_shape=(self.config.dim, 2 * self.config.dim),
        )
        norm = self._load_bf16_vector("mtp.norm.weight")

        lp = f"mtp.layers.{layer_idx}"
        mtp_dsa = mtp.dsa if mtp.dsa is not None else self.config.dsa
        attention_norm = self._load_bf16_vector(f"{lp}.attention_norm.weight")
        attention = self.load_sparse_mqa(f"{lp}.mixer", has_indexer=load_indexer, dsa=mtp_dsa)
        ffn_norm = self._load_bf16_vector(f"{lp}.ffn_norm.weight")
        if mtp.is_moe:
            ffn: LatentMoEWeights | UngatedMLPWeights = self.load_latent_moe(
                f"{lp}.ffn",
                with_wide_residual=False,
                with_shortcut=mtp.shortcut_moe,
            )
        else:
            ffn = self.load_dense_ffn(f"{lp}.ffn")
        return MTPWeights(
            norm_e=norm_e,
            norm_h=norm_h,
            linear=linear,
            norm=norm,
            attention_norm=attention_norm,
            attention=attention,
            ffn_norm=ffn_norm,
            ffn=ffn,
            draft_head=None,
        )


def load_hf_mistral5_weights(
    manifest: Mistral5Checkpoint,
    device: torch.device | str,
    *,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
    include_mtp: bool = True,
    prepare_b12x_moe: bool = True,
    draft_head_quantization: str | None = None,
    draft_vocab_size: int | None = None,
    gdp_quantization: str | None = None,
    steering_sidecar: str | Path | None = None,
    tiered_packer=None,
    host_allocator: HostWeightAllocator | None = None,
    mtp_overlay: str | Path | None = None,
    load_mtp_indexer: bool = True,
    core_storage=None,
    progress=None,
) -> Mistral5Weights:
    """Load complete rank-local ``Mistral5Weights`` from a Hugging Face / EXL3 NemoChonk snapshot."""
    from .weights import Mistral5Weights, _attach_mtp_draft_head

    if not prepare_b12x_moe:
        raise ValueError("Mistral 5 EXL3 checkpoints require prepare_b12x_moe=True")
    if tiered_packer is not None:
        raise UsageError("--enable-offload is not supported for Mistral 5 EXL3 checkpoints")
    if mtp_overlay is not None:
        raise UsageError("--mtp-overlay is not supported for Mistral 5 EXL3 checkpoints")
    load_mtp = bool(include_mtp and manifest.config.mtp is not None)
    transient_storage = active_core_storage() if core_storage is None else core_storage
    before = allocated_tensor_bytes(device)
    with Mistral5HfExl3WeightLoader(
        manifest,
        device,
        shard=shard,
        include_mtp=include_mtp,
        host_allocator=host_allocator,
        progress=progress,
    ) as loader:
        with transient_storage_context(transient_storage):
            try:
                embedding = loader.load_embeddings()
                readout_logit, norm = loader.load_readout()
                lm_head = loader.load_lm_head()
            finally:
                loader._exl3_cache.clear()
        loaded_blocks = []
        for block in manifest.config.blocks:
            with transient_storage_context(transient_storage):
                try:
                    loaded_blocks.append(
                        loader.load_block(block.block_idx, gdp_quantization=gdp_quantization)
                    )
                finally:
                    loader._exl3_cache.clear()
        blocks = tuple(loaded_blocks)
        if load_mtp:
            with transient_storage_context(transient_storage):
                try:
                    mtp = loader.load_mtp(0, load_indexer=load_mtp_indexer)
                finally:
                    loader._exl3_cache.clear()
                if draft_head_quantization is not None or draft_vocab_size is not None:
                    mtp = _attach_mtp_draft_head(
                        mtp,
                        lm_head,
                        snapshot=manifest.snapshot,
                        shard=shard,
                        full_vocab_size=manifest.config.vocab_size,
                        draft_head_quantization=draft_head_quantization,
                        draft_vocab_size=draft_vocab_size,
                    )
        else:
            mtp = None
    steering = (
        SteeringSidecarV2.load(
            steering_sidecar,
            torch.device(device),
            hidden_size=manifest.config.dim,
            layer_count=len(manifest.config.blocks),
            label="Mistral 5",
        )
        if steering_sidecar is not None
        else None
    )
    return Mistral5Weights(
        config=manifest.config,
        shard=shard,
        embedding=embedding,
        readout_logit=readout_logit,
        norm=norm,
        lm_head=lm_head,
        blocks=blocks,
        mtp=mtp,
        allocated_bytes=allocated_tensor_bytes(device) - before,
        steering=steering,
        mapped_host_bytes=loader.mapped_host_bytes,
    )


_CONSOLIDATED_TO_HF_VISION_LINEAR: dict[str, str] = {
    "patch_merger.merging_layer.weight": "model.multi_modal_projector.patch_merger",
    "vision_language_adapter.w_in.weight": "model.multi_modal_projector.w_in",
    "vision_language_adapter.w_out.weight": "model.multi_modal_projector.w_out",
}


def _map_consolidated_vision_name_to_hf(name: str) -> tuple[str, bool]:
    """Map a consolidated Pixtral vision tensor name to ``(hf_name_or_prefix, is_linear)``."""
    if name == "vision_encoder.patch_conv.weight":
        return "model.vision_tower.patch_conv.weight", False
    if name == "vision_encoder.ln_pre.weight":
        return "model.vision_tower.ln_pre.weight", False
    if name == "pre_mm_projector_norm.weight":
        return "model.multi_modal_projector.pre_mm_projector_norm.weight", False
    if name in _CONSOLIDATED_TO_HF_VISION_LINEAR:
        return _CONSOLIDATED_TO_HF_VISION_LINEAR[name], True
    if name.startswith("vision_encoder.transformer.layers."):
        rest = name[len("vision_encoder.transformer.layers.") :]
        layer_str, sub = rest.split(".", 1)
        lp = f"model.vision_tower.layers.{layer_str}"
        if sub in ("attention_norm.weight", "ffn_norm.weight"):
            return f"{lp}.{sub}", False
        attn_map = {
            "attention.wq.weight": "attention.q_proj",
            "attention.wk.weight": "attention.k_proj",
            "attention.wv.weight": "attention.v_proj",
            "attention.wo.weight": "attention.o_proj",
            "feed_forward.w1.weight": "feed_forward.w1",
            "feed_forward.w2.weight": "feed_forward.w2",
            "feed_forward.w3.weight": "feed_forward.w3",
        }
        if sub in attn_map:
            return f"{lp}.{attn_map[sub]}", True
    raise KeyError(f"Unmapped Pixtral vision tensor name: {name!r}")


@torch.no_grad()
def load_hf_vision_weights(
    loader: Any,
    *,
    cfg: PixtralVisionSpec,
    active_shard: TensorParallelShard,
    host_allocator: HostWeightAllocator | None = None,
) -> PixtralVisionWeights:
    """Load Pixtral vision weights from HF/EXL3 ``model.vision_tower.*`` and ``model.multi_modal_projector.*``."""
    from .vision import PixtralVisionWeights

    cache = Exl3DequantCache()
    old_cache = getattr(loader, "_exl3_cache", None)
    loader._exl3_cache = cache
    try:

        def read_slice(
            name: str,
            full_shape: tuple[int, ...],
            extent: tuple[slice, ...] | None,
            local_shape: tuple[int, ...],
        ) -> torch.Tensor:
            hf_target, is_linear = _map_consolidated_vision_name_to_hf(name)
            if not is_linear:
                raw = (
                    loader.load_tensor(hf_target, temporary=True)
                    if extent is None
                    else loader.load_tensor(hf_target, extent=extent, temporary=True)
                )
                tensor = raw if raw.dtype == torch.bfloat16 else raw.to(torch.bfloat16)
            else:
                rows: tuple[int, int] | None = None
                cols: tuple[int, int] | None = None
                if extent is not None:
                    row_sl, col_sl = extent
                    if row_sl != slice(None):
                        rows = (int(row_sl.start or 0), int(row_sl.stop))
                    if col_sl != slice(None):
                        cols = (int(col_sl.start or 0), int(col_sl.stop))
                if len(full_shape) != 2:
                    raise ValueError(f"{hf_target}: expected 2D linear shape, got {full_shape}")
                tensor = _load_float_or_exl3_slice_bf16(
                    loader,
                    hf_target,
                    rows=rows,
                    columns=cols,
                    temporary=True,
                    expected_shape=(full_shape[0], full_shape[1]),
                )
            if tuple(tensor.shape) != local_shape:
                raise ValueError(f"{hf_target}: expected local shape {local_shape}, got {tuple(tensor.shape)}")
            return tensor

        return PixtralVisionWeights._assemble(
            read_slice,
            loader.device,
            cfg=cfg,
            active_shard=active_shard,
            host_allocator=host_allocator,
        )
    finally:
        cache.clear()
        if old_cache is None:
            try:
                delattr(loader, "_exl3_cache")
            except AttributeError:
                pass
        else:
            loader._exl3_cache = old_cache
