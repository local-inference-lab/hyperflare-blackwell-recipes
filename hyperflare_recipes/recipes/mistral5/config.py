# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mistral 5 configuration parsing, hybrid layer-pattern decoding, and tensor schema."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from hyperflare_recipes.components.parallel import TensorParallelShard

MixerType = Literal["gdp", "sparse_mqa"]
FFNType = Literal["none", "dense_ffn", "moe"]

_MIXER_SYMBOLS: dict[str, MixerType] = {
    "M": "gdp",
    "*": "sparse_mqa",
}
_FFN_SYMBOLS: dict[str, FFNType] = {
    "-": "dense_ffn",
    "E": "moe",
}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[MixerType], list[FFNType]]:
    """Split a hybrid layer pattern into blocks of one mixer and at most one FFN.

    Each character represents one sublayer: ``M`` is a Gated DeltaProduct mixer,
    ``*`` is a sparse multi-query attention mixer, ``-`` is a dense FFN, and
    ``E`` is a shortcut latent MoE FFN. Each FFN belongs to the mixer
    immediately preceding it; a mixer followed by another mixer receives
    ``"none"``.
    """
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("hybrid_layer_pattern must be a nonempty string")
    mixers: list[MixerType] = []
    ffns: list[FFNType] = []
    for index, symbol in enumerate(pattern):
        if symbol in _MIXER_SYMBOLS:
            mixers.append(_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: blocks require a mixer (M or *) followed by at most one FFN (- or E)."
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each character position in ``pattern`` to its zero-based fused block index."""
    parse_hybrid_layer_pattern(pattern)
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


def _require_pos_int(mapping: Mapping[str, Any], key: str) -> int:
    value = mapping.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"Mistral 5 config requires positive integer {key}, got {value!r}")
    return value


def _require_nonneg_int(mapping: Mapping[str, Any], key: str) -> int:
    value = mapping.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"Mistral 5 config requires nonnegative integer {key}, got {value!r}")
    return value


def _require_float(mapping: Mapping[str, Any], key: str) -> float:
    value = mapping.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Mistral 5 config requires numeric {key}, got {value!r}")
    return float(value)


def _require_bool(mapping: Mapping[str, Any], key: str, default: bool | None = None) -> bool:
    if key not in mapping:
        if default is not None:
            return default
        raise ValueError(f"Mistral 5 config requires boolean {key}")
    value = mapping[key]
    if type(value) is not bool:
        raise ValueError(f"Mistral 5 config requires boolean {key}, got {value!r}")
    return value


@dataclass(frozen=True)
class GDPConfig:
    """Gated DeltaProduct linear-attention mixer geometry."""

    n_qk_heads: int
    n_v_heads: int
    qk_head_dim: int
    v_head_dim: int
    conv_kernel_size: int
    output_gate: str
    decay_activation: str
    decay_lower_bound: float | None
    num_householder: int

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GDPConfig:
        decay = raw.get("decay")
        if not isinstance(decay, Mapping):
            raise ValueError("Mistral 5 gdp config requires a decay mapping")
        activation = decay.get("activation")
        if activation != "softplus":
            raise ValueError(f"Unsupported Mistral 5 GDP decay activation: {activation!r}")
        lower_bound = decay.get("lower_bound")
        if lower_bound is not None and (not isinstance(lower_bound, (int, float)) or isinstance(lower_bound, bool)):
            raise ValueError(f"Invalid Mistral 5 GDP decay lower_bound: {lower_bound!r}")
        output_gate = raw.get("output_gate")
        if output_gate != "mamba2":
            raise ValueError(f"Unsupported Mistral 5 GDP output_gate: {output_gate!r}")
        cfg = cls(
            n_qk_heads=_require_pos_int(raw, "n_qk_heads"),
            n_v_heads=_require_pos_int(raw, "n_v_heads"),
            qk_head_dim=_require_pos_int(raw, "qk_head_dim"),
            v_head_dim=_require_pos_int(raw, "v_head_dim"),
            conv_kernel_size=_require_pos_int(raw, "conv_kernel_size"),
            output_gate=output_gate,
            decay_activation=activation,
            decay_lower_bound=None if lower_bound is None else float(lower_bound),
            num_householder=_require_pos_int(raw, "num_householder"),
        )
        if cfg.n_qk_heads != cfg.n_v_heads:
            raise ValueError(f"Mistral 5 GDP expects equal QK and V heads, got {cfg.n_qk_heads} vs {cfg.n_v_heads}")
        return cfg

    @property
    def q_dim(self) -> int:
        return self.n_qk_heads * self.qk_head_dim

    @property
    def k_dim(self) -> int:
        return self.n_qk_heads * self.num_householder * self.qk_head_dim

    @property
    def v_dim(self) -> int:
        return self.n_v_heads * self.num_householder * self.v_head_dim

    @property
    def output_dim(self) -> int:
        return self.n_v_heads * self.v_head_dim

    @property
    def conv_dim(self) -> int:
        return self.q_dim + self.k_dim + self.v_dim

    @property
    def decay_dim(self) -> int:
        return self.n_v_heads

    @property
    def beta_dim(self) -> int:
        return self.n_v_heads * self.num_householder


@dataclass(frozen=True)
class DSAConfig:
    """Dynamic Sparse Attention lightning indexer and KV-cache settings."""

    topk: int
    n_heads: int
    head_dim: int
    rope_head_dim: int
    match_nope: bool
    ssmax_scaling: bool
    norm_eps: float
    sharing: tuple[str, ...] | None
    fp8_indexer: bool
    fp8_kv_cache: bool

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DSAConfig:
        raw_sharing = raw.get("sharing")
        sharing: tuple[str, ...] | None
        if raw_sharing is None:
            sharing = None
        elif isinstance(raw_sharing, str):
            sharing = tuple(part.strip() for part in raw_sharing.split(","))
        elif isinstance(raw_sharing, (list, tuple)):
            sharing = tuple(str(part).strip() for part in raw_sharing)
        else:
            raise ValueError(f"Invalid Mistral 5 dsa.sharing value: {raw_sharing!r}")
        if sharing is not None and any(mode not in ("off", "full", "shared") for mode in sharing):
            raise ValueError(f"Unsupported Mistral 5 dsa.sharing mode in {sharing!r}")
        return cls(
            topk=_require_pos_int(raw, "topk"),
            n_heads=_require_pos_int(raw, "n_heads"),
            head_dim=_require_pos_int(raw, "head_dim"),
            rope_head_dim=_require_nonneg_int(raw, "rope_head_dim"),
            match_nope=_require_bool(raw, "match_nope", default=True),
            ssmax_scaling=_require_bool(raw, "ssmax_scaling", default=False),
            norm_eps=_require_float(raw, "norm_eps"),
            sharing=sharing,
            fp8_indexer=_require_bool(raw, "fp8_indexer", default=True),
            fp8_kv_cache=_require_bool(raw, "fp8_kv_cache", default=True),
        )

    @property
    def weights_scale(self) -> float:
        return (self.head_dim**-0.5) * (self.n_heads**-0.5)


@dataclass(frozen=True)
class MoEConfig:
    """Shortcut latent Mixture-of-Experts geometry and routing parameters."""

    num_experts: int
    num_experts_per_tok: int
    num_expert_groups: int
    num_expert_groups_per_tok: int
    routed_scale: float
    expert_hidden_dim: int
    num_shared_experts: int
    expert_latent_dim: int
    expert_latent_rms_norm: bool
    shortcut_moe_pos1: bool
    experts_fake_quant: str | None
    renorm_strategy: str
    use_load_balancing_bias: bool
    router_bias_space: str
    route_every_n: int
    first_k_dense_replace: int

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MoEConfig:
        renorm = raw.get("renorm_strategy")
        if renorm != "NORMALIZED_SIGMOID":
            raise ValueError(f"Unsupported Mistral 5 MoE renorm_strategy: {renorm!r}")
        bias_space = raw.get("router_bias_space", "score")
        if bias_space not in ("score", "logit"):
            raise ValueError(f"Unsupported Mistral 5 MoE router_bias_space: {bias_space!r}")
        cfg = cls(
            num_experts=_require_pos_int(raw, "num_experts"),
            num_experts_per_tok=_require_pos_int(raw, "num_experts_per_tok"),
            num_expert_groups=_require_pos_int(raw, "num_expert_groups"),
            num_expert_groups_per_tok=_require_pos_int(raw, "num_expert_groups_per_tok"),
            routed_scale=_require_float(raw, "routed_scale"),
            expert_hidden_dim=_require_pos_int(raw, "expert_hidden_dim"),
            num_shared_experts=_require_nonneg_int(raw, "num_shared_experts"),
            expert_latent_dim=_require_pos_int(raw, "expert_latent_dim"),
            expert_latent_rms_norm=_require_bool(raw, "expert_latent_rms_norm", default=True),
            shortcut_moe_pos1=_require_bool(raw, "shortcut_moe_pos1", default=True),
            experts_fake_quant=raw.get("experts_fake_quant"),
            renorm_strategy=renorm,
            use_load_balancing_bias=_require_bool(raw, "use_load_balancing_bias", default=True),
            router_bias_space=bias_space,
            route_every_n=_require_pos_int(raw, "route_every_n"),
            first_k_dense_replace=_require_nonneg_int(raw, "first_k_dense_replace"),
        )
        if cfg.num_experts_per_tok > cfg.num_experts:
            raise ValueError("Mistral 5 MoE num_experts_per_tok must not exceed num_experts")
        return cfg

    @property
    def shared_intermediate_dim(self) -> int:
        return self.expert_hidden_dim * self.num_shared_experts


@dataclass(frozen=True)
class WideResidualConfig:
    """Multi-stream static-logit wide residual configuration."""

    num_residuals: int
    wide_embedding: bool
    write_init_scale: float
    retention_init: float
    max_forget: float

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> WideResidualConfig:
        wr = raw.get("wide_residual") if "wide_residual" in raw else raw
        if not isinstance(wr, Mapping):
            raise ValueError("Mistral 5 residual config requires a wide_residual mapping")
        retention = wr.get("retention")
        if not isinstance(retention, Mapping):
            raise ValueError("Mistral 5 wide_residual config requires a retention mapping")
        cfg = cls(
            num_residuals=_require_pos_int(wr, "num_residuals"),
            wide_embedding=_require_bool(wr, "wide_embedding", default=False),
            write_init_scale=_require_float(wr, "write_init_scale"),
            retention_init=_require_float(retention, "init"),
            max_forget=_require_float(retention, "max_forget"),
        )
        if cfg.wide_embedding:
            raise ValueError("Mistral 5 wide_embedding=True is not supported")
        return cfg


@dataclass(frozen=True)
class QuantizationConfig:
    """Checkpoint quantization declaration for MXFP8 linears and packed MXFP4 experts."""

    qscheme_act: str
    qformat_act: str
    qdynamic_act: bool
    qscheme_weight: str
    qformat_weight: str
    use_ue8m0_for_qscales: bool
    block_size_out: int
    block_size_in: int
    quantize_kv_a: bool
    quantize_attn_projections: bool
    quantize_indexer_q_projection: bool
    pack_mxfp4_routed_experts: bool

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        converted: Mapping[str, Any] | None = None,
    ) -> QuantizationConfig:
        cfg = cls(
            qscheme_act=str(raw.get("qscheme_act", "BLOCK")),
            qformat_act=str(raw.get("qformat_act", "fp8_e4m3")),
            qdynamic_act=_require_bool(raw, "qdynamic_act", default=True),
            qscheme_weight=str(raw["qscheme_weight"]),
            qformat_weight=str(raw["qformat_weight"]),
            use_ue8m0_for_qscales=_require_bool(raw, "use_ue8m0_for_qscales"),
            block_size_out=_require_pos_int(raw, "block_size_out"),
            block_size_in=_require_pos_int(raw, "block_size_in"),
            quantize_kv_a=_require_bool(raw, "quantize_kv_a", default=False),
            quantize_attn_projections=_require_bool(raw, "quantize_attn_projections", default=True),
            quantize_indexer_q_projection=_require_bool(raw, "quantize_indexer_q_projection", default=True),
            pack_mxfp4_routed_experts=bool((converted or {}).get("PackMxfp4RoutedExperts", False)),
        )
        if (
            cfg.qscheme_act != "BLOCK"
            or cfg.qformat_act != "fp8_e4m3"
            or cfg.qdynamic_act is not True
            or cfg.qscheme_weight != "BLOCK"
            or cfg.qformat_weight != "fp8_e4m3"
            or not cfg.use_ue8m0_for_qscales
            or cfg.block_size_out != 1
            or cfg.block_size_in != 32
        ):
            raise ValueError(f"Unsupported Mistral 5 linear quantization configuration: {cfg!r}")
        return cfg


@dataclass(frozen=True)
class PixtralVisionConfig:
    """Pixtral vision encoder and patch-merge multimodal adapter geometry."""

    image_token_id: int
    image_break_token_id: int
    image_end_token_id: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    mm_projector_id: str
    spatial_merge_size: int
    hidden_size: int
    num_channels: int
    image_size: int
    max_image_size: int
    patch_size: int
    rope_theta: float
    add_pre_mm_projector_layer_norm: bool
    adapter_bias: bool
    projector_gelu_tanh_approximate: bool

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PixtralVisionConfig:
        return cls(
            image_token_id=_require_nonneg_int(raw, "image_token_id"),
            image_break_token_id=_require_nonneg_int(raw, "image_break_token_id"),
            image_end_token_id=_require_nonneg_int(raw, "image_end_token_id"),
            intermediate_size=_require_pos_int(raw, "intermediate_size"),
            num_hidden_layers=_require_pos_int(raw, "num_hidden_layers"),
            num_attention_heads=_require_pos_int(raw, "num_attention_heads"),
            mm_projector_id=str(raw["mm_projector_id"]),
            spatial_merge_size=_require_pos_int(raw, "spatial_merge_size"),
            hidden_size=_require_pos_int(raw, "hidden_size"),
            num_channels=_require_pos_int(raw, "num_channels"),
            image_size=_require_pos_int(raw, "image_size"),
            max_image_size=_require_pos_int(raw, "max_image_size"),
            patch_size=_require_pos_int(raw, "patch_size"),
            rope_theta=_require_float(raw, "rope_theta"),
            add_pre_mm_projector_layer_norm=_require_bool(raw, "add_pre_mm_projector_layer_norm", default=True),
            adapter_bias=_require_bool(raw, "adapter_bias", default=False),
            projector_gelu_tanh_approximate=_require_bool(raw, "projector_gelu_tanh_approximate", default=True),
        )


@dataclass(frozen=True)
class MTPConfig:
    """Multi-token prediction speculative drafter configuration."""

    n_layers: int
    depth: int
    target_activation_layers: str
    norm_strategy: str
    is_moe: bool
    nope: str | None
    shortcut_moe: bool
    dsa: DSAConfig | None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MTPConfig:
        norm_strategy = str(raw.get("norm_strategy", "megatron"))
        if norm_strategy not in ("megatron", "eagle"):
            raise ValueError(f"Unsupported Mistral 5 MTP norm_strategy: {norm_strategy!r}")
        raw_dsa = raw.get("dsa")
        return cls(
            n_layers=_require_pos_int(raw, "n_layers"),
            depth=_require_pos_int(raw, "depth"),
            target_activation_layers=str(raw.get("target_activation_layers", "-1")),
            norm_strategy=norm_strategy,
            is_moe=_require_bool(raw, "is_moe", default=True),
            nope=raw.get("nope"),
            shortcut_moe=_require_bool(raw, "shortcut_moe", default=False),
            dsa=None if raw_dsa is None else DSAConfig.from_dict(raw_dsa),
        )


@dataclass(frozen=True)
class FusedBlockSpec:
    """One fused decoder block pairing a mixer with an optional FFN or shortcut MoE.

    In Mistral's consolidated Megatron-numbered safetensors layout:
    - Mixer tensors always reside under ``layers.<mixer_sublayer_idx>.*``.
    - Dense FFN tensors (``ffn_type == "dense_ffn"``) reside under
      ``layers.<ffn_sublayer_idx>.*`` (``mixer_sublayer_idx + 1``).
    - Shortcut MoE tensors (``ffn_type == "moe"``) reside under the paired
      mixer's layer index ``layers.<mixer_sublayer_idx>.*``; sublayer
      ``ffn_sublayer_idx`` holds no checkpoint tensors.
    """

    block_idx: int
    mixer_sublayer_idx: int
    ffn_sublayer_idx: int | None
    ffn_weight_layer_idx: int | None
    mixer_type: MixerType
    ffn_type: FFNType
    use_sparse: bool
    has_indexer: bool
    has_shortcut_moe: bool

    @property
    def is_gdp(self) -> bool:
        return self.mixer_type == "gdp"

    @property
    def is_sparse_mqa(self) -> bool:
        return self.mixer_type == "sparse_mqa"

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != "none"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def is_dense_ffn(self) -> bool:
        return self.ffn_type == "dense_ffn"

    @property
    def mixer_prefix(self) -> str:
        return f"layers.{self.mixer_sublayer_idx}"

    @property
    def ffn_prefix(self) -> str | None:
        return None if self.ffn_weight_layer_idx is None else f"layers.{self.ffn_weight_layer_idx}"


def _build_fused_blocks(
    pattern: str,
    dsa: DSAConfig,
    moe: MoEConfig,
) -> tuple[FusedBlockSpec, ...]:
    """Decode ``hybrid_layer_pattern`` and ``dsa.sharing`` into fused block specs."""
    if dsa.sharing is not None and len(dsa.sharing) != len(pattern):
        raise ValueError(
            f"dsa.sharing length {len(dsa.sharing)} differs from hybrid_layer_pattern length {len(pattern)}"
        )
    parse_hybrid_layer_pattern(pattern)

    specs: list[FusedBlockSpec] = []
    pos = 0
    block_idx = 0
    while pos < len(pattern):
        mixer_symbol = pattern[pos]
        if mixer_symbol not in _MIXER_SYMBOLS:
            raise ValueError(f"Expected mixer symbol at sublayer {pos}, got {mixer_symbol!r}")
        mixer_type = _MIXER_SYMBOLS[mixer_symbol]
        mixer_sublayer_idx = pos
        pos += 1

        ffn_type: FFNType = "none"
        ffn_sublayer_idx: int | None = None
        ffn_weight_layer_idx: int | None = None
        if pos < len(pattern) and pattern[pos] in _FFN_SYMBOLS:
            ffn_type = _FFN_SYMBOLS[pattern[pos]]
            ffn_sublayer_idx = pos
            ffn_weight_layer_idx = mixer_sublayer_idx if ffn_type == "moe" else ffn_sublayer_idx
            pos += 1

        if mixer_type == "sparse_mqa":
            if dsa.sharing is not None:
                mode = dsa.sharing[mixer_sublayer_idx]
                use_sparse = mode in ("full", "shared")
                has_indexer = mode == "full"
            else:
                use_sparse = True
                has_indexer = True
        else:
            if dsa.sharing is not None and dsa.sharing[mixer_sublayer_idx] != "off":
                raise ValueError(
                    f"GDP sublayer {mixer_sublayer_idx} cannot declare dsa.sharing={dsa.sharing[mixer_sublayer_idx]!r}"
                )
            use_sparse = False
            has_indexer = False

        specs.append(
            FusedBlockSpec(
                block_idx=block_idx,
                mixer_sublayer_idx=mixer_sublayer_idx,
                ffn_sublayer_idx=ffn_sublayer_idx,
                ffn_weight_layer_idx=ffn_weight_layer_idx,
                mixer_type=mixer_type,
                ffn_type=ffn_type,
                use_sparse=use_sparse,
                has_indexer=has_indexer,
                has_shortcut_moe=(ffn_type == "moe" and moe.shortcut_moe_pos1),
            )
        )
        block_idx += 1
    return tuple(specs)


@dataclass(frozen=True)
class Mistral5Config:
    """Complete typed configuration parsed from Mistral 5 ``params.json``."""

    dim: int
    n_layers: int
    head_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    rope_theta: float
    norm_eps: float
    vocab_size: int
    tied_embeddings: bool
    max_position_embeddings: int
    nope: str | None
    hybrid_layer_pattern: str
    layer_naming_convention: str
    ffn_type: str
    squared_relu_tanh_clamp_scale: float
    unemb_logits_in_fp32: bool
    gdp: GDPConfig
    dsa: DSAConfig
    moe: MoEConfig
    wide_residual: WideResidualConfig
    quantization: QuantizationConfig | None
    vision: PixtralVisionConfig | None
    mtp: MTPConfig | None
    blocks: tuple[FusedBlockSpec, ...]
    pack_mxfp4_routed_experts: bool = False
    pruned_expert_hidden_dims: Mapping[int, int] = MappingProxyType({})

    @classmethod
    def load(cls, snapshot: str | Path) -> Mistral5Config:
        path = Path(snapshot)
        params_path = path / "params.json" if path.is_dir() else path
        return cls.from_dict(json.loads(params_path.read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Mistral5Config:
        pattern = raw.get("hybrid_layer_pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("Mistral 5 params.json requires a nonempty hybrid_layer_pattern")
        n_layers = _require_pos_int(raw, "n_layers")
        if len(pattern) != n_layers:
            raise ValueError(
                f"hybrid_layer_pattern length {len(pattern)} disagrees with n_layers={n_layers}"
            )
        ffn_type = str(raw.get("ffn_type", ""))
        if ffn_type != "squared_relu":
            raise ValueError(f"Unsupported Mistral 5 ffn_type: {ffn_type!r}")
        naming = str(raw.get("layer_naming_convention", "megatron"))
        if naming != "megatron":
            raise ValueError(f"Unsupported Mistral 5 layer_naming_convention: {naming!r}")
        if raw.get("nope") != "nope":
            raise ValueError(f"Mistral 5 requires NoPE attention ('nope'), got {raw.get('nope')!r}")
        if raw.get("tied_embeddings", False) is not False:
            raise ValueError("Mistral 5 tied_embeddings=True is not supported")

        gdp = GDPConfig.from_dict(raw["gdp"])
        dsa = DSAConfig.from_dict(raw["dsa"])
        moe = MoEConfig.from_dict(raw["moe"])
        wide_residual = WideResidualConfig.from_dict(raw["residual"])
        converted_raw = raw.get("converted")
        pack_mxfp4_routed_experts = bool(
            converted_raw.get("PackMxfp4RoutedExperts", False)
            if isinstance(converted_raw, Mapping)
            else False
        )
        quant_raw = raw.get("quantization")
        quantization = (
            None
            if quant_raw is None
            else QuantizationConfig.from_dict(quant_raw, converted=converted_raw)
        )
        vision_raw = raw.get("vision_encoder")
        vision = None if vision_raw is None else PixtralVisionConfig.from_dict(vision_raw)
        mtp_raw = raw.get("mtp")
        mtp = None if mtp_raw is None else MTPConfig.from_dict(mtp_raw)
        blocks = _build_fused_blocks(pattern, dsa, moe)
        pruned_raw = raw.get("mxfp4_pruned_experts")
        pruned_expert_hidden_dims: dict[int, int] = {}
        if pruned_raw is not None:
            if not isinstance(pruned_raw, Mapping):
                raise ValueError("Mistral 5 mxfp4_pruned_experts must be a mapping")
            if pruned_raw.get("format") != "ml5_mxfp4_pruned_v1":
                raise ValueError(
                    f"Unsupported mxfp4_pruned_experts.format: {pruned_raw.get('format')!r}"
                )
            blocks_raw = pruned_raw.get("blocks")
            if not isinstance(blocks_raw, Mapping) or not blocks_raw:
                raise ValueError("mxfp4_pruned_experts.blocks must be a nonempty mapping")
            for raw_bid, buckets in blocks_raw.items():
                if not isinstance(raw_bid, str) or not raw_bid.isdigit():
                    raise ValueError(f"Invalid pruned block key: {raw_bid!r}")
                bid = int(raw_bid)
                if not (0 <= bid < len(blocks)) or not blocks[bid].is_moe:
                    raise ValueError(
                        f"mxfp4_pruned_experts block {bid} does not refer to a trunk MoE block"
                    )
                if (
                    not isinstance(buckets, list)
                    or len(buckets) != 1
                    or not isinstance(buckets[0], list)
                    or len(buckets[0]) != 2
                ):
                    raise ValueError(
                        f"Unsupported pruned bucket spec for block {bid}: {buckets!r}"
                    )
                b_experts, b_width = buckets[0]
                if type(b_experts) is not int or b_experts != moe.num_experts:
                    raise ValueError(
                        f"mxfp4_pruned_experts block {bid} expert count {b_experts!r} "
                        f"does not match moe.num_experts={moe.num_experts}"
                    )
                if (
                    type(b_width) is not int
                    or not (0 < b_width <= moe.expert_hidden_dim)
                    or b_width % 128 != 0
                ):
                    raise ValueError(
                        f"mxfp4_pruned_experts block {bid} width {b_width!r} must be a positive "
                        f"multiple of 128 <= moe.expert_hidden_dim={moe.expert_hidden_dim}"
                    )
                pruned_expert_hidden_dims[bid] = b_width

        cfg = cls(
            dim=_require_pos_int(raw, "dim"),
            n_layers=n_layers,
            head_dim=_require_pos_int(raw, "head_dim"),
            hidden_dim=_require_pos_int(raw, "hidden_dim"),
            n_heads=_require_pos_int(raw, "n_heads"),
            n_kv_heads=_require_pos_int(raw, "n_kv_heads"),
            rope_theta=_require_float(raw, "rope_theta"),
            norm_eps=_require_float(raw, "norm_eps"),
            vocab_size=_require_pos_int(raw, "vocab_size"),
            tied_embeddings=_require_bool(raw, "tied_embeddings", default=False),
            max_position_embeddings=_require_pos_int(raw, "max_position_embeddings"),
            nope=raw.get("nope"),
            hybrid_layer_pattern=pattern,
            layer_naming_convention=naming,
            ffn_type=ffn_type,
            squared_relu_tanh_clamp_scale=_require_float(raw, "squared_relu_tanh_clamp_scale"),
            unemb_logits_in_fp32=_require_bool(raw, "unemb_logits_in_fp32", default=True),
            gdp=gdp,
            dsa=dsa,
            moe=moe,
            wide_residual=wide_residual,
            quantization=quantization,
            vision=vision,
            mtp=mtp,
            blocks=blocks,
            pack_mxfp4_routed_experts=pack_mxfp4_routed_experts,
            pruned_expert_hidden_dims=MappingProxyType(pruned_expert_hidden_dims),
        )
        if cfg.n_kv_heads != 1:
            raise ValueError(f"Mistral 5 sparse MQA requires n_kv_heads=1, got {cfg.n_kv_heads}")
        return cfg

    @property
    def hidden_size(self) -> int:
        return self.dim

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)

    @property
    def num_gdp_blocks(self) -> int:
        return sum(block.is_gdp for block in self.blocks)

    @property
    def num_sparse_mqa_blocks(self) -> int:
        return sum(block.is_sparse_mqa for block in self.blocks)

    @property
    def num_moe_blocks(self) -> int:
        return sum(block.is_moe for block in self.blocks)

    @property
    def num_dense_ffn_blocks(self) -> int:
        return sum(block.is_dense_ffn for block in self.blocks)

    def sublayer_to_block(self) -> list[int]:
        """Map each pattern sublayer index ``0..n_layers-1`` to its fused block index."""
        return blocks_of_sublayers(self.hybrid_layer_pattern)

    def local_q_heads(self, shard: TensorParallelShard | None = None) -> int:
        world = 1 if shard is None else shard.world_size
        return self.n_heads // world

    def local_gdp_qk_heads(self, shard: TensorParallelShard | None = None) -> int:
        world = 1 if shard is None else shard.world_size
        return self.gdp.n_qk_heads // world

    def local_gdp_v_heads(self, shard: TensorParallelShard | None = None) -> int:
        world = 1 if shard is None else shard.world_size
        return self.gdp.n_v_heads // world

    def local_dense_intermediate(self, shard: TensorParallelShard | None = None) -> int:
        world = 1 if shard is None else shard.world_size
        return self.hidden_dim // world

    def local_shared_intermediate(self, shard: TensorParallelShard | None = None) -> int:
        world = 1 if shard is None else shard.world_size
        return self.moe.shared_intermediate_dim // world

    def expert_hidden_dim_for_block(self, block_idx: int | None) -> int:
        if block_idx is None:
            return self.moe.expert_hidden_dim
        return self.pruned_expert_hidden_dims.get(block_idx, self.moe.expert_hidden_dim)

    def partition_routed_experts(
        self,
        block_idx: int | None,
        shard: TensorParallelShard | None = None,
        *,
        expert_hidden_dim: int | None = None,
    ) -> tuple[int, int, int]:
        """Return ``(first, last, valid)`` routed expert bounds for one TP shard.

        Unpruned checkpoints whose width divides ``world_size * 128`` keep exact
        128-row sharding (preserving baseline Flash TP8 8x896 balance). Pruned
        heterogeneous-width checkpoints use 256-row ``padded_partition``.
        """
        active_shard = TensorParallelShard(0, 1) if shard is None else shard
        inter = self.expert_hidden_dim_for_block(block_idx) if expert_hidden_dim is None else expert_hidden_dim
        if not self.pruned_expert_hidden_dims and inter % (active_shard.world_size * 128) == 0:
            first, last = active_shard.partition(inter, alignment=128)
        elif inter % (active_shard.world_size * 256) == 0:
            first, last = active_shard.partition(inter, alignment=256)
        elif inter % 128 == 0:
            first, last = active_shard.padded_partition(inter, alignment=256)
        else:
            raise ValueError(
                f"expert_hidden_dim={inter} must be divisible by 128 for MXFP4 TP sharding"
            )
        valid = max(0, min(last, inter) - first)
        return first, last, valid

    def local_expert_intermediate_for_block(
        self, block_idx: int | None, shard: TensorParallelShard | None = None
    ) -> int:
        first, last, _ = self.partition_routed_experts(block_idx, shard)
        return last - first

    def local_vocab_size(self, shard: TensorParallelShard | None = None) -> int:
        world = 1 if shard is None else shard.world_size
        return self.vocab_size // world

    def validate_shard(self, shard: TensorParallelShard) -> None:
        """Verify that every TP-sharded dimension divides evenly with required block alignment."""
        world = shard.world_size
        if world < 1:
            raise ValueError(f"Tensor-parallel world size must be positive, got {world}")
        checks = (
            (self.vocab_size, 1, "vocab_size"),
            (self.n_heads, 1, "n_heads"),
            (self.gdp.n_qk_heads, 1, "gdp.n_qk_heads"),
            (self.gdp.n_v_heads, 1, "gdp.n_v_heads"),
            (self.hidden_dim, 32, "hidden_dim"),
            (self.moe.shared_intermediate_dim, 32, "moe.shared_intermediate_dim"),
            (self.moe.expert_hidden_dim, 128, "moe.expert_hidden_dim"),
            (2 * self.dim, 32, "mtp_linear input width"),
        )
        for total, align, label in checks:
            if total % world or (total // world) % align:
                raise ValueError(
                    f"Mistral 5 {label}={total} does not divide into {align}-aligned shards across TP={world}"
                )

    def _add_mxfp8_linear_spec(
        self,
        specs: dict[str, tuple[str, tuple[int, ...]]],
        prefix: str,
        out_dim: int,
        in_dim: int,
    ) -> None:
        specs[f"{prefix}.weight"] = ("BF16", (out_dim, in_dim))
        if self.quantization is not None:
            specs[f"{prefix}.qscale_weight"] = ("F32", (out_dim, in_dim // self.quantization.block_size_in))

    def _add_sparse_mqa_spec(
        self,
        specs: dict[str, tuple[str, tuple[int, ...]]],
        prefix: str,
        *,
        has_indexer: bool,
        dsa: DSAConfig,
    ) -> None:
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        if self.quantization is not None and self.quantization.quantize_attn_projections:
            self._add_mxfp8_linear_spec(specs, f"{prefix}.attention.wq", q_dim, self.dim)
            self._add_mxfp8_linear_spec(specs, f"{prefix}.attention.wk", kv_dim, self.dim)
            self._add_mxfp8_linear_spec(specs, f"{prefix}.attention.wv", kv_dim, self.dim)
            self._add_mxfp8_linear_spec(specs, f"{prefix}.attention.wo", self.dim, q_dim)
        else:
            specs[f"{prefix}.attention.wq.weight"] = ("BF16", (q_dim, self.dim))
            specs[f"{prefix}.attention.wk.weight"] = ("BF16", (kv_dim, self.dim))
            specs[f"{prefix}.attention.wv.weight"] = ("BF16", (kv_dim, self.dim))
            specs[f"{prefix}.attention.wo.weight"] = ("BF16", (self.dim, q_dim))
        if has_indexer:
            idx_prefix = f"{prefix}.attention.indexer"
            specs[f"{idx_prefix}.q_input_norm.weight"] = ("BF16", (self.dim,))
            specs[f"{idx_prefix}.q_input_norm.bias"] = ("BF16", (self.dim,))
            specs[f"{idx_prefix}.k_norm.weight"] = ("BF16", (dsa.head_dim,))
            specs[f"{idx_prefix}.k_norm.bias"] = ("BF16", (dsa.head_dim,))
            specs[f"{idx_prefix}.wk.weight"] = ("BF16", (dsa.head_dim, self.dim))
            specs[f"{idx_prefix}.weights_proj.weight"] = ("BF16", (dsa.n_heads, self.dim))
            if self.quantization is not None and self.quantization.quantize_indexer_q_projection:
                self._add_mxfp8_linear_spec(
                    specs, f"{idx_prefix}.wq_b", dsa.n_heads * dsa.head_dim, self.dim
                )
            else:
                specs[f"{idx_prefix}.wq_b.weight"] = ("BF16", (dsa.n_heads * dsa.head_dim, self.dim))

    def _add_moe_spec(
        self,
        specs: dict[str, tuple[str, tuple[int, ...]]],
        prefix: str,
        *,
        with_wide_residual: bool,
        with_shortcut: bool,
        expert_hidden_dim: int | None = None,
    ) -> None:
        moe = self.moe
        expert_inter = moe.expert_hidden_dim if expert_hidden_dim is None else expert_hidden_dim
        specs[f"{prefix}.ffn_norm.weight"] = ("BF16", (self.dim,))
        if with_wide_residual:
            n_res = self.wide_residual.num_residuals
            specs[f"{prefix}.ffn_connection.reader.read_logit"] = ("BF16", (n_res,))
            specs[f"{prefix}.ffn_connection.writer.write_logit"] = ("BF16", (n_res,))
            specs[f"{prefix}.ffn_connection.writer.discount.retention_logit"] = ("BF16", (n_res,))
            if with_shortcut:
                specs[f"{prefix}.shortcut_moe_reader.read_logit"] = ("BF16", (n_res,))
        if with_shortcut:
            specs[f"{prefix}.shortcut_moe_pre_norm.weight"] = ("BF16", (self.dim,))
        specs[f"{prefix}.gate.weight"] = ("BF16", (moe.num_experts, self.dim))
        if moe.use_load_balancing_bias:
            specs[f"{prefix}.router_biases"] = ("F32", (moe.num_experts,))
        specs[f"{prefix}.routed_expert_down_proj.weight"] = ("BF16", (moe.expert_latent_dim, self.dim))
        if moe.expert_latent_rms_norm:
            specs[f"{prefix}.routed_expert_norm.weight"] = ("BF16", (moe.expert_latent_dim,))
        specs[f"{prefix}.routed_expert_up_proj.weight"] = ("BF16", (self.dim, moe.expert_latent_dim))
        self._add_mxfp8_linear_spec(
            specs, f"{prefix}.shared_experts.w1", moe.shared_intermediate_dim, self.dim
        )
        self._add_mxfp8_linear_spec(
            specs, f"{prefix}.shared_experts.w2", self.dim, moe.shared_intermediate_dim
        )
        packed = self.pack_mxfp4_routed_experts or (
            self.quantization is not None and self.quantization.pack_mxfp4_routed_experts
        )
        for e in range(moe.num_experts):
            ep = f"{prefix}.experts.{e}"
            if packed:
                specs[f"{ep}.w1.weight"] = ("U8", (expert_inter, moe.expert_latent_dim // 2))
                specs[f"{ep}.w1.weight_scale"] = ("U8", (expert_inter, moe.expert_latent_dim // 32))
                specs[f"{ep}.w2.weight"] = ("U8", (moe.expert_latent_dim, expert_inter // 2))
                specs[f"{ep}.w2.weight_scale"] = ("U8", (moe.expert_latent_dim, expert_inter // 32))
            else:
                specs[f"{ep}.w1.weight"] = ("BF16", (expert_inter, moe.expert_latent_dim))
                specs[f"{ep}.w2.weight"] = ("BF16", (moe.expert_latent_dim, expert_inter))

    def expected_backbone_tensors(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Return expected ``name -> (dtype, shape)`` for every text backbone tensor."""
        n_res = self.wide_residual.num_residuals
        specs: dict[str, tuple[str, tuple[int, ...]]] = {
            "tok_embeddings.weight": ("BF16", (self.vocab_size, self.dim)),
            "norm.weight": ("BF16", (self.dim,)),
            "output.weight": ("BF16", (self.vocab_size, self.dim)),
            "wide_residual_readout.read_logit": ("BF16", (n_res,)),
        }
        gdp = self.gdp
        for block in self.blocks:
            mp = block.mixer_prefix
            specs[f"{mp}.attention_norm.weight"] = ("BF16", (self.dim,))
            specs[f"{mp}.attention_connection.reader.read_logit"] = ("BF16", (n_res,))
            specs[f"{mp}.attention_connection.writer.write_logit"] = ("BF16", (n_res,))
            specs[f"{mp}.attention_connection.writer.discount.retention_logit"] = ("BF16", (n_res,))

            if block.is_gdp:
                specs[f"{mp}.attention.wq.weight"] = ("BF16", (gdp.q_dim, self.dim))
                specs[f"{mp}.attention.wk.weight"] = ("BF16", (gdp.k_dim, self.dim))
                specs[f"{mp}.attention.wv.weight"] = ("BF16", (gdp.v_dim, self.dim))
                specs[f"{mp}.attention.wo_gate.weight"] = ("BF16", (gdp.output_dim, self.dim))
                specs[f"{mp}.attention.w_decay.weight"] = ("BF16", (gdp.decay_dim, self.dim))
                specs[f"{mp}.attention.w_beta.weight"] = ("BF16", (gdp.beta_dim, self.dim))
                specs[f"{mp}.attention.wo.weight"] = ("BF16", (self.dim, gdp.output_dim))
                specs[f"{mp}.attention.q_conv1d.weight"] = ("BF16", (gdp.q_dim, gdp.conv_kernel_size))
                specs[f"{mp}.attention.k_conv1d.weight"] = ("BF16", (gdp.k_dim, gdp.conv_kernel_size))
                specs[f"{mp}.attention.v_conv1d.weight"] = ("BF16", (gdp.v_dim, gdp.conv_kernel_size))
                specs[f"{mp}.attention.decay.A_log"] = ("BF16", (gdp.n_v_heads,))
                specs[f"{mp}.attention.decay.dt_bias"] = ("BF16", (gdp.n_v_heads,))
                specs[f"{mp}.attention.o_norm.weight"] = ("BF16", (gdp.output_dim,))
            else:
                self._add_sparse_mqa_spec(specs, mp, has_indexer=block.has_indexer, dsa=self.dsa)

            if block.is_dense_ffn:
                fp = block.ffn_prefix
                assert fp is not None
                specs[f"{fp}.ffn_norm.weight"] = ("BF16", (self.dim,))
                specs[f"{fp}.ffn_connection.reader.read_logit"] = ("BF16", (n_res,))
                specs[f"{fp}.ffn_connection.writer.write_logit"] = ("BF16", (n_res,))
                specs[f"{fp}.ffn_connection.writer.discount.retention_logit"] = ("BF16", (n_res,))
                self._add_mxfp8_linear_spec(specs, f"{fp}.ffn.ffn.w1", self.hidden_dim, self.dim)
                self._add_mxfp8_linear_spec(specs, f"{fp}.ffn.ffn.w2", self.dim, self.hidden_dim)
            elif block.is_moe:
                fp = block.ffn_prefix
                assert fp is not None
                self._add_moe_spec(
                    specs,
                    fp,
                    with_wide_residual=True,
                    with_shortcut=block.has_shortcut_moe,
                    expert_hidden_dim=self.expert_hidden_dim_for_block(block.block_idx),
                )
        return specs

    def expected_mtp_tensors(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Return expected ``name -> (dtype, shape)`` for every MTP drafter tensor."""
        if self.mtp is None:
            return {}
        mtp = self.mtp
        specs: dict[str, tuple[str, tuple[int, ...]]] = {
            "mtp_norm.weight": ("BF16", (self.dim,)),
        }
        if mtp.norm_strategy == "megatron":
            specs["mtp_norm_e.weight"] = ("BF16", (self.dim,))
            specs["mtp_norm_h.weight"] = ("BF16", (self.dim,))
        self._add_mxfp8_linear_spec(specs, "mtp_linear", self.dim, 2 * self.dim)
        mtp_dsa = mtp.dsa if mtp.dsa is not None else self.dsa
        for layer_idx in range(mtp.n_layers):
            prefix = f"mtp_layers.{layer_idx}"
            specs[f"{prefix}.attention_norm.weight"] = ("BF16", (self.dim,))
            self._add_sparse_mqa_spec(specs, prefix, has_indexer=True, dsa=mtp_dsa)
            if mtp.is_moe:
                self._add_moe_spec(
                    specs, prefix, with_wide_residual=False, with_shortcut=mtp.shortcut_moe
                )
            else:
                specs[f"{prefix}.ffn_norm.weight"] = ("BF16", (self.dim,))
                self._add_mxfp8_linear_spec(specs, f"{prefix}.ffn.ffn.w1", self.hidden_dim, self.dim)
                self._add_mxfp8_linear_spec(specs, f"{prefix}.ffn.ffn.w2", self.dim, self.hidden_dim)
        return specs

    def expected_vision_tensors(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Return expected ``name -> (dtype, shape)`` for every Pixtral vision tensor."""
        if self.vision is None:
            return {}
        v = self.vision
        merge_in = v.hidden_size * (v.spatial_merge_size**2)
        specs: dict[str, tuple[str, tuple[int, ...]]] = {
            "vision_encoder.ln_pre.weight": ("BF16", (v.hidden_size,)),
            "vision_encoder.patch_conv.weight": ("BF16", (v.hidden_size, v.num_channels, v.patch_size, v.patch_size)),
            "patch_merger.merging_layer.weight": ("BF16", (v.hidden_size, merge_in)),
            "vision_language_adapter.w_in.weight": ("BF16", (self.dim, v.hidden_size)),
            "vision_language_adapter.w_out.weight": ("BF16", (self.dim, self.dim)),
        }
        if v.add_pre_mm_projector_layer_norm:
            specs["pre_mm_projector_norm.weight"] = ("BF16", (v.hidden_size,))
        for layer_idx in range(v.num_hidden_layers):
            lp = f"vision_encoder.transformer.layers.{layer_idx}"
            specs[f"{lp}.attention_norm.weight"] = ("BF16", (v.hidden_size,))
            specs[f"{lp}.attention.wq.weight"] = ("BF16", (v.hidden_size, v.hidden_size))
            specs[f"{lp}.attention.wk.weight"] = ("BF16", (v.hidden_size, v.hidden_size))
            specs[f"{lp}.attention.wv.weight"] = ("BF16", (v.hidden_size, v.hidden_size))
            specs[f"{lp}.attention.wo.weight"] = ("BF16", (v.hidden_size, v.hidden_size))
            specs[f"{lp}.ffn_norm.weight"] = ("BF16", (v.hidden_size,))
            specs[f"{lp}.feed_forward.w1.weight"] = ("BF16", (v.intermediate_size, v.hidden_size))
            specs[f"{lp}.feed_forward.w2.weight"] = ("BF16", (v.hidden_size, v.intermediate_size))
            specs[f"{lp}.feed_forward.w3.weight"] = ("BF16", (v.intermediate_size, v.hidden_size))
        return specs

    def expected_checkpoint_tensors(
        self, *, include_mtp: bool = True, include_vision: bool = True
    ) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Return the complete expected checkpoint tensor map."""
        specs = self.expected_backbone_tensors()
        if include_mtp:
            specs.update(self.expected_mtp_tensors())
        if include_vision:
            specs.update(self.expected_vision_tensors())
        return specs


def sharded_embedding_columns(dim: int, world_size: int) -> int | None:
    """Return local column width for 64-aligned TP-sharded embeddings, or ``None`` if replicated."""
    if world_size > 1 and dim % (world_size * 64) == 0:
        return dim // world_size
    return None
