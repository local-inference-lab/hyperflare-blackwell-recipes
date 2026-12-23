# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration, single-format ModelOpt NVFP4 quantization resolution, and KV math for GlmMoeDsa."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
import json
from pathlib import Path
import re

from hyperflare_recipes.components.fp8_indexer import (
    GLM_DSA_INDEX_RECORD_BYTES,
    GLM_DSA_MLA_RECORD_BYTES,
    GLM_DSA_PAGE_TOKENS,
    GlmDsaIndexerSchedule,
    build_glm_dsa_indexer_schedule,
)
from ignition.preparation.quantization import quantized_layers

ARCHITECTURE = "GlmMoeDsaForCausalLM"
MODEL_TYPE = "glm_moe_dsa"
PAGE_TOKENS = GLM_DSA_PAGE_TOKENS
MLA_RECORD_BYTES = GLM_DSA_MLA_RECORD_BYTES
INDEX_RECORD_BYTES = GLM_DSA_INDEX_RECORD_BYTES


def matches_modelopt_ignore(prefix: str, ignore_patterns: Iterable[str]) -> bool:
    """Return True if ``prefix`` (e.g. ``model.layers.3.mlp.gate``) matches any ModelOpt ignore rule."""
    weight_name = f"{prefix}.weight"
    for raw in ignore_patterns:
        if not isinstance(raw, str) or not raw:
            continue
        pat = raw.strip()
        if pat.startswith("re:"):
            regex = pat[3:]
            if re.search(regex, prefix) or re.search(regex, weight_name):
                return True
            continue
        if pat == prefix or pat == weight_name:
            return True
        if pat.endswith(".weight") and pat[:-7] == prefix:
            return True
        if fnmatchcase(prefix, pat) or fnmatchcase(weight_name, pat):
            return True
        # Bare submodule suffix (e.g. "lm_head", "mlp.gate", "self_attn.indexer")
        if "*" not in pat and "?" not in pat and "[" not in pat:
            if prefix.endswith("." + pat) or f".{pat}." in f".{prefix}.":
                return True
    return False


# Modules in GlmMoeDsaForCausalLM that are never quantized even if omitted from ignore:
# embeddings, RMSNorm/LayerNorm vectors, router gates, and MTP fusion projections.
_ALWAYS_UNQUANTIZED_PATTERNS = (
    "model.embed_tokens",
    "model.norm",
    "*layernorm*",
    "*.k_norm",
    "*.mlp.gate",
    "*.eh_proj",
    "*.enorm",
    "*.hnorm",
    "*.shared_head.norm",
    "*.shared_head.head",
)


class SingleFormatQuantizedLayers(Mapping[str, dict]):
    """Mapping adapter for single-format ModelOpt ``quant_algo == "NVFP4"`` + ``ignore`` configs.

    Compatible with ``ignition.preparation.quantization.{linear_format,projection_group_format,expert_format}``
    without requiring a per-layer ``quantized_layers`` dictionary in ``config.json``.
    """

    def __init__(
        self,
        *,
        quant_algo: str = "NVFP4",
        group_size: int = 16,
        ignore: Iterable[str] = (),
        known_prefixes: Iterable[str] | None = None,
    ):
        if quant_algo not in ("NVFP4", "W4A16_NVFP4"):
            raise ValueError(f"unsupported single-format ModelOpt quant_algo: {quant_algo!r}")
        if int(group_size) != 16:
            raise ValueError(f"NVFP4 requires group_size == 16, got {group_size!r}")
        self.quant_algo = quant_algo
        self.group_size = 16
        self.ignore = tuple(dict.fromkeys((*_ALWAYS_UNQUANTIZED_PATTERNS, *(str(p) for p in ignore))))
        self._entry = {"quant_algo": self.quant_algo, "group_size": self.group_size}
        self._known = (
            None
            if known_prefixes is None
            else frozenset(p for p in known_prefixes if not matches_modelopt_ignore(p, self.ignore))
        )

    def is_quantized(self, prefix: str) -> bool:
        if not isinstance(prefix, str) or not prefix:
            return False
        if matches_modelopt_ignore(prefix, self.ignore):
            return False
        if self._known is not None:
            return prefix in self._known
        return True

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.is_quantized(key)

    def __getitem__(self, key: str) -> dict:
        if not self.is_quantized(key):
            raise KeyError(key)
        return dict(self._entry)

    def get(self, key: str, default=None):
        return dict(self._entry) if self.is_quantized(key) else default

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._known or ()))

    def __len__(self) -> int:
        return len(self._known or ())


def resolve_glm5_quantization(
    config: Mapping[str, object],
    *,
    tensor_names: Iterable[str] | None = None,
) -> Mapping[str, dict]:
    """Resolve either ``MIXED_PRECISION`` ``quantized_layers`` or single-format ``NVFP4`` + ``ignore``."""
    quant = config.get("quantization_config")
    if not isinstance(quant, Mapping):
        raise ValueError("missing quantization_config in GlmMoeDsa config.json")
    if quant.get("kv_cache_quant_algo") is not None:
        raise ValueError(f"expected unquantized KV in quantization_config, got {quant.get('kv_cache_quant_algo')!r}")

    algo = quant.get("quant_algo")
    if algo == "MIXED_PRECISION" and isinstance(quant.get("quantized_layers"), Mapping):
        return quantized_layers(config)

    method = quant.get("quant_method", "modelopt")
    if method not in ("modelopt", "modelopt_mixed", "nvfp4") or algo not in ("NVFP4", "W4A16_NVFP4"):
        raise ValueError(f"unsupported GlmMoeDsa quantization_config: method={method!r}, quant_algo={algo!r}")

    group_size = int(quant.get("group_size", 16))
    ignore = list(quant.get("ignore") or quant.get("exclude_modules") or ())

    known_prefixes: set[str] | None = None
    if tensor_names is not None:
        names = set(tensor_names)
        known_prefixes = set()
        for name in names:
            for sfx in (".weight_scale", ".weight_scale_2"):
                if name.endswith(sfx):
                    prefix = name[: -len(sfx)]
                    known_prefixes.add(prefix)
                    # Also register parent ".mlp.experts" when per-expert scales exist so expert_format(prefix) works.
                    if ".mlp.experts." in prefix:
                        known_prefixes.add(prefix.split(".mlp.experts.", 1)[0] + ".mlp.experts")
                    break
    return SingleFormatQuantizedLayers(
        quant_algo=str(algo),
        group_size=group_size,
        ignore=ignore,
        known_prefixes=known_prefixes,
    )


@dataclass(frozen=True)
class Glm5Config:
    """Validated ``GlmMoeDsaForCausalLM`` configuration with explicit ``qk_rope_head_dim=64`` safety."""

    raw: dict
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_nextn_predict_layers: int
    first_k_dense_replace: int
    num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    rms_norm_eps: float
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    index_norm_eps: float
    index_share_for_mtp_iteration: bool
    rope_theta: float
    rope_interleave: bool
    attention_scaling: float
    softmax_scale: float
    max_position_embeddings: int
    eos_token_ids: tuple[int, ...]
    mlp_layer_types: tuple[str, ...]
    indexer_schedule: GlmDsaIndexerSchedule
    draft: object | None = None

    @property
    def text(self) -> dict:
        """Alias for raw config dict required by shared DFlash2 components."""
        return self.raw

    @classmethod
    def load(cls, snapshot: str | Path) -> Glm5Config:
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()))

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Glm5Config:
        cfg = dict(data)
        if cfg.get("model_type") != MODEL_TYPE or cfg.get("architectures") != [ARCHITECTURE]:
            raise ValueError(f"GLM-5 recipe requires model_type={MODEL_TYPE!r} and architectures=[{ARCHITECTURE!r}]")

        vocab_size = int(cfg.get("vocab_size", 154880))
        hidden_size = int(cfg.get("hidden_size", 6144))
        intermediate_size = int(cfg.get("intermediate_size", 12288))
        moe_intermediate_size = int(cfg.get("moe_intermediate_size", 2048))
        num_hidden_layers = int(cfg.get("num_hidden_layers", 78))
        num_nextn_predict_layers = int(cfg.get("num_nextn_predict_layers", 1))
        first_k_dense_replace = int(cfg.get("first_k_dense_replace", 3))
        num_attention_heads = int(cfg.get("num_attention_heads", 64))
        q_lora_rank = int(cfg.get("q_lora_rank", 2048))
        kv_lora_rank = int(cfg.get("kv_lora_rank", 512))
        qk_nope_head_dim = int(cfg.get("qk_nope_head_dim", 192))
        # CRITICAL: Raw config.json often sets "head_dim": 192; ALWAYS use qk_rope_head_dim == 64!
        qk_rope_head_dim = int(cfg.get("qk_rope_head_dim", 64))
        v_head_dim = int(cfg.get("v_head_dim", 256))
        if (
            num_attention_heads != 64
            or kv_lora_rank != 512
            or qk_nope_head_dim != 192
            or qk_rope_head_dim != 64
            or v_head_dim != 256
        ):
            raise ValueError(
                "GlmMoeDsa MLA geometry must be 64 heads, kv_lora_rank=512, "
                "qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256"
            )

        n_routed_experts = int(cfg.get("n_routed_experts", cfg.get("num_experts", 256)))
        n_shared_experts = int(cfg.get("n_shared_experts", 1))
        num_experts_per_tok = int(cfg.get("num_experts_per_tok", 8))
        if (
            hidden_size != 6144
            or moe_intermediate_size != 2048
            or n_routed_experts != 256
            or num_experts_per_tok != 8
        ):
            raise ValueError(
                "GlmMoeDsa SM103 Parallax geometry requires hidden_size=6144, "
                "moe_intermediate_size=2048, n_routed_experts=256, num_experts_per_tok=8; "
                f"got ({hidden_size}, {moe_intermediate_size}, {n_routed_experts}, {num_experts_per_tok})"
            )
        routed_scaling_factor = float(cfg.get("routed_scaling_factor", 2.5))
        rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-5))

        index_n_heads = int(cfg.get("index_n_heads", 32))
        index_head_dim = int(cfg.get("index_head_dim", 128))
        index_topk = int(cfg.get("index_topk", 2048))
        if (index_n_heads, index_head_dim, index_topk) != (32, 128, 2048):
            raise ValueError("GlmMoeDsa indexer requires 32 heads, 128 dim, topk=2048")

        index_share_mtp = bool(cfg.get("index_share_for_mtp_iteration", True))

        rope_params = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        rope_theta = float(rope_params.get("rope_theta", cfg.get("rope_theta", 8_000_000.0)))
        rope_interleave = bool(cfg.get("rope_interleave", rope_params.get("rope_interleave", True)))
        if not rope_interleave:
            raise ValueError("GlmMoeDsa requires interleaved RoPE (rope_interleave=True)")

        base_scale = (qk_nope_head_dim + qk_rope_head_dim) ** (-0.5)
        rope_type = rope_params.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(
                f"unsupported GlmMoeDsa rope_type {rope_type!r}; only 'default' rotary embeddings are implemented"
            )
        attention_scaling = 1.0

        max_pos = int(cfg.get("max_position_embeddings", 202752))
        raw_eos = cfg.get("eos_token_id", 1)
        eos_ids = tuple(int(x) for x in raw_eos) if isinstance(raw_eos, list) else (int(raw_eos),)

        raw_mlp_types = cfg.get("mlp_layer_types")
        if raw_mlp_types is None:
            n_dense = min(first_k_dense_replace, num_hidden_layers)
            mlp_types = ("dense",) * n_dense + ("sparse",) * (num_hidden_layers - n_dense)
        else:
            mlp_types = tuple(str(x) for x in raw_mlp_types)
        if len(mlp_types) != num_hidden_layers:
            raise ValueError("mlp_layer_types length must match num_hidden_layers")

        schedule = build_glm_dsa_indexer_schedule(
            cfg,
            include_mtp=num_nextn_predict_layers > 0,
            index_share_for_mtp_iteration=index_share_mtp,
        )
        return cls(
            raw=cfg,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            moe_intermediate_size=moe_intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_nextn_predict_layers=num_nextn_predict_layers,
            first_k_dense_replace=first_k_dense_replace,
            num_attention_heads=num_attention_heads,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            n_routed_experts=n_routed_experts,
            n_shared_experts=n_shared_experts,
            num_experts_per_tok=num_experts_per_tok,
            routed_scaling_factor=routed_scaling_factor,
            rms_norm_eps=rms_norm_eps,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            index_norm_eps=1e-6,
            index_share_for_mtp_iteration=index_share_mtp,
            rope_theta=rope_theta,
            rope_interleave=rope_interleave,
            attention_scaling=attention_scaling,
            softmax_scale=float(base_scale),
            max_position_embeddings=max_pos,
            eos_token_ids=eos_ids,
            mlp_layer_types=mlp_types,
            indexer_schedule=schedule,
        )

    @property
    def target_moe_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.mlp_layer_types) if kind == "sparse")

    @property
    def mtp_layer_index(self) -> int:
        return self.num_hidden_layers

    def schedule_for(
        self,
        *,
        mtp: bool,
        index_share_for_mtp_iteration: bool | None = None,
    ) -> GlmDsaIndexerSchedule:
        return build_glm_dsa_indexer_schedule(
            self.raw,
            include_mtp=mtp and self.num_nextn_predict_layers > 0,
            index_share_for_mtp_iteration=(
                self.index_share_for_mtp_iteration
                if index_share_for_mtp_iteration is None
                else index_share_for_mtp_iteration
            ),
        )

    def kv_bytes_per_token(
        self,
        *,
        mtp: bool = True,
        index_share_for_mtp_iteration: bool | None = None,
    ) -> int:
        return self.schedule_for(
            mtp=mtp,
            index_share_for_mtp_iteration=index_share_for_mtp_iteration,
        ).kv_bytes_per_token

    def kv_page_bytes(
        self,
        *,
        mtp: bool = True,
        index_share_for_mtp_iteration: bool | None = None,
    ) -> int:
        return self.kv_bytes_per_token(
            mtp=mtp,
            index_share_for_mtp_iteration=index_share_for_mtp_iteration,
        ) * PAGE_TOKENS
