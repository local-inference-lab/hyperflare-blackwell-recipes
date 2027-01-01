# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline preparation and signed core export for Hugging Face PEFT LoRA adapters.

Supports BF16/FP16/FP32, MXFP8 (`MXFP8LinearWeight`), and NVFP4 (`NVFP4LinearWeight`)
prepared LLM and encode base cores. `shard_lora_for_rank` and `resolve_base_views`
compute geometry-driven row/column/replicated tensor-parallel shards for any rank,
while single-process `export_peft_lora_adapter` currently exports TP=1 base cores.
Dense floating-point targets patch in place inside a single `PATCH_ACCUMULATE` graph;
blockscaled MXFP8 and NVFP4 targets emit per-target `(PATCH_BEGIN, PATCH_ACCUMULATE,
PATCH_COMMIT)` triples over a cohort-shared FP32 `adapter_staging` buffer so stacked
cohorts dequantize once, accumulate every touching adapter in FP32, and requantize once.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
from typing import Any

from ignition.errors import PreparationError, UsageError
from ignition.preparation import contract as contract_mod
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import (
    AliasedFixedVaGuard,
    CoreStorage,
    choose_disjoint_device_window,
)
from ignition.preparation.execution import GraphSignature, PreparedExecution
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.persistent import persistent_empty, tensor_from_pointer
from ignition.preparation.prepared_weights import PreparedWeightImporter
import torch

_FLOAT_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

_FP8_E4M3_MAX = 448.0
_FP4_E2M1_MAX = 6.0
_MXFP8_SCALE_VEC_SIZE = 32
_NVFP4_SCALE_VEC_SIZE = 16
_BLOCKSCALED_ROW_TILE = 128
_BLOCKSCALED_K_TILE = 4

_FP4_E2M1_LUT_VALUES: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
# Midpoint thresholds between positive E2M1 magnitudes [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0].
_FP4_E2M1_MIDPOINTS: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

_MXFP8_VALUES_SUFFIXES: tuple[str, ...] = (".weight.values", ".values", ".weight_values")
_MXFP8_SCALE_SUFFIXES: tuple[str, ...] = (".weight.scale_mma", ".scale_mma", ".weight_scales")
_NVFP4_VALUES_SUFFIXES: tuple[str, ...] = (".values", ".weight.values")
_NVFP4_SCALE_SUFFIXES: tuple[str, ...] = (".scale_mma", ".weight.scale_mma")
_NVFP4_GLOBAL_SCALE_SUFFIXES: tuple[str, ...] = (".global_scale", ".weight.global_scale")


@dataclass(frozen=True)
class PeftLoraConfig:
    """Validated subset of Hugging Face PEFT `adapter_config.json` for LoRA."""

    rank: int
    lora_alpha: float
    use_rslora: bool = False
    alpha_pattern: Mapping[str, float] = ()  # type: ignore[assignment]
    rank_pattern: Mapping[str, int] = ()  # type: ignore[assignment]

    def scale_for(self, module_key: str, tensor_rank: int) -> float:
        alpha = float(self.lora_alpha)
        for pattern, value in dict(self.alpha_pattern).items():
            if pattern == module_key or module_key.endswith(f".{pattern}") or re.search(pattern, module_key):
                alpha = float(value)
                break
        denom = math.sqrt(tensor_rank) if self.use_rslora else float(tensor_rank)
        return alpha / denom


@dataclass(frozen=True)
class LoraPatch:
    """Normalized 2-D low-rank additive weight delta `alpha_scale * (lora_b @ lora_a)`."""

    target_key: str
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    alpha_scale: float

    @property
    def delta_shape(self) -> tuple[int, int]:
        if self.lora_a.ndim != 2 or self.lora_b.ndim != 2:
            raise ValueError(
                f"LoRA patch {self.target_key!r} expects 2-D tensors, got "
                f"A={tuple(self.lora_a.shape)}, B={tuple(self.lora_b.shape)}"
            )
        return (int(self.lora_b.shape[0]), int(self.lora_a.shape[1]))


@dataclass(frozen=True)
class BaseWeightSpan:
    """One verified fixed-VA byte span inside a base core allocation."""

    allocation_name: str
    allocation_fixed_va: int
    byte_offset: int
    byte_length: int
    base_va: int


@dataclass(frozen=True)
class MatchedMxfp8Target:
    """Paired packed MXFP8 (`values` + `scale_mma`) base-weight metadata."""

    values_view: Mapping[str, Any]
    scale_mma_view: Mapping[str, Any]
    scale_mma_span: BaseWeightSpan
    in_features: int
    padded_in_features: int
    out_features: int


@dataclass(frozen=True)
class MatchedNvfp4Target:
    """Paired packed NVFP4 (`values` + `scale_mma` + `global_scale`) base-weight metadata."""

    values_view: Mapping[str, Any]
    scale_mma_view: Mapping[str, Any]
    scale_mma_span: BaseWeightSpan
    global_scale_view: Mapping[str, Any]
    global_scale_span: BaseWeightSpan
    global_scale_kind: str
    in_features: int
    padded_in_features: int
    out_features: int


@dataclass(frozen=True)
class MatchedPatch:
    """LoRA patch bound to one verified BF16/FP16/FP32, MXFP8, or NVFP4 base core weight."""

    patch: LoraPatch
    view: Mapping[str, Any]
    allocation_name: str
    allocation_fixed_va: int
    byte_offset: int
    byte_length: int
    base_va: int
    dtype: torch.dtype
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    mxfp8: MatchedMxfp8Target | None = None
    nvfp4: MatchedNvfp4Target | None = None

    @property
    def is_staged(self) -> bool:
        return self.mxfp8 is not None or self.nvfp4 is not None

    @property
    def base_spans(self) -> tuple[BaseWeightSpan, ...]:
        primary = BaseWeightSpan(
            allocation_name=self.allocation_name,
            allocation_fixed_va=self.allocation_fixed_va,
            byte_offset=self.byte_offset,
            byte_length=self.byte_length,
            base_va=self.base_va,
        )
        if self.mxfp8 is not None:
            return (primary, self.mxfp8.scale_mma_span)
        if self.nvfp4 is not None:
            return (primary, self.nvfp4.scale_mma_span)
        return (primary,)

    @property
    def read_only_spans(self) -> tuple[BaseWeightSpan, ...]:
        """Base VA spans read (but not modified) by patch graphs, mapped during capture."""
        if self.nvfp4 is not None:
            return (self.nvfp4.global_scale_span,)
        return ()


def parse_peft_config(config_data: Mapping[str, Any]) -> PeftLoraConfig:
    """Validate and parse Hugging Face PEFT `adapter_config.json` for LoRA."""
    peft_type = str(config_data.get("peft_type", "LORA")).upper()
    if peft_type != "LORA":
        raise UsageError(f"unsupported PEFT adapter type {peft_type!r}; only 'LORA' is supported")
    raw_r = config_data.get("r")
    if type(raw_r) is not int or raw_r <= 0:
        raise UsageError(f"PEFT adapter_config.json requires positive integer 'r', got {raw_r!r}")
    raw_alpha = config_data.get("lora_alpha", raw_r)
    alpha = float(raw_alpha)
    if not math.isfinite(alpha) or alpha == 0.0:
        raise UsageError(f"PEFT adapter_config.json 'lora_alpha' must be finite nonzero, got {raw_alpha!r}")
    use_rslora = bool(config_data.get("use_rslora", False))
    alpha_pattern = config_data.get("alpha_pattern") or {}
    rank_pattern = config_data.get("rank_pattern") or {}
    if not isinstance(alpha_pattern, Mapping) or not isinstance(rank_pattern, Mapping):
        raise UsageError("PEFT alpha_pattern and rank_pattern must be JSON objects")
    return PeftLoraConfig(
        rank=raw_r,
        lora_alpha=alpha,
        use_rslora=use_rslora,
        alpha_pattern={str(k): float(v) for k, v in alpha_pattern.items()},
        rank_pattern={str(k): int(v) for k, v in rank_pattern.items()},
    )


def _strip_peft_wrappers(key: str) -> str:
    for prefix in ("base_model.model.", "base_model."):
        if key.startswith(prefix):
            key = key[len(prefix) :]
    return key


def _split_lora_tensor_key(raw_key: str) -> tuple[str, str]:
    key = _strip_peft_wrappers(raw_key)
    for pattern, role in (
        (r"\.lora_A(?:\.[^.]+)?\.weight$", "lora_a"),
        (r"\.lora_B(?:\.[^.]+)?\.weight$", "lora_b"),
        (r"\.lora_down(?:\.[^.]+)?\.weight$", "lora_a"),
        (r"\.lora_up(?:\.[^.]+)?\.weight$", "lora_b"),
        (r"\.alpha$", "alpha"),
    ):
        match = re.search(pattern, key)
        if match is not None:
            return key[: match.start()], role
    raise UsageError(f"unsupported PEFT LoRA tensor key {raw_key!r}")


def parse_peft_lora_state_dict(
    tensors: Mapping[str, torch.Tensor],
    *,
    config: PeftLoraConfig | None = None,
    default_alpha: float | None = None,
) -> list[LoraPatch]:
    """Parse PEFT LoRA tensors into normalized 2-D `LoraPatch` descriptors."""
    if default_alpha is not None and not math.isfinite(default_alpha):
        raise UsageError(f"default_alpha must be finite, got {default_alpha!r}")
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for raw_key, tensor in sorted(tensors.items()):
        module_key, role = _split_lora_tensor_key(raw_key)
        bucket = grouped.setdefault(module_key, {})
        if role in bucket:
            raise UsageError(f"duplicate LoRA tensor role {role!r} for module {module_key!r}")
        bucket[role] = tensor

    patches: list[LoraPatch] = []
    for module_key, roles in sorted(grouped.items()):
        alpha_tensor = roles.pop("alpha", None)
        if set(roles.keys()) != {"lora_a", "lora_b"}:
            raise UsageError(
                f"incomplete LoRA tensor pair for {module_key!r}: found {sorted(roles.keys())}"
            )
        lora_a = roles["lora_a"]
        lora_b = roles["lora_b"]
        if lora_a.ndim != 2 or lora_b.ndim != 2:
            raise UsageError(
                f"LoRA {module_key!r} expects 2-D matrices, got "
                f"A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
            )
        rank = int(lora_a.shape[0])
        if rank <= 0 or int(lora_b.shape[1]) != rank:
            raise UsageError(
                f"LoRA {module_key!r} inner rank mismatch: A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
            )
        if alpha_tensor is not None:
            alpha_val = float(alpha_tensor.item())
            if not math.isfinite(alpha_val):
                raise UsageError(f"LoRA {module_key!r} alpha must be finite")
            alpha_scale = alpha_val / float(rank)
        elif config is not None:
            alpha_scale = config.scale_for(module_key, rank)
        elif default_alpha is not None:
            alpha_scale = float(default_alpha) / float(rank)
        else:
            alpha_scale = 1.0
        patches.append(
            LoraPatch(
                target_key=module_key,
                lora_a=lora_a,
                lora_b=lora_b,
                alpha_scale=alpha_scale,
            )
        )
    if not patches:
        raise UsageError("PEFT LoRA checkpoint contains no LoRA weights")
    return patches


def resolve_peft_source(
    source: str | Path,
    *,
    hub_cache: Path | None = None,
    filename: str | None = None,
) -> tuple[Path, PeftLoraConfig | None, str]:
    """Resolve a local PEFT directory, `.safetensors` file, or HF Hub repository."""
    candidate = Path(source)
    if candidate.is_file():
        cfg_path = candidate.parent / "adapter_config.json"
        cfg = parse_peft_config(json.loads(cfg_path.read_text(encoding="utf-8"))) if cfg_path.is_file() else None
        return candidate, cfg, candidate.stem
    if candidate.is_dir():
        cfg_path = candidate / "adapter_config.json"
        cfg = parse_peft_config(json.loads(cfg_path.read_text(encoding="utf-8"))) if cfg_path.is_file() else None
        if filename is not None:
            weights = candidate / filename
            if not weights.is_file():
                raise UsageError(f"adapter weight file {weights} does not exist")
            return weights, cfg, candidate.name
        default_file = candidate / "adapter_model.safetensors"
        if default_file.is_file():
            return default_file, cfg, candidate.name
        matches = sorted(candidate.glob("*.safetensors"))
        if len(matches) == 1:
            return matches[0], cfg, candidate.name
        raise UsageError(
            f"directory {candidate} contains {len(matches)} .safetensors files; pass --weight-name"
        )

    from huggingface_hub import snapshot_download

    allow = [filename, "adapter_config.json"] if filename else ["*.safetensors", "adapter_config.json"]
    local_dir = Path(
        snapshot_download(
            repo_id=str(source),
            cache_dir=str(hub_cache) if hub_cache is not None else None,
            allow_patterns=allow,
        )
    )
    resolved_weights, cfg, _ = resolve_peft_source(local_dir, filename=filename)
    return resolved_weights, cfg, str(source)


def load_peft_lora_patches(
    safetensors_path: Path,
    *,
    config: PeftLoraConfig | None = None,
) -> list[LoraPatch]:
    """Load and parse one PEFT LoRA `.safetensors` file on CPU."""
    from safetensors import safe_open

    tensors: dict[str, torch.Tensor] = {}
    default_alpha: float | None = None
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if "ss_network_alpha" in metadata:
            try:
                default_alpha = float(metadata["ss_network_alpha"])
            except ValueError:
                pass
        for key in handle.keys():
            tensors[key] = handle.get_tensor(key)
    return parse_peft_lora_state_dict(tensors, config=config, default_alpha=default_alpha)


def shard_lora_patch_for_rank(
    patch: LoraPatch,
    *,
    target_out: int,
    target_in: int,
    rank: int,
    world_size: int,
) -> LoraPatch:
    """Shard a full-model LoRA `(lora_a, lora_b)` to match one TP rank's weight geometry.

    Infers column-parallel, row-parallel, or replicated placement strictly from
    `(target_out, target_in)` relative to `patch.delta_shape` without model-name rules.
    """
    full_out, full_in = patch.delta_shape
    if target_out == full_out and target_in == full_in:
        return patch
    if world_size <= 1:
        raise UsageError(
            f"adapter target {patch.target_key!r} delta shape {(full_out, full_in)} does not "
            f"match base weight shape {(target_out, target_in)}"
        )
    if target_out * world_size == full_out and target_in == full_in:
        start = rank * target_out
        return LoraPatch(
            target_key=patch.target_key,
            lora_a=patch.lora_a,
            lora_b=patch.lora_b[start : start + target_out, :].contiguous(),
            alpha_scale=patch.alpha_scale,
        )
    if target_out == full_out and target_in * world_size == full_in:
        start = rank * target_in
        return LoraPatch(
            target_key=patch.target_key,
            lora_a=patch.lora_a[:, start : start + target_in].contiguous(),
            lora_b=patch.lora_b,
            alpha_scale=patch.alpha_scale,
        )
    raise UsageError(
        f"adapter target {patch.target_key!r} delta shape {(full_out, full_in)} is incompatible "
        f"with TP={world_size} rank {rank} base weight shape {(target_out, target_in)}"
    )


def _validate_device_weight_view(
    view: Mapping[str, Any],
    alloc_by_name: Mapping[str, Mapping[str, Any]],
) -> BaseWeightSpan:
    alloc_name = str(view["allocation"])
    alloc = alloc_by_name.get(alloc_name)
    if alloc is None:
        raise PreparationError(f"base weight view {view['name']!r} references missing allocation {alloc_name!r}")
    if alloc.get("memory") not in ("device", "DEVICE", 1, None):
        raise UsageError(f"base weight view {view['name']!r} is not in device memory")
    fixed_va = alloc.get("address")
    if fixed_va is None or int(fixed_va) <= 0:
        raise PreparationError(f"base allocation {alloc_name!r} has no fixed virtual address")
    byte_offset = int(view["offset"])
    byte_length = int(view["nbytes"])
    alloc_nbytes = int(alloc["nbytes"])
    if byte_offset < 0 or byte_length <= 0 or byte_offset + byte_length > alloc_nbytes:
        raise PreparationError(f"base weight view {view['name']!r} exceeds allocation bounds")
    return BaseWeightSpan(
        allocation_name=alloc_name,
        allocation_fixed_va=int(fixed_va),
        byte_offset=byte_offset,
        byte_length=byte_length,
        base_va=int(fixed_va) + byte_offset,
    )


def _candidate_prefixes(module_key: str, key_normalizer: Callable[[str], str] | None) -> list[str]:
    base = key_normalizer(module_key) if key_normalizer is not None else module_key
    candidates = [base]
    if base.startswith("model."):
        candidates.append(base[len("model.") :])
    else:
        candidates.append(f"model.{base}")
    seen: set[str] = set()
    unique: list[str] = []
    for item in candidates:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _check_f8_128x4_layout(
    view: Mapping[str, Any],
    out_features: int,
    padded_in: int,
    vec_size: int,
) -> int:
    m_tiles = math.ceil(out_features / _BLOCKSCALED_ROW_TILE)
    k_tiles = math.ceil((padded_in // vec_size) / _BLOCKSCALED_K_TILE)
    expected_bytes = m_tiles * k_tiles * 512
    expected_b12x_shape = (32, 4, m_tiles, 4, k_tiles, 1)
    expected_b12x_stride = (16, 4, k_tiles * 512, 1, 512, m_tiles * k_tiles * 512)
    shape = tuple(int(d) for d in view["shape"])
    stride = tuple(int(s) for s in view["stride"])
    is_b12x = shape == expected_b12x_shape and stride == expected_b12x_stride
    is_flat = shape == (expected_bytes,) and stride == (1,)
    if not (is_b12x or is_flat):
        raise UsageError(
            f"blockscaled scale view {view['name']!r} layout mismatch: "
            f"got shape={shape} stride={stride}, expected b12x ({expected_b12x_shape}, "
            f"{expected_b12x_stride}) or flat ({(expected_bytes,)}, (1,))"
        )
    if int(view["nbytes"]) != expected_bytes:
        raise UsageError(
            f"blockscaled scale view {view['name']!r} nbytes {view['nbytes']} != {expected_bytes}"
        )
    return expected_bytes


def resolve_base_views(
    patches: Sequence[LoraPatch],
    base_views: Sequence[Mapping[str, Any]],
    base_allocations: Sequence[Mapping[str, Any]],
    *,
    rank: int = 0,
    world_size: int = 1,
    nvfp4_global_scale_kind: str = "multiplier",
    key_normalizer: Callable[[str], str] | None = None,
) -> list[MatchedPatch]:
    """Match PEFT LoRA patches against verified BF16/FP16/FP32, MXFP8, or NVFP4 base views."""
    if nvfp4_global_scale_kind not in ("multiplier", "reciprocal"):
        raise UsageError(
            f"nvfp4_global_scale_kind must be 'multiplier' or 'reciprocal', got {nvfp4_global_scale_kind!r}"
        )
    alloc_by_name = {str(a["name"]): a for a in base_allocations}
    view_by_name = {str(v["name"]): v for v in base_views}
    matched: list[MatchedPatch] = []

    for patch in patches:
        prefixes = _candidate_prefixes(patch.target_key, key_normalizer)
        found: MatchedPatch | None = None

        for prefix in prefixes:
            # 1. Dense BF16 / FP16 / FP32 linear weight.
            for candidate_name in (f"{prefix}.weight", prefix):
                view = view_by_name.get(candidate_name)
                if view is None:
                    continue
                dtype_name = str(view["dtype"]).lower()
                if dtype_name not in _FLOAT_DTYPES:
                    continue
                shape = tuple(int(d) for d in view["shape"])
                stride = tuple(int(s) for s in view["stride"])
                if len(shape) != 2:
                    continue
                sharded = shard_lora_patch_for_rank(
                    patch,
                    target_out=shape[0],
                    target_in=shape[1],
                    rank=rank,
                    world_size=world_size,
                )
                span = _validate_device_weight_view(view, alloc_by_name)
                found = MatchedPatch(
                    patch=sharded,
                    view=view,
                    allocation_name=span.allocation_name,
                    allocation_fixed_va=span.allocation_fixed_va,
                    byte_offset=span.byte_offset,
                    byte_length=span.byte_length,
                    base_va=span.base_va,
                    dtype=_FLOAT_DTYPES[dtype_name],
                    shape=shape,
                    stride=stride,
                )
                break
            if found is not None:
                break

            # 2. Paired MXFP8 (`float8_e4m3fn` values + `F8_128x4` UE8M0 scale_mma).
            mx_vals = next(
                (
                    view_by_name[f"{prefix}{suf}"]
                    for suf in _MXFP8_VALUES_SUFFIXES
                    if f"{prefix}{suf}" in view_by_name
                    and str(view_by_name[f"{prefix}{suf}"]["dtype"]).lower() == "float8_e4m3fn"
                ),
                None,
            )
            mx_scale = next(
                (
                    view_by_name[f"{prefix}{suf}"]
                    for suf in _MXFP8_SCALE_SUFFIXES
                    if f"{prefix}{suf}" in view_by_name
                ),
                None,
            )
            if mx_vals is not None and mx_scale is not None:
                val_shape = tuple(int(d) for d in mx_vals["shape"])
                val_stride = tuple(int(s) for s in mx_vals["stride"])
                if len(val_shape) != 2:
                    raise UsageError(f"MXFP8 values view {mx_vals['name']!r} must be 2-D")
                val_m, val_k_pad = val_shape
                # Infer unpadded in_features from full/sharded LoRA width rounded up to 128.
                full_out, full_in = patch.delta_shape
                in_candidates = [full_in] + ([full_in // world_size] if world_size > 1 and full_in % world_size == 0 else [])
                in_features = next(
                    (k for k in in_candidates if ((k + 127) // 128) * 128 == val_k_pad),
                    val_k_pad,
                )
                sharded = shard_lora_patch_for_rank(
                    patch,
                    target_out=val_m,
                    target_in=in_features,
                    rank=rank,
                    world_size=world_size,
                )
                values_span = _validate_device_weight_view(mx_vals, alloc_by_name)
                scale_span = _validate_device_weight_view(mx_scale, alloc_by_name)
                if val_stride != (val_k_pad, 1) or values_span.byte_length != val_m * val_k_pad:
                    raise UsageError(f"MXFP8 values view {mx_vals['name']!r} must be contiguous row-major")
                _check_f8_128x4_layout(mx_scale, val_m, val_k_pad, _MXFP8_SCALE_VEC_SIZE)
                found = MatchedPatch(
                    patch=sharded,
                    view=mx_vals,
                    allocation_name=values_span.allocation_name,
                    allocation_fixed_va=values_span.allocation_fixed_va,
                    byte_offset=values_span.byte_offset,
                    byte_length=values_span.byte_length,
                    base_va=values_span.base_va,
                    dtype=torch.bfloat16,
                    shape=val_shape,
                    stride=val_stride,
                    mxfp8=MatchedMxfp8Target(
                        values_view=mx_vals,
                        scale_mma_view=mx_scale,
                        scale_mma_span=scale_span,
                        in_features=in_features,
                        padded_in_features=val_k_pad,
                        out_features=val_m,
                    ),
                )
                break

            # 3. Paired NVFP4 (`uint8` packed E2M1 values + `F8_128x4` E4M3 scale_mma + f32 global_scale).
            fp4_vals = next(
                (
                    view_by_name[f"{prefix}{suf}"]
                    for suf in _NVFP4_VALUES_SUFFIXES
                    if f"{prefix}{suf}" in view_by_name
                    and str(view_by_name[f"{prefix}{suf}"]["dtype"]).lower() == "uint8"
                ),
                None,
            )
            fp4_scale = next(
                (
                    view_by_name[f"{prefix}{suf}"]
                    for suf in _NVFP4_SCALE_SUFFIXES
                    if f"{prefix}{suf}" in view_by_name
                ),
                None,
            )
            fp4_global = next(
                (
                    view_by_name[f"{prefix}{suf}"]
                    for suf in _NVFP4_GLOBAL_SCALE_SUFFIXES
                    if f"{prefix}{suf}" in view_by_name
                ),
                None,
            )
            if fp4_vals is not None and fp4_scale is not None and fp4_global is not None:
                val_shape = tuple(int(d) for d in fp4_vals["shape"])
                val_stride = tuple(int(s) for s in fp4_vals["stride"])
                if len(val_shape) != 2:
                    raise UsageError(f"NVFP4 values view {fp4_vals['name']!r} must be 2-D")
                val_m, val_k_packed = val_shape
                val_k_pad = val_k_packed * 2
                if val_k_pad % _NVFP4_SCALE_VEC_SIZE != 0:
                    raise UsageError(f"NVFP4 values view {fp4_vals['name']!r} K={val_k_pad} not 16-aligned")
                full_out, full_in = patch.delta_shape
                in_candidates = [full_in] + ([full_in // world_size] if world_size > 1 and full_in % world_size == 0 else [])
                in_features = next(
                    (k for k in in_candidates if k <= val_k_pad and ((k + 15) // 16) * 16 <= val_k_pad),
                    val_k_pad,
                )
                sharded = shard_lora_patch_for_rank(
                    patch,
                    target_out=val_m,
                    target_in=in_features,
                    rank=rank,
                    world_size=world_size,
                )
                values_span = _validate_device_weight_view(fp4_vals, alloc_by_name)
                scale_span = _validate_device_weight_view(fp4_scale, alloc_by_name)
                global_span = _validate_device_weight_view(fp4_global, alloc_by_name)
                if val_stride != (val_k_packed, 1) or values_span.byte_length != val_m * val_k_packed:
                    raise UsageError(f"NVFP4 values view {fp4_vals['name']!r} must be contiguous row-major")
                if str(fp4_global["dtype"]).lower() != "float32" or global_span.byte_length != 4:
                    raise UsageError(
                        f"NVFP4 global_scale view {fp4_global['name']!r} must be scalar float32"
                    )
                _check_f8_128x4_layout(fp4_scale, val_m, val_k_pad, _NVFP4_SCALE_VEC_SIZE)
                found = MatchedPatch(
                    patch=sharded,
                    view=fp4_vals,
                    allocation_name=values_span.allocation_name,
                    allocation_fixed_va=values_span.allocation_fixed_va,
                    byte_offset=values_span.byte_offset,
                    byte_length=values_span.byte_length,
                    base_va=values_span.base_va,
                    dtype=torch.bfloat16,
                    shape=val_shape,
                    stride=val_stride,
                    nvfp4=MatchedNvfp4Target(
                        values_view=fp4_vals,
                        scale_mma_view=fp4_scale,
                        scale_mma_span=scale_span,
                        global_scale_view=fp4_global,
                        global_scale_span=global_span,
                        global_scale_kind=nvfp4_global_scale_kind,
                        in_features=in_features,
                        padded_in_features=val_k_pad,
                        out_features=val_m,
                    ),
                )
                break

        if found is None:
            raise UsageError(
                f"PEFT LoRA target {patch.target_key!r} did not match any BF16/FP16/FP32, MXFP8, "
                f"or NVFP4 weight view in the base core (tried prefixes: {prefixes})"
            )
        matched.append(found)

    matched.sort(key=lambda m: (m.allocation_name, m.byte_offset))
    return matched


def _unpack_f8_128x4_scales(
    scale_mma_phys: torch.Tensor,
    out_features: int,
    k_blocks: int,
) -> torch.Tensor:
    """Unpack physical `[1, m_tiles, k_tiles, 32, 4, 4]` uint8 scale tiles to `[out_features, k_blocks]`."""
    m_tiles = math.ceil(out_features / _BLOCKSCALED_ROW_TILE)
    k_tiles = math.ceil(k_blocks / _BLOCKSCALED_K_TILE)
    return (
        scale_mma_phys.permute(0, 1, 4, 3, 2, 5)
        .reshape(m_tiles * _BLOCKSCALED_ROW_TILE, k_tiles * _BLOCKSCALED_K_TILE)[
            :out_features, :k_blocks
        ]
    )


def _pack_f8_128x4_scales(
    scale_u8_2d: torch.Tensor,
    scale_mma_phys_dst: torch.Tensor,
    *,
    pad_byte: int,
) -> None:
    """Pack `[out_features, k_blocks]` uint8 scales into physical `[1, m_tiles, k_tiles, 32, 4, 4]`."""
    out_features, k_blocks = scale_u8_2d.shape
    m_tiles = math.ceil(out_features / _BLOCKSCALED_ROW_TILE)
    k_tiles = math.ceil(k_blocks / _BLOCKSCALED_K_TILE)
    pad_m = m_tiles * _BLOCKSCALED_ROW_TILE - out_features
    pad_k = k_tiles * _BLOCKSCALED_K_TILE - k_blocks
    if pad_m or pad_k:
        padded = torch.nn.functional.pad(
            scale_u8_2d, (0, pad_k, 0, pad_m), mode="constant", value=pad_byte
        )
    else:
        padded = scale_u8_2d
    swizzled = (
        padded.view(1, m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
    )
    scale_mma_phys_dst.copy_(swizzled)


def mxfp8_begin_to_staging(
    values_src: torch.Tensor,
    scale_mma_phys_src: torch.Tensor,
    staged_2d: torch.Tensor,
) -> None:
    """Dequantize MXFP8 `(values, scale_mma_phys)` into FP32 `staged_2d`."""
    out_features, padded_in = values_src.shape
    k_blocks = padded_in // _MXFP8_SCALE_VEC_SIZE
    scale_f32 = (
        _unpack_f8_128x4_scales(scale_mma_phys_src, out_features, k_blocks)
        .view(torch.float8_e8m0fnu)
        .to(torch.float32)
    )
    staged_2d.copy_(values_src)
    staged_2d.view(out_features, k_blocks, _MXFP8_SCALE_VEC_SIZE).mul_(scale_f32.unsqueeze(-1))


def accumulate_lora_to_staging(
    staged_2d: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    adapter_scale: torch.Tensor,
    in_features: int,
) -> None:
    """Accumulate `adapter_scale * (lora_b @ lora_a)` into FP32 `staged_2d[:, :in_features]`."""
    delta = torch.mm(lora_b, lora_a).to(torch.float32)
    if in_features == staged_2d.shape[1]:
        staged_2d.addcmul_(delta, adapter_scale)
    else:
        staged_2d[:, :in_features].addcmul_(delta, adapter_scale)


def mxfp8_commit_from_staging(
    staged_2d: torch.Tensor,
    values_dst: torch.Tensor,
    scale_mma_phys_dst: torch.Tensor,
    in_features: int,
) -> None:
    """Requantize FP32 `staged_2d` into MXFP8 `(values_dst, scale_mma_phys_dst)` in pure PyTorch."""
    out_features, padded_in = values_dst.shape
    k_blocks = padded_in // _MXFP8_SCALE_VEC_SIZE
    if in_features < padded_in:
        staged_2d[:, in_features:].zero_()
    blocks = staged_2d.view(out_features, k_blocks, _MXFP8_SCALE_VEC_SIZE)
    max_abs = blocks.abs().amax(dim=-1)
    safe = torch.where(max_abs > 0.0, max_abs / _FP8_E4M3_MAX, torch.ones_like(max_abs))
    exponent = torch.ceil(torch.log2(safe)).clamp(-127.0, 127.0)
    scale_u8 = (exponent + 127.0).to(torch.uint8)
    _pack_f8_128x4_scales(scale_u8, scale_mma_phys_dst, pad_byte=127)
    scale_f32 = torch.exp2(exponent)
    quantized = (blocks / scale_f32.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
        torch.float8_e4m3fn
    )
    values_dst.copy_(quantized.view(out_features, padded_in))


def nvfp4_begin_to_staging(
    values_src: torch.Tensor,
    scale_mma_phys_src: torch.Tensor,
    global_scale: torch.Tensor,
    staged_2d: torch.Tensor,
    *,
    global_scale_kind: str = "multiplier",
    e2m1_lut: torch.Tensor | None = None,
) -> None:
    """Dequantize NVFP4 `(values, scale_mma_phys, global_scale)` into FP32 `staged_2d`."""
    out_features, packed_k = values_src.shape
    padded_in = packed_k * 2
    k_blocks = padded_in // _NVFP4_SCALE_VEC_SIZE
    lut = (
        e2m1_lut
        if e2m1_lut is not None
        else torch.tensor(_FP4_E2M1_LUT_VALUES, dtype=torch.float32, device=values_src.device)
    )
    low = (values_src & 0x0F).to(torch.int64)
    high = ((values_src >> 4) & 0x0F).to(torch.int64)
    unpacked = torch.stack((lut[low], lut[high]), dim=-1).reshape(out_features, padded_in)
    scale_f32 = (
        _unpack_f8_128x4_scales(scale_mma_phys_src, out_features, k_blocks)
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    staged_2d.copy_(unpacked)
    staged_2d.view(out_features, k_blocks, _NVFP4_SCALE_VEC_SIZE).mul_(scale_f32.unsqueeze(-1))
    if global_scale_kind == "reciprocal":
        staged_2d.div_(global_scale)
    else:
        staged_2d.mul_(global_scale)


def nvfp4_commit_from_staging(
    staged_2d: torch.Tensor,
    values_dst: torch.Tensor,
    scale_mma_phys_dst: torch.Tensor,
    global_scale: torch.Tensor,
    in_features: int,
    *,
    global_scale_kind: str = "multiplier",
) -> None:
    """Requantize FP32 `staged_2d` into NVFP4 `(values_dst, scale_mma_phys_dst)` preserving `global_scale`."""
    out_features, packed_k = values_dst.shape
    padded_in = packed_k * 2
    k_blocks = padded_in // _NVFP4_SCALE_VEC_SIZE
    if in_features < padded_in:
        staged_2d[:, in_features:].zero_()
    blocks = staged_2d.view(out_features, k_blocks, _NVFP4_SCALE_VEC_SIZE)
    scaled = blocks * global_scale if global_scale_kind == "reciprocal" else blocks / global_scale
    block_max = scaled.abs().amax(dim=-1)
    # Clamp block scale into representable positive FP8 E4M3fn range.
    raw_scale = (block_max / _FP4_E2M1_MAX).clamp(min=1e-12, max=_FP8_E4M3_MAX)
    scale_fp8 = raw_scale.to(torch.float8_e4m3fn)
    scale_u8 = torch.where(
        block_max > 0.0,
        scale_fp8.view(torch.uint8),
        torch.zeros_like(scale_fp8.view(torch.uint8)),
    )
    _pack_f8_128x4_scales(scale_u8, scale_mma_phys_dst, pad_byte=0)
    scale_eff = scale_fp8.to(torch.float32).clamp(min=1e-12)
    normed = (scaled / scale_eff.unsqueeze(-1)).clamp(-_FP4_E2M1_MAX, _FP4_E2M1_MAX)
    abs_val = normed.abs()
    code = torch.zeros_like(abs_val, dtype=torch.uint8)
    for idx, threshold in enumerate(_FP4_E2M1_MIDPOINTS, start=1):
        code = torch.where(abs_val > threshold, torch.full_like(code, idx), code)
    sign_bit = (normed < 0.0).to(torch.uint8) << 3
    nibbles = (code | sign_bit).view(out_features, packed_k, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    values_dst.copy_(packed)


def _encode_adapter_cache_key(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        raise UsageError("adapter name must be nonempty")
    encoded = cleaned.replace("/", "--")
    if encoded in (".", "..") or any(sep in encoded for sep in ("/", "\\", "\0")):
        raise UsageError(f"adapter name {name!r} is not a valid cache key")
    return encoded


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _build_adapter_server_config(
    *,
    adapter_name: str,
    base_model_identity: str,
    base_core_id_hex: str,
    model_contract: Mapping[str, Any],
    adapter_base_spans: Sequence[Mapping[str, Any]],
    default_scale: float,
    staging_buffer: str | None,
) -> dict[str, Any]:
    from ignition.preparation import adapter_server_config

    return adapter_server_config(
        adapter_name=adapter_name,
        base_model_identity=base_model_identity,
        source_base_core_id=base_core_id_hex,
        model_contract=model_contract,
        adapter_base_spans=adapter_base_spans,
        default_scale=default_scale,
        staging_buffer=staging_buffer,
    )


def export_peft_lora_adapter(
    *,
    base_core: str | Path,
    adapter_source: str | Path,
    publisher: Any,
    source_profiles: Sequence[Mapping[str, Any]],
    output_path: Path | None = None,
    core_cache: Path | None = None,
    hub_cache: Path | None = None,
    staging: Path | None = None,
    adapter_name: str | None = None,
    default_scale: float = 1.0,
    weight_name: str | None = None,
    deployment: str | None = None,
    device: int = 0,
    nvfp4_global_scale_kind: str = "multiplier",
    form: str = "directory",
    progress: Any = None,
    console: Any = None,
    key_normalizer: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Prepare and export a signed PEFT LoRA weight-patching adapter core bound to `base_core`."""
    if not math.isfinite(default_scale) or default_scale == 0.0:
        raise UsageError("default_scale must be a finite nonzero float")
    if output_path is None and core_cache is None:
        raise UsageError("export-adapter requires either --output or a configured core cache")

    safetensors_path, peft_cfg, inferred_name = resolve_peft_source(
        adapter_source,
        hub_cache=hub_cache,
        filename=weight_name,
    )
    resolved_name = (adapter_name or inferred_name).strip()
    if not resolved_name:
        raise UsageError("adapter name must be nonempty")
    patches = load_peft_lora_patches(safetensors_path, config=peft_cfg)

    with PreparedWeightImporter.open(
        base_core,
        profiles=source_profiles,
        cache=core_cache,
        deployment=deployment,
        verify_payloads=False,
        load_payloads=False,
        load_ranks=True,
    ) as importer:
        tp = importer.tensor_parallel
        if tp != 1:
            raise UsageError(
                f"single-process PEFT adapter export currently supports TP=1 base cores (base core has TP={tp})"
            )
        base_allocations = importer.rank_allocations(0)
        base_reservations = importer.rank_reservations(0)
        base_views = tuple(importer.rank_catalog(0).views.values())
        base_model_identity = importer.model_identity
        base_core_id_hex = importer.core_id
        base_hardware = importer.hardware_identity or "adapter"
        if not base_allocations:
            raise PreparationError(
                "base core metadata lacks allocation addresses; rebuild flare_heliopause"
            )

        matched = resolve_base_views(
            patches,
            base_views,
            base_allocations,
            rank=0,
            world_size=tp,
            nvfp4_global_scale_kind=nvfp4_global_scale_kind,
            key_normalizer=key_normalizer,
        )
        adapter_base_spans: list[dict[str, Any]] = []
        for item in matched:
            for span in item.base_spans:
                digest = importer.adapter_span_commitment(
                    0, span.allocation_name, span.byte_offset, span.byte_length
                )
                adapter_base_spans.append(
                    {
                        "allocation": span.allocation_name,
                        "fixed_va": span.allocation_fixed_va,
                        "byte_offset": span.byte_offset,
                        "byte_length": span.byte_length,
                        "base_payload_sha256": base64.b64encode(digest).decode("ascii"),
                    }
                )

    if output_path is not None:
        destination = Path(output_path)
        update_adapter_ref: tuple[Path, str] | None = None
    else:
        assert core_cache is not None
        adapter_key = _encode_adapter_cache_key(resolved_name)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        entry_id = f"{base_hardware}-tp{tp}-{stamp}"
        destination = Path(core_cache) / "adapters" / adapter_key / entry_id
        update_adapter_ref = (Path(core_cache) / "adapters" / "refs" / adapter_key, entry_id)

    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    adapter_window = choose_disjoint_device_window(
        base_allocations,
        base_reservations,
        world=tp,
        device=device,
    )
    cuda_dev = torch.device("cuda", device)
    mapped_va_spans = [
        (span.base_va, span.base_va + span.byte_length)
        for item in matched
        for span in (*item.base_spans, *item.read_only_spans)
    ]

    alias_guard: AliasedFixedVaGuard | None = None
    storage: CoreStorage | None = None

    with ModuleImages() as images:
        try:
            torch.cuda.set_device(device)
            torch.cuda.init()
            alias_guard = AliasedFixedVaGuard(device, mapped_va_spans)
            storage = CoreStorage(device=device, device_window=adapter_window)
            with storage:
                def _persist_tensor(src: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
                    contig = src.to(dtype=target_dtype).contiguous()
                    dst = persistent_empty(contig.shape, target_dtype, cuda_dev)
                    dst.copy_(contig)
                    storage.numeric_storage.record(dst)
                    return dst

                adapter_scale = _persist_tensor(torch.ones((1,), dtype=torch.float32), torch.float32)
                e2m1_lut: torch.Tensor | None = None
                if any(item.nvfp4 is not None for item in matched):
                    e2m1_lut = _persist_tensor(
                        torch.tensor(_FP4_E2M1_LUT_VALUES, dtype=torch.float32), torch.float32
                    )

                dense_ops: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                staged_ops: list[tuple[str, MatchedPatch, torch.Tensor, torch.Tensor]] = []
                owned_tensors: list[torch.Tensor] = [adapter_scale]
                if e2m1_lut is not None:
                    owned_tensors.append(e2m1_lut)

                for item in matched:
                    a_gpu = _persist_tensor(item.patch.lora_a, item.dtype)
                    b_scaled = _persist_tensor(
                        item.patch.lora_b.to(dtype=torch.float32) * item.patch.alpha_scale,
                        item.dtype,
                    )
                    owned_tensors.extend((a_gpu, b_scaled))
                    if item.is_staged:
                        staged_ops.append((str(item.view["name"]), item, a_gpu, b_scaled))
                    else:
                        base_t = tensor_from_pointer(
                            item.base_va,
                            shape=item.shape,
                            dtype=item.dtype,
                            device=cuda_dev,
                            nbytes=item.byte_length,
                        )
                        if tuple(base_t.stride()) != item.stride:
                            base_t = base_t.as_strided(item.shape, item.stride)
                        dense_ops.append((base_t, a_gpu, b_scaled))

                staging_buf: torch.Tensor | None = None
                staging_pool: Any = None
                export_zero_ranges: list[tuple[int, int]] = []
                staging_buffer_name: str | None = None
                if staged_ops:
                    max_staging_elems = max(
                        (
                            item.mxfp8.out_features * item.mxfp8.padded_in_features
                            if item.mxfp8 is not None
                            else item.nvfp4.out_features * item.nvfp4.padded_in_features  # type: ignore[union-attr]
                        )
                        for _, item, _, _ in staged_ops
                    )
                    staging_buf, staging_range, staging_pool = storage.isolated_zero_buffer(
                        (max_staging_elems,), torch.float32
                    )
                    export_zero_ranges.append(staging_range)
                    owned_tensors.append(staging_buf)
                    staging_buffer_name = "adapter_staging"

                graphs: dict[str, torch.cuda.CUDAGraph] = {}
                signatures: dict[str, GraphSignature] = {}
                patch_targets: dict[str, str] = {}
                buffers: dict[str, torch.Tensor] = {"adapter_scale": adapter_scale}
                if staging_buf is not None:
                    buffers["adapter_staging"] = staging_buf

                capture_stream = torch.cuda.Stream(device=cuda_dev)
                with torch.cuda.stream(capture_stream):
                    if dense_ops:
                        for base_t, a_gpu, b_gpu in dense_ops:
                            delta = torch.mm(b_gpu, a_gpu)
                            base_t.addcmul_(delta, adapter_scale)
                            del delta
                        torch.cuda.synchronize(device)
                        g_dense = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(g_dense, pool=storage.graph_pool, stream=capture_stream):
                            for base_t, a_gpu, b_gpu in dense_ops:
                                delta = torch.mm(b_gpu, a_gpu)
                                base_t.addcmul_(delta, adapter_scale)
                                del delta
                        g_dense.instantiate()
                        graphs["patch_accumulate"] = g_dense
                        signatures["patch_accumulate"] = GraphSignature(
                            kind="patch_accumulate",
                            batch_capacity=1,
                            token_capacity=1,
                            inputs=("adapter_scale",),
                        )

                    for idx, (target_key, item, a_gpu, b_gpu) in enumerate(staged_ops):
                        assert staging_buf is not None
                        if item.mxfp8 is not None:
                            mx = item.mxfp8
                            m_tiles = math.ceil(mx.out_features / _BLOCKSCALED_ROW_TILE)
                            k_tiles = math.ceil(
                                (mx.padded_in_features // _MXFP8_SCALE_VEC_SIZE) / _BLOCKSCALED_K_TILE
                            )
                            values_t = tensor_from_pointer(
                                item.base_va,
                                shape=(mx.out_features, mx.padded_in_features),
                                dtype=torch.float8_e4m3fn,
                                device=cuda_dev,
                                nbytes=item.byte_length,
                            )
                            scale_phys_t = tensor_from_pointer(
                                mx.scale_mma_span.base_va,
                                shape=(1, m_tiles, k_tiles, 32, 4, 4),
                                dtype=torch.uint8,
                                device=cuda_dev,
                                nbytes=mx.scale_mma_span.byte_length,
                            )
                            staged_2d = staging_buf[: mx.out_features * mx.padded_in_features].view(
                                mx.out_features, mx.padded_in_features
                            )

                            def _run_begin(
                                v=values_t, s=scale_phys_t, st=staged_2d
                            ) -> None:
                                mxfp8_begin_to_staging(v, s, st)

                            def _run_acc(
                                st=staged_2d, a=a_gpu, b=b_gpu, inf=mx.in_features
                            ) -> None:
                                accumulate_lora_to_staging(st, a, b, adapter_scale, inf)

                            def _run_commit(
                                st=staged_2d, v=values_t, s=scale_phys_t, inf=mx.in_features
                            ) -> None:
                                mxfp8_commit_from_staging(st, v, s, inf)
                        else:
                            fp4 = item.nvfp4
                            assert fp4 is not None and e2m1_lut is not None
                            m_tiles = math.ceil(fp4.out_features / _BLOCKSCALED_ROW_TILE)
                            k_tiles = math.ceil(
                                (fp4.padded_in_features // _NVFP4_SCALE_VEC_SIZE) / _BLOCKSCALED_K_TILE
                            )
                            values_t = tensor_from_pointer(
                                item.base_va,
                                shape=(fp4.out_features, fp4.padded_in_features // 2),
                                dtype=torch.uint8,
                                device=cuda_dev,
                                nbytes=item.byte_length,
                            )
                            scale_phys_t = tensor_from_pointer(
                                fp4.scale_mma_span.base_va,
                                shape=(1, m_tiles, k_tiles, 32, 4, 4),
                                dtype=torch.uint8,
                                device=cuda_dev,
                                nbytes=fp4.scale_mma_span.byte_length,
                            )
                            global_scale_t = tensor_from_pointer(
                                fp4.global_scale_span.base_va,
                                shape=(1,),
                                dtype=torch.float32,
                                device=cuda_dev,
                                nbytes=fp4.global_scale_span.byte_length,
                            )
                            staged_2d = staging_buf[
                                : fp4.out_features * fp4.padded_in_features
                            ].view(fp4.out_features, fp4.padded_in_features)

                            def _run_begin(
                                v=values_t,
                                s=scale_phys_t,
                                g=global_scale_t,
                                st=staged_2d,
                                kind=fp4.global_scale_kind,
                                lut=e2m1_lut,
                            ) -> None:
                                nvfp4_begin_to_staging(
                                    v, s, g, st, global_scale_kind=kind, e2m1_lut=lut
                                )

                            def _run_acc(
                                st=staged_2d, a=a_gpu, b=b_gpu, inf=fp4.in_features
                            ) -> None:
                                accumulate_lora_to_staging(st, a, b, adapter_scale, inf)

                            def _run_commit(
                                st=staged_2d,
                                v=values_t,
                                s=scale_phys_t,
                                g=global_scale_t,
                                inf=fp4.in_features,
                                kind=fp4.global_scale_kind,
                            ) -> None:
                                nvfp4_commit_from_staging(
                                    st, v, s, g, inf, global_scale_kind=kind
                                )

                        # Eager warmup before CUDA graph capture.
                        _run_begin()
                        _run_acc()
                        _run_commit()
                        torch.cuda.synchronize(device)

                        g_begin = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(g_begin, pool=storage.graph_pool, stream=capture_stream):
                            _run_begin()
                        g_begin.instantiate()
                        begin_name = f"patch_begin_{idx}"
                        graphs[begin_name] = g_begin
                        signatures[begin_name] = GraphSignature(
                            kind="patch_begin", batch_capacity=1, token_capacity=1, inputs=()
                        )
                        patch_targets[begin_name] = target_key

                        g_acc = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(g_acc, pool=storage.graph_pool, stream=capture_stream):
                            _run_acc()
                        g_acc.instantiate()
                        acc_name = f"patch_accumulate_{idx}"
                        graphs[acc_name] = g_acc
                        signatures[acc_name] = GraphSignature(
                            kind="patch_accumulate",
                            batch_capacity=1,
                            token_capacity=1,
                            inputs=("adapter_scale",),
                        )
                        patch_targets[acc_name] = target_key

                        g_commit = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(g_commit, pool=storage.graph_pool, stream=capture_stream):
                            _run_commit()
                        g_commit.instantiate()
                        commit_name = f"patch_commit_{idx}"
                        graphs[commit_name] = g_commit
                        signatures[commit_name] = GraphSignature(
                            kind="patch_commit", batch_capacity=1, token_capacity=1, inputs=()
                        )
                        patch_targets[commit_name] = target_key

                    torch.cuda.synchronize(device)

                graph_contracts = contract_mod.graph_contracts(
                    signatures,
                    {
                        "patch_begin": {},
                        "patch_accumulate": contract_mod.patch_inputs(),
                        "patch_commit": {},
                    },
                    continuation=None,
                    patch_targets=patch_targets,
                )
                mc = contract_mod.model_contract(
                    vocabulary=0,
                    input_vocabulary=0,
                    page_tokens=0,
                    graphs=graph_contracts,
                    frontend=None,
                )

                class _AdapterPreparedExecution(PreparedExecution):
                    def close(self) -> None:
                        for g in self.graphs.values():
                            reset = getattr(g, "reset", None)
                            if callable(reset):
                                reset()
                        if alias_guard is not None:
                            alias_guard.close()

                resources: list[Any] = list(owned_tensors)
                if staging_pool is not None:
                    resources.append(staging_pool)
                prepared = _AdapterPreparedExecution(
                    device=device,
                    graphs=graphs,
                    buffers=buffers,
                    signatures=signatures,
                    max_active=1,
                    resources=tuple(resources),
                    export_zero_ranges=tuple(export_zero_ranges),
                    export_excluded_external_ranges=alias_guard.reservation_ranges,
                )
                prepared.server_config = _build_adapter_server_config(
                    adapter_name=resolved_name,
                    base_model_identity=base_model_identity,
                    base_core_id_hex=base_core_id_hex,
                    model_contract=mc,
                    adapter_base_spans=adapter_base_spans,
                    default_scale=default_scale,
                    staging_buffer=staging_buffer_name,
                )
                prepared.core_data = None
                prepared.rebuild_weights = None

                with export_options(core_cache):
                    export_result = export_core(
                        prepared,
                        images,
                        storage,
                        destination,
                        options={},
                        publisher=publisher,
                        progress=progress,
                        console=console,
                        staging=staging,
                        form=form,
                        use_cache=False,
                    )
        finally:
            if alias_guard is not None:
                alias_guard.close()
            if storage is not None:
                storage.close()

    if update_adapter_ref is not None:
        ref_path, entry_id = update_adapter_ref
        _atomic_write_text(ref_path, f"{entry_id}\n")

    return {
        "adapter_name": resolved_name,
        "base_model_identity": base_model_identity,
        "base_core_id": base_core_id_hex,
        "path": str(destination),
        "patched_weights": len(matched),
        "touched_bytes": sum(span.byte_length for item in matched for span in item.base_spans),
        "form": export_result.form,
    }


def cli_export_adapter(args) -> int:
    """CLI handler for `ignition export-adapter`."""
    from ignition.cli.config import Configuration
    from ignition.cli.publishing import public_profiles
    from ignition.cli.serve import signing_publisher

    configuration = Configuration.load(args.config)
    core_cache = args.core_cache or configuration.core_cache
    hub_cache = args.hub_cache or configuration.hub_cache
    staging = args.staging or configuration.export_staging
    publisher = signing_publisher(args, configuration)
    profiles = public_profiles(args, configuration, publisher=publisher)

    summary = export_peft_lora_adapter(
        base_core=args.base_core,
        adapter_source=args.adapter,
        publisher=publisher,
        source_profiles=profiles,
        output_path=args.output,
        core_cache=core_cache,
        hub_cache=hub_cache,
        staging=staging,
        adapter_name=args.name,
        default_scale=args.default_scale,
        weight_name=args.weight_name,
        deployment=args.deployment,
        device=args.gpu,
        nvfp4_global_scale_kind=args.nvfp4_global_scale_kind,
        form=args.form,
    )
    print(json.dumps(summary, indent=2))
    return 0


def register_cli_commands(add_command) -> None:
    """Register `ignition export-adapter` on the shared Ignition CLI."""
    sub = add_command(
        "export-adapter",
        cli_export_adapter,
        "Export a signed PEFT LoRA dynamic weight-patching adapter core bound to a prepared base core",
    )
    sub.add_argument("--base-core", required=True, help="Prepared base core path or MODEL[@VERSION]")
    sub.add_argument(
        "--adapter",
        required=True,
        help="Local PEFT directory, .safetensors file, or Hugging Face LoRA repository",
    )
    sub.add_argument("--name", default=None, help="Adapter identifier (defaults to checkpoint name)")
    sub.add_argument("--output", type=Path, default=None, help="Explicit output directory")
    sub.add_argument("--default-scale", type=float, default=1.0, help="Default FP32 adapter scale")
    sub.add_argument("--weight-name", default=None, help="Explicit .safetensors filename inside adapter directory/repo")
    sub.add_argument("--deployment", default=None, help="Explicit deployment ID for multi-deployment base cores")
    sub.add_argument("--gpu", type=int, default=0, help="CUDA device ordinal used for graph capture")
    sub.add_argument(
        "--nvfp4-global-scale-kind",
        choices=("multiplier", "reciprocal"),
        default="multiplier",
        help="Global scale convention for NVFP4 base linear weights",
    )
    sub.add_argument("--form", choices=("directory", "packed"), default="directory")
    sub.add_argument("--core-cache", type=Path, default=None)
    sub.add_argument("--hub-cache", type=Path, default=None)
    sub.add_argument("--staging", type=Path, default=None)
    sub.add_argument("--signing-key", type=Path, default=None)
    sub.add_argument("--publisher", default=None)
    sub.add_argument("--publisher-key", dest="publisher_keys", action="append", default=[])
