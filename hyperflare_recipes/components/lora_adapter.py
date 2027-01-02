# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline preparation and signed core export for Hugging Face PEFT LoRA adapters.

Supports BF16/FP16/FP32, MXFP8 (`MXFP8LinearWeight`, including `scale_rows` sync and
row-tiled staging for tall projections such as `lm_head`), 128x128 Block-FP8 (FP32
block scales), 2-D NVFP4 (`NVFP4LinearWeight`), fused multi-projection row slices
(e.g. `qkv_a_proj`, KDA `qkv`, `gate_up`), and 3-D stacked `nvfp4_csf` (`w4a16_mma_packed`)
routed MoE experts via a fused SM120 Triton tile kernel (`_nvfp4_w4a16_patch_tile_kernel`)
with deterministic unbiased stochastic rounding (SR) or RTN and per-expert FP8/BF16 LoRA
factors. `export_peft_lora_adapter` supports both single-rank (`TP=1`) and multi-rank
(`TP>1`) base cores via spawned per-rank capture workers assembled into one signed adapter
core. Dense floating-point targets patch in place inside a single `PATCH_ACCUMULATE` graph;
quantized targets emit per-target `(PATCH_BEGIN, PATCH_ACCUMULATE, PATCH_COMMIT)` triples
over a cohort-shared FP32/uint8 `adapter_staging` buffer.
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
import triton
import triton.language as tl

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
_MXFP8_SCALE_ROWS_SUFFIXES: tuple[str, ...] = (".weight.scale_rows", ".scale_rows")
_BLOCK_FP8_VALUES_SUFFIXES: tuple[str, ...] = (".values", ".weight.values")
_BLOCK_FP8_SCALE_SUFFIXES: tuple[str, ...] = (".scales", ".weight.scales")
_BLOCK_FP8_BLOCK_SIZE = 128
_MXFP8_MAX_STAGE_ROWS = 8192
_NVFP4_VALUES_SUFFIXES: tuple[str, ...] = (".values", ".weight.values")
_NVFP4_SCALE_SUFFIXES: tuple[str, ...] = (".scale_mma", ".weight.scale_mma")
_NVFP4_GLOBAL_SCALE_SUFFIXES: tuple[str, ...] = (".global_scale", ".weight.global_scale")
_GLM53_EXPERT_RE = re.compile(
    r"^(?:model\.language_model|language_model|model)\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$"
)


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
    """Paired packed MXFP8 (`values` + `scale_mma` + optional `scale_rows`) base-weight metadata."""

    values_view: Mapping[str, Any]
    scale_mma_view: Mapping[str, Any]
    scale_mma_span: BaseWeightSpan
    in_features: int
    padded_in_features: int
    out_features: int
    scale_rows_view: Mapping[str, Any] | None = None
    scale_rows_span: BaseWeightSpan | None = None


@dataclass(frozen=True)
class MatchedBlockFp8Target:
    """Paired 128x128 Block-FP8 (`values` float8_e4m3fn + `scales` float32) base-weight metadata."""

    values_view: Mapping[str, Any]
    scales_view: Mapping[str, Any]
    scales_span: BaseWeightSpan
    in_features: int
    out_features: int
    block_size: int = _BLOCK_FP8_BLOCK_SIZE


@dataclass(frozen=True)
class LoraSlicePatch:
    """One LoRA patch bound to a row range `[row_start, row_end)` of a (possibly fused) base weight."""

    patch: LoraPatch
    row_start: int
    row_end: int


@dataclass(frozen=True)
class MatchedNvfp4CsfMoeTarget:
    """One routed MoE layer's `nvfp4_csf` (`w4a16_mma_packed`) expert weights and stacked LoRA factors."""

    layer_index: int
    prefix: str
    num_experts: int
    hidden_size: int
    local_intermediate: int
    w1_row_rotation: int
    w1_fp4_span: BaseWeightSpan
    w2_fp4_span: BaseWeightSpan
    csf1_span: BaseWeightSpan
    csf2_span: BaseWeightSpan
    w1_alphas_span: BaseWeightSpan
    w2_alphas_span: BaseWeightSpan
    gate_a: torch.Tensor | None  # (E, r, hidden) float32 on CPU
    gate_b: torch.Tensor | None  # (E, local_inter, r) float32 pre-scaled by alpha_scale on CPU
    up_a: torch.Tensor | None    # (E, r, hidden) float32 on CPU
    up_b: torch.Tensor | None    # (E, local_inter, r) float32 pre-scaled by alpha_scale on CPU
    down_a: torch.Tensor | None  # (E, r, local_inter) float32 on CPU
    down_b: torch.Tensor | None  # (E, hidden, r) float32 pre-scaled by alpha_scale on CPU
    matched_patch_count: int = 0

    @property
    def base_spans(self) -> tuple[BaseWeightSpan, ...]:
        spans: list[BaseWeightSpan] = []
        if self.gate_a is not None or self.up_a is not None:
            spans.append(self.w1_fp4_span)
        if self.down_a is not None:
            spans.append(self.w2_fp4_span)
        return tuple(spans)

    @property
    def read_only_spans(self) -> tuple[BaseWeightSpan, ...]:
        return (self.csf1_span, self.csf2_span, self.w1_alphas_span, self.w2_alphas_span)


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
    """One or more LoRA patches bound to one verified BF16/FP16/FP32, MXFP8, Block-FP8, or NVFP4 base weight."""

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
    block_fp8: MatchedBlockFp8Target | None = None
    nvfp4: MatchedNvfp4Target | None = None
    slices: tuple[LoraSlicePatch, ...] = ()

    @property
    def effective_slices(self) -> tuple[LoraSlicePatch, ...]:
        if self.slices:
            return self.slices
        return (LoraSlicePatch(patch=self.patch, row_start=0, row_end=int(self.shape[0])),)

    @property
    def is_staged(self) -> bool:
        return self.mxfp8 is not None or self.block_fp8 is not None or self.nvfp4 is not None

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
            if self.mxfp8.scale_rows_span is not None:
                return (primary, self.mxfp8.scale_mma_span, self.mxfp8.scale_rows_span)
            return (primary, self.mxfp8.scale_mma_span)
        if self.block_fp8 is not None:
            return (primary, self.block_fp8.scales_span)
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
    module_key_filter: Callable[[str], bool] | None = None,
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
            if module_key_filter is not None:
                module_key, _role = _split_lora_tensor_key(key)
                if not module_key_filter(module_key):
                    continue
            tensors[key] = handle.get_tensor(key)
    return parse_peft_lora_state_dict(tensors, config=config, default_alpha=default_alpha)


def shard_lora_patch_for_rank(
    patch: LoraPatch,
    *,
    target_out: int,
    target_in: int,
    rank: int,
    world_size: int,
    row_offset: int | None = None,
    col_offset: int | None = None,
) -> LoraPatch:
    """Shard a full-model LoRA `(lora_a, lora_b)` to match one TP rank's weight geometry.

    Infers column-parallel, row-parallel, or replicated placement strictly from
    `(target_out, target_in)` relative to `patch.delta_shape` without model-name rules.
    Optional `row_offset`/`col_offset` support unequal alignment-padded TP partitions.
    """
    full_out, full_in = patch.delta_shape
    if target_out == full_out and target_in == full_in:
        return patch
    if world_size <= 1:
        raise UsageError(
            f"adapter target {patch.target_key!r} delta shape {(full_out, full_in)} does not "
            f"match base weight shape {(target_out, target_in)}"
        )
    if target_in == full_in and (row_offset is not None or target_out * world_size == full_out):
        start = rank * target_out if row_offset is None else int(row_offset)
        if start < 0 or start + target_out > full_out:
            raise UsageError(
                f"adapter target {patch.target_key!r} row slice [{start}, {start + target_out}) "
                f"exceeds full_out={full_out}"
            )
        return LoraPatch(
            target_key=patch.target_key,
            lora_a=patch.lora_a,
            lora_b=patch.lora_b[start : start + target_out, :].contiguous(),
            alpha_scale=patch.alpha_scale,
        )
    if target_out == full_out and (col_offset is not None or target_in * world_size == full_in):
        start = rank * target_in if col_offset is None else int(col_offset)
        if start < 0 or start + target_in > full_in:
            raise UsageError(
                f"adapter target {patch.target_key!r} col slice [{start}, {start + target_in}) "
                f"exceeds full_in={full_in}"
            )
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


def _normalize_base_view(view: Any) -> Mapping[str, Any]:
    """Normalize either a dict or a `PreparedWeightViewSpec` into a uniform mapping."""
    if isinstance(view, Mapping):
        return view
    alloc_name = str(getattr(view, "allocation_name", "") or "")
    raw_alloc = getattr(view, "allocation", None)
    alloc_index = int(raw_alloc) if isinstance(raw_alloc, int) else None
    raw_packing = getattr(view, "packing", None)
    packing: Mapping[str, Any] | None = None
    if isinstance(raw_packing, Mapping):
        packing = raw_packing
    elif raw_packing is not None:
        packing = {
            "format": str(getattr(raw_packing, "format", "")),
            "block_size": int(getattr(raw_packing, "block_size", 0)),
            "group_size": int(getattr(raw_packing, "group_size", 0)),
            "row_rotation": int(getattr(raw_packing, "row_rotation", 0)),
        }
    return {
        "name": str(view.name),
        "allocation": alloc_name if alloc_name else str(raw_alloc),
        "allocation_index": alloc_index,
        "memory": str(getattr(view, "memory", "device")),
        "dtype": str(view.dtype),
        "shape": tuple(int(d) for d in view.shape),
        "stride": tuple(int(s) for s in view.stride),
        "offset": int(view.offset),
        "nbytes": int(view.nbytes),
        "packing": packing,
    }


def _validate_device_weight_view(
    view: Mapping[str, Any],
    alloc_by_name: Mapping[str, Mapping[str, Any]],
    alloc_by_index: Mapping[int, Mapping[str, Any]] | None = None,
) -> BaseWeightSpan:
    raw_alloc = str(view["allocation"])
    alloc = alloc_by_name.get(raw_alloc)
    if alloc is None and alloc_by_index is not None:
        alloc_index = view.get("allocation_index")
        if alloc_index is not None:
            alloc = alloc_by_index.get(int(alloc_index))
        elif raw_alloc.isdigit():
            alloc = alloc_by_index.get(int(raw_alloc))
    if alloc is None:
        raise PreparationError(
            f"base weight view {view['name']!r} references missing allocation {raw_alloc!r}"
        )
    alloc_name = str(alloc["name"])
    # Protobuf `runtime_core.proto`: `enum Memory { DEVICE = 0; MAPPED_HOST = 1; PEER = 2; }`.
    if alloc.get("memory") not in ("device", "DEVICE", 0, None):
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


_GLM53_LAYER_RE = re.compile(
    r"^(?:model\.language_model|language_model|model)\.layers\.(\d+)\.(.+)$"
)


@dataclass(frozen=True)
class _TargetMapping:
    """Maps a PEFT module key to a base core prefix and optional fused row-slice selector."""

    prefix: str
    slice_bounds: tuple[int, int] | None = None  # explicit (row_start, row_end)
    equal_slice: tuple[int, int] | None = None  # (slice_index, slice_count)


def _glm53_target_mapping(module_key: str) -> _TargetMapping | None:
    """Map Hugging Face `Glm5NextForConditionalGeneration` PEFT keys to `glm53` base view prefixes."""
    if module_key == "lm_head":
        return _TargetMapping(prefix="weights.head")
    m = _GLM53_LAYER_RE.match(module_key)
    if m is None:
        return None
    layer = int(m.group(1))
    sub = m.group(2)
    base = f"weights.layers[{layer}]"
    # KDA linear-attention fused QKV (`q_proj`, `k_proj`, `v_proj`) -> 3 equal row slices.
    if sub == "self_attn.q_proj":
        return _TargetMapping(prefix=f"{base}.attention['input_proj'].parts[0]", equal_slice=(0, 3))
    if sub == "self_attn.k_proj":
        return _TargetMapping(prefix=f"{base}.attention['input_proj'].parts[0]", equal_slice=(1, 3))
    if sub == "self_attn.v_proj":
        return _TargetMapping(prefix=f"{base}.attention['input_proj'].parts[0]", equal_slice=(2, 3))
    # MLA fused input projection (`q_a_proj` [0:1536], `kv_a_proj_with_mqa` [1536:2048]).
    if sub == "self_attn.q_a_proj":
        return _TargetMapping(prefix=f"{base}.attention['qkv_a_proj'].parts[0]", slice_bounds=(0, 1536))
    if sub == "self_attn.kv_a_proj_with_mqa":
        return _TargetMapping(prefix=f"{base}.attention['qkv_a_proj'].parts[0]", slice_bounds=(1536, 2048))
    if sub == "self_attn.o_proj":
        return _TargetMapping(prefix=f"{base}.attention['o_proj']")
    # Dense MLP (`layers[0..2]`): fused `gate_up` + standalone `down`.
    if sub == "mlp.gate_proj":
        return _TargetMapping(prefix=f"{base}.mlp.gate_up", equal_slice=(0, 2))
    if sub == "mlp.up_proj":
        return _TargetMapping(prefix=f"{base}.mlp.gate_up", equal_slice=(1, 2))
    if sub == "mlp.down_proj":
        return _TargetMapping(prefix=f"{base}.mlp.down")
    # MoE shared expert (`layers[3..44]`): fused `shared.gate_up` + standalone `shared.down`.
    if sub == "mlp.shared_experts.gate_proj":
        return _TargetMapping(prefix=f"{base}.mlp.shared.gate_up", equal_slice=(0, 2))
    if sub == "mlp.shared_experts.up_proj":
        return _TargetMapping(prefix=f"{base}.mlp.shared.gate_up", equal_slice=(1, 2))
    if sub == "mlp.shared_experts.down_proj":
        return _TargetMapping(prefix=f"{base}.mlp.shared.down")
    return None


def _candidate_mappings(
    module_key: str,
    key_normalizer: Callable[[str], str] | None,
    view_by_name: Mapping[str, Mapping[str, Any]],
) -> list[_TargetMapping]:
    mappings: list[_TargetMapping] = []
    seen: set[tuple[str, tuple[int, int] | None, tuple[int, int] | None]] = set()

    def _add(item: _TargetMapping) -> None:
        sig = (item.prefix, item.slice_bounds, item.equal_slice)
        if sig not in seen:
            seen.add(sig)
            mappings.append(item)

    for prefix in _candidate_prefixes(module_key, key_normalizer):
        _add(_TargetMapping(prefix=prefix))

    # Auto-detect GLM-5.3-Flash (`glm53`) bracketed weight catalog views.
    if any(k.startswith("weights.layers[") or k.startswith("weights.head") for k in view_by_name):
        glm = _glm53_target_mapping(module_key)
        if glm is not None:
            _add(glm)
    return mappings


def _resolve_slice_bounds(
    mapping: _TargetMapping,
    total_out: int,
) -> tuple[int, int]:
    if mapping.slice_bounds is not None:
        row_start, row_end = mapping.slice_bounds
        if row_start < 0 or row_end <= row_start or row_end > total_out:
            raise UsageError(
                f"fused slice [{row_start}, {row_end}) out of bounds for {mapping.prefix!r} "
                f"(total_out={total_out})"
            )
        return row_start, row_end
    if mapping.equal_slice is not None:
        idx, count = mapping.equal_slice
        if total_out % count != 0:
            raise UsageError(
                f"fused target {mapping.prefix!r} out_features={total_out} not divisible by {count}"
            )
        part = total_out // count
        return idx * part, (idx + 1) * part
    return 0, total_out


def _check_scale_rows_layout(
    view: Mapping[str, Any],
    out_features: int,
    k_blocks: int,
) -> None:
    shape = tuple(int(d) for d in view["shape"])
    stride = tuple(int(s) for s in view["stride"])
    expected_bytes = out_features * k_blocks
    if shape == (1, out_features, k_blocks) and stride == (out_features * k_blocks, k_blocks, 1):
        pass
    elif shape == (out_features, k_blocks) and stride == (k_blocks, 1):
        pass
    else:
        raise UsageError(
            f"MXFP8 scale_rows view {view['name']!r} layout mismatch: "
            f"got shape={shape} stride={stride}, expected (1, {out_features}, {k_blocks})"
        )
    if int(view["nbytes"]) != expected_bytes:
        raise UsageError(
            f"MXFP8 scale_rows view {view['name']!r} nbytes {view['nbytes']} != {expected_bytes}"
        )


def _check_block_fp8_scales_layout(
    view: Mapping[str, Any],
    out_features: int,
    in_features: int,
    block_size: int = _BLOCK_FP8_BLOCK_SIZE,
) -> None:
    if out_features % block_size != 0 or in_features % block_size != 0:
        raise UsageError(
            f"Block-FP8 weight shape {(out_features, in_features)} must be divisible by {block_size}"
        )
    bm, bk = out_features // block_size, in_features // block_size
    shape = tuple(int(d) for d in view["shape"])
    stride = tuple(int(s) for s in view["stride"])
    if str(view["dtype"]).lower() != "float32":
        raise UsageError(f"Block-FP8 scales view {view['name']!r} must be float32, got {view['dtype']!r}")
    if shape != (bm, bk) or stride != (bk, 1) or int(view["nbytes"]) != bm * bk * 4:
        raise UsageError(
            f"Block-FP8 scales view {view['name']!r} layout mismatch: "
            f"got shape={shape} stride={stride} nbytes={view['nbytes']}, "
            f"expected ({bm}, {bk}) contiguous float32"
        )


def resolve_base_views(
    patches: Sequence[LoraPatch],
    base_views: Sequence[Mapping[str, Any]],
    base_allocations: Sequence[Mapping[str, Any]],
    *,
    rank: int = 0,
    world_size: int = 1,
    nvfp4_global_scale_kind: str = "multiplier",
    key_normalizer: Callable[[str], str] | None = None,
    skip_unmatched: bool = False,
) -> list[MatchedPatch]:
    """Match PEFT LoRA patches against verified BF16/FP16/FP32, MXFP8, Block-FP8, or NVFP4 base views.

    Multiple PEFT patches targeting disjoint row slices of one fused base projection (such as
    `qkv_a_proj`, KDA `input_proj.parts[0]`, or `gate_up`) are grouped into a single `MatchedPatch`
    so staged targets dequantize once, accumulate all slices in FP32, and requantize once.
    """
    if nvfp4_global_scale_kind not in ("multiplier", "reciprocal"):
        raise UsageError(
            f"nvfp4_global_scale_kind must be 'multiplier' or 'reciprocal', got {nvfp4_global_scale_kind!r}"
        )
    alloc_by_name = {str(a["name"]): a for a in base_allocations}
    alloc_by_index = {
        int(a["index"]): a for a in base_allocations if a.get("index") is not None
    }
    normalized_views = tuple(_normalize_base_view(v) for v in base_views)
    view_by_name = {str(v["name"]): v for v in normalized_views}
    grouped_by_view: dict[str, tuple[MatchedPatch, list[LoraSlicePatch]]] = {}

    def _record_match(base_match: MatchedPatch, slice_patch: LoraSlicePatch) -> None:
        vname = str(base_match.view["name"])
        existing = grouped_by_view.get(vname)
        if existing is None:
            grouped_by_view[vname] = (base_match, [slice_patch])
            return
        _prev_match, slice_list = existing
        for prev in slice_list:
            if not (slice_patch.row_end <= prev.row_start or slice_patch.row_start >= prev.row_end):
                raise UsageError(
                    f"overlapping LoRA row slices on base view {vname!r}: "
                    f"{prev.patch.target_key!r} [{prev.row_start}, {prev.row_end}) vs "
                    f"{slice_patch.patch.target_key!r} [{slice_patch.row_start}, {slice_patch.row_end})"
                )
        slice_list.append(slice_patch)

    for patch in patches:
        mappings = _candidate_mappings(patch.target_key, key_normalizer, view_by_name)
        matched_this = False

        for mapping in mappings:
            prefix = mapping.prefix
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
                row_start, row_end = _resolve_slice_bounds(mapping, shape[0])
                slice_out = row_end - row_start
                sharded = shard_lora_patch_for_rank(
                    patch,
                    target_out=slice_out,
                    target_in=shape[1],
                    rank=rank,
                    world_size=world_size,
                )
                span = _validate_device_weight_view(view, alloc_by_name, alloc_by_index)
                base_match = MatchedPatch(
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
                _record_match(base_match, LoraSlicePatch(sharded, row_start, row_end))
                matched_this = True
                break
            if matched_this:
                break

            # 2. Paired MXFP8 (`float8_e4m3fn` values + `F8_128x4` UE8M0 scale_mma + optional scale_rows).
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
                row_start, row_end = _resolve_slice_bounds(mapping, val_m)
                slice_out = row_end - row_start
                full_out, full_in = patch.delta_shape
                in_candidates = [full_in] + ([full_in // world_size] if world_size > 1 and full_in % world_size == 0 else [])
                in_features = next(
                    (k for k in in_candidates if ((k + 127) // 128) * 128 == val_k_pad),
                    val_k_pad,
                )
                sharded = shard_lora_patch_for_rank(
                    patch,
                    target_out=slice_out,
                    target_in=in_features,
                    rank=rank,
                    world_size=world_size,
                )
                values_span = _validate_device_weight_view(mx_vals, alloc_by_name, alloc_by_index)
                scale_span = _validate_device_weight_view(mx_scale, alloc_by_name, alloc_by_index)
                if val_stride != (val_k_pad, 1) or values_span.byte_length != val_m * val_k_pad:
                    raise UsageError(f"MXFP8 values view {mx_vals['name']!r} must be contiguous row-major")
                _check_f8_128x4_layout(mx_scale, val_m, val_k_pad, _MXFP8_SCALE_VEC_SIZE)
                mx_scale_rows = next(
                    (
                        view_by_name[f"{prefix}{suf}"]
                        for suf in _MXFP8_SCALE_ROWS_SUFFIXES
                        if f"{prefix}{suf}" in view_by_name
                    ),
                    None,
                )
                scale_rows_span: BaseWeightSpan | None = None
                if mx_scale_rows is not None:
                    _check_scale_rows_layout(mx_scale_rows, val_m, val_k_pad // _MXFP8_SCALE_VEC_SIZE)
                    scale_rows_span = _validate_device_weight_view(
                        mx_scale_rows, alloc_by_name, alloc_by_index
                    )
                base_match = MatchedPatch(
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
                        scale_rows_view=mx_scale_rows,
                        scale_rows_span=scale_rows_span,
                    ),
                )
                _record_match(base_match, LoraSlicePatch(sharded, row_start, row_end))
                matched_this = True
                break

            # 3. Paired 128x128 Block-FP8 (`float8_e4m3fn` values + `float32` scales).
            bfp8_vals = next(
                (
                    view_by_name[f"{prefix}{suf}"]
                    for suf in _BLOCK_FP8_VALUES_SUFFIXES
                    if f"{prefix}{suf}" in view_by_name
                    and str(view_by_name[f"{prefix}{suf}"]["dtype"]).lower() == "float8_e4m3fn"
                ),
                None,
            )
            bfp8_scales = next(
                (
                    view_by_name[f"{prefix}{suf}"]
                    for suf in _BLOCK_FP8_SCALE_SUFFIXES
                    if f"{prefix}{suf}" in view_by_name
                    and str(view_by_name[f"{prefix}{suf}"]["dtype"]).lower() == "float32"
                ),
                None,
            )
            if bfp8_vals is not None and bfp8_scales is not None:
                val_shape = tuple(int(d) for d in bfp8_vals["shape"])
                val_stride = tuple(int(s) for s in bfp8_vals["stride"])
                if len(val_shape) != 2:
                    raise UsageError(f"Block-FP8 values view {bfp8_vals['name']!r} must be 2-D")
                val_m, val_k = val_shape
                row_start, row_end = _resolve_slice_bounds(mapping, val_m)
                slice_out = row_end - row_start
                sharded = shard_lora_patch_for_rank(
                    patch,
                    target_out=slice_out,
                    target_in=val_k,
                    rank=rank,
                    world_size=world_size,
                )
                values_span = _validate_device_weight_view(bfp8_vals, alloc_by_name, alloc_by_index)
                scales_span = _validate_device_weight_view(bfp8_scales, alloc_by_name, alloc_by_index)
                if val_stride != (val_k, 1) or values_span.byte_length != val_m * val_k:
                    raise UsageError(f"Block-FP8 values view {bfp8_vals['name']!r} must be contiguous row-major")
                _check_block_fp8_scales_layout(bfp8_scales, val_m, val_k, _BLOCK_FP8_BLOCK_SIZE)
                base_match = MatchedPatch(
                    patch=sharded,
                    view=bfp8_vals,
                    allocation_name=values_span.allocation_name,
                    allocation_fixed_va=values_span.allocation_fixed_va,
                    byte_offset=values_span.byte_offset,
                    byte_length=values_span.byte_length,
                    base_va=values_span.base_va,
                    dtype=torch.bfloat16,
                    shape=val_shape,
                    stride=val_stride,
                    block_fp8=MatchedBlockFp8Target(
                        values_view=bfp8_vals,
                        scales_view=bfp8_scales,
                        scales_span=scales_span,
                        in_features=val_k,
                        out_features=val_m,
                        block_size=_BLOCK_FP8_BLOCK_SIZE,
                    ),
                )
                _record_match(base_match, LoraSlicePatch(sharded, row_start, row_end))
                matched_this = True
                break

            # 4. Paired NVFP4 (`uint8` packed E2M1 values + `F8_128x4` E4M3 scale_mma + f32 global_scale).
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
                row_start, row_end = _resolve_slice_bounds(mapping, val_m)
                slice_out = row_end - row_start
                full_out, full_in = patch.delta_shape
                in_candidates = [full_in] + ([full_in // world_size] if world_size > 1 and full_in % world_size == 0 else [])
                in_features = next(
                    (k for k in in_candidates if k <= val_k_pad and ((k + 15) // 16) * 16 <= val_k_pad),
                    val_k_pad,
                )
                sharded = shard_lora_patch_for_rank(
                    patch,
                    target_out=slice_out,
                    target_in=in_features,
                    rank=rank,
                    world_size=world_size,
                )
                values_span = _validate_device_weight_view(fp4_vals, alloc_by_name, alloc_by_index)
                scale_span = _validate_device_weight_view(fp4_scale, alloc_by_name, alloc_by_index)
                global_span = _validate_device_weight_view(fp4_global, alloc_by_name, alloc_by_index)
                if val_stride != (val_k_packed, 1) or values_span.byte_length != val_m * val_k_packed:
                    raise UsageError(f"NVFP4 values view {fp4_vals['name']!r} must be contiguous row-major")
                if str(fp4_global["dtype"]).lower() != "float32" or global_span.byte_length != 4:
                    raise UsageError(
                        f"NVFP4 global_scale view {fp4_global['name']!r} must be scalar float32"
                    )
                _check_f8_128x4_layout(fp4_scale, val_m, val_k_pad, _NVFP4_SCALE_VEC_SIZE)
                base_match = MatchedPatch(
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
                _record_match(base_match, LoraSlicePatch(sharded, row_start, row_end))
                matched_this = True
                break

        if not matched_this:
            if skip_unmatched:
                continue
            tried = [m.prefix for m in mappings]
            raise UsageError(
                f"PEFT LoRA target {patch.target_key!r} did not match any BF16/FP16/FP32, MXFP8, "
                f"Block-FP8, or NVFP4 weight view in the base core (tried prefixes: {tried})"
            )

    matched: list[MatchedPatch] = []
    for base_match, slice_list in grouped_by_view.values():
        slice_list.sort(key=lambda s: s.row_start)
        matched.append(
            MatchedPatch(
                patch=slice_list[0].patch,
                view=base_match.view,
                allocation_name=base_match.allocation_name,
                allocation_fixed_va=base_match.allocation_fixed_va,
                byte_offset=base_match.byte_offset,
                byte_length=base_match.byte_length,
                base_va=base_match.base_va,
                dtype=base_match.dtype,
                shape=base_match.shape,
                stride=base_match.stride,
                mxfp8=base_match.mxfp8,
                block_fp8=base_match.block_fp8,
                nvfp4=base_match.nvfp4,
                slices=tuple(slice_list),
            )
        )
    if not matched:
        raise UsageError("PEFT LoRA checkpoint matched zero weight views in the base core")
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


def _kernel_store_(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Write `src` into `dst` via an elementwise kernel rather than `cuGraphMemcpyNode`.

    `heliopause` requires `CU_GRAPH_NODE_TYPE_MEMCPY` endpoints to lie inside the adapter core's
    own allocations, whereas kernel launch arguments may reference verified external base-core
    fixed VAs mapped through `AliasedFixedVaGuard`. Contiguous same-dtype `dst.copy_(src)` lowers
    to `cudaMemcpyAsync` and fails serialization on external base weight spans.
    """
    if dst.dtype == torch.uint8:
        torch.bitwise_or(src.reshape(dst.shape), 0, out=dst)
        return
    if dst.dtype == torch.float32:
        torch.bitwise_or(
            src.contiguous().reshape(-1).view(torch.int32),
            0,
            out=dst.reshape(-1).view(torch.int32),
        )
        return
    if dst.dtype != src.dtype:
        dst.copy_(src.reshape(dst.shape))
        return
    torch.bitwise_or(
        src.contiguous().reshape(-1).view(torch.uint8),
        0,
        out=dst.reshape(-1).view(torch.uint8),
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
    swizzled = padded.view(1, m_tiles, 4, 32, k_tiles, 4).permute(0, 1, 4, 3, 2, 5)
    torch.bitwise_or(swizzled, 0, out=scale_mma_phys_dst)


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
    *,
    row_start: int = 0,
    row_end: int | None = None,
) -> None:
    """Accumulate `adapter_scale * (lora_b @ lora_a)` into FP32 `staged_2d[row_start:row_end, :in_features]`."""
    delta = torch.mm(lora_b, lora_a).to(torch.float32)
    r_end = staged_2d.shape[0] if row_end is None else row_end
    if row_start == 0 and r_end == staged_2d.shape[0] and in_features == staged_2d.shape[1]:
        staged_2d.addcmul_(delta, adapter_scale)
    else:
        staged_2d[row_start:r_end, :in_features].addcmul_(delta, adapter_scale)


def mxfp8_commit_from_staging(
    staged_2d: torch.Tensor,
    values_dst: torch.Tensor,
    scale_mma_phys_dst: torch.Tensor,
    in_features: int,
    *,
    scale_rows_dst: torch.Tensor | None = None,
) -> None:
    """Requantize FP32 `staged_2d` into MXFP8 `(values_dst, scale_mma_phys_dst[, scale_rows_dst])`."""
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
    if scale_rows_dst is not None:
        _kernel_store_(scale_rows_dst, scale_u8.view(scale_rows_dst.shape))
    scale_f32 = torch.exp2(exponent)
    clamped = (blocks / scale_f32.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    values_dst.copy_(clamped.view(out_features, padded_in))


def block_fp8_begin_to_staging(
    values_src: torch.Tensor,
    scales_src: torch.Tensor,
    staged_2d: torch.Tensor,
    *,
    block_size: int = _BLOCK_FP8_BLOCK_SIZE,
) -> None:
    """Dequantize 128x128 Block-FP8 `(values, float32 scales)` into FP32 `staged_2d`."""
    out_features, in_features = values_src.shape
    bm, bk = out_features // block_size, in_features // block_size
    staged_2d.copy_(values_src)
    staged_2d.view(bm, block_size, bk, block_size).mul_(scales_src.view(bm, 1, bk, 1))


def block_fp8_commit_from_staging(
    staged_2d: torch.Tensor,
    values_dst: torch.Tensor,
    scales_dst: torch.Tensor,
    *,
    block_size: int = _BLOCK_FP8_BLOCK_SIZE,
) -> None:
    """Requantize FP32 `staged_2d` into 128x128 Block-FP8 `(values_dst, float32 scales_dst)`."""
    out_features, in_features = values_dst.shape
    bm, bk = out_features // block_size, in_features // block_size
    blocks = staged_2d.view(bm, block_size, bk, block_size)
    max_abs = blocks.abs().amax(dim=(1, 3))
    scales_new = torch.where(
        max_abs > 0.0,
        max_abs / _FP8_E4M3_MAX,
        torch.ones_like(max_abs),
    ).to(torch.float32)
    _kernel_store_(scales_dst, scales_new)
    clamped = (blocks / scales_new.view(bm, 1, bk, 1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    values_dst.copy_(clamped.view(out_features, in_features))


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
    torch.bitwise_or(nibbles[..., 0], nibbles[..., 1] << 4, out=values_dst)


def make_w4a16_pack_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the 16x64 tile bijection `(kn_flat, inv_kn)` for `b12x` `w4a16_mma_packed` int32 layout."""
    out_pos = torch.arange(128, device=device, dtype=torch.long)
    th_id = out_pos // 4
    warp_id = out_pos % 4
    tc_col = th_id // 4
    tc_row = (th_id % 4) * 2
    offsets = torch.tensor([0, 1, 8, 9], device=device, dtype=torch.long)
    pack_idx = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=device, dtype=torch.long)
    elem = tc_row[:, None] + offsets[None, :]
    row = elem // 8
    pos = elem % 8
    col1 = (warp_id * 16 + tc_col)[:, None].expand(-1, 4)
    col2 = col1 + 8
    src_idx = torch.cat([row * 64 + col1, row * 64 + col2], dim=1)[:, pack_idx]
    src_pos = torch.cat([pos, pos], dim=1)[:, pack_idx]
    k_local = (src_idx // 64) * 8 + src_pos
    n_local = src_idx % 64
    kn_flat = (k_local * 64 + n_local).reshape(-1).contiguous()
    inv_kn = torch.argsort(kn_flat).contiguous()
    return kn_flat, inv_kn


def decode_w4a16_lifted_scales_batched(
    out_u8: torch.Tensor,
    alphas_f32: torch.Tensor,
) -> torch.Tensor:
    """Decode `b12x` `Nvfp4CsfDecoder` (`destination=1`) uint8 scales into effective FP32 block scales.

    `out_u8`: `(C, k_tiles, size_n)` uint8; `alphas_f32`: `(C,)` float32 (`w_global_scale * 2^119 / sf`).
    Returns `(C, k_tiles, size_n)` float32 equal to `e4m3_scale * w_global_scale` (`sf` cancels exactly).
    """
    c_dim, kt, sn = out_u8.shape
    # Pure view+transpose inverse of `[0, 2, 1, 3]` (2x2 transpose) and 8x8 scale_perm:
    # avoids Python-list fancy indexing (which performs an H2D allocation invalid during graph capture).
    s = (
        out_u8.view(c_dim, kt, sn // 4, 2, 2)
        .transpose(-1, -2)
        .reshape(c_dim, kt, sn // 64, 8, 8)
        .transpose(-1, -2)
        .reshape(c_dim, kt, sn)
    )
    h_i16 = (s.to(torch.int32) << 7).to(torch.int16)
    h_f32 = h_i16.view(torch.float16).to(torch.float32)
    return h_f32 * (alphas_f32.view(c_dim, 1, 1) * (2.0 ** -126))


def unpack_w4a16_batched(
    packed_3d: torch.Tensor,
    size_k: int,
    size_n: int,
    inv_kn: torch.Tensor,
    e2m1_lut: torch.Tensor | None = None,
    shifts_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack `(C, k_tiles, n_tiles*128)` `w4a16_mma_packed` int32 weights to `(C, size_k, size_n)` FP32 E2M1."""
    del e2m1_lut, shifts_i32
    c_dim = packed_3d.shape[0]
    kt, nt = size_k // 16, size_n // 64
    # Reinterpret little-endian int32 words as uint8 bytes: 2 nibbles per byte avoids int32/int64 scratch.
    p_bytes = packed_3d.view(torch.uint8).view(c_dim, kt, nt, 512)
    nibbles = torch.stack((p_bytes & 0x0F, (p_bytes >> 4) & 0x0F), dim=-1).reshape(
        c_dim, kt, nt, 1024
    )
    ordered = nibbles.index_select(3, inv_kn).view(c_dim, kt, nt, 16, 64)
    c_f = (ordered & 7).to(torch.float32)
    mag = torch.where(c_f <= 4.0, c_f * 0.5, torch.where(c_f <= 6.0, c_f - 2.0, torch.full_like(c_f, 6.0)))
    vals = torch.where((ordered & 8) != 0, -mag, mag)
    return vals.permute(0, 1, 3, 2, 4).reshape(c_dim, size_k, size_n)


def quantize_e2m1_codes(
    normed: torch.Tensor,
    *,
    rounding: str = "sr",
    e_hash: torch.Tensor | None = None,
    k_hash: torch.Tensor | None = None,
    n_hash: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize normalized FP32 values in `[-6, 6]` to 4-bit E2M1 codes (`0..15` uint8).

    `rounding='sr'` performs deterministic unbiased stochastic rounding between bracketing E2M1 levels
    so sub-step LoRA deltas survive in expectation (`E[Q(W + delta) - W] == delta`) instead of falling
    into the round-to-nearest dead zone. `rounding='rtn'` performs standard round-to-nearest.
    """
    ax = normed.abs().clamp(max=_FP4_E2M1_MAX)
    # Piecewise linear mapping from ax in [0, 6] to continuous E2M1 bin index c in [0, 7]:
    # [0, 2] -> 2*ax (step 0.5); (2, 4] -> ax + 2 (step 1.0); (4, 6] -> 0.5*ax + 4 (step 2.0).
    c = torch.where(
        ax <= 2.0,
        ax * 2.0,
        torch.where(ax <= 4.0, ax + 2.0, ax * 0.5 + 4.0),
    )
    code_lo = torch.floor(c)
    frac = c - code_lo
    if rounding == "sr":
        assert e_hash is not None and k_hash is not None and n_hash is not None
        h = e_hash[:, None, None] ^ k_hash[None, :, None] ^ n_hash[None, None, :]
        h = (h ^ (h >> 16)) * 0x45D9F3B
        u = ((h ^ (h >> 15)) & 0x00FFFFFF).to(torch.float32) * (1.0 / 16777216.0)
        bump = (u < frac).to(torch.float32)
    elif rounding == "rtn":
        bump = (frac > 0.5).to(torch.float32)
    else:
        raise UsageError(f"unsupported moe_rounding {rounding!r}; expected 'sr' or 'rtn'")
    code = (code_lo + bump).clamp(0.0, 7.0).to(torch.uint8)
    sign_bit = (normed < 0.0).to(torch.uint8) << 3
    return code | sign_bit


def pack_w4a16_batched_(
    normed_3d: torch.Tensor,
    dst_packed_3d: torch.Tensor,
    kn_flat: torch.Tensor,
    *,
    rounding: str = "sr",
    e_hash: torch.Tensor | None = None,
    k_hash: torch.Tensor | None = None,
    n_hash: torch.Tensor | None = None,
) -> None:
    """Quantize `(C, size_k, size_n)` normalized FP32 values and pack into `dst_packed_3d` via kernel store."""
    c_dim, size_k, size_n = normed_3d.shape
    kt, nt = size_k // 16, size_n // 64
    nib = quantize_e2m1_codes(
        normed_3d, rounding=rounding, e_hash=e_hash, k_hash=k_hash, n_hash=n_hash
    )
    tiles = nib.view(c_dim, kt, 16, nt, 64).permute(0, 1, 3, 2, 4).reshape(c_dim, kt, nt, 1024)
    gathered = tiles.index_select(3, kn_flat).view(c_dim, kt, nt, 512, 2)
    # Pair consecutive nibbles into little-endian uint8 bytes directly into dst_packed_3d's byte view
    # via bitwise_or (elementwise CUDA kernel, never `cuGraphMemcpyNode`, and 8x fewer graph nodes).
    dst_u8 = dst_packed_3d.view(torch.uint8).view(c_dim, kt, nt, 512)
    torch.bitwise_or(gathered[..., 0], gathered[..., 1] << 4, out=dst_u8)


@triton.jit
def _nvfp4_w4a16_patch_tile_kernel(
    W_ptr,
    Scales_ptr,
    Alphas_ptr,
    A_ptr,
    B_ptr,
    A_scale_ptr,
    B_scale_ptr,
    Adapter_scale_ptr,
    k_tiles,
    n_tiles_total,
    n_tiles_proj,
    n_tile_offset,
    layer_seed,
    RANK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_FP8_SCALES: tl.constexpr,
    USE_SR: tl.constexpr,
):
    """Fused 16x64 tile in-place LoRA patch for `b12x` `w4a16_mma_packed` `nvfp4_csf` MoE weights.

    Each CTA owns one `(e, k_tile, n_tile_local)` 16x64 tile:
      1. Computes the low-rank delta `(16, 64)` in registers via Tensor Core `tl.dot` in pre-permuted
         `(k_perm, n_perm)` order, then maps `(16, 64) -> (128, 8)` via two 4-D transposes.
      2. Loads the tile's 64 lifted CSF `uint8` scales in one coalesced read, decodes
         `float16(b << 7) * (alpha * 2^-126)`, and broadcasts to `(128, 8)`.
      3. Loads 128 `int32` packed words, unpacks 8 E2M1 nibbles/word directly in `(128, 8)` order,
         adds `delta / scale`, applies deterministic unbiased stochastic rounding (or RTN) to E2M1,
         repacks to 128 `int32` words, and writes back with zero global intermediate buffers.
    """
    tile_id = tl.program_id(0)
    e = tl.program_id(1)
    k_tile = tile_id // n_tiles_proj
    n_tile_local = tile_id % n_tiles_proj
    n_tile_global = n_tile_offset + n_tile_local

    e64 = e.to(tl.int64)
    kt64 = k_tile.to(tl.int64)
    k_tiles64 = k_tiles.to(tl.int64)
    ntg64 = n_tile_global.to(tl.int64)
    ntl64 = n_tile_local.to(tl.int64)
    ntot64 = n_tiles_total.to(tl.int64)
    nproj64 = n_tiles_proj.to(tl.int64)
    K64 = k_tiles64 * 16
    N_proj64 = nproj64 * 64
    N_tot64 = ntot64 * 64

    # Pre-permuted K and N indices so `tl.dot` output maps to `(128, 8)` via two 4-D transposes:
    # k_idx = (k_pair:4, k_odd:2, k_half:2) -> k_local = k_half*8 + k_pair*2 + k_odd
    k_idx = tl.arange(0, 16)
    k_perm = (k_idx & 1) * 8 + (k_idx >> 2) * 2 + ((k_idx >> 1) & 1)
    # n_idx = (tc_col:8, warp_id:4, n_half:2) -> n_local = warp_id*16 + n_half*8 + tc_col
    n_idx = tl.arange(0, 64)
    n_perm = ((n_idx >> 1) & 3) * 16 + (n_idx & 1) * 8 + (n_idx >> 3)

    r_offs = tl.arange(0, BLOCK_R)
    delta = tl.zeros((16, 64), dtype=tl.float32)
    a_base = A_ptr + e64 * (RANK * K64) + kt64 * 16
    b_base = B_ptr + e64 * (N_proj64 * RANK) + (ntl64 * 64) * RANK
    for r0 in range(0, RANK, BLOCK_R):
        r_cur = r0 + r_offs
        a_ptrs = a_base + r_cur[None, :].to(tl.int64) * K64 + k_perm[:, None].to(tl.int64)
        b_ptrs = b_base + n_perm[None, :].to(tl.int64) * RANK + r_cur[:, None].to(tl.int64)
        if RANK % BLOCK_R != 0:
            a_bf = tl.load(a_ptrs, mask=r_cur[None, :] < RANK, other=0.0).to(tl.bfloat16)
            b_bf = tl.load(b_ptrs, mask=r_cur[:, None] < RANK, other=0.0).to(tl.bfloat16)
        else:
            a_bf = tl.load(a_ptrs).to(tl.bfloat16)
            b_bf = tl.load(b_ptrs).to(tl.bfloat16)
        delta = tl.dot(a_bf, b_bf, acc=delta, out_dtype=tl.float32)

    scale_mul = tl.load(Adapter_scale_ptr)
    if HAS_FP8_SCALES:
        scale_mul = scale_mul * tl.load(A_scale_ptr + e64) * tl.load(B_scale_ptr + e64)
    delta = delta * scale_mul

    d1 = tl.trans(tl.reshape(delta, (4, 4, 8, 8)), 2, 0, 3, 1)
    d2 = tl.trans(tl.reshape(d1, (128, 2, 2, 2)), 0, 2, 1, 3)
    delta_os = tl.reshape(d2, (128, 8))

    # Since p(n_perm) == n_idx, un-swizzling the 2x2 inner transpose in CSF lifted scale bytes is 1 line:
    src_pos = (n_idx & ~3) | ((n_idx & 1) << 1) | ((n_idx >> 1) & 1)
    scale_base = Scales_ptr + (e64 * k_tiles64 + kt64) * N_tot64 + ntg64 * 64
    b_u8 = tl.load(scale_base + src_pos)
    h_f32 = ((b_u8.to(tl.int32) << 7).to(tl.int16)).to(tl.float16, bitcast=True).to(tl.float32)
    alpha = tl.load(Alphas_ptr + e64)
    eff_s_64 = h_f32 * (alpha * 1.1754943508222875e-38)  # 2^-126 exact normal FP32
    eff_s_1 = tl.broadcast_to(tl.reshape(eff_s_64, (8, 1, 4, 2)), (8, 4, 4, 2))
    eff_s_os = tl.reshape(
        tl.broadcast_to(tl.reshape(eff_s_1, (128, 1, 2, 1)), (128, 2, 2, 2)),
        (128, 8),
    )

    out_pos = tl.arange(0, 128)
    slot = tl.arange(0, 8)
    w_base = W_ptr + (e64 * k_tiles64 + kt64) * (ntot64 * 128) + ntg64 * 128
    w_words = tl.load(w_base + out_pos)
    nib = (w_words[:, None].to(tl.uint32, bitcast=True) >> (slot[None, :].to(tl.uint32) * 4)) & 0xF
    c_f = (nib & 7).to(tl.float32)
    mag = tl.where(c_f <= 4.0, c_f * 0.5, tl.where(c_f <= 6.0, c_f - 2.0, 6.0))
    w_e2m1 = tl.where((nib & 8) != 0, -mag, mag)

    pos_mask = eff_s_os > 0.0
    safe_s = tl.where(pos_mask, eff_s_os, 1.0)
    normed = tl.where(pos_mask, w_e2m1 + delta_os / safe_s, 0.0)

    ax = tl.minimum(tl.abs(normed), 6.0)
    c = tl.where(ax <= 2.0, ax * 2.0, tl.where(ax <= 4.0, ax + 2.0, ax * 0.5 + 4.0))
    code_lo = tl.floor(c)
    frac = c - code_lo
    if USE_SR:
        k_local = (slot[None, :] & 1) * 8 + ((out_pos[:, None] >> 2) & 3) * 2 + (slot[None, :] >> 2)
        n_local = (out_pos[:, None] & 3) * 16 + ((slot[None, :] >> 1) & 1) * 8 + (out_pos[:, None] >> 4)
        k_glob = (k_tile * 16 + k_local).to(tl.uint32)
        n_glob = (n_tile_global * 64 + n_local).to(tl.uint32)
        eh = (((e + layer_seed).to(tl.uint32)) * 0xC2B2AE35) & 0x7FFFFFFF
        kh = (k_glob * 0x9E3779B1) & 0x7FFFFFFF
        nh = (n_glob * 0x85EBCA77) & 0x7FFFFFFF
        h = eh ^ kh ^ nh
        h = (h ^ (h >> 16)) * 0x45D9F3B
        u = ((h ^ (h >> 15)) & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
        bump = (u < frac).to(tl.float32)
    else:
        bump = (frac > 0.5).to(tl.float32)

    q_code = tl.minimum(tl.maximum(code_lo + bump, 0.0), 7.0).to(tl.uint32)
    q_sign = (normed < 0.0).to(tl.uint32) << 3
    q_nib = q_code | q_sign
    shifted = q_nib << (slot[None, :].to(tl.uint32) * 4)
    packed_u32 = tl.sum(shifted, axis=1)
    tl.store(w_base + out_pos, packed_u32.to(tl.int32, bitcast=True))


def patch_nvfp4_w4a16_triton(
    w_fp4: torch.Tensor,
    scales_u8: torch.Tensor,
    alphas_f32: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    adapter_scale: torch.Tensor,
    *,
    a_scale: torch.Tensor | None = None,
    b_scale: torch.Tensor | None = None,
    n_tile_offset: int = 0,
    layer_seed: int = 1,
    rounding: str = "sr",
) -> None:
    """Launch `_nvfp4_w4a16_patch_tile_kernel` to patch all experts of one projection in 1 kernel."""
    if rounding not in ("sr", "rtn"):
        raise UsageError(f"unsupported moe_rounding {rounding!r}; expected 'sr' or 'rtn'")
    num_experts = int(w_fp4.shape[0])
    k_tiles = int(w_fp4.shape[1])
    n_tiles_total = int(w_fp4.shape[2]) // 128
    n_tiles_proj = int(lora_b.shape[1]) // 64
    rank = int(lora_a.shape[1])
    block_r = min(64, max(16, triton.next_power_of_2(rank)))
    has_fp8_scales = a_scale is not None and b_scale is not None
    a_s_ptr = a_scale.view(-1) if has_fp8_scales else adapter_scale
    b_s_ptr = b_scale.view(-1) if has_fp8_scales else adapter_scale
    grid = (k_tiles * n_tiles_proj, num_experts)
    _nvfp4_w4a16_patch_tile_kernel[grid](
        w_fp4,
        scales_u8,
        alphas_f32,
        lora_a,
        lora_b,
        a_s_ptr,
        b_s_ptr,
        adapter_scale,
        k_tiles,
        n_tiles_total,
        n_tiles_proj,
        n_tile_offset,
        layer_seed,
        RANK=rank,
        BLOCK_R=block_r,
        HAS_FP8_SCALES=has_fp8_scales,
        USE_SR=(rounding == "sr"),
        num_warps=8,
        num_stages=1,
    )


def _quantize_batched_lora_fp8(tensor_3d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `(E, M, N)` CPU float32 LoRA factors to per-expert scaled FP8 E4M3fn."""
    f32 = tensor_3d.to(torch.float32)
    amax = f32.abs().amax(dim=(1, 2), keepdim=True)
    scale = torch.where(amax > 0.0, amax / _FP8_E4M3_MAX, torch.ones_like(amax))
    q = (f32 / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    scale = torch.where(amax > 0.0, scale, torch.zeros_like(scale))
    return q.contiguous(), scale.contiguous()


def resolve_nvfp4_csf_moe_layers(
    patches: Sequence[LoraPatch],
    base_views: Sequence[Any],
    base_allocations: Sequence[Mapping[str, Any]],
    *,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[list[MatchedNvfp4CsfMoeTarget], list[LoraPatch]]:
    """Match routed `mlp.experts.{E}.{gate,up,down}_proj` PEFT patches against `nvfp4_csf` MoE layers.

    Returns `(matched_moe_layers, remaining_patches)`. Non-expert patches (and expert patches whose
    layer lacks `w4a16_mma_packed` `nvfp4_csf` base views) are returned untouched in `remaining_patches`.
    """
    alloc_by_name = {str(a["name"]): a for a in base_allocations}
    alloc_by_index = {
        int(a["index"]): a for a in base_allocations if a.get("index") is not None
    }
    normalized_views = tuple(_normalize_base_view(v) for v in base_views)
    view_by_name = {str(v["name"]): v for v in normalized_views}

    by_layer: dict[int, list[tuple[int, str, LoraPatch]]] = {}
    remaining: list[LoraPatch] = []
    for patch in patches:
        m = _GLM53_EXPERT_RE.match(patch.target_key)
        if m is None:
            remaining.append(patch)
            continue
        layer_idx, expert_idx, proj = int(m.group(1)), int(m.group(2)), m.group(3)
        impl_prefix = f"weights.layers[{layer_idx}].mlp.experts._impl"
        if (
            f"{impl_prefix}.w1_fp4" not in view_by_name
            or f"{impl_prefix}.w2_fp4" not in view_by_name
            or f"{impl_prefix}.nvfp4_csf.first.scales.storage" not in view_by_name
            or f"{impl_prefix}.nvfp4_csf.second.scales.storage" not in view_by_name
            or f"{impl_prefix}.w1_alphas" not in view_by_name
            or f"{impl_prefix}.w2_alphas" not in view_by_name
        ):
            remaining.append(patch)
            continue
        by_layer.setdefault(layer_idx, []).append((expert_idx, proj, patch))

    matched_layers: list[MatchedNvfp4CsfMoeTarget] = []
    for layer_idx in sorted(by_layer):
        impl_prefix = f"weights.layers[{layer_idx}].mlp.experts._impl"
        w1_v = view_by_name[f"{impl_prefix}.w1_fp4"]
        w2_v = view_by_name[f"{impl_prefix}.w2_fp4"]
        csf1_v = view_by_name[f"{impl_prefix}.nvfp4_csf.first.scales.storage"]
        csf2_v = view_by_name[f"{impl_prefix}.nvfp4_csf.second.scales.storage"]
        a1_v = view_by_name[f"{impl_prefix}.w1_alphas"]
        a2_v = view_by_name[f"{impl_prefix}.w2_alphas"]

        w1_packing = w1_v.get("packing") or {}
        w2_packing = w2_v.get("packing") or {}
        if w1_packing and str(w1_packing.get("format", "")) not in ("", "w4a16_mma_packed"):
            for _, _, patch in by_layer[layer_idx]:
                remaining.append(patch)
            continue
        if w2_packing and str(w2_packing.get("format", "")) not in ("", "w4a16_mma_packed"):
            for _, _, patch in by_layer[layer_idx]:
                remaining.append(patch)
            continue

        w1_shape = tuple(int(d) for d in w1_v["shape"])
        w2_shape = tuple(int(d) for d in w2_v["shape"])
        if len(w1_shape) != 3 or len(w2_shape) != 3 or w1_shape[0] != w2_shape[0]:
            raise UsageError(f"MoE layer {layer_idx} unexpected w1/w2 shapes: {w1_shape} / {w2_shape}")
        if str(w1_v["dtype"]).lower() != "int32" or str(w2_v["dtype"]).lower() != "int32":
            raise UsageError(f"MoE layer {layer_idx} w1_fp4/w2_fp4 must be int32")
        num_experts = w1_shape[0]
        hidden_size = w1_shape[1] * 16
        w1_n = (w1_shape[2] // 128) * 64
        local_intermediate = w2_shape[1] * 16
        w2_n = (w2_shape[2] // 128) * 64
        if w1_n != 2 * local_intermediate or w2_n != hidden_size:
            raise UsageError(
                f"MoE layer {layer_idx} inconsistent geometry: w1_shape={w1_shape} (K={hidden_size}, N={w1_n}) "
                f"vs w2_shape={w2_shape} (K={local_intermediate}, N={w2_n})"
            )
        w1_row_rotation = int(w1_packing.get("row_rotation", local_intermediate)) if w1_packing else local_intermediate
        if w1_row_rotation not in (0, local_intermediate):
            raise UsageError(
                f"MoE layer {layer_idx} unsupported w1_fp4 row_rotation={w1_row_rotation} "
                f"(expected 0 or {local_intermediate})"
            )

        w1_span = _validate_device_weight_view(w1_v, alloc_by_name, alloc_by_index)
        w2_span = _validate_device_weight_view(w2_v, alloc_by_name, alloc_by_index)
        csf1_span = _validate_device_weight_view(csf1_v, alloc_by_name, alloc_by_index)
        csf2_span = _validate_device_weight_view(csf2_v, alloc_by_name, alloc_by_index)
        a1_span = _validate_device_weight_view(a1_v, alloc_by_name, alloc_by_index)
        a2_span = _validate_device_weight_view(a2_v, alloc_by_name, alloc_by_index)

        items = by_layer[layer_idx]
        ranks_by_proj: dict[str, int] = {}
        for expert_idx, proj, patch in items:
            if not (0 <= expert_idx < num_experts):
                raise UsageError(
                    f"MoE layer {layer_idx} expert index {expert_idx} out of range [0, {num_experts})"
                )
            r_dim = int(patch.lora_a.shape[0])
            prev_r = ranks_by_proj.get(proj)
            if prev_r is not None and prev_r != r_dim:
                raise UsageError(
                    f"MoE layer {layer_idx} {proj} mixes LoRA ranks {prev_r} and {r_dim}"
                )
            ranks_by_proj[proj] = r_dim

        gate_a = torch.zeros((num_experts, ranks_by_proj["gate_proj"], hidden_size), dtype=torch.float32) if "gate_proj" in ranks_by_proj else None
        gate_b = torch.zeros((num_experts, local_intermediate, ranks_by_proj["gate_proj"]), dtype=torch.float32) if "gate_proj" in ranks_by_proj else None
        up_a = torch.zeros((num_experts, ranks_by_proj["up_proj"], hidden_size), dtype=torch.float32) if "up_proj" in ranks_by_proj else None
        up_b = torch.zeros((num_experts, local_intermediate, ranks_by_proj["up_proj"]), dtype=torch.float32) if "up_proj" in ranks_by_proj else None
        down_a = torch.zeros((num_experts, ranks_by_proj["down_proj"], local_intermediate), dtype=torch.float32) if "down_proj" in ranks_by_proj else None
        down_b = torch.zeros((num_experts, hidden_size, ranks_by_proj["down_proj"]), dtype=torch.float32) if "down_proj" in ranks_by_proj else None

        for expert_idx, proj, patch in items:
            if proj == "gate_proj":
                assert gate_a is not None and gate_b is not None
                sh = shard_lora_patch_for_rank(
                    patch, target_out=local_intermediate, target_in=hidden_size, rank=rank, world_size=world_size
                )
                gate_a[expert_idx].copy_(sh.lora_a.to(torch.float32))
                gate_b[expert_idx].copy_(sh.lora_b.to(torch.float32) * sh.alpha_scale)
            elif proj == "up_proj":
                assert up_a is not None and up_b is not None
                sh = shard_lora_patch_for_rank(
                    patch, target_out=local_intermediate, target_in=hidden_size, rank=rank, world_size=world_size
                )
                up_a[expert_idx].copy_(sh.lora_a.to(torch.float32))
                up_b[expert_idx].copy_(sh.lora_b.to(torch.float32) * sh.alpha_scale)
            else:
                assert down_a is not None and down_b is not None
                sh = shard_lora_patch_for_rank(
                    patch, target_out=hidden_size, target_in=local_intermediate, rank=rank, world_size=world_size
                )
                down_a[expert_idx].copy_(sh.lora_a.to(torch.float32))
                down_b[expert_idx].copy_(sh.lora_b.to(torch.float32) * sh.alpha_scale)

        matched_layers.append(
            MatchedNvfp4CsfMoeTarget(
                layer_index=layer_idx,
                prefix=impl_prefix,
                num_experts=num_experts,
                hidden_size=hidden_size,
                local_intermediate=local_intermediate,
                w1_row_rotation=w1_row_rotation,
                w1_fp4_span=w1_span,
                w2_fp4_span=w2_span,
                csf1_span=csf1_span,
                csf2_span=csf2_span,
                w1_alphas_span=a1_span,
                w2_alphas_span=a2_span,
                gate_a=gate_a,
                gate_b=gate_b,
                up_a=up_a,
                up_b=up_b,
                down_a=down_a,
                down_b=down_b,
                matched_patch_count=len(items),
            )
        )
    return matched_layers, remaining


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


def _module_can_match_views(
    module_key: str,
    view_by_name: Mapping[str, Mapping[str, Any]],
    key_normalizer: Callable[[str], str] | None,
) -> bool:
    """Fast metadata-only check whether a PEFT module key can match any base view (avoids loading unused tensors)."""
    m = _GLM53_EXPERT_RE.match(module_key)
    if m is not None:
        impl_prefix = f"weights.layers[{int(m.group(1))}].mlp.experts._impl"
        if (
            f"{impl_prefix}.w1_fp4" in view_by_name
            and f"{impl_prefix}.w2_fp4" in view_by_name
            and f"{impl_prefix}.nvfp4_csf.first.scales.storage" in view_by_name
            and f"{impl_prefix}.nvfp4_csf.second.scales.storage" in view_by_name
        ):
            return True
    for mapping in _candidate_mappings(module_key, key_normalizer, view_by_name):
        prefix = mapping.prefix
        if f"{prefix}.weight" in view_by_name or prefix in view_by_name:
            return True
        if any(f"{prefix}{s}" in view_by_name for s in _MXFP8_VALUES_SUFFIXES) and any(
            f"{prefix}{s}" in view_by_name for s in _MXFP8_SCALE_SUFFIXES
        ):
            return True
        if any(f"{prefix}{s}" in view_by_name for s in _BLOCK_FP8_VALUES_SUFFIXES) and any(
            f"{prefix}{s}" in view_by_name for s in _BLOCK_FP8_SCALE_SUFFIXES
        ):
            return True
        if (
            any(f"{prefix}{s}" in view_by_name for s in _NVFP4_VALUES_SUFFIXES)
            and any(f"{prefix}{s}" in view_by_name for s in _NVFP4_SCALE_SUFFIXES)
            and any(f"{prefix}{s}" in view_by_name for s in _NVFP4_GLOBAL_SCALE_SUFFIXES)
        ):
            return True
    return False


def _capture_rank_adapter_graphs(
    *,
    rank: int,
    world_size: int,
    device: int,
    adapter_window: tuple[int, int],
    matched: Sequence[MatchedPatch],
    matched_moe_layers: Sequence[MatchedNvfp4CsfMoeTarget] = (),
    adapter_base_spans: Sequence[Mapping[str, Any]],
    resolved_name: str,
    base_model_identity: str,
    base_core_id_hex: str,
    default_scale: float,
    core_cache: Path | None,
    export_target: Path,
    publisher: Any,
    progress: Any,
    console: Any,
    staging: Path | None,
    form: str,
    rank_sources_only: bool,
    moe_lora_dtype: str = "fp8",
    moe_rounding: str = "sr",
) -> Any:
    """Capture CUDA patch graphs for one rank and export either a full TP=1 core or a rank source bundle."""
    from ignition.preparation.core_storage import close_host_regions
    from ignition.preparation.runtime_core import export_model

    cuda_dev = torch.device("cuda", device)
    mapped_va_spans = [
        (span.base_va, span.base_va + span.byte_length)
        for item in matched
        for span in (*item.base_spans, *item.read_only_spans)
    ]
    for moe_layer in matched_moe_layers:
        for span in (*moe_layer.base_spans, *moe_layer.read_only_spans):
            mapped_va_spans.append((span.base_va, span.base_va + span.byte_length))

    alias_guard: AliasedFixedVaGuard | None = None
    storage: CoreStorage | None = None

    with ModuleImages() as images:
        try:
            torch.cuda.set_device(device)
            torch.cuda.init()
            alias_guard = AliasedFixedVaGuard(device, mapped_va_spans)
            storage = CoreStorage(
                rank=rank,
                world=world_size,
                device=device,
                local_ranks=1,
                device_window=adapter_window,
            )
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

                dense_ops: list[tuple[torch.Tensor, list[tuple[int, int, torch.Tensor, torch.Tensor]]]] = []
                staged_ops: list[tuple[str, MatchedPatch, list[tuple[int, int, torch.Tensor, torch.Tensor]]]] = []
                owned_tensors: list[torch.Tensor] = [adapter_scale]
                extra_resources: list[Any] = []
                if e2m1_lut is not None:
                    owned_tensors.append(e2m1_lut)

                for item in matched:
                    slice_gpu_ops: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
                    for sl in item.effective_slices:
                        a_gpu = _persist_tensor(sl.patch.lora_a, item.dtype)
                        b_scaled = _persist_tensor(
                            sl.patch.lora_b.to(dtype=torch.float32) * sl.patch.alpha_scale,
                            item.dtype,
                        )
                        owned_tensors.extend((a_gpu, b_scaled))
                        slice_gpu_ops.append((sl.row_start, sl.row_end, a_gpu, b_scaled))
                    if item.is_staged:
                        staged_ops.append((str(item.view["name"]), item, slice_gpu_ops))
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
                        dense_ops.append((base_t, slice_gpu_ops))

                staging_buf: torch.Tensor | None = None
                staging_pool: Any = None
                export_zero_ranges: list[tuple[int, int]] = []
                staging_buffer_name: str | None = None
                if staged_ops or matched_moe_layers:
                    def _staging_elems(m: MatchedPatch) -> int:
                        if m.mxfp8 is not None:
                            tile_rows = min(m.mxfp8.out_features, _MXFP8_MAX_STAGE_ROWS)
                            return tile_rows * m.mxfp8.padded_in_features
                        if m.block_fp8 is not None:
                            return m.block_fp8.out_features * m.block_fp8.in_features
                        assert m.nvfp4 is not None
                        return m.nvfp4.out_features * m.nvfp4.padded_in_features

                    max_staging_elems = (
                        max(_staging_elems(item) for _, item, _ in staged_ops) if staged_ops else 0
                    )
                    for moe_layer in matched_moe_layers:
                        out13_bytes = (
                            moe_layer.num_experts
                            * (moe_layer.hidden_size // 16)
                            * (2 * moe_layer.local_intermediate)
                        )
                        out2_off = ((out13_bytes + 255) // 256) * 256
                        out2_bytes = (
                            moe_layer.num_experts
                            * (moe_layer.local_intermediate // 16)
                            * moe_layer.hidden_size
                        )
                        moe_f32_elems = (out2_off + out2_bytes + 3) // 4
                        max_staging_elems = max(max_staging_elems, moe_f32_elems)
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
                        def _run_dense() -> None:
                            for base_t, slice_ops in dense_ops:
                                for row_start, row_end, a_gpu, b_gpu in slice_ops:
                                    delta = torch.mm(b_gpu, a_gpu)
                                    if row_start == 0 and row_end == base_t.shape[0]:
                                        base_t.addcmul_(delta, adapter_scale)
                                    else:
                                        base_t[row_start:row_end, :].addcmul_(delta, adapter_scale)
                                    del delta

                        _run_dense()
                        torch.cuda.synchronize(device)
                        g_dense = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(g_dense, pool=storage.graph_pool, stream=capture_stream):
                            _run_dense()
                        g_dense.instantiate()
                        graphs["patch_accumulate"] = g_dense
                        signatures["patch_accumulate"] = GraphSignature(
                            kind="patch_accumulate",
                            batch_capacity=1,
                            token_capacity=1,
                            inputs=("adapter_scale",),
                        )

                    graph_idx = 0

                    def _capture_staged_triple(
                        t_key: str,
                        run_begin: Callable[[], None],
                        run_acc: Callable[[], None],
                        run_commit: Callable[[], None],
                        *,
                        pre_warmup: Callable[[], None] | None = None,
                    ) -> None:
                        nonlocal graph_idx
                        idx = graph_idx
                        graph_idx += 1
                        if pre_warmup is not None:
                            pre_warmup()
                        run_begin()
                        run_acc()
                        run_commit()
                        torch.cuda.synchronize(device)

                        g_begin = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(g_begin, pool=storage.graph_pool, stream=capture_stream):
                            run_begin()
                        g_begin.instantiate()
                        begin_name = f"patch_begin_{idx}"
                        graphs[begin_name] = g_begin
                        signatures[begin_name] = GraphSignature(
                            kind="patch_begin", batch_capacity=1, token_capacity=1, inputs=()
                        )
                        patch_targets[begin_name] = t_key

                        g_acc = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(g_acc, pool=storage.graph_pool, stream=capture_stream):
                            run_acc()
                        g_acc.instantiate()
                        acc_name = f"patch_accumulate_{idx}"
                        graphs[acc_name] = g_acc
                        signatures[acc_name] = GraphSignature(
                            kind="patch_accumulate",
                            batch_capacity=1,
                            token_capacity=1,
                            inputs=("adapter_scale",),
                        )
                        patch_targets[acc_name] = t_key

                        g_commit = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(g_commit, pool=storage.graph_pool, stream=capture_stream):
                            run_commit()
                        g_commit.instantiate()
                        commit_name = f"patch_commit_{idx}"
                        graphs[commit_name] = g_commit
                        signatures[commit_name] = GraphSignature(
                            kind="patch_commit", batch_capacity=1, token_capacity=1, inputs=()
                        )
                        patch_targets[commit_name] = t_key

                    for target_key, item, slice_ops in staged_ops:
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
                            scale_rows_t: torch.Tensor | None = None
                            if mx.scale_rows_span is not None and mx.scale_rows_view is not None:
                                scale_rows_t = tensor_from_pointer(
                                    mx.scale_rows_span.base_va,
                                    shape=tuple(int(d) for d in mx.scale_rows_view["shape"]),
                                    dtype=torch.uint8,
                                    device=cuda_dev,
                                    nbytes=mx.scale_rows_span.byte_length,
                                )

                            # Tile very tall MXFP8 weights (e.g. lm_head 77440x4096) in 8192-row
                            # (64x128 tile-aligned) chunks to keep staging & graph_pool compact.
                            can_row_tile = (
                                mx.out_features > _MXFP8_MAX_STAGE_ROWS
                                and _MXFP8_MAX_STAGE_ROWS % _BLOCKSCALED_ROW_TILE == 0
                            )
                            tile_ranges = (
                                [
                                    (r0, min(r0 + _MXFP8_MAX_STAGE_ROWS, mx.out_features))
                                    for r0 in range(0, mx.out_features, _MXFP8_MAX_STAGE_ROWS)
                                ]
                                if can_row_tile
                                else [(0, mx.out_features)]
                            )
                            for tile_i, (t0, t1) in enumerate(tile_ranges):
                                t_rows = t1 - t0
                                tm0 = t0 // _BLOCKSCALED_ROW_TILE
                                tm1 = math.ceil(t1 / _BLOCKSCALED_ROW_TILE)
                                v_sub = values_t[t0:t1, :]
                                s_sub = scale_phys_t[:, tm0:tm1, :, :, :, :]
                                sr_sub: torch.Tensor | None = None
                                if scale_rows_t is not None:
                                    sr_sub = (
                                        scale_rows_t[:, t0:t1, :]
                                        if scale_rows_t.ndim == 3
                                        else scale_rows_t[t0:t1, :]
                                    )
                                tile_slice_ops: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
                                for r0, r1, a_g, b_g in slice_ops:
                                    ov0, ov1 = max(r0, t0), min(r1, t1)
                                    if ov0 < ov1:
                                        tile_slice_ops.append(
                                            (ov0 - t0, ov1 - t0, a_g, b_g[ov0 - r0 : ov1 - r0, :])
                                        )
                                if not tile_slice_ops:
                                    continue
                                staged_2d = staging_buf[: t_rows * mx.padded_in_features].view(
                                    t_rows, mx.padded_in_features
                                )
                                t_key = (
                                    f"{target_key}#tile{tile_i}" if len(tile_ranges) > 1 else target_key
                                )

                                def _run_begin(
                                    v=v_sub, s=s_sub, st=staged_2d
                                ) -> None:
                                    mxfp8_begin_to_staging(v, s, st)

                                def _run_acc(
                                    st=staged_2d, ops=tile_slice_ops, inf=mx.in_features
                                ) -> None:
                                    for r0, r1, a_g, b_g in ops:
                                        accumulate_lora_to_staging(
                                            st, a_g, b_g, adapter_scale, inf, row_start=r0, row_end=r1
                                        )

                                def _run_commit(
                                    st=staged_2d,
                                    v=v_sub,
                                    s=s_sub,
                                    sr=sr_sub,
                                    inf=mx.in_features,
                                ) -> None:
                                    mxfp8_commit_from_staging(st, v, s, inf, scale_rows_dst=sr)

                                _capture_staged_triple(t_key, _run_begin, _run_acc, _run_commit)
                            continue
                        elif item.block_fp8 is not None:
                            bfp = item.block_fp8
                            bm = bfp.out_features // bfp.block_size
                            bk = bfp.in_features // bfp.block_size
                            values_t = tensor_from_pointer(
                                item.base_va,
                                shape=(bfp.out_features, bfp.in_features),
                                dtype=torch.float8_e4m3fn,
                                device=cuda_dev,
                                nbytes=item.byte_length,
                            )
                            scales_t = tensor_from_pointer(
                                bfp.scales_span.base_va,
                                shape=(bm, bk),
                                dtype=torch.float32,
                                device=cuda_dev,
                                nbytes=bfp.scales_span.byte_length,
                            )
                            staged_2d = staging_buf[: bfp.out_features * bfp.in_features].view(
                                bfp.out_features, bfp.in_features
                            )

                            def _run_begin(
                                v=values_t, s=scales_t, st=staged_2d, bs=bfp.block_size
                            ) -> None:
                                block_fp8_begin_to_staging(v, s, st, block_size=bs)

                            def _run_acc(
                                st=staged_2d, ops=slice_ops, inf=bfp.in_features
                            ) -> None:
                                for r0, r1, a_g, b_g in ops:
                                    accumulate_lora_to_staging(
                                        st, a_g, b_g, adapter_scale, inf, row_start=r0, row_end=r1
                                    )

                            def _run_commit(
                                st=staged_2d, v=values_t, s=scales_t, bs=bfp.block_size
                            ) -> None:
                                block_fp8_commit_from_staging(st, v, s, block_size=bs)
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
                                st=staged_2d, ops=slice_ops, inf=fp4.in_features
                            ) -> None:
                                for r0, r1, a_g, b_g in ops:
                                    accumulate_lora_to_staging(
                                        st, a_g, b_g, adapter_scale, inf, row_start=r0, row_end=r1
                                    )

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

                        _capture_staged_triple(target_key, _run_begin, _run_acc, _run_commit)

                    if matched_moe_layers:
                        assert staging_buf is not None
                        from b12x._lib.quant.csf_blocks import (
                            CsfBlockPayload,
                            Nvfp4CompactBlockPlane,
                        )
                        from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder

                        commit_noop = _persist_tensor(torch.zeros((1,), dtype=torch.uint8), torch.uint8)
                        owned_tensors.append(commit_noop)
                        active_ids_cache: dict[int, torch.Tensor] = {}

                        def _persist_moe_factor(
                            t_cpu: torch.Tensor | None,
                        ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
                            if t_cpu is None:
                                return None
                            if moe_lora_dtype == "fp8":
                                q_cpu, s_cpu = _quantize_batched_lora_fp8(t_cpu)
                                q_gpu = _persist_tensor(q_cpu, torch.float8_e4m3fn)
                                s_gpu = _persist_tensor(s_cpu, torch.float32)
                                owned_tensors.extend((q_gpu, s_gpu))
                                return q_gpu, s_gpu
                            if moe_lora_dtype == "bf16":
                                bf_gpu = _persist_tensor(t_cpu, torch.bfloat16)
                                owned_tensors.append(bf_gpu)
                                return bf_gpu, None
                            raise UsageError(
                                f"unsupported moe_lora_dtype {moe_lora_dtype!r}; expected 'fp8' or 'bf16'"
                            )

                        staging_u8 = staging_buf.view(torch.uint8)

                        for moe_layer in matched_moe_layers:
                            e_cnt = moe_layer.num_experts
                            h_dim = moe_layer.hidden_size
                            loc = moe_layer.local_intermediate

                            if e_cnt not in active_ids_cache:
                                aid = _persist_tensor(
                                    torch.arange(e_cnt, dtype=torch.int32), torch.int32
                                )
                                owned_tensors.append(aid)
                                active_ids_cache[e_cnt] = aid
                            active_ids = active_ids_cache[e_cnt]

                            g_a = _persist_moe_factor(moe_layer.gate_a)
                            g_b = _persist_moe_factor(moe_layer.gate_b)
                            u_a = _persist_moe_factor(moe_layer.up_a)
                            u_b = _persist_moe_factor(moe_layer.up_b)
                            d_a = _persist_moe_factor(moe_layer.down_a)
                            d_b = _persist_moe_factor(moe_layer.down_b)

                            w1_fp4_t = tensor_from_pointer(
                                moe_layer.w1_fp4_span.base_va,
                                shape=(e_cnt, h_dim // 16, (2 * loc // 64) * 128),
                                dtype=torch.int32,
                                device=cuda_dev,
                                nbytes=moe_layer.w1_fp4_span.byte_length,
                            )
                            w2_fp4_t = tensor_from_pointer(
                                moe_layer.w2_fp4_span.base_va,
                                shape=(e_cnt, loc // 16, (h_dim // 64) * 128),
                                dtype=torch.int32,
                                device=cuda_dev,
                                nbytes=moe_layer.w2_fp4_span.byte_length,
                            )
                            csf1_t = tensor_from_pointer(
                                moe_layer.csf1_span.base_va,
                                shape=(moe_layer.csf1_span.byte_length,),
                                dtype=torch.uint8,
                                device=cuda_dev,
                                nbytes=moe_layer.csf1_span.byte_length,
                            )
                            csf2_t = tensor_from_pointer(
                                moe_layer.csf2_span.base_va,
                                shape=(moe_layer.csf2_span.byte_length,),
                                dtype=torch.uint8,
                                device=cuda_dev,
                                nbytes=moe_layer.csf2_span.byte_length,
                            )
                            w1_alphas_t = tensor_from_pointer(
                                moe_layer.w1_alphas_span.base_va,
                                shape=(e_cnt,),
                                dtype=torch.float32,
                                device=cuda_dev,
                                nbytes=moe_layer.w1_alphas_span.byte_length,
                            )
                            w2_alphas_t = tensor_from_pointer(
                                moe_layer.w2_alphas_span.base_va,
                                shape=(e_cnt,),
                                dtype=torch.float32,
                                device=cuda_dev,
                                nbytes=moe_layer.w2_alphas_span.byte_length,
                            )

                            out13_bytes = e_cnt * (h_dim // 16) * (2 * loc)
                            out2_off = ((out13_bytes + 255) // 256) * 256
                            out2_bytes = e_cnt * (loc // 16) * h_dim
                            out13_t = staging_u8[:out13_bytes].view(e_cnt, h_dim // 16, 2 * loc)
                            out2_t = staging_u8[out2_off : out2_off + out2_bytes].view(
                                e_cnt, loc // 16, h_dim
                            )
                            pl1 = Nvfp4CompactBlockPlane(
                                CsfBlockPayload(csf1_t, 2 * loc, h_dim // 16, e_cnt, "nvfp4", True, 3, 1, 1),
                                layout=1,
                            )
                            pl2 = Nvfp4CompactBlockPlane(
                                CsfBlockPayload(csf2_t, h_dim, loc // 16, e_cnt, "nvfp4", True, 3, 1, 1),
                                layout=1,
                            )
                            decoder = Nvfp4CsfDecoder.prepare(pl1, pl2, out13_t, out2_t)
                            extra_resources.append(decoder)

                            gate_col_start = 0 if moe_layer.w1_row_rotation == loc else loc
                            up_col_start = loc if moe_layer.w1_row_rotation == loc else 0

                            def _run_moe_begin(
                                dec=decoder, o13=out13_t, o2=out2_t, aid=active_ids
                            ) -> None:
                                dec.decode_all(o13, o2, active=aid)

                            def _run_moe_acc(
                                w1_t=w1_fp4_t,
                                w2_t=w2_fp4_t,
                                o13=out13_t,
                                o2=out2_t,
                                a1_t=w1_alphas_t,
                                a2_t=w2_alphas_t,
                                ga=g_a,
                                gb=g_b,
                                ua=u_a,
                                ub=u_b,
                                da=d_a,
                                db=d_b,
                                gc_tile=gate_col_start // 64,
                                uc_tile=up_col_start // 64,
                                seed_w1=moe_layer.layer_index * 1009 + 1,
                                seed_w2=moe_layer.layer_index * 2027 + 7,
                            ) -> None:
                                if ga is not None and gb is not None:
                                    patch_nvfp4_w4a16_triton(
                                        w1_t,
                                        o13,
                                        a1_t,
                                        ga[0],
                                        gb[0],
                                        adapter_scale,
                                        a_scale=ga[1],
                                        b_scale=gb[1],
                                        n_tile_offset=gc_tile,
                                        layer_seed=seed_w1,
                                        rounding=moe_rounding,
                                    )
                                if ua is not None and ub is not None:
                                    patch_nvfp4_w4a16_triton(
                                        w1_t,
                                        o13,
                                        a1_t,
                                        ua[0],
                                        ub[0],
                                        adapter_scale,
                                        a_scale=ua[1],
                                        b_scale=ub[1],
                                        n_tile_offset=uc_tile,
                                        layer_seed=seed_w1,
                                        rounding=moe_rounding,
                                    )
                                if da is not None and db is not None:
                                    patch_nvfp4_w4a16_triton(
                                        w2_t,
                                        o2,
                                        a2_t,
                                        da[0],
                                        db[0],
                                        adapter_scale,
                                        a_scale=da[1],
                                        b_scale=db[1],
                                        n_tile_offset=0,
                                        layer_seed=seed_w2,
                                        rounding=moe_rounding,
                                    )

                            def _run_moe_commit(cn=commit_noop) -> None:
                                torch.bitwise_or(cn, 0, out=cn)

                            def _clear_aliased_csf(c1=csf1_t) -> None:
                                # Zero the shared aliased 2 MiB VMM granule before eager warmup so
                                # prior non-routed / expert writes are never read as CSF exception offsets.
                                c1[: min(2 << 20, c1.numel())].zero_()
                                torch.cuda.synchronize(device)

                            _capture_staged_triple(
                                moe_layer.prefix,
                                _run_moe_begin,
                                _run_moe_acc,
                                _run_moe_commit,
                                pre_warmup=_clear_aliased_csf,
                            )
                            torch.cuda.empty_cache()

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

                resources: list[Any] = [*owned_tensors, *extra_resources]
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
                    if rank_sources_only:
                        export_model(
                            prepared,
                            images,
                            storage,
                            export_target,
                            options={},
                            progress=progress,
                            sources=True,
                        )
                        prepared.close()
                        close_host_regions(storage)
                        return None
                    return export_core(
                        prepared,
                        images,
                        storage,
                        export_target,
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


def _export_rank_worker(payload: dict[str, Any]) -> None:
    """Subprocess entrypoint for one TP rank's adapter capture (gives each rank a clean heliopause ARENA)."""
    base_core = payload["base_core"]
    safetensors_path = Path(payload["safetensors_path"])
    peft_cfg = payload["peft_cfg"]
    source_profiles = payload["source_profiles"]
    core_cache = payload["core_cache"]
    deployment = payload["deployment"]
    rank = int(payload["rank"])
    world_size = int(payload["world_size"])
    device = int(payload["device"])
    adapter_window = tuple(payload["adapter_window"])
    nvfp4_global_scale_kind = payload["nvfp4_global_scale_kind"]
    skip_unmatched = bool(payload["skip_unmatched"])
    skip_moe = bool(payload["skip_moe"])
    moe_lora_dtype = str(payload["moe_lora_dtype"])
    moe_rounding = str(payload["moe_rounding"])
    resolved_name = payload["resolved_name"]
    default_scale = float(payload["default_scale"])
    rank_root = Path(payload["rank_root"])
    summary_path = Path(payload["summary_path"]) if payload.get("summary_path") else None

    with PreparedWeightImporter.open(
        base_core,
        profiles=source_profiles,
        cache=core_cache,
        deployment=deployment,
        verify_payloads=False,
        load_payloads=False,
        load_ranks=True,
    ) as importer:
        base_allocations = importer.rank_allocations(rank)
        base_views = tuple(_normalize_base_view(v) for v in importer.rank_catalog(rank).views.values())
        base_model_identity = importer.model_identity
        base_core_id_hex = importer.core_id
        view_by_name = {str(v["name"]): v for v in base_views}

        def _key_filter(mk: str) -> bool:
            if skip_moe and _GLM53_EXPERT_RE.match(mk) is not None:
                return False
            if skip_unmatched:
                return _module_can_match_views(mk, view_by_name, None)
            return True

        key_filter = _key_filter if (skip_unmatched or skip_moe) else None
        patches = load_peft_lora_patches(
            safetensors_path, config=peft_cfg, module_key_filter=key_filter
        )
        matched_moe: list[MatchedNvfp4CsfMoeTarget] = []
        remaining = patches
        if not skip_moe:
            matched_moe, remaining = resolve_nvfp4_csf_moe_layers(
                patches,
                base_views,
                base_allocations,
                rank=rank,
                world_size=world_size,
            )
        del patches
        matched: list[MatchedPatch] = []
        if remaining:
            matched = resolve_base_views(
                remaining,
                base_views,
                base_allocations,
                rank=rank,
                world_size=world_size,
                nvfp4_global_scale_kind=nvfp4_global_scale_kind,
                skip_unmatched=skip_unmatched,
            )
        del remaining
        if not matched and not matched_moe:
            raise UsageError("PEFT LoRA checkpoint matched zero weight views in the base core")

        adapter_base_spans: list[dict[str, Any]] = []
        for item in matched:
            for span in item.base_spans:
                digest = importer.adapter_span_commitment(
                    rank, span.allocation_name, span.byte_offset, span.byte_length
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
        for moe_layer in matched_moe:
            for span in moe_layer.base_spans:
                digest = importer.adapter_span_commitment(
                    rank, span.allocation_name, span.byte_offset, span.byte_length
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

    if summary_path is not None:
        summary_data = {
            "patched_weights": len(matched),
            "patched_slices": sum(len(item.effective_slices) for item in matched),
            "patched_moe_layers": len(matched_moe),
            "patched_moe_experts": sum(m.matched_patch_count for m in matched_moe),
            "touched_bytes_per_rank": sum(int(s["byte_length"]) for s in adapter_base_spans),
        }
        summary_path.write_text(json.dumps(summary_data), encoding="utf-8")

    _capture_rank_adapter_graphs(
        rank=rank,
        world_size=world_size,
        device=device,
        adapter_window=adapter_window,
        matched=matched,
        matched_moe_layers=matched_moe,
        adapter_base_spans=adapter_base_spans,
        resolved_name=resolved_name,
        base_model_identity=base_model_identity,
        base_core_id_hex=base_core_id_hex,
        default_scale=default_scale,
        core_cache=core_cache,
        export_target=rank_root,
        publisher=None,
        progress=None,
        console=None,
        staging=None,
        form="directory",
        rank_sources_only=True,
        moe_lora_dtype=moe_lora_dtype,
        moe_rounding=moe_rounding,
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
    skip_unmatched: bool = False,
    skip_moe: bool = False,
    moe_lora_dtype: str = "fp8",
    moe_rounding: str = "sr",
) -> dict[str, Any]:
    """Prepare and export a signed PEFT LoRA weight-patching adapter core bound to `base_core`."""
    if not math.isfinite(default_scale) or default_scale == 0.0:
        raise UsageError("default_scale must be a finite nonzero float")
    if output_path is None and core_cache is None:
        raise UsageError("export-adapter requires either --output or a configured core cache")
    if moe_lora_dtype not in ("fp8", "bf16"):
        raise UsageError(f"moe_lora_dtype must be 'fp8' or 'bf16', got {moe_lora_dtype!r}")
    if moe_rounding not in ("sr", "rtn"):
        raise UsageError(f"moe_rounding must be 'sr' or 'rtn', got {moe_rounding!r}")

    safetensors_path, peft_cfg, inferred_name = resolve_peft_source(
        adapter_source,
        hub_cache=hub_cache,
        filename=weight_name,
    )
    resolved_name = (adapter_name or inferred_name).strip()
    if not resolved_name:
        raise UsageError("adapter name must be nonempty")

    matched0: list[MatchedPatch] = []
    matched_moe0: list[MatchedNvfp4CsfMoeTarget] = []
    adapter_base_spans0: list[dict[str, Any]] = []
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
        base_model_identity = importer.model_identity
        base_core_id_hex = importer.core_id
        base_hardware = importer.hardware_identity or "adapter"
        all_allocations: list[Mapping[str, Any]] = []
        all_reservations: list[Mapping[str, Any]] = []
        for r in range(tp):
            r_allocs = importer.rank_allocations(r)
            if not r_allocs:
                raise PreparationError(
                    f"base core rank {r} metadata lacks allocation addresses; rebuild flare_heliopause"
                )
            all_allocations.extend(r_allocs)
            all_reservations.extend(importer.rank_reservations(r))

        if tp == 1:
            rank0_views = tuple(_normalize_base_view(v) for v in importer.rank_catalog(0).views.values())
            rank0_allocations = importer.rank_allocations(0)
            view0_by_name = {str(v["name"]): v for v in rank0_views}

            def _key_filter0(mk: str) -> bool:
                if skip_moe and _GLM53_EXPERT_RE.match(mk) is not None:
                    return False
                if skip_unmatched:
                    return _module_can_match_views(mk, view0_by_name, key_normalizer)
                return True

            key_filter = _key_filter0 if (skip_unmatched or skip_moe) else None
            patches = load_peft_lora_patches(
                safetensors_path, config=peft_cfg, module_key_filter=key_filter
            )
            remaining = patches
            if not skip_moe:
                matched_moe0, remaining = resolve_nvfp4_csf_moe_layers(
                    patches, rank0_views, rank0_allocations, rank=0, world_size=1
                )
            del patches
            if remaining:
                matched0 = resolve_base_views(
                    remaining,
                    rank0_views,
                    rank0_allocations,
                    rank=0,
                    world_size=1,
                    nvfp4_global_scale_kind=nvfp4_global_scale_kind,
                    key_normalizer=key_normalizer,
                    skip_unmatched=skip_unmatched,
                )
            del remaining
            if not matched0 and not matched_moe0:
                raise UsageError("PEFT LoRA checkpoint matched zero weight views in the base core")
            for item in matched0:
                for span in item.base_spans:
                    digest = importer.adapter_span_commitment(
                        0, span.allocation_name, span.byte_offset, span.byte_length
                    )
                    adapter_base_spans0.append(
                        {
                            "allocation": span.allocation_name,
                            "fixed_va": span.allocation_fixed_va,
                            "byte_offset": span.byte_offset,
                            "byte_length": span.byte_length,
                            "base_payload_sha256": base64.b64encode(digest).decode("ascii"),
                        }
                    )
            for moe_layer in matched_moe0:
                for span in moe_layer.base_spans:
                    digest = importer.adapter_span_commitment(
                        0, span.allocation_name, span.byte_offset, span.byte_length
                    )
                    adapter_base_spans0.append(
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
        all_allocations,
        all_reservations,
        world=tp,
        device=device,
    )

    if tp == 1:
        export_result = _capture_rank_adapter_graphs(
            rank=0,
            world_size=1,
            device=device,
            adapter_window=adapter_window,
            matched=matched0,
            matched_moe_layers=matched_moe0,
            adapter_base_spans=adapter_base_spans0,
            resolved_name=resolved_name,
            base_model_identity=base_model_identity,
            base_core_id_hex=base_core_id_hex,
            default_scale=default_scale,
            core_cache=core_cache,
            export_target=destination,
            publisher=publisher,
            progress=progress,
            console=console,
            staging=staging,
            form=form,
            rank_sources_only=False,
            moe_lora_dtype=moe_lora_dtype,
            moe_rounding=moe_rounding,
        )
        rank0_stats = {
            "patched_weights": len(matched0),
            "patched_slices": sum(len(item.effective_slices) for item in matched0),
            "patched_moe_layers": len(matched_moe0),
            "patched_moe_experts": sum(m.matched_patch_count for m in matched_moe0),
            "touched_bytes_per_rank": sum(int(s["byte_length"]) for s in adapter_base_spans0),
        }
    else:
        if key_normalizer is not None:
            raise UsageError("multi-rank TP adapter export does not support custom key_normalizer callables")
        import multiprocessing

        import flare_heliopause
        from ignition.preparation.core_file import combine
        from ignition.preparation.core_snapshot import _OPTIONS

        with export_options(core_cache):
            settings = _OPTIONS.get()
            assert settings is not None
            native_stage = flare_heliopause.NativeExportStage(
                Path(destination), staging, settings.cache
            )
            try:
                roots = [Path(native_stage.rank_path(r)) for r in range(tp)]
                summary_file = Path(native_stage.path) / "rank-0.summary.json"
                ctx = multiprocessing.get_context("spawn")
                for r in range(tp):
                    worker_payload = {
                        "base_core": str(base_core),
                        "safetensors_path": str(safetensors_path),
                        "peft_cfg": peft_cfg,
                        "source_profiles": list(source_profiles),
                        "core_cache": core_cache,
                        "deployment": deployment,
                        "rank": r,
                        "world_size": tp,
                        "device": device,
                        "adapter_window": adapter_window,
                        "nvfp4_global_scale_kind": nvfp4_global_scale_kind,
                        "skip_unmatched": skip_unmatched,
                        "skip_moe": skip_moe,
                        "moe_lora_dtype": moe_lora_dtype,
                        "moe_rounding": moe_rounding,
                        "resolved_name": resolved_name,
                        "default_scale": default_scale,
                        "rank_root": str(roots[r]),
                        "summary_path": str(summary_file) if r == 0 else None,
                    }
                    proc = ctx.Process(target=_export_rank_worker, args=(worker_payload,))
                    proc.start()
                    proc.join()
                    if proc.exitcode != 0:
                        raise PreparationError(
                            f"adapter export worker for TP rank {r}/{tp} exited with code {proc.exitcode}"
                        )
                rank0_stats = json.loads(summary_file.read_text(encoding="utf-8"))
                if settings.cache is not None:
                    native_stage.retain_sources(roots)
                export_result = combine(
                    destination,
                    roots,
                    [],
                    publisher=publisher,
                    form=form,
                    cache_only=False,
                    use_cache=False,
                )
            finally:
                native_stage.close()

    if update_adapter_ref is not None:
        ref_path, entry_id = update_adapter_ref
        _atomic_write_text(ref_path, f"{entry_id}\n")

    return {
        "adapter_name": resolved_name,
        "base_model_identity": base_model_identity,
        "base_core_id": base_core_id_hex,
        "tensor_parallel": tp,
        "path": str(destination),
        **rank0_stats,
        "moe_lora_dtype": moe_lora_dtype,
        "moe_rounding": moe_rounding,
        "form": export_result.form,
    }


def cli_export_adapter(args) -> int:
    """CLI handler for `ignition export-adapter`."""
    from ignition.cli.config import Configuration
    from ignition.cli.publishing import public_profiles
    from ignition.cli.serve import signing_publisher

    configuration = Configuration.load(args.config)
    core_cache = args.core_cache or configuration.directory("core_cache")
    hub_cache = args.hub_cache or configuration.directory("hub_cache")
    staging = args.staging or configuration.directory("export_staging")
    if not hasattr(args, "official_source"):
        args.official_source = None
    publisher = signing_publisher(configuration, args)
    profiles = public_profiles(args, configuration)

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
        skip_unmatched=bool(args.skip_unmatched),
        skip_moe=bool(getattr(args, "skip_moe", False)),
        moe_lora_dtype=str(getattr(args, "moe_lora_dtype", "fp8")),
        moe_rounding=str(getattr(args, "moe_rounding", "sr")),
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
    sub.add_argument(
        "--skip-unmatched",
        action="store_true",
        default=False,
        help="Skip PEFT LoRA modules that have no matching base core weight view instead of failing",
    )
    sub.add_argument(
        "--skip-moe",
        action="store_true",
        default=False,
        help="Skip routed MoE expert LoRA modules (patch only attention, dense/shared MLP, and lm_head)",
    )
    sub.add_argument(
        "--moe-lora-dtype",
        choices=("fp8", "bf16"),
        default="fp8",
        help="Storage dtype for routed MoE expert LoRA A/B factors (default: fp8)",
    )
    sub.add_argument(
        "--moe-rounding",
        choices=("sr", "rtn"),
        default="sr",
        help="NVFP4 requantization rounding for routed MoE experts: deterministic unbiased stochastic rounding (sr) or round-to-nearest (rtn)",
    )
    sub.add_argument("--form", choices=("directory", "packed"), default="directory")
    sub.add_argument("--core-cache", type=Path, default=None)
    sub.add_argument("--hub-cache", type=Path, default=None)
    sub.add_argument("--staging", type=Path, default=None)
    sub.add_argument("--signing-key", type=Path, default=None)
    sub.add_argument("--publisher", default=None)
    sub.add_argument("--publisher-key", dest="publisher_keys", action="append", default=[])
    sub.add_argument("--official-source", default=None)
