# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dynamic weight-patching LoRA adapter primitives for BVT HYB-E4M3 and BVT-MoE base cores.

Supports two complementary patching paths targeting Helios's 3-op staged adapter contract
(`PATCH_BEGIN -> PATCH_ACCUMULATE -> PATCH_COMMIT`) with zero Helios runtime changes:

1. Dense BF16/FP16/FP32 attention and shared-expert LoRA patching on BVT MoE base cores,
   including row-slice patching for fused projections (`qkv_proj`, `gate_up_proj`).
2. Native BVT HYB-E4M3 (`hyb_n32k64`, `hash_msb_d2`, `rate_id in {0, 1, 3, 5, 6, 7}`)
   staged weight-patching with selectable `PATCH_COMMIT` encoders:
   - Warp-Register Stratified Beam Viterbi (`beam_m in {8, 16, 32}`) with optional 1-sweep
     Red-Black coordinate-descent polish and `0 B` global backpointer scratch;
   - Exact `L=16` 96-step tail-biting Viterbi re-encoding for maximum single-matrix fidelity.
"""

from __future__ import annotations

import ctypes
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from hyperflare_recipes.components._cuda_device import (
    cuda_device_context,
    is_concrete_tensor,
)

RATE_KSTEP: dict[int, int] = {0: 3, 1: 4, 3: 5, 5: 6, 6: 7, 7: 8}
RATE_SB_BYTES: dict[int, int] = {rate_id: 128 * k_step for rate_id, k_step in RATE_KSTEP.items()}

# Rates supported by PATCH_BEGIN and exact 96-step Viterbi PATCH_COMMIT kernels.
EXACT_SUPPORTED_RATES: frozenset[tuple[int, int]] = frozenset(
    {(3, 11), (4, 11), (5, 11), (5, 10), (6, 10), (7, 9), (8, 8)}
)

# Rates supported by the Warp-Register Stratified Beam Viterbi kernel (R250, R300, R400).
SBEAM_SUPPORTED_RATES: frozenset[tuple[int, int]] = frozenset({(5, 11), (6, 10), (8, 8)})
SBEAM_SUPPORTED_BEAMS: frozenset[int] = frozenset({8, 16, 32})
SUPPORTED_SIGN_XOR_MODE = "hash_msb_d2"

# Canonical P1_8K_D2 E4M3 pair LUT RMS (sigma = 16.0).
P1_8K_D2_LUT_RMS = 15.997981

_DENSE_FLOAT_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


@dataclass(frozen=True)
class BvtTargetQuantMeta:
    """Authoritative per-target BVT HYB-E4M3 quantization metadata read from the base core."""

    in_features: int
    rate_id: int
    k_step: int
    s_bits: int
    apply_fwht128: bool
    sign_xor_mode: str = SUPPORTED_SIGN_XOR_MODE
    lut_rms: float = P1_8K_D2_LUT_RMS


@dataclass(frozen=True)
class BaseWeightSpan:
    """One fixed-VA span inside a prepared base core allocation."""

    allocation_name: str
    allocation_fixed_va: int
    byte_offset: int
    byte_length: int
    base_va: int


@dataclass(frozen=True)
class MatchedDenseFloatTarget:
    """Resolved dense BF16/FP16/FP32 linear weight view on a prepared base core."""

    target_name: str
    weight_view: Mapping[str, Any]
    weight_span: BaseWeightSpan
    dtype: torch.dtype
    shape: tuple[int, int]
    stride: tuple[int, int]

    @property
    def out_features(self) -> int:
        return self.shape[0]

    @property
    def in_features(self) -> int:
        return self.shape[1]

    @property
    def base_spans(self) -> tuple[BaseWeightSpan, ...]:
        """Mutable base VA span dirtied by direct LoRA accumulation."""
        return (self.weight_span,)


@dataclass(frozen=True)
class MatchedBvtHybE4m3Target:
    """Paired BVT HYB-E4M3 (`codes`, `row_scale`, read-only `lut_u8`) base-weight metadata."""

    target_name: str
    codes_view: Mapping[str, Any]
    codes_span: BaseWeightSpan
    row_scale_view: Mapping[str, Any]
    row_scale_span: BaseWeightSpan
    lut_u8_view: Mapping[str, Any]
    lut_u8_span: BaseWeightSpan
    out_features: int
    in_features: int
    rate_id: int
    k_step: int
    s_bits: int
    apply_fwht128: bool
    sign_xor_mode: str = SUPPORTED_SIGN_XOR_MODE
    lut_rms: float = P1_8K_D2_LUT_RMS

    @property
    def base_spans(self) -> tuple[BaseWeightSpan, ...]:
        """Mutable base VA spans dirtied by PATCH_COMMIT (selectively restored by Helios)."""
        return (self.codes_span, self.row_scale_span)

    @property
    def read_only_spans(self) -> tuple[BaseWeightSpan, ...]:
        """Read-only base VA spans mapped during capture and never mutated by PATCH_COMMIT."""
        return (self.lut_u8_span,)


@dataclass(frozen=True)
class SliceLoraPatch:
    """One LoRA delta `(lora_a, lora_b, alpha_scale)` optionally targeting a row slice."""

    source_key: str
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    alpha_scale: float
    row_start: int = 0
    row_end: int | None = None


def _parse_int_list(raw: Any, *, field_name: str) -> list[int]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in core metadata field {field_name!r}") from exc
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        raise TypeError(f"Core metadata field {field_name!r} must be a sequence of ints")
    out: list[int] = []
    for x in raw:
        if isinstance(x, bool) or not isinstance(x, int):
            raise TypeError(
                f"Core metadata field {field_name!r} must contain only ints, got {type(x).__name__}"
            )
        out.append(x)
    return out


def parse_bvt_core_rate_table(core_meta: Mapping[str, Any]) -> dict[int, tuple[int, int]]:
    """Parse authoritative `(rate_id -> (k_step, s_bits))` schedule from BVT core metadata."""
    for key in ("rate_ids", "rate_k_step", "rate_s_bits"):
        if key not in core_meta or core_meta[key] is None:
            raise KeyError(f"BVT core metadata is missing required field {key!r}")
    rate_ids = _parse_int_list(core_meta["rate_ids"], field_name="rate_ids")
    k_steps = _parse_int_list(core_meta["rate_k_step"], field_name="rate_k_step")
    s_bits_list = _parse_int_list(core_meta["rate_s_bits"], field_name="rate_s_bits")
    if not rate_ids or not (len(rate_ids) == len(k_steps) == len(s_bits_list)):
        raise ValueError(
            "BVT core metadata rate_ids, rate_k_step, and rate_s_bits must be non-empty and equal length"
        )
    table: dict[int, tuple[int, int]] = {}
    for rid, ks, sb in zip(rate_ids, k_steps, s_bits_list, strict=True):
        if rid in table:
            raise ValueError(f"Duplicate rate_id={rid} in BVT core metadata")
        if rid not in RATE_KSTEP or RATE_KSTEP[rid] != ks:
            raise ValueError(f"Unsupported (rate_id={rid}, k_step={ks}) in BVT core metadata")
        if (ks, sb) not in EXACT_SUPPORTED_RATES:
            raise ValueError(
                f"Unsupported BVT rate (k_step={ks}, s_bits={sb}); "
                f"expected one of {sorted(EXACT_SUPPORTED_RATES)}"
            )
        table[rid] = (ks, sb)
    return table


def validate_bvt_target_quant_meta(
    meta: BvtTargetQuantMeta,
    *,
    codes_nbytes: int,
    out_features: int,
) -> None:
    """Validate authoritative per-target BVT quantization metadata against buffer byte geometry."""
    if not isinstance(meta.apply_fwht128, bool):
        raise TypeError(
            f"apply_fwht128 must be a bool, got {type(meta.apply_fwht128).__name__}"
        )
    for field_name, val in (
        ("in_features", meta.in_features),
        ("rate_id", meta.rate_id),
        ("k_step", meta.k_step),
        ("s_bits", meta.s_bits),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{field_name} must be an int, got {type(val).__name__}")
    if meta.sign_xor_mode != SUPPORTED_SIGN_XOR_MODE:
        raise ValueError(
            f"Unsupported BVT sign_xor_mode={meta.sign_xor_mode!r}; "
            f"kernels require {SUPPORTED_SIGN_XOR_MODE!r}"
        )
    if meta.rate_id not in RATE_KSTEP or RATE_KSTEP[meta.rate_id] != int(meta.k_step):
        raise ValueError(
            f"Inconsistent BVT rate_id={meta.rate_id} and k_step={meta.k_step}"
        )
    ks, sb = int(meta.k_step), int(meta.s_bits)
    if (ks, sb) not in EXACT_SUPPORTED_RATES:
        raise ValueError(
            f"Unsupported BVT rate (k_step={ks}, s_bits={sb}); "
            f"expected one of {sorted(EXACT_SUPPORTED_RATES)}"
        )
    if out_features <= 0 or (out_features % 32) != 0:
        raise ValueError(f"BVT out_features={out_features} must be a positive multiple of 32")
    if meta.in_features <= 0 or (meta.in_features % 64) != 0:
        raise ValueError(f"BVT in_features={meta.in_features} must be a positive multiple of 64")
    if meta.apply_fwht128 and (meta.in_features % 128) != 0:
        raise ValueError(
            f"apply_fwht128=True requires in_features % 128 == 0, got {meta.in_features}"
        )
    if not (math.isfinite(meta.lut_rms) and meta.lut_rms > 0.0):
        raise ValueError(f"lut_rms must be positive and finite, got {meta.lut_rms}")
    expected_bytes = (out_features // 32) * (meta.in_features // 64) * 128 * ks
    if int(codes_nbytes) != expected_bytes:
        raise ValueError(
            f"BVT codes byte length {codes_nbytes} does not match declared metadata "
            f"(N={out_features}, K={meta.in_features}, k_step={ks} -> {expected_bytes} bytes)"
        )


def _make_base_span(
    view: Mapping[str, Any], alloc_by_name: Mapping[str, Mapping[str, Any]]
) -> BaseWeightSpan:
    alloc_name = str(view["allocation"])
    if alloc_name not in alloc_by_name:
        raise ValueError(f"View {view['name']!r} references unknown allocation {alloc_name!r}")
    alloc = alloc_by_name[alloc_name]
    fixed_va = int(alloc["address"])
    offset = int(view["offset"])
    nbytes = int(view["nbytes"])
    alloc_nbytes = int(alloc["nbytes"])
    if offset < 0 or nbytes <= 0 or offset + nbytes > alloc_nbytes:
        raise ValueError(
            f"View {view['name']!r} span [{offset}, {offset + nbytes}) exceeds "
            f"allocation {alloc_name!r} size {alloc_nbytes}"
        )
    return BaseWeightSpan(
        allocation_name=alloc_name,
        allocation_fixed_va=fixed_va,
        byte_offset=offset,
        byte_length=nbytes,
        base_va=fixed_va + offset,
    )


def _validate_1d_contiguous_view(
    view: Mapping[str, Any], *, expected_dtype: str, elem_size: int
) -> tuple[int, int]:
    name = str(view["name"])
    dtype_name = str(view["dtype"]).lower()
    if dtype_name != expected_dtype:
        raise ValueError(f"BVT view {name!r} must have dtype {expected_dtype!r}, got {dtype_name!r}")
    shape = tuple(int(d) for d in view["shape"])
    stride = tuple(int(s) for s in view["stride"])
    if len(shape) != 1 or shape[0] <= 0:
        raise ValueError(f"BVT view {name!r} must be non-empty 1-D, got shape={shape}")
    if stride != (1,):
        raise ValueError(f"BVT view {name!r} must be contiguous 1-D with stride (1,), got {stride}")
    nbytes = int(view["nbytes"])
    expected_bytes = shape[0] * elem_size
    if nbytes != expected_bytes:
        raise ValueError(
            f"BVT view {name!r} nbytes={nbytes} does not match shape={shape} dtype={expected_dtype} "
            f"({expected_bytes} bytes)"
        )
    return shape[0], nbytes


def resolve_dense_float_views(
    base_views: Sequence[Mapping[str, Any]],
    base_allocations: Sequence[Mapping[str, Any]],
    *,
    target_names: Sequence[str] | None = None,
) -> dict[str, MatchedDenseFloatTarget]:
    """Resolve contiguous 2-D BF16/FP16/FP32 weight views on a base core (e.g. BVT-MoE attention/shared)."""
    alloc_by_name = {str(a["name"]): a for a in base_allocations}
    view_by_name = {str(v["name"]): v for v in base_views}
    candidates = list(target_names) if target_names is not None else sorted(view_by_name.keys())
    targets: dict[str, MatchedDenseFloatTarget] = {}
    for name in candidates:
        view = view_by_name.get(name)
        if view is None:
            if target_names is not None:
                raise KeyError(f"Dense float weight view {name!r} not found in base core catalog")
            continue
        dtype_name = str(view["dtype"]).lower()
        dtype = _DENSE_FLOAT_DTYPES.get(dtype_name)
        if dtype is None:
            if target_names is not None:
                raise ValueError(
                    f"Dense float weight view {name!r} has unsupported dtype {dtype_name!r}"
                )
            continue
        shape = tuple(int(d) for d in view["shape"])
        stride = tuple(int(s) for s in view["stride"])
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            if target_names is not None:
                raise ValueError(
                    f"Dense float weight view {name!r} must be non-empty 2-D, got {shape}"
                )
            continue
        if stride != (shape[1], 1):
            if target_names is not None:
                raise ValueError(
                    f"Dense float weight view {name!r} must be contiguous row-major, "
                    f"got stride={stride} for shape={shape}"
                )
            continue
        span = _make_base_span(view, alloc_by_name)
        expected_bytes = shape[0] * shape[1] * torch.empty((), dtype=dtype).element_size()
        if span.byte_length != expected_bytes:
            raise ValueError(
                f"Dense float weight view {name!r} byte length {span.byte_length} does not match "
                f"shape {shape} dtype {dtype_name} ({expected_bytes} bytes)"
            )
        targets[name] = MatchedDenseFloatTarget(
            target_name=name,
            weight_view=view,
            weight_span=span,
            dtype=dtype,
            shape=(shape[0], shape[1]),
            stride=(stride[0], stride[1]),
        )
    return targets


def resolve_bvt_dense_views(
    base_views: Sequence[Mapping[str, Any]],
    base_allocations: Sequence[Mapping[str, Any]],
    *,
    target_meta_by_prefix: Mapping[str, BvtTargetQuantMeta],
) -> dict[str, MatchedBvtHybE4m3Target]:
    """Resolve single-plane BVT HYB-E4M3 targets strictly against authoritative core metadata.

    Every resolved target must supply explicit `BvtTargetQuantMeta` (no byte-size `in_features`,
    `s_bits`, `apply_fwht128`, or `sign_xor_mode` inference). Fails closed when any complete
    `(*.codes, *.row_scale, *.lut_u8)` triplet lacks metadata, when a requested prefix is missing
    from `base_views`, or when view shapes, strides, dtypes, or byte lengths disagree with metadata.
    """
    alloc_by_name = {str(a["name"]): a for a in base_allocations}
    view_by_name = {str(v["name"]): v for v in base_views}

    discovered_complete: set[str] = set()
    for name in view_by_name:
        if not name.endswith(".codes"):
            continue
        prefix = name[: -len(".codes")]
        if f"{prefix}.row_scale" in view_by_name and f"{prefix}.lut_u8" in view_by_name:
            discovered_complete.add(prefix)

    missing_meta = sorted(discovered_complete - set(target_meta_by_prefix.keys()))
    if missing_meta:
        raise KeyError(
            "Missing authoritative BVT quantization metadata for target(s): "
            + ", ".join(repr(p) for p in missing_meta)
        )

    targets: dict[str, MatchedBvtHybE4m3Target] = {}
    for prefix, meta in sorted(target_meta_by_prefix.items()):
        v_codes = view_by_name.get(f"{prefix}.codes")
        v_rs = view_by_name.get(f"{prefix}.row_scale")
        v_lut = view_by_name.get(f"{prefix}.lut_u8")
        if v_codes is None or v_rs is None or v_lut is None:
            raise KeyError(
                f"BVT target {prefix!r} is missing one or more required views "
                f"(.codes, .row_scale, .lut_u8) in base core catalog"
            )
        _, codes_nbytes = _validate_1d_contiguous_view(
            v_codes, expected_dtype="uint8", elem_size=1
        )
        out_features, _ = _validate_1d_contiguous_view(
            v_rs, expected_dtype="float16", elem_size=2
        )
        lut_elems, lut_nbytes = _validate_1d_contiguous_view(
            v_lut, expected_dtype="uint8", elem_size=1
        )
        if lut_elems != 8192 or lut_nbytes != 8192:
            raise ValueError(
                f"BVT view {prefix + '.lut_u8'!r} must be 8192 bytes, got {lut_nbytes}"
            )
        validate_bvt_target_quant_meta(
            meta, codes_nbytes=codes_nbytes, out_features=out_features
        )
        codes_span = _make_base_span(v_codes, alloc_by_name)
        row_scale_span = _make_base_span(v_rs, alloc_by_name)
        lut_u8_span = _make_base_span(v_lut, alloc_by_name)
        targets[prefix] = MatchedBvtHybE4m3Target(
            target_name=prefix,
            codes_view=v_codes,
            codes_span=codes_span,
            row_scale_view=v_rs,
            row_scale_span=row_scale_span,
            lut_u8_view=v_lut,
            lut_u8_span=lut_u8_span,
            out_features=out_features,
            in_features=int(meta.in_features),
            rate_id=int(meta.rate_id),
            k_step=int(meta.k_step),
            s_bits=int(meta.s_bits),
            apply_fwht128=bool(meta.apply_fwht128),
            sign_xor_mode=meta.sign_xor_mode,
            lut_rms=float(meta.lut_rms),
        )
    return targets


def _resolve_scalar_scale(adapter_scale: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if adapter_scale.numel() != 1:
        raise ValueError(
            f"adapter_scale must contain exactly 1 element, got shape={tuple(adapter_scale.shape)}"
        )
    if is_concrete_tensor(target) and target.is_cuda and adapter_scale.device != target.device:
        with cuda_device_context(target.device, tensor=target):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError(
                    f"adapter_scale on {adapter_scale.device} must match target device "
                    f"{target.device} during CUDA graph capture"
                )
    return adapter_scale.to(device=target.device, dtype=torch.float32).reshape(())


def accumulate_lora_to_staging(
    staged_2d: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b_scaled: torch.Tensor,
    adapter_scale: torch.Tensor,
    *,
    row_start: int = 0,
    row_end: int | None = None,
    in_features: int | None = None,
) -> None:
    """PATCH_ACCUMULATE: accumulate `adapter_scale * (lora_b_scaled @ lora_a)` into FP32 `staged_2d`."""
    if staged_2d.ndim != 2 or staged_2d.dtype != torch.float32:
        raise ValueError(
            f"staged_2d must be 2-D float32, got shape={tuple(staged_2d.shape)} dtype={staged_2d.dtype}"
        )
    out_rows, total_cols = int(staged_2d.shape[0]), int(staged_2d.shape[1])
    r1 = out_rows if row_end is None else int(row_end)
    in_k = total_cols if in_features is None else int(in_features)
    if row_start < 0 or r1 > out_rows or row_start >= r1:
        raise ValueError(f"Invalid row slice [{row_start}, {r1}) for out_rows={out_rows}")
    if in_k <= 0 or in_k > total_cols:
        raise ValueError(f"Invalid in_features={in_k} for total_cols={total_cols}")
    if lora_b_scaled.ndim != 2 or lora_a.ndim != 2:
        raise ValueError("lora_b_scaled and lora_a must be 2-D tensors")
    if lora_b_scaled.shape[0] != (r1 - row_start) or lora_a.shape[1] != in_k:
        raise ValueError(
            f"LoRA delta shape ({lora_b_scaled.shape[0]}, {lora_a.shape[1]}) does not match "
            f"target slice ({r1 - row_start}, {in_k})"
        )
    if lora_b_scaled.shape[1] != lora_a.shape[0]:
        raise ValueError(
            f"LoRA rank mismatch: lora_b_scaled.shape[1]={lora_b_scaled.shape[1]} != "
            f"lora_a.shape[0]={lora_a.shape[0]}"
        )
    delta = torch.mm(lora_b_scaled.to(torch.float32), lora_a.to(torch.float32))
    scale_f32 = _resolve_scalar_scale(adapter_scale, staged_2d)
    if row_start == 0 and r1 == out_rows and in_k == total_cols:
        staged_2d.addcmul_(delta, scale_f32)
    else:
        staged_2d[row_start:r1, :in_k].addcmul_(delta, scale_f32)


def apply_dense_lora_patch(
    weight_2d: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b_scaled: torch.Tensor,
    adapter_scale: torch.Tensor,
    *,
    row_start: int = 0,
    row_end: int | None = None,
) -> None:
    """Apply an in-place dense BF16/FP16/FP32 LoRA delta (full or fused row-slice) in FP32."""
    if weight_2d.ndim != 2 or weight_2d.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            f"weight_2d must be 2-D BF16/FP16/FP32, got shape={tuple(weight_2d.shape)} dtype={weight_2d.dtype}"
        )
    if lora_b_scaled.ndim != 2 or lora_a.ndim != 2:
        raise ValueError("lora_b_scaled and lora_a must be 2-D tensors")
    out_rows, in_cols = int(weight_2d.shape[0]), int(weight_2d.shape[1])
    r1 = out_rows if row_end is None else int(row_end)
    if row_start < 0 or r1 > out_rows or row_start >= r1:
        raise ValueError(f"Invalid row slice [{row_start}, {r1}) for out_rows={out_rows}")
    if lora_b_scaled.shape[0] != (r1 - row_start) or lora_a.shape[1] != in_cols:
        raise ValueError(
            f"LoRA delta shape ({lora_b_scaled.shape[0]}, {lora_a.shape[1]}) does not match "
            f"target slice ({r1 - row_start}, {in_cols})"
        )
    if lora_b_scaled.shape[1] != lora_a.shape[0]:
        raise ValueError(
            f"LoRA rank mismatch: lora_b_scaled.shape[1]={lora_b_scaled.shape[1]} != "
            f"lora_a.shape[0]={lora_a.shape[0]}"
        )
    delta = torch.mm(lora_b_scaled.to(torch.float32), lora_a.to(torch.float32))
    scale_f32 = _resolve_scalar_scale(adapter_scale, weight_2d)
    target = weight_2d if (row_start == 0 and r1 == out_rows) else weight_2d[row_start:r1]
    updated = target.to(torch.float32).addcmul_(delta, scale_f32).to(weight_2d.dtype)
    target.copy_(updated)


def bvt_scratch_sizes(
    max_n: int,
    max_k: int,
    *,
    commit_mode: str = "sbeam",
    grid_ctas: int | None = None,
    max_s_bits: int = 11,
) -> dict[str, int]:
    """Compute exact byte sizes for zero-payload VMM scratch buffers (`bp_bytes == 0` for `sbeam`)."""
    if max_n <= 0 or max_k <= 0 or (max_n % 32) != 0 or (max_k % 64) != 0:
        raise ValueError(f"max_n={max_n}, max_k={max_k} must be positive multiples of (32, 64)")
    if commit_mode not in ("sbeam", "exact"):
        raise ValueError(f"commit_mode must be 'sbeam' or 'exact', got {commit_mode!r}")
    if int(max_s_bits) not in (8, 9, 10, 11):
        raise ValueError(f"max_s_bits must be in {{8, 9, 10, 11}}, got {max_s_bits}")
    if grid_ctas is not None and int(grid_ctas) <= 0:
        raise ValueError(f"grid_ctas must be positive when provided, got {grid_ctas}")
    max_rings = (max_n // 32) * (max_k // 32) * 8
    v_bytes = max_rings * 64
    dot_elems = max_n * (max_k // 32)
    if commit_mode == "sbeam":
        bp_bytes = 0
    else:
        if grid_ctas is None:
            raise ValueError(
                "commit_mode='exact' requires an explicit positive grid_ctas "
                "(e.g. device multi_processor_count)"
            )
        wpc = 4 if int(max_s_bits) >= 11 else 8
        bp_bytes = int(grid_ctas) * wpc * 64 * (1 << int(max_s_bits))
    return {
        "bp_bytes": bp_bytes,
        "v_bytes": v_bytes,
        "dot_elems": dot_elems,
        "total_bytes": bp_bytes + v_bytes + 2 * dot_elems * 4,
    }


def _validate_cuda_buffer(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    min_bytes: int,
    alignment: int = 1,
) -> None:
    if not tensor.is_cuda or tensor.device != device:
        raise ValueError(f"{name} must reside on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    actual_bytes = tensor.numel() * tensor.element_size()
    if actual_bytes < min_bytes:
        raise ValueError(f"{name} requires at least {min_bytes} bytes, got {actual_bytes}")
    if alignment > 1 and (tensor.data_ptr() % alignment) != 0:
        raise ValueError(
            f"{name} data pointer 0x{tensor.data_ptr():x} must be {alignment}-byte aligned"
        )


def _validate_staged_matrix(staged_2d: torch.Tensor, *, apply_fwht128: bool) -> tuple[int, int]:
    if not staged_2d.is_cuda:
        raise ValueError(f"staged_2d must reside on a CUDA device, got {staged_2d.device}")
    if staged_2d.ndim != 2 or not staged_2d.is_contiguous() or staged_2d.dtype != torch.float32:
        raise ValueError(
            f"staged_2d must be contiguous 2-D float32, got shape={tuple(staged_2d.shape)} "
            f"dtype={staged_2d.dtype} contiguous={staged_2d.is_contiguous()}"
        )
    if (staged_2d.data_ptr() % 16) != 0:
        raise ValueError(
            f"staged_2d data pointer 0x{staged_2d.data_ptr():x} must be 16-byte aligned"
        )
    n, k = int(staged_2d.shape[0]), int(staged_2d.shape[1])
    if n <= 0 or k <= 0 or (n % 32) != 0 or (k % 64) != 0:
        raise ValueError(f"staged_2d shape ({n}, {k}) must be a positive multiple of (32, 64)")
    if apply_fwht128 and (k % 128) != 0:
        raise ValueError(f"apply_fwht128=True requires K % 128 == 0, got K={k}")
    return n, k


class BvtLoraPatchRuntime:
    """Ctypes driver for graph-capturable SM120/SM121 BVT HYB-E4M3 3-op staged patcher kernels."""

    def __init__(
        self,
        exact_so_path: str | Path,
        *,
        sbeam_so_path: str | Path | None = None,
        grid_ctas: int | None = None,
    ) -> None:
        if grid_ctas is not None and int(grid_ctas) <= 0:
            raise ValueError(f"grid_ctas must be positive when provided, got {grid_ctas}")
        self.exact_so_path = Path(exact_so_path)
        self.sbeam_so_path = Path(sbeam_so_path) if sbeam_so_path is not None else None
        self.grid_ctas: int | None = None if grid_ctas is None else int(grid_ctas)

        lib = ctypes.CDLL(str(self.exact_so_path))
        lib.bvt_lora_patch_prepare_kernels.argtypes = []
        lib.bvt_lora_patch_prepare_kernels.restype = ctypes.c_int

        lib.bvt_lora_patch_begin_cuda.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.bvt_lora_patch_begin_cuda.restype = ctypes.c_int

        lib.bvt_lora_patch_commit_cuda.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.bvt_lora_patch_commit_cuda.restype = ctypes.c_int
        self._exact_lib = lib
        self._exact_prepared_devices: set[int] = set()

        self._sbeam_lib = None
        self._sbeam_prepared_devices: set[int] = set()
        if self.sbeam_so_path is not None:
            slib = ctypes.CDLL(str(self.sbeam_so_path))
            slib.bvt_sbeam_prepare_kernels.argtypes = []
            slib.bvt_sbeam_prepare_kernels.restype = ctypes.c_int
            slib.bvt_sbeam_commit_cuda.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            slib.bvt_sbeam_commit_cuda.restype = ctypes.c_int
            self._sbeam_lib = slib

    def _resolve_grid_ctas(self, device: torch.device | int | None = None) -> int:
        if self.grid_ctas is not None:
            return self.grid_ctas
        dev = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        if dev.type != "cuda":
            raise ValueError(f"grid_ctas derivation requires a CUDA device, got {dev}")
        return max(1, int(torch.cuda.get_device_properties(dev).multi_processor_count))

    def prepare(self, device: torch.device | int | None = None) -> None:
        """Configure dynamic SMEM attributes once per CUDA device before graph capture."""
        dev = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        if dev.type != "cuda":
            raise ValueError(f"prepare() requires a CUDA device, got {dev}")
        dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
        need_exact = dev_idx not in self._exact_prepared_devices
        need_sbeam = self._sbeam_lib is not None and dev_idx not in self._sbeam_prepared_devices
        if not need_exact and not need_sbeam:
            return
        with cuda_device_context(dev_idx):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"BvtLoraPatchRuntime.prepare(cuda:{dev_idx}) must be called before CUDA graph capture"
                )
            if need_exact:
                rc = self._exact_lib.bvt_lora_patch_prepare_kernels()
                if rc != 0:
                    raise RuntimeError(f"bvt_lora_patch_prepare_kernels failed rc={rc}")
                self._exact_prepared_devices.add(dev_idx)
            if need_sbeam:
                rc = self._sbeam_lib.bvt_sbeam_prepare_kernels()
                if rc != 0:
                    raise RuntimeError(f"bvt_sbeam_prepare_kernels failed rc={rc}")
                self._sbeam_prepared_devices.add(dev_idx)

    def scratch_sizes(
        self,
        max_n: int,
        max_k: int,
        *,
        commit_mode: str = "sbeam",
        max_s_bits: int = 11,
        device: torch.device | int | None = None,
    ) -> dict[str, int]:
        effective_ctas = (
            self._resolve_grid_ctas(device) if commit_mode == "exact" else self.grid_ctas
        )
        return bvt_scratch_sizes(
            max_n,
            max_k,
            commit_mode=commit_mode,
            grid_ctas=effective_ctas,
            max_s_bits=max_s_bits,
        )

    def begin_to_staging(
        self,
        codes_u8: torch.Tensor,
        row_scale_f16: torch.Tensor,
        lut_u8: torch.Tensor,
        staged_2d: torch.Tensor,
        *,
        k_step: int,
        s_bits: int,
        apply_fwht128: bool = True,
    ) -> None:
        """PATCH_BEGIN: dequantize BVT HYB-E4M3 `(codes, row_scale, lut)` into FP32 `staged_2d`."""
        ks, sb = int(k_step), int(s_bits)
        if (ks, sb) not in EXACT_SUPPORTED_RATES:
            raise ValueError(
                f"PATCH_BEGIN supports (k_step, s_bits) in {sorted(EXACT_SUPPORTED_RATES)}, "
                f"got ({ks}, {sb})"
            )
        n, k = _validate_staged_matrix(staged_2d, apply_fwht128=apply_fwht128)
        dev = staged_2d.device
        codes_bytes = (n // 32) * (k // 64) * 128 * ks
        _validate_cuda_buffer(
            codes_u8,
            name="codes_u8",
            device=dev,
            dtype=torch.uint8,
            min_bytes=codes_bytes,
            alignment=16,
        )
        _validate_cuda_buffer(
            row_scale_f16,
            name="row_scale_f16",
            device=dev,
            dtype=torch.float16,
            min_bytes=n * 2,
            alignment=2,
        )
        _validate_cuda_buffer(
            lut_u8,
            name="lut_u8",
            device=dev,
            dtype=torch.uint8,
            min_bytes=8192,
            alignment=2,
        )
        self.prepare(dev)
        with cuda_device_context(dev, tensor=staged_2d):
            stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
            rc = self._exact_lib.bvt_lora_patch_begin_cuda(
                ctypes.c_void_p(codes_u8.data_ptr()),
                ctypes.c_void_p(row_scale_f16.data_ptr()),
                ctypes.c_void_p(lut_u8.data_ptr()),
                ctypes.c_void_p(staged_2d.data_ptr()),
                n,
                k,
                ks,
                sb,
                1 if apply_fwht128 else 0,
                stream,
            )
        if rc != 0:
            raise RuntimeError(f"bvt_lora_patch_begin_cuda failed rc={rc}")

    def accumulate_to_staging(
        self,
        staged_2d: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b_scaled: torch.Tensor,
        adapter_scale: torch.Tensor,
        *,
        row_start: int = 0,
        row_end: int | None = None,
        in_features: int | None = None,
    ) -> None:
        """PATCH_ACCUMULATE: accumulate LoRA delta into FP32 `staged_2d`."""
        accumulate_lora_to_staging(
            staged_2d,
            lora_a,
            lora_b_scaled,
            adapter_scale,
            row_start=row_start,
            row_end=row_end,
            in_features=in_features,
        )

    def commit_from_staging_sbeam(
        self,
        staged_2d: torch.Tensor,
        codes_u8_dst: torch.Tensor,
        row_scale_f16_dst: torch.Tensor,
        lut_u8: torch.Tensor,
        v_scratch: torch.Tensor,
        dot_num_scratch: torch.Tensor,
        dot_den_scratch: torch.Tensor,
        *,
        k_step: int,
        s_bits: int,
        codes_base_u8: torch.Tensor | None = None,
        beam_m: int = 16,
        cd_polish_sweeps: int | None = None,
        apply_fwht128: bool = True,
        lut_rms: float = P1_8K_D2_LUT_RMS,
    ) -> None:
        """PATCH_COMMIT via Warp-Register Stratified Beam Viterbi (`0 B` bp_scratch).

        Pass `codes_base_u8` when warm-starting each ring's anchor state from an initialized
        base-code tensor (which may alias `codes_u8_dst` for in-place patching). Omit
        `codes_base_u8` (default `None`) for a deterministic `s_anchor = 0` start that never
        reads `codes_u8_dst` before overwriting it.

        Optional 2-color Red-Black CD polish applies strictly to R400 (`k_step=8, s_bits=8`)
        and defaults to `1` on `(8, 8)` and `0` on `R300`/`R250`.
        """
        if self._sbeam_lib is None:
            raise RuntimeError("sbeam_so_path was not configured on this BvtLoraPatchRuntime")
        ks, sb = int(k_step), int(s_bits)
        if (ks, sb) not in SBEAM_SUPPORTED_RATES:
            raise ValueError(
                f"Stratified beam commit supports (k_step, s_bits) in {sorted(SBEAM_SUPPORTED_RATES)}, "
                f"got ({ks}, {sb})"
            )
        if int(beam_m) not in SBEAM_SUPPORTED_BEAMS:
            raise ValueError(
                f"beam_m must be in {sorted(SBEAM_SUPPORTED_BEAMS)}, got {beam_m}"
            )
        sweeps = (1 if (ks, sb) == (8, 8) else 0) if cd_polish_sweeps is None else int(cd_polish_sweeps)
        if sweeps < 0 or (sweeps > 0 and (ks, sb) != (8, 8)):
            raise ValueError(
                f"cd_polish_sweeps={sweeps} is only supported for R400 (k_step=8, s_bits=8)"
            )
        if not (math.isfinite(lut_rms) and lut_rms > 0.0):
            raise ValueError(f"lut_rms must be positive and finite, got {lut_rms}")
        n, k = _validate_staged_matrix(staged_2d, apply_fwht128=apply_fwht128)
        dev = staged_2d.device
        effective_ctas = self._resolve_grid_ctas(dev)
        req = bvt_scratch_sizes(
            n, k, commit_mode="sbeam", grid_ctas=effective_ctas, max_s_bits=sb
        )
        codes_bytes = (n // 32) * (k // 64) * 128 * ks
        _validate_cuda_buffer(
            codes_u8_dst,
            name="codes_u8_dst",
            device=dev,
            dtype=torch.uint8,
            min_bytes=codes_bytes,
            alignment=16,
        )
        if codes_base_u8 is not None:
            _validate_cuda_buffer(
                codes_base_u8,
                name="codes_base_u8",
                device=dev,
                dtype=torch.uint8,
                min_bytes=codes_bytes,
                alignment=16,
            )
            base_ptr = ctypes.c_void_p(codes_base_u8.data_ptr())
        else:
            base_ptr = ctypes.c_void_p(0)
        _validate_cuda_buffer(
            row_scale_f16_dst,
            name="row_scale_f16_dst",
            device=dev,
            dtype=torch.float16,
            min_bytes=n * 2,
            alignment=2,
        )
        _validate_cuda_buffer(
            lut_u8, name="lut_u8", device=dev, dtype=torch.uint8, min_bytes=8192, alignment=2
        )
        _validate_cuda_buffer(
            v_scratch, name="v_scratch", device=dev, dtype=torch.uint8, min_bytes=req["v_bytes"]
        )
        _validate_cuda_buffer(
            dot_num_scratch,
            name="dot_num_scratch",
            device=dev,
            dtype=torch.float32,
            min_bytes=req["dot_elems"] * 4,
            alignment=4,
        )
        _validate_cuda_buffer(
            dot_den_scratch,
            name="dot_den_scratch",
            device=dev,
            dtype=torch.float32,
            min_bytes=req["dot_elems"] * 4,
            alignment=4,
        )
        self.prepare(dev)
        with cuda_device_context(dev, tensor=staged_2d):
            stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
            rc = self._sbeam_lib.bvt_sbeam_commit_cuda(
                ctypes.c_void_p(staged_2d.data_ptr()),
                ctypes.c_void_p(codes_u8_dst.data_ptr()),
                base_ptr,
                ctypes.c_void_p(row_scale_f16_dst.data_ptr()),
                ctypes.c_void_p(lut_u8.data_ptr()),
                ctypes.c_void_p(v_scratch.data_ptr()),
                ctypes.c_void_p(dot_num_scratch.data_ptr()),
                ctypes.c_void_p(dot_den_scratch.data_ptr()),
                n,
                k,
                ks,
                sb,
                int(beam_m),
                sweeps,
                1 if apply_fwht128 else 0,
                effective_ctas,
                float(lut_rms),
                stream,
            )
        if rc != 0:
            raise RuntimeError(f"bvt_sbeam_commit_cuda failed rc={rc}")

    def commit_from_staging_exact(
        self,
        staged_2d: torch.Tensor,
        codes_u8_dst: torch.Tensor,
        row_scale_f16_dst: torch.Tensor,
        lut_u8: torch.Tensor,
        bp_scratch: torch.Tensor,
        v_scratch: torch.Tensor,
        dot_num_scratch: torch.Tensor,
        dot_den_scratch: torch.Tensor,
        *,
        k_step: int,
        s_bits: int,
        apply_fwht128: bool = True,
        refine_row_scale: bool = True,
        lut_rms: float = P1_8K_D2_LUT_RMS,
    ) -> None:
        """PATCH_COMMIT via exact L=16 96-step tail-biting Viterbi re-encoding."""
        ks, sb = int(k_step), int(s_bits)
        if (ks, sb) not in EXACT_SUPPORTED_RATES:
            raise ValueError(
                f"Exact Viterbi commit supports (k_step, s_bits) in {sorted(EXACT_SUPPORTED_RATES)}, "
                f"got ({ks}, {sb})"
            )
        if not (math.isfinite(lut_rms) and lut_rms > 0.0):
            raise ValueError(f"lut_rms must be positive and finite, got {lut_rms}")
        n, k = _validate_staged_matrix(staged_2d, apply_fwht128=apply_fwht128)
        dev = staged_2d.device
        effective_ctas = self._resolve_grid_ctas(dev)
        req = bvt_scratch_sizes(
            n, k, commit_mode="exact", grid_ctas=effective_ctas, max_s_bits=sb
        )
        codes_bytes = (n // 32) * (k // 64) * 128 * ks
        _validate_cuda_buffer(
            codes_u8_dst,
            name="codes_u8_dst",
            device=dev,
            dtype=torch.uint8,
            min_bytes=codes_bytes,
            alignment=16,
        )
        _validate_cuda_buffer(
            row_scale_f16_dst,
            name="row_scale_f16_dst",
            device=dev,
            dtype=torch.float16,
            min_bytes=n * 2,
            alignment=2,
        )
        _validate_cuda_buffer(
            lut_u8, name="lut_u8", device=dev, dtype=torch.uint8, min_bytes=8192, alignment=2
        )
        _validate_cuda_buffer(
            bp_scratch, name="bp_scratch", device=dev, dtype=torch.uint8, min_bytes=req["bp_bytes"]
        )
        _validate_cuda_buffer(
            v_scratch, name="v_scratch", device=dev, dtype=torch.uint8, min_bytes=req["v_bytes"]
        )
        _validate_cuda_buffer(
            dot_num_scratch,
            name="dot_num_scratch",
            device=dev,
            dtype=torch.float32,
            min_bytes=req["dot_elems"] * 4,
            alignment=4,
        )
        _validate_cuda_buffer(
            dot_den_scratch,
            name="dot_den_scratch",
            device=dev,
            dtype=torch.float32,
            min_bytes=req["dot_elems"] * 4,
            alignment=4,
        )
        self.prepare(dev)
        with cuda_device_context(dev, tensor=staged_2d):
            stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
            rc = self._exact_lib.bvt_lora_patch_commit_cuda(
                ctypes.c_void_p(staged_2d.data_ptr()),
                ctypes.c_void_p(codes_u8_dst.data_ptr()),
                ctypes.c_void_p(row_scale_f16_dst.data_ptr()),
                ctypes.c_void_p(lut_u8.data_ptr()),
                ctypes.c_void_p(bp_scratch.data_ptr()),
                ctypes.c_void_p(v_scratch.data_ptr()),
                ctypes.c_void_p(dot_num_scratch.data_ptr()),
                ctypes.c_void_p(dot_den_scratch.data_ptr()),
                n,
                k,
                ks,
                sb,
                1 if apply_fwht128 else 0,
                1 if refine_row_scale else 0,
                effective_ctas,
                float(lut_rms),
                stream,
            )
        if rc != 0:
            raise RuntimeError(f"bvt_lora_patch_commit_cuda failed rc={rc}")
