# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared, fail-closed standalone Hugging Face BVT (PAIR8K / HYB-E4M3) MoE checkpoint loader.

Auto-detects checkpoints declaring ``quantization_config.quant_method == "bvt"``
with a companion ``bvt_manifest.json`` and loads per-rank Pure-CuTeDSL BVT v3.3 / v4
routed MoE layers directly into ``CoreStorage`` without unpacking or environment-variable
toggles. Supports fail-closed, bit-exact online TP-splitting
(``world_size = S * tp_degree``, ``S >= 1``) for ``tile_layout == "hyb_n32k64"``
across all 10 canonical single-plane and dual-plane Vernier bitrates, as well as
independent W1/W2 ``sign_xor_mode`` and optional separate W2 codebook LUTs.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import gc
import hashlib
import inspect
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

from ignition.preparation.checkpoint_source import BLOCK_BYTES, source_for, tensor_dtype
from ignition.preparation.host_memory import release_page_cache
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor

__all__ = [
    "BvtCheckpointSource",
    "BvtLayerShardEntry",
    "detect_bvt_checkpoint",
    "estimate_bvt_rank_bytes",
    "get_bvt_external_runtime_classes",
    "load_bvt_atom_payload",
    "load_bvt_pair8k_layer",
    "scan_bvt_rate_classes",
    "slice_bvt_n32k64_shard",
]

_SUPPORTED_CODEC_CONTRACTS = frozenset({"bvt_pair_e4m3_v1"})
_SUPPORTED_PAIR8K_FORMATS = frozenset({"bvt_v33_pair8k", "bvt_v4_n32k64"})
_SUPPORTED_PAIR8K_CODEBOOKS = frozenset({"e4m3_pair8k", "hyb_e4m3"})
_REQUIRED_SHARD_TENSORS = (
    "w1_codes",
    "w1_expert_offsets",
    "w1_expert_rates",
    "w1_row_scales",
    "w2_codes",
    "w2_expert_offsets",
    "w2_expert_rates",
    "w2_row_scales",
)
_PERSISTENT_SHARD_DTYPES: dict[str, torch.dtype] = {
    "w1_codes": torch.uint8,
    "w1_expert_offsets": torch.int64,
    "w1_expert_rates": torch.uint8,
    "w1_row_scales": torch.float16,
    "w2_codes": torch.uint8,
    "w2_expert_offsets": torch.int64,
    "w2_expert_rates": torch.uint8,
    "w2_row_scales": torch.float16,
}
_CASTABLE_SCALE_BANKS = frozenset({"w1_row_scales", "w2_row_scales"})
_ALLOWED_LUT_TENSOR_KEYS = frozenset(
    {
        "codebook_lut_u16",
        "pair8k_lut_u16",
        "codebook_lut_u8",
        "pair8k_lut_u8",
    }
)
_ALLOWED_W2_LUT_TENSOR_KEYS = frozenset(
    {
        "w2_codebook_lut_u16",
        "w2_codebook_lut_u8",
    }
)
_SHARDED_TENSOR_KEYS = frozenset({"w1_codes", "w2_codes", "w1_row_scales"})

# All 10 canonical BVT v4 hyb_n32k64 superblock byte sizes (each a multiple of 128 B).
# Reserved rate IDs {2, 4, 11} are intentionally absent and rejected fail-closed.
BVT_N32K64_RATE_IDS: tuple[int, ...] = (0, 1, 3, 5, 6, 7)
BVT_N32K64_RATE_K_STEP: tuple[int, ...] = (3, 4, 5, 6, 7, 8)
BVT_N32K64_RATE_S_BITS: tuple[int, ...] = (11, 11, 11, 10, 9, 8)
_N32K64_RATE_SB_BYTES: dict[int, int] = {
    0: 384,   # R150 (single-plane, k_step=3)
    1: 512,   # R200 (single-plane, k_step=4)
    3: 640,   # R250 (single-plane, k_step=5)
    5: 768,   # R300 (single-plane, k_step=6)
    6: 896,   # R350 (single-plane, k_step=7)
    7: 1024,  # R400 (single-plane, k_step=8)
    12: 1152, # R450_DUAL2 (dual-plane Vernier, delta=2, sfb=125)
    8: 1280,  # R500_DUAL2 (dual-plane Vernier, delta=2, sfb=125)
    9: 1408,  # R550_DUAL2 (dual-plane Vernier, delta=3, sfb=124)
    10: 1536, # R600_DUAL2 (dual-plane Vernier, delta=3, sfb=124)
}
_N32K64_SINGLE_RATE_IDS = frozenset(BVT_N32K64_RATE_IDS)
_N32K64_DUAL2_RATE_IDS = frozenset({8, 9, 10, 12})
_N32K64_DUAL2_DELTA3_RATE_IDS = frozenset({9, 10})
_N32K64_ALL_RATE_IDS = frozenset(_N32K64_RATE_SB_BYTES)
_SUPPORTED_SIGN_XOR_MODES = frozenset(
    {
        "pair_msb",
        "pair_msb_swap",
        "none",
        "hyb_octant",
        "hyb_octant_dual2",
        "hash_msb_d2",
    }
)
_N32K64_SIGN_XOR_MODES = frozenset({"hash_msb_d2", "pair_msb_swap"})

_TOP_LEVEL_META_KEYS = (
    "gated",
    "activation",
    "clamp_scale",
    "apply_h128_in",
    "apply_h128_mid",
    "w2_output_h512_fused",
    "lut",
    "w2_lut",
    "sign_xor_mode",
    "w1_sign_xor_mode",
    "w2_sign_xor_mode",
    "tile_layout",
    "rate_ids",
    "rate_k_step",
    "rate_s_bits",
    "num_experts",
    "hidden_in",
    "intermediate",
)


def _allowed_shard_tensor_keys(meta: dict[str, Any]) -> frozenset[str]:
    allowed = (
        set(_REQUIRED_SHARD_TENSORS)
        | set(_ALLOWED_LUT_TENSOR_KEYS)
        | set(_ALLOWED_W2_LUT_TENSOR_KEYS)
    )
    for lut_key in ("lut", "w2_lut"):
        lut_meta = meta.get(lut_key)
        if isinstance(lut_meta, dict):
            tname = str(lut_meta.get("tensor_name") or "").strip()
            if tname:
                allowed.add(tname)
    return frozenset(allowed)


def _normalize_sign_xor_mode(value: Any, *, label: str) -> str | None:
    if value is None:
        return None
    mode = str(value).strip().lower()
    if not mode:
        return None
    if mode not in _SUPPORTED_SIGN_XOR_MODES:
        raise ValueError(
            f"Unsupported {label}={mode!r}; expected one of {sorted(_SUPPORTED_SIGN_XOR_MODES)}"
        )
    return mode


def _resolve_matrix_sign_xor_modes(
    meta: dict[str, Any],
) -> tuple[str | None, str | None, str | None]:
    """Return validated ``(base_mode, w1_mode, w2_mode)`` from shard metadata."""
    lut_meta = meta.get("lut") if isinstance(meta.get("lut"), dict) else {}
    w2_lut_meta = meta.get("w2_lut") if isinstance(meta.get("w2_lut"), dict) else {}
    base_raw = meta.get("sign_xor_mode")
    if base_raw is None or not str(base_raw).strip():
        base_raw = lut_meta.get("sign_xor_mode")
    base_mode = _normalize_sign_xor_mode(base_raw, label="sign_xor_mode")

    w1_raw = meta.get("w1_sign_xor_mode")
    w1_mode = _normalize_sign_xor_mode(w1_raw, label="w1_sign_xor_mode")
    if w1_mode is None:
        w1_mode = base_mode

    w2_raw = meta.get("w2_sign_xor_mode")
    if w2_raw is None or not str(w2_raw).strip():
        w2_raw = w2_lut_meta.get("sign_xor_mode")
    w2_mode = _normalize_sign_xor_mode(w2_raw, label="w2_sign_xor_mode")
    if w2_mode is None:
        w2_mode = base_mode

    tile_layout = str(meta.get("tile_layout") or "").strip()
    if tile_layout == "hyb_n32k64":
        for label, mode in (
            ("sign_xor_mode", base_mode),
            ("w1_sign_xor_mode", w1_mode),
            ("w2_sign_xor_mode", w2_mode),
        ):
            if mode is not None and mode not in _N32K64_SIGN_XOR_MODES:
                raise ValueError(
                    f"tile_layout='hyb_n32k64' requires {label} in "
                    f"{sorted(_N32K64_SIGN_XOR_MODES)}; got {mode!r}"
                )
    return base_mode, w1_mode, w2_mode


_BVT_W2_LUT_PERSIST_ATTRS: tuple[str, ...] = (
    "w2_codebook_lut_u16",
    "w2_pair8k_lut_u8",
    "w2_lut_u8",
    "w2_lut_u16",
)


def _resolve_effective_sign_xor_modes(
    meta: Mapping[str, Any],
    *,
    default_mode: str | None = "hash_msb_d2",
) -> tuple[str | None, str | None, str | None]:
    """Return effective ``(sign_xor_mode, eff_w1_mode, eff_w2_mode)`` without cross-matrix leakage.

    Any declared ``base_mode`` (``sign_xor_mode`` or ``lut.sign_xor_mode``) is already
    propagated to omitted matrix modes by ``_resolve_matrix_sign_xor_modes``. Remaining
    ``None`` matrix modes default independently to ``default_mode`` so an override on
    only W2 (or only W1) never leaks into the other matrix.
    """
    base_mode, w1_mode, w2_mode = _resolve_matrix_sign_xor_modes(dict(meta))
    eff_w1_mode = w1_mode if w1_mode is not None else default_mode
    eff_w2_mode = w2_mode if w2_mode is not None else default_mode
    sign_xor_mode = base_mode if base_mode is not None else eff_w1_mode
    return sign_xor_mode, eff_w1_mode, eff_w2_mode


def _resolve_lut_key(
    keys: Iterable[str],
    lut_meta: dict[str, Any] | None,
    candidates: tuple[str, ...],
    *,
    require_declared: bool = False,
    label: str = "lut",
) -> str | None:
    key_set = set(keys)
    declared = (
        str(lut_meta.get("tensor_name") or "").strip()
        if isinstance(lut_meta, dict)
        else ""
    )
    if declared:
        if declared in key_set:
            return declared
        if require_declared:
            raise ValueError(
                f"BVT shard metadata declares {label}.tensor_name={declared!r}, "
                f"which is missing from shard tensors"
            )
    for cand in candidates:
        if cand in key_set:
            return cand
    return None


def _validate_lut_tensor(
    tensor: torch.Tensor,
    *,
    lut_meta: dict[str, Any] | None = None,
    label: str = "codebook_lut_u16",
) -> tuple[torch.Tensor, int, int]:
    """Validate LUT shape/dtype, absence of E4M3 NaN/Inf bytes, and optional metadata fields.

    Returns ``(u16_2d_cpu, num_luts, lut_entries)`` where ``u16_2d_cpu`` is contiguous CPU
    ``uint16[num_luts, lut_entries]``.
    """
    raw = tensor.detach().cpu().contiguous()
    if raw.dtype == torch.uint16:
        arr = raw.numpy()
        if arr.ndim == 1:
            num_luts, lut_entries = 1, int(arr.shape[0])
            arr2d = arr.reshape(1, lut_entries)
        elif arr.ndim == 2:
            num_luts, lut_entries = int(arr.shape[0]), int(arr.shape[1])
            arr2d = arr
        else:
            raise ValueError(
                f"{label} must be 1D [lut_entries] or 2D [num_luts, lut_entries] uint16; "
                f"got shape={tuple(raw.shape)}"
            )
    elif raw.dtype == torch.int16:
        arr = raw.view(torch.uint16).numpy()
        if arr.ndim == 1:
            num_luts, lut_entries = 1, int(arr.shape[0])
            arr2d = arr.reshape(1, lut_entries)
        elif arr.ndim == 2:
            num_luts, lut_entries = int(arr.shape[0]), int(arr.shape[1])
            arr2d = arr
        else:
            raise ValueError(
                f"{label} must be 1D or 2D int16/uint16; got shape={tuple(raw.shape)}"
            )
    elif raw.dtype == torch.uint8:
        arr_u8 = raw.numpy()
        if arr_u8.ndim == 1 and int(arr_u8.shape[0]) % 2 == 0:
            num_luts, lut_entries = 1, int(arr_u8.shape[0]) // 2
            arr2d = arr_u8.view(np.uint16).reshape(1, lut_entries)
        elif arr_u8.ndim == 2 and int(arr_u8.shape[1]) % 2 == 0:
            num_luts, lut_entries = int(arr_u8.shape[0]), int(arr_u8.shape[1]) // 2
            arr2d = arr_u8.view(np.uint16).reshape(num_luts, lut_entries)
        else:
            raise ValueError(
                f"{label} uint8 view must have even last dimension; got shape={tuple(raw.shape)}"
            )
    else:
        raise ValueError(
            f"{label} must have dtype uint16 (or uint8/int16 byte view); got dtype={raw.dtype}"
        )

    if num_luts < 1:
        raise ValueError(f"{label} requires num_luts >= 1; got {num_luts}")
    if lut_entries < 16 or lut_entries > 16384 or (lut_entries & (lut_entries - 1)) != 0:
        raise ValueError(
            f"{label} lut_entries must be a power of 2 in [16, 16384]; got {lut_entries}"
        )
    if bool(((arr2d.view(np.uint8) & np.uint8(0x7F)) == np.uint8(0x7F)).any()):
        raise ValueError(
            f"{label} contains forbidden OCP FP8 E4M3 NaN/Inf byte (0x7F or 0xFF)"
        )
    if isinstance(lut_meta, dict):
        if "lut_entries" in lut_meta and int(lut_meta["lut_entries"]) != lut_entries:
            raise ValueError(
                f"{label} metadata lut_entries={lut_meta['lut_entries']} != tensor lut_entries={lut_entries}"
            )
        if "num_luts" in lut_meta and int(lut_meta["num_luts"]) != num_luts:
            raise ValueError(
                f"{label} metadata num_luts={lut_meta['num_luts']} != tensor num_luts={num_luts}"
            )
        expected_sha = str(lut_meta.get("sha256") or "").strip().lower()
        if expected_sha:
            actual_sha = hashlib.sha256(np.ascontiguousarray(arr2d).tobytes()).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"{label} SHA-256 mismatch: metadata={expected_sha}, tensor={actual_sha}"
                )
    u16_t = (
        torch.from_numpy(np.ascontiguousarray(arr2d).view(np.int16).copy()).view(torch.uint16)
    )
    return u16_t, num_luts, lut_entries


def _read_safetensors_tensor_sizes(path: Path) -> dict[str, int] | None:
    """Read exact tensor byte sizes from a safetensors header without touching tensor payloads."""
    try:
        st_size = path.stat().st_size
        if st_size < 8:
            return None
        with path.open("rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            if hdr_len == 0 or 8 + hdr_len > st_size:
                return None
            header = json.loads(fh.read(hdr_len).decode("utf-8"))
        if not isinstance(header, dict):
            return None
        sizes: dict[str, int] = {}
        for name, info in header.items():
            if name == "__metadata__" or not isinstance(info, dict):
                continue
            offsets = info.get("data_offsets")
            if isinstance(offsets, list) and len(offsets) == 2:
                sizes[name] = int(offsets[1]) - int(offsets[0])
        return sizes
    except (OSError, ValueError, struct.error, UnicodeDecodeError):
        return None


@dataclass(frozen=True)
class BvtLayerShardEntry:
    """Validated manifest entry for one ``(layer, rank)`` BVT shard."""

    layer: int
    rank: int
    file: str
    key_mapping: dict[str, str]
    meta: dict[str, Any]


@dataclass(frozen=True)
class BvtCheckpointSource:
    """Validated standalone Hugging Face BVT checkpoint descriptor."""

    root_dir: Path
    codec_contract: str
    format: str
    codebook: str
    tp_degree: int
    layers: tuple[int, ...]
    ranks: tuple[int, ...]
    manifest_sha256: str
    lut_sha256: str
    shards: dict[tuple[int, int], BvtLayerShardEntry]
    manifest_defaults: dict[str, Any] = dataclasses.field(default_factory=dict)

    def resolve_shard_meta(self, entry: BvtLayerShardEntry) -> dict[str, Any]:
        """Merge top-level manifest/config defaults with per-shard overrides."""
        merged = dict(self.manifest_defaults)
        shard_meta = entry.meta
        merged.update(shard_meta)
        for lut_key in ("lut", "w2_lut"):
            top_lut = self.manifest_defaults.get(lut_key)
            shard_lut = shard_meta.get(lut_key)
            if isinstance(top_lut, dict) and isinstance(shard_lut, dict):
                merged[lut_key] = {**top_lut, **shard_lut}
            elif isinstance(top_lut, dict) and lut_key not in shard_meta:
                merged[lut_key] = dict(top_lut)
        return merged

    def split_factor_for(self, world_size: int) -> int:
        """Validate ``world_size`` and return online TP split factor ``S = world_size // tp_degree``.

        Allows exact match (``S == 1``) for all BVT layouts and fail-closed, bit-exact
        online TP splitting (``S > 1``) for ``tile_layout == "hyb_n32k64"`` checkpoints
        whose split local intermediate satisfies Hadamard and superblock alignment.
        """
        ws = int(world_size)
        src_tp = int(self.tp_degree)
        if ws <= 0:
            raise ValueError(
                f"Invalid serving world_size={ws} for BVT checkpoint {self.root_dir}"
            )
        if ws < src_tp:
            raise ValueError(
                f"BVT checkpoint {self.root_dir} is pre-sharded for tp_degree={src_tp}, "
                f"which cannot be merged to smaller world_size={ws} "
                "(merging distinct w2_row_scales across source shards is unsupported)"
            )
        if ws % src_tp != 0:
            raise ValueError(
                f"BVT checkpoint {self.root_dir} has tp_degree={src_tp}, "
                f"which does not evenly divide requested world_size={ws}"
            )
        split_factor = ws // src_tp
        if split_factor == 1:
            return 1

        for entry in self.shards.values():
            meta = self.resolve_shard_meta(entry)
            tile_layout = str(meta.get("tile_layout") or "").strip()
            if tile_layout != "hyb_n32k64":
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}, split_factor={split_factor}) for "
                    f"BVT checkpoint {self.root_dir} requires tile_layout='hyb_n32k64'; "
                    f"shard (layer={entry.layer}, rank={entry.rank}) has tile_layout={tile_layout!r}"
                )
            if bool(meta.get("w2_output_h512_fused", False)):
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}) is unsupported when "
                    f"w2_output_h512_fused=True (layer={entry.layer}, rank={entry.rank})"
                )
            src_inter_raw = meta.get("intermediate")
            if src_inter_raw is None or int(src_inter_raw) <= 0:
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}) requires explicit positive "
                    f"'intermediate' metadata in shard (layer={entry.layer}, rank={entry.rank})"
                )
            src_inter = int(src_inter_raw)
            if src_inter % split_factor != 0:
                raise ValueError(
                    f"Cannot split BVT shard (layer={entry.layer}, rank={entry.rank}) "
                    f"intermediate={src_inter} by split_factor={split_factor} "
                    f"(world_size={ws}, tp_degree={src_tp})"
                )
            sub_inter = src_inter // split_factor
            apply_h128_mid = bool(meta.get("apply_h128_mid", True))
            req_align = 128 if apply_h128_mid else 64
            if sub_inter < 128 or sub_inter > 4096 or (sub_inter % req_align) != 0:
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}) yields local intermediate={sub_inter} "
                    f"for shard (layer={entry.layer}, rank={entry.rank}), violating alignment "
                    f"(requires 128 <= I_sub <= 4096 and I_sub % {req_align} == 0 for "
                    f"apply_h128_mid={apply_h128_mid})"
                )
            hidden_raw = meta.get("hidden_in")
            if hidden_raw is not None and (int(hidden_raw) <= 0 or int(hidden_raw) % 64 != 0):
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}) requires hidden_in % 64 == 0; "
                    f"got hidden_in={hidden_raw!r} in shard (layer={entry.layer}, rank={entry.rank})"
                )
            allowed_keys = _allowed_shard_tensor_keys(meta)
            extra_keys = sorted(set(entry.key_mapping.keys()) - allowed_keys)
            if extra_keys:
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}) rejected unexpected tensor keys "
                    f"{extra_keys} in shard (layer={entry.layer}, rank={entry.rank})"
                )
        return split_factor

    def require_tp_degree(self, world_size: int) -> None:
        """Fail closed when serving ``world_size`` is incompatible with this checkpoint."""
        self.split_factor_for(world_size)

    def compatible_world_sizes(self, candidates: Iterable[int]) -> tuple[int, ...]:
        """Return candidate world sizes accepted by ``split_factor_for``."""
        valid: list[int] = []
        for ws in candidates:
            try:
                self.split_factor_for(int(ws))
            except ValueError:
                continue
            valid.append(int(ws))
        return tuple(valid)

    def resolve_source_shard(
        self, layer: int, tp_rank: int, world_size: int
    ) -> tuple[BvtLayerShardEntry, int, int]:
        """Map serving ``(layer, tp_rank, world_size)`` to ``(source_entry, split_factor, sub_idx)``."""
        ws = int(world_size)
        rk = int(tp_rank)
        split_factor = self.split_factor_for(ws)
        if not (0 <= rk < ws):
            raise ValueError(
                f"Serving tp_rank={rk} out of range for world_size={ws} "
                f"on BVT checkpoint {self.root_dir}"
            )
        src_rank = rk // split_factor
        sub_idx = rk % split_factor
        return self.require_shard(layer, src_rank), split_factor, sub_idx

    def require_supported_world_size(
        self,
        world_size: int,
        *,
        allow_multi_atom: bool = False,
    ) -> int:
        """Validate ``world_size`` and return ``atoms_per_expert`` (1 resident, or tp_degree//world_size offload)."""
        ws = int(world_size)
        if not allow_multi_atom:
            self.require_tp_degree(ws)
            return 1
        if ws <= 0 or (int(self.tp_degree) % ws) != 0:
            raise ValueError(
                f"BVT checkpoint {self.root_dir} is pre-sharded for tp_degree={self.tp_degree}, "
                f"which cannot be grouped into world_size={ws} multi-atom offload shards "
                f"(world_size must divide tp_degree={self.tp_degree})"
            )
        return int(self.tp_degree) // ws

    def require_shard(self, layer: int, rank: int, *, verify_file: bool = True) -> BvtLayerShardEntry:
        """Return validated shard entry or raise ``FileNotFoundError`` (zero silent fallback)."""
        key = (int(layer), int(rank))
        entry = self.shards.get(key)
        if entry is None:
            raise FileNotFoundError(
                f"BVT checkpoint {self.root_dir} declares quant_method=bvt but is missing "
                f"routed MoE shard for layer={key[0]}, rank={key[1]} in bvt_manifest.json"
            )
        if verify_file:
            shard_path = self.root_dir / entry.file
            remote = source_for(self.root_dir)
            if remote is not None:
                rel = remote.name(shard_path)
                if rel not in remote.files or rel not in remote.headers:
                    raise FileNotFoundError(
                        f"BVT checkpoint {self.root_dir} is missing safetensors file {shard_path} "
                        f"for layer={key[0]}, rank={key[1]}"
                    )
            elif not shard_path.is_file():
                raise FileNotFoundError(
                    f"BVT checkpoint {self.root_dir} is missing safetensors file {shard_path} "
                    f"for layer={key[0]}, rank={key[1]}"
                )
        return entry


def _checkpoint_file(root: Path, declared: object, *, label: str) -> Path:
    """Join a file name declared by the checkpoint to ``root``, rejecting names that leave it.

    The check is on the declared name. Resolving symlinks would reject a normal
    Hugging Face cache, whose snapshot files link to ``../../blobs``.
    """
    name = Path(str(declared))
    if name.is_absolute() or ".." in name.parts or not name.parts:
        raise ValueError(
            f"BVT {label} path {str(declared)!r} must stay inside the checkpoint directory {root}"
        )
    return root / name


def _parse_positive_tp_degree(val: object, *, source_label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Invalid tp_degree={val!r} in {source_label}")
    return int(val)


def _is_pair8k_manifest(codec_contract: str, fmt: str, codebook: str) -> bool:
    if codec_contract:
        return codec_contract in _SUPPORTED_CODEC_CONTRACTS
    return fmt in _SUPPORTED_PAIR8K_FORMATS or codebook in _SUPPORTED_PAIR8K_CODEBOOKS


def detect_bvt_checkpoint(
    checkpoint_dir: Path | str,
    *,
    expected_layers: Iterable[int] | None = None,
    expected_ranks: Iterable[int] | None = None,
    world_size: int | None = None,
    verify_files: bool = True,
    allow_multi_atom: bool = False,
) -> BvtCheckpointSource | None:
    """Auto-detect and fail-closed validate a standalone HF BVT checkpoint.

    Returns ``None`` only when ``config.json`` does not declare ``quant_method == "bvt"``.
    Once ``quant_method == "bvt"`` is declared, any missing manifest, missing shard file
    (when ``verify_files=True``), unsupported format or sign-XOR mode, or incompatible
    ``world_size`` raises immediately.
    """
    root = Path(checkpoint_dir)
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        return None
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qcfg = raw_cfg.get("quantization_config")
    if not isinstance(qcfg, dict) or qcfg.get("quant_method") != "bvt":
        return None

    manifest_name = str(qcfg.get("bvt_manifest") or "bvt_manifest.json")
    manifest_path = _checkpoint_file(root, manifest_name, label="manifest")
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint {root} declares quantization_config.quant_method=bvt "
            f"but is missing {manifest_path}"
        )

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    m_contract = str(manifest.get("codec_contract") or "").strip()
    q_contract = str(qcfg.get("codec_contract") or "").strip()
    fmt = str(manifest.get("format") or qcfg.get("format") or "")
    codebook = str(manifest.get("codebook") or qcfg.get("codebook") or "")
    for declared_contract in (m_contract, q_contract):
        if declared_contract and declared_contract not in _SUPPORTED_CODEC_CONTRACTS:
            raise ValueError(
                f"Unsupported BVT checkpoint codec_contract={declared_contract!r}, format={fmt!r}, "
                f"codebook={codebook!r} in {manifest_path}; expected codec_contract in "
                f"{sorted(_SUPPORTED_CODEC_CONTRACTS)} or format in {sorted(_SUPPORTED_PAIR8K_FORMATS)}"
            )
    if m_contract and q_contract and m_contract != q_contract:
        raise ValueError(
            f"Conflicting codec_contract: {manifest_path} declares {m_contract!r}, "
            f"but {cfg_path} declares {q_contract!r}"
        )
    codec_contract = m_contract or q_contract
    if not _is_pair8k_manifest(codec_contract, fmt, codebook):
        raise ValueError(
            f"Unsupported BVT checkpoint codec_contract={codec_contract!r}, format={fmt!r}, "
            f"codebook={codebook!r} in {manifest_path}; expected codec_contract in "
            f"{sorted(_SUPPORTED_CODEC_CONTRACTS)} or format in {sorted(_SUPPORTED_PAIR8K_FORMATS)}"
        )
    resolved_contract = codec_contract or "bvt_pair_e4m3_v1"

    raw_m_tp = manifest.get("tp_degree")
    raw_q_tp = qcfg.get("tp_degree")
    m_tp = (
        _parse_positive_tp_degree(raw_m_tp, source_label=str(manifest_path))
        if raw_m_tp is not None
        else None
    )
    q_tp = (
        _parse_positive_tp_degree(raw_q_tp, source_label=str(cfg_path))
        if raw_q_tp is not None
        else None
    )
    if m_tp is not None and q_tp is not None and m_tp != q_tp:
        raise ValueError(
            f"Conflicting tp_degree: {manifest_path} declares {m_tp}, "
            f"but {cfg_path} declares {q_tp}"
        )
    tp_degree = m_tp if m_tp is not None else q_tp
    if tp_degree is None:
        raise ValueError(f"Missing tp_degree in {manifest_path}")

    raw_shards = manifest.get("shards")
    if not isinstance(raw_shards, list) or not raw_shards:
        raise FileNotFoundError(f"No shard entries found in {manifest_path}")

    shards: dict[tuple[int, int], BvtLayerShardEntry] = {}
    layers_set: set[int] = set()
    ranks_set: set[int] = set()
    for item in raw_shards:
        li = int(item["layer"])
        rk = int(item["rank"])
        key = (li, rk)
        if key in shards:
            raise ValueError(
                f"Duplicate shard entry for layer={li}, rank={rk} in {manifest_path}"
            )
        km = dict(item.get("key_mapping") or {})
        missing_keys = [k for k in _REQUIRED_SHARD_TENSORS if k not in km]
        if missing_keys:
            raise ValueError(
                f"Shard (layer={li}, rank={rk}) in {manifest_path} is missing required "
                f"key_mapping entries: {missing_keys}"
            )
        _checkpoint_file(root, item["file"], label=f"shard (layer={li}, rank={rk})")
        entry = BvtLayerShardEntry(
            layer=li,
            rank=rk,
            file=str(item["file"]),
            key_mapping=km,
            meta=dict(item.get("meta") or {}),
        )
        shards[key] = entry
        layers_set.add(li)
        ranks_set.add(rk)

    layers = tuple(sorted(layers_set))
    ranks = tuple(sorted(ranks_set))
    if ranks != tuple(range(tp_degree)):
        raise ValueError(
            f"Incomplete rank set {ranks} for tp_degree={tp_degree} in {manifest_path}"
        )

    manifest_lut = manifest.get("lut") if isinstance(manifest.get("lut"), dict) else {}
    qcfg_lut = qcfg.get("lut") if isinstance(qcfg.get("lut"), dict) else {}
    manifest_w2_lut = (
        manifest.get("w2_lut") if isinstance(manifest.get("w2_lut"), dict) else {}
    )
    qcfg_w2_lut = qcfg.get("w2_lut") if isinstance(qcfg.get("w2_lut"), dict) else {}
    manifest_defaults: dict[str, Any] = {}
    for key in _TOP_LEVEL_META_KEYS:
        if key == "lut":
            merged_lut = {**qcfg_lut, **manifest_lut}
            if merged_lut:
                manifest_defaults["lut"] = merged_lut
        elif key == "w2_lut":
            merged_w2_lut = {**qcfg_w2_lut, **manifest_w2_lut}
            if merged_w2_lut:
                manifest_defaults["w2_lut"] = merged_w2_lut
        elif key in manifest and manifest[key] is not None:
            manifest_defaults[key] = manifest[key]
        elif key in qcfg and qcfg[key] is not None:
            manifest_defaults[key] = qcfg[key]
    lut_sha256 = str(
        manifest_lut.get("sha256")
        or qcfg_lut.get("sha256")
        or manifest.get("codebook_lut_sha256")
        or qcfg.get("codebook_lut_sha256")
        or manifest.get("pair8k_lut_sha256")
        or qcfg.get("pair8k_lut_sha256")
        or ""
    )
    source = BvtCheckpointSource(
        root_dir=root,
        codec_contract=resolved_contract,
        format=fmt,
        codebook=codebook,
        tp_degree=tp_degree,
        layers=layers,
        ranks=ranks,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        lut_sha256=lut_sha256,
        shards=shards,
        manifest_defaults=manifest_defaults,
    )

    for entry in source.shards.values():
        resolved_meta = source.resolve_shard_meta(entry)
        _resolve_matrix_sign_xor_modes(resolved_meta)
        w2_lut_meta = resolved_meta.get("w2_lut")
        if isinstance(w2_lut_meta, dict):
            _resolve_lut_key(
                entry.key_mapping.keys(),
                w2_lut_meta,
                ("w2_codebook_lut_u16", "w2_codebook_lut_u8"),
                require_declared=True,
                label="w2_lut",
            )

    if world_size is not None:
        source.require_supported_world_size(world_size, allow_multi_atom=allow_multi_atom)

    check_layers = (
        tuple(int(li) for li in expected_layers)
        if expected_layers is not None
        else layers
    )
    if expected_ranks is not None:
        check_ranks = tuple(int(rk) for rk in expected_ranks)
        split_factor = (
            source.split_factor_for(world_size)
            if (
                world_size is not None
                and not (allow_multi_atom and int(world_size) < int(source.tp_degree))
            )
            else 1
        )
        if split_factor > 1:
            assert world_size is not None
            ws = int(world_size)
            invalid_ranks = [rk for rk in check_ranks if not (0 <= rk < ws)]
            if invalid_ranks:
                raise ValueError(
                    f"Requested expected_ranks={check_ranks} contains ranks {invalid_ranks} "
                    f"outside world_size={ws} (manifest ranks {ranks}) in {manifest_path}"
                )
            check_ranks_set = {rk // split_factor for rk in check_ranks}
        else:
            invalid_ranks = [rk for rk in check_ranks if rk not in ranks_set]
            if invalid_ranks:
                raise ValueError(
                    f"Requested expected_ranks={check_ranks} contains ranks {invalid_ranks} "
                    f"outside manifest ranks {ranks} in {manifest_path}"
                )
            check_ranks_set = set(check_ranks)
    else:
        check_ranks_set = set(ranks)
    for li in check_layers:
        for rk in ranks:
            source.require_shard(
                li, rk, verify_file=(verify_files and rk in check_ranks_set)
            )
    return source


def _has_separate_w2_lut(entry: BvtLayerShardEntry, meta: dict[str, Any]) -> bool:
    if isinstance(meta.get("w2_lut"), dict) and meta["w2_lut"]:
        return True
    return any(k in entry.key_mapping for k in _ALLOWED_W2_LUT_TENSOR_KEYS)


def _lut_bytes_from_meta(
    entry: BvtLayerShardEntry,
    meta: dict[str, Any],
    ledger: dict[str, Any] | None = None,
) -> int:
    lut_cfg = meta.get("lut") if isinstance(meta.get("lut"), dict) else {}
    w1_lut_bytes = int(lut_cfg.get("lut_entries", 4096)) * 2 * int(lut_cfg.get("num_luts", 1))
    has_w2_lut = _has_separate_w2_lut(entry, meta)
    w2_lut_cfg = meta.get("w2_lut") if isinstance(meta.get("w2_lut"), dict) else {}
    w2_lut_bytes = (
        int(w2_lut_cfg.get("lut_entries", 4096)) * 2 * int(w2_lut_cfg.get("num_luts", 1))
        if has_w2_lut
        else 0
    )
    if isinstance(ledger, dict) and "lut_bytes" in ledger:
        if "w2_lut_bytes" in ledger:
            return int(ledger["lut_bytes"]) + int(ledger["w2_lut_bytes"])
        if has_w2_lut:
            return max(int(ledger["lut_bytes"]), w1_lut_bytes + w2_lut_bytes)
        return int(ledger["lut_bytes"])
    return w1_lut_bytes + w2_lut_bytes


def estimate_bvt_rank_bytes(
    source: BvtCheckpointSource,
    *,
    rank: int = 0,
    world_size: int | None = None,
    verify_files: bool = True,
) -> int:
    """Return exact total resident byte size of all BVT routed expert tensors on one TP rank.

    When ``world_size`` exceeds ``source.tp_degree`` (online TP splitting by
    ``S = world_size // tp_degree``), sharded tensors (``w1_codes``, ``w2_codes``,
    ``w1_row_scales``) scale by ``1 / S`` while replicated tensors (``w2_row_scales``,
    per-expert offsets and rates, and W1/W2 codebook LUTs) remain un-divided.
    """
    ws = int(source.tp_degree) if world_size is None else int(world_size)
    split_factor = source.split_factor_for(ws)
    rk = int(rank)
    if not (0 <= rk < ws):
        raise ValueError(
            f"rank={rk} out of range for world_size={ws} on BVT checkpoint {source.root_dir}"
        )
    src_rk = rk // split_factor
    total = 0
    seen_files: set[str] = set()
    remote = source_for(source.root_dir)
    for li in source.layers:
        entry = source.require_shard(li, src_rk, verify_file=verify_files)
        meta = source.resolve_shard_meta(entry)
        ledger = meta.get("byte_ledger")
        if split_factor == 1:
            if isinstance(ledger, dict) and ledger.get("total_resident_bytes"):
                lut_bytes = _lut_bytes_from_meta(entry, meta, ledger)
                total += int(ledger["total_resident_bytes"]) + lut_bytes
            else:
                shard_path = source.root_dir / entry.file
                if remote is not None:
                    if entry.file in seen_files:
                        continue
                    seen_files.add(entry.file)
                    rel = remote.name(shard_path)
                    if verify_files or rel in remote.files:
                        total += int(remote.files[rel]["bytes"])
                elif verify_files or shard_path.is_file():
                    sf_sizes = _read_safetensors_tensor_sizes(shard_path)
                    if sf_sizes is not None and all(
                        hf_k in sf_sizes for hf_k in entry.key_mapping.values()
                    ):
                        total += sum(sf_sizes[hf_k] for hf_k in entry.key_mapping.values())
                    else:
                        if entry.file in seen_files:
                            continue
                        seen_files.add(entry.file)
                        total += shard_path.stat().st_size
            continue

        if isinstance(ledger, dict) and ledger.get("total_resident_bytes"):
            lut_bytes = _lut_bytes_from_meta(entry, meta, ledger)
            total_res = int(ledger["total_resident_bytes"])
            if "w2_row_scales_bytes" in ledger or "metadata_bytes" in ledger:
                replicated = int(ledger.get("w2_row_scales_bytes", 0)) + int(
                    ledger.get("metadata_bytes", 0)
                )
            elif meta.get("num_experts") is not None and meta.get("hidden_in") is not None:
                est_rep = int(meta["num_experts"]) * (int(meta["hidden_in"]) * 2 + 18)
                replicated = est_rep if est_rep <= total_res else 0
            else:
                replicated = 0
            sharded = max(0, total_res - replicated)
            total += (sharded + split_factor - 1) // split_factor + replicated + lut_bytes
            continue

        shard_path = source.root_dir / entry.file
        sf_sizes = _read_safetensors_tensor_sizes(shard_path)
        if sf_sizes is not None and all(hf_k in sf_sizes for hf_k in entry.key_mapping.values()):
            layer_bytes = 0
            for raw_k, hf_k in entry.key_mapping.items():
                nbytes = sf_sizes[hf_k]
                if raw_k in _SHARDED_TENSOR_KEYS:
                    layer_bytes += (nbytes + split_factor - 1) // split_factor
                else:
                    layer_bytes += nbytes
            total += layer_bytes
        else:
            if entry.file in seen_files:
                continue
            seen_files.add(entry.file)
            st_size: int | None = None
            if remote is not None:
                rel = remote.name(shard_path)
                if verify_files or rel in remote.files:
                    st_size = int(remote.files[rel]["bytes"])
            elif verify_files or shard_path.is_file():
                st_size = shard_path.stat().st_size
            if st_size is not None:
                lut_bytes = _lut_bytes_from_meta(entry, meta)
                if meta.get("num_experts") is not None and meta.get("hidden_in") is not None:
                    est_rep = int(meta["num_experts"]) * (int(meta["hidden_in"]) * 2 + 18) + lut_bytes
                    if est_rep <= st_size:
                        total += (st_size - est_rep + split_factor - 1) // split_factor + est_rep
                    else:
                        total += (st_size + split_factor - 1) // split_factor
                else:
                    total += (st_size + split_factor - 1) // split_factor
    return total


_BVT_WEIGHT_ONLY_KEYS = frozenset({
    "w1_codes",
    "w1_expert_offsets",
    "w2_codes",
    "w2_expert_offsets",
})


def scan_bvt_rate_classes(
    source: BvtCheckpointSource,
    *,
    verify_ranks: bool = True,
) -> tuple[tuple[int, int], ...]:
    """Scan tiny per-expert rate tables across all layers to obtain the global sorted ``(r1, r2)`` classes."""
    pairs: set[tuple[int, int]] = set()
    ref_rank = int(source.ranks[0])
    other_ranks = tuple(int(r) for r in source.ranks[1:]) if verify_ranks else ()
    is_remote_shard = source_for(source.root_dir) is not None
    for layer in source.layers:
        ref_entry = source.require_shard(layer, ref_rank)
        ref_path = source.root_dir / ref_entry.file
        ref_loaded = {
            raw_k: t.to(torch.uint8).contiguous()
            for raw_k, _, t in _iter_shard_tensors(
                source.root_dir,
                ref_path,
                {
                    "w1_expert_rates": ref_entry.key_mapping["w1_expert_rates"],
                    "w2_expert_rates": ref_entry.key_mapping["w2_expert_rates"],
                },
            )
        }
        w1_r, w2_r = ref_loaded["w1_expert_rates"], ref_loaded["w2_expert_rates"]
        if not is_remote_shard:
            release_page_cache((ref_path,))
        for r1, r2 in zip(w1_r.tolist(), w2_r.tolist(), strict=True):
            pairs.add((int(r1), int(r2)))
        for rk in other_ranks:
            other_entry = source.require_shard(layer, rk)
            other_path = source.root_dir / other_entry.file
            other_loaded = {
                raw_k: t.to(torch.uint8).contiguous()
                for raw_k, _, t in _iter_shard_tensors(
                    source.root_dir,
                    other_path,
                    {
                        "w1_expert_rates": other_entry.key_mapping["w1_expert_rates"],
                        "w2_expert_rates": other_entry.key_mapping["w2_expert_rates"],
                    },
                )
            }
            ow1_r, ow2_r = other_loaded["w1_expert_rates"], other_loaded["w2_expert_rates"]
            if not is_remote_shard:
                release_page_cache((other_path,))
            if not (torch.equal(w1_r, ow1_r) and torch.equal(w2_r, ow2_r)):
                raise ValueError(
                    f"BVT checkpoint {source.root_dir} layer {layer} rank {rk} expert rates differ from rank {ref_rank}"
                )
    if not pairs:
        raise ValueError(f"BVT checkpoint {source.root_dir} contains no routed expert rate entries")
    return tuple(sorted(pairs))


def get_bvt_external_runtime_classes() -> tuple[type[Any], type[Any], Any]:
    """Return ``(BvtNativeTPMoE, BvtMultiAtomTPMoE, prepare_bvt_external_experts)``."""
    from b12x.moe._shared.p8.bvt.runtime import BvtNativeTPMoE
    from b12x.moe.fused_moe.trellismx_p8 import (
        BvtMultiAtomTPMoE,
        prepare_bvt_external_experts,
    )

    return BvtNativeTPMoE, BvtMultiAtomTPMoE, prepare_bvt_external_experts


def load_bvt_atom_payload(
    source: BvtCheckpointSource,
    layer: int,
    atom_rank: int,
    load_weights: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load one ``(layer, atom_rank)`` BVT shard on CPU for canonical ``LCM`` atom packing.

    When ``load_weights=False``, skips the multi-GB ``w1_codes``/``w2_codes`` and offset banks
    and reads only the resident scales, rates, and codebook LUT.
    """
    entry = source.require_shard(layer, atom_rank)
    shard_path = source.root_dir / entry.file
    is_remote_shard = source_for(source.root_dir) is not None
    selected = {
        raw_k: hf_k
        for raw_k, hf_k in entry.key_mapping.items()
        if load_weights or raw_k not in _BVT_WEIGHT_ONLY_KEYS
    }
    tensors: dict[str, torch.Tensor] = {
        raw_k: t for raw_k, _, t in _iter_shard_tensors(source.root_dir, shard_path, selected)
    }
    if not is_remote_shard:
        release_page_cache((shard_path,))
    meta = source.resolve_shard_meta(entry)
    meta["codec_contract"] = source.codec_contract
    meta["format"] = source.format
    meta["codebook"] = source.codebook
    meta["tp_degree"] = int(source.tp_degree)
    return tensors, meta


def _persist_bvt_prepared_fields(
    prepared,
    *,
    staged_persistent_ids: set[int],
    staged_persistent_storage_ptrs: set[int] | frozenset[int] = frozenset(),
) -> object:
    """Persist any remaining CUDA tensors on ``prepared`` by identity/storage without scale aliasing."""
    persisted: dict[int, torch.Tensor] = {}
    kept_originals: list[torch.Tensor] = []

    def _persist_tensor(t: torch.Tensor) -> torch.Tensor:
        tid = id(t)
        if tid in staged_persistent_ids:
            return t
        if (
            staged_persistent_storage_ptrs
            and t.numel() > 0
            and int(t.untyped_storage().data_ptr()) in staged_persistent_storage_ptrs
        ):
            return t
        cached = persisted.get(tid)
        if cached is not None:
            return cached
        kept_originals.append(t)
        pt = persistent_copy(t)
        record_numeric_tensor(pt)
        persisted[tid] = pt
        return pt

    impl = prepared._impl
    rep = getattr(impl, "representation", None)
    rep_updated = rep
    if rep is not None:
        val = getattr(rep, "value", None)
        if val is not None and dataclasses.is_dataclass(val):
            val_updates: dict[str, Any] = {}
            for f in dataclasses.fields(val):
                field_val = getattr(val, f.name)
                if isinstance(field_val, torch.Tensor) and field_val.is_cuda:
                    new_val = _persist_tensor(field_val)
                    if new_val is not field_val:
                        val_updates[f.name] = new_val
                elif f.name == "boundary" and dataclasses.is_dataclass(field_val):
                    b_updates = {}
                    for bf in dataclasses.fields(field_val):
                        b_val = getattr(field_val, bf.name)
                        if isinstance(b_val, torch.Tensor) and b_val.is_cuda:
                            new_b = _persist_tensor(b_val)
                            if new_b is not b_val:
                                b_updates[bf.name] = new_b
                    if b_updates:
                        val_updates[f.name] = dataclasses.replace(field_val, **b_updates)
            if val_updates:
                rep_updated = dataclasses.replace(
                    rep, value=dataclasses.replace(val, **val_updates)
                )

    impl_updates: dict[str, Any] = {}
    if dataclasses.is_dataclass(impl):
        for f in dataclasses.fields(impl):
            if f.name == "representation":
                continue
            field_val = getattr(impl, f.name)
            if isinstance(field_val, torch.Tensor) and field_val.is_cuda:
                new_val = _persist_tensor(field_val)
                if new_val is not field_val:
                    impl_updates[f.name] = new_val
    if rep_updated is not rep:
        impl_updates["representation"] = rep_updated
    if impl_updates:
        prepared = dataclasses.replace(
            prepared, _impl=dataclasses.replace(impl, **impl_updates)
        )
    return prepared


def _validate_n32k64_split_geometry(
    *,
    split_factor: int,
    sub_idx: int,
    num_experts: int,
    hidden_size: int,
    src_intermediate: int,
    apply_h128_mid: bool,
) -> int:
    sf = int(split_factor)
    si = int(sub_idx)
    if sf < 1:
        raise ValueError(f"split_factor must be >= 1, got {sf}")
    if not (0 <= si < sf):
        raise ValueError(f"sub_idx={si} out of range for split_factor={sf}")
    if int(num_experts) <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    if int(hidden_size) <= 0 or int(hidden_size) % 64 != 0:
        raise ValueError(f"hyb_n32k64 TP-split requires hidden_size % 64 == 0, got {hidden_size}")
    if int(src_intermediate) <= 0 or int(src_intermediate) % sf != 0:
        raise ValueError(
            f"src_intermediate={src_intermediate} is not divisible by split_factor={sf}"
        )
    local_inter = int(src_intermediate) // sf
    if sf > 1:
        req_align = 128 if apply_h128_mid else 64
        if local_inter < 128 or local_inter > 4096 or (local_inter % req_align) != 0:
            raise ValueError(
                f"hyb_n32k64 TP-split yields local_intermediate={local_inter}, violating "
                f"128 <= I_sub <= 4096 and I_sub % {req_align} == 0 (apply_h128_mid={apply_h128_mid})"
            )
    return local_inter


def _validate_expert_rates_and_offsets(
    offsets: torch.Tensor,
    rates: torch.Tensor,
    *,
    num_experts: int,
    sign_xor_mode: str,
    lut_entries: int | None = None,
    label: str,
) -> tuple[list[int], list[int]]:
    if offsets.ndim != 1 or int(offsets.shape[0]) != int(num_experts):
        raise ValueError(
            f"{label}_expert_offsets shape {tuple(offsets.shape)} != ({num_experts},)"
        )
    if rates.ndim != 1 or int(rates.shape[0]) != int(num_experts):
        raise ValueError(
            f"{label}_expert_rates shape {tuple(rates.shape)} != ({num_experts},)"
        )
    if offsets.is_floating_point() or offsets.dtype == torch.bool:
        raise ValueError(f"{label}_expert_offsets must be an integer tensor, got {offsets.dtype}")
    if rates.is_floating_point() or rates.dtype == torch.bool:
        raise ValueError(f"{label}_expert_rates must be an integer tensor, got {rates.dtype}")
    off_list = [int(x) for x in offsets.detach().cpu().to(torch.int64).tolist()]
    rate_list = [int(x) for x in rates.detach().cpu().to(torch.int64).tolist()]
    for e, rid in enumerate(rate_list):
        if rid not in _N32K64_RATE_SB_BYTES:
            raise ValueError(
                f"Unsupported hyb_n32k64 rate_id={rid} for {label} expert {e}; "
                f"expected one of {sorted(_N32K64_RATE_SB_BYTES)}"
            )
        if rid in _N32K64_DUAL2_RATE_IDS:
            if sign_xor_mode != "pair_msb_swap":
                raise ValueError(
                    f"Dual-plane Vernier rate_id={rid} for {label} expert {e} requires "
                    f"{label}_sign_xor_mode='pair_msb_swap'; got {sign_xor_mode!r}"
                )
            if lut_entries is not None and int(lut_entries) < 4096:
                raise ValueError(
                    f"Dual-plane Vernier rate_id={rid} for {label} expert {e} requires "
                    f"at least 4096 LUT entries (Plane 1 + Plane 2); got {lut_entries}"
                )
    return off_list, rate_list


def _slice_n32k64_w1_codes(
    w1_codes_full: torch.Tensor,
    w1_offsets_list: list[int],
    w1_rates_list: list[int],
    *,
    num_experts: int,
    hidden_size: int,
    src_intermediate: int,
    local_intermediate: int,
    sub_idx: int,
    gated: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if w1_codes_full.ndim != 1 or w1_codes_full.dtype != torch.uint8:
        raise ValueError(
            f"w1_codes must be 1D uint8, got shape={tuple(w1_codes_full.shape)} dtype={w1_codes_full.dtype}"
        )
    if not w1_codes_full.is_contiguous():
        w1_codes_full = w1_codes_full.contiguous()
    total_src_bytes = int(w1_codes_full.numel())
    n_n32_src = int(src_intermediate) // 32
    n_n32_sub = int(local_intermediate) // 32
    n_k64_w1 = (int(hidden_size) + 63) // 64
    planes = 2 if gated else 1

    dst_offsets: list[int] = []
    spans: list[tuple[int, int, int, int]] = []  # (s_off, row_bytes, dst_off, half_bytes)
    cur_dst = 0
    prev_end = 0
    for e in range(int(num_experts)):
        s_off = w1_offsets_list[e]
        sb_bytes = _N32K64_RATE_SB_BYTES[w1_rates_list[e]]
        row_bytes = n_k64_w1 * sb_bytes
        src_exp_bytes = planes * n_n32_src * row_bytes
        half_dst_bytes = n_n32_sub * row_bytes
        dst_exp_bytes = planes * half_dst_bytes
        if s_off < prev_end or s_off + src_exp_bytes > total_src_bytes:
            raise ValueError(
                f"Invalid w1_expert_offsets[{e}]={s_off} (src_exp_bytes={src_exp_bytes}, "
                f"prev_end={prev_end}, total_src_bytes={total_src_bytes})"
            )
        prev_end = s_off + src_exp_bytes
        dst_offsets.append(cur_dst)
        spans.append((s_off, row_bytes, cur_dst, half_dst_bytes))
        cur_dst += dst_exp_bytes

    w1_dst = torch.empty((cur_dst,), dtype=torch.uint8)
    gate_tile_off = int(sub_idx) * n_n32_sub
    up_tile_off = n_n32_src + gate_tile_off
    for s_off, row_bytes, d_off, half_dst_bytes in spans:
        g0 = s_off + gate_tile_off * row_bytes
        w1_dst[d_off : d_off + half_dst_bytes].copy_(w1_codes_full[g0 : g0 + half_dst_bytes])
        if gated:
            u0 = s_off + up_tile_off * row_bytes
            w1_dst[d_off + half_dst_bytes : d_off + 2 * half_dst_bytes].copy_(
                w1_codes_full[u0 : u0 + half_dst_bytes]
            )
    return w1_dst, torch.tensor(dst_offsets, dtype=torch.int64)


def _slice_n32k64_w1_row_scales(
    w1_rs_full: torch.Tensor,
    *,
    num_experts: int,
    src_intermediate: int,
    local_intermediate: int,
    sub_idx: int,
    gated: bool,
) -> torch.Tensor:
    planes = 2 if gated else 1
    expected_shape = (int(num_experts), planes * int(src_intermediate))
    if tuple(w1_rs_full.shape) != expected_shape:
        raise ValueError(
            f"w1_row_scales shape {tuple(w1_rs_full.shape)} != expected {expected_shape}"
        )
    s0 = int(sub_idx) * int(local_intermediate)
    s1 = s0 + int(local_intermediate)
    if gated:
        return torch.cat(
            [
                w1_rs_full[:, s0:s1],
                w1_rs_full[:, int(src_intermediate) + s0 : int(src_intermediate) + s1],
            ],
            dim=1,
        ).contiguous()
    return w1_rs_full[:, s0:s1].contiguous()


def _slice_n32k64_w2_codes(
    w2_codes_full: torch.Tensor,
    w2_offsets_list: list[int],
    w2_rates_list: list[int],
    *,
    num_experts: int,
    hidden_size: int,
    src_intermediate: int,
    local_intermediate: int,
    sub_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if w2_codes_full.ndim != 1 or w2_codes_full.dtype != torch.uint8:
        raise ValueError(
            f"w2_codes must be 1D uint8, got shape={tuple(w2_codes_full.shape)} dtype={w2_codes_full.dtype}"
        )
    if not w2_codes_full.is_contiguous():
        w2_codes_full = w2_codes_full.contiguous()
    total_src_bytes = int(w2_codes_full.numel())
    n_n32_h = (int(hidden_size) + 31) // 32
    n_k64_src = int(src_intermediate) // 64
    n_k64_sub = int(local_intermediate) // 64

    dst_offsets: list[int] = []
    spans: list[tuple[int, int, int, int, int]] = []  # (s_off, src_bytes, d_off, dst_bytes, sb_bytes)
    cur_dst = 0
    prev_end = 0
    for e in range(int(num_experts)):
        s_off = w2_offsets_list[e]
        sb_bytes = _N32K64_RATE_SB_BYTES[w2_rates_list[e]]
        src_exp_bytes = n_n32_h * n_k64_src * sb_bytes
        dst_exp_bytes = n_n32_h * n_k64_sub * sb_bytes
        if s_off < prev_end or s_off + src_exp_bytes > total_src_bytes:
            raise ValueError(
                f"Invalid w2_expert_offsets[{e}]={s_off} (src_exp_bytes={src_exp_bytes}, "
                f"prev_end={prev_end}, total_src_bytes={total_src_bytes})"
            )
        prev_end = s_off + src_exp_bytes
        dst_offsets.append(cur_dst)
        spans.append((s_off, src_exp_bytes, cur_dst, dst_exp_bytes, sb_bytes))
        cur_dst += dst_exp_bytes

    w2_dst = torch.empty((cur_dst,), dtype=torch.uint8)
    k0 = int(sub_idx) * n_k64_sub
    k1 = k0 + n_k64_sub
    for s_off, src_exp_bytes, d_off, dst_exp_bytes, sb_bytes in spans:
        src_view = w2_codes_full[s_off : s_off + src_exp_bytes].view(n_n32_h, n_k64_src, sb_bytes)
        dst_view = w2_dst[d_off : d_off + dst_exp_bytes].view(n_n32_h, n_k64_sub, sb_bytes)
        dst_view.copy_(src_view[:, k0:k1, :])
    return w2_dst, torch.tensor(dst_offsets, dtype=torch.int64)


def slice_bvt_n32k64_shard(
    tensors: dict[str, torch.Tensor],
    *,
    split_factor: int,
    sub_idx: int,
    num_experts: int,
    hidden_size: int,
    src_intermediate: int,
    gated: bool,
    apply_h128_mid: bool = True,
    sign_xor_mode: str = "hash_msb_d2",
    w1_sign_xor_mode: str | None = None,
    w2_sign_xor_mode: str | None = None,
    allowed_lut_keys: frozenset[str] = _ALLOWED_LUT_TENSOR_KEYS | _ALLOWED_W2_LUT_TENSOR_KEYS,
) -> dict[str, torch.Tensor]:
    """Fail-closed, bit-exact CPU slicer for one ``hyb_n32k64`` BVT source shard.

    Slices ``w1_codes``, ``w1_row_scales``, and ``w2_codes`` along the intermediate axis
    for sub-rank ``sub_idx in [0, split_factor)``, recomputes tight 128 B-aligned
    ``w1_expert_offsets`` and ``w2_expert_offsets``, and preserves ``w2_row_scales``,
    ``w1_expert_rates``, ``w2_expert_rates``, and W1/W2 codebook LUTs unchanged.
    """
    local_inter = _validate_n32k64_split_geometry(
        split_factor=split_factor,
        sub_idx=sub_idx,
        num_experts=num_experts,
        hidden_size=hidden_size,
        src_intermediate=src_intermediate,
        apply_h128_mid=apply_h128_mid,
    )
    eff_w1_mode = _normalize_sign_xor_mode(
        sign_xor_mode if w1_sign_xor_mode is None else w1_sign_xor_mode,
        label="w1_sign_xor_mode",
    )
    eff_w2_mode = _normalize_sign_xor_mode(
        sign_xor_mode if w2_sign_xor_mode is None else w2_sign_xor_mode,
        label="w2_sign_xor_mode",
    )
    if eff_w1_mode not in _N32K64_SIGN_XOR_MODES:
        raise ValueError(
            f"hyb_n32k64 requires w1_sign_xor_mode in {sorted(_N32K64_SIGN_XOR_MODES)}; "
            f"got {eff_w1_mode!r}"
        )
    if eff_w2_mode not in _N32K64_SIGN_XOR_MODES:
        raise ValueError(
            f"hyb_n32k64 requires w2_sign_xor_mode in {sorted(_N32K64_SIGN_XOR_MODES)}; "
            f"got {eff_w2_mode!r}"
        )

    missing = [k for k in _REQUIRED_SHARD_TENSORS if k not in tensors]
    if missing:
        raise ValueError(f"Missing required BVT shard tensors: {missing}")
    allowed = set(_REQUIRED_SHARD_TENSORS) | set(allowed_lut_keys)
    extra = sorted(set(tensors.keys()) - allowed)
    if extra:
        raise ValueError(
            f"Online TP splitting rejected unexpected BVT shard tensor keys: {extra}"
        )

    w1_lut_key = _resolve_lut_key(
        tensors.keys(),
        None,
        ("codebook_lut_u16", "pair8k_lut_u16", "codebook_lut_u8", "pair8k_lut_u8"),
    )
    w2_lut_key = _resolve_lut_key(
        tensors.keys(),
        None,
        ("w2_codebook_lut_u16", "w2_codebook_lut_u8"),
    )
    w1_lut_entries = (
        _validate_lut_tensor(tensors[w1_lut_key], label=w1_lut_key)[2]
        if w1_lut_key is not None
        else None
    )
    w2_lut_entries = (
        _validate_lut_tensor(tensors[w2_lut_key], label=w2_lut_key)[2]
        if w2_lut_key is not None
        else w1_lut_entries
    )

    w1_off_list, w1_rate_list = _validate_expert_rates_and_offsets(
        tensors["w1_expert_offsets"],
        tensors["w1_expert_rates"],
        num_experts=num_experts,
        sign_xor_mode=eff_w1_mode,
        lut_entries=w1_lut_entries,
        label="w1",
    )
    w2_off_list, w2_rate_list = _validate_expert_rates_and_offsets(
        tensors["w2_expert_offsets"],
        tensors["w2_expert_rates"],
        num_experts=num_experts,
        sign_xor_mode=eff_w2_mode,
        lut_entries=w2_lut_entries,
        label="w2",
    )
    w2_rs = tensors["w2_row_scales"]
    if tuple(w2_rs.shape) != (int(num_experts), int(hidden_size)):
        raise ValueError(
            f"w2_row_scales shape {tuple(w2_rs.shape)} != expected ({num_experts}, {hidden_size})"
        )
    if int(split_factor) == 1:
        return {k: v.contiguous() for k, v in tensors.items()}

    w1_codes_sub, w1_offs_sub = _slice_n32k64_w1_codes(
        tensors["w1_codes"],
        w1_off_list,
        w1_rate_list,
        num_experts=num_experts,
        hidden_size=hidden_size,
        src_intermediate=src_intermediate,
        local_intermediate=local_inter,
        sub_idx=sub_idx,
        gated=gated,
    )
    w1_rs_sub = _slice_n32k64_w1_row_scales(
        tensors["w1_row_scales"],
        num_experts=num_experts,
        src_intermediate=src_intermediate,
        local_intermediate=local_inter,
        sub_idx=sub_idx,
        gated=gated,
    )
    w2_codes_sub, w2_offs_sub = _slice_n32k64_w2_codes(
        tensors["w2_codes"],
        w2_off_list,
        w2_rate_list,
        num_experts=num_experts,
        hidden_size=hidden_size,
        src_intermediate=src_intermediate,
        local_intermediate=local_inter,
        sub_idx=sub_idx,
    )

    out: dict[str, torch.Tensor] = {
        "w1_codes": w1_codes_sub,
        "w1_expert_offsets": w1_offs_sub,
        "w1_expert_rates": tensors["w1_expert_rates"].contiguous(),
        "w1_row_scales": w1_rs_sub,
        "w2_codes": w2_codes_sub,
        "w2_expert_offsets": w2_offs_sub,
        "w2_expert_rates": tensors["w2_expert_rates"].contiguous(),
        "w2_row_scales": w2_rs.contiguous(),
    }
    for k, v in tensors.items():
        if k not in out:
            out[k] = v.contiguous()
    return out


def _runtime_supported_dual2_rates() -> frozenset[int]:
    try:
        from b12x.moe._shared.p8.bvt import lut as _bvt_lut

        dual2_ids = getattr(_bvt_lut, "PAIR8K_DUAL2_RATE_IDS", None)
        if dual2_ids is not None:
            return frozenset(int(r) for r in dual2_ids)
    except Exception:
        pass
    return frozenset()


def _build_runtime_extra_kwargs(
    runtime_cls: type,
    *,
    raw_meta: dict[str, Any],
    eff_w1_mode: str | None,
    eff_w2_mode: str | None,
    w2_lut_u16: torch.Tensor | None,
    active_w1_rates: set[int],
    active_w2_rates: set[int],
) -> dict[str, Any]:
    """Validate runtime capabilities fail-closed and return accepted per-matrix kwargs."""
    try:
        init_params = inspect.signature(runtime_cls.__init__).parameters
    except (TypeError, ValueError):
        init_params = {}
    has_var_kw = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in init_params.values()
    )
    accepts_w1_w2_modes = (
        "w1_sign_xor_mode" in init_params and "w2_sign_xor_mode" in init_params
    ) or has_var_kw
    accepts_w2_lut = ("w2_codebook_lut_u16" in init_params) or has_var_kw

    distinct_modes = (
        eff_w1_mode is not None
        and eff_w2_mode is not None
        and eff_w1_mode != eff_w2_mode
    )
    if distinct_modes and not accepts_w1_w2_modes:
        raise ValueError(
            f"BVT checkpoint requires distinct w1_sign_xor_mode={eff_w1_mode!r} and "
            f"w2_sign_xor_mode={eff_w2_mode!r}, which the installed BvtNativeTPMoE "
            "runtime does not accept"
        )
    if w2_lut_u16 is not None and not accepts_w2_lut:
        raise ValueError(
            "BVT checkpoint declares a separate W2 codebook LUT (w2_codebook_lut_u16), "
            "which the installed BvtNativeTPMoE runtime does not accept"
        )

    active_all = active_w1_rates | active_w2_rates
    delta3_used = active_all & _N32K64_DUAL2_DELTA3_RATE_IDS
    if delta3_used:
        rt_dual2 = _runtime_supported_dual2_rates()
        if not delta3_used.issubset(rt_dual2):
            raise ValueError(
                f"BVT checkpoint uses dual-plane Vernier delta=3 rate_id(s) "
                f"{sorted(delta3_used)}, but installed b12x only declares dual2 rate_id(s) "
                f"{sorted(rt_dual2)}"
            )

    extra: dict[str, Any] = {}
    if eff_w1_mode is not None and (
        "w1_sign_xor_mode" in init_params
        or (has_var_kw and (distinct_modes or "w1_sign_xor_mode" in raw_meta))
    ):
        extra["w1_sign_xor_mode"] = eff_w1_mode
    if eff_w2_mode is not None and (
        "w2_sign_xor_mode" in init_params
        or (has_var_kw and (distinct_modes or "w2_sign_xor_mode" in raw_meta))
    ):
        extra["w2_sign_xor_mode"] = eff_w2_mode
    if w2_lut_u16 is not None and ("w2_codebook_lut_u16" in init_params or has_var_kw):
        extra["w2_codebook_lut_u16"] = w2_lut_u16
    elif "w2_codebook_lut_u16" in init_params:
        extra["w2_codebook_lut_u16"] = None
    return extra


def _iter_shard_tensors(
    root_dir: Path,
    shard_path: Path,
    key_mapping: dict[str, str],
) -> Iterator[tuple[str, str, torch.Tensor]]:
    """Yield ``(raw_k, hf_k, cpu_tensor)`` from a local safetensors file or active remote source."""
    remote = source_for(root_dir)
    if remote is None:
        with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
            for raw_k, hf_k in key_mapping.items():
                yield raw_k, hf_k, fh.get_tensor(hf_k)
        return

    rel = remote.name(shard_path)
    hdr_bytes = remote.headers[rel]
    if len(hdr_bytes) < 8:
        raise ValueError(f"BVT remote shard {rel!r} has truncated safetensors header")
    hdr_len = int.from_bytes(hdr_bytes[:8], "little")
    data_base = 8 + hdr_len
    if data_base > len(hdr_bytes):
        raise ValueError(
            f"BVT remote shard {rel!r} safetensors header length {hdr_len} exceeds admitted header bytes"
        )
    header = json.loads(hdr_bytes[8:data_base].decode("utf-8"))
    file_bytes = int(remote.files[rel]["bytes"])
    workers = min(max(int(getattr(remote, "streams", 1) or 1), 1), 8)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for raw_k, hf_k in key_mapping.items():
            if hf_k not in header:
                raise KeyError(
                    f"BVT remote shard {rel!r} is missing tensor {hf_k!r} (mapped from {raw_k!r})"
                )
            info = header[hf_k]
            dtype = tensor_dtype(info["dtype"])
            shape = tuple(int(dim) for dim in info["shape"])
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if start < 0 or end < start or data_base + end > file_bytes:
                raise ValueError(
                    f"BVT remote shard {rel!r} tensor {hf_k!r} offsets [{start}, {end}) "
                    f"exceed file extent ({file_bytes} bytes, data_base={data_base})"
                )
            nbytes = end - start
            expected = math.prod(shape) * dtype.itemsize
            if nbytes != expected:
                raise ValueError(
                    f"BVT remote shard {rel!r} tensor {hf_k!r} byte extent {nbytes} "
                    f"does not match shape {shape} and dtype {dtype} ({expected} bytes)"
                )
            if nbytes == 0:
                yield raw_k, hf_k, torch.empty(shape, dtype=dtype, device="cpu")
                continue

            buf = bytearray(nbytes)
            mv = memoryview(buf)
            try:
                if workers > 1 and nbytes > BLOCK_BYTES:
                    offsets = range(0, nbytes, BLOCK_BYTES)

                    def _fetch_chunk(pos: int, _start: int = start, _nbytes: int = nbytes) -> None:
                        take = min(BLOCK_BYTES, _nbytes - pos)
                        mv[pos : pos + take] = remote.read(rel, data_base + _start + pos, take)

                    futures = [pool.submit(_fetch_chunk, pos) for pos in offsets]
                    for fut in futures:
                        fut.result()
                else:
                    for pos in range(0, nbytes, BLOCK_BYTES):
                        take = min(BLOCK_BYTES, nbytes - pos)
                        mv[pos : pos + take] = remote.read(rel, data_base + start + pos, take)
            finally:
                mv.release()
            t_cpu = torch.frombuffer(buf, dtype=dtype).reshape(shape)
            yield raw_k, hf_k, t_cpu
            del t_cpu, buf


def load_bvt_pair8k_layer(
    source: BvtCheckpointSource,
    *,
    layer: int,
    tp_rank: int,
    world_size: int,
    device: torch.device,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    local_intermediate_size: int,
    global_intermediate_size: int,
    default_swiglu_limit: float = 0.0,
):
    """Load one PAIR8K / HYB-E4M3 MoE layer from a standalone HF BVT checkpoint into ``CoreStorage``.

    When ``world_size = S * source.tp_degree`` with ``S > 1``, streams the parent source shard
    ``(layer, tp_rank // S)`` on CPU, slices sub-rank ``tp_rank % S`` bit-exactly, and copies
    only the ``1 / S`` sliced weight banks into ``CoreStorage`` persistent arenas.
    """
    entry, split_factor, sub_idx = source.resolve_source_shard(layer, tp_rank, world_size)
    shard_path = source.root_dir / entry.file
    raw_meta = source.resolve_shard_meta(entry)
    declared_experts = raw_meta.get("num_experts")
    if declared_experts is not None and int(declared_experts) != int(num_experts):
        raise ValueError(
            f"BVT shard {shard_path} declares num_experts={declared_experts}, "
            f"expected {int(num_experts)} from model config"
        )
    declared_hidden = raw_meta.get("hidden_in")
    if declared_hidden is not None and int(declared_hidden) != int(hidden_size):
        raise ValueError(
            f"BVT shard {shard_path} declares hidden_in={declared_hidden}, "
            f"expected {int(hidden_size)} from model config"
        )

    from b12x.moe._shared.p8.bvt.runtime import BvtNativeTPMoE
    from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_bvt32_experts
    from hyperflare_recipes.components.tiered_moe.packer import layer_transient_scope

    is_remote_shard = source_for(source.root_dir) is not None
    w2_h512_fused = bool(raw_meta.get("w2_output_h512_fused", False))
    activation = str(raw_meta.get("activation", "silu")).strip().lower()
    gated = bool(raw_meta.get("gated", activation != "clamped_relu2"))
    apply_h128_mid = bool(raw_meta.get("apply_h128_mid", True))
    tile_layout = str(raw_meta.get("tile_layout") or "").strip()

    base_mode, eff_w1_mode, eff_w2_mode = _resolve_effective_sign_xor_modes(
        raw_meta,
        default_mode="hash_msb_d2" if tile_layout == "hyb_n32k64" else None,
    )

    w1_lut_meta = raw_meta.get("lut") if isinstance(raw_meta.get("lut"), dict) else None
    w2_lut_meta = raw_meta.get("w2_lut") if isinstance(raw_meta.get("w2_lut"), dict) else None
    w1_lut_key = _resolve_lut_key(
        entry.key_mapping.keys(),
        w1_lut_meta,
        ("codebook_lut_u16", "pair8k_lut_u16", "codebook_lut_u8", "pair8k_lut_u8"),
    )
    w2_lut_key = _resolve_lut_key(
        entry.key_mapping.keys(),
        w2_lut_meta,
        ("w2_codebook_lut_u16", "w2_codebook_lut_u8"),
        require_declared=isinstance(w2_lut_meta, dict),
        label="w2_lut",
    )

    # Stage heavy BVT weight banks directly from host into CoreStorage persistent arenas
    # so BvtNativeTPMoE reuses them zero-copy without bloating the outer transient pool.
    staged_tensors: dict[str, torch.Tensor] = {}
    staged_persistent_ids: set[int] = set()
    staged_persistent_refs: list[torch.Tensor] = []
    staged_persistent_storage_ptrs: set[int] = set()
    is_cuda = torch.device(device).type == "cuda"

    def _stage_tensor(raw_k: str, t_cpu: torch.Tensor) -> None:
        target_dt = _PERSISTENT_SHARD_DTYPES.get(raw_k)
        if target_dt is not None:
            if t_cpu.dtype != target_dt:
                # Row scales may be exported in FP32 and narrowed to FP16 for runtime kernels;
                # all other bank dtypes must match the shard schema fail-closed.
                if raw_k in _CASTABLE_SCALE_BANKS and t_cpu.dtype == torch.float32:
                    t_cpu = t_cpu.to(dtype=target_dt)
                else:
                    raise ValueError(
                        f"BVT shard {shard_path} tensor {raw_k!r} has dtype "
                        f"{t_cpu.dtype}, expected {target_dt}"
                    )
            if not t_cpu.is_contiguous():
                t_cpu = t_cpu.contiguous()
            if is_cuda:
                pt = persistent_empty(t_cpu.shape, target_dt, device)
                pt.copy_(t_cpu)
                record_numeric_tensor(pt)
                staged_tensors[raw_k] = pt
                staged_persistent_ids.add(id(pt))
                staged_persistent_refs.append(pt)
                if pt.numel() > 0:
                    staged_persistent_storage_ptrs.add(int(pt.untyped_storage().data_ptr()))
            else:
                staged_tensors[raw_k] = t_cpu
        else:
            staged_tensors[raw_k] = t_cpu

    active_w1_rates: set[int] = set()
    active_w2_rates: set[int] = set()
    w1_lut_entries: int | None = (
        int(w1_lut_meta["lut_entries"])
        if isinstance(w1_lut_meta, dict) and "lut_entries" in w1_lut_meta
        else None
    )
    w2_lut_entries: int | None = (
        int(w2_lut_meta["lut_entries"])
        if isinstance(w2_lut_meta, dict) and "lut_entries" in w2_lut_meta
        else None
    )
    w2_lut_u16_cpu: torch.Tensor | None = None

    if split_factor == 1:
        small_keys: dict[str, str] = {
            k: entry.key_mapping[k]
            for k in (
                "w1_expert_offsets",
                "w1_expert_rates",
                "w2_expert_offsets",
                "w2_expert_rates",
            )
        }
        if w1_lut_key is not None:
            small_keys[w1_lut_key] = entry.key_mapping[w1_lut_key]
        if w2_lut_key is not None:
            small_keys[w2_lut_key] = entry.key_mapping[w2_lut_key]
        small_tensors = {
            raw_k: t_cpu
            for raw_k, _, t_cpu in _iter_shard_tensors(source.root_dir, shard_path, small_keys)
        }
        w1_off_cpu = small_tensors["w1_expert_offsets"]
        w1_rates_cpu = small_tensors["w1_expert_rates"]
        w2_off_cpu = small_tensors["w2_expert_offsets"]
        w2_rates_cpu = small_tensors["w2_expert_rates"]

        if w1_lut_key is not None:
            w1_lut_raw = small_tensors[w1_lut_key]
            _, _, w1_lut_entries = _validate_lut_tensor(
                w1_lut_raw, lut_meta=w1_lut_meta, label=w1_lut_key
            )
            _stage_tensor(w1_lut_key, w1_lut_raw)
            del w1_lut_raw

        if w2_lut_key is not None:
            w2_lut_raw = small_tensors[w2_lut_key]
            w2_lut_2d, w2_num_luts, w2_lut_entries = _validate_lut_tensor(
                w2_lut_raw, lut_meta=w2_lut_meta, label=w2_lut_key
            )
            w2_lut_u16_cpu = w2_lut_2d[0].contiguous() if w2_num_luts == 1 else w2_lut_2d
            _stage_tensor(w2_lut_key, w2_lut_raw)
            del w2_lut_raw
        else:
            w2_lut_entries = w1_lut_entries

        if tile_layout == "hyb_n32k64":
            assert eff_w1_mode is not None and eff_w2_mode is not None
            _, w1_rate_list = _validate_expert_rates_and_offsets(
                w1_off_cpu,
                w1_rates_cpu,
                num_experts=num_experts,
                sign_xor_mode=eff_w1_mode,
                lut_entries=w1_lut_entries,
                label="w1",
            )
            _, w2_rate_list = _validate_expert_rates_and_offsets(
                w2_off_cpu,
                w2_rates_cpu,
                num_experts=num_experts,
                sign_xor_mode=eff_w2_mode,
                lut_entries=w2_lut_entries,
                label="w2",
            )
            active_w1_rates = set(w1_rate_list)
            active_w2_rates = set(w2_rate_list)
        else:
            active_w1_rates = {
                int(x) for x in w1_rates_cpu.detach().cpu().to(torch.int64).tolist()
            }
            active_w2_rates = {
                int(x) for x in w2_rates_cpu.detach().cpu().to(torch.int64).tolist()
            }

        _stage_tensor("w1_expert_offsets", w1_off_cpu)
        _stage_tensor("w1_expert_rates", w1_rates_cpu)
        _stage_tensor("w2_expert_offsets", w2_off_cpu)
        _stage_tensor("w2_expert_rates", w2_rates_cpu)
        small_tensors.clear()
        del w1_off_cpu, w1_rates_cpu, w2_off_cpu, w2_rates_cpu

        remaining_keys = {
            raw_k: hf_k
            for raw_k, hf_k in entry.key_mapping.items()
            if raw_k not in staged_tensors
        }
        for raw_k, _, t_cpu in _iter_shard_tensors(source.root_dir, shard_path, remaining_keys):
            _stage_tensor(raw_k, t_cpu)
            del t_cpu
    else:
        src_inter = int(local_intermediate_size) * split_factor
        meta_inter = raw_meta.get("intermediate")
        if meta_inter is not None and int(meta_inter) != src_inter:
            raise ValueError(
                f"BVT shard (layer={layer}, src_rank={entry.rank}) declares "
                f"intermediate={meta_inter}, expected local_intermediate_size * split_factor = "
                f"{local_intermediate_size} * {split_factor} = {src_inter}"
            )
        if int(global_intermediate_size) != int(local_intermediate_size) * int(world_size):
            raise ValueError(
                f"BVT layer={layer} global_intermediate_size={global_intermediate_size} != "
                f"local_intermediate_size ({local_intermediate_size}) * world_size ({world_size})"
            )
        _validate_n32k64_split_geometry(
            split_factor=split_factor,
            sub_idx=sub_idx,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            apply_h128_mid=apply_h128_mid,
        )
        km = entry.key_mapping
        allowed_keys = _allowed_shard_tensor_keys(raw_meta)
        extra_keys = sorted(set(km.keys()) - allowed_keys)
        if extra_keys:
            raise ValueError(
                f"Online TP splitting rejected unexpected tensor keys {extra_keys} "
                f"in shard (layer={layer}, src_rank={entry.rank})"
            )

        assert eff_w1_mode is not None and eff_w2_mode is not None
        # Stream large code banks one tensor at a time on CPU (supporting both local and
        # RemoteSource readers), slice immediately to 1/S, stage directly into persistent arenas,
        # and release the full source tensor.
        small_keys = {
            k: km[k]
            for k in (
                "w1_expert_offsets",
                "w1_expert_rates",
                "w2_expert_offsets",
                "w2_expert_rates",
            )
        }
        if w1_lut_key is not None:
            small_keys[w1_lut_key] = km[w1_lut_key]
        if w2_lut_key is not None:
            small_keys[w2_lut_key] = km[w2_lut_key]
        small_tensors = {
            raw_k: t_cpu
            for raw_k, _, t_cpu in _iter_shard_tensors(source.root_dir, shard_path, small_keys)
        }
        if w1_lut_key is not None:
            w1_lut_raw = small_tensors[w1_lut_key]
            _, _, w1_lut_entries = _validate_lut_tensor(
                w1_lut_raw, lut_meta=w1_lut_meta, label=w1_lut_key
            )
            _stage_tensor(w1_lut_key, w1_lut_raw)
            del w1_lut_raw

        if w2_lut_key is not None:
            w2_lut_raw = small_tensors[w2_lut_key]
            w2_lut_2d, w2_num_luts, w2_lut_entries = _validate_lut_tensor(
                w2_lut_raw, lut_meta=w2_lut_meta, label=w2_lut_key
            )
            w2_lut_u16_cpu = w2_lut_2d[0].contiguous() if w2_num_luts == 1 else w2_lut_2d
            _stage_tensor(w2_lut_key, w2_lut_raw)
            del w2_lut_raw
        else:
            w2_lut_entries = w1_lut_entries

        w1_off_full = small_tensors["w1_expert_offsets"]
        w1_rates_cpu = small_tensors["w1_expert_rates"]
        w2_off_full = small_tensors["w2_expert_offsets"]
        w2_rates_cpu = small_tensors["w2_expert_rates"]

        w1_off_list, w1_rate_list = _validate_expert_rates_and_offsets(
            w1_off_full,
            w1_rates_cpu,
            num_experts=num_experts,
            sign_xor_mode=eff_w1_mode,
            lut_entries=w1_lut_entries,
            label="w1",
        )
        w2_off_list, w2_rate_list = _validate_expert_rates_and_offsets(
            w2_off_full,
            w2_rates_cpu,
            num_experts=num_experts,
            sign_xor_mode=eff_w2_mode,
            lut_entries=w2_lut_entries,
            label="w2",
        )
        active_w1_rates = set(w1_rate_list)
        active_w2_rates = set(w2_rate_list)
        small_tensors.clear()
        del w1_off_full, w2_off_full
        _stage_tensor("w1_expert_rates", w1_rates_cpu)
        _stage_tensor("w2_expert_rates", w2_rates_cpu)
        del w1_rates_cpu, w2_rates_cpu

        stream_keys: dict[str, str] = {
            "w1_codes": km["w1_codes"],
            "w1_row_scales": km["w1_row_scales"],
            "w2_codes": km["w2_codes"],
            "w2_row_scales": km["w2_row_scales"],
        }
        for raw_k, hf_k in km.items():
            if raw_k not in staged_tensors and raw_k not in stream_keys and raw_k not in (
                "w1_expert_offsets",
                "w2_expert_offsets",
            ):
                stream_keys[raw_k] = hf_k

        for raw_k, _, t_cpu in _iter_shard_tensors(source.root_dir, shard_path, stream_keys):
            if raw_k == "w1_codes":
                w1_codes_sub, w1_offs_sub = _slice_n32k64_w1_codes(
                    t_cpu,
                    w1_off_list,
                    w1_rate_list,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    src_intermediate=src_inter,
                    local_intermediate=local_intermediate_size,
                    sub_idx=sub_idx,
                    gated=gated,
                )
                del t_cpu
                _stage_tensor("w1_codes", w1_codes_sub)
                _stage_tensor("w1_expert_offsets", w1_offs_sub)
                del w1_codes_sub, w1_offs_sub
            elif raw_k == "w1_row_scales":
                w1_rs_sub = _slice_n32k64_w1_row_scales(
                    t_cpu,
                    num_experts=num_experts,
                    src_intermediate=src_inter,
                    local_intermediate=local_intermediate_size,
                    sub_idx=sub_idx,
                    gated=gated,
                )
                del t_cpu
                _stage_tensor("w1_row_scales", w1_rs_sub)
                del w1_rs_sub
            elif raw_k == "w2_codes":
                w2_codes_sub, w2_offs_sub = _slice_n32k64_w2_codes(
                    t_cpu,
                    w2_off_list,
                    w2_rate_list,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    src_intermediate=src_inter,
                    local_intermediate=local_intermediate_size,
                    sub_idx=sub_idx,
                )
                del t_cpu
                _stage_tensor("w2_codes", w2_codes_sub)
                _stage_tensor("w2_expert_offsets", w2_offs_sub)
                del w2_codes_sub, w2_offs_sub
            elif raw_k == "w2_row_scales":
                if tuple(t_cpu.shape) != (int(num_experts), int(hidden_size)):
                    raise ValueError(
                        f"w2_row_scales shape {tuple(t_cpu.shape)} != expected "
                        f"({num_experts}, {hidden_size})"
                    )
                _stage_tensor("w2_row_scales", t_cpu)
                del t_cpu
            else:
                _stage_tensor(raw_k, t_cpu)
                del t_cpu

    runtime_extra_kwargs = _build_runtime_extra_kwargs(
        BvtNativeTPMoE,
        raw_meta=raw_meta,
        eff_w1_mode=eff_w1_mode,
        eff_w2_mode=eff_w2_mode,
        w2_lut_u16=w2_lut_u16_cpu,
        active_w1_rates=active_w1_rates,
        active_w2_rates=active_w2_rates,
    )

    meta_str = {
        "codec_contract": source.codec_contract,
        "gated": "1" if gated else "0",
        "activation": activation,
        "num_experts": str(raw_meta.get("num_experts", num_experts)),
        "apply_h128_in": "1" if raw_meta.get("apply_h128_in", True) else "0",
        "apply_h128_mid": "1" if apply_h128_mid else "0",
        "w2_output_h512_fused": "1" if w2_h512_fused else "0",
        "tp_size": str(int(world_size)),
        "rank": str(int(tp_rank)),
        "layer": str(int(layer)),
    }
    if isinstance(raw_meta.get("lut"), dict):
        meta_str["lut"] = json.dumps(raw_meta["lut"], sort_keys=True)
    if isinstance(raw_meta.get("w2_lut"), dict):
        meta_str["w2_lut"] = json.dumps(raw_meta["w2_lut"], sort_keys=True)
    if base_mode is not None:
        meta_str["sign_xor_mode"] = base_mode
    if eff_w1_mode is not None and (
        "w1_sign_xor_mode" in raw_meta or eff_w1_mode != eff_w2_mode
    ):
        meta_str["w1_sign_xor_mode"] = eff_w1_mode
    if eff_w2_mode is not None and (
        "w2_sign_xor_mode" in raw_meta or eff_w1_mode != eff_w2_mode
    ):
        meta_str["w2_sign_xor_mode"] = eff_w2_mode
    if tile_layout:
        meta_str["tile_layout"] = tile_layout
    for rate_key in ("rate_ids", "rate_k_step", "rate_s_bits"):
        if raw_meta.get(rate_key) is not None:
            val = raw_meta[rate_key]
            meta_str[rate_key] = val if isinstance(val, str) else json.dumps(val)
    raw_clamp = raw_meta.get("clamp_scale")
    clamp_val = float(default_swiglu_limit if raw_clamp is None else raw_clamp)

    with layer_transient_scope():
        runtime = BvtNativeTPMoE(
            staged_tensors,
            meta_str,
            layer=int(layer),
            tp_rank=int(tp_rank),
            world_size=int(world_size),
            device=device,
            topk=int(top_k),
            hidden=int(hidden_size),
            intermediate=int(local_intermediate_size),
            gated=gated,
            activation=activation,
            swiglu_limit=clamp_val,
            **runtime_extra_kwargs,
        )
        runtime.sidecar_manifest_sha256 = source.manifest_sha256

        # Persist any runtime tensor not already backed by a pre-staged CoreStorage allocation
        # (checked by live object identity and persistent storage pointer, deduplicating aliases).
        persist_attrs = list(runtime.persistent_tensors)
        for extra_lut_attr in _BVT_W2_LUT_PERSIST_ATTRS:
            if extra_lut_attr not in persist_attrs and hasattr(runtime, extra_lut_attr):
                persist_attrs.append(extra_lut_attr)
        persisted_by_id: dict[int, torch.Tensor] = {}
        kept_transient_refs: list[torch.Tensor] = []
        old_t: Any = None
        for attr in persist_attrs:
            old_t = getattr(runtime, attr, None)
            if isinstance(old_t, torch.Tensor) and old_t.is_cuda:
                old_id = id(old_t)
                if old_id in staged_persistent_ids:
                    continue
                if (
                    staged_persistent_storage_ptrs
                    and old_t.numel() > 0
                    and int(old_t.untyped_storage().data_ptr())
                    in staged_persistent_storage_ptrs
                ):
                    staged_persistent_ids.add(old_id)
                    staged_persistent_refs.append(old_t)
                    continue
                pt = persisted_by_id.get(old_id)
                if pt is None:
                    kept_transient_refs.append(old_t)
                    pt = persistent_copy(old_t)
                    record_numeric_tensor(pt)
                    persisted_by_id[old_id] = pt
                    staged_persistent_ids.add(id(pt))
                    staged_persistent_refs.append(pt)
                    if pt.numel() > 0:
                        staged_persistent_storage_ptrs.add(
                            int(pt.untyped_storage().data_ptr())
                        )
                setattr(runtime, attr, pt)
        old_t = None

        prepared = prepare_trellismx_bvt32_experts(
            runtime,
            meta_str,
            top_k=int(top_k),
            global_intermediate_size=int(global_intermediate_size),
        )
        prepared = _persist_bvt_prepared_fields(
            prepared,
            staged_persistent_ids=staged_persistent_ids,
            staged_persistent_storage_ptrs=staged_persistent_storage_ptrs,
        )
        kept_transient_refs.clear()
        persisted_by_id.clear()
        staged_persistent_refs.clear()
        staged_tensors.clear()
        del old_t, kept_transient_refs, persisted_by_id
        gc.collect()

    if not is_remote_shard:
        release_page_cache((shard_path,))
    gc.collect()
    return prepared
