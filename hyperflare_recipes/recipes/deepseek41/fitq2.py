# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash FITQ 2.0 routed-expert sidecar verification, TP slicing, and loading."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from hyperflare_recipes.components.fitq2_experts import (
    Fitq2PreparedExperts,
    PreparedFitq2RoutedExperts,
    _ensure_fitq2_exec_op,
    has_fitq2_experts,
)

__all__ = [
    "DS41_NUM_LAYERS",
    "FITQ2_CODE_SPECS",
    "FITQ2_DESC_BYTES",
    "FITQ2_DESC_STRUCT",
    "FITQ2_SIDECAR_DIRNAME",
    "FLAG_HAS_IN_SIGNS",
    "FLAG_HAS_OUT_SIGNS",
    "FLAG_SIGNED_XOR80",
    "Fitq2LayerSlabsNumpy",
    "Fitq2PreparedExperts",
    "Fitq2Source",
    "PreparedFitq2RoutedExperts",
    "compute_v2_weights_sha256",
    "has_fitq2_experts",
    "load_ds41_fitq2_experts",
    "pack_fitq2_layer_numpy",
    "parse_and_verify_fitq2_manifest",
    "resolve_fitq2_source",
    "verify_manifest_signature",
]

DS41_NUM_LAYERS = 40
FITQ2_SIDECAR_DIRNAME = "fitq2_experts"
_SUPPORTED_WORLD_SIZES = (1, 2, 3, 6)
_LEGACY_V1_CODES = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})
_VALID_KINDS_V2 = frozenset({"packed", "plain8", "int8row", "packedrow", "exact", "signs"})
_KNOWN_REQUIRED_FEATURES_V2: frozenset[str] = frozenset()

FLAG_SIGNED_XOR80 = 1 << 0
FLAG_HAS_OUT_SIGNS = 1 << 1
FLAG_HAS_IN_SIGNS = 1 << 2

# Matches `struct alignas(32) Fitq2MatrixDesc` in csrc/fitq2_types.cuh (32 bytes, little-endian).
FITQ2_DESC_STRUCT = struct.Struct("<QIIIffBBBB")
FITQ2_DESC_BYTES = FITQ2_DESC_STRUCT.size
assert FITQ2_DESC_BYTES == 32


@dataclass(frozen=True)
class Fitq2CodeSpec:
    code_id: int
    name: str
    W: int
    centre: float
    needs_xor80: bool


# Normative 15-code FITQ 2.0 table + plain8 (FORMAT.md section 2).
FITQ2_CODE_SPECS: dict[str, Fitq2CodeSpec] = {
    "fq0p5":  Fitq2CodeSpec(0,  "fq0p5",   4,   1.5, False),
    "fq0p75": Fitq2CodeSpec(1,  "fq0p75",  6,   1.0, False),
    "fq1":    Fitq2CodeSpec(2,  "fq1",     8,   7.5, False),
    "fq1p25": Fitq2CodeSpec(3,  "fq1p25", 10,  15.0, False),
    "fq1p5":  Fitq2CodeSpec(4,  "fq1p5",  12,  15.0, False),
    "fq1p75": Fitq2CodeSpec(5,  "fq1p75", 14,  15.0, False),
    "fq2":    Fitq2CodeSpec(6,  "fq2",    16,  22.5, False),
    "fq2p5":  Fitq2CodeSpec(7,  "fq2p5",  20,  22.5, False),
    "fq3":    Fitq2CodeSpec(8,  "fq3",    24,  19.0, False),
    "fq3p5":  Fitq2CodeSpec(9,  "fq3p5",  28,  21.0, False),
    "fq4":    Fitq2CodeSpec(10, "fq4",    32,  28.5, False),
    "fq4p5":  Fitq2CodeSpec(11, "fq4p5",  36,  28.5, False),
    "fq5":    Fitq2CodeSpec(12, "fq5",    40, 114.5, True),
    "fq5p5":  Fitq2CodeSpec(13, "fq5p5",  44,  97.5, True),
    "fq6":    Fitq2CodeSpec(14, "fq6",    48, 120.0, True),
    "plain8": Fitq2CodeSpec(15, "plain8", 64, 128.0, True),
}


@dataclass(frozen=True)
class Fitq2Source:
    """Validated FITQ 2.0 routed-expert sidecar source for DeepSeek-V4.1."""

    root_dir: Path
    manifest_path: Path
    layers: tuple[int, ...]
    num_experts: int
    a8_block_size: int
    weights_sha256: str
    manifest_signature: str
    total_sidecar_bytes: int
    target_world_size: int | None
    is_partial: bool = False

    @property
    def num_layers(self) -> int:
        return len(self.layers)


@dataclass(frozen=True)
class Fitq2LayerSlabsNumpy:
    """CPU-packed 256-byte-aligned flat slabs for one layer and one TP rank."""

    layer: int
    rank: int
    world_size: int
    num_experts: int
    hidden_size: int
    local_intermediate_size: int
    gate_up_rot_in_log2: int
    gate_up_in_signs_offset: int
    stream_slab: np.ndarray   # uint32, 1-D
    s_row_slab: np.ndarray    # float32, 1-D
    signs_slab: np.ndarray    # uint32, 1-D
    descs: np.ndarray         # uint8, shape [num_experts * 2, 32]


def _is_power_of_two(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _log2_exact(x: int) -> int:
    if not _is_power_of_two(x):
        raise ValueError(f"expected power of two, got {x}")
    return x.bit_length() - 1


def _align_u32_64(n: int) -> int:
    # 64 uint32 words = 256 bytes.
    return (n + 63) & ~63


def _f32_big_endian_hex(val: float) -> str:
    return struct.pack(">f", float(val)).hex()


def compute_v2_weights_sha256(
    tensor_sha256: Mapping[str, str],
    tensors: Mapping[str, Mapping[str, Any]],
) -> str:
    """Compute the normative float-free FITQ 2.0 ``meta.weights_sha256`` digest (FORMAT.md section 1.2)."""
    logical_tensors: dict[str, dict[str, Any]] = {}
    for name, rec in tensors.items():
        clean: dict[str, Any] = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and isinstance(v, (int, float)) and not isinstance(v, bool):
                clean[k] = _f32_big_endian_hex(float(v))
            else:
                clean[k] = v
        logical_tensors[name] = clean
    payload = {
        "tensor_sha256": dict(tensor_sha256),
        "tensors": logical_tensors,
    }
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def verify_manifest_signature(manifest_bytes: bytes, declared_signature: str) -> None:
    """Verify the unkeyed zero-slot SHA-256 self-consistency digest in ``meta.signature``."""
    if not isinstance(declared_signature, str) or len(declared_signature) != 64:
        raise ValueError(f"FITQ 2.0 manifest has invalid meta.signature: {declared_signature!r}")
    try:
        bytes.fromhex(declared_signature)
    except ValueError as exc:
        raise ValueError("FITQ 2.0 manifest meta.signature is not valid 64-char hex") from exc
    slot_re = re.compile(rb'"signature"\s*:\s*"([0-9a-fA-F]{64})"')
    slots = list(slot_re.finditer(manifest_bytes))
    if len(slots) != 1 or slots[0].group(1).decode("ascii").lower() != declared_signature.lower():
        raise ValueError("FITQ 2.0 manifest signature slot not found uniquely in manifest JSON bytes")
    match = slots[0]
    zeroed = manifest_bytes[: match.start(1)] + b"0" * 64 + manifest_bytes[match.end(1) :]
    computed = hashlib.sha256(zeroed).hexdigest()
    if computed != declared_signature.lower():
        raise ValueError(
            f"FITQ 2.0 manifest signature mismatch: computed={computed}, declared={declared_signature}"
        )


_MANIFEST_CACHE: dict[tuple[str, int, int, int, bool], dict[str, Any]] = {}


def parse_and_verify_fitq2_manifest(
    manifest_path: Path,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Load and verify the integrity digests of a FITQ 2.0 ``fitq_manifest.json`` file."""
    st = manifest_path.stat()
    cache_key = (
        str(manifest_path.resolve()),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        bool(allow_partial),
    )
    cached = _MANIFEST_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raw_bytes = manifest_path.read_bytes()
    manifest = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"FITQ 2.0 manifest {manifest_path} must be a JSON object")
    if manifest.get("format") != "FITQ" or manifest.get("version") != 2:
        raise ValueError(
            f"Unsupported FITQ manifest in {manifest_path}: "
            f"format={manifest.get('format')!r}, version={manifest.get('version')!r}"
        )
    if manifest.get("tile_order") != "input_major":
        raise ValueError(
            f"FITQ 2.0 manifest {manifest_path} requires tile_order='input_major', "
            f"got {manifest.get('tile_order')!r}"
        )

    meta = manifest.get("meta")
    tensors = manifest.get("tensors")
    if not isinstance(meta, dict) or not isinstance(tensors, dict):
        raise ValueError(f"FITQ 2.0 manifest {manifest_path} missing 'meta' or 'tensors' object")

    req_features = meta.get("required_features") or []
    if not isinstance(req_features, list) or any(not isinstance(f, str) for f in req_features):
        raise ValueError("FITQ 2.0 manifest meta.required_features must be a list of strings")
    unknown_feats = [f for f in req_features if f not in _KNOWN_REQUIRED_FEATURES_V2]
    if unknown_feats:
        raise ValueError(f"FITQ 2.0 manifest requires unsupported features: {unknown_feats}")

    if not allow_partial:
        if meta.get("partial") is not None:
            raise ValueError(
                f"FITQ 2.0 manifest {manifest_path} is partial ({meta.get('partial')}); "
                "pass allow_partial=True only for single-layer bring-up tests"
            )
        if meta.get("trim") is not None:
            raise ValueError(f"FITQ 2.0 manifest {manifest_path} is trimmed ({meta.get('trim')})")

    a8_bs = meta.get("a8_block_size", 128)
    if isinstance(a8_bs, bool) or not isinstance(a8_bs, int) or a8_bs != 128:
        raise ValueError(
            f"FITQ 2.0 kernels require meta.a8_block_size=128, got {a8_bs!r} in {manifest_path}"
        )

    for name, rec in tensors.items():
        if not isinstance(rec, dict):
            raise ValueError(f"FITQ 2.0 tensor record {name!r} is not an object")
        kind = rec.get("kind")
        if kind not in _VALID_KINDS_V2:
            raise ValueError(f"FITQ 2.0 tensor {name!r} has illegal kind={kind!r}")
        if kind in ("packed", "packedrow"):
            code = rec.get("code")
            if code in _LEGACY_V1_CODES or code not in FITQ2_CODE_SPECS or code == "plain8":
                raise ValueError(f"FITQ 2.0 tensor {name!r} has illegal code={code!r}")

    sig = meta.get("signature")
    if not isinstance(sig, str):
        raise ValueError(f"FITQ 2.0 manifest {manifest_path} missing required meta.signature digest")
    verify_manifest_signature(raw_bytes, sig)

    tensor_sha = meta.get("tensor_sha256")
    weights_sha = meta.get("weights_sha256")
    if not isinstance(tensor_sha, dict) or not isinstance(weights_sha, str) or len(weights_sha) != 64:
        raise ValueError(
            f"FITQ 2.0 manifest {manifest_path} missing required meta.tensor_sha256 / meta.weights_sha256"
        )
    computed_wsha = compute_v2_weights_sha256(tensor_sha, tensors)
    if computed_wsha != weights_sha:
        raise ValueError(
            f"FITQ 2.0 meta.weights_sha256 mismatch: computed={computed_wsha}, declared={weights_sha}"
        )

    _MANIFEST_CACHE[cache_key] = manifest
    return manifest


def _expert_tensor_name(names_meta: Mapping[str, str], layer: int, expert: int, proj: str) -> str:
    layers_prefix = str(names_meta.get("layers", "layers."))
    experts_sub = str(names_meta.get("experts", "ffn.experts"))
    return f"{layers_prefix}{layer}.{experts_sub}.{expert}.{proj}"


def _fitq2_routed_export_spec(rec: Mapping[str, Any], tensor_name: str) -> Fitq2CodeSpec:
    """Return the code spec for a routed-expert tensor, failing closed on unsupported kinds."""
    kind = rec.get("kind")
    if kind == "plain8":
        return FITQ2_CODE_SPECS["plain8"]
    if kind != "packed":
        raise ValueError(
            f"FITQ 2.0 routed expert tensor {tensor_name!r} has unsupported kind={kind!r} "
            "(routed experts support only 'packed' and 'plain8')"
        )
    code = rec.get("code")
    if code not in FITQ2_CODE_SPECS or code == "plain8":
        raise ValueError(f"FITQ 2.0 routed expert tensor {tensor_name!r} has illegal code={code!r}")
    return FITQ2_CODE_SPECS[code]


def _estimate_fitq2_routed_bytes(
    manifest: Mapping[str, Any],
    *,
    layers: Sequence[int],
    num_experts: int,
    world_size: int,
) -> int:
    """Compute exact per-rank device byte footprint for all routed FITQ 2.0 slabs."""
    meta = manifest["meta"]
    names_meta = meta.get("names") or {}
    tensors = manifest["tensors"]
    total = 0
    for layer in layers:
        stream_u32 = 0
        s_row_f32 = 0
        signs_u32 = 0
        seen_shared_sign = False
        for e in range(num_experts):
            gu_name = _expert_tensor_name(names_meta, layer, e, "gate_up")
            dn_name = _expert_tensor_name(names_meta, layer, e, "down")
            gu_rec = tensors[gu_name]
            dn_rec = tensors[dn_name]

            gu_n, gu_k = int(gu_rec["shape"][0]), int(gu_rec["shape"][1])
            dn_n, dn_k = int(dn_rec["shape"][0]), int(dn_rec["shape"][1])
            local_inter = (gu_n // 2) // world_size

            gu_w = _fitq2_routed_export_spec(gu_rec, gu_name).W
            dn_w = _fitq2_routed_export_spec(dn_rec, dn_name).W

            stream_u32 = _align_u32_64(stream_u32 + (gu_k // 16) * ((2 * local_inter) // 16) * gu_w)
            stream_u32 = _align_u32_64(stream_u32 + (local_inter // 16) * (dn_n // 16) * dn_w)
            s_row_f32 += (2 * local_inter) + dn_n
            if int(gu_rec.get("rot_in", 1)) > 1 and not seen_shared_sign:
                signs_u32 += (gu_k + 31) // 32
                seen_shared_sign = True
            if int(gu_rec.get("rot_out", 1)) > 1:
                signs_u32 += (2 * local_inter + 31) // 32
            if int(dn_rec.get("rot_in", 1)) > 1:
                signs_u32 += (local_inter + 31) // 32
            if int(dn_rec.get("rot_out", 1)) > 1:
                signs_u32 += (dn_n + 31) // 32
        total += stream_u32 * 4 + s_row_f32 * 4 + signs_u32 * 4 + (num_experts * 2 * FITQ2_DESC_BYTES)
    return total


def resolve_fitq2_source(
    snapshot: str | Path | None = None,
    *,
    world_size: int | None = None,
    num_layers: int = DS41_NUM_LAYERS,
    num_experts: int = 384,
    allow_partial: bool = False,
) -> Fitq2Source | None:
    """Resolve and verify a snapshot-local ``fitq2_experts/`` (or direct FITQ 2.0 checkpoint dir)."""
    if snapshot is None:
        return None

    base = Path(snapshot).expanduser().resolve()
    candidates = (base / FITQ2_SIDECAR_DIRNAME, base)
    for cand in candidates:
        mpath = cand / "fitq_manifest.json"
        if not mpath.is_file():
            continue
        if world_size is not None and world_size not in _SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"FITQ 2.0 sidecar {cand} supports world_size in {_SUPPORTED_WORLD_SIZES}, got {world_size}"
            )
        manifest = parse_and_verify_fitq2_manifest(mpath, allow_partial=allow_partial)
        meta = manifest["meta"]
        names_meta = meta.get("names") or {}
        tensors = manifest["tensors"]

        partial = meta.get("partial")
        if partial is not None:
            layers = tuple(int(x) for x in partial.get("layers", ()))
        else:
            layers = tuple(range(int(num_layers)))

        if not layers:
            raise ValueError(f"FITQ 2.0 manifest {mpath} contains no layers")

        e_count = int(meta.get("num_experts", num_experts))
        shards = meta.get("shards") or []
        referenced_shards: set[int] = set()
        for layer in layers:
            for e in range(e_count):
                for proj in ("gate_up", "down"):
                    tname = _expert_tensor_name(names_meta, layer, e, proj)
                    rec = tensors.get(tname)
                    if rec is None:
                        raise ValueError(f"FITQ 2.0 sidecar {cand} missing expected expert tensor {tname!r}")
                    if "shard" in rec:
                        referenced_shards.add(int(rec["shard"]))
                    for sign_field in ("sign_in", "sign_out"):
                        sign_key = rec.get(sign_field)
                        if sign_key:
                            srec = tensors.get(sign_key)
                            if srec is None:
                                raise ValueError(
                                    f"FITQ 2.0 sidecar {cand} missing referenced {sign_field} tensor {sign_key!r}"
                                )
                            if "shard" in srec:
                                referenced_shards.add(int(srec["shard"]))

        for sidx in sorted(referenced_shards):
            if not (0 <= sidx < len(shards)):
                raise ValueError(
                    f"FITQ 2.0 sidecar {cand} references out-of-range shard index {sidx} (shards={len(shards)})"
                )
            sp = cand / str(shards[sidx]["file"])
            if not sp.is_file():
                raise FileNotFoundError(f"FITQ 2.0 sidecar {cand} missing shard file {sp.name}")

        eff_world = 1 if world_size is None else int(world_size)
        per_rank_bytes = _estimate_fitq2_routed_bytes(
            manifest, layers=layers, num_experts=e_count, world_size=eff_world
        )
        total_bytes = per_rank_bytes * eff_world
        return Fitq2Source(
            root_dir=cand,
            manifest_path=mpath,
            layers=layers,
            num_experts=e_count,
            a8_block_size=int(meta.get("a8_block_size") or 128),
            weights_sha256=str(meta.get("weights_sha256", "")),
            manifest_signature=str(meta.get("signature", "")),
            total_sidecar_bytes=total_bytes,
            target_world_size=world_size,
            is_partial=partial is not None,
        )
    return None


class _ShardReader:
    """Lazy multi-shard reader over the core ``safetensors`` dependency."""

    def __init__(self, root_dir: Path, shards: Sequence[Mapping[str, Any]]):
        self._root_dir = root_dir
        self._shard_files = [root_dir / str(s["file"]) for s in shards]
        self._handles: dict[int, Any] = {}

    def __enter__(self) -> "_ShardReader":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        for h in self._handles.values():
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        self._handles.clear()

    def get_numpy(self, shard_idx: int, tensor_name: str) -> np.ndarray:
        from safetensors import safe_open

        path = self._shard_files[shard_idx]
        if shard_idx not in self._handles:
            h = safe_open(str(path), framework="numpy")
            h.__enter__()
            self._handles[shard_idx] = h
        return np.array(self._handles[shard_idx].get_tensor(tensor_name), copy=False)


def _verify_tensor_parts_sha256(
    expected_hex: str | None,
    parts_arrays: Mapping[str, np.ndarray],
    tensor_name: str,
) -> None:
    if not expected_hex:
        return
    h = hashlib.sha256()
    for part_name in sorted(parts_arrays.keys()):
        arr = np.ascontiguousarray(parts_arrays[part_name])
        h.update(arr.tobytes())
    got = h.hexdigest()
    if got != expected_hex:
        raise ValueError(
            f"FITQ 2.0 tensor SHA-256 mismatch for {tensor_name!r}: computed={got}, expected={expected_hex}"
        )


def _plain8_u8_to_input_major_tiles(u8_nk: np.ndarray) -> np.ndarray:
    """Repack [N, K] uint8 matrix into input-major [K/16, N/16, 64] uint32 tile words."""
    n, k = u8_nk.shape
    if n % 16 != 0 or k % 16 != 0:
        raise ValueError(f"plain8 matrix must have dimensions divisible by 16, got {(n, k)}")
    # [N/16, 16, K/16, 16] -> [K/16, N/16, 16, 16] -> [K/16, N/16, 64] uint32
    tiles = np.ascontiguousarray(
        u8_nk.reshape(n // 16, 16, k // 16, 16).transpose(2, 0, 1, 3)
    )
    return tiles.view(np.uint32).reshape(k // 16, n // 16, 64)


def pack_fitq2_layer_numpy(
    source: Fitq2Source,
    *,
    layer: int,
    rank: int,
    world_size: int,
    hidden_size: int = 5120,
    global_intermediate_size: int = 2304,
    num_experts: int | None = None,
    verify_sha256: bool = True,
) -> Fitq2LayerSlabsNumpy:
    """Load, verify, TP-slice, and pack one DeepSeek-V4.1 layer's FITQ 2.0 experts into flat slabs."""
    if world_size not in _SUPPORTED_WORLD_SIZES:
        raise ValueError(f"FITQ 2.0 supports world_size in {_SUPPORTED_WORLD_SIZES}, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"invalid TP rank {rank} for world_size={world_size}")
    if global_intermediate_size % world_size != 0:
        raise ValueError(
            f"global_intermediate_size={global_intermediate_size} not divisible by world_size={world_size}"
        )
    local_inter = global_intermediate_size // world_size
    if hidden_size % 128 != 0 or local_inter % 128 != 0:
        raise ValueError(
            f"FITQ 2.0 kernel requires hidden_size ({hidden_size}) and local_inter ({local_inter}) divisible by 128"
        )

    manifest = parse_and_verify_fitq2_manifest(source.manifest_path, allow_partial=source.is_partial)
    meta = manifest["meta"]
    names_meta = meta.get("names") or {}
    tensors = manifest["tensors"]
    tensor_sha = meta.get("tensor_sha256") or {}
    e_count = int(source.num_experts if num_experts is None else num_experts)

    half_tiles = global_intermediate_size // 16
    local_tiles = local_inter // 16
    t0 = rank * local_tiles
    t1 = t0 + local_tiles
    r0 = rank * local_inter
    r1 = r0 + local_inter
    sw0 = r0 // 32
    sw1 = r1 // 32
    half_sw = global_intermediate_size // 32

    stream_chunks: list[np.ndarray] = []
    s_row_chunks: list[np.ndarray] = []
    signs_chunks: list[np.ndarray] = []
    descs = np.zeros((e_count * 2, FITQ2_DESC_BYTES), dtype=np.uint8)

    stream_cursor_u32 = 0
    s_row_cursor = 0
    signs_cursor_u32 = 0
    sign_key_offsets: dict[str, int] = {}

    gate_up_rot_in_log2: int | None = None
    gate_up_in_signs_offset: int = -1

    def _append_stream(arr_u32: np.ndarray) -> int:
        nonlocal stream_cursor_u32
        flat = np.ascontiguousarray(arr_u32, dtype=np.uint32).reshape(-1)
        off = stream_cursor_u32
        stream_chunks.append(flat)
        stream_cursor_u32 += int(flat.size)
        pad = _align_u32_64(stream_cursor_u32) - stream_cursor_u32
        if pad:
            stream_chunks.append(np.zeros((pad,), dtype=np.uint32))
            stream_cursor_u32 += pad
        return off

    def _append_s_row(arr_f32: np.ndarray) -> int:
        nonlocal s_row_cursor
        flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
        off = s_row_cursor
        s_row_chunks.append(flat)
        s_row_cursor += int(flat.size)
        return off

    def _append_signs(arr_u32: np.ndarray) -> int:
        nonlocal signs_cursor_u32
        flat = np.ascontiguousarray(arr_u32, dtype=np.uint32).reshape(-1)
        off = signs_cursor_u32
        signs_chunks.append(flat)
        signs_cursor_u32 += int(flat.size)
        return off

    sign_cache: dict[str, np.ndarray] = {}
    dn_in_offsets: dict[str, int] = {}

    with _ShardReader(source.root_dir, meta["shards"]) as reader:
        def _load_sign_vector(sign_key: str) -> np.ndarray:
            cached = sign_cache.get(sign_key)
            if cached is not None:
                return cached
            srec = tensors[sign_key]
            if srec.get("kind") != "signs":
                raise ValueError(f"sign tensor {sign_key!r} has unexpected kind={srec.get('kind')!r}")
            bits = reader.get_numpy(int(srec["shard"]), str(srec["parts"]["bits"])).astype(np.uint32, copy=False)
            if verify_sha256:
                _verify_tensor_parts_sha256(tensor_sha.get(sign_key), {"bits": bits}, sign_key)
            sign_cache[sign_key] = bits
            return bits

        for e in range(e_count):
            # --- 1. gate_up ([2 * I_global, H] -> local [2 * I_local, H]) ---
            gu_name = _expert_tensor_name(names_meta, layer, e, "gate_up")
            gu_rec = tensors[gu_name]
            gu_shape = tuple(int(x) for x in gu_rec["shape"])
            if gu_shape != (2 * global_intermediate_size, hidden_size):
                raise ValueError(
                    f"{gu_name}: expected shape {(2 * global_intermediate_size, hidden_size)}, got {gu_shape}"
                )
            gu_shard = int(gu_rec["shard"])
            gu_parts_loaded: dict[str, np.ndarray] = {}
            gu_s_row_full = reader.get_numpy(gu_shard, str(gu_rec["parts"]["s_row"])).astype(np.float32, copy=False)
            gu_parts_loaded["s_row"] = gu_s_row_full

            spec_gu = _fitq2_routed_export_spec(gu_rec, gu_name)
            if gu_rec["kind"] == "plain8":
                gu_u8 = reader.get_numpy(gu_shard, str(gu_rec["parts"]["u8"])).astype(np.uint8, copy=False)
                gu_parts_loaded["u8"] = gu_u8
                gu_tiles_full = _plain8_u8_to_input_major_tiles(gu_u8)
                gu_unit = 1.0
            else:
                gu_tiles_full = reader.get_numpy(gu_shard, str(gu_rec["parts"]["streams"])).astype(
                    np.uint32, copy=False
                )
                gu_parts_loaded["streams"] = gu_tiles_full
                gu_unit = float(np.float32(gu_rec["unit"]))

            gu_rot_in = int(gu_rec.get("rot_in", 1))
            gu_rot_out = int(gu_rec.get("rot_out", 1))
            if gu_rot_out not in (1, 128):
                raise ValueError(f"{gu_name}: unsupported rot_out={gu_rot_out} (expected 1 or 128)")
            if gu_rot_in > 1024 or not _is_power_of_two(gu_rot_in) or hidden_size % gu_rot_in != 0:
                raise ValueError(
                    f"{gu_name}: unsupported rot_in={gu_rot_in} for hidden_size={hidden_size}"
                )

            gu_out_signs_full: np.ndarray | None = None
            if gu_rot_out > 1:
                gu_out_signs_full = reader.get_numpy(gu_shard, str(gu_rec["parts"]["out_signs"])).astype(
                    np.uint32, copy=False
                )
                gu_parts_loaded["out_signs"] = gu_out_signs_full

            if verify_sha256:
                _verify_tensor_parts_sha256(tensor_sha.get(gu_name), gu_parts_loaded, gu_name)

            # Row-shard gate_up per half (w1 = 0..I_global-1, w3 = I_global..2*I_global-1).
            if world_size == 1:
                gu_tiles_local = gu_tiles_full
                gu_s_row_local = gu_s_row_full
                gu_out_signs_local = gu_out_signs_full
            else:
                gu_tiles_local = np.concatenate(
                    (
                        gu_tiles_full[:, t0:t1, :],
                        gu_tiles_full[:, half_tiles + t0 : half_tiles + t1, :],
                    ),
                    axis=1,
                )
                gu_s_row_local = np.concatenate(
                    (gu_s_row_full[r0:r1], gu_s_row_full[global_intermediate_size + r0 : global_intermediate_size + r1]),
                    axis=0,
                )
                if gu_out_signs_full is not None:
                    gu_out_signs_local = np.concatenate(
                        (
                            gu_out_signs_full[sw0:sw1],
                            gu_out_signs_full[half_sw + sw0 : half_sw + sw1],
                        ),
                        axis=0,
                    )
                else:
                    gu_out_signs_local = None

            gu_in_sign_key = gu_rec.get("sign_in")
            gu_flags = 0
            if spec_gu.needs_xor80:
                gu_flags |= FLAG_SIGNED_XOR80
            if gu_rot_in > 1:
                if not gu_in_sign_key:
                    raise ValueError(f"{gu_name}: rot_in={gu_rot_in} requires sign_in")
                if gu_in_sign_key not in sign_key_offsets:
                    sign_key_offsets[gu_in_sign_key] = _append_signs(_load_sign_vector(gu_in_sign_key))
                gu_in_off = sign_key_offsets[gu_in_sign_key]
                gu_flags |= FLAG_HAS_IN_SIGNS
            else:
                gu_in_off = 0

            gu_rot_in_l2 = _log2_exact(gu_rot_in)
            if gate_up_rot_in_log2 is None:
                gate_up_rot_in_log2 = gu_rot_in_l2
                gate_up_in_signs_offset = gu_in_off if (gu_flags & FLAG_HAS_IN_SIGNS) else -1
            elif gate_up_rot_in_log2 != gu_rot_in_l2 or (
                (gu_flags & FLAG_HAS_IN_SIGNS) and gate_up_in_signs_offset != gu_in_off
            ):
                raise ValueError(
                    f"{gu_name}: layer {layer} gate_up experts must share one rot_in and sign_in vector"
                )

            gu_out_off = 0
            if gu_out_signs_local is not None:
                gu_out_off = _append_signs(gu_out_signs_local)
                gu_flags |= FLAG_HAS_OUT_SIGNS

            gu_stream_off = _append_stream(gu_tiles_local)
            gu_srow_off = _append_s_row(gu_s_row_local)
            gu_centre_eff = float(spec_gu.centre - 128.0) if spec_gu.needs_xor80 else float(spec_gu.centre)
            descs[2 * e + 0, :] = np.frombuffer(
                FITQ2_DESC_STRUCT.pack(
                    gu_stream_off,
                    gu_srow_off,
                    gu_out_off,
                    gu_in_off,
                    gu_unit,
                    gu_centre_eff,
                    spec_gu.code_id,
                    gu_rot_in_l2,
                    _log2_exact(gu_rot_out),
                    gu_flags,
                ),
                dtype=np.uint8,
            )

            # --- 2. down ([H, I_global] -> local [H, I_local]) ---
            dn_name = _expert_tensor_name(names_meta, layer, e, "down")
            dn_rec = tensors[dn_name]
            dn_shape = tuple(int(x) for x in dn_rec["shape"])
            if dn_shape != (hidden_size, global_intermediate_size):
                raise ValueError(
                    f"{dn_name}: expected shape {(hidden_size, global_intermediate_size)}, got {dn_shape}"
                )
            dn_shard = int(dn_rec["shard"])
            dn_parts_loaded: dict[str, np.ndarray] = {}
            dn_s_row_full = reader.get_numpy(dn_shard, str(dn_rec["parts"]["s_row"])).astype(np.float32, copy=False)
            dn_parts_loaded["s_row"] = dn_s_row_full

            spec_dn = _fitq2_routed_export_spec(dn_rec, dn_name)
            if dn_rec["kind"] == "plain8":
                dn_u8 = reader.get_numpy(dn_shard, str(dn_rec["parts"]["u8"])).astype(np.uint8, copy=False)
                dn_parts_loaded["u8"] = dn_u8
                dn_tiles_full = _plain8_u8_to_input_major_tiles(dn_u8)
                dn_unit = 1.0
            else:
                dn_tiles_full = reader.get_numpy(dn_shard, str(dn_rec["parts"]["streams"])).astype(
                    np.uint32, copy=False
                )
                dn_parts_loaded["streams"] = dn_tiles_full
                dn_unit = float(np.float32(dn_rec["unit"]))

            dn_rot_in = int(dn_rec.get("rot_in", 1))
            dn_rot_out = int(dn_rec.get("rot_out", 1))
            if dn_rot_in not in (1, 128) or dn_rot_out not in (1, 128):
                raise ValueError(
                    f"{dn_name}: unsupported down rotations rot_in={dn_rot_in}, rot_out={dn_rot_out} (expected 1 or 128)"
                )
            if local_inter % dn_rot_in != 0:
                raise ValueError(
                    f"{dn_name}: local_inter={local_inter} not divisible by down rot_in={dn_rot_in}"
                )

            dn_out_signs_full: np.ndarray | None = None
            if dn_rot_out > 1:
                dn_out_signs_full = reader.get_numpy(dn_shard, str(dn_rec["parts"]["out_signs"])).astype(
                    np.uint32, copy=False
                )
                dn_parts_loaded["out_signs"] = dn_out_signs_full

            if verify_sha256:
                _verify_tensor_parts_sha256(tensor_sha.get(dn_name), dn_parts_loaded, dn_name)

            # Column-shard down contiguously along K tiles [t0:t1, :, :] and slice sign_in [sw0:sw1].
            dn_tiles_local = dn_tiles_full[t0:t1, :, :] if world_size > 1 else dn_tiles_full
            dn_flags = 0
            if spec_dn.needs_xor80:
                dn_flags |= FLAG_SIGNED_XOR80

            dn_in_off = 0
            if dn_rot_in > 1:
                dn_in_sign_key = dn_rec.get("sign_in")
                if not dn_in_sign_key:
                    raise ValueError(f"{dn_name}: rot_in={dn_rot_in} requires sign_in")
                dn_in_off = dn_in_offsets.get(dn_in_sign_key)
                if dn_in_off is None:
                    dn_in_signs_full = _load_sign_vector(dn_in_sign_key)
                    dn_in_signs_local = dn_in_signs_full[sw0:sw1] if world_size > 1 else dn_in_signs_full
                    dn_in_off = _append_signs(dn_in_signs_local)
                    dn_in_offsets[dn_in_sign_key] = dn_in_off
                dn_flags |= FLAG_HAS_IN_SIGNS

            dn_out_off = 0
            if dn_out_signs_full is not None:
                dn_out_off = _append_signs(dn_out_signs_full)
                dn_flags |= FLAG_HAS_OUT_SIGNS

            dn_stream_off = _append_stream(dn_tiles_local)
            dn_srow_off = _append_s_row(dn_s_row_full)
            dn_centre_eff = float(spec_dn.centre - 128.0) if spec_dn.needs_xor80 else float(spec_dn.centre)
            descs[2 * e + 1, :] = np.frombuffer(
                FITQ2_DESC_STRUCT.pack(
                    dn_stream_off,
                    dn_srow_off,
                    dn_out_off,
                    dn_in_off,
                    dn_unit,
                    dn_centre_eff,
                    spec_dn.code_id,
                    _log2_exact(dn_rot_in),
                    _log2_exact(dn_rot_out),
                    dn_flags,
                ),
                dtype=np.uint8,
            )

    stream_slab = np.concatenate(stream_chunks) if stream_chunks else np.zeros((64,), dtype=np.uint32)
    stream_chunks.clear()
    s_row_slab = np.concatenate(s_row_chunks) if s_row_chunks else np.zeros((1,), dtype=np.float32)
    s_row_chunks.clear()
    signs_slab = np.concatenate(signs_chunks) if signs_chunks else np.zeros((1,), dtype=np.uint32)
    signs_chunks.clear()

    return Fitq2LayerSlabsNumpy(
        layer=layer,
        rank=rank,
        world_size=world_size,
        num_experts=e_count,
        hidden_size=hidden_size,
        local_intermediate_size=local_inter,
        gate_up_rot_in_log2=0 if gate_up_rot_in_log2 is None else gate_up_rot_in_log2,
        gate_up_in_signs_offset=gate_up_in_signs_offset,
        stream_slab=stream_slab,
        s_row_slab=s_row_slab,
        signs_slab=signs_slab,
        descs=descs,
    )


def load_ds41_fitq2_experts(
    source: Fitq2Source,
    *,
    layer: int,
    rank: int,
    world_size: int,
    hidden_size: int,
    global_intermediate_size: int,
    num_experts: int,
    top_k: int,
    swiglu_limit: float,
    device,
    use_a16_decode: bool = False,
    verify_sha256: bool = True,
    kernel_cache: str | Path = "",
) -> Fitq2PreparedExperts:
    """Load one DS41 layer's FITQ 2.0 routed experts into CoreStorage persistent slabs."""
    import torch
    from ignition.preparation.persistent import persistent_empty
    from ignition.preparation.tensor_metadata import record_numeric_tensor
    from .trellismx import release_integrated_page_cache

    slabs = pack_fitq2_layer_numpy(
        source,
        layer=layer,
        rank=rank,
        world_size=world_size,
        hidden_size=hidden_size,
        global_intermediate_size=global_intermediate_size,
        num_experts=num_experts,
        verify_sha256=verify_sha256,
    )

    gate_up_rot_in_log2 = slabs.gate_up_rot_in_log2
    gate_up_in_signs_offset = slabs.gate_up_in_signs_offset

    # Copy CPU slabs directly into CoreStorage persistent destinations so PyTorch's CUDA
    # caching allocator never retains variable-sized ~2.3 GiB per-layer transient buffers.
    stream_cpu = torch.from_numpy(slabs.stream_slab.view(np.int32))
    stream_dev = persistent_empty(stream_cpu.shape, stream_cpu.dtype, device).copy_(stream_cpu)
    del stream_cpu

    s_row_cpu = torch.from_numpy(slabs.s_row_slab)
    s_row_dev = persistent_empty(s_row_cpu.shape, s_row_cpu.dtype, device).copy_(s_row_cpu)
    del s_row_cpu

    signs_cpu = torch.from_numpy(slabs.signs_slab.view(np.int32))
    signs_dev = persistent_empty(signs_cpu.shape, signs_cpu.dtype, device).copy_(signs_cpu)
    del signs_cpu

    descs_cpu = torch.from_numpy(slabs.descs)
    descs_dev = persistent_empty(descs_cpu.shape, descs_cpu.dtype, device).copy_(descs_cpu)
    del descs_cpu, slabs

    for t in (stream_dev, s_row_dev, signs_dev, descs_dev):
        record_numeric_tensor(t)

    # Drop clean page cache and any small transient CUDA allocations on unified-memory GPUs (GB10).
    manifest = parse_and_verify_fitq2_manifest(source.manifest_path, allow_partial=source.is_partial)
    meta = manifest["meta"]
    names_meta = meta.get("names") or {}
    tensors = manifest["tensors"]
    shards = meta.get("shards") or []
    used_shards: set[int] = set()
    for e in range(num_experts):
        for proj in ("gate_up", "down"):
            rec = tensors.get(_expert_tensor_name(names_meta, layer, e, proj)) or {}
            if "shard" in rec:
                used_shards.add(int(rec["shard"]))
            for sign_field in ("sign_in", "sign_out"):
                skey = rec.get(sign_field)
                srec = tensors.get(skey) if skey else None
                if isinstance(srec, Mapping) and "shard" in srec:
                    used_shards.add(int(srec["shard"]))
    shard_paths = tuple(
        source.root_dir / str(shards[sidx]["file"]) for sidx in sorted(used_shards)
    )
    if layer == DS41_NUM_LAYERS - 1:
        _MANIFEST_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    release_integrated_page_cache(shard_paths, device=device)

    return Fitq2PreparedExperts(
        layer=layer,
        rank=rank,
        world_size=world_size,
        num_experts=num_experts,
        hidden_size=hidden_size,
        local_intermediate_size=global_intermediate_size // world_size,
        top_k=top_k,
        swiglu_limit=float(swiglu_limit),
        gate_up_rot_in_log2=gate_up_rot_in_log2,
        gate_up_in_signs_offset=gate_up_in_signs_offset,
        stream_slab=stream_dev,
        s_row_slab=s_row_dev,
        signs_slab=signs_dev,
        descs=descs_dev,
        use_a16_decode=bool(use_a16_decode),
        sidecar_weights_sha256=source.weights_sha256,
        kernel_cache=str(Path(kernel_cache).resolve()) if kernel_cache else "",
    )


