# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ExLlamaV3 MUL1 checkpoint preflight and resident-byte accounting for Hy4.1-flash.

The published checkpoint stores every routed-expert layer as a single K=4 MUL1
trellis and every dense projection as a K=5 or K=6 trellis that preparation
dequantizes to MXFP8. ``kv_b_proj`` and the small indexer projections remain
FP16/FP32. Preparation of this architecture is designed, not implemented; this
module validates the quantization metadata and shard headers fail-closed and
reports the resident device bytes a recipe would need.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import numbers
from pathlib import Path
import re

from hyperflare_recipes.parameters import mxfp8_packed_bytes

__all__ = [
    "DEQUANT_CACHE",
    "EXL3_HADAMARD_BLOCK_SIZE",
    "EXL3_DENSE_BITS",
    "EXL3_EXPERT_BITS",
    "EXL3_MUL1_SENTINEL",
    "Hy41Exl3Bytes",
    "estimate_exl3_checkpoint_bytes",
    "Exl3DequantCache",
    "dequantize_mul1_linear",
    "dequantize_mul1_tiles",
    "exl3_bits_from_tile_i16",
    "expected_exl3_linear_shape",
    "hadamard_128_matrix",
    "inspect_dense_trellis_bits",
    "inspect_exl3_layer_bits",
    "is_exl3_quantization",
    "load_exl3_mul1_experts",
    "mul1_codebook_lut",
    "quantize_mul1_to_mxfp4_blocks",
    "quantize_mul1_to_mxfp8_blocks",
    "quantize_mul1_to_nvfp4_blocks",
    "validate_exl3_quantization",
    "validate_mul1_sentinel",
]

EXL3_MUL1_SENTINEL = 0x83DCD12D
EXL3_HADAMARD_BLOCK_SIZE = 128
EXL3_SLOT_CHANNELS = 32
EXL3_EXPERT_BITS: tuple[int | float, ...] = (1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
EXL3_DENSE_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)

_EXPERT_TRELLIS_RE = re.compile(
    r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.trellis"
)


def is_exl3_quantization(quant: object) -> bool:
    """Return whether a checkpoint ``quantization_config`` declares EXL3 weights."""
    return isinstance(quant, dict) and quant.get("quant_method") == "exl3"


def _normalize_bits(bits: object, *, allowed: tuple[int | float, ...]) -> int | float:
    if isinstance(bits, bool) or not isinstance(bits, numbers.Real):
        raise ValueError(f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}")
    value = float(bits)
    if not math.isfinite(value) or value * 2 != int(value * 2):
        raise ValueError(f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}")
    half = int(value * 2)
    canonical: int | float = half // 2 if half % 2 == 0 else half / 2.0
    if not any(type(v) is type(canonical) and v == canonical for v in allowed):
        raise ValueError(f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}")
    return canonical


def exl3_bits_from_tile_i16(
    tile_i16: int, *, allowed: tuple[int | float, ...] = EXL3_DENSE_BITS, name: str = "EXL3 trellis"
) -> int | float:
    """Decode the canonical bitrate from a trellis tile width (``8 * half_bits``)."""
    if isinstance(tile_i16, bool) or tile_i16 <= 0 or tile_i16 % 8 != 0:
        raise ValueError(f"{name}: invalid tile width {tile_i16}; expected a positive multiple of 8")
    half = tile_i16 // 8
    canonical: int | float = half // 2 if half % 2 == 0 else half / 2.0
    if not any(type(v) is type(canonical) and v == canonical for v in allowed):
        raise ValueError(
            f"{name}: unsupported EXL3 MUL1 bitrate K{canonical} (tile width {tile_i16}); "
            f"expected one of {allowed}"
        )
    return canonical


def validate_exl3_quantization(quant: object) -> None:
    """Validate Hy4.1-flash EXL3 checkpoint quantization metadata fail-closed."""
    if not is_exl3_quantization(quant):
        raise ValueError("expected EXL3 quantization_config with quant_method='exl3'")
    assert isinstance(quant, dict)
    codebook = str(quant.get("codebook", "")).strip().lower()
    if codebook != "mul1":
        raise ValueError(f"Hy4.1-flash EXL3 requires codebook='mul1'; got {quant.get('codebook')!r}")
    if quant.get("out_scales") not in (None, "always", "never", "auto"):
        raise ValueError(f"unsupported Hy4.1-flash EXL3 out_scales setting: {quant.get('out_scales')!r}")
    if quant.get("bits") not in (None, 4):
        raise ValueError("Hy4.1-flash EXL3 checkpoint requires routed-expert bits=4")
    for key in ("bits", "head_bits", "vision_bits", "avg_bits", "mtp_bits"):
        if quant.get(key) is not None:
            allowed = EXL3_EXPERT_BITS if key == "bits" else EXL3_DENSE_BITS
            _normalize_bits(quant[key], allowed=allowed)


@dataclass(frozen=True)
class Hy41Exl3Bytes:
    """Resident device byte breakdown of an EXL3 MUL1 Hy4.1-flash checkpoint."""

    routed_experts_bytes: int
    dense_backbone_bytes: int
    dense_head_bytes: int
    engram_table_bytes: int
    engr_head_bytes: int
    vision_bytes: int
    expert_scale_bytes: int
    layer_expert_bits: tuple[int | float, ...]

    @property
    def device_bytes_no_vision(self) -> int:
        """Weights held in device VRAM with the vision tower omitted and the Engram host table in RAM."""
        return (
            self.routed_experts_bytes
            + self.expert_scale_bytes
            + self.dense_backbone_bytes
            + self.dense_head_bytes
            + self.engr_head_bytes
        )

    @property
    def device_bytes(self) -> int:
        return self.device_bytes_no_vision + self.vision_bytes


def _expert_trellis_bytes(hidden: int, inter: int, experts: int, bits: int | float) -> int:
    doubled = int(bits * 2) if type(bits) is float else int(bits) * 2
    return 3 * experts * hidden * inter * doubled // 16


def _load_shard_metadata(root: Path) -> dict[str, tuple[str, tuple[int, ...]]] | None:
    """Return ``{tensor_name: (dtype, shape)}`` for every locally present shard."""
    from safetensors import SafetensorError, safe_open

    index_path = root / "model.safetensors.index.json"
    single_path = root / "model.safetensors"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text()).get("weight_map")
        if not isinstance(weight_map, dict):
            return None
        grouped: dict[Path, list[str]] = {}
        for key, shard in weight_map.items():
            if isinstance(key, str) and isinstance(shard, str):
                path = root / shard
                if path.is_file():
                    grouped.setdefault(path, []).append(key)
        if not grouped:
            return None
        result: dict[str, tuple[str, tuple[int, ...]]] = {}
        for path, keys in grouped.items():
            try:
                handle = safe_open(str(path), framework="pt", device="cpu")
            except (SafetensorError, OSError) as exc:
                raise ValueError(f"failed to open EXL3 safetensors shard {path.name}: {exc}") from exc
            with handle:
                for key in keys:
                    info = handle.get_slice(key)
                    result[key] = (info.get_dtype(), tuple(int(d) for d in info.get_shape()))
        return result
    if single_path.is_file():
        try:
            handle = safe_open(str(single_path), framework="pt", device="cpu")
        except (SafetensorError, OSError) as exc:
            raise ValueError(f"failed to open EXL3 safetensors file {single_path.name}: {exc}") from exc
        with handle as fh:
            return {
                key: (fh.get_slice(key).get_dtype(), tuple(int(d) for d in fh.get_slice(key).get_shape()))
                for key in fh.keys()
            }
    return None


def inspect_exl3_layer_bits(
    metadata, *, hidden_size: int | None = None, intermediate_size: int | None = None
) -> tuple[int | float | None, ...] | None:
    """Return per-layer routed-expert EXL3 bitrates read from locally present shard headers.

    Returns ``None`` when no shard holding routed-expert trellis tensors is
    present locally. Raises ``ValueError`` on a missing MoE layer trellis, a
    mixed bitrate within a layer, wrong tile geometry, a non-``I16`` trellis,
    or a ``mul1`` sentinel that is not ``0x83DCD12D``.
    """
    from .config import TEXT_GEOMETRY

    latent = int(TEXT_GEOMETRY["routed_expert_hidden_size"] if hidden_size is None else hidden_size)
    inter = int(TEXT_GEOMETRY["moe_intermediate_size"] if intermediate_size is None else intermediate_size)
    layers = int(TEXT_GEOMETRY["num_hidden_layers"])
    experts = int(TEXT_GEOMETRY["n_routed_experts"])
    root = Path(metadata)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text()).get("weight_map")
        if not isinstance(weight_map, dict):
            return None
    else:
        weight_map = None
    metadata_map = _load_shard_metadata(root)
    if metadata_map is None:
        return None
    hidden_tiles, inter_tiles = latent // 16, inter // 16
    layer_bits: list[int | float | None] = [None] * layers
    sentinel_targets: set[str] = set()
    present = False
    for key, (dtype, shape) in metadata_map.items():
        match = _EXPERT_TRELLIS_RE.fullmatch(key)
        if match is None:
            continue
        present = True
        layer, expert, proj = int(match.group(1)), int(match.group(2)), match.group(3)
        if not 0 <= layer < layers or not 0 <= expert < experts:
            raise ValueError(f"{key}: routed-expert index out of range")
        if dtype != "I16":
            raise ValueError(f"{key}: expected I16 EXL3 trellis dtype, got {dtype}")
        if len(shape) != 3:
            raise ValueError(f"{key}: expected 3D EXL3 trellis shape, got {shape}")
        expected_grid = (hidden_tiles, inter_tiles) if proj in ("gate", "up") else (inter_tiles, hidden_tiles)
        if (shape[0], shape[1]) != expected_grid:
            raise ValueError(f"{key}: expected EXL3 tile grid {expected_grid}, got {(shape[0], shape[1])}")
        bits = exl3_bits_from_tile_i16(shape[2], allowed=EXL3_EXPERT_BITS, name=key)
        if layer_bits[layer] is None:
            layer_bits[layer] = bits
        elif layer_bits[layer] != bits:
            raise ValueError(
                f"layers.{layer}: mixed-bitrate EXL3 routed expert layer is unsupported "
                f"(found K{layer_bits[layer]} and K{bits} at {key})"
            )
        sentinel_targets.add(f"{key[:-len('.trellis')]}.mul1")
    if not present:
        return None
    for layer in range(1, layers):
        if layer_bits[layer] is None:
            raise ValueError(f"layers.{layer}: missing routed-expert EXL3 trellis tensors")
    if layer_bits[0] is not None:
        raise ValueError("layers.0: dense layer must not carry routed-expert trellis tensors")
    if weight_map is not None:
        import torch
        from safetensors import safe_open

        by_shard: dict[Path, list[str]] = {}
        for target in sentinel_targets:
            key = target[:-len(".mul1")] + ".trellis"
            by_shard.setdefault(root / weight_map[key], []).append(target)
        for path, targets in by_shard.items():
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                for target in targets:
                    tensor = handle.get_tensor(target)
                    if tensor.numel() != 1 or tensor.dtype not in (torch.int32, torch.int64):
                        raise ValueError(f"{target}: expected integer scalar mul1 sentinel")
                    if int(tensor.item()) & 0xFFFFFFFF != EXL3_MUL1_SENTINEL:
                        raise ValueError(
                            f"{target}: expected EXL3 MUL1 sentinel {EXL3_MUL1_SENTINEL:#010x}, "
                            f"got {int(tensor.item()) & 0xFFFFFFFF:#010x}"
                        )
    return tuple(layer_bits)


def inspect_dense_trellis_bits(metadata) -> dict[str, int | float]:
    """Return dense EXL3 trellis bitrates keyed by tensor name for locally present shards."""
    metadata_map = _load_shard_metadata(Path(metadata))
    if metadata_map is None:
        return {}
    result: dict[str, int | float] = {}
    for key, (dtype, shape) in metadata_map.items():
        if not key.endswith(".trellis") or _EXPERT_TRELLIS_RE.fullmatch(key) is not None:
            continue
        if dtype != "I16" or len(shape) != 3:
            raise ValueError(f"{key}: expected 3D int16 dense EXL3 trellis, got {dtype} {shape}")
        result[key] = exl3_bits_from_tile_i16(shape[2], allowed=EXL3_DENSE_BITS, name=key)
    return result


_DTYPE_BYTES = {"I32": 4, "I16": 2, "I64": 8, "F16": 2, "F32": 4, "BF16": 2, "U8": 1, "F8_E4M3": 1}

# Published Engram table (`ngram_embedding.safetensors`): K=4 MUL1 trellis with
# 25 int16 per 96-dim row (6 tiles x 16). The table file header carries
# `format=exl3_ngram_trellis`, `K=4`, `codebook=mul1`, `row_dim=96`.
ENGRAM_TRELLIS_ROW_WIDTH = 25


def _engram_table_bytes(root: Path) -> int:
    from safetensors import safe_open, SafetensorError

    from .config import (ENGRAM_TABLE_FILE, ENGRAM_TABLE_HEAD_DIM, ENGRAM_TABLE_ORDERS,
                         ENGRAM_WEIGHT_LAYERS)

    path = root / ENGRAM_TABLE_FILE
    if not path.is_file():
        return 0
    try:
        handle = safe_open(str(path), framework="pt", device="cpu")
    except (SafetensorError, OSError) as exc:
        raise ValueError(f"failed to open Hy4.1-flash Engram table {path.name}: {exc}") from exc
    with handle:
        metadata = handle.metadata() or {}
        if (metadata.get("format") != "exl3_ngram_trellis" or metadata.get("K") != "4"
                or metadata.get("codebook") != "mul1" or int(metadata.get("row_dim", 0)) != ENGRAM_TABLE_HEAD_DIM):
            raise ValueError("Hy4.1-flash Engram table requires the K=4 MUL1 96-dim trellis format")
        row_width = None
        for key in handle.keys():
            if key.endswith(".trellis"):
                row_width = int(handle.get_slice(key).get_shape()[1])
                break
    if row_width != ENGRAM_TRELLIS_ROW_WIDTH:
        raise ValueError(f"Hy4.1-flash Engram trellis row width {row_width} != {ENGRAM_TRELLIS_ROW_WIDTH}")
    text = json.loads((root / "config.json").read_text())["text_config"]
    total = 0
    for layer in ENGRAM_WEIGHT_LAYERS:
        sizes = text["engram_layer_head_vocab_sizes"][str(layer + 1)]
        if len(sizes) != ENGRAM_TABLE_ORDERS:
            raise ValueError("Hy4.1-flash Engram table requires one head-size list per n-gram order")
        total += sum(int(size) for order in sizes for size in order)
    return total * row_width * 2


def estimate_exl3_checkpoint_bytes(metadata, config: dict, *, include_vision: bool = True) -> Hy41Exl3Bytes:
    """Compute resident device bytes for an EXL3 MUL1 Hy4.1-flash checkpoint.

    Routed experts keep their K=4 trellis bytes. Dense projections are charged
    at MXFP8 packed size because preparation dequantizes K=5/K=6 trellis values
    and re-quantizes to MXFP8; their ``suh``/``svh``/``mul1`` companions are
    transient. Non-trellis tensors (FP16 ``kv_b_proj``, indexer projections,
    norms, Engram head projections, hyper-connection tables) are charged at
    their stored dtype. The Engram host table is reported separately.
    """
    from .config import TEXT_GEOMETRY

    if not isinstance(config, dict):
        raise ValueError("Hy4.1-flash EXL3 estimate requires a configuration object")
    latent = int(TEXT_GEOMETRY["routed_expert_hidden_size"])
    inter = int(TEXT_GEOMETRY["moe_intermediate_size"])
    root = Path(metadata)
    layer_bits = inspect_exl3_layer_bits(root)
    if layer_bits is None:
        raise ValueError("Hy4.1-flash EXL3 estimate requires locally present checkpoint shards")
    experts = int(TEXT_GEOMETRY["n_routed_experts"])
    routed = sum(_expert_trellis_bytes(latent, inter, experts, bits) for bits in layer_bits[1:])
    # b12x retained MUL1 expert state per routed-expert layer, matching the
    # DeepSeek V4.1 EXL3 accounting: input/intermediate/output scale vectors
    # (6 x 1536 FP16 per expert, because latent == inter == 1536) plus the FP16
    # intermediate rotations ([E, 3*inter]).
    expert_scale = sum(
        experts * (3 * latent + 3 * inter) * 2 + experts * 3 * inter * 2
        for _bits in layer_bits[1:]
    )
    metadata_map = _load_shard_metadata(root)
    assert metadata_map is not None
    dense_backbone = dense_head = engr_head = vision = 0
    for key, (dtype, shape) in metadata_map.items():
        if _EXPERT_TRELLIS_RE.fullmatch(key) is not None:
            continue
        if key.endswith((".suh", ".svh", ".mul1")):
            continue
        if key.endswith(".trellis"):
            exl3_bits_from_tile_i16(shape[2], allowed=EXL3_DENSE_BITS, name=key)
            size = mxfp8_packed_bytes(shape[1] * 16, shape[0] * 16)
            if key.startswith("vit."):
                vision += size
            elif key.startswith("lm_head"):
                dense_head += size
            else:
                dense_backbone += size
            continue
        count = math.prod(shape) if shape else 1
        size = count * _DTYPE_BYTES.get(dtype, 0)
        if key.startswith("vit."):
            vision += size
        elif key.startswith("lm_head"):
            dense_head += size
        elif key.startswith("model.layers.") and ".engram_layer." in key:
            engr_head += size
        else:
            dense_backbone += size
    if not include_vision:
        vision = 0
    return Hy41Exl3Bytes(
        routed_experts_bytes=routed,
        dense_backbone_bytes=dense_backbone,
        dense_head_bytes=dense_head,
        engram_table_bytes=_engram_table_bytes(root),
        engr_head_bytes=engr_head,
        vision_bytes=vision,
        expert_scale_bytes=expert_scale,
        layer_expert_bits=tuple(bits for bits in layer_bits if bits is not None),
    )


# ---------------------------------------------------------------------------
# MUL1 ingestion: HMAC-free LUT decode, Hadamard rotation, MXFP8 re-quantization
# ---------------------------------------------------------------------------

_FP8_E4M3_MAX = 448.0
_FP4_E2M1_MAX = 6.0
# E2M1 magnitudes indexed by 3-bit code; midpoint order matches hardware RNE
# (ties go to the even code, as in cvt.rn.satfinite.e2m1x2.f32).
_FP4_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_FP4_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Per-block E4M3 scale search around amax / 6, matching the NVFP4 precedent in
# ``components/vocabulary.py::_quantize_nvfp4_blocks``. Evaluating 1.0 first
# guarantees every 16-element block achieves MSE <= round-to-nearest.
_NVFP4_SCALE_MULTIPLIERS = (
    1.0,
    0.65, 0.6875, 0.725, 0.7625, 0.80, 0.8375, 0.875, 0.9125, 0.95, 0.9875,
    1.025, 1.0625, 1.10, 1.1375, 1.175, 1.2125, 1.25, 1.2875, 1.325, 1.3625,
    1.40, 1.4375, 1.475, 1.5125, 1.55,
)


def _half_bits(bits: int | float) -> int:
    if type(bits) is int:
        return 2 * bits
    return int(bits * 2)


class Exl3DequantCache:
    """Loader-scoped helper tables (MUL1 LUT, H128, tile index maps)."""

    def __init__(self) -> None:
        import torch

        self._lut: dict[object, "torch.Tensor"] = {}
        self._had128: dict[object, "torch.Tensor"] = {}
        self._tiles: dict[object, tuple] = {}

    def clear(self) -> None:
        self._lut.clear()
        self._had128.clear()
        self._tiles.clear()


DEQUANT_CACHE = Exl3DequantCache()


def validate_mul1_sentinel(value, *, name: str) -> None:
    import torch

    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name}: expected scalar .mul1 sentinel, got shape {tuple(value.shape)}")
        if value.dtype not in (torch.int32, torch.uint32, torch.int64):
            raise TypeError(f"{name}: expected int32/uint32 .mul1 sentinel, got {value.dtype}")
        raw = int(value.item())
    elif isinstance(value, int) and not isinstance(value, bool):
        raw = int(value)
    else:
        raise TypeError(f"{name}: invalid .mul1 sentinel type {type(value).__name__}")
    masked = raw & 0xFFFFFFFF
    if masked != EXL3_MUL1_SENTINEL:
        raise ValueError(
            f"{name}: expected EXL3 MUL1 sentinel {EXL3_MUL1_SENTINEL:#010x}, got {masked:#010x}"
        )


def mul1_codebook_lut(device, *, cache: Exl3DequantCache | None = DEQUANT_CACHE):
    """Return the 65,536-entry FP16 LUT for codebook mul1."""
    import torch

    dev = torch.device(device)
    cache = DEQUANT_CACHE if cache is None else cache
    if dev in cache._lut:
        return cache._lut[dev]
    states = torch.arange(65536, dtype=torch.int64)
    product = (states * EXL3_MUL1_SENTINEL) & 0xFFFFFFFF
    byte_sum = ((product & 0xFF) + ((product >> 8) & 0xFF)
                + ((product >> 16) & 0xFF) + ((product >> 24) & 0xFF))
    acc = (byte_sum + 0x6400).to(torch.uint16).view(torch.float16)
    k_inv = torch.tensor([0x1EEE], dtype=torch.uint16).view(torch.float16).to(torch.float64)[0]
    k_bias = torch.tensor([0xC931], dtype=torch.uint16).view(torch.float16).to(torch.float64)[0]
    lut = (acc.to(torch.float64) * k_inv + k_bias).to(torch.float16).to(dev)
    cache._lut[dev] = lut
    return lut


def hadamard_128_matrix(device, *, cache: Exl3DequantCache | None = DEQUANT_CACHE):
    """Return the orthonormal 128x128 Sylvester Hadamard matrix in FP32."""
    import torch

    dev = torch.device(device)
    cache = DEQUANT_CACHE if cache is None else cache
    if dev in cache._had128:
        return cache._had128[dev]
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < EXL3_HADAMARD_BLOCK_SIZE:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    mat = (h / (EXL3_HADAMARD_BLOCK_SIZE ** 0.5)).to(device=dev, dtype=torch.float32)
    cache._had128[dev] = mat
    return mat


def _tile_index_tables(device, bits: int | float, *, cache: Exl3DequantCache | None = DEQUANT_CACHE):
    import torch

    cache = DEQUANT_CACHE if cache is None else cache
    key = (device, bits)
    if key in cache._tiles:
        return cache._tiles[key]
    half_bits = _half_bits(bits)
    width = 4 * half_bits
    idx = torch.arange(256, device=device, dtype=torch.int64)
    if half_bits % 2 == 1:
        ka = half_bits // 2
        pair = idx >> 1
        end_bit = torch.where((idx & 1) == 0, pair * half_bits + ka, (pair + 1) * half_bits) + 128 * half_bits
    else:
        end_bit = (idx + 257) * int(bits)
    start_bit = end_bit - 16
    first_word = (start_bit // 32) % width
    last_word = ((end_bit - 1) // 32) % width
    shift = (end_bit - 1) // 32 * 32 + 32 - end_bit
    lanes = idx // 8
    j = idx % 8
    r = lanes % 4
    n_local = 2 * (lanes // 8) + ((lanes >> 2) & 1) + torch.where(j >= 4, 8, 0)
    k_offsets = torch.stack((2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9), dim=-1)
    k_local = k_offsets[idx, j % 4]
    tables = (first_word, last_word, shift, k_local, n_local)
    cache._tiles[key] = tables
    return tables


def dequantize_mul1_tiles(trellis, *, lut=None, cache: Exl3DequantCache | None = DEQUANT_CACHE):
    """Decode ``[K/16, N/16, 8*half_bits]`` int16 tiles to FP32 ``[K, N]``."""
    import torch

    if trellis.ndim != 3 or trellis.dtype != torch.int16:
        raise ValueError(f"EXL3 trellis must be 3D int16, got {trellis.dtype} {tuple(trellis.shape)}")
    k_tiles, n_tiles, tile_i16 = trellis.shape
    bits = exl3_bits_from_tile_i16(int(tile_i16), allowed=EXL3_DENSE_BITS, name="EXL3 trellis")
    half_bits = _half_bits(bits)
    device = trellis.device
    table = mul1_codebook_lut(device, cache=cache) if lut is None else lut
    first_word, last_word, shift, k_local, n_local = _tile_index_tables(device, bits, cache=cache)
    width = 4 * half_bits
    words = trellis.contiguous().view(torch.uint16).to(torch.int64).reshape(k_tiles, n_tiles, width, 2)
    tile_u32 = words[..., 0] | (words[..., 1] << 16)
    merged = (tile_u32[:, :, first_word] << 32) | tile_u32[:, :, last_word]
    states = (merged >> shift) & 0xFFFF
    vals = table[states].to(torch.float32)
    blocks = torch.empty((k_tiles, n_tiles, 16, 16), dtype=torch.float32, device=device)
    blocks[:, :, k_local, n_local] = vals
    return blocks.permute(0, 2, 1, 3).reshape(k_tiles * 16, n_tiles * 16).contiguous()


def _apply_h128_and_scales(q_kn, suh, svh, h128):
    import torch

    k_dim, n_dim = q_kn.shape
    w_kn = (q_kn.reshape(k_dim, n_dim // 128, 128) @ h128).reshape(k_dim, n_dim)
    w_kn.mul_(svh.to(torch.float32).unsqueeze(0))
    w_nk = w_kn.transpose(0, 1).contiguous()
    del w_kn
    w_nk = (w_nk.reshape(n_dim, k_dim // 128, 128) @ h128).reshape(n_dim, k_dim)
    w_nk.mul_(suh.to(torch.float32).unsqueeze(0))
    return w_nk


def dequantize_mul1_linear(trellis, suh, svh, *, mul1=None, name="", out_dtype=None, chunk_n=4096,
                           cache: Exl3DequantCache | None = DEQUANT_CACHE):
    """Decode one MUL1 linear layer into dense ``[N, K]`` (GPU-free for small tensors)."""
    import torch

    if mul1 is not None:
        validate_mul1_sentinel(mul1, name=name or "exl3.linear")
    if trellis.ndim != 3 or trellis.dtype != torch.int16:
        raise ValueError(f"{name}: expected int16 [K/16, N/16, 8*half_bits] trellis")
    k_tiles, n_tiles, tile_i16 = trellis.shape
    k_dim, n_dim = k_tiles * 16, n_tiles * 16
    if k_dim % EXL3_HADAMARD_BLOCK_SIZE or n_dim % EXL3_HADAMARD_BLOCK_SIZE:
        raise ValueError(f"{name}: EXL3 MUL1 requires K and N divisible by 128, got K={k_dim}, N={n_dim}")
    if suh.ndim != 1 or suh.shape[0] != k_dim or suh.dtype != torch.float16:
        raise ValueError(f"{name}: suh must be fp16[{k_dim}]")
    if svh.ndim != 1 or svh.shape[0] != n_dim or svh.dtype != torch.float16:
        raise ValueError(f"{name}: svh must be fp16[{n_dim}]")
    out_dtype = torch.float32 if out_dtype is None else out_dtype
    device = trellis.device
    lut = mul1_codebook_lut(device, cache=cache)
    h128 = hadamard_128_matrix(device, cache=cache)
    out = torch.empty((n_dim, k_dim), dtype=out_dtype, device=device)
    for n0 in range(0, n_dim, chunk_n):
        n1 = min(n0 + chunk_n, n_dim)
        q_kn = dequantize_mul1_tiles(trellis[:, n0 // 16:n1 // 16, :], lut=lut, cache=cache)
        w_nk = _apply_h128_and_scales(q_kn, suh.to(device), svh[n0:n1].to(device), h128)
        out[n0:n1].copy_(w_nk.to(out_dtype))
    return out


def _quantize_fp32_to_mxfp8_blocks(chunk_f32, *, name="EXL3 dense weight"):
    import torch

    if not bool(torch.isfinite(chunk_f32).all()):
        raise ValueError(f"{name}: floating-point weight contains non-finite values")
    rows, cols = chunk_f32.shape
    if cols % 32:
        raise ValueError(f"{name}: MXFP8 quantization requires 32-aligned columns, got {cols}")
    blocked = chunk_f32.reshape(rows, cols // 32, 32)
    max_abs = blocked.abs().amax(dim=-1)
    safe = torch.where(max_abs > 0, max_abs / _FP8_E4M3_MAX, torch.ones_like(max_abs))
    exponent = torch.ceil(torch.log2(safe)).clamp(-127, 127)
    scale_u8 = (exponent + 127).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(max_abs), exponent.to(torch.int32))
    quant = (blocked / scale.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    return quant.to(torch.float8_e4m3fn).reshape(rows, cols), scale_u8


def quantize_mul1_to_mxfp8_blocks(trellis, suh, svh, *, mul1=None, name="", chunk_n=4096,
                                  cache: Exl3DequantCache | None = DEQUANT_CACHE):
    """Decode a MUL1 linear and quantize it to ``(values_fp8, scales_u8)`` ``(1, 32)`` blocks."""
    import torch

    w = dequantize_mul1_linear(trellis, suh, svh, mul1=mul1, name=name, out_dtype=torch.float32,
                               chunk_n=chunk_n, cache=cache)
    return _quantize_fp32_to_mxfp8_blocks(w, name=name or "EXL3 dense weight")


def _quantize_fp32_to_mxfp4_blocks(chunk_f32, *, name="EXL3 dense weight"):
    """Quantize FP32 ``[N, K]`` to OCP MXFP4: packed E2M1 bytes and E8M0 K/32 scales.

    Low nibble holds the even column. Round-to-nearest-even with saturation at
    +/-6 matches the Blackwell ``cvt.rn.satfinite.e2m1x2.f32`` conversion the
    b12x MXFP4 kernels decode.
    """
    import torch

    if not bool(torch.isfinite(chunk_f32).all()):
        raise ValueError(f"{name}: floating-point weight contains non-finite values")
    rows, cols = chunk_f32.shape
    if cols % 32:
        raise ValueError(f"{name}: MXFP4 quantization requires 32-aligned columns, got {cols}")
    blocked = chunk_f32.reshape(rows, cols // 32, 32)
    max_abs = blocked.abs().amax(dim=-1)
    safe = torch.where(max_abs > 0, max_abs / _FP4_E2M1_MAX, torch.ones_like(max_abs))
    exponent = torch.ceil(torch.log2(safe)).clamp(-127, 127)
    scale_u8 = (exponent + 127).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(max_abs), exponent.to(torch.int32))
    quant = (blocked / scale.unsqueeze(-1)).clamp(-_FP4_E2M1_MAX, _FP4_E2M1_MAX)
    mag = quant.abs()
    code = torch.zeros_like(mag, dtype=torch.uint8)
    for index, midpoint in enumerate(_FP4_E2M1_MIDPOINTS):
        above = mag > midpoint if index % 2 == 0 else mag >= midpoint
        code = torch.where(above, torch.full_like(code, index + 1), code)
    nibbles = code | ((quant < 0).to(torch.uint8) << 3)
    pairs = nibbles.reshape(rows, cols // 2, 2)
    packed = pairs[..., 0] | (pairs[..., 1] << 4)
    return packed.contiguous(), scale_u8


def quantize_mul1_to_mxfp4_blocks(trellis, suh, svh, *, mul1=None, name="", chunk_n=4096,
                                  cache: Exl3DequantCache | None = DEQUANT_CACHE):
    """Decode a MUL1 linear and quantize it to ``(packed_u8[N, K/2], scales_u8[N, K/32])`` MXFP4."""
    import torch

    w = dequantize_mul1_linear(trellis, suh, svh, mul1=mul1, name=name, out_dtype=torch.float32,
                               chunk_n=chunk_n, cache=cache)
    return _quantize_fp32_to_mxfp4_blocks(w, name=name or "EXL3 dense weight")


def _nvfp4_global_scale(max_abs: "torch.Tensor") -> "torch.Tensor":
    """Return the FP32 multiplier ``(6 * 448) / amax`` used by NVFP4 packing."""
    return (6.0 * _FP8_E4M3_MAX) / max_abs.float().clamp_min(1e-8)


def _quantize_fp32_to_nvfp4_blocks(chunk_f32, *, global_scale=None, name="EXL3 dense weight"):
    """Quantize FP32 ``[N, K]`` to NVFP4: E2M1 pairs and E4M3 K/16 block scales.

    ``global_scale`` is the multiplier ``(6 * 448) / amax`` shared by the whole
    matrix; when omitted it is derived from this chunk. Returns
    ``(packed_u8[N, K/2], scales_e4m3[N, K/16])``. Each block searches the
    candidate E4M3 scales around ``amax / 6`` for the lowest MSE, mirroring
    ``components/vocabulary.py::_quantize_nvfp4_blocks``.
    """
    import torch

    if not bool(torch.isfinite(chunk_f32).all()):
        raise ValueError(f"{name}: floating-point weight contains non-finite values")
    rows, cols = chunk_f32.shape
    if cols % 16:
        raise ValueError(f"{name}: NVFP4 quantization requires 16-aligned columns, got {cols}")
    if global_scale is None:
        global_scale = _nvfp4_global_scale(chunk_f32.abs().amax())
    else:
        global_scale = torch.as_tensor(global_scale, dtype=torch.float32,
                                       device=chunk_f32.device).reshape(())
    block = chunk_f32.reshape(rows, cols // 16, 16)
    abs_block = block.abs()
    base_scale = (abs_block.amax(dim=-1) / _FP4_E2M1_MAX) * global_scale
    neg_bit = (block < 0).to(torch.uint8) << 3
    bounds = torch.tensor(_FP4_E2M1_MIDPOINTS, dtype=torch.float32, device=chunk_f32.device)
    levels = torch.tensor(_FP4_E2M1_LEVELS, dtype=torch.float32, device=chunk_f32.device)
    best_err = best_scale = best_mag = None
    for mult in _NVFP4_SCALE_MULTIPLIERS:
        scale = (base_scale * mult).clamp(max=_FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        effective = scale.float() / global_scale
        safe_eff = torch.where(effective > 0, effective, torch.ones_like(effective)).unsqueeze(-1)
        mag_codes = torch.bucketize(abs_block / safe_eff, bounds, out_int32=True)
        # The dequantized sign matches the block sign, so (deq - block)^2 == (|deq| - |block|)^2.
        diff_sq = (levels[mag_codes] * effective.unsqueeze(-1) - abs_block).pow(2)
        err = diff_sq.sum(dim=-1)
        mag_u8 = mag_codes.to(torch.uint8)
        if best_err is None:
            best_err, best_scale, best_mag = err, scale, mag_u8
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, scale, best_scale)
            best_mag = torch.where(better.unsqueeze(-1), mag_u8, best_mag)
    assert best_scale is not None and best_mag is not None
    codes = (best_mag | neg_bit).reshape(rows, cols)
    values = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return values, best_scale.reshape(rows, cols // 16)


def quantize_mul1_to_nvfp4_blocks(trellis, suh, svh, *, mul1=None, name="", chunk_n=4096,
                                  cache: Exl3DequantCache | None = DEQUANT_CACHE):
    """Decode a MUL1 linear and quantize it to NVFP4 values, E4M3 K/16 scales, and global gain.

    The returned ``(values_u8[N, K/2], scales_e4m3[N, K/16], gain[1])`` pair
    with ``pack_weight(..., recipe="nvfp4", global_scale=gain,
    global_scale_kind="multiplier")``; dequantization is ``E2M1 * scale * gain``.
    """
    import torch

    w = dequantize_mul1_linear(trellis, suh, svh, mul1=mul1, name=name, out_dtype=torch.float32,
                               chunk_n=chunk_n, cache=cache)
    global_scale = _nvfp4_global_scale(w.abs().amax())
    values, scales = _quantize_fp32_to_nvfp4_blocks(
        w, global_scale=global_scale, name=name or "EXL3 dense weight")
    gain = (1.0 / global_scale).reshape(1).to(torch.float32)
    return values, scales, gain


# ---------------------------------------------------------------------------
# DeepSeek-V4.1-style EXL3 shape table transcribed to Hy4.1 checkpoint names
# ---------------------------------------------------------------------------

_LAYER_PREFIX_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")


def expected_exl3_linear_shape(config, prefix: str) -> tuple[int, int] | None:
    """Return expected global ``(N, K)`` shape for a Hy4.1-flash EXL3 linear projection.

    ``config`` exposes ``text`` (the validated checkpoint text_config). Names are
    the Xylolabs EXL3 checkpoint prefixes, e.g.
    ``model.layers.0.self_attn.q_a_proj`` or
    ``model.layers.1.mlp.experts.3.gate_proj``. Returns ``None`` for non-linear
    or unknown names.
    """
    text = getattr(config, "text", None)
    if not isinstance(text, dict):
        return None
    hidden = int(text["hidden_size"])
    if prefix == "lm_head":
        return (int(text["vocab_size"]), hidden)
    match = _LAYER_PREFIX_RE.match(prefix)
    if match is None:
        return None
    layer = int(match.group(1))
    suffix = match.group(2)
    sparse = layer in (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
    heads = int(text["num_attention_heads"] if sparse else text["swa_num_attention_heads"])
    head_dim = int(text["qk_head_dim"])
    q_lora = int(text["q_lora_rank"])
    kv_lora = int(text["kv_lora_rank"])
    nope = int(text["qk_nope_head_dim"])
    v_dim = int(text["v_head_dim"])
    inter = int(text["moe_intermediate_size"])
    latent = int(text["routed_expert_hidden_size"])
    if suffix == "self_attn.q_a_proj":
        return (q_lora, hidden)
    if suffix == "self_attn.q_b_proj":
        return (heads * head_dim, q_lora)
    if suffix == "self_attn.kv_a_proj_with_mqa":
        return (kv_lora + int(text["qk_rope_head_dim"]), hidden)
    if suffix == "self_attn.o_proj":
        return (hidden, heads * v_dim)
    if suffix == "self_attn.linear_gate":
        return (heads * v_dim, hidden)
    if suffix == "self_attn.compressed_indexer.query_projection":
        return (int(text["index_n_heads"]) * int(text["index_head_dim"]), q_lora)
    expert_match = re.fullmatch(r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)", suffix)
    if expert_match is not None:
        idx = int(expert_match.group(1))
        if not 0 <= idx < int(text["n_routed_experts"]):
            raise ValueError(f"{prefix}: routed expert index {idx} out of range")
        proj = expert_match.group(2)
        if proj in ("gate_proj", "up_proj"):
            return (inter, latent)
        return (latent, inter)
    if suffix == "mlp.routed_expert_up_proj":
        return (hidden, latent)
    if suffix == "mlp.routed_expert_down_proj":
        return (latent, hidden)
    if suffix == "mlp.shared_experts.gate_proj":
        return (inter, hidden)
    if suffix == "mlp.shared_experts.up_proj":
        return (inter, hidden)
    if suffix == "mlp.shared_experts.down_proj":
        return (hidden, inter)
    if layer == 0 and suffix in ("mlp.gate_proj", "mlp.up_proj"):
        return (int(text["intermediate_size"]), hidden)
    if layer == 0 and suffix == "mlp.down_proj":
        return (hidden, int(text["intermediate_size"]))
    return None


def _validate_expected_shape(prefix: str, n_dim: int, k_dim: int, config) -> None:
    expected = None if config is None else expected_exl3_linear_shape(config, prefix)
    if expected is not None and (n_dim, k_dim) != expected:
        raise ValueError(f"{prefix}: expected global EXL3 source shape {expected}, got {(n_dim, k_dim)}")


def _expert_sources(loader, prefixes: tuple[str, ...], *, hidden_size: int, intermediate_size: int,
                    layer: int):
    """Validate every ``gate_proj``/``up_proj``/``down_proj`` MUL1 tensor of a Hy4.1 routed layer."""
    import torch

    names = loader._manifest_names()
    hidden_tiles, inter_tiles = hidden_size // 16, intermediate_size // 16
    bits = None
    for exp_idx, prefix in enumerate(prefixes):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            base = f"{prefix}.{proj}"
            if f"{base}.weight" in names:
                raise ValueError(f"{base}: conflicting dense weight and EXL3 expert tensors")
            for suffix in ("trellis", "suh", "svh", "mul1"):
                if f"{base}.{suffix}" not in loader._sources:
                    raise ValueError(f"layers.{layer}: missing EXL3 expert tensor {base}.{suffix}")
            t_src = loader._sources[f"{base}.trellis"]
            suh = loader._sources[f"{base}.suh"]
            svh = loader._sources[f"{base}.svh"]
            mul1 = loader._sources[f"{base}.mul1"]
            if t_src.dtype != torch.int16 or t_src.ndim != 3:
                raise ValueError(f"{base}.trellis: expected 3D int16, got {t_src.dtype} {tuple(t_src.shape)}")
            tile_i16 = int(t_src.shape[2])
            exp_bits = exl3_bits_from_tile_i16(tile_i16, allowed=EXL3_EXPERT_BITS, name=f"{base}.trellis")
            if bits is None:
                bits = exp_bits
            elif exp_bits != bits:
                raise ValueError(
                    f"layers.{layer}: mixed-bitrate EXL3 routed expert layer is unsupported "
                    f"(expected uniform K{bits}, got K{exp_bits} at expert {exp_idx} {proj})"
                )
            if proj in ("gate_proj", "up_proj"):
                expected_grid, expected_suh, expected_svh = (hidden_tiles, inter_tiles), (hidden_size,), (intermediate_size,)
            else:
                expected_grid, expected_suh, expected_svh = (inter_tiles, hidden_tiles), (intermediate_size,), (hidden_size,)
            if tuple(t_src.shape) != (*expected_grid, tile_i16):
                raise ValueError(f"{base}.trellis: expected shape {(*expected_grid, tile_i16)}, got {tuple(t_src.shape)}")
            if suh.dtype != torch.float16 or tuple(suh.shape) != expected_suh:
                raise ValueError(f"{base}.suh: expected fp16{expected_suh}")
            if svh.dtype != torch.float16 or tuple(svh.shape) != expected_svh:
                raise ValueError(f"{base}.svh: expected fp16{expected_svh}")
            if mul1.dtype not in (torch.int32, torch.uint32, torch.int64):
                raise ValueError(f"{base}.mul1: expected integer scalar, got {mul1.dtype}")
    if bits is None:
        raise ValueError(f"layers.{layer}: routed expert layer has no prefixes")
    return bits


def load_exl3_mul1_experts(loader, prefixes, *, hidden_size: int, intermediate_size: int,
                           intermediate_range: tuple[int, int] | None, swiglu_limit: float | None,
                           layer: int | None = None):
    """Load Hy4.1 processed routed experts directly into ``b12x.moe.fused_moe`` MUL1 trellis.

    The checkpoint stores per-expert ``gate_proj`` (w1), ``up_proj`` (w3), and
    ``down_proj`` (w2) MUL1 trellises at the latent width (1536). The packed
    ``b12x`` layout matches the DeepSeek V4.1 uniform-K4 loader: codes are
    reordered into ``[slots, experts, 3, 2, hidden_tiles, tile_i16]`` and the
    scales are split per expert/projection. Requires a CUDA loader session,
    like every ``prepare_experts_weights`` call.
    """
    import torch
    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.trellis_codebooks import trellis_uniform_rate_byte
    from hyperflare_recipes.components.weights import prepare_experts_weights
    from ignition.preparation.persistent import persistent_empty

    loader._require_open()
    prefixes = tuple(prefixes)
    if not prefixes:
        raise ValueError("EXL3 routed expert layer requires at least one expert")
    for name, size in (("hidden_size", hidden_size), ("intermediate_size", intermediate_size)):
        if size <= 0 or size % EXL3_HADAMARD_BLOCK_SIZE:
            raise ValueError(f"EXL3 MUL1 experts require {name} divisible by 128, got {size}")
    first, last = (0, intermediate_size) if intermediate_range is None else intermediate_range
    if first < 0 or last <= first or last > intermediate_size or first % EXL3_HADAMARD_BLOCK_SIZE or (last - first) % EXL3_HADAMARD_BLOCK_SIZE:
        raise ValueError(f"EXL3 MUL1 intermediate_range {(first, last)} must start and span on 128-channel Hadamard blocks")
    local_inter = last - first
    slots = local_inter // EXL3_SLOT_CHANNELS
    layer_label = f"layers.{layer if layer is not None else '?'}"
    bits = _expert_sources(loader, prefixes, hidden_size=hidden_size, intermediate_size=intermediate_size,
                           layer=layer if layer is not None else -1)
    half_bits = _half_bits(bits)
    tile_i16 = 8 * half_bits
    hidden_tiles = hidden_size // 16
    first_tile, last_tile = first // 16, last // 16
    num_experts = len(prefixes)
    codes_i16 = torch.empty((slots, num_experts, 3, 2, hidden_tiles, tile_i16), dtype=torch.int16, device="cpu")
    input_scales = torch.empty((num_experts, 2, hidden_size), dtype=torch.float16, device=loader.device)
    intermediate_scales = torch.empty((num_experts, 3, local_inter), dtype=torch.float16, device=loader.device)
    output_scales = torch.empty((num_experts, hidden_size), dtype=torch.float16, device=loader.device)
    batch = 64
    for start_e in range(0, num_experts, batch):
        count = min(batch, num_experts - start_e)
        g_buf = torch.empty((count, hidden_tiles, 2 * slots, tile_i16), dtype=torch.int16, device=loader.device)
        u_buf = torch.empty_like(g_buf)
        d_buf = torch.empty((count, 2 * slots, hidden_tiles, tile_i16), dtype=torch.int16, device=loader.device)
        sent_buf = torch.empty((count, 3), dtype=torch.int32, device=loader.device)
        for offset in range(count):
            e = start_e + offset
            prefix = prefixes[e]
            loader._copy(g_buf[offset], loader._sources[f"{prefix}.gate_proj.trellis"][:, first_tile:last_tile, :], numeric=False)
            loader._copy(u_buf[offset], loader._sources[f"{prefix}.up_proj.trellis"][:, first_tile:last_tile, :], numeric=False)
            loader._copy(d_buf[offset], loader._sources[f"{prefix}.down_proj.trellis"][first_tile:last_tile, :, :], numeric=False)
            for j, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
                loader._copy(sent_buf[offset, j], loader._sources[f"{prefix}.{proj}.mul1"], numeric=False)
            loader._copy(input_scales[e, 0], loader._sources[f"{prefix}.gate_proj.suh"], numeric=False)
            loader._copy(input_scales[e, 1], loader._sources[f"{prefix}.up_proj.suh"], numeric=False)
            loader._copy(intermediate_scales[e, 0], loader._sources[f"{prefix}.gate_proj.svh"][first:last], numeric=False)
            loader._copy(intermediate_scales[e, 1], loader._sources[f"{prefix}.up_proj.svh"][first:last], numeric=False)
            loader._copy(intermediate_scales[e, 2], loader._sources[f"{prefix}.down_proj.suh"][first:last], numeric=False)
            loader._copy(output_scales[e], loader._sources[f"{prefix}.down_proj.svh"], numeric=False)
        loader._session.flush()
        masked = sent_buf.to(torch.int64) & 0xFFFFFFFF
        if not bool(torch.all(masked == EXL3_MUL1_SENTINEL)):
            pos = torch.nonzero(masked != EXL3_MUL1_SENTINEL, as_tuple=False)[0]
            e_off, p_idx = int(pos[0]), int(pos[1])
            proj = ("gate_proj", "up_proj", "down_proj")[p_idx]
            raise ValueError(
                f"{prefixes[start_e + e_off]}.{proj}.mul1: expected EXL3 MUL1 sentinel "
                f"{EXL3_MUL1_SENTINEL:#010x}, got {int(masked[e_off, p_idx]):#010x}"
            )
        slot_chunk = torch.empty((slots, count, 3, 2, hidden_tiles, tile_i16), dtype=torch.int16, device=loader.device)
        slot_chunk[:, :, 0].copy_(g_buf.reshape(count, hidden_tiles, slots, 2, tile_i16).permute(2, 0, 3, 1, 4))
        slot_chunk[:, :, 1].copy_(u_buf.reshape(count, hidden_tiles, slots, 2, tile_i16).permute(2, 0, 3, 1, 4))
        slot_chunk[:, :, 2].copy_(d_buf.reshape(count, slots, 2, hidden_tiles, tile_i16).permute(1, 0, 2, 3, 4))
        codes_i16[:, start_e:start_e + count].copy_(slot_chunk.cpu())
        del g_buf, u_buf, d_buf, sent_buf, slot_chunk
    codes = codes_i16.view(torch.uint8).reshape(
        slots, num_experts * 3 * hidden_tiles * 32 * half_bits
    )
    rate = torch.tensor([trellis_uniform_rate_byte(bits)], dtype=torch.uint8)
    trellis_cfg = moe.TrellisConfig.from_dict({
        "version": 2,
        "codebook": "mul1",
        "rate": {"granularity": "uniform"},
        "scale": {
            "input_scales": {"vectors": "per_expert", "gains": "none"},
            "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
            "output_scales": {"vectors": "per_expert", "gains": "none"},
        },
        "transform": {
            "projection": {"kind": "scaled_hadamard", "block_size": EXL3_HADAMARD_BLOCK_SIZE},
            "expert": {"kind": "none"},
        },
    })
    source = moe.TrellisSource(
        config=trellis_cfg,
        uniform_bits=bits,
        extent=moe.TrellisExtent(global_intermediate_size=intermediate_size, first_slot=first // EXL3_SLOT_CHANNELS, slot_count=slots),
    )
    plan = moe.plan_weights(
        source=source,
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", swiglu_limit=swiglu_limit,
            io_dtype=torch.bfloat16, rotation_dtype=torch.float16,
        ),
        geometry=moe.MoEGeometry(num_experts=num_experts, hidden_size=hidden_size, intermediate_size=local_inter),
    )
    weights = moe.TrellisWeights(
        codes=codes,
        rate=rate,
        input_scales=moe.ScaleFactors(vectors=input_scales),
        intermediate_scales=moe.ScaleFactors(vectors=intermediate_scales),
        output_scales=moe.ScaleFactors(vectors=output_scales),
    )
    return prepare_experts_weights(plan=plan, weights=weights, device=loader.device, allocate=persistent_empty)
