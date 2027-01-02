# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ExLlamaV3 MUL1 checkpoint validation, dense dequantization, and routed expert loading for DeepSeek V4.1 Flash."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
import numbers
from pathlib import Path
import re

import torch
from ignition.progress import phase

from hyperflare_recipes.components.weights import (
    _aligned_range,
    prepare_experts_weights,
)
from hyperflare_recipes.parameters import mxfp8_packed_bytes
from ignition.preparation.persistent import (
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor

__all__ = [
    "EXL3_DENSE_BITS",
    "EXL3_EXPERT_BITS",
    "EXL3_HADAMARD_BLOCK_SIZE",
    "EXL3_MUL1_SENTINEL",
    "EXL3_SLOT_CHANNELS",
    "Exl3CheckpointBytes",
    "Exl3DequantCache",
    "dequantize_mul1_linear",
    "dequantize_mul1_source_slice",
    "dequantize_mul1_tiles",
    "estimate_exl3_checkpoint_bytes",
    "expected_exl3_linear_shape",
    "hadamard_128_matrix",
    "is_exl3_quantization",
    "load_exl3_attention_output",
    "load_exl3_attention_wo_b",
    "load_exl3_mul1_experts",
    "mul1_codebook_lut",
    "quantize_float_source_to_mxfp8_blocks",
    "quantize_mul1_source_to_mxfp8_blocks",
    "validate_exl3_quantization",
    "validate_mul1_sentinel",
]

EXL3_MUL1_SENTINEL = 0x83DCD12D
EXL3_HADAMARD_BLOCK_SIZE = 128
EXL3_SLOT_CHANNELS = 32
EXL3_EXPERT_BITS: tuple[int | float, ...] = (1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
EXL3_DENSE_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)
_DEFAULT_CHUNK_N = 4096
_EXPERT_COPY_BATCH = 64


def _normalize_exl3_bits(
    bits: object, *, allowed: tuple[int | float, ...] = EXL3_DENSE_BITS
) -> int | float:
    """Validate and canonicalize an EXL3 bitrate (integer rates as ``int``, half-bit rates as ``float``)."""
    if isinstance(bits, bool):
        raise ValueError(
            f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
        )
    if isinstance(bits, numbers.Integral):
        canonical: int | float = int(bits)
    elif isinstance(bits, numbers.Real):
        value = float(bits)
        if not math.isfinite(value):
            raise ValueError(
                f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
            )
        doubled = value * 2.0
        if not doubled.is_integer():
            raise ValueError(
                f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
            )
        half = int(doubled)
        if value != half / 2.0:
            raise ValueError(
                f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
            )
        canonical = half // 2 if half % 2 == 0 else half / 2.0
    else:
        raise ValueError(
            f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
        )
    if not any(type(v) is type(canonical) and v == canonical for v in allowed):
        raise ValueError(
            f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
        )
    return canonical


def _exl3_half_bits(
    bits: int | float, *, allowed: tuple[int | float, ...] = EXL3_DENSE_BITS
) -> int:
    """Return ``2 * bits`` as an exact integer (e.g. ``2.5 -> 5``, ``3 -> 6``)."""
    canonical = _normalize_exl3_bits(bits, allowed=allowed)
    return canonical * 2 if type(canonical) is int else int(canonical * 2)


def _exl3_bits_from_tile_i16(
    tile_i16: int,
    *,
    allowed: tuple[int | float, ...],
    name: str = "EXL3 trellis",
) -> int | float:
    """Decode and validate canonical EXL3 bitrate from a tile's int16 width (``8 * half_bits``)."""
    if isinstance(tile_i16, bool) or tile_i16 <= 0 or tile_i16 % 8 != 0:
        raise ValueError(
            f"{name}: invalid tile width {tile_i16}; expected a positive multiple of 8"
        )
    half_bits = tile_i16 // 8
    canonical: int | float = half_bits // 2 if half_bits % 2 == 0 else half_bits / 2.0
    if not any(type(v) is type(canonical) and v == canonical for v in allowed):
        raise ValueError(
            f"{name}: unsupported EXL3 MUL1 bitrate K{canonical} (tile width {tile_i16}); "
            f"expected one of {allowed}"
        )
    return canonical


class Exl3DequantCache:
    """Loader-scoped cache for EXL3 MUL1 dequantization helper tables.

    Helper tensors are allocated inside ``CoreStorage.transient()`` during weight loading
    and must be released before exiting the transient pool so no allocation stays pinned.
    """

    def __init__(self) -> None:
        self._lut: dict[torch.device, torch.Tensor] = {}
        self._had128: dict[torch.device, torch.Tensor] = {}
        self._tile_indices: dict[
            tuple[torch.device, int | float], tuple[torch.Tensor, ...]
        ] = {}

    def clear(self) -> None:
        self._lut.clear()
        self._had128.clear()
        self._tile_indices.clear()


def _nvfp4_head_bytes(rows: int, columns: int) -> int:
    """Return resident bytes for an NVFP4-packed [rows, columns] head (values + swizzled E4M3 scales + FP32 gain)."""
    scale_rows = -(-rows // 128) * 128
    scale_cols = -(-(columns // 16) // 4) * 4
    return rows * (columns // 2) + scale_rows * scale_cols + 4


def _mxfp8_head_bytes(rows: int, columns: int) -> int:
    """Return resident bytes for an MXFP8-packed [rows, columns] head (values + row scales + swizzled MMA scales)."""
    scale_rows = -(-rows // 128) * 128
    scale_cols = -(-(columns // 32) // 4) * 4
    return rows * columns + rows * (columns // 32) + scale_rows * scale_cols


def _wo_a_tiled_layer_bytes(
    local_groups: int, o_lora_rank: int, group_width: int
) -> int:
    """Extra resident bytes retained by ``b12x`` tiled WO-A decode storage for one layer."""
    # Matches b12x/gemm/_shared/wo_mxfp8.py:pack_fp8_block_scaled_weight_mxfp8.
    if (local_groups, o_lora_rank, group_width) == (4, 1024, 4096):
        return local_groups * o_lora_rank * group_width
    return 0


@dataclass(frozen=True)
class Exl3CheckpointBytes:
    """Resident device byte breakdown for a uniform EXL3 MUL1 DeepSeek V4.1 checkpoint.

    Separates tensors partitioned across tensor-parallel ranks (group-sharded attention,
    vocabulary-sharded output head, intermediate-sharded shared and routed experts, and
    head-sharded Engram projection) from tensors replicated on every rank (embeddings,
    norms, ``qkv_a``, routers, hyper-connection tables, KV compressors, indexers, vision
    encoder and aligner weights, and routed EXL3 Hadamard scale tables).
    """

    backbone_sharded_group_bytes: int
    backbone_sharded_head_bytes: int
    backbone_sharded_inter_bytes: int
    backbone_sharded_engram_bytes: int
    backbone_replicated_bytes: int
    backbone_routed_sharded_bytes: int
    backbone_routed_replicated_bytes: int
    draft_sharded_group_bytes: int
    draft_sharded_inter_bytes: int
    draft_main_proj_bytes: int
    draft_markov_head_bytes: int
    draft_replicated_bytes: int
    draft_routed_replicated_bytes: int
    num_layers: int
    draft_layers: int
    hidden_size: int
    vocab_size: int
    o_groups: int
    o_lora_rank: int
    group_width: int
    vision_replicated_bytes: int = 0
    draft_confidence_head_bytes: int = 0
    draft_validation_error: str | None = None

    @property
    def backbone_non_moe_bytes(self) -> int:
        return (
            self.backbone_sharded_group_bytes
            + self.backbone_sharded_head_bytes
            + (self.backbone_sharded_inter_bytes - self.backbone_routed_sharded_bytes)
            + self.backbone_sharded_engram_bytes
            + (self.backbone_replicated_bytes - self.backbone_routed_replicated_bytes)
        )

    @property
    def draft_sharded_bytes(self) -> int:
        return (
            self.draft_sharded_group_bytes
            + self.draft_sharded_inter_bytes
            + self.draft_main_proj_bytes
            + self.draft_markov_head_bytes
        )

    @property
    def draft_bytes(self) -> int:
        return (
            self.draft_sharded_bytes
            + self.draft_replicated_bytes
            + self.draft_confidence_head_bytes
        )

    @property
    def device_bytes(self) -> int:
        return (
            self.backbone_sharded_group_bytes
            + self.backbone_sharded_head_bytes
            + self.backbone_sharded_inter_bytes
            + self.backbone_sharded_engram_bytes
            + self.backbone_replicated_bytes
            + self.vision_replicated_bytes
            + self.draft_bytes
        )

    def rank_weights_bytes(
        self,
        world_size: int,
        *,
        include_dspark: bool,
        vocabulary_parallel_sampling: bool = False,
        include_engram_full: bool = False,
        draft_head_quantization: str | None = None,
        markov_head_quantization: str | None = None,
        include_confidence_head: bool = True,
        include_vision: bool = True,
    ) -> int:
        """Return exact per-rank resident device weight bytes for ``world_size``."""
        if world_size < 1:
            raise ValueError(f"world_size must be positive, got {world_size}")
        local_groups = -(-self.o_groups // world_size)
        local_vocab = -(-self.vocab_size // (world_size * 64)) * 64
        wo_a_tiled = _wo_a_tiled_layer_bytes(
            local_groups, self.o_lora_rank, self.group_width
        )

        backbone = (
            self.backbone_sharded_group_bytes * local_groups // self.o_groups
            + self.backbone_sharded_head_bytes * local_vocab // self.vocab_size
            + -(-self.backbone_sharded_inter_bytes // world_size)
            + -(-self.backbone_sharded_engram_bytes // world_size)
            + (
                self.backbone_sharded_engram_bytes
                if world_size > 1 and include_engram_full
                else 0
            )
            + self.num_layers * wo_a_tiled
            + self.backbone_replicated_bytes
            + (self.vision_replicated_bytes if include_vision else 0)
        )
        if not include_dspark:
            return backbone
        if self.draft_validation_error is not None:
            raise ValueError(self.draft_validation_error)

        main_sharded = world_size > 1 and self.hidden_size % (world_size * 64) == 0
        main_bytes = (
            -(-self.draft_main_proj_bytes // world_size)
            if main_sharded
            else self.draft_main_proj_bytes
        )
        markov_rows = local_vocab if vocabulary_parallel_sampling else self.vocab_size
        markov_rank = self.draft_markov_head_bytes // (self.vocab_size * 2)
        if markov_head_quantization == "fp8":
            markov_head_bytes = markov_rows * markov_rank + markov_rows * 4
        elif markov_head_quantization == "nvfp4":
            markov_head_bytes = _nvfp4_head_bytes(markov_rows, markov_rank)
        else:
            markov_head_bytes = markov_rows * markov_rank * 2
        draft_head_extra = 0
        if draft_head_quantization == "mxfp8":
            draft_head_extra = _mxfp8_head_bytes(local_vocab, self.hidden_size)
        elif draft_head_quantization == "nvfp4":
            draft_head_extra = _nvfp4_head_bytes(local_vocab, self.hidden_size)
        draft = (
            self.draft_sharded_group_bytes * local_groups // self.o_groups
            + -(-self.draft_sharded_inter_bytes // world_size)
            + main_bytes
            + markov_head_bytes
            + self.draft_layers * wo_a_tiled
            + self.draft_replicated_bytes
            + (self.draft_confidence_head_bytes if include_confidence_head else 0)
            + draft_head_extra
        )
        return backbone + draft


def is_exl3_quantization(quant: object) -> bool:
    """Return whether a checkpoint ``quantization_config`` declares EXL3 weights."""
    return isinstance(quant, dict) and quant.get("quant_method") == "exl3"


def _validate_exl3_avg_bits(value: object) -> float:
    """Validate ``quantization_config.avg_bits`` fallback metadata fail-closed."""
    min_bits = float(min(EXL3_EXPERT_BITS))
    max_bits = float(max(EXL3_DENSE_BITS))
    min_half = _exl3_half_bits(min(EXL3_EXPERT_BITS), allowed=EXL3_DENSE_BITS)
    max_half = _exl3_half_bits(max(EXL3_DENSE_BITS), allowed=EXL3_DENSE_BITS)
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(
            f"DeepSeek V4.1 EXL3 avg_bits must be a finite number in [{min_bits}, {max_bits}]; "
            f"got {value!r}"
        )
    if isinstance(value, numbers.Integral):
        iv = int(value)
        if iv * 2 < min_half or iv * 2 > max_half:
            raise ValueError(
                f"DeepSeek V4.1 EXL3 avg_bits must be a finite number in [{min_bits}, {max_bits}]; "
                f"got {value!r}"
            )
        return float(iv)
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < min_bits or parsed > max_bits:
        raise ValueError(
            f"DeepSeek V4.1 EXL3 avg_bits must be a finite number in [{min_bits}, {max_bits}]; "
            f"got {value!r}"
        )
    return parsed


def _validate_exl3_mtp_bits(value: object) -> int | float:
    """Validate ``quantization_config.mtp_bits`` fallback metadata fail-closed."""
    try:
        return _normalize_exl3_bits(value, allowed=EXL3_EXPERT_BITS)
    except ValueError as exc:
        raise ValueError(
            f"DeepSeek V4.1 EXL3 mtp_bits must be one of {EXL3_EXPERT_BITS}; got {value!r}"
        ) from exc


def validate_exl3_quantization(quant: object) -> None:
    """Validate DeepSeek V4.1 EXL3 checkpoint quantization metadata fail-closed."""
    if not is_exl3_quantization(quant):
        raise ValueError("expected EXL3 quantization_config with quant_method='exl3'")
    assert isinstance(quant, dict)
    codebook = str(quant.get("codebook", "")).strip().lower()
    if codebook != "mul1":
        raise ValueError(
            f"DeepSeek V4.1 EXL3 requires codebook='mul1'; got {quant.get('codebook')!r}"
        )
    out_scales = quant.get("out_scales")
    if out_scales not in (None, "always", "never", "auto"):
        raise ValueError(
            f"unsupported DeepSeek V4.1 EXL3 out_scales setting: {out_scales!r}"
        )
    if quant.get("avg_bits") is not None:
        _validate_exl3_avg_bits(quant["avg_bits"])
    if quant.get("mtp_bits") is not None:
        _validate_exl3_mtp_bits(quant["mtp_bits"])


def validate_mul1_sentinel(value: torch.Tensor | int, *, name: str) -> None:
    """Reject any EXL3 tensor whose codebook sentinel does not equal MUL1 ``0x83DCD12D``."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"{name}: expected scalar .mul1 sentinel, got shape {tuple(value.shape)}"
            )
        if value.dtype not in (torch.int32, torch.uint32, torch.int64):
            raise TypeError(
                f"{name}: expected int32/uint32 .mul1 sentinel, got {value.dtype}"
            )
        raw = int(value.item())
    elif isinstance(value, int) and not isinstance(value, bool):
        raw = int(value)
    else:
        raise TypeError(f"{name}: invalid .mul1 sentinel type {type(value).__name__}")
    masked = raw & 0xFFFFFFFF
    if masked != EXL3_MUL1_SENTINEL:
        raise ValueError(
            f"{name}: expected EXL3 MUL1 sentinel {EXL3_MUL1_SENTINEL:#010x}, "
            f"got {masked:#010x}"
        )


def mul1_codebook_lut(
    device: torch.device | str,
    *,
    cache: Exl3DequantCache | None = None,
) -> torch.Tensor:
    """Return the exact 65,536-entry FP16 LUT for ExLlamaV3 ``cb == 2`` (MUL1)."""
    dev = torch.device(device)
    if cache is not None:
        cached = cache._lut.get(dev)
        if cached is not None:
            return cached
    states = torch.arange(65536, dtype=torch.int64)
    product = (states * EXL3_MUL1_SENTINEL) & 0xFFFFFFFF
    byte_sum = (
        (product & 0xFF)
        + ((product >> 8) & 0xFF)
        + ((product >> 16) & 0xFF)
        + ((product >> 24) & 0xFF)
    )
    acc_fp16 = (byte_sum + 0x6400).to(torch.uint16).view(torch.float16)
    k_inv = (
        torch.tensor([0x1EEE], dtype=torch.uint16)
        .view(torch.float16)
        .to(torch.float64)[0]
    )
    k_bias = (
        torch.tensor([0xC931], dtype=torch.uint16)
        .view(torch.float16)
        .to(torch.float64)[0]
    )
    lut = (acc_fp16.to(torch.float64) * k_inv + k_bias).to(torch.float16).to(dev)
    if cache is not None:
        cache._lut[dev] = lut
    return lut


def hadamard_128_matrix(
    device: torch.device | str,
    *,
    cache: Exl3DequantCache | None = None,
) -> torch.Tensor:
    """Return the orthonormal 128x128 Sylvester Hadamard matrix in FP32."""
    dev = torch.device(device)
    if cache is not None:
        cached = cache._had128.get(dev)
        if cached is not None:
            return cached
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < EXL3_HADAMARD_BLOCK_SIZE:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    mat = (h / (EXL3_HADAMARD_BLOCK_SIZE**0.5)).to(device=dev, dtype=torch.float32)
    if cache is not None:
        cache._had128[dev] = mat
    return mat


def _tile_index_tables(
    device: torch.device,
    bits: int | float,
    *,
    cache: Exl3DequantCache | None = None,
) -> tuple[torch.Tensor, ...]:
    canonical = _normalize_exl3_bits(bits, allowed=EXL3_DENSE_BITS)
    key = (device, canonical)
    if cache is not None:
        cached = cache._tile_indices.get(key)
        if cached is not None:
            return cached
    half_bits = _exl3_half_bits(canonical, allowed=EXL3_DENSE_BITS)
    width = 4 * half_bits
    idx = torch.arange(256, device=device, dtype=torch.int64)
    if half_bits % 2 == 1:
        # ExLlamaV3 half-bit tiles alternate KA bits on even indices and KA+1 bits on odd indices.
        ka = half_bits // 2
        pair = idx >> 1
        end_bit = (
            torch.where((idx & 1) == 0, pair * half_bits + ka, (pair + 1) * half_bits)
            + 128 * half_bits
        )
    else:
        end_bit = (idx + 257) * int(canonical)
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
    if cache is not None:
        cache._tile_indices[key] = tables
    return tables


@torch.no_grad()
def dequantize_mul1_tiles(
    trellis: torch.Tensor,
    *,
    lut: torch.Tensor | None = None,
    cache: Exl3DequantCache | None = None,
) -> torch.Tensor:
    """Decode ``[K/16, N/16, 8*half_bits]`` int16 EXL3 MUL1 tiles to FP32 ``[K, N]``."""
    if trellis.ndim != 3 or trellis.dtype != torch.int16:
        raise ValueError(
            f"EXL3 trellis must be 3D int16 [K/16, N/16, 8*half_bits], got {trellis.dtype} {tuple(trellis.shape)}"
        )
    k_tiles, n_tiles, tile_i16 = trellis.shape
    bits = _exl3_bits_from_tile_i16(
        int(tile_i16), allowed=EXL3_DENSE_BITS, name="EXL3 trellis"
    )
    half_bits = _exl3_half_bits(bits, allowed=EXL3_DENSE_BITS)
    device = trellis.device
    table = mul1_codebook_lut(device, cache=cache) if lut is None else lut
    first_word, last_word, shift, k_local, n_local = _tile_index_tables(
        device, bits, cache=cache
    )
    width = 4 * half_bits
    words = (
        trellis.contiguous()
        .view(torch.uint16)
        .to(torch.int64)
        .reshape(k_tiles, n_tiles, width, 2)
    )
    tile_u32 = words[..., 0] | (words[..., 1] << 16)
    merged = (tile_u32[:, :, first_word] << 32) | tile_u32[:, :, last_word]
    states = (merged >> shift) & 0xFFFF
    vals = table[states].to(torch.float32)
    blocks = torch.empty((k_tiles, n_tiles, 16, 16), dtype=torch.float32, device=device)
    blocks[:, :, k_local, n_local] = vals
    return blocks.permute(0, 2, 1, 3).reshape(k_tiles * 16, n_tiles * 16).contiguous()


def _apply_h128_and_scales(
    q_kn: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    h128: torch.Tensor,
) -> torch.Tensor:
    """Compute exact PyTorch linear weight ``W_nk = diag(svh) @ H128 @ Q^T @ H128 @ diag(suh)``."""
    k_dim, n_dim = q_kn.shape
    w_kn = (q_kn.reshape(k_dim, n_dim // 128, 128) @ h128).reshape(k_dim, n_dim)
    w_kn.mul_(svh.to(torch.float32).unsqueeze(0))
    w_nk = w_kn.transpose(0, 1).contiguous()
    del w_kn
    w_nk = (w_nk.reshape(n_dim, k_dim // 128, 128) @ h128).reshape(n_dim, k_dim)
    w_nk.mul_(suh.to(torch.float32).unsqueeze(0))
    return w_nk


@torch.no_grad()
def dequantize_mul1_linear(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    mul1: torch.Tensor | int | None = None,
    name: str = "",
    out_dtype: torch.dtype = torch.bfloat16,
    chunk_n: int = _DEFAULT_CHUNK_N,
    cache: Exl3DequantCache | None = None,
) -> torch.Tensor:
    """Dequantize one EXL3 MUL1 linear layer into a dense ``[N, K]`` weight matrix.

    Follows ExLlamaV3 full-rotation convention ``y = ((x * suh) @ H128 @ Q @ H128) * svh``,
    producing ``W_nk`` such that ``y = x @ W_nk.T``. Processes ``N`` in 128-aligned chunks to
    bound peak transient memory.
    """
    if mul1 is not None:
        validate_mul1_sentinel(mul1, name=name or "exl3.linear")
    if trellis.ndim != 3 or trellis.dtype != torch.int16:
        raise ValueError(f"{name}: expected int16 [K/16, N/16, 8*half_bits] trellis")
    k_tiles, n_tiles, _ = trellis.shape
    k_dim, n_dim = k_tiles * 16, n_tiles * 16
    if k_dim % EXL3_HADAMARD_BLOCK_SIZE != 0 or n_dim % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(
            f"{name}: EXL3 MUL1 requires K and N divisible by 128, got K={k_dim}, N={n_dim}"
        )
    if suh.ndim != 1 or suh.shape[0] != k_dim or suh.dtype != torch.float16:
        raise ValueError(
            f"{name}: suh must be fp16[{k_dim}], got {suh.dtype} {tuple(suh.shape)}"
        )
    if svh.ndim != 1 or svh.shape[0] != n_dim or svh.dtype != torch.float16:
        raise ValueError(
            f"{name}: svh must be fp16[{n_dim}], got {svh.dtype} {tuple(svh.shape)}"
        )
    if chunk_n <= 0 or chunk_n % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError("chunk_n must be a positive multiple of 128")

    device = trellis.device
    lut = mul1_codebook_lut(device, cache=cache)
    h128 = hadamard_128_matrix(device, cache=cache)
    suh_dev = suh.to(device=device)
    svh_dev = svh.to(device=device)
    out = torch.empty((n_dim, k_dim), dtype=out_dtype, device=device)
    for n0 in range(0, n_dim, chunk_n):
        n1 = min(n0 + chunk_n, n_dim)
        q_kn = dequantize_mul1_tiles(
            trellis[:, n0 // 16 : n1 // 16, :], lut=lut, cache=cache
        )
        w_nk = _apply_h128_and_scales(q_kn, suh_dev, svh_dev[n0:n1], h128)
        out[n0:n1].copy_(w_nk.to(out_dtype))
        del q_kn, w_nk
    return out


_LAYER_PREFIX_RE = re.compile(r"^(layers|mtp)\.(\d+)\.(.+)$")


def expected_exl3_linear_shape(config, prefix: str) -> tuple[int, int] | None:
    """Return expected global ``(N, K)`` shape for a DeepSeek V4.1 EXL3 linear projection."""
    text = getattr(config, "text", None)
    if not isinstance(text, dict):
        return None
    hidden = int(text["hidden_size"])
    if prefix == "head":
        return (int(text["vocab_size"]), hidden)
    if prefix == "mtp.0.main_proj":
        targets = text.get("dspark_target_layer_ids")
        if not targets:
            return None
        return (hidden, len(targets) * hidden)
    match = _LAYER_PREFIX_RE.match(prefix)
    if match is None:
        return None
    kind, _layer_idx, suffix = match.groups()
    q_lora = int(text["q_lora_rank"])
    num_heads = int(text["num_attention_heads"])
    head_dim = int(text["head_dim"])
    o_groups = int(text["o_groups"])
    o_rank = int(text["o_lora_rank"])
    inter = int(text["moe_intermediate_size"])
    if suffix == "attn.wq_a":
        return (q_lora, hidden)
    if suffix == "attn.wkv":
        return (head_dim, hidden)
    if suffix == "attn.wq_b":
        return (num_heads * head_dim, q_lora)
    if suffix == "attn.wo_a":
        return (o_groups * o_rank, num_heads * head_dim // o_groups)
    if suffix == "attn.wo_b":
        return (hidden, o_groups * o_rank)
    if suffix.startswith("attn.wo_a.slice."):
        group_str = suffix[len("attn.wo_a.slice.") :]
        if group_str.isdigit():
            return (o_rank, num_heads * head_dim // o_groups)
    if suffix in ("ffn.shared_experts.w1", "ffn.shared_experts.w3"):
        return (inter, hidden)
    if suffix == "ffn.shared_experts.w2":
        return (hidden, inter)
    if kind == "layers":
        if suffix in ("attn.compressor.wkv", "attn.compressor.wgate"):
            return (head_dim, hidden)
        if suffix == "attn.indexer.wk":
            return (int(text["index_head_dim"]), head_dim)
        if suffix == "attn.indexer.wq_b":
            return (int(text["index_n_heads"]) * int(text["index_head_dim"]), q_lora)
        if suffix == "engram.wkv":
            ngrams = int(text["engram_max_ngram_size"]) - 1
            engram_in = ngrams * int(text["engram_n_heads"]) * int(text["engram_head_dim"])
            engram_out = (int(text["hc_mult"]) + 1) * hidden
            return (engram_out, engram_in)
    if kind == "mtp" and suffix == "markov_head.head":
        return (int(text["vocab_size"]), int(text["dspark_markov_rank"]))
    return None


def _validate_expected_exl3_shape(
    loader,
    prefix: str,
    n_dim: int,
    k_dim: int,
    expected_shape: tuple[int, int] | None,
) -> None:
    expected = (
        expected_shape
        if expected_shape is not None
        else expected_exl3_linear_shape(getattr(loader, "config", None), prefix)
    )
    if expected is not None and (n_dim, k_dim) != expected:
        raise ValueError(
            f"{prefix}: expected global EXL3 source shape {expected}, got {(n_dim, k_dim)}"
        )


def _loader_manifest_names(loader):
    fn = getattr(loader, "_manifest_names", None)
    if callable(fn):
        return fn()
    manifest = getattr(loader, "manifest", None)
    tensors = None if manifest is None else getattr(manifest, "tensors", None)
    if tensors is not None:
        return tensors
    return loader._sources


def _has_sliced_wo_a(loader, attn_prefix: str, names) -> bool:
    cached = getattr(loader, "_wo_a_sliced_prefixes", None)
    if cached is not None and names is getattr(loader, "_all_names", None):
        return attn_prefix in cached
    slice_prefix = f"{attn_prefix}.wo_a.slice."
    return any(k.startswith(slice_prefix) for k in names)


def _validate_exl3_representation_exclusivity(
    loader,
    prefix: str,
) -> None:
    """Reject conflicting dense ``.weight`` + EXL3 companions or competing sliced/unsliced ``wo_a`` tensors."""
    names = _loader_manifest_names(loader)
    exl3_keys = tuple(
        f"{prefix}.{suffix}"
        for suffix in ("trellis", "suh", "svh", "mul1")
        if f"{prefix}.{suffix}" in names
    )
    if f"{prefix}.weight" in names and exl3_keys:
        raise ValueError(
            f"{prefix}: conflicting dense {prefix}.weight and EXL3 tensor(s) "
            f"({", ".join(exl3_keys)}) on the same projection"
        )
    if prefix.endswith(".attn.wo_a"):
        attn_prefix = prefix[: -len(".wo_a")]
        if _has_sliced_wo_a(loader, attn_prefix, names):
            raise ValueError(
                f"{prefix}: conflicting unsliced {prefix}.* and sliced "
                f"({prefix}.slice.*) representations on the same attention layer"
            )
    elif ".attn.wo_a.slice." in prefix:
        wo_a_prefix = prefix.split(".slice.", 1)[0]
        unsliced = tuple(
            f"{wo_a_prefix}.{suffix}"
            for suffix in ("weight", "scale", "trellis", "suh", "svh", "mul1")
            if f"{wo_a_prefix}.{suffix}" in names
        )
        if unsliced:
            raise ValueError(
                f"{wo_a_prefix}: conflicting sliced ({wo_a_prefix}.slice.*) and unsliced "
                f"({", ".join(unsliced)}) representations on the same attention layer"
            )


def _inspect_exl3_linear_sources(loader, prefix: str):
    _validate_exl3_representation_exclusivity(loader, prefix)
    keys = (f"{prefix}.trellis", f"{prefix}.suh", f"{prefix}.svh", f"{prefix}.mul1")
    missing = [k for k in keys if k not in loader._sources]
    if missing:
        raise ValueError(f"{prefix}: missing EXL3 tensor(s): {', '.join(missing)}")
    trellis_src, suh_src, svh_src, mul1_src = (loader._sources[k] for k in keys)
    if trellis_src.dtype != torch.int16 or len(trellis_src.shape) != 3:
        raise ValueError(
            f"{prefix}.trellis: expected 3D int16, got {trellis_src.dtype} {tuple(trellis_src.shape)}"
        )
    k_tiles, n_tiles, tile_i16 = trellis_src.shape
    _exl3_bits_from_tile_i16(
        int(tile_i16), allowed=EXL3_DENSE_BITS, name=f"{prefix}.trellis"
    )
    k_dim, n_dim = k_tiles * 16, n_tiles * 16
    if k_dim % EXL3_HADAMARD_BLOCK_SIZE != 0 or n_dim % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(
            f"{prefix}: EXL3 MUL1 requires K and N divisible by 128, got K={k_dim}, N={n_dim}"
        )
    if suh_src.dtype != torch.float16 or tuple(suh_src.shape) != (k_dim,):
        raise ValueError(
            f"{prefix}.suh: expected fp16[{k_dim}], got {suh_src.dtype} {tuple(suh_src.shape)}"
        )
    if svh_src.dtype != torch.float16 or tuple(svh_src.shape) != (n_dim,):
        raise ValueError(
            f"{prefix}.svh: expected fp16[{n_dim}], got {svh_src.dtype} {tuple(svh_src.shape)}"
        )
    if mul1_src.dtype not in (torch.int32, torch.uint32, torch.int64):
        raise ValueError(
            f"{prefix}.mul1: expected integer scalar, got {mul1_src.dtype}"
        )
    return trellis_src, suh_src, svh_src, mul1_src, n_dim, k_dim, tile_i16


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
    pad: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
    temporary: bool = False,
    chunk_n: int = _DEFAULT_CHUNK_N,
    expected_shape: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Dequantize a requested ``(rows, columns)`` slice of an EXL3 MUL1 linear layer into dense storage.

    Reads only the enclosing 128-aligned Hadamard blocks from ``loader._sources`` and processes
    rows in bounded chunks so transient GPU memory stays small even for wide vocabulary heads.
    """
    loader._require_open()
    trellis_src, suh_src, svh_src, mul1_src, n_dim, k_dim, tile_i16 = (
        _inspect_exl3_linear_sources(loader, prefix)
    )
    _validate_expected_exl3_shape(loader, prefix, n_dim, k_dim, expected_shape)

    r0, r1 = _aligned_range(rows, max(n_dim, rows[1]) if pad and rows else n_dim, 1)
    c0, c1 = _aligned_range(
        columns, max(k_dim, columns[1]) if pad and columns else k_dim, 1
    )
    alloc_zeros = torch.zeros if temporary else persistent_zeros
    out = alloc_zeros((r1 - r0, c1 - c0), dtype=out_dtype, device=loader.device)

    nr = max(0, min(r1, n_dim) - r0)
    nc = max(0, min(c1, k_dim) - c0)
    if nr == 0 or nc == 0:
        _validate_source_mul1(loader, mul1_src, prefix=prefix)
        return out

    kb0 = (c0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    kb1 = (
        (c0 + nc + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE
    ) * EXL3_HADAMARD_BLOCK_SIZE
    kt0, kt1 = kb0 // 16, kb1 // 16
    nb0 = (r0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    nb1 = (
        (r0 + nr + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE
    ) * EXL3_HADAMARD_BLOCK_SIZE

    mul1_buf = torch.empty(mul1_src.shape, dtype=mul1_src.dtype, device=loader.device)
    suh_blk = torch.empty((kb1 - kb0,), dtype=torch.float16, device=loader.device)
    loader._copy(mul1_buf, mul1_src, numeric=False)
    loader._copy(suh_blk, suh_src[kb0:kb1], numeric=False)

    cache = getattr(loader, "_exl3_cache", None)
    lut = mul1_codebook_lut(loader.device, cache=cache)
    h128 = hadamard_128_matrix(loader.device, cache=cache)
    col_off = c0 - kb0

    for cn0 in range(nb0, nb1, chunk_n):
        cn1 = min(cn0 + chunk_n, nb1)
        nt0, nt1 = cn0 // 16, cn1 // 16
        trellis_chunk = torch.empty(
            (kt1 - kt0, nt1 - nt0, tile_i16), dtype=torch.int16, device=loader.device
        )
        svh_chunk = torch.empty((cn1 - cn0,), dtype=torch.float16, device=loader.device)
        loader._copy(trellis_chunk, trellis_src[kt0:kt1, nt0:nt1, :], numeric=False)
        loader._copy(svh_chunk, svh_src[cn0:cn1], numeric=False)
        loader._session.flush()
        if mul1_buf is not None:
            validate_mul1_sentinel(mul1_buf, name=f"{prefix}.mul1")
            mul1_buf = None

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


@torch.no_grad()
def quantize_mul1_source_to_mxfp8_blocks(
    loader,
    prefix: str,
    *,
    rows: tuple[int, int] | None = None,
    columns: tuple[int, int] | None = None,
    pad: bool = False,
    temporary: bool = True,
    k_alignment: int = 128,
    chunk_n: int = _DEFAULT_CHUNK_N,
    expected_shape: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Dequantize an EXL3 MUL1 dense projection slice and quantize it to native ``(1, 32)`` MXFP8 blocks.

    Returns ``(values_fp8, scales_u8, 1, 32)`` matching ``BlockFP8WeightLoader._dense_blocks`` so
    ``_pack_blocks`` and ``wo_projection.pack_weights`` consume it without downstream changes.
    """
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    loader._require_open()
    trellis_src, suh_src, svh_src, mul1_src, n_dim, k_dim, tile_i16 = (
        _inspect_exl3_linear_sources(loader, prefix)
    )
    _validate_expected_exl3_shape(loader, prefix, n_dim, k_dim, expected_shape)

    r0, r1 = _aligned_range(rows, max(n_dim, rows[1]) if pad and rows else n_dim, 1)
    c0, c1 = _aligned_range(
        columns, max(k_dim, columns[1]) if pad and columns else k_dim, 32
    )
    out_rows, out_cols = r1 - r0, c1 - c0
    allocate = torch.empty if temporary or out_cols % k_alignment else persistent_empty
    values = allocate(
        (out_rows, out_cols), dtype=torch.float8_e4m3fn, device=loader.device
    )
    scales = torch.empty(
        (out_rows, out_cols // 32), dtype=torch.uint8, device=loader.device
    )

    nr = max(0, min(r1, n_dim) - r0)
    nc = max(0, min(c1, k_dim) - c0)
    if nr != out_rows or nc != out_cols:
        values.zero_()
        scales.fill_(127)
    if nr == 0 or nc == 0:
        _validate_source_mul1(loader, mul1_src, prefix=prefix)
        return values, scales, 1, 32

    kb0 = (c0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    kb1 = (
        (c0 + nc + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE
    ) * EXL3_HADAMARD_BLOCK_SIZE
    kt0, kt1 = kb0 // 16, kb1 // 16
    nb0 = (r0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    nb1 = (
        (r0 + nr + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE
    ) * EXL3_HADAMARD_BLOCK_SIZE

    mul1_buf = torch.empty(mul1_src.shape, dtype=mul1_src.dtype, device=loader.device)
    suh_blk = torch.empty((kb1 - kb0,), dtype=torch.float16, device=loader.device)
    loader._copy(mul1_buf, mul1_src, numeric=False)
    loader._copy(suh_blk, suh_src[kb0:kb1], numeric=False)

    cache = getattr(loader, "_exl3_cache", None)
    lut = mul1_codebook_lut(loader.device, cache=cache)
    h128 = hadamard_128_matrix(loader.device, cache=cache)
    col_off = c0 - kb0

    for cn0 in range(nb0, nb1, chunk_n):
        cn1 = min(cn0 + chunk_n, nb1)
        nt0, nt1 = cn0 // 16, cn1 // 16
        trellis_chunk = torch.empty(
            (kt1 - kt0, nt1 - nt0, tile_i16), dtype=torch.int16, device=loader.device
        )
        svh_chunk = torch.empty((cn1 - cn0,), dtype=torch.float16, device=loader.device)
        loader._copy(trellis_chunk, trellis_src[kt0:kt1, nt0:nt1, :], numeric=False)
        loader._copy(svh_chunk, svh_src[cn0:cn1], numeric=False)
        loader._session.flush()
        if mul1_buf is not None:
            validate_mul1_sentinel(mul1_buf, name=f"{prefix}.mul1")
            mul1_buf = None

        q_kn = dequantize_mul1_tiles(trellis_chunk, lut=lut, cache=cache)
        del trellis_chunk
        w_nk = _apply_h128_and_scales(q_kn, suh_blk, svh_chunk, h128)
        del q_kn, svh_chunk

        ov0 = max(cn0, r0)
        ov1 = min(cn1, r0 + nr)
        if ov1 > ov0:
            sub_bf16 = (
                w_nk[ov0 - cn0 : ov1 - cn0, col_off : col_off + nc]
                .to(torch.bfloat16)
                .contiguous()
            )
            del w_nk
            block = quantize_mxfp8_rows_torch(sub_bf16)
            del sub_bf16
            values[ov0 - r0 : ov1 - r0, :nc].copy_(block.values)
            scales[ov0 - r0 : ov1 - r0, : nc // 32].copy_(
                block.scale_rows.view(torch.uint8).reshape(ov1 - ov0, nc // 32)
            )
            del block
        else:
            del w_nk

    del suh_blk
    return values, scales, 1, 32


_FP8_E4M3_MAX = 448.0


def _quantize_fp32_to_mxfp8_blocks(
    chunk_f32: torch.Tensor, *, name: str = "EXL3 dense weight", check_finite: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D FP32 ``[rows, cols]`` chunk (``cols % 32 == 0``) directly to ``(1, 32)`` MXFP8.

    Uses the same UE8M0 power-of-two scale law as ``b12x.quantization.mxfp8.quantize_mxfp8_rows_torch``
    while avoiding intermediate BF16 double-rounding for FP16/FP32 inputs and supporting any
    32-column-aligned width.
    """
    if check_finite and not bool(torch.isfinite(chunk_f32).all()):
        raise ValueError(
            f"{name}: floating-point weight contains non-finite (NaN or Inf) values"
        )
    rows, cols = chunk_f32.shape
    chunks = cols // 32
    blocked = chunk_f32.reshape(rows, chunks, 32)
    max_abs = blocked.abs().amax(dim=-1)
    safe = torch.where(
        max_abs > 0,
        max_abs / _FP8_E4M3_MAX,
        torch.ones_like(max_abs),
    )
    exponent = torch.ceil(torch.log2(safe)).clamp(-127, 127)
    scale_u8 = (exponent + 127).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(max_abs), exponent.to(torch.int32))
    quant = (blocked / scale.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    values_fp8 = quant.to(torch.float8_e4m3fn).reshape(rows, cols)
    return values_fp8, scale_u8


@torch.no_grad()
def quantize_float_source_to_mxfp8_blocks(
    loader,
    prefix: str,
    *,
    rows: tuple[int, int] | None = None,
    columns: tuple[int, int] | Sequence[tuple[int, int]] | None = None,
    pad: bool = False,
    temporary: bool = True,
    k_alignment: int = 128,
    chunk_n: int = _DEFAULT_CHUNK_N,
    expected_shape: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Quantize an unquantized floating-point ``.weight`` slice (or sequence of column slices) to ``(1, 32)`` MXFP8.

    Returns ``(values_fp8, scales_u8, 1, 32)`` matching ``BlockFP8WeightLoader._dense_blocks`` so
    ``load_linear``, ``load_linear_group``, and ``load_linear_columns`` (such as FP16 ``engram.wkv``)
    consume it without downstream changes. Quantizes directly through FP32 without BF16 double-rounding.
    """
    loader._require_open()
    _validate_exl3_representation_exclusivity(loader, prefix)
    names = _loader_manifest_names(loader)
    if f"{prefix}.scale" in names:
        raise ValueError(
            f"{prefix}: conflicting floating-point {prefix}.weight and {prefix}.scale on the same projection"
        )
    weight_key = f"{prefix}.weight"
    if weight_key not in loader._sources:
        raise ValueError(f"{prefix}: missing floating-point weight tensor {weight_key}")
    weight_src = loader._sources[weight_key]
    if len(weight_src.shape) != 2 or weight_src.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError(
            f"{weight_key}: expected 2D float16/bfloat16/float32 weight, "
            f"got {weight_src.dtype} {tuple(weight_src.shape)}"
        )
    if chunk_n <= 0:
        raise ValueError("chunk_n must be positive")

    n_dim, k_dim = int(weight_src.shape[0]), int(weight_src.shape[1])
    _validate_expected_exl3_shape(loader, prefix, n_dim, k_dim, expected_shape)

    r0, r1 = _aligned_range(rows, max(n_dim, rows[1]) if pad and rows else n_dim, 1)
    if columns is None:
        col_ranges: tuple[tuple[int, int], ...] = (_aligned_range(None, k_dim, 32),)
        multi_slice = False
    elif (
        isinstance(columns, tuple)
        and len(columns) == 2
        and isinstance(columns[0], int)
        and isinstance(columns[1], int)
    ):
        col_ranges = (
            _aligned_range(
                columns, max(k_dim, columns[1]) if pad else k_dim, 32
            ),
        )
        multi_slice = False
    else:
        raw_ranges = tuple(columns)
        if not raw_ranges:
            raise ValueError(f"{prefix}: expected at least one column range")
        if pad:
            raise ValueError(f"{prefix}: pad=True is not supported with multiple column ranges")
        col_ranges = tuple(_aligned_range(rng, k_dim, 32) for rng in raw_ranges)
        multi_slice = True

    out_rows = r1 - r0
    out_cols = sum(c1 - c0 for c0, c1 in col_ranges)
    allocate = torch.empty if temporary or out_cols % k_alignment else persistent_empty
    values = allocate(
        (out_rows, out_cols), dtype=torch.float8_e4m3fn, device=loader.device
    )
    scales = torch.empty(
        (out_rows, out_cols // 32), dtype=torch.uint8, device=loader.device
    )

    nr = max(0, min(r1, n_dim) - r0)
    if not multi_slice:
        c0, c1 = col_ranges[0]
        nc = max(0, min(c1, k_dim) - c0)
        if nr != out_rows or nc != out_cols:
            values.zero_()
            scales.fill_(127)
        if nr == 0 or nc == 0:
            return values, scales, 1, 32
        if nc % 32 != 0:
            raise ValueError(
                f"{weight_key}: valid column span {nc} must be divisible by 32 for MXFP8 quantization"
            )
        valid_ranges: tuple[tuple[int, int], ...] = ((c0, c0 + nc),)
        valid_cols = nc
    else:
        if nr != out_rows:
            values.zero_()
            scales.fill_(127)
        if nr == 0 or out_cols == 0:
            return values, scales, 1, 32
        valid_ranges = col_ranges
        valid_cols = out_cols

    nonfinite = torch.zeros((), dtype=torch.bool, device=loader.device)
    for cn0 in range(r0, r0 + nr, chunk_n):
        cn1 = min(cn0 + chunk_n, r0 + nr)
        raw_chunk = torch.empty(
            (cn1 - cn0, valid_cols), dtype=weight_src.dtype, device=loader.device
        )
        cursor = 0
        for sc0, sc1 in valid_ranges:
            width = sc1 - sc0
            loader._copy(
                raw_chunk[:, cursor : cursor + width],
                weight_src[cn0:cn1, sc0:sc1],
                numeric=False,
            )
            cursor += width
        loader._session.flush()
        chunk_f32 = (
            raw_chunk
            if raw_chunk.dtype == torch.float32
            else raw_chunk.to(torch.float32)
        )
        del raw_chunk
        nonfinite = nonfinite | (~torch.isfinite(chunk_f32)).any()
        q_vals, q_scales = _quantize_fp32_to_mxfp8_blocks(
            chunk_f32, name=weight_key, check_finite=False
        )
        del chunk_f32
        values[cn0 - r0 : cn1 - r0, :valid_cols].copy_(q_vals)
        scales[cn0 - r0 : cn1 - r0, : valid_cols // 32].copy_(q_scales)
        del q_vals, q_scales

    if bool(nonfinite):
        raise ValueError(
            f"{weight_key}: floating-point weight contains non-finite (NaN or Inf) values"
        )
    return values, scales, 1, 32


def _validate_exl3_attention_groups(
    prefix: str, groups: tuple[int, int], *, o_groups: int, o_rank: int, pad: bool
) -> tuple[int, int]:
    g0, g1 = groups
    if g0 < 0 or g1 <= g0 or g0 % o_rank != 0 or g1 % o_rank != 0:
        raise ValueError(
            f"{prefix}: attention output group range {groups} must align to o_lora_rank={o_rank}"
        )
    if not pad and g1 > o_groups * o_rank:
        raise ValueError(
            f"{prefix}: group range {groups} exceeds o_groups * o_lora_rank ({o_groups * o_rank})"
        )
    return g0, g1


@torch.no_grad()
def _load_exl3_wo_b_blocks(
    loader,
    prefix: str,
    groups: tuple[int, int],
    *,
    pad: bool = False,
    k_alignment: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load ONLY ``{prefix}.wo_b`` MXFP8 values and expanded ``(1, 32)`` UE8M0 scales.

    Values are allocated persistently when ``(groups[1] - groups[0]) % k_alignment == 0``
    and transiently otherwise; scales are always allocated transiently.
    """
    loader._require_open()
    text = loader.config.text
    o_groups = int(text["o_groups"])
    o_rank = int(text["o_lora_rank"])
    hidden = int(text["hidden_size"])
    g0, g1 = _validate_exl3_attention_groups(
        prefix, groups, o_groups=o_groups, o_rank=o_rank, pad=pad
    )
    k = g1 - g0
    wo_b_prefix = f"{prefix}.wo_b"
    _validate_exl3_representation_exclusivity(loader, wo_b_prefix)
    names = _loader_manifest_names(loader)
    if (
        f"{wo_b_prefix}.weight" in loader._sources
        and f"{wo_b_prefix}.scale" not in names
        and loader._sources[f"{wo_b_prefix}.weight"].dtype
        in (torch.float16, torch.bfloat16, torch.float32)
    ):
        b, sb, _, _ = quantize_float_source_to_mxfp8_blocks(
            loader,
            wo_b_prefix,
            columns=(g0, g1),
            pad=pad,
            temporary=False,
            k_alignment=k_alignment,
            expected_shape=(hidden, o_groups * o_rank),
        )
    elif (
        f"{wo_b_prefix}.weight" not in names
        and f"{wo_b_prefix}.trellis" in loader._sources
    ):
        b, sb, _, _ = quantize_mul1_source_to_mxfp8_blocks(
            loader,
            wo_b_prefix,
            columns=(g0, g1),
            pad=pad,
            temporary=False,
            k_alignment=k_alignment,
            expected_shape=(hidden, o_groups * o_rank),
        )
    elif hasattr(loader, "_dense_blocks"):
        b, sb, rb, cb = loader._dense_blocks(
            wo_b_prefix,
            columns=(g0, g1),
            pad=pad,
            temporary=False,
            k_alignment=k_alignment,
        )
        loader._session.flush()
        if (rb, cb) != (1, 32):
            sb = sb.repeat_interleave(rb, dim=0).repeat_interleave(cb // 32, dim=1)
    else:
        b, sb, _, _ = quantize_mul1_source_to_mxfp8_blocks(
            loader,
            wo_b_prefix,
            columns=(g0, g1),
            pad=pad,
            temporary=False,
            k_alignment=k_alignment,
            expected_shape=(hidden, o_groups * o_rank),
        )
    if tuple(b.shape) != (hidden, k):
        raise ValueError(
            f"{wo_b_prefix}: expected shape {(hidden, k)}, got {tuple(b.shape)}"
        )
    return b, sb


@torch.no_grad()
def load_exl3_attention_wo_b(
    loader,
    prefix: str,
    groups: tuple[int, int],
    *,
    pad: bool = False,
    retain_scale_rows: bool = False,
):
    """Pack ONLY full/sliced EXL3 ``wo_b`` MXFP8 rows without loading ``wo_a.slice.*``."""
    from b12x.gemm.blockscaled import pack_mxfp8_linear_weight

    k = groups[1] - groups[0]
    k_alignment = 64 if k % 128 != 0 else 128
    b, sb = _load_exl3_wo_b_blocks(
        loader, prefix, groups, pad=pad, k_alignment=k_alignment
    )
    if retain_scale_rows and k % k_alignment == 0:
        sb = persistent_copy(sb)
    packed = pack_mxfp8_linear_weight(
        b,
        sb.view(torch.float8_e8m0fnu),
        allocate=persistent_empty,
        k_alignment=k_alignment,
        retain_scale_rows=bool(retain_scale_rows),
    )
    return packed.weight


@torch.no_grad()
def load_exl3_attention_output(
    loader, prefix: str, groups: tuple[int, int], *, pad: bool = False
):
    """Reassemble sliced EXL3 ``wo_a.slice.{0..7}`` and ``wo_b`` into packed MXFP8 ``wo_projection`` weights."""
    from b12x.gemm import wo_projection

    loader._require_open()
    text = loader.config.text
    o_groups = int(text["o_groups"])
    o_rank = int(text["o_lora_rank"])
    group_width = int(text["num_attention_heads"]) * int(text["head_dim"]) // o_groups
    names = _loader_manifest_names(loader)
    unsliced_wo_a = [
        f"{prefix}.wo_a.{suffix}"
        for suffix in ("weight", "scale", "trellis", "suh", "svh", "mul1")
        if f"{prefix}.wo_a.{suffix}" in names
    ]
    if unsliced_wo_a:
        raise ValueError(
            f"{prefix}.wo_a: conflicting sliced ({prefix}.wo_a.slice.*) and unsliced "
            f"({", ".join(unsliced_wo_a)}) representations on the same attention layer"
        )
    for grp in range(o_groups):
        slice_prefix = f"{prefix}.wo_a.slice.{grp}"
        slice_exl3 = [
            f"{slice_prefix}.{suffix}"
            for suffix in ("trellis", "suh", "svh", "mul1")
            if f"{slice_prefix}.{suffix}" in names
        ]
        if f"{slice_prefix}.weight" in names and slice_exl3:
            raise ValueError(
                f"{slice_prefix}: conflicting dense {slice_prefix}.weight and EXL3 tensor(s) "
                f"({", ".join(slice_exl3)}) on the same projection"
            )
    g0, g1 = _validate_exl3_attention_groups(
        prefix, groups, o_groups=o_groups, o_rank=o_rank, pad=pad
    )
    first_group = g0 // o_rank
    num_groups = (g1 - g0) // o_rank

    a = persistent_empty(
        (num_groups * o_rank, group_width),
        dtype=torch.float8_e4m3fn,
        device=loader.device,
    )
    sa = torch.empty(
        (num_groups * o_rank, group_width // 32),
        dtype=torch.uint8,
        device=loader.device,
    )
    live_indices = [idx for idx in range(num_groups) if first_group + idx < o_groups]
    all_live_exl3 = (
        bool(live_indices)
        and o_rank <= _DEFAULT_CHUNK_N
        and o_rank % EXL3_HADAMARD_BLOCK_SIZE == 0
        and group_width % EXL3_HADAMARD_BLOCK_SIZE == 0
        and all(
            f"{prefix}.wo_a.slice.{first_group + idx}.weight" not in names
            and f"{prefix}.wo_a.slice.{first_group + idx}.trellis" in loader._sources
            for idx in live_indices
        )
    )
    if all_live_exl3:
        from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

        inspected = []
        for idx in live_indices:
            grp = first_group + idx
            slice_prefix = f"{prefix}.wo_a.slice.{grp}"
            trellis_src, suh_src, svh_src, mul1_src, n_dim, k_dim, tile_i16 = (
                _inspect_exl3_linear_sources(loader, slice_prefix)
            )
            _validate_expected_exl3_shape(
                loader, slice_prefix, n_dim, k_dim, (o_rank, group_width)
            )
            if (n_dim, k_dim) != (o_rank, group_width):
                raise ValueError(
                    f"{slice_prefix}: expected slice shape {(o_rank, group_width)}, "
                    f"got {(n_dim, k_dim)}"
                )
            inspected.append((idx, slice_prefix, trellis_src, suh_src, svh_src, mul1_src, tile_i16))
        staged = []
        for idx, slice_prefix, trellis_src, suh_src, svh_src, mul1_src, tile_i16 in inspected:
            mul1_buf = torch.empty(mul1_src.shape, dtype=mul1_src.dtype, device=loader.device)
            suh_blk = torch.empty((group_width,), dtype=torch.float16, device=loader.device)
            trellis_chunk = torch.empty(
                (group_width // 16, o_rank // 16, tile_i16),
                dtype=torch.int16,
                device=loader.device,
            )
            svh_chunk = torch.empty((o_rank,), dtype=torch.float16, device=loader.device)
            loader._copy(mul1_buf, mul1_src, numeric=False)
            loader._copy(suh_blk, suh_src[:group_width], numeric=False)
            loader._copy(
                trellis_chunk,
                trellis_src[: group_width // 16, : o_rank // 16, :],
                numeric=False,
            )
            loader._copy(svh_chunk, svh_src[:o_rank], numeric=False)
            staged.append((idx, slice_prefix, mul1_buf, suh_blk, trellis_chunk, svh_chunk))
        loader._session.flush()
        for _, slice_prefix, mul1_buf, _, _, _ in staged:
            if mul1_buf.numel() != 1 or mul1_buf.dtype not in (
                torch.int32,
                torch.uint32,
                torch.int64,
            ):
                validate_mul1_sentinel(mul1_buf, name=f"{slice_prefix}.mul1")
        sent_masked = (
            torch.stack([item[2].reshape(()).to(torch.int64) for item in staged])
            & 0xFFFFFFFF
        )
        if not bool(torch.all(sent_masked == EXL3_MUL1_SENTINEL)):
            for _, slice_prefix, mul1_buf, _, _, _ in staged:
                validate_mul1_sentinel(mul1_buf, name=f"{slice_prefix}.mul1")

        cache = getattr(loader, "_exl3_cache", None)
        lut = mul1_codebook_lut(loader.device, cache=cache)
        h128 = hadamard_128_matrix(loader.device, cache=cache)
        for idx, _, _, suh_blk, trellis_chunk, svh_chunk in staged:
            r_start = idx * o_rank
            r_stop = r_start + o_rank
            q_kn = dequantize_mul1_tiles(trellis_chunk, lut=lut, cache=cache)
            w_nk = _apply_h128_and_scales(q_kn, suh_blk, svh_chunk, h128)
            del q_kn
            sub_bf16 = w_nk.to(torch.bfloat16).contiguous()
            del w_nk
            block = quantize_mxfp8_rows_torch(sub_bf16)
            del sub_bf16
            a[r_start:r_stop].copy_(block.values)
            sa[r_start:r_stop].copy_(
                block.scale_rows.view(torch.uint8).reshape(o_rank, group_width // 32)
            )
            del block
        del staged
        for idx in range(num_groups):
            if first_group + idx >= o_groups:
                r_start = idx * o_rank
                r_stop = r_start + o_rank
                a[r_start:r_stop].zero_()
                sa[r_start:r_stop].fill_(127)
    else:
        for idx in range(num_groups):
            grp = first_group + idx
            r_start = idx * o_rank
            r_stop = r_start + o_rank
            if grp < o_groups:
                slice_prefix = f"{prefix}.wo_a.slice.{grp}"
                if (
                    f"{slice_prefix}.weight" in loader._sources
                    and f"{slice_prefix}.scale" not in names
                    and loader._sources[f"{slice_prefix}.weight"].dtype
                    in (torch.float16, torch.bfloat16, torch.float32)
                ):
                    vals, sc, _, _ = quantize_float_source_to_mxfp8_blocks(
                        loader,
                        slice_prefix,
                        temporary=True,
                        expected_shape=(o_rank, group_width),
                    )
                elif f"{slice_prefix}.weight" not in names and f"{slice_prefix}.trellis" in loader._sources:
                    vals, sc, _, _ = quantize_mul1_source_to_mxfp8_blocks(
                        loader,
                        slice_prefix,
                        temporary=True,
                        expected_shape=(o_rank, group_width),
                    )
                elif hasattr(loader, "_dense_blocks"):
                    vals, sc, ra, ca = loader._dense_blocks(slice_prefix, temporary=True)
                    loader._session.flush()
                    if (ra, ca) != (1, 32):
                        sc = sc.repeat_interleave(ra, dim=0).repeat_interleave(ca // 32, dim=1)
                else:
                    vals, sc, _, _ = quantize_mul1_source_to_mxfp8_blocks(
                        loader,
                        slice_prefix,
                        temporary=True,
                        expected_shape=(o_rank, group_width),
                    )
                if tuple(vals.shape) != (o_rank, group_width):
                    raise ValueError(
                        f"{slice_prefix}: expected slice shape {(o_rank, group_width)}, "
                        f"got {tuple(vals.shape)}"
                    )
                a[r_start:r_stop].copy_(vals)
                sa[r_start:r_stop].copy_(sc)
                del vals, sc
            else:
                a[r_start:r_stop].zero_()
                sa[r_start:r_stop].fill_(127)

    b, sb = _load_exl3_wo_b_blocks(
        loader, prefix, (g0, g1), pad=pad, k_alignment=128
    )
    return wo_projection.pack_weights(
        a,
        sa.view(torch.float8_e8m0fnu),
        b,
        sb.view(torch.float8_e8m0fnu),
        groups=num_groups,
        group_width=group_width,
        rank=o_rank,
        hidden=int(text["hidden_size"]),
        block_size=(1, 32),
        allocate=persistent_empty,
    )


@torch.no_grad()
def load_exl3_mul1_experts(
    loader,
    prefixes: list[str] | tuple[str, ...],
    *,
    hidden_size: int,
    intermediate_size: int,
    intermediate_range: tuple[int, int] | None,
    swiglu_limit: float | None,
    layer: int | None = None,
    draft: bool = False,
):
    """Load uniform per-layer EXL3 MUL1 routed experts directly into ``b12x.moe.fused_moe`` without requantization."""
    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.trellis_codebooks import trellis_uniform_rate_byte

    loader._require_open()
    prefixes = tuple(prefixes)
    num_experts = len(prefixes)
    if num_experts <= 0:
        raise ValueError("EXL3 routed expert layer requires at least one expert")
    if hidden_size <= 0 or hidden_size % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(
            f"EXL3 MUL1 experts require hidden_size divisible by 128, got {hidden_size}"
        )
    if intermediate_size <= 0 or intermediate_size % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(
            f"EXL3 MUL1 experts require intermediate_size divisible by 128, got {intermediate_size}"
        )

    first, last = _aligned_range(
        intermediate_range, intermediate_size, EXL3_SLOT_CHANNELS
    )
    local_inter = last - first
    if (
        first % EXL3_HADAMARD_BLOCK_SIZE != 0
        or local_inter % EXL3_HADAMARD_BLOCK_SIZE != 0
    ):
        raise ValueError(
            f"EXL3 MUL1 intermediate_range {(first, last)} must start and span on "
            f"{EXL3_HADAMARD_BLOCK_SIZE}-channel Hadamard blocks (also divisible by {EXL3_SLOT_CHANNELS})"
        )
    if local_inter <= 0:
        raise ValueError(
            f"EXL3 MUL1 intermediate_range {(first, last)} must be non-empty"
        )

    hidden_tiles = hidden_size // 16
    global_inter_tiles = intermediate_size // 16
    first_tile, last_tile = first // 16, last // 16
    slots = local_inter // EXL3_SLOT_CHANNELS
    layer_label = (
        f"{'mtp' if draft else 'layers'}.{layer if layer is not None else '?'}"
    )

    # Fail-closed validation of presence, shapes, dtypes, and uniform bitrate across every expert/projection.
    names = _loader_manifest_names(loader)
    layer_bits: int | float | None = None
    for exp_idx, prefix in enumerate(prefixes):
        for proj in ("w1", "w3", "w2"):
            base = f"{prefix}.{proj}"
            if f"{base}.weight" in names:
                raise ValueError(
                    f"{base}: conflicting dense {base}.weight and EXL3 expert tensors on the same projection"
                )
            for suffix in ("trellis", "suh", "svh", "mul1"):
                key = f"{base}.{suffix}"
                if key not in loader._sources:
                    raise ValueError(f"{layer_label}: missing EXL3 expert tensor {key}")
            t_src = loader._sources[f"{base}.trellis"]
            suh_src = loader._sources[f"{base}.suh"]
            svh_src = loader._sources[f"{base}.svh"]
            m_src = loader._sources[f"{base}.mul1"]
            if t_src.dtype != torch.int16 or len(t_src.shape) != 3:
                raise ValueError(
                    f"{base}.trellis: expected 3D int16, got {t_src.dtype} {tuple(t_src.shape)}"
                )
            tile_i16 = int(t_src.shape[2])
            bits = _exl3_bits_from_tile_i16(
                tile_i16, allowed=EXL3_EXPERT_BITS, name=f"{base}.trellis"
            )
            if layer_bits is None:
                layer_bits = bits
            elif bits != layer_bits:
                raise ValueError(
                    f"{layer_label}: mixed-bitrate EXL3 routed expert layer is unsupported "
                    f"(expected uniform K{layer_bits}, got K{bits} at expert {exp_idx} {proj})"
                )
            if proj in ("w1", "w3"):
                exp_t_shape = (hidden_tiles, global_inter_tiles, tile_i16)
                exp_suh, exp_svh = (hidden_size,), (intermediate_size,)
            else:
                exp_t_shape = (global_inter_tiles, hidden_tiles, tile_i16)
                exp_suh, exp_svh = (intermediate_size,), (hidden_size,)
            if tuple(t_src.shape) != exp_t_shape:
                raise ValueError(
                    f"{base}.trellis: expected shape {exp_t_shape}, got {tuple(t_src.shape)}"
                )
            if suh_src.dtype != torch.float16 or tuple(suh_src.shape) != exp_suh:
                raise ValueError(
                    f"{base}.suh: expected fp16{exp_suh}, got {suh_src.dtype} {tuple(suh_src.shape)}"
                )
            if svh_src.dtype != torch.float16 or tuple(svh_src.shape) != exp_svh:
                raise ValueError(
                    f"{base}.svh: expected fp16{exp_svh}, got {svh_src.dtype} {tuple(svh_src.shape)}"
                )
            if m_src.dtype not in (torch.int32, torch.uint32, torch.int64):
                raise ValueError(
                    f"{base}.mul1: expected integer scalar, got {m_src.dtype}"
                )

    assert layer_bits is not None
    half_bits = _exl3_half_bits(layer_bits, allowed=EXL3_EXPERT_BITS)
    tile_i16 = 8 * half_bits

    with phase(
        loader.progress, f"Load EXL3 MUL1 K{layer_bits} experts ({layer_label})"
    ):
        codes_i16 = torch.empty(
            (slots, num_experts, 3, 2, hidden_tiles, tile_i16),
            dtype=torch.int16,
            device="cpu",
        )
        input_scales = torch.empty(
            (num_experts, 2, hidden_size), dtype=torch.float16, device=loader.device
        )
        intermediate_scales = torch.empty(
            (num_experts, 3, local_inter), dtype=torch.float16, device=loader.device
        )
        output_scales = torch.empty(
            (num_experts, hidden_size), dtype=torch.float16, device=loader.device
        )

        for start_e in range(0, num_experts, _EXPERT_COPY_BATCH):
            count = min(_EXPERT_COPY_BATCH, num_experts - start_e)
            g_buf = torch.empty(
                (count, hidden_tiles, 2 * slots, tile_i16),
                dtype=torch.int16,
                device=loader.device,
            )
            u_buf = torch.empty(
                (count, hidden_tiles, 2 * slots, tile_i16),
                dtype=torch.int16,
                device=loader.device,
            )
            d_buf = torch.empty(
                (count, 2 * slots, hidden_tiles, tile_i16),
                dtype=torch.int16,
                device=loader.device,
            )
            sent_buf = torch.empty((count, 3), dtype=torch.int32, device=loader.device)

            for offset in range(count):
                e = start_e + offset
                prefix = prefixes[e]
                # w1 = gate (matrix 0), w3 = up (matrix 1), w2 = down (matrix 2).
                loader._copy(
                    g_buf[offset],
                    loader._sources[f"{prefix}.w1.trellis"][:, first_tile:last_tile, :],
                    numeric=False,
                )
                loader._copy(
                    u_buf[offset],
                    loader._sources[f"{prefix}.w3.trellis"][:, first_tile:last_tile, :],
                    numeric=False,
                )
                loader._copy(
                    d_buf[offset],
                    loader._sources[f"{prefix}.w2.trellis"][first_tile:last_tile, :, :],
                    numeric=False,
                )
                loader._copy(
                    sent_buf[offset, 0],
                    loader._sources[f"{prefix}.w1.mul1"],
                    numeric=False,
                )
                loader._copy(
                    sent_buf[offset, 1],
                    loader._sources[f"{prefix}.w3.mul1"],
                    numeric=False,
                )
                loader._copy(
                    sent_buf[offset, 2],
                    loader._sources[f"{prefix}.w2.mul1"],
                    numeric=False,
                )
                loader._copy(
                    input_scales[e, 0],
                    loader._sources[f"{prefix}.w1.suh"],
                    numeric=False,
                )
                loader._copy(
                    input_scales[e, 1],
                    loader._sources[f"{prefix}.w3.suh"],
                    numeric=False,
                )
                loader._copy(
                    intermediate_scales[e, 0],
                    loader._sources[f"{prefix}.w1.svh"][first:last],
                    numeric=False,
                )
                loader._copy(
                    intermediate_scales[e, 1],
                    loader._sources[f"{prefix}.w3.svh"][first:last],
                    numeric=False,
                )
                loader._copy(
                    intermediate_scales[e, 2],
                    loader._sources[f"{prefix}.w2.suh"][first:last],
                    numeric=False,
                )
                loader._copy(
                    output_scales[e], loader._sources[f"{prefix}.w2.svh"], numeric=False
                )
            loader._session.flush()

            sent_masked = sent_buf.to(torch.int64) & 0xFFFFFFFF
            if not bool(torch.all(sent_masked == EXL3_MUL1_SENTINEL)):
                bad_pos = torch.nonzero(
                    sent_masked != EXL3_MUL1_SENTINEL, as_tuple=False
                )[0]
                bad_off, bad_proj_idx = int(bad_pos[0].item()), int(bad_pos[1].item())
                bad_proj = ("w1", "w3", "w2")[bad_proj_idx]
                bad_val = int(sent_masked[bad_off, bad_proj_idx].item())
                raise ValueError(
                    f"{prefixes[start_e + bad_off]}.{bad_proj}.mul1: expected EXL3 MUL1 sentinel "
                    f"{EXL3_MUL1_SENTINEL:#010x}, got {bad_val:#010x}"
                )

            slot_chunk = torch.empty(
                (slots, count, 3, 2, hidden_tiles, tile_i16),
                dtype=torch.int16,
                device=loader.device,
            )
            slot_chunk[:, :, 0].copy_(
                g_buf.reshape(count, hidden_tiles, slots, 2, tile_i16).permute(
                    2, 0, 3, 1, 4
                )
            )
            slot_chunk[:, :, 1].copy_(
                u_buf.reshape(count, hidden_tiles, slots, 2, tile_i16).permute(
                    2, 0, 3, 1, 4
                )
            )
            slot_chunk[:, :, 2].copy_(
                d_buf.reshape(count, slots, 2, hidden_tiles, tile_i16).permute(
                    1, 0, 2, 3, 4
                )
            )
            codes_i16[:, start_e : start_e + count].copy_(slot_chunk.cpu())
            del g_buf, u_buf, d_buf, sent_buf, slot_chunk

        codes = codes_i16.view(torch.uint8).reshape(
            slots, num_experts * 3 * hidden_tiles * 32 * half_bits
        )
        rate = torch.tensor(
            [trellis_uniform_rate_byte(layer_bits)], dtype=torch.uint8
        )

        trellis_cfg = moe.TrellisConfig.from_dict(
            {
                "version": 2,
                "codebook": "mul1",
                "rate": {"granularity": "uniform"},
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
        source = moe.TrellisSource(
            config=trellis_cfg,
            uniform_bits=layer_bits,
            extent=moe.TrellisExtent(
                global_intermediate_size=intermediate_size,
                first_slot=first // EXL3_SLOT_CHANNELS,
                slot_count=slots,
            ),
        )
        plan = moe.plan_weights(
            source=source,
            activation=moe.ActivationSpec(
                mode="a16",
                nonlinearity="silu",
                swiglu_limit=swiglu_limit,
                io_dtype=torch.bfloat16,
                rotation_dtype=torch.float16,
            ),
            geometry=moe.MoEGeometry(
                num_experts=num_experts,
                hidden_size=hidden_size,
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
            allocate=persistent_empty,
        )
        del codes, codes_i16, weights, input_scales, intermediate_scales, output_scales

    rep = getattr(prepared, "representation", None)
    rep_val = None if rep is None else getattr(rep, "value", None)
    trellis = None if rep_val is None else getattr(rep_val, "trellis", None)
    if trellis is None or getattr(trellis, "codebook", None) != "mul1":
        raise ValueError(
            f"{layer_label}: EXL3 MUL1 preparation did not retain MUL1 TrellisWeightState"
        )
    for field in ("gate_suh", "up_suh", "intermediate_rotations", "down_svh"):
        tensor = getattr(trellis, field, None)
        if isinstance(tensor, torch.Tensor):
            record_numeric_tensor(tensor)
    return prepared


_EXL3_BACKBONE_EXPERT_TRELLIS_RE = re.compile(
    r"\Alayers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.trellis\Z"
)
_EXL3_DRAFT_EXPERT_TRELLIS_RE = re.compile(
    r"\Amtp\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.trellis\Z"
)


def _inspect_component_exl3_layer_bits(
    entries_by_layer: dict[int, list[tuple[Path, str, str]]],
    expected_layers: int,
    *,
    label: str,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
) -> list[int | float | None] | None:
    """Validate every locally available expert trellis header for one component (backbone or draft).

    Preserves exact bitrates for every layer with at least one locally available shard even when
    other shards are absent in a partial cache (setting absent layers to ``None``). Returns
    ``None`` only when no local shard exists for any layer of the component. Raises ``ValueError``
    fail-closed when any locally available header has invalid dtype (not ``I16``), invalid 3D
    tile geometry, unsupported bitrate, or mixed bitrates within a layer.
    """
    if expected_layers <= 0:
        return []
    shard_entries: dict[Path, list[tuple[int, str, str]]] = {}
    for layer in range(expected_layers):
        for shard_path, proj, key in entries_by_layer.get(layer, ()):
            if shard_path.is_file():
                shard_entries.setdefault(shard_path, []).append((layer, proj, key))
    if not shard_entries:
        return None

    from safetensors import SafetensorError, safe_open

    hidden_tiles = None if hidden_size is None else hidden_size // 16
    inter_tiles = None if intermediate_size is None else intermediate_size // 16

    layer_bits: list[int | float | None] = [None] * expected_layers
    for shard_path, items in shard_entries.items():
        try:
            fh_ctx = safe_open(str(shard_path), framework="pt", device="cpu")
        except (SafetensorError, OSError) as exc:
            raise ValueError(
                f"{label}: failed to open EXL3 safetensors shard {shard_path.name}: {exc}"
            ) from exc
        with fh_ctx as fh:
            for layer, proj, key in items:
                try:
                    sl = fh.get_slice(key)
                except (SafetensorError, KeyError, IndexError) as exc:
                    raise ValueError(
                        f"{key}: failed to read EXL3 header from {shard_path.name}: {exc}"
                    ) from exc
                dtype = sl.get_dtype()
                if dtype != "I16":
                    raise ValueError(
                        f"{key}: expected I16 EXL3 trellis dtype, got {dtype}"
                    )
                shape = tuple(int(d) for d in sl.get_shape())
                if len(shape) != 3:
                    raise ValueError(
                        f"{key}: expected 3D EXL3 trellis shape, got {shape}"
                    )
                if hidden_tiles is not None and inter_tiles is not None:
                    expected_grid = (
                        (hidden_tiles, inter_tiles)
                        if proj in ("w1", "w3")
                        else (inter_tiles, hidden_tiles)
                    )
                    if (shape[0], shape[1]) != expected_grid:
                        raise ValueError(
                            f"{key}: expected EXL3 tile grid {expected_grid}, "
                            f"got {(shape[0], shape[1])}"
                        )
                bits = _exl3_bits_from_tile_i16(
                    shape[2], allowed=EXL3_EXPERT_BITS, name=key
                )
                prev = layer_bits[layer]
                if prev is None:
                    layer_bits[layer] = bits
                elif prev != bits:
                    raise ValueError(
                        f"{label}.{layer}: mixed-bitrate EXL3 routed expert layer is unsupported "
                        f"(found K{prev} and K{bits} at {key})"
                    )
    return layer_bits


def _inspect_local_exl3_layer_bits(
    metadata: Path,
    num_layers: int,
    draft_layers: int,
    *,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    num_experts: int | None = None,
    draft_experts: int | None = None,
) -> tuple[list[int | float | None] | None, list[int | float | None] | None, str | None]:
    """Read and validate exact per-layer EXL3 expert bitrates from local safetensors headers.

    Supports indexed (``model.safetensors.index.json``) and single-file (``model.safetensors``)
    checkpoints, including partial local caches. Backbone and draft headers are inspected
    independently: invalid or mixed backbone headers raise immediately, while invalid, mixed,
    or corrupt draft-only headers preserve the exact backbone bitrates and return the draft
    validation error message.
    """
    backbone_entries: dict[int, list[tuple[Path, str, str]]] = {}
    draft_entries: dict[int, list[tuple[Path, str, str]]] = {}

    index_path = metadata / "model.safetensors.index.json"
    single_path = metadata / "model.safetensors"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text())
        except (OSError, ValueError):
            return None, None, None
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            return None, None, None
        def _record_key(shard_path: Path, key: str) -> None:
            m = _EXL3_BACKBONE_EXPERT_TRELLIS_RE.fullmatch(key)
            if m is not None:
                layer = int(m.group(1))
                expert_idx = int(m.group(2))
                if (
                    m.group(1) == str(layer)
                    and m.group(2) == str(expert_idx)
                    and 0 <= layer < num_layers
                    and (num_experts is None or 0 <= expert_idx < num_experts)
                ):
                    backbone_entries.setdefault(layer, []).append(
                        (shard_path, m.group(3), key)
                    )
                return
            m = _EXL3_DRAFT_EXPERT_TRELLIS_RE.fullmatch(key)
            if m is not None:
                layer = int(m.group(1))
                expert_idx = int(m.group(2))
                if (
                    m.group(1) == str(layer)
                    and m.group(2) == str(expert_idx)
                    and 0 <= layer < draft_layers
                    and (draft_experts is None or 0 <= expert_idx < draft_experts)
                ):
                    draft_entries.setdefault(layer, []).append(
                        (shard_path, m.group(3), key)
                    )

        for key, shard in weight_map.items():
            if not isinstance(key, str) or not isinstance(shard, str):
                continue
            _record_key(metadata / shard, key)
    elif single_path.is_file():
        from safetensors import SafetensorError, safe_open

        try:
            fh_ctx = safe_open(str(single_path), framework="pt", device="cpu")
        except (SafetensorError, OSError) as exc:
            raise ValueError(
                f"failed to open EXL3 safetensors file {single_path.name}: {exc}"
            ) from exc
        with fh_ctx as fh:
            for key in fh.keys():
                m = _EXL3_BACKBONE_EXPERT_TRELLIS_RE.fullmatch(key)
                if m is not None:
                    layer = int(m.group(1))
                    expert_idx = int(m.group(2))
                    if (
                        m.group(1) == str(layer)
                        and m.group(2) == str(expert_idx)
                        and 0 <= layer < num_layers
                        and (num_experts is None or 0 <= expert_idx < num_experts)
                    ):
                        backbone_entries.setdefault(layer, []).append(
                            (single_path, m.group(3), key)
                        )
                    continue
                m = _EXL3_DRAFT_EXPERT_TRELLIS_RE.fullmatch(key)
                if m is not None:
                    layer = int(m.group(1))
                    expert_idx = int(m.group(2))
                    if (
                        m.group(1) == str(layer)
                        and m.group(2) == str(expert_idx)
                        and 0 <= layer < draft_layers
                        and (draft_experts is None or 0 <= expert_idx < draft_experts)
                    ):
                        draft_entries.setdefault(layer, []).append(
                            (single_path, m.group(3), key)
                        )
    else:
        return None, None, None

    backbone_bits = _inspect_component_exl3_layer_bits(
        backbone_entries,
        num_layers,
        label="layers",
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )
    draft_bits: list[int | float | None] | None = None
    draft_error: str | None = None
    try:
        draft_bits = _inspect_component_exl3_layer_bits(
            draft_entries,
            draft_layers,
            label="mtp",
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )
    except Exception as exc:
        draft_error = str(exc)
    return backbone_bits, draft_bits, draft_error


def _vision_replicated_bytes(vision_cfg: dict | None, hidden: int) -> int:
    """Resident device bytes for replicated ViT, spatial aligner, and image sentinel tensors."""
    if vision_cfg is None:
        return 0
    v_layers = int(vision_cfg["num_hidden_layers"])
    v_hidden = int(vision_cfg["hidden_size"])
    v_inter = int(vision_cfg["intermediate_size"])
    v_patch = int(vision_cfg["patch_size"])
    v_down = int(vision_cfg["downsample_ratio"])
    patch_in = 3 * v_patch * v_patch
    patch_bytes = (v_hidden * patch_in + v_hidden) * 2
    block_bytes = (
        2 * v_hidden
        + (3 * v_hidden * v_hidden + 3 * v_hidden)
        + (v_hidden * v_hidden + v_hidden)
        + (2 * v_inter * v_hidden)
        + (v_hidden * v_inter)
    ) * 2
    norm_bytes = v_hidden * 2
    align_in = v_down * v_down * v_hidden
    align_bytes = ((hidden * align_in + hidden) + (hidden * hidden + hidden)) * 2
    sentinel_bytes = 3 * hidden * 2
    return patch_bytes + v_layers * block_bytes + norm_bytes + align_bytes + sentinel_bytes


def estimate_exl3_checkpoint_bytes(
    metadata: Path, raw_config: dict, *, include_draft: bool = False
) -> Exl3CheckpointBytes:
    """Compute EXL3 resident device bytes directly from checkpoint geometry and shard headers.

    Avoids deriving non-MoE backbone or draft sizes from ``registry.py`` pre-scaled replacement
    totals. Uses ``mxfp8_packed_bytes`` (``34/32``, covering E4M3 values plus both ``scale_rows``
    and ``scale_mma`` UE8M0 layouts), charges every replicated tensor at full per-rank size,
    reads exact per-layer expert bitrates from local safetensors headers when shards are
    present, and falls back to ``quantization_config.avg_bits`` and ``mtp_bits`` for
    metadata-only inspection.
    """
    text = raw_config["text_config"]
    quant = raw_config["quantization_config"]
    validate_exl3_quantization(quant)

    hidden = int(text["hidden_size"])
    inter = int(text["moe_intermediate_size"])
    vocab = int(text["vocab_size"])
    num_layers = int(text["num_hidden_layers"])
    num_experts = int(text["n_routed_experts"])
    num_heads = int(text["num_attention_heads"])
    head_dim = int(text["head_dim"])
    q_lora = int(text["q_lora_rank"])
    o_groups = int(text["o_groups"])
    o_rank = int(text["o_lora_rank"])
    group_width = num_heads * head_dim // o_groups
    hc_mult = int(text.get("hc_mult", 4))
    hc_rows = hc_mult * 6
    vision_cfg = raw_config.get("vision_config")
    has_vision = vision_cfg is not None
    draft_layers = int(text.get("num_nextn_predict_layers", 3))
    draft_experts = int(text.get("dspark_n_routed_experts", 128))
    draft_targets = len(text.get("dspark_target_layer_ids", (37, 38, 39)))
    markov_rank = int(text.get("dspark_markov_rank", 256))

    # Group-sharded attention projections (partitioned across o_groups via padded_partition).
    per_layer_group_sharded = (
        mxfp8_packed_bytes(num_heads * head_dim, q_lora)
        + mxfp8_packed_bytes(o_groups * o_rank, group_width)
        + mxfp8_packed_bytes(hidden, o_groups * o_rank)
        + num_heads * 4
    )
    # Intermediate-sharded shared expert projections (w1, w3, w2).
    per_layer_shared_inter = (
        2 * mxfp8_packed_bytes(inter, hidden) + mxfp8_packed_bytes(hidden, inter)
    )

    def _per_layer_replicated_non_moe(n_exp: int) -> int:
        bias_count = 2 if has_vision else 1
        return (
            mxfp8_packed_bytes(q_lora + head_dim, hidden)
            + (q_lora + head_dim) * 2
            + n_exp * hidden * 2
            + n_exp * 4 * bias_count
            + 2 * (hc_rows * hc_mult * hidden * 4 + hc_rows * 4 + 3 * 4)
            + 2 * hidden * 2
        )

    engram_layers = text.get("engram_layer_ids", ())
    engram_ngrams = int(text.get("engram_max_ngram_size", 4)) - 1
    engram_in = (
        engram_ngrams
        * int(text.get("engram_n_heads", 8))
        * int(text.get("engram_head_dim", 256))
    )
    engram_out = (hc_mult + 1) * hidden
    engram_sharded_bytes = len(engram_layers) * mxfp8_packed_bytes(engram_out, engram_in)
    engram_replicated_bytes = len(engram_layers) * (hc_mult * hidden * 4)

    kv_source_layers = text.get("kv_source_layer_ids", ())
    compress_ratios = text.get("compress_ratios", ())
    index_heads = int(text.get("index_n_heads", 32))
    index_dim = int(text.get("index_head_dim", 128))
    kv_source_bytes = 0
    for layer_id in kv_source_layers:
        kv_source_bytes += head_dim * hidden * 2 + head_dim * 4
        if layer_id < len(compress_ratios) and compress_ratios[layer_id] == 2:
            kv_source_bytes += head_dim * hidden * 2
        kv_source_bytes += index_dim * head_dim * 2 + index_dim * 2

    index_source_layers = text.get("index_source_layer_ids", ())
    index_source_bytes = len(index_source_layers) * (
        mxfp8_packed_bytes(index_heads * index_dim, q_lora) + index_heads * hidden * 2
    )

    backbone_bits, draft_bits, draft_error = _inspect_local_exl3_layer_bits(
        metadata,
        num_layers,
        draft_layers,
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=num_experts,
        draft_experts=draft_experts,
    )
    if include_draft and draft_error is not None:
        raise ValueError(draft_error)
    raw_avg = quant.get("avg_bits")
    avg_bits = 3.0 if raw_avg is None else _validate_exl3_avg_bits(raw_avg)
    full_avg_routed_w_bytes = int(
        round(num_layers * 3 * num_experts * hidden * inter * avg_bits / 8.0)
    )
    if backbone_bits is not None and all(b is not None for b in backbone_bits):
        routed_w_bytes = sum(
            3
            * num_experts
            * hidden
            * inter
            * _exl3_half_bits(b, allowed=EXL3_EXPERT_BITS)
            // 16
            for b in backbone_bits
            if b is not None
        )
    elif backbone_bits is not None and any(b is not None for b in backbone_bits):
        partial_routed_w_bytes = sum(
            (
                3
                * num_experts
                * hidden
                * inter
                * _exl3_half_bits(b, allowed=EXL3_EXPERT_BITS)
                // 16
            )
            if b is not None
            else int(round(3 * num_experts * hidden * inter * avg_bits / 8.0))
            for b in backbone_bits
        )
        # Never understate below checkpoint-wide avg_bits when some layers are uncached.
        routed_w_bytes = max(partial_routed_w_bytes, full_avg_routed_w_bytes)
    else:
        routed_w_bytes = full_avg_routed_w_bytes

    # intermediate_rotations: [E, 3*I] fp16 (sharded across TP ranks).
    routed_inter_bytes = num_layers * num_experts * 3 * inter * 2
    # gate_suh, up_suh, down_svh: 3 * [E, H] fp16 plus per-expert global scale and unit tensors.
    routed_replicated_bytes = num_layers * (
        num_experts * 3 * hidden * 2 + num_experts * 4 + 8
    )
    backbone_routed_sharded = routed_w_bytes + routed_inter_bytes

    backbone_sharded_group_bytes = num_layers * per_layer_group_sharded
    backbone_sharded_head_bytes = vocab * hidden * 2
    backbone_sharded_inter_bytes = (
        num_layers * per_layer_shared_inter + backbone_routed_sharded
    )
    backbone_replicated_bytes = (
        vocab * hidden * 2
        + hidden * 2
        + num_layers * _per_layer_replicated_non_moe(num_experts)
        + routed_replicated_bytes
        + engram_replicated_bytes
        + kv_source_bytes
        + index_source_bytes
    )
    vision_replicated_bytes = _vision_replicated_bytes(vision_cfg, hidden)

    raw_mtp = quant.get("mtp_bits")
    mtp_bits = 4 if raw_mtp is None else _validate_exl3_mtp_bits(raw_mtp)
    mtp_half_bits = _exl3_half_bits(mtp_bits, allowed=EXL3_EXPERT_BITS)
    full_avg_draft_w_bytes = (
        draft_layers * 3 * draft_experts * hidden * inter * mtp_half_bits // 16
    )
    if draft_bits is not None and all(b is not None for b in draft_bits):
        draft_w_bytes = sum(
            3
            * draft_experts
            * hidden
            * inter
            * _exl3_half_bits(b, allowed=EXL3_EXPERT_BITS)
            // 16
            for b in draft_bits
            if b is not None
        )
    elif draft_bits is not None and any(b is not None for b in draft_bits):
        partial_draft_w_bytes = sum(
            (
                3
                * draft_experts
                * hidden
                * inter
                * _exl3_half_bits(b, allowed=EXL3_EXPERT_BITS)
                // 16
            )
            if b is not None
            else (3 * draft_experts * hidden * inter * mtp_half_bits // 16)
            for b in draft_bits
        )
        draft_w_bytes = max(partial_draft_w_bytes, full_avg_draft_w_bytes)
    else:
        draft_w_bytes = full_avg_draft_w_bytes
    draft_inter_bytes = draft_layers * draft_experts * 3 * inter * 2
    draft_routed_replicated_bytes = draft_layers * (
        draft_experts * 3 * hidden * 2 + draft_experts * 4 + 8
    )
    draft_sharded_group_bytes = draft_layers * per_layer_group_sharded
    draft_sharded_inter_bytes = (
        draft_layers * per_layer_shared_inter + draft_w_bytes + draft_inter_bytes
    )
    draft_main_proj_bytes = mxfp8_packed_bytes(hidden, draft_targets * hidden)
    draft_markov_head_bytes = vocab * markov_rank * 2
    draft_replicated_bytes = (
        draft_layers * _per_layer_replicated_non_moe(draft_experts)
        + draft_routed_replicated_bytes
        + mxfp8_packed_bytes(draft_layers * head_dim, hidden)
        + 2 * hidden * 2
        + vocab * markov_rank * 2
    )
    draft_confidence_head_bytes = (hidden + markov_rank) * 2
    return Exl3CheckpointBytes(
        backbone_sharded_group_bytes=backbone_sharded_group_bytes,
        backbone_sharded_head_bytes=backbone_sharded_head_bytes,
        backbone_sharded_inter_bytes=backbone_sharded_inter_bytes,
        backbone_sharded_engram_bytes=engram_sharded_bytes,
        backbone_replicated_bytes=backbone_replicated_bytes,
        backbone_routed_sharded_bytes=backbone_routed_sharded,
        backbone_routed_replicated_bytes=routed_replicated_bytes,
        draft_sharded_group_bytes=draft_sharded_group_bytes,
        draft_sharded_inter_bytes=draft_sharded_inter_bytes,
        draft_main_proj_bytes=draft_main_proj_bytes,
        draft_markov_head_bytes=draft_markov_head_bytes,
        draft_replicated_bytes=draft_replicated_bytes,
        draft_routed_replicated_bytes=draft_routed_replicated_bytes,
        vision_replicated_bytes=vision_replicated_bytes,
        draft_confidence_head_bytes=draft_confidence_head_bytes,
        num_layers=num_layers,
        draft_layers=draft_layers,
        hidden_size=hidden,
        vocab_size=vocab,
        o_groups=o_groups,
        o_lora_rank=o_rank,
        group_width=group_width,
        draft_validation_error=draft_error,
    )
