# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared ExLlamaV3 MUL1 codebook, tile dequantization, and MXFP8 block-quantization primitives."""

from __future__ import annotations

from collections.abc import Mapping
import math
import numbers

import torch

__all__ = [
    "EXL3_DENSE_BITS",
    "EXL3_EXPERT_BITS",
    "EXL3_HADAMARD_BLOCK_SIZE",
    "EXL3_MUL1_SENTINEL",
    "EXL3_NATIVE_BITS",
    "EXL3_SLOT_CHANNELS",
    "Exl3DequantCache",
    "_apply_h128_and_scales",
    "_exl3_bits_from_tile_i16",
    "_exl3_half_bits",
    "_normalize_exl3_bits",
    "_quantize_fp32_to_mxfp8_blocks",
    "_tile_index_tables",
    "dequantize_mul1_linear",
    "dequantize_mul1_tiles",
    "hadamard_128_matrix",
    "is_exl3_quantization",
    "mul1_codebook_lut",
    "validate_mul1_sentinel",
]

EXL3_MUL1_SENTINEL = 0x83DCD12D
EXL3_HADAMARD_BLOCK_SIZE = 128
EXL3_SLOT_CHANNELS = 32
EXL3_EXPERT_BITS: tuple[int | float, ...] = (1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
EXL3_NATIVE_BITS: tuple[int | float, ...] = EXL3_EXPERT_BITS
EXL3_DENSE_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)
_DEFAULT_CHUNK_N = 4096
_FP8_E4M3_MAX = 448.0


def is_exl3_quantization(quant: object) -> bool:
    """Return True when a checkpoint ``quantization_config`` declares EXL3 weights."""
    return (
        isinstance(quant, Mapping)
        and str(quant.get("quant_method", "")).strip().lower() == "exl3"
    )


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
    table_f32 = table.to(torch.float32)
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
    vals = table_f32[states]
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
    """Dequantize one EXL3 MUL1 linear layer into a dense ``[N, K]`` weight matrix."""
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
    lut = mul1_codebook_lut(device, cache=cache).to(torch.float32)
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
        out[n0:n1].copy_(w_nk)
        del q_kn, w_nk
    return out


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
