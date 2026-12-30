# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in 7-point MSE-optimal block-16 NVFP4 Engram quantization and runtime lookup.

Encodes DeepSeek V4.1 FP8 Engram tables (``FP8_E4M3_E8M0``, 264 B/row, 188.8 GiB)
into Helios-native ``NVFP4_E4M3_GLOBAL`` (``embedding_width=256``, ``scale_block=16``,
128 B packed E2M1 weights + 16 B FP8 E4M3 block scales = 144 B/row, 103.0 GiB,
-45.4% storage) with zero Helios runtime changes.

Each 16-element block is quantized independently using a deterministic 7-point
MSE-optimal scale search over a fixed power-of-two ``global_scale`` (``1/32``),
so every tensor-parallel rank and LCM shard bucket produces bit-identical bytes
without cross-rank coordination.
"""

from __future__ import annotations

import math

import errno
import os
from pathlib import Path
from typing import Sequence

import torch
import triton
import triton.language as tl

from ignition.components.readiness import PreparedReadinessWait, wait_for_readiness
from ignition.preparation.runtime_core import FileSource

ENGRAM_NVFP4_ENCODING = "NVFP4_E4M3_GLOBAL"
ENGRAM_NVFP4_SCALE_BLOCK = 16
ENGRAM_NVFP4_WIDTH = 256
ENGRAM_NVFP4_WEIGHT_BYTES = ENGRAM_NVFP4_WIDTH // 2  # 128 B/row
ENGRAM_NVFP4_SCALE_BYTES = ENGRAM_NVFP4_WIDTH // ENGRAM_NVFP4_SCALE_BLOCK  # 16 B/row
ENGRAM_NVFP4_ROW_BYTES = ENGRAM_NVFP4_WEIGHT_BYTES + ENGRAM_NVFP4_SCALE_BYTES  # 144 B/row
# Exact binary power of two: scales typical Engram block maxima (~0.1..1.0) into the
# normal mantissa range of FP8 E4M3 (~3.2..32.0) while covering magnitudes up to 84.0.
ENGRAM_NVFP4_GLOBAL_SCALE = 1.0 / 32.0
_E4M3_MAX = 448.0
_MSE_SCALE_FACTORS = (0.78, 0.84, 0.90, 0.96, 1.00, 1.06, 1.12)
_E2M1_LEVELS = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_STREAM_CHUNK_ROWS = 32_768
_QUANTIZE_ROWS_PER_CTA = 8
_QUANTIZE_NUM_WARPS = 8


@triton.jit
def _decode_e2m1_triton(nibble):
    """Branchless IEEE-exact FP32 decode of 4-bit E2M1 codes ``0..15``."""
    mag = nibble & 7
    exp = (mag >> 1) & 3
    man = (mag & 1).to(tl.float32)
    base = tl.where(exp == 0, 0.0, tl.where(exp == 1, 1.0, tl.where(exp == 2, 2.0, 4.0)))
    step = tl.where(exp <= 1, 0.5, tl.where(exp == 2, 1.0, 2.0))
    val = base + step * man
    return tl.where((nibble & 8) != 0, -val, val)


@triton.jit
def _quantize_block16_7pt_in_regs(
    x_even,
    x_odd,
    global_scale,
    inv_gs,
):
    """Evaluate all 7 MSE scale factors in registers for ``[ROWS_PER_CTA * 16, 8]`` even/odd pairs."""
    bmax = tl.maximum(tl.max(tl.abs(x_even), axis=1), tl.max(tl.abs(x_odd), axis=1))
    best_err = tl.full(bmax.shape, float("inf"), tl.float32)
    best_s_u8 = tl.zeros(bmax.shape, tl.uint8)
    best_packed = tl.zeros(x_even.shape, tl.uint8)

    for fi in tl.static_range(7):
        factor = (
            0.78 if fi == 0 else
            0.84 if fi == 1 else
            0.90 if fi == 2 else
            0.96 if fi == 3 else
            1.00 if fi == 4 else
            1.06 if fi == 5 else
            1.12
        )
        raw_s = tl.minimum(tl.maximum(bmax * (factor * inv_gs), 0.0), 448.0)
        s_fp8 = raw_s.to(tl.float8e4nv)
        s_u8 = s_fp8.to(tl.uint8, bitcast=True)
        s_f32 = s_fp8.to(tl.float32) * global_scale
        pos_s = s_f32 > 0.0
        safe_s = tl.where(pos_s, s_f32, 1.0)[:, None]
        s_f32_2d = s_f32[:, None]
        pos_2d = pos_s[:, None]

        norm_e = tl.where(pos_2d, tl.div_rn(x_even, safe_s), 0.0)
        ae = tl.abs(norm_e)
        mc_e = (
            (ae >= 0.25).to(tl.int32)
            + (ae >= 0.75).to(tl.int32)
            + (ae >= 1.25).to(tl.int32)
            + (ae >= 1.75).to(tl.int32)
            + (ae >= 2.50).to(tl.int32)
            + (ae >= 3.50).to(tl.int32)
            + (ae >= 5.00).to(tl.int32)
        )
        code_e = ((norm_e < 0.0).to(tl.int32) << 3) | mc_e
        rec_e = _decode_e2m1_triton(code_e)
        diff_e = x_even - rec_e * s_f32_2d

        norm_o = tl.where(pos_2d, tl.div_rn(x_odd, safe_s), 0.0)
        ao = tl.abs(norm_o)
        mc_o = (
            (ao >= 0.25).to(tl.int32)
            + (ao >= 0.75).to(tl.int32)
            + (ao >= 1.25).to(tl.int32)
            + (ao >= 1.75).to(tl.int32)
            + (ao >= 2.50).to(tl.int32)
            + (ao >= 3.50).to(tl.int32)
            + (ao >= 5.00).to(tl.int32)
        )
        code_o = ((norm_o < 0.0).to(tl.int32) << 3) | mc_o
        rec_o = _decode_e2m1_triton(code_o)
        diff_o = x_odd - rec_o * s_f32_2d

        err = tl.sum(diff_e * diff_e + diff_o * diff_o, axis=1)
        better = err < best_err
        best_err = tl.where(better, err, best_err)
        best_s_u8 = tl.where(better, s_u8, best_s_u8)
        packed = ((code_e & 0x0F) | ((code_o & 0x0F) << 4)).to(tl.uint8)
        best_packed = tl.where(better[:, None], packed, best_packed)

    return best_packed, best_s_u8


@triton.jit
def _quantize_fp32_engram_nvfp4_kernel(
    rows_ptr,
    out_w_ptr,
    out_s_ptr,
    nonfinite_ptr,
    n_rows,
    global_scale,
    inv_gs,
    ROWS_PER_CTA: tl.constexpr,
):
    """Single-pass fused block-16 7-point MSE quantizer for FP32 Engram chunks ``[N, 256]``."""
    pid = tl.program_id(0).to(tl.int64)
    blk_idx = tl.arange(0, ROWS_PER_CTA * 16).to(tl.int64)
    r_idx = pid * ROWS_PER_CTA + (blk_idx // 16)
    b_idx = blk_idx % 16
    r_mask = r_idx < n_rows
    pair_idx = tl.arange(0, 8).to(tl.int64)

    base = r_idx[:, None] * 256 + b_idx[:, None] * 16 + pair_idx[None, :] * 2
    mask2d = r_mask[:, None]
    x_even = tl.load(rows_ptr + base, mask=mask2d, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x_odd = tl.load(rows_ptr + base + 1, mask=mask2d, other=0.0, eviction_policy="evict_first").to(tl.float32)

    bad = ((x_even - x_even) != 0.0) | ((x_odd - x_odd) != 0.0)
    if tl.max(bad.to(tl.int32)) != 0:
        tl.store(nonfinite_ptr, 1)

    packed, scales_u8 = _quantize_block16_7pt_in_regs(x_even, x_odd, global_scale, inv_gs)

    out_w_off = r_idx[:, None] * 128 + b_idx[:, None] * 8 + pair_idx[None, :]
    tl.store(out_w_ptr + out_w_off, packed, mask=mask2d, eviction_policy="evict_first")
    tl.store(out_s_ptr + r_idx * 16 + b_idx, scales_u8, mask=r_mask, eviction_policy="evict_first")


@triton.jit
def _quantize_fp8_engram_nvfp4_kernel(
    w_fp8_ptr,
    s_e8m0_ptr,
    out_w_ptr,
    out_s_ptr,
    nonfinite_ptr,
    n_rows,
    global_scale,
    inv_gs,
    ROWS_PER_CTA: tl.constexpr,
):
    """Single-pass fused FP8_E4M3_E8M0 dequant + block-16 7-point MSE NVFP4 quantizer."""
    pid = tl.program_id(0).to(tl.int64)
    blk_idx = tl.arange(0, ROWS_PER_CTA * 16).to(tl.int64)
    r_idx = pid * ROWS_PER_CTA + (blk_idx // 16)
    b_idx = blk_idx % 16
    r_mask = r_idx < n_rows
    pair_idx = tl.arange(0, 8).to(tl.int64)

    exp = tl.load(
        s_e8m0_ptr + r_idx * 8 + (b_idx >> 1), mask=r_mask, other=0, eviction_policy="evict_first"
    ).to(tl.int32)
    sc = (exp << 23).to(tl.float32, bitcast=True)
    sc = tl.where(exp == 0, 2.0**-127, sc)
    sc_bad = r_mask & (exp == 255)
    sc = tl.where(exp == 255, float("nan"), sc)

    base = r_idx[:, None] * 256 + b_idx[:, None] * 16 + pair_idx[None, :] * 2
    mask2d = r_mask[:, None]
    w_e = tl.load(w_fp8_ptr + base, mask=mask2d, other=0.0, eviction_policy="evict_first").to(tl.float32)
    w_o = tl.load(w_fp8_ptr + base + 1, mask=mask2d, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x_even = w_e * sc[:, None]
    x_odd = w_o * sc[:, None]

    bad = ((x_even - x_even) != 0.0) | ((x_odd - x_odd) != 0.0) | sc_bad[:, None]
    if tl.max(bad.to(tl.int32)) != 0:
        tl.store(nonfinite_ptr, 1)

    packed, scales_u8 = _quantize_block16_7pt_in_regs(x_even, x_odd, global_scale, inv_gs)

    out_w_off = r_idx[:, None] * 128 + b_idx[:, None] * 8 + pair_idx[None, :]
    tl.store(out_w_ptr + out_w_off, packed, mask=mask2d, eviction_policy="evict_first")
    tl.store(out_s_ptr + r_idx * 16 + b_idx, scales_u8, mask=r_mask, eviction_policy="evict_first")


def _launch_quantize_fp32_triton(
    rows_f32: torch.Tensor,
    global_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows_c = rows_f32.to(torch.float32).contiguous()
    n_rows = int(rows_c.shape[0])
    device = rows_c.device
    inv_gs = 1.0 / (6.0 * global_scale)
    grid = (triton.cdiv(n_rows, _QUANTIZE_ROWS_PER_CTA),)
    with torch.cuda.device(device):
        out_w = torch.empty((n_rows, ENGRAM_NVFP4_WEIGHT_BYTES), dtype=torch.uint8, device=device)
        out_s = torch.empty((n_rows, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.uint8, device=device)
        nonfinite = torch.zeros((1,), dtype=torch.int32, device=device)
        _quantize_fp32_engram_nvfp4_kernel[grid](
            rows_c,
            out_w,
            out_s,
            nonfinite,
            n_rows,
            global_scale,
            inv_gs,
            ROWS_PER_CTA=_QUANTIZE_ROWS_PER_CTA,
            num_warps=_QUANTIZE_NUM_WARPS,
        )
        if int(nonfinite.item()) != 0:
            raise ValueError("Engram FP32 rows contain non-finite values")
    return out_w, out_s


def _launch_quantize_fp8_triton(
    weights_u8: torch.Tensor,
    scales_u8: torch.Tensor,
    global_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    w_fp8 = weights_u8.contiguous().view(torch.float8_e4m3fn)
    s_c = scales_u8.contiguous()
    n_rows = int(w_fp8.shape[0])
    device = w_fp8.device
    inv_gs = 1.0 / (6.0 * global_scale)
    grid = (triton.cdiv(n_rows, _QUANTIZE_ROWS_PER_CTA),)
    with torch.cuda.device(device):
        out_w = torch.empty((n_rows, ENGRAM_NVFP4_WEIGHT_BYTES), dtype=torch.uint8, device=device)
        out_s = torch.empty((n_rows, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.uint8, device=device)
        nonfinite = torch.zeros((1,), dtype=torch.int32, device=device)
        _quantize_fp8_engram_nvfp4_kernel[grid](
            w_fp8,
            s_c,
            out_w,
            out_s,
            nonfinite,
            n_rows,
            global_scale,
            inv_gs,
            ROWS_PER_CTA=_QUANTIZE_ROWS_PER_CTA,
            num_warps=_QUANTIZE_NUM_WARPS,
        )
        if int(nonfinite.item()) != 0:
            raise ValueError("Engram FP32 rows contain non-finite values")
    return out_w, out_s


def dequantize_fp8_e8m0_rows(weights_u8: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize ``FP8_E4M3_E8M0`` Engram rows ``[N, 256]`` + ``[N, 8]`` to FP32."""
    quant = weights_u8.view(torch.float8_e4m3fn).to(torch.float32)
    exp = scales_u8.to(torch.int32)
    sc = (exp << 23).view(torch.float32)
    sc = torch.where(exp == 0, torch.full_like(sc, 2.0**-127), sc)
    sc = torch.where(exp == 255, torch.full_like(sc, float("nan")), sc)
    return quant * sc.repeat_interleave(32, dim=-1)


def dequantize_nvfp4_rows_cpu(
    packed_u8: torch.Tensor,
    scales_u8: torch.Tensor,
    global_scale: float = ENGRAM_NVFP4_GLOBAL_SCALE,
) -> torch.Tensor:
    """Reference CPU/device dequantization of ``NVFP4_E4M3_GLOBAL`` ``[N, 128]`` + ``[N, 16]`` to FP32."""
    device = packed_u8.device
    lo = (packed_u8 & 0x0F).to(torch.int64)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int64)
    codes = torch.stack((lo, hi), dim=-1).reshape(*packed_u8.shape[:-1], ENGRAM_NVFP4_WIDTH)
    lut = torch.tensor(_E2M1_LEVELS, dtype=torch.float32, device=device)
    vals = lut[codes]
    block_scales = scales_u8.view(torch.float8_e4m3fn).to(torch.float32)
    return vals * block_scales.repeat_interleave(ENGRAM_NVFP4_SCALE_BLOCK, dim=-1) * float(global_scale)


def _quantize_e2m1_codes(norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize normalized values to signed 4-bit E2M1 codes and reconstructed magnitudes."""
    sign = (norm < 0).to(torch.uint8) << 3
    a = norm.abs()
    # Exact midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
    mag_code = (
        (a >= 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a >= 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a >= 2.50).to(torch.uint8)
        + (a >= 3.50).to(torch.uint8)
        + (a >= 5.00).to(torch.uint8)
    )
    codes = sign | mag_code
    mag_lut = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=torch.float32, device=norm.device
    )
    recon = mag_lut[mag_code.to(torch.int64)]
    recon = torch.where(norm < 0, -recon, recon)
    return codes, recon


@torch.no_grad()
def quantize_fp32_engram_chunk_to_nvfp4(
    rows_f32: torch.Tensor,
    *,
    global_scale: float = ENGRAM_NVFP4_GLOBAL_SCALE,
    scale_factors: tuple[float, ...] = _MSE_SCALE_FACTORS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize FP32 Engram rows ``[N, 256]`` via 7-point MSE-optimal block-16 NVFP4.

    Returns ``(packed_weights_u8 [N, 128], scales_u8 [N, 16])`` matching Helios
    ``NVFP4_E4M3_GLOBAL`` layout.
    """
    if rows_f32.ndim != 2 or rows_f32.shape[1] != ENGRAM_NVFP4_WIDTH:
        raise ValueError(
            f"Engram NVFP4 quantization expects [N, {ENGRAM_NVFP4_WIDTH}] rows, got {tuple(rows_f32.shape)}"
        )
    gs = float(global_scale)
    if not math.isfinite(gs) or not (gs > 0.0):
        raise ValueError(f"global_scale must be finite and positive, got {global_scale}")
    n_rows = int(rows_f32.shape[0])
    if n_rows == 0:
        return (
            torch.empty((0, ENGRAM_NVFP4_WEIGHT_BYTES), dtype=torch.uint8, device=rows_f32.device),
            torch.empty((0, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.uint8, device=rows_f32.device),
        )
    if rows_f32.is_cuda and tuple(float(f) for f in scale_factors) == _MSE_SCALE_FACTORS:
        return _launch_quantize_fp32_triton(rows_f32, gs)

    blocks = rows_f32.to(torch.float32).reshape(n_rows, ENGRAM_NVFP4_SCALE_BYTES, ENGRAM_NVFP4_SCALE_BLOCK)
    if not torch.isfinite(blocks).all():
        raise ValueError("Engram FP32 rows contain non-finite values")
    bmax = blocks.abs().amax(dim=-1, keepdim=True)
    inv_gs = 1.0 / (6.0 * float(global_scale))

    best_err = torch.full((n_rows, ENGRAM_NVFP4_SCALE_BYTES), float("inf"), dtype=torch.float32, device=rows_f32.device)
    best_scales_u8 = torch.zeros((n_rows, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.uint8, device=rows_f32.device)
    best_codes = torch.zeros(blocks.shape, dtype=torch.uint8, device=rows_f32.device)

    for factor in scale_factors:
        raw_s = (bmax * (float(factor) * inv_gs)).clamp(min=0.0, max=_E4M3_MAX)
        s_fp8 = raw_s.to(torch.float8_e4m3fn)
        s_f32 = s_fp8.to(torch.float32) * float(global_scale)
        safe_s = torch.where(s_f32 > 0.0, s_f32, torch.ones_like(s_f32))
        norm = torch.where(s_f32 > 0.0, blocks / safe_s, torch.zeros_like(blocks))
        codes, recon_unit = _quantize_e2m1_codes(norm)
        diff = blocks - recon_unit * s_f32
        err = (diff * diff).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scales_u8 = torch.where(better, s_fp8.view(torch.uint8).squeeze(-1), best_scales_u8)
        best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)

    flat_codes = best_codes.reshape(n_rows, ENGRAM_NVFP4_WIDTH)
    packed = (flat_codes[:, 0::2] & 0x0F) | ((flat_codes[:, 1::2] & 0x0F) << 4)
    return packed.contiguous(), best_scales_u8.contiguous()


@torch.no_grad()
def quantize_fp8_engram_chunk_to_nvfp4(
    weights_u8: torch.Tensor,
    scales_u8: torch.Tensor,
    *,
    global_scale: float = ENGRAM_NVFP4_GLOBAL_SCALE,
    scale_factors: tuple[float, ...] = _MSE_SCALE_FACTORS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize an FP8 ``FP8_E4M3_E8M0`` Engram chunk and quantize to MSE-optimal NVFP4."""
    if (
        weights_u8.is_cuda
        and scales_u8.is_cuda
        and weights_u8.device == scales_u8.device
        and weights_u8.dtype == torch.uint8
        and scales_u8.dtype == torch.uint8
        and weights_u8.ndim == 2
        and weights_u8.shape[1] == ENGRAM_NVFP4_WIDTH
        and scales_u8.ndim == 2
        and scales_u8.shape == (weights_u8.shape[0], 8)
        and tuple(float(f) for f in scale_factors) == _MSE_SCALE_FACTORS
    ):
        gs = float(global_scale)
        if not math.isfinite(gs) or not (gs > 0.0):
            raise ValueError(f"global_scale must be finite and positive, got {global_scale}")
        if int(weights_u8.shape[0]) == 0:
            return (
                torch.empty((0, ENGRAM_NVFP4_WEIGHT_BYTES), dtype=torch.uint8, device=weights_u8.device),
                torch.empty((0, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.uint8, device=weights_u8.device),
            )
        return _launch_quantize_fp8_triton(weights_u8, scales_u8, gs)
    rows_f32 = dequantize_fp8_e8m0_rows(weights_u8, scales_u8)
    return quantize_fp32_engram_chunk_to_nvfp4(
        rows_f32, global_scale=global_scale, scale_factors=scale_factors
    )


_PAGE_CACHE_EVICT_BYTES = 256 << 20  # Flush, fdatasync, and drop unified page cache every 256 MiB written.


def _drop_file_range(fd: int, offset: int, length: int) -> None:
    if length <= 0:
        return
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    try:
        fadvise(fd, offset, length, dontneed)
    except OSError:
        pass


def _sync_fd(fd: int) -> None:
    fdatasync = getattr(os, "fdatasync", os.fsync)
    fdatasync(fd)


def _reserve_file_bytes(fd: int, length: int) -> bool:
    """Reserve ``length`` bytes on disk via ``posix_fallocate`` when supported.

    Returns True when reservation succeeded, False when the filesystem does not
    support ``posix_fallocate``. Propagates ``ENOSPC`` and I/O errors so callers
    fail before spending time quantizing.
    """
    if length <= 0:
        return True
    fallocate = getattr(os, "posix_fallocate", None)
    if fallocate is None:
        return False
    try:
        fallocate(fd, 0, int(length))
        return True
    except OSError as exc:
        if exc.errno in (errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
            return False
        raise


def quantize_fp8_engram_spans_to_nvfp4(
    weight_source: FileSource,
    scale_source: FileSource,
    *,
    spans: Sequence[tuple[int, int]],
    out_weight_path: Path,
    out_scale_path: Path,
    device: torch.device | str = "cpu",
    global_scale: float = ENGRAM_NVFP4_GLOBAL_SCALE,
    chunk_rows: int = _STREAM_CHUNK_ROWS,
    evict_interval_bytes: int = _PAGE_CACHE_EVICT_BYTES,
) -> tuple[FileSource, FileSource, tuple[tuple[int, int], ...]]:
    """Stream-quantize selected ``(start_row, end_row)`` spans into compact NVFP4 binary files.

    Returns ``(nvfp4_weight_source, nvfp4_scale_source, packed_spans)`` where each
    entry in ``packed_spans`` is ``(dst_start_row, dst_end_row)`` in the output file.
    """
    from .trellismx import _should_release_page_cache, release_integrated_page_cache

    compute_device = torch.device(device)
    evict_integrated = _should_release_page_cache(compute_device)
    packed_spans: list[tuple[int, int]] = []
    total_written = 0
    evicted_out_rows = 0
    with (
        open(weight_source.path, "rb") as fw_in,
        open(scale_source.path, "rb") as fs_in,
        open(out_weight_path, "wb") as fw_out,
        open(out_scale_path, "wb") as fs_out,
    ):
        expected_rows = 0
        for start, end in spans:
            if end < start or start < 0:
                raise ValueError(f"invalid Engram span ({start}, {end})")
            expected_rows += int(end) - int(start)
        _reserve_file_bytes(fw_out.fileno(), expected_rows * ENGRAM_NVFP4_WEIGHT_BYTES)
        _reserve_file_bytes(fs_out.fileno(), expected_rows * ENGRAM_NVFP4_SCALE_BYTES)
        for start, end in spans:
            dst_start = total_written
            cursor = int(start)
            in_evict_start = cursor
            while cursor < int(end):
                take = min(int(chunk_rows), int(end) - cursor)
                fw_in.seek(weight_source.offset + cursor * ENGRAM_NVFP4_WIDTH)
                fs_in.seek(scale_source.offset + cursor * 8)
                w_buf = fw_in.read(take * ENGRAM_NVFP4_WIDTH)
                s_buf = fs_in.read(take * 8)
                if len(w_buf) != take * ENGRAM_NVFP4_WIDTH or len(s_buf) != take * 8:
                    raise EOFError(f"short read while quantizing Engram rows [{cursor}, {cursor + take})")
                w_cpu = torch.frombuffer(bytearray(w_buf), dtype=torch.uint8).reshape(take, ENGRAM_NVFP4_WIDTH)
                s_cpu = torch.frombuffer(bytearray(s_buf), dtype=torch.uint8).reshape(take, 8)
                if compute_device.type == "cuda":
                    w_dev = w_cpu.to(compute_device, non_blocking=False)
                    s_dev = s_cpu.to(compute_device, non_blocking=False)
                    q_w, q_s = quantize_fp8_engram_chunk_to_nvfp4(w_dev, s_dev, global_scale=global_scale)
                    q_w_cpu = q_w.cpu()
                    q_s_cpu = q_s.cpu()
                else:
                    q_w_cpu, q_s_cpu = quantize_fp8_engram_chunk_to_nvfp4(w_cpu, s_cpu, global_scale=global_scale)
                fw_out.write(q_w_cpu.numpy().tobytes())
                fs_out.write(q_s_cpu.numpy().tobytes())
                cursor += take
                total_written += take
                if (
                    evict_integrated
                    and evict_interval_bytes > 0
                    and (total_written - evicted_out_rows) * ENGRAM_NVFP4_ROW_BYTES >= evict_interval_bytes
                ):
                    fw_out.flush()
                    fs_out.flush()
                    _sync_fd(fw_out.fileno())
                    _sync_fd(fs_out.fileno())
                    _drop_file_range(
                        fw_out.fileno(),
                        evicted_out_rows * ENGRAM_NVFP4_WEIGHT_BYTES,
                        (total_written - evicted_out_rows) * ENGRAM_NVFP4_WEIGHT_BYTES,
                    )
                    _drop_file_range(
                        fs_out.fileno(),
                        evicted_out_rows * ENGRAM_NVFP4_SCALE_BYTES,
                        (total_written - evicted_out_rows) * ENGRAM_NVFP4_SCALE_BYTES,
                    )
                    _drop_file_range(
                        fw_in.fileno(),
                        weight_source.offset + in_evict_start * ENGRAM_NVFP4_WIDTH,
                        (cursor - in_evict_start) * ENGRAM_NVFP4_WIDTH,
                    )
                    _drop_file_range(
                        fs_in.fileno(),
                        scale_source.offset + in_evict_start * 8,
                        (cursor - in_evict_start) * 8,
                    )
                    evicted_out_rows = total_written
                    in_evict_start = cursor
            if evict_integrated and cursor > in_evict_start:
                _drop_file_range(
                    fw_in.fileno(),
                    weight_source.offset + in_evict_start * ENGRAM_NVFP4_WIDTH,
                    (cursor - in_evict_start) * ENGRAM_NVFP4_WIDTH,
                )
                _drop_file_range(
                    fs_in.fileno(),
                    scale_source.offset + in_evict_start * 8,
                    (cursor - in_evict_start) * 8,
                )
            packed_spans.append((dst_start, total_written))
        fw_out.flush()
        fs_out.flush()
        if evict_integrated:
            _sync_fd(fw_out.fileno())
            _sync_fd(fs_out.fileno())
    release_integrated_page_cache(
        (weight_source.path, scale_source.path, out_weight_path, out_scale_path),
        device=compute_device,
    )
    if compute_device.type == "cuda":
        torch.cuda.empty_cache()
    return (
        FileSource(out_weight_path, 0, total_written * ENGRAM_NVFP4_WEIGHT_BYTES),
        FileSource(out_scale_path, 0, total_written * ENGRAM_NVFP4_SCALE_BYTES),
        tuple(packed_spans),
    )


@triton.jit(do_not_specialize=["prepared_tokens"])
def _compact_nvfp4_lookup_kernel(
    weight,
    scales,
    hashes,
    num_tokens,
    out,
    prepared_tokens,
    global_scale,
    T: tl.constexpr,
    HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    FUSED_ALL_HEADS: tl.constexpr = False,
):
    """Dequantize staged ``NVFP4_E4M3_GLOBAL`` Engram rows ``[T*HEADS, 128]`` + ``[T*HEADS, 16]`` to BF16."""
    t = tl.program_id(0).to(tl.int64)
    nt = tl.load(num_tokens).to(tl.int64)
    live = (t < nt) & (t < prepared_tokens) & (nt >= 0) & (nt <= T)
    if FUSED_ALL_HEADS:
        hidx = tl.arange(0, HEADS).to(tl.int64)
        sidx = tl.arange(0, HEADS * 16).to(tl.int64)
        bidx = tl.arange(0, HEADS * 128).to(tl.int64)
        col_all = tl.arange(0, HEADS * 256).to(tl.int64)
        row_h = tl.load(hashes + t * HEADS + hidx, mask=live, other=-1).to(tl.int64)
        local_h = live & (row_h >= 0) & (row_h < ROWS)
        local_s = tl.reshape(tl.broadcast_to(local_h[:, None], (HEADS, 16)), (HEADS * 16,))
        block_scale = tl.load(
            scales + t * (HEADS * 16) + sidx,
            mask=local_s,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        scale_w = tl.reshape(tl.broadcast_to(block_scale[:, None], (HEADS * 16, 16)), (HEADS * 256,))
        local_b = tl.reshape(tl.broadcast_to(local_h[:, None], (HEADS, 128)), (HEADS * 128,))
        packed = tl.load(
            weight + t * (HEADS * 128) + bidx,
            mask=local_b,
            other=0,
            eviction_policy="evict_first",
        ).to(tl.int32)
        lo = _decode_e2m1_triton(packed & 0x0F)
        hi = _decode_e2m1_triton((packed >> 4) & 0x0F)
        val = tl.reshape(tl.join(lo, hi), (HEADS * 256,))
        local_w = tl.reshape(tl.broadcast_to(local_h[:, None], (HEADS, 256)), (HEADS * 256,))
        result = tl.where(local_w, (val * scale_w * global_scale).to(tl.bfloat16), 0)
        tl.store(out + t * (HEADS * 256) + col_all, result)
    else:
        head = tl.program_id(1).to(tl.int64)
        sidx = tl.arange(0, 16).to(tl.int64)
        bidx = tl.arange(0, 128).to(tl.int64)
        col = tl.arange(0, 256).to(tl.int64)
        local_row = t * HEADS + head
        row = tl.load(hashes + local_row, mask=live, other=-1).to(tl.int64)
        local = live & (row >= 0) & (row < ROWS)
        block_scale = tl.load(
            scales + local_row * 16 + sidx,
            mask=local,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        scale_w = tl.reshape(tl.broadcast_to(block_scale[:, None], (16, 16)), (256,))
        packed = tl.load(
            weight + local_row * 128 + bidx,
            mask=local,
            other=0,
            eviction_policy="evict_first",
        ).to(tl.int32)
        lo = _decode_e2m1_triton(packed & 0x0F)
        hi = _decode_e2m1_triton((packed >> 4) & 0x0F)
        val = tl.reshape(tl.join(lo, hi), (256,))
        result = (val * scale_w * global_scale).to(tl.bfloat16)
        tl.store(out + local_row * 256 + col, tl.where(local, result, 0))


def _lookup_nvfp4_cpu(
    weight: torch.Tensor,
    scales: torch.Tensor,
    hashes: torch.Tensor,
    count: torch.Tensor,
    out: torch.Tensor,
    rows: int,
    global_scale: float,
) -> None:
    tokens, heads = hashes.shape
    nt = int(count.reshape(-1)[0].item())
    valid_nt = 0 <= nt <= tokens
    t_idx = torch.arange(tokens, dtype=torch.int64, device=hashes.device)[:, None]
    live = (t_idx < nt) if valid_nt else torch.zeros((tokens, 1), dtype=torch.bool, device=hashes.device)
    local = live & (hashes >= 0) & (hashes < rows)
    deq = dequantize_nvfp4_rows_cpu(
        weight[: tokens * heads], scales[: tokens * heads], global_scale=global_scale
    ).reshape(tokens, heads, ENGRAM_NVFP4_WIDTH).to(torch.bfloat16)
    masked = torch.where(local.unsqueeze(-1), deq, torch.zeros_like(deq))
    out.copy_(masked.reshape(tokens, heads * ENGRAM_NVFP4_WIDTH))


@torch.library.custom_op("flare::staged_engram_nvfp4", mutates_args=("out", "timings", "barrier_output"))
def _lookup_nvfp4(
    source: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    hashes: torch.Tensor,
    count: torch.Tensor,
    out: torch.Tensor,
    timings: torch.Tensor,
    frame: torch.Tensor,
    barrier_input: torch.Tensor,
    barrier_output: torch.Tensor,
    interval: int,
    barrier: int,
    rows: int,
    event: int,
    global_scale: float,
) -> None:
    wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier)
    tokens, heads = hashes.shape
    if tokens == 0:
        return
    if out.is_cuda:
        fused_all = heads in (1, 2, 4, 8)
        grid = (tokens,) if fused_all else (tokens, heads, 1)
        _compact_nvfp4_lookup_kernel[grid](
            weight,
            scales.view(torch.float8_e4m3fn),
            hashes,
            count,
            out,
            tokens,
            float(global_scale),
            T=tokens,
            HEADS=heads,
            ROWS=rows,
            FUSED_ALL_HEADS=fused_all,
            num_warps=4,
        )
        return
    _lookup_nvfp4_cpu(weight, scales, hashes, count, out, rows, float(global_scale))


@_lookup_nvfp4.register_fake
def _lookup_nvfp4_fake(
    source,
    weight,
    scales,
    hashes,
    count,
    out,
    timings,
    frame,
    barrier_input,
    barrier_output,
    interval,
    barrier,
    rows,
    event,
    global_scale,
) -> None:
    pass


class PreparedNvfp4EngramLookup:
    """Drop-in ``PreparedEngramLookup`` sibling for ``NVFP4_E4M3_GLOBAL`` staged buffers."""

    encoding = ENGRAM_NVFP4_ENCODING

    def __init__(
        self,
        inputs,
        output: torch.Tensor,
        count: torch.Tensor,
        *,
        layer: int,
        geometry,
        barrier=None,
        global_scale: float = ENGRAM_NVFP4_GLOBAL_SCALE,
    ) -> None:
        tokens = int(output.shape[0])
        heads = int(inputs.hashes.shape[1])
        if (
            output.ndim != 2
            or output.shape[1] != heads * ENGRAM_NVFP4_WIDTH
            or output.dtype != torch.bfloat16
            or not output.is_contiguous()
        ):
            raise ValueError("NVFP4 Engram lookup output must match contiguous [tokens, heads * 256] bfloat16")
        if inputs.weights.dtype != torch.uint8:
            raise ValueError(
                f"PreparedNvfp4EngramLookup expects uint8 weights, got {inputs.weights.dtype}"
            )
        if inputs.scales.dtype != torch.uint8:
            raise ValueError(
                f"PreparedNvfp4EngramLookup expects uint8 scales, got {inputs.scales.dtype}"
            )
        if inputs.weights.shape[1] != ENGRAM_NVFP4_WEIGHT_BYTES or inputs.scales.shape[1] != ENGRAM_NVFP4_SCALE_BYTES:
            raise ValueError(
                f"NVFP4 Engram staging requires (128, 16) row bytes, got ({inputs.weights.shape[1]}, {inputs.scales.shape[1]})"
            )
        scale_val = float(global_scale)
        if not math.isfinite(scale_val) or scale_val <= 0.0:
            raise ValueError(
                f"PreparedNvfp4EngramLookup expects finite positive global_scale, got {global_scale!r}"
            )
        self.weights = inputs.weights[: tokens * heads]
        self.scales = inputs.scales[: tokens * heads]
        self.hashes = inputs.hashes[:tokens]
        self.count = count
        self.output = output
        self.handle = inputs.ready.cuda_event
        self.wait = PreparedReadinessWait(inputs.timings, inputs.interval, barrier=barrier)
        self.table_rows = int(geometry.num_embeddings[geometry.layer_ids.index(layer)])
        self.global_scale = float(global_scale)
        self.plan = None
        self.output_layout: tuple[tuple[int, ...], torch.dtype] | None = None

    def functional(self, *, session) -> PreparedNvfp4EngramLookup:
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.dtype)
            self.count = None
            self.output = None
        self.wait.functional(session=session)
        return self

    def __call__(self, source: torch.Tensor, count: torch.Tensor | None = None) -> torch.Tensor:
        output = self.output
        if output is None:
            if self.output_layout is None:
                raise RuntimeError("PreparedNvfp4EngramLookup must be initialized or finalized")
            shape, dtype = self.output_layout
            output = torch.empty(shape, dtype=dtype, device=source.device)
        barrier_input, barrier_output = self.wait.operands(source)
        live = self.count if count is None else count
        if live is None:
            raise ValueError("PreparedNvfp4EngramLookup requires an explicit count tensor after functional()")
        _lookup_nvfp4(
            source,
            self.weights,
            self.scales,
            self.hashes,
            live,
            output,
            self.wait.timings.timestamps,
            self.wait.timings.frame,
            barrier_input,
            barrier_output,
            self.wait.interval,
            self.wait.handle,
            self.table_rows,
            self.handle,
            self.global_scale,
        )
        return output


@triton.jit(do_not_specialize=["prepared_tokens"])
def _lookup_a2a_chunk_vec4_nvfp4_kernel(
    weight,
    scales,
    hashes,
    num_tokens,
    rank_ptr,
    out,
    prepared_tokens,
    global_scale,
    BEGIN: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    SHARD_ROWS: tl.constexpr,
    HALF_TOKENS: tl.constexpr,
    T: tl.constexpr,
    ROWS: tl.constexpr,
    WORLD: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    STAGED_HEADS: tl.constexpr,
    STRIDED_RANK: tl.constexpr,
    HAS_ASYM: tl.constexpr = False,
    R0: tl.constexpr = 0,
    R1: tl.constexpr = 0,
    R2: tl.constexpr = 0,
    ROWS_PER_CTA: tl.constexpr = 4,
    CONTIG_ALL_HEADS: tl.constexpr = True,
    HAS_ROW_TAIL: tl.constexpr = False,
):
    """Coalesced multi-head x multi-row NVFP4 Engram A2A chunk dequantization kernel."""
    pid = tl.program_id(0).to(tl.int64)
    total_out_rows = WORLD * CHUNK_ROWS
    base_row = pid * ROWS_PER_CTA
    nt = tl.load(num_tokens).to(tl.int64)
    nt_ok = (nt >= 0) & (nt <= T)
    rank = tl.load(rank_ptr).to(tl.int64) if STRIDED_RANK else tl.full((), 0, tl.int64)

    if CONTIG_ALL_HEADS:
        hidx = tl.arange(0, LOCAL_HEADS).to(tl.int64)
        sidx = tl.arange(0, LOCAL_HEADS * 16).to(tl.int64)
        bidx = tl.arange(0, LOCAL_HEADS * 128).to(tl.int64)
        col_all = tl.arange(0, LOCAL_HEADS * 256).to(tl.int64)
        for row_off in tl.static_range(ROWS_PER_CTA):
            out_row = base_row + row_off
            row_valid = (out_row < total_out_rows) if HAS_ROW_TAIL else True
            r = out_row // CHUNK_ROWS
            i = out_row % CHUNK_ROWS
            pos = BEGIN + i
            half_idx = pos // SHARD_ROWS
            in_half = pos % SHARD_ROWS
            if HAS_ASYM:
                r_split = tl.where(r == 0, R0, tl.where(r == 1, R1, R2))
                r_off = tl.where(r == 0, 0, tl.where(r == 1, R0, R0 + R1))
                t = half_idx * HALF_TOKENS + r_off + in_half
                in_shard = in_half < r_split
            else:
                t = half_idx * HALF_TOKENS + r * SHARD_ROWS + in_half
                in_shard = True
            live = row_valid & in_shard & (t < nt) & (t < prepared_tokens) & nt_ok
            row_h = tl.load(hashes + t * LOCAL_HEADS + hidx, mask=live, other=-1).to(tl.int64)
            local_h = live & (row_h >= 0) & (row_h < ROWS)
            local_s = tl.reshape(tl.broadcast_to(local_h[:, None], (LOCAL_HEADS, 16)), (LOCAL_HEADS * 16,))
            block_scale = tl.load(
                scales + t * (LOCAL_HEADS * 16) + sidx,
                mask=local_s,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            scale_w = tl.reshape(
                tl.broadcast_to(block_scale[:, None], (LOCAL_HEADS * 16, 16)), (LOCAL_HEADS * 256,)
            )
            local_b = tl.reshape(tl.broadcast_to(local_h[:, None], (LOCAL_HEADS, 128)), (LOCAL_HEADS * 128,))
            packed = tl.load(
                weight + t * (LOCAL_HEADS * 128) + bidx,
                mask=local_b,
                other=0,
                eviction_policy="evict_first",
            ).to(tl.int32)
            lo = _decode_e2m1_triton(packed & 0x0F)
            hi = _decode_e2m1_triton((packed >> 4) & 0x0F)
            val = tl.reshape(tl.join(lo, hi), (LOCAL_HEADS * 256,))
            local_w = tl.reshape(tl.broadcast_to(local_h[:, None], (LOCAL_HEADS, 256)), (LOCAL_HEADS * 256,))
            out_vec = tl.where(local_w, (val * scale_w * global_scale).to(tl.bfloat16), 0)
            if HAS_ROW_TAIL:
                tl.store(out + out_row * (LOCAL_HEADS * 256) + col_all, out_vec, mask=row_valid)
            else:
                tl.store(out + out_row * (LOCAL_HEADS * 256) + col_all, out_vec)
    else:
        sidx16 = tl.arange(0, 16).to(tl.int64)
        bidx128 = tl.arange(0, 128).to(tl.int64)
        col256 = tl.arange(0, 256).to(tl.int64)
        for row_off in tl.static_range(ROWS_PER_CTA):
            out_row = base_row + row_off
            row_valid = (out_row < total_out_rows) if HAS_ROW_TAIL else True
            r = out_row // CHUNK_ROWS
            i = out_row % CHUNK_ROWS
            pos = BEGIN + i
            half_idx = pos // SHARD_ROWS
            in_half = pos % SHARD_ROWS
            if HAS_ASYM:
                r_split = tl.where(r == 0, R0, tl.where(r == 1, R1, R2))
                r_off = tl.where(r == 0, 0, tl.where(r == 1, R0, R0 + R1))
                t = half_idx * HALF_TOKENS + r_off + in_half
                in_shard = in_half < r_split
            else:
                t = half_idx * HALF_TOKENS + r * SHARD_ROWS + in_half
                in_shard = True
            live = row_valid & in_shard & (t < nt) & (t < prepared_tokens) & nt_ok
            for lh in tl.static_range(LOCAL_HEADS):
                head = rank + lh * WORLD if STRIDED_RANK else lh
                local_row = t * STAGED_HEADS + head
                row_h = tl.load(hashes + local_row, mask=live, other=-1).to(tl.int64)
                local = live & (row_h >= 0) & (row_h < ROWS)
                block_scale = tl.load(
                    scales + local_row * 16 + sidx16,
                    mask=local,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                scale_w = tl.reshape(tl.broadcast_to(block_scale[:, None], (16, 16)), (256,))
                packed = tl.load(
                    weight + local_row * 128 + bidx128,
                    mask=local,
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.int32)
                lo = _decode_e2m1_triton(packed & 0x0F)
                hi = _decode_e2m1_triton((packed >> 4) & 0x0F)
                val = tl.reshape(tl.join(lo, hi), (256,))
                out_vec = tl.where(local, (val * scale_w * global_scale).to(tl.bfloat16), 0)
                if HAS_ROW_TAIL:
                    tl.store(out + out_row * (LOCAL_HEADS * 256) + lh * 256 + col256, out_vec, mask=row_valid)
                else:
                    tl.store(out + out_row * (LOCAL_HEADS * 256) + lh * 256 + col256, out_vec)


def _lookup_a2a_chunk_nvfp4_cpu(
    weight: torch.Tensor,
    scales: torch.Tensor,
    hashes: torch.Tensor,
    count: torch.Tensor,
    rank_tensor: torch.Tensor,
    out: torch.Tensor,
    *,
    begin: int,
    chunk_rows: int,
    shard_rows: int,
    half_tokens: int,
    world: int,
    local_heads: int,
    staged_heads: int,
    table_rows: int,
    strided_rank: bool,
    global_scale: float,
    rank_splits: tuple[int, int, int] | None = None,
) -> None:
    tokens = int(hashes.shape[0])
    nt = int(count.reshape(-1)[0].item())
    valid_nt = 0 <= nt <= tokens
    rank = int(rank_tensor.reshape(-1)[0].item()) if strided_rank else 0
    heads = [rank + lh * world for lh in range(local_heads)] if strided_rank else list(range(local_heads))
    pos = torch.arange(begin, begin + chunk_rows, dtype=torch.int64)
    half_idx = pos // shard_rows
    in_half = pos % shard_rows
    if rank_splits is not None and len(rank_splits) == world:
        splits_t = torch.tensor(rank_splits, dtype=torch.int64)[:, None]
        offs = []
        cur = 0
        for sp in rank_splits:
            offs.append(cur)
            cur += int(sp)
        offs_t = torch.tensor(offs, dtype=torch.int64)[:, None]
        t_idx = half_idx[None, :] * half_tokens + offs_t + in_half[None, :]
        in_shard = in_half[None, :] < splits_t
    else:
        ranks = torch.arange(world, dtype=torch.int64)[:, None]
        t_idx = half_idx[None, :] * half_tokens + ranks * shard_rows + in_half[None, :]
        in_shard = torch.ones_like(t_idx, dtype=torch.bool)
    live = in_shard & (t_idx < nt) & (t_idx < tokens) if valid_nt else torch.zeros_like(t_idx, dtype=torch.bool)
    out.zero_()
    out_v = out.view(world, chunk_rows, local_heads, ENGRAM_NVFP4_WIDTH)
    for lh, head in enumerate(heads):
        h_ids = hashes[t_idx.clamp(0, max(tokens - 1, 0)), head]
        loc = live & (h_ids >= 0) & (h_ids < table_rows)
        if not bool(loc.any().item()):
            continue
        lrow = (t_idx * staged_heads + head).clamp(0, max(weight.shape[0] - 1, 0))
        res = dequantize_nvfp4_rows_cpu(weight[lrow], scales[lrow], global_scale=global_scale).to(torch.bfloat16)
        out_v[:, :, lh, :] = torch.where(loc.unsqueeze(-1), res, torch.zeros_like(res))


def run_lookup_a2a_chunk_nvfp4(
    weight: torch.Tensor,
    scales: torch.Tensor,
    hashes: torch.Tensor,
    count: torch.Tensor,
    rank_tensor: torch.Tensor,
    out: torch.Tensor,
    begin: int,
    chunk_rows: int,
    shard_rows: int,
    half_tokens: int,
    world: int,
    local_heads: int,
    staged_heads: int,
    table_rows: int,
    strided_rank: bool,
    global_scale: float,
    r0: int = 0,
    r1: int = 0,
    r2: int = 0,
) -> None:
    has_asym = bool(r0 > 0 and world == 3)
    rank_splits = (r0, r1, r2) if has_asym else None
    if out.is_cuda:
        tokens = int(hashes.shape[0])
        total_rows = world * chunk_rows
        rows_per_cta = 4
        grid = ((total_rows + rows_per_cta - 1) // rows_per_cta,)
        contig_all = (not strided_rank) and (staged_heads == local_heads) and (local_heads in (1, 2, 4, 8))
        has_tail = (total_rows % rows_per_cta) != 0
        _lookup_a2a_chunk_vec4_nvfp4_kernel[grid](
            weight,
            scales.view(torch.float8_e4m3fn),
            hashes,
            count,
            rank_tensor,
            out,
            tokens,
            float(global_scale),
            BEGIN=begin,
            CHUNK_ROWS=chunk_rows,
            SHARD_ROWS=shard_rows,
            HALF_TOKENS=half_tokens,
            T=tokens,
            ROWS=table_rows,
            WORLD=world,
            LOCAL_HEADS=local_heads,
            STAGED_HEADS=staged_heads,
            STRIDED_RANK=strided_rank,
            HAS_ASYM=has_asym,
            R0=r0,
            R1=r1,
            R2=r2,
            ROWS_PER_CTA=rows_per_cta,
            CONTIG_ALL_HEADS=contig_all,
            HAS_ROW_TAIL=has_tail,
            num_warps=1 if contig_all else 4,
        )
        return
    _lookup_a2a_chunk_nvfp4_cpu(
        weight,
        scales,
        hashes,
        count,
        rank_tensor,
        out,
        begin=begin,
        chunk_rows=chunk_rows,
        shard_rows=shard_rows,
        half_tokens=half_tokens,
        world=world,
        local_heads=local_heads,
        staged_heads=staged_heads,
        table_rows=table_rows,
        strided_rank=strided_rank,
        global_scale=float(global_scale),
        rank_splits=rank_splits,
    )


@torch.library.custom_op("flare::engram_lookup_a2a_chunk_nvfp4_wait", mutates_args=("out", "timings", "barrier_output"))
def engram_lookup_a2a_chunk_nvfp4_wait(
    source: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    hashes: torch.Tensor,
    count: torch.Tensor,
    rank_tensor: torch.Tensor,
    out: torch.Tensor,
    timings: torch.Tensor,
    frame: torch.Tensor,
    barrier_input: torch.Tensor,
    barrier_output: torch.Tensor,
    interval: int,
    barrier: int,
    event: int,
    begin: int,
    chunk_rows: int,
    shard_rows: int,
    half_tokens: int,
    world: int,
    local_heads: int,
    staged_heads: int,
    table_rows: int,
    strided_rank: bool,
    global_scale: float,
    r0: int = 0,
    r1: int = 0,
    r2: int = 0,
) -> None:
    wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier)
    run_lookup_a2a_chunk_nvfp4(
        weight, scales, hashes, count, rank_tensor, out,
        begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows,
        strided_rank, global_scale, r0, r1, r2,
    )


@engram_lookup_a2a_chunk_nvfp4_wait.register_fake
def _engram_lookup_a2a_chunk_nvfp4_wait_fake(
    source, weight, scales, hashes, count, rank_tensor, out, timings, frame, barrier_input, barrier_output,
    interval, barrier, event, begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads,
    table_rows, strided_rank, global_scale, r0=0, r1=0, r2=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::engram_lookup_a2a_chunk_nvfp4_wait_stream",
    mutates_args=("out", "timings", "frame", "barrier_output"),
)
def engram_lookup_a2a_chunk_nvfp4_wait_on_stream(
    source: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    hashes: torch.Tensor,
    count: torch.Tensor,
    rank_tensor: torch.Tensor,
    out: torch.Tensor,
    timings: torch.Tensor,
    frame: torch.Tensor,
    barrier_input: torch.Tensor,
    barrier_output: torch.Tensor,
    interval: int,
    barrier: int,
    event: int,
    begin: int,
    chunk_rows: int,
    shard_rows: int,
    half_tokens: int,
    world: int,
    local_heads: int,
    staged_heads: int,
    table_rows: int,
    strided_rank: bool,
    stream_handle: int,
    global_scale: float,
    r0: int = 0,
    r1: int = 0,
    r2: int = 0,
    ready_ev_handle: int = -1,
) -> None:
    from .engram import _run_a2a_wait_on_stream

    _run_a2a_wait_on_stream(
        source,
        stream_handle,
        ready_ev_handle,
        lambda: wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier),
        lambda: run_lookup_a2a_chunk_nvfp4(
            weight, scales, hashes, count, rank_tensor, out,
            begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows,
            strided_rank, global_scale, r0, r1, r2,
        ),
    )


@engram_lookup_a2a_chunk_nvfp4_wait_on_stream.register_fake
def _engram_lookup_a2a_chunk_nvfp4_wait_on_stream_fake(
    source, weight, scales, hashes, count, rank_tensor, out, timings, frame, barrier_input, barrier_output,
    interval, barrier, event, begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads,
    table_rows, strided_rank, stream_handle, global_scale, r0=0, r1=0, r2=0, ready_ev_handle=-1,
) -> None:
    pass


@torch.library.custom_op("flare::engram_lookup_a2a_chunk_nvfp4", mutates_args=("out",))
def engram_lookup_a2a_chunk_nvfp4(
    source: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    hashes: torch.Tensor,
    count: torch.Tensor,
    rank_tensor: torch.Tensor,
    out: torch.Tensor,
    begin: int,
    chunk_rows: int,
    shard_rows: int,
    half_tokens: int,
    world: int,
    local_heads: int,
    staged_heads: int,
    table_rows: int,
    strided_rank: bool,
    global_scale: float,
    r0: int = 0,
    r1: int = 0,
    r2: int = 0,
    wait_ev_handle: int = -1,
    extra_dep: torch.Tensor | None = None,
) -> None:
    del extra_dep
    from .engram import _wait_engram_event

    _wait_engram_event(source, wait_ev_handle)
    run_lookup_a2a_chunk_nvfp4(
        weight, scales, hashes, count, rank_tensor, out,
        begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows,
        strided_rank, global_scale, r0, r1, r2,
    )


@engram_lookup_a2a_chunk_nvfp4.register_fake
def _engram_lookup_a2a_chunk_nvfp4_fake(
    source, weight, scales, hashes, count, rank_tensor, out, begin, chunk_rows, shard_rows, half_tokens,
    world, local_heads, staged_heads, table_rows, strided_rank, global_scale, r0=0, r1=0, r2=0,
    wait_ev_handle=-1, extra_dep=None,
) -> None:
    pass


__all__ = [
    "ENGRAM_NVFP4_ENCODING",
    "ENGRAM_NVFP4_GLOBAL_SCALE",
    "ENGRAM_NVFP4_ROW_BYTES",
    "ENGRAM_NVFP4_SCALE_BLOCK",
    "ENGRAM_NVFP4_SCALE_BYTES",
    "ENGRAM_NVFP4_WEIGHT_BYTES",
    "ENGRAM_NVFP4_WIDTH",
    "PreparedNvfp4EngramLookup",
    "dequantize_fp8_e8m0_rows",
    "dequantize_nvfp4_rows_cpu",
    "engram_lookup_a2a_chunk_nvfp4",
    "engram_lookup_a2a_chunk_nvfp4_wait",
    "engram_lookup_a2a_chunk_nvfp4_wait_on_stream",
    "quantize_fp32_engram_chunk_to_nvfp4",
    "quantize_fp8_engram_chunk_to_nvfp4",
    "quantize_fp8_engram_spans_to_nvfp4",
    "run_lookup_a2a_chunk_nvfp4",
]
