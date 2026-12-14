# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ExLlamaV3 MUL1 checkpoint validation, dense dequantization, and routed expert loading for DeepSeek V4.1 Flash."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from ignition.progress import phase

from hyperflare_recipes.components.weights import (
    _aligned_range,
    prepare_experts_weights,
)
from ignition.preparation.persistent import persistent_empty, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor

__all__ = [
    "EXL3_DENSE_BITS",
    "EXL3_EXPERT_BITS",
    "EXL3_HADAMARD_BLOCK_SIZE",
    "EXL3_MUL1_SENTINEL",
    "EXL3_SLOT_CHANNELS",
    "dequantize_mul1_linear",
    "dequantize_mul1_source_slice",
    "dequantize_mul1_tiles",
    "estimate_exl3_checkpoint_bytes",
    "hadamard_128_matrix",
    "is_exl3_quantization",
    "load_exl3_attention_output",
    "load_exl3_mul1_experts",
    "mul1_codebook_lut",
    "quantize_mul1_source_to_mxfp8_blocks",
    "validate_exl3_quantization",
    "validate_mul1_sentinel",
]

EXL3_MUL1_SENTINEL = 0x83DCD12D
EXL3_HADAMARD_BLOCK_SIZE = 128
EXL3_SLOT_CHANNELS = 32
EXL3_EXPERT_BITS = (2, 3, 4, 5, 6)
EXL3_DENSE_BITS = (1, 2, 3, 4, 5, 6, 7, 8)
_DEFAULT_CHUNK_N = 4096
_EXPERT_COPY_BATCH = 64

_MUL1_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_HAD128_CACHE: dict[torch.device, torch.Tensor] = {}
_TILE_INDEX_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, ...]] = {}


def is_exl3_quantization(quant: object) -> bool:
    """Return whether a checkpoint ``quantization_config`` declares EXL3 weights."""
    return isinstance(quant, dict) and quant.get("quant_method") == "exl3"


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


def mul1_codebook_lut(device: torch.device | str) -> torch.Tensor:
    """Return the exact 65,536-entry FP16 LUT for ExLlamaV3 ``cb == 2`` (MUL1)."""
    dev = torch.device(device)
    cached = _MUL1_LUT_CACHE.get(dev)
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
    _MUL1_LUT_CACHE[dev] = lut
    return lut


def hadamard_128_matrix(device: torch.device | str) -> torch.Tensor:
    """Return the orthonormal 128x128 Sylvester Hadamard matrix in FP32."""
    dev = torch.device(device)
    cached = _HAD128_CACHE.get(dev)
    if cached is not None:
        return cached
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < EXL3_HADAMARD_BLOCK_SIZE:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    mat = (h / (EXL3_HADAMARD_BLOCK_SIZE**0.5)).to(device=dev, dtype=torch.float32)
    _HAD128_CACHE[dev] = mat
    return mat


def _tile_index_tables(device: torch.device, bits: int) -> tuple[torch.Tensor, ...]:
    key = (device, bits)
    cached = _TILE_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    width = 8 * bits
    idx = torch.arange(256, device=device, dtype=torch.int64)
    end_bit = (idx + 257) * bits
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
    _TILE_INDEX_CACHE[key] = tables
    return tables


@torch.no_grad()
def dequantize_mul1_tiles(
    trellis: torch.Tensor,
    *,
    lut: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode ``[K/16, N/16, 16*bits]`` int16 EXL3 MUL1 tiles to FP32 ``[K, N]``."""
    if trellis.ndim != 3 or trellis.dtype != torch.int16:
        raise ValueError(
            f"EXL3 trellis must be 3D int16 [K/16, N/16, 16*bits], got {trellis.dtype} {tuple(trellis.shape)}"
        )
    k_tiles, n_tiles, tile_i16 = trellis.shape
    if tile_i16 <= 0 or tile_i16 % 16 != 0:
        raise ValueError(
            f"EXL3 trellis tile width must be a positive multiple of 16, got {tile_i16}"
        )
    bits = tile_i16 // 16
    if bits not in EXL3_DENSE_BITS:
        raise ValueError(f"unsupported EXL3 MUL1 bitrate {bits}; expected 1..8")
    device = trellis.device
    table = mul1_codebook_lut(device) if lut is None else lut
    first_word, last_word, shift, k_local, n_local = _tile_index_tables(device, bits)
    width = 8 * bits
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
) -> torch.Tensor:
    """Dequantize one EXL3 MUL1 linear layer into a dense ``[N, K]`` weight matrix.

    Follows ExLlamaV3 full-rotation convention ``y = ((x * suh) @ H128 @ Q @ H128) * svh``,
    producing ``W_nk`` such that ``y = x @ W_nk.T``. Processes ``N`` in 128-aligned chunks to
    bound peak transient memory.
    """
    if mul1 is not None:
        validate_mul1_sentinel(mul1, name=name or "exl3.linear")
    if trellis.ndim != 3 or trellis.dtype != torch.int16:
        raise ValueError(f"{name}: expected int16 [K/16, N/16, 16*bits] trellis")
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
    lut = mul1_codebook_lut(device)
    h128 = hadamard_128_matrix(device)
    suh_dev = suh.to(device=device)
    svh_dev = svh.to(device=device)
    out = torch.empty((n_dim, k_dim), dtype=out_dtype, device=device)
    for n0 in range(0, n_dim, chunk_n):
        n1 = min(n0 + chunk_n, n_dim)
        q_kn = dequantize_mul1_tiles(trellis[:, n0 // 16 : n1 // 16, :], lut=lut)
        w_nk = _apply_h128_and_scales(q_kn, suh_dev, svh_dev[n0:n1], h128)
        out[n0:n1].copy_(w_nk.to(out_dtype))
        del q_kn, w_nk
    return out


def _inspect_exl3_linear_sources(loader, prefix: str):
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
    if tile_i16 <= 0 or tile_i16 % 16 != 0 or (tile_i16 // 16) not in EXL3_DENSE_BITS:
        raise ValueError(f"{prefix}.trellis: invalid tile width {tile_i16}")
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
) -> torch.Tensor:
    """Dequantize a requested ``(rows, columns)`` slice of an EXL3 MUL1 linear layer into dense storage.

    Reads only the enclosing 128-aligned Hadamard blocks from ``loader._sources`` and processes
    rows in bounded chunks so transient GPU memory stays small even for wide vocabulary heads.
    """
    loader._require_open()
    trellis_src, suh_src, svh_src, mul1_src, n_dim, k_dim, tile_i16 = (
        _inspect_exl3_linear_sources(loader, prefix)
    )
    _validate_source_mul1(loader, mul1_src, prefix=prefix)

    r0, r1 = _aligned_range(rows, max(n_dim, rows[1]) if pad and rows else n_dim, 1)
    c0, c1 = _aligned_range(
        columns, max(k_dim, columns[1]) if pad and columns else k_dim, 1
    )
    alloc_zeros = torch.zeros if temporary else persistent_zeros
    out = alloc_zeros((r1 - r0, c1 - c0), dtype=out_dtype, device=loader.device)

    nr = max(0, min(r1, n_dim) - r0)
    nc = max(0, min(c1, k_dim) - c0)
    if nr == 0 or nc == 0:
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

    suh_blk = torch.empty((kb1 - kb0,), dtype=torch.float16, device=loader.device)
    loader._copy(suh_blk, suh_src[kb0:kb1], numeric=False)
    loader._session.flush()

    lut = mul1_codebook_lut(loader.device)
    h128 = hadamard_128_matrix(loader.device)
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

        q_kn = dequantize_mul1_tiles(trellis_chunk, lut=lut)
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
    _validate_source_mul1(loader, mul1_src, prefix=prefix)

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

    suh_blk = torch.empty((kb1 - kb0,), dtype=torch.float16, device=loader.device)
    loader._copy(suh_blk, suh_src[kb0:kb1], numeric=False)
    loader._session.flush()

    lut = mul1_codebook_lut(loader.device)
    h128 = hadamard_128_matrix(loader.device)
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

        q_kn = dequantize_mul1_tiles(trellis_chunk, lut=lut)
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
    g0, g1 = groups
    if g0 < 0 or g1 <= g0 or g0 % o_rank != 0 or g1 % o_rank != 0:
        raise ValueError(
            f"{prefix}: attention output group range {groups} must align to o_lora_rank={o_rank}"
        )
    if not pad and g1 > o_groups * o_rank:
        raise ValueError(
            f"{prefix}: group range {groups} exceeds o_groups * o_lora_rank ({o_groups * o_rank})"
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
    for idx in range(num_groups):
        grp = first_group + idx
        r_start = idx * o_rank
        r_stop = r_start + o_rank
        if grp < o_groups:
            vals, sc, _, _ = quantize_mul1_source_to_mxfp8_blocks(
                loader, f"{prefix}.wo_a.slice.{grp}", temporary=True
            )
            if tuple(vals.shape) != (o_rank, group_width):
                raise ValueError(
                    f"{prefix}.wo_a.slice.{grp}: expected shape {(o_rank, group_width)}, "
                    f"got {tuple(vals.shape)}"
                )
            a[r_start:r_stop].copy_(vals)
            sa[r_start:r_stop].copy_(sc)
            del vals, sc
        else:
            a[r_start:r_stop].zero_()
            sa[r_start:r_stop].fill_(127)

    b, sb, _, _ = quantize_mul1_source_to_mxfp8_blocks(
        loader, f"{prefix}.wo_b", columns=groups, pad=pad, temporary=False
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
    layer_bits: int | None = None
    for exp_idx, prefix in enumerate(prefixes):
        for proj in ("w1", "w3", "w2"):
            base = f"{prefix}.{proj}"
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
            if tile_i16 <= 0 or tile_i16 % 16 != 0:
                raise ValueError(f"{base}.trellis: invalid tile width {tile_i16}")
            bits = tile_i16 // 16
            if bits not in EXL3_EXPERT_BITS:
                raise ValueError(
                    f"{base}.trellis: unsupported EXL3 expert bitrate K{bits}; expected 2..6"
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
    tile_i16 = 16 * layer_bits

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
            slots, num_experts * 3 * hidden_tiles * 64 * layer_bits
        )
        rate = torch.tensor([(layer_bits << 4) | layer_bits], dtype=torch.uint8)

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
    if rep is None or getattr(rep.value, "trellis_codebook", None) != "mul1":
        raise ValueError(
            f"{layer_label}: EXL3 MUL1 preparation did not retain MUL1 Trellis weights"
        )
    for field in ("gate_suh", "up_suh", "intermediate_rotations", "down_svh"):
        tensor = getattr(rep.value, field, None)
        if isinstance(tensor, torch.Tensor):
            record_numeric_tensor(tensor)
    return prepared


def _inspect_local_exl3_layer_bits(
    metadata: Path, num_layers: int, draft_layers: int
) -> tuple[list[int] | None, list[int] | None]:
    """Read exact per-layer EXL3 expert bitrates from local safetensors headers when available."""
    index_path = metadata / "model.safetensors.index.json"
    if not index_path.is_file():
        return None, None
    try:
        index = json.loads(index_path.read_text())
    except (OSError, ValueError):
        return None, None
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        return None, None

    from safetensors import safe_open

    shard_keys: dict[str, list[tuple[bool, int, str]]] = {}
    for layer in range(num_layers):
        key = f"layers.{layer}.ffn.experts.0.w1.trellis"
        shard = weight_map.get(key)
        if not isinstance(shard, str):
            return None, None
        shard_path = metadata / shard
        if not shard_path.is_file():
            return None, None
        shard_keys.setdefault(str(shard_path), []).append((False, layer, key))

    mtp_complete = True
    for layer in range(draft_layers):
        key = f"mtp.{layer}.ffn.experts.0.w1.trellis"
        shard = weight_map.get(key)
        if not isinstance(shard, str) or not (metadata / shard).is_file():
            mtp_complete = False
            break
        shard_keys.setdefault(str(metadata / shard), []).append((True, layer, key))

    backbone_bits = [0] * num_layers
    draft_bits: list[int] | None = [0] * draft_layers if mtp_complete else None
    try:
        for shard_path, entries in shard_keys.items():
            with safe_open(shard_path, framework="pt", device="cpu") as fh:
                for is_draft, layer, key in entries:
                    if is_draft and draft_bits is None:
                        continue
                    shape = fh.get_slice(key).get_shape()
                    if len(shape) != 3 or shape[2] % 16 != 0:
                        return None, None
                    bits = int(shape[2]) // 16
                    if is_draft:
                        assert draft_bits is not None
                        draft_bits[layer] = bits
                    else:
                        backbone_bits[layer] = bits
    except Exception:
        return None, None
    return backbone_bits, draft_bits


def estimate_exl3_checkpoint_bytes(
    metadata: Path, raw_config: dict
) -> tuple[int, int, int]:
    """Estimate EXL3 resident routed expert bytes and DSpark draft bytes.

    Returns ``(backbone_routed_sharded_bytes, backbone_routed_replicated_bytes, draft_bytes)``.
    Reads exact per-layer expert bitrates from local safetensors headers when shards are present
    and falls back to ``quantization_config.avg_bits`` and ``mtp_bits`` for metadata-only inspection.
    """
    text = raw_config["text_config"]
    quant = raw_config["quantization_config"]
    validate_exl3_quantization(quant)

    hidden = int(text["hidden_size"])
    inter = int(text["moe_intermediate_size"])
    num_layers = int(text["num_hidden_layers"])
    num_experts = int(text["n_routed_experts"])
    draft_layers = int(text.get("num_nextn_predict_layers", 3))
    draft_experts = int(text.get("dspark_n_routed_experts", 128))

    backbone_bits, draft_bits = _inspect_local_exl3_layer_bits(
        metadata, num_layers, draft_layers
    )
    if backbone_bits is not None:
        routed_w_bytes = sum(
            3 * num_experts * hidden * inter * b // 8 for b in backbone_bits
        )
    else:
        avg_bits = float(quant.get("avg_bits", 3.0))
        routed_w_bytes = int(
            round(num_layers * 3 * num_experts * hidden * inter * avg_bits / 8.0)
        )

    # intermediate_rotations: [E, 3*I] fp16 (sharded across TP ranks).
    routed_inter_bytes = num_layers * num_experts * 3 * inter * 2
    # gate_suh, up_suh, down_svh: 3 * [E, H] fp16 (replicated per rank).
    routed_replicated_bytes = num_layers * num_experts * 3 * hidden * 2
    backbone_routed_sharded = routed_w_bytes + routed_inter_bytes

    if draft_bits is not None:
        draft_w_bytes = sum(
            3 * draft_experts * hidden * inter * b // 8 for b in draft_bits
        )
    else:
        mtp_bits = float(quant.get("mtp_bits", 4.0))
        draft_w_bytes = int(
            round(draft_layers * 3 * draft_experts * hidden * inter * mtp_bits / 8.0)
        )
    draft_inter_bytes = draft_layers * draft_experts * 3 * inter * 2
    draft_replicated_bytes = draft_layers * draft_experts * 3 * hidden * 2
    # Standard DSpark non-MoE bytes (7_932_874_632 - 3*128*3*5120*2304*17/32 = 713_428_872).
    draft_non_moe_bytes = 713_428_872
    draft_total_bytes = (
        draft_w_bytes + draft_inter_bytes + draft_replicated_bytes + draft_non_moe_bytes
    )
    return backbone_routed_sharded, routed_replicated_bytes, draft_total_bytes
