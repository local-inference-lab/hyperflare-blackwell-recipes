# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Triton pack/unpack kernels for row-sharded PCIe AllGather payloads."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components._cuda_device import cuda_device_context, same_operand_device

_PACK_TRITON_CONFIG = triton.Config({}, num_warps=4)
_PACKED_ALIGN_BYTES = 64


def packed_mxfp8_columns(hidden: int, *, extra_bf16_cols: int = 0) -> int:
    """Return the 64B-aligned BF16 column count for one packed [fp8_vals, ue8m0_scales(, extra_bf16)] row."""
    if type(hidden) is not int or hidden <= 0 or hidden % 128 != 0:
        raise ValueError("packed MXFP8 rows require positive hidden size aligned to 128 elements")
    if type(extra_bf16_cols) is not int or extra_bf16_cols < 0 or extra_bf16_cols % 2 != 0:
        raise ValueError("extra_bf16_cols must be a non-negative even integer")
    raw_bytes = hidden + (hidden // 32) + extra_bf16_cols * 2
    aligned_bytes = ((raw_bytes + _PACKED_ALIGN_BYTES - 1) // _PACKED_ALIGN_BYTES) * _PACKED_ALIGN_BYTES
    return aligned_bytes // 2


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit(do_not_specialize_on_alignment=["EXTRA"])
def _write_extra_into_packed_mxfp8_kernel(
    EXTRA,
    PACKED,
    EXTRA_OFF_I32: tl.constexpr,
    EXTRA_I32: tl.constexpr,
    EXTRA_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Write extra BF16 columns into an already-MXFP8-populated packed row buffer."""
    row = tl.program_id(0).to(tl.int64)
    out_row = PACKED + row * TOTAL_I32
    ex = tl.arange(0, EXTRA_POW2)
    ex_mask = ex < EXTRA_I32
    tl.store(
        out_row + EXTRA_OFF_I32 + ex,
        tl.load(EXTRA + row * EXTRA_I32 + ex, mask=ex_mask),
        mask=ex_mask,
    )
    if TOTAL_I32 > EXTRA_OFF_I32 + EXTRA_I32:
        pad = tl.arange(0, 16)
        pad_mask = pad < (TOTAL_I32 - (EXTRA_OFF_I32 + EXTRA_I32))
        tl.store(
            out_row + EXTRA_OFF_I32 + EXTRA_I32 + pad,
            tl.zeros((16,), dtype=tl.int32),
            mask=pad_mask,
        )


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _unpack_mxfp8_to_bases_kernel(
    PACKED,
    A_VALUES,
    SCALE_ROWS,
    SCALE_MMA,
    ROWS: tl.constexpr,
    H_I32: tl.constexpr,
    K_TILES: tl.constexpr,
    K_TILES_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Unpack gathered MXFP8 rows into (a_values, scale_rows, swizzled scale_mma) in one pass."""
    row = tl.program_id(0).to(tl.int64)
    m_tile = row // 128
    rem = row - m_tile * 128
    m_q = rem // 32
    m_r = rem - m_q * 32
    kt = tl.arange(0, K_TILES_POW2).to(tl.int64)
    kt_mask = kt < K_TILES
    mma_idx = ((m_tile * K_TILES + kt) * 32 + m_r) * 4 + m_q

    if row < ROWS:
        in_row = PACKED + row * TOTAL_I32
        val_row = A_VALUES + row * H_I32
        for off in tl.static_range(0, H_I32, 512):
            idx = off + tl.arange(0, 512)
            mask = idx < H_I32
            tl.store(
                val_row + idx,
                tl.load(in_row + idx, mask=mask, eviction_policy="evict_first"),
                mask=mask,
            )
        sc_words = tl.load(in_row + H_I32 + kt, mask=kt_mask, eviction_policy="evict_first")
        tl.store(SCALE_ROWS + row * K_TILES + kt, sc_words, mask=kt_mask)
        tl.store(SCALE_MMA + mma_idx, sc_words, mask=kt_mask)
    else:
        tl.store(
            SCALE_MMA + mma_idx,
            tl.full((K_TILES_POW2,), 0x7F7F7F7F, dtype=tl.int32),
            mask=kt_mask,
            eviction_policy="evict_first",
        )


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit(do_not_specialize_on_alignment=["EXTRA_OUT", "EXTRA_COL_OFF_I32_PTR"])
def _unpack_mxfp8_extra_to_bases_kernel(
    PACKED,
    A_VALUES,
    SCALE_ROWS,
    SCALE_MMA,
    EXTRA_OUT,
    EXTRA_COL_OFF_I32_PTR,
    ROWS: tl.constexpr,
    H_I32: tl.constexpr,
    K_TILES: tl.constexpr,
    K_TILES_POW2: tl.constexpr,
    EXTRA_BF16_I32: tl.constexpr,
    EXTRA_SLICE_I32: tl.constexpr,
    EXTRA_SLICE_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Unpack gathered MXFP8+extra rows into (a_values, scale_rows, swizzled scale_mma, extra_slice)."""
    row = tl.program_id(0).to(tl.int64)
    m_tile = row // 128
    rem = row - m_tile * 128
    m_q = rem // 32
    m_r = rem - m_q * 32
    kt = tl.arange(0, K_TILES_POW2).to(tl.int64)
    kt_mask = kt < K_TILES
    mma_idx = ((m_tile * K_TILES + kt) * 32 + m_r) * 4 + m_q

    if row < ROWS:
        in_row = PACKED + row * TOTAL_I32
        val_row = A_VALUES + row * H_I32
        for off in tl.static_range(0, H_I32, 512):
            idx = off + tl.arange(0, 512)
            mask = idx < H_I32
            tl.store(
                val_row + idx,
                tl.load(in_row + idx, mask=mask, eviction_policy="evict_first"),
                mask=mask,
            )
        sc_words = tl.load(in_row + H_I32 + kt, mask=kt_mask, eviction_policy="evict_first")
        tl.store(SCALE_ROWS + row * K_TILES + kt, sc_words, mask=kt_mask)
        tl.store(SCALE_MMA + mma_idx, sc_words, mask=kt_mask)
        col_off = tl.load(EXTRA_COL_OFF_I32_PTR).to(tl.int64)
        ex = tl.arange(0, EXTRA_SLICE_POW2).to(tl.int64)
        ex_mask = ex < EXTRA_SLICE_I32
        ex_load_mask = ex_mask & (col_off >= 0) & (col_off + ex < EXTRA_BF16_I32)
        tl.store(
            EXTRA_OUT + row * EXTRA_SLICE_I32 + ex,
            tl.load(
                in_row + H_I32 + K_TILES + col_off + ex,
                mask=ex_load_mask,
                other=0,
                eviction_policy="evict_first",
            ),
            mask=ex_mask,
        )
    else:
        tl.store(
            SCALE_MMA + mma_idx,
            tl.full((K_TILES_POW2,), 0x7F7F7F7F, dtype=tl.int32),
            mask=kt_mask,
            eviction_policy="evict_first",
        )


def write_extra_into_packed_mxfp8(
    packed: torch.Tensor,
    extra_bf16: torch.Tensor,
    *,
    hidden: int,
) -> torch.Tensor:
    """Write [rows, extra_cols] BF16 into an already-MXFP8-populated packed buffer (in-place)."""
    if packed.ndim != 2 or extra_bf16.ndim != 2:
        raise ValueError("write_extra_into_packed_mxfp8 requires 2D packed and extra_bf16 tensors")
    target_device, first_tensor = same_operand_device(
        packed,
        extra_bf16,
        op_name="write_extra_into_packed_mxfp8",
    )
    rows = int(packed.shape[0])
    extra_cols = int(extra_bf16.shape[1])
    if extra_cols <= 0:
        raise ValueError("write_extra_into_packed_mxfp8 requires extra_cols > 0")
    total_bf16_cols = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols)
    if packed.shape != (rows, total_bf16_cols) or packed.dtype is not torch.bfloat16 or not packed.is_contiguous():
        raise ValueError(f"packed buffer must be contiguous BF16 [{rows}, {total_bf16_cols}]")
    if (
        extra_bf16.shape != (rows, extra_cols)
        or extra_bf16.dtype is not torch.bfloat16
        or not extra_bf16.is_contiguous()
    ):
        raise ValueError("extra_bf16 must be contiguous BF16 [rows, extra_cols]")
    if rows == 0:
        return packed
    if not packed.is_cuda:
        sc_end = hidden + hidden // 32
        ex_end = sc_end + extra_cols * 2
        packed_u8 = packed.view(torch.uint8)
        packed_u8[:, sc_end:ex_end].copy_(extra_bf16.view(torch.uint8))
        if ex_end < total_bf16_cols * 2:
            packed_u8[:, ex_end:].zero_()
        return packed
    ex_off_i32 = hidden // 4 + hidden // 128
    ex_i32 = extra_cols // 2
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_write_extra_into_packed_mxfp8_kernel)[(rows,)](
            extra_bf16.view(torch.int32),
            packed.view(torch.int32),
            ex_off_i32,
            ex_i32,
            triton.next_power_of_2(ex_i32),
            total_bf16_cols // 2,
        )
    return packed


def unpack_mxfp8_to_encoded_bases(
    packed: torch.Tensor,
    *,
    hidden: int,
    extra_bf16_cols: int = 0,
    extra_slice_cols: int = 0,
    extra_col_offset_i32: torch.Tensor | None = None,
):
    """Unpack gathered MXFP8(+extra) rows into (a_values, scale_rows, scale_mma)[, extra_slice]."""
    total_bf16_cols = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_bf16_cols)
    if (
        packed.ndim != 2
        or packed.shape[1] != total_bf16_cols
        or packed.dtype is not torch.bfloat16
        or not packed.is_contiguous()
    ):
        raise ValueError(f"unpack_mxfp8_to_encoded_bases requires contiguous BF16 [rows, {total_bf16_cols}]")
    rows = int(packed.shape[0])
    padded_rows = ((rows + 127) // 128) * 128
    m_tiles = padded_rows // 128
    k_tiles = hidden // 128
    has_extra = extra_slice_cols > 0
    if has_extra:
        if extra_slice_cols % 2 != 0 or extra_slice_cols > extra_bf16_cols:
            raise ValueError("extra_slice_cols must be even and <= extra_bf16_cols")
        if (
            extra_col_offset_i32 is None
            or extra_col_offset_i32.dtype is not torch.int32
            or extra_col_offset_i32.numel() != 1
        ):
            raise ValueError(
                "extra_col_offset_i32 must be a 1-element int32 tensor on packed.device when extra_slice_cols > 0"
            )
    target_device, first_tensor = same_operand_device(
        packed,
        extra_col_offset_i32 if has_extra else None,
        op_name="unpack_mxfp8_to_encoded_bases",
    )

    if not packed.is_cuda:
        if has_extra:
            off_bf16 = int(extra_col_offset_i32.item()) * 2
            if not 0 <= off_bf16 <= extra_bf16_cols - extra_slice_cols:
                raise ValueError(
                    f"extra_col_offset_i32 out of bounds: offset {off_bf16} BF16 cols "
                    f"with slice {extra_slice_cols} exceeds extra_bf16_cols={extra_bf16_cols}"
                )
        if rows == 0:
            bases = (
                torch.empty((0, hidden), dtype=torch.float8_e4m3fn, device=packed.device),
                torch.empty((1, 0, hidden // 32), dtype=torch.uint8, device=packed.device),
                torch.empty((1, 0, k_tiles, 32, 4, 4), dtype=torch.uint8, device=packed.device),
            )
            if not has_extra:
                return bases
            return bases, torch.empty((0, extra_slice_cols), dtype=torch.bfloat16, device=packed.device)
        from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma

        u8 = packed.view(torch.uint8)
        a_values = u8[:, :hidden].contiguous().view(torch.float8_e4m3fn)
        sc_end = hidden + hidden // 32
        a_scales = u8[:, hidden:sc_end].contiguous()
        scale_rows = a_scales.view(1, rows, hidden // 32)
        scale_mma = pack_mxfp8_scale_mma(a_scales, hidden)
        bases = (a_values, scale_rows, scale_mma)
        if not has_extra:
            return bases
        ex_u8 = u8[:, sc_end + off_bf16 * 2 : sc_end + (off_bf16 + extra_slice_cols) * 2].contiguous()
        return bases, ex_u8.view(torch.bfloat16)

    dev = packed.device
    a_values = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=dev)
    scale_rows = torch.empty((1, rows, hidden // 32), dtype=torch.uint8, device=dev)
    scale_mma = torch.empty((1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
    if rows == 0:
        if has_extra:
            return (a_values, scale_rows, scale_mma), torch.empty((0, extra_slice_cols), dtype=torch.bfloat16, device=dev)
        return (a_values, scale_rows, scale_mma)
    h_i32 = hidden // 4
    total_i32 = total_bf16_cols // 2
    kt_pow2 = triton.next_power_of_2(k_tiles)
    if has_extra:
        ex_bf16_i32 = extra_bf16_cols // 2
        ex_slice_i32 = extra_slice_cols // 2
        extra_out = torch.empty((rows, extra_slice_cols), dtype=torch.bfloat16, device=dev)
        with cuda_device_context(target_device, tensor=first_tensor):
            torch.library.wrap_triton(_unpack_mxfp8_extra_to_bases_kernel)[(padded_rows,)](
                packed.view(torch.int32),
                a_values.view(torch.int32),
                scale_rows.view(torch.int32),
                scale_mma.view(torch.int32),
                extra_out.view(torch.int32),
                extra_col_offset_i32,
                rows,
                h_i32,
                k_tiles,
                kt_pow2,
                ex_bf16_i32,
                ex_slice_i32,
                triton.next_power_of_2(ex_slice_i32),
                total_i32,
            )
        return (a_values, scale_rows, scale_mma), extra_out

    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_unpack_mxfp8_to_bases_kernel)[(padded_rows,)](
            packed.view(torch.int32),
            a_values.view(torch.int32),
            scale_rows.view(torch.int32),
            scale_mma.view(torch.int32),
            rows,
            h_i32,
            k_tiles,
            kt_pow2,
            total_i32,
        )
    return (a_values, scale_rows, scale_mma)


def warmup_mxfp8_pack(
    rows_sh: int,
    rows_full: int,
    *,
    hidden: int,
    extra_bf16_cols: int = 0,
    extra_slice_cols: int = 0,
    device: torch.device,
) -> None:
    """Pre-warm MXFP8 extra-write and unpack Triton kernels before CUDA graph capture."""
    from ignition.preparation.triton import warmup_triton

    target_device = torch.device(device)
    if target_device.type != "cuda":
        raise ValueError(f"warmup_mxfp8_pack requires a CUDA device, got {target_device!r}")

    total_bf16_cols = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_bf16_cols)
    h_i32 = hidden // 4
    k_tiles = hidden // 128
    kt_pow2 = triton.next_power_of_2(k_tiles)
    total_i32 = total_bf16_cols // 2
    padded_full = ((rows_full + 127) // 128) * 128
    m_tiles = padded_full // 128

    if extra_slice_cols > 0 and (extra_slice_cols % 2 != 0 or extra_slice_cols > extra_bf16_cols):
        raise ValueError("extra_slice_cols must be even and <= extra_bf16_cols")

    with cuda_device_context(target_device):
        if extra_bf16_cols > 0:
            ex_i32 = extra_bf16_cols // 2
            ex_pow2 = triton.next_power_of_2(ex_i32)
            ex_sh = torch.empty((rows_sh, ex_i32), dtype=torch.int32, device=target_device)
            packed_sh = torch.empty((rows_sh, total_i32), dtype=torch.int32, device=target_device)
            warmup_triton(
                _write_extra_into_packed_mxfp8_kernel.fn,
                (ex_sh, packed_sh),
                (rows_sh,),
                EXTRA_OFF_I32=h_i32 + k_tiles,
                EXTRA_I32=ex_i32,
                EXTRA_POW2=ex_pow2,
                TOTAL_I32=total_i32,
                num_warps=4,
            )

        packed_full = torch.empty((rows_full, total_i32), dtype=torch.int32, device=target_device)
        a_val_full = torch.empty((rows_full, h_i32), dtype=torch.int32, device=target_device)
        sc_rows_full = torch.empty((rows_full, k_tiles), dtype=torch.int32, device=target_device)
        sc_mma_full = torch.empty((m_tiles, k_tiles, 32, 4), dtype=torch.int32, device=target_device)
        if extra_slice_cols > 0:
            ex_bf16_i32 = extra_bf16_cols // 2
            ex_slice_i32 = extra_slice_cols // 2
            ex_out = torch.empty((rows_full, ex_slice_i32), dtype=torch.int32, device=target_device)
            off_ptr = torch.zeros((1,), dtype=torch.int32, device=target_device)
            warmup_triton(
                _unpack_mxfp8_extra_to_bases_kernel.fn,
                (packed_full, a_val_full, sc_rows_full, sc_mma_full, ex_out, off_ptr),
                (padded_full,),
                ROWS=rows_full,
                H_I32=h_i32,
                K_TILES=k_tiles,
                K_TILES_POW2=kt_pow2,
                EXTRA_BF16_I32=ex_bf16_i32,
                EXTRA_SLICE_I32=ex_slice_i32,
                EXTRA_SLICE_POW2=triton.next_power_of_2(ex_slice_i32),
                TOTAL_I32=total_i32,
                num_warps=4,
            )
        else:
            warmup_triton(
                _unpack_mxfp8_to_bases_kernel.fn,
                (packed_full, a_val_full, sc_rows_full, sc_mma_full),
                (padded_full,),
                ROWS=rows_full,
                H_I32=h_i32,
                K_TILES=k_tiles,
                K_TILES_POW2=kt_pow2,
                TOTAL_I32=total_i32,
                num_warps=4,
            )


def packed_a4_route_columns(hidden: int, top_k: int) -> int:
    """Return 64B-aligned BF16 column count for [x_q | x_sf | ids | weights] (A4 terms == 1)."""
    if type(hidden) is not int or hidden <= 0 or hidden % 64 != 0:
        raise ValueError("packed A4 route rows require positive hidden size divisible by 64")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("packed A4 route rows require positive integer top_k")
    raw_bytes = (hidden // 2) + (hidden // 16) + 8 * top_k
    padded_bytes = ((raw_bytes + _PACKED_ALIGN_BYTES - 1) // _PACKED_ALIGN_BYTES) * _PACKED_ALIGN_BYTES
    return padded_bytes // 2


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit(do_not_specialize_on_alignment=["IDS", "WEIGHTS"])
def _pack_a4_routes_kernel(
    X_Q,
    X_SF,
    IDS,
    WEIGHTS,
    OUT,
    Q_I32: tl.constexpr,
    Q_POW2: tl.constexpr,
    SF_I32: tl.constexpr,
    SF_POW2: tl.constexpr,
    K: tl.constexpr,
    K_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Pack row-local A4 x_q, x_sf, INT32 expert IDs, and FP32 route weights into one row."""
    row = tl.program_id(0).to(tl.int64)
    out_row = OUT + row * TOTAL_I32
    q_idx = tl.arange(0, Q_POW2)
    q_mask = q_idx < Q_I32
    tl.store(
        out_row + q_idx,
        tl.load(X_Q + row * Q_I32 + q_idx, mask=q_mask, eviction_policy="evict_first"),
        mask=q_mask,
        eviction_policy="evict_first",
    )
    sf_idx = tl.arange(0, SF_POW2)
    sf_mask = sf_idx < SF_I32
    tl.store(
        out_row + Q_I32 + sf_idx,
        tl.load(X_SF + row * SF_I32 + sf_idx, mask=sf_mask, eviction_policy="evict_first"),
        mask=sf_mask,
        eviction_policy="evict_first",
    )
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(
        out_row + Q_I32 + SF_I32 + k_idx,
        tl.load(IDS + row * K + k_idx, mask=k_mask, eviction_policy="evict_first"),
        mask=k_mask,
        eviction_policy="evict_first",
    )
    tl.store(
        out_row + Q_I32 + SF_I32 + K + k_idx,
        tl.load(WEIGHTS + row * K + k_idx, mask=k_mask, eviction_policy="evict_first"),
        mask=k_mask,
        eviction_policy="evict_first",
    )
    if TOTAL_I32 > Q_I32 + SF_I32 + 2 * K:
        pad = tl.arange(0, 16)
        pad_mask = pad < (TOTAL_I32 - (Q_I32 + SF_I32 + 2 * K))
        tl.store(
            out_row + Q_I32 + SF_I32 + 2 * K + pad,
            tl.zeros((16,), dtype=tl.int32),
            mask=pad_mask,
            eviction_policy="evict_first",
        )


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit(do_not_specialize_on_alignment=["IDS", "WEIGHTS"])
def _unpack_a4_routes_kernel(
    PACKED,
    X_Q,
    X_SF,
    IDS,
    WEIGHTS,
    Q_I32: tl.constexpr,
    Q_POW2: tl.constexpr,
    SF_I32: tl.constexpr,
    SF_POW2: tl.constexpr,
    K: tl.constexpr,
    K_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Unpack gathered A4+route rows into contiguous x_q, x_sf, expert IDs, and route weights."""
    row = tl.program_id(0).to(tl.int64)
    in_row = PACKED + row * TOTAL_I32
    q_idx = tl.arange(0, Q_POW2)
    q_mask = q_idx < Q_I32
    tl.store(
        X_Q + row * Q_I32 + q_idx,
        tl.load(in_row + q_idx, mask=q_mask, eviction_policy="evict_first"),
        mask=q_mask,
    )
    sf_idx = tl.arange(0, SF_POW2)
    sf_mask = sf_idx < SF_I32
    tl.store(
        X_SF + row * SF_I32 + sf_idx,
        tl.load(in_row + Q_I32 + sf_idx, mask=sf_mask, eviction_policy="evict_first"),
        mask=sf_mask,
    )
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(
        IDS + row * K + k_idx,
        tl.load(in_row + Q_I32 + SF_I32 + k_idx, mask=k_mask, eviction_policy="evict_first"),
        mask=k_mask,
    )
    tl.store(
        WEIGHTS + row * K + k_idx,
        tl.load(in_row + Q_I32 + SF_I32 + K + k_idx, mask=k_mask, eviction_policy="evict_first"),
        mask=k_mask,
    )


def pack_a4_routes(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
) -> torch.Tensor:
    """Pack [rows, K//8] x_q, [rows, K//64] x_sf, INT32 ids, and FP32 weights into contiguous BF16."""
    if x_q.ndim != 2 or x_q.dtype is not torch.int32 or not x_q.is_contiguous():
        raise ValueError("pack_a4_routes requires contiguous 2D int32 x_q")
    rows, q_i32 = int(x_q.shape[0]), int(x_q.shape[1])
    hidden = q_i32 * 8
    sf_i32 = hidden // 64
    if (
        x_sf.shape != (rows, sf_i32)
        or x_sf.dtype is not torch.int32
        or not x_sf.is_contiguous()
    ):
        raise ValueError(f"pack_a4_routes requires contiguous int32 [{rows}, {sf_i32}] x_sf")
    if (
        route_ids.ndim != 2
        or route_ids.shape[0] != rows
        or route_ids.dtype is not torch.int32
        or not route_ids.is_contiguous()
    ):
        raise ValueError("pack_a4_routes requires contiguous int32 [rows, top_k] route_ids")
    top_k = int(route_ids.shape[1])
    if (
        route_weights.shape != (rows, top_k)
        or route_weights.dtype is not torch.float32
        or not route_weights.is_contiguous()
    ):
        raise ValueError("pack_a4_routes requires contiguous float32 [rows, top_k] route_weights")
    target_device, first_tensor = same_operand_device(
        x_q,
        x_sf,
        route_ids,
        route_weights,
        op_name="pack_a4_routes",
    )
    total_bf16_cols = packed_a4_route_columns(hidden, top_k)
    total_i32 = total_bf16_cols // 2
    if rows == 0:
        return torch.empty((0, total_bf16_cols), dtype=torch.bfloat16, device=x_q.device)
    if not x_q.is_cuda:
        out_i32 = torch.zeros((rows, total_i32), dtype=torch.int32, device=x_q.device)
        out_i32[:, :q_i32].copy_(x_q)
        out_i32[:, q_i32 : q_i32 + sf_i32].copy_(x_sf)
        out_i32[:, q_i32 + sf_i32 : q_i32 + sf_i32 + top_k].copy_(route_ids)
        out_i32[:, q_i32 + sf_i32 + top_k : q_i32 + sf_i32 + 2 * top_k].copy_(route_weights.view(torch.int32))
        return out_i32.view(torch.bfloat16)

    out = torch.empty((rows, total_bf16_cols), dtype=torch.bfloat16, device=x_q.device)
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_pack_a4_routes_kernel)[(rows,)](
            x_q,
            x_sf,
            route_ids,
            route_weights.view(torch.int32),
            out.view(torch.int32),
            q_i32,
            triton.next_power_of_2(q_i32),
            sf_i32,
            triton.next_power_of_2(sf_i32),
            top_k,
            triton.next_power_of_2(top_k),
            total_i32,
        )
    return out


def unpack_a4_routes(
    packed: torch.Tensor,
    *,
    hidden: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack gathered [rows, total_bf16_cols] BF16 rows into (x_q, x_sf, route_ids, route_weights)."""
    total_bf16_cols = packed_a4_route_columns(hidden, top_k)
    if (
        packed.ndim != 2
        or packed.shape[1] != total_bf16_cols
        or packed.dtype is not torch.bfloat16
        or not packed.is_contiguous()
    ):
        raise ValueError(f"unpack_a4_routes requires contiguous BF16 [rows, {total_bf16_cols}]")
    rows = int(packed.shape[0])
    q_i32 = hidden // 8
    sf_i32 = hidden // 64
    total_i32 = total_bf16_cols // 2
    if rows == 0:
        return (
            torch.empty((0, q_i32), dtype=torch.int32, device=packed.device),
            torch.empty((0, sf_i32), dtype=torch.int32, device=packed.device),
            torch.empty((0, top_k), dtype=torch.int32, device=packed.device),
            torch.empty((0, top_k), dtype=torch.float32, device=packed.device),
        )
    if not packed.is_cuda:
        in_i32 = packed.view(torch.int32)
        x_q = in_i32[:, :q_i32].contiguous()
        x_sf = in_i32[:, q_i32 : q_i32 + sf_i32].contiguous()
        ids = in_i32[:, q_i32 + sf_i32 : q_i32 + sf_i32 + top_k].contiguous()
        wts = in_i32[:, q_i32 + sf_i32 + top_k : q_i32 + sf_i32 + 2 * top_k].contiguous().view(torch.float32)
        return x_q, x_sf, ids, wts

    target_device, first_tensor = same_operand_device(packed, op_name="unpack_a4_routes")
    x_q = torch.empty((rows, q_i32), dtype=torch.int32, device=packed.device)
    x_sf = torch.empty((rows, sf_i32), dtype=torch.int32, device=packed.device)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=packed.device)
    wts = torch.empty((rows, top_k), dtype=torch.float32, device=packed.device)
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_unpack_a4_routes_kernel)[(rows,)](
            packed.view(torch.int32),
            x_q,
            x_sf,
            ids,
            wts.view(torch.int32),
            q_i32,
            triton.next_power_of_2(q_i32),
            sf_i32,
            triton.next_power_of_2(sf_i32),
            top_k,
            triton.next_power_of_2(top_k),
            total_i32,
        )
    return x_q, x_sf, ids, wts


def warmup_a4_route_pack(
    rows_sh: int,
    rows_full: int,
    *,
    hidden: int,
    top_k: int,
    device: torch.device,
) -> None:
    """Pre-warm A4 route pack/unpack Triton kernels before CUDA graph capture."""
    from ignition.preparation.triton import warmup_triton

    target_device = torch.device(device)
    if target_device.type != "cuda":
        raise ValueError(f"warmup_a4_route_pack requires a CUDA device, got {target_device!r}")

    total_bf16_cols = packed_a4_route_columns(hidden, top_k)
    q_i32 = hidden // 8
    sf_i32 = hidden // 64
    total_i32 = total_bf16_cols // 2
    q_pow2 = triton.next_power_of_2(q_i32)
    sf_pow2 = triton.next_power_of_2(sf_i32)
    k_pow2 = triton.next_power_of_2(top_k)

    with cuda_device_context(target_device):
        xq_sh = torch.empty((rows_sh, q_i32), dtype=torch.int32, device=target_device)
        xsf_sh = torch.empty((rows_sh, sf_i32), dtype=torch.int32, device=target_device)
        ids_sh = torch.empty((rows_sh, top_k), dtype=torch.int32, device=target_device)
        wts_sh = torch.empty((rows_sh, top_k), dtype=torch.int32, device=target_device)
        packed_sh = torch.empty((rows_sh, total_i32), dtype=torch.int32, device=target_device)
        warmup_triton(
            _pack_a4_routes_kernel.fn,
            (xq_sh, xsf_sh, ids_sh, wts_sh, packed_sh),
            (rows_sh,),
            Q_I32=q_i32,
            Q_POW2=q_pow2,
            SF_I32=sf_i32,
            SF_POW2=sf_pow2,
            K=top_k,
            K_POW2=k_pow2,
            TOTAL_I32=total_i32,
            num_warps=4,
        )

        packed_full = torch.empty((rows_full, total_i32), dtype=torch.int32, device=target_device)
        xq_full = torch.empty((rows_full, q_i32), dtype=torch.int32, device=target_device)
        xsf_full = torch.empty((rows_full, sf_i32), dtype=torch.int32, device=target_device)
        ids_full = torch.empty((rows_full, top_k), dtype=torch.int32, device=target_device)
        wts_full = torch.empty((rows_full, top_k), dtype=torch.int32, device=target_device)
        warmup_triton(
            _unpack_a4_routes_kernel.fn,
            (packed_full, xq_full, xsf_full, ids_full, wts_full),
            (rows_full,),
            Q_I32=q_i32,
            Q_POW2=q_pow2,
            SF_I32=sf_i32,
            SF_POW2=sf_pow2,
            K=top_k,
            K_POW2=k_pow2,
            TOTAL_I32=total_i32,
            num_warps=4,
        )
