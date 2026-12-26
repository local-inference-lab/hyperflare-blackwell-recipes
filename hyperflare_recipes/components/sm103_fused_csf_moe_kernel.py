# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 TMA-native fused inline-CSF + dual-tier HBM/Grace-C2C swap-AB grouped GEMM kernels.

Subclasses upstream FlashInfer's ``Sm100BlockScaledGroupedGemmKernel`` to fuse:

1. **TMA-native ``csf_tma_v2`` inline scale decode directly in ``sSFA`` SMEM** for both
   4-bit NVFP4 (``1.93x`` smaller) and 1-bit MXFP8 (``6.47x`` smaller):
   - All per-plane byte offsets (``bases``, ``codes``, ``row_exc_beg``, ``exc_packed``) are
     compile-time constants — zero header loads in either ``weight_warp`` or ``csf_warp``.
   - ``weight_warp`` (warp 0) issues hardware 1D TMA ``cp.async.bulk`` for compressed ``codes``
     into the tail of ``sSFA[stage]`` right alongside ``tma_atom_a``, transferring 2x less
     scale traffic (NVFP4) or 8x less (MXFP8) across all pipeline stages with zero extra SMEM.
   - Dedicated ``csf_warp`` (warp 3) prefetches a 128-exception coalesced register window once
     per tile (covering >95% of FC1 and 100% of FC2 tiles with zero K-loop global loads),
     unpacks ``codes`` in-place in ``sSFA[stage]`` purely from SMEM, and applies pre-swizzled
     exceptions in ~12 ns via predicated ``st.shared.u8``.
2. **Unified dual-tier HBM + Grace-C2C expert routing via ``active_slot_map``**:
   for each tile's global expert ID, ``slot = active_slot_map[expert]`` routes both weight
   TMA and CSF 1D TMA / exception reads to HBM (``slot >= 0``) or Grace HOST_NUMA (``slot < 0``)
   in a single kernel launch.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op
import numpy as np
import torch

from flashinfer.cute_dsl.utils import (
    current_cuda_stream,
    get_cutlass_dtype,
    get_num_sm,
    torch_to_cutlass_dtype,
)
from flashinfer.fused_moe.cute_dsl.blackwell.custom_pipeline import PipelineUmmaAsync
from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab import (
    _blockscaled_ptr,
    _check_gemm_inputs,
)
from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab_kernel import (
    Sm100BlockScaledGroupedGemmKernel,
    Sm100BlockScaledMoeEpilogue,
    _blockscaled_dynamic_mma,
    _blockscaled_tma_gather4,
    _blockscaled_tma_sfb,
    _copy_gather_sf,
    _gather_mbarrier_arrive,
    _gather_mbarrier_wait,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
    release_gpu,
)
from flashinfer.fused_moe.cute_dsl.moe_utils import (
    normalize_cute_dsl_moe_activation_type,
    validate_cute_dsl_moe_situ_config,
)
from flashinfer.tllm_enums import (
    ActivationType,
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
)
from flashinfer.utils import get_compute_capability


# ---------------------------------------------------------------------------
# csf_tma_v2 zero-header self-contained per-expert layout & parallel encoder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CsfTmaV2PlaneOffsets:
    """Compile-time byte offsets for one plane (w13 or w2) inside a csf_tma_v2 expert row."""

    off_bases: int
    off_codes: int
    off_row_exc_beg: int
    off_exc_packed: int


@dataclass(frozen=True)
class CsfTmaV2RowLayout:
    """Fixed byte-offset layout shared by all experts in a layer."""

    w13_rows: int
    w13_cols: int
    w2_rows: int
    w2_cols: int
    bits: int
    w13: CsfTmaV2PlaneOffsets
    w2: CsfTmaV2PlaneOffsets

    def plane(self, plane_id: int) -> CsfTmaV2PlaneOffsets:
        if plane_id == 0:
            return self.w13
        if plane_id == 1:
            return self.w2
        raise ValueError(f"plane_id must be 0 or 1, got {plane_id}")


def compute_csf_tma_v2_layout(
    *,
    w13_rows: int,
    w13_cols: int,
    w2_rows: int,
    w2_cols: int,
    bits: int,
) -> CsfTmaV2RowLayout:
    """Compute fixed 16-byte-aligned byte offsets for a csf_tma_v2 expert row.

    Fixed-size arrays (bases, codes, row_exc_beg) come first at compile-time constant
    offsets; variable-length pre-swizzled uint32 exceptions for both planes share one
    contiguous ``exc_packed`` tail.
    """
    if bits not in (1, 4):
        raise ValueError(f"csf_tma_v2 bits must be 1 or 4, got {bits}")
    if w13_rows % 128 or w2_rows % 128 or w13_cols % 4 or w2_cols % 4:
        raise ValueError(
            f"csf_tma_v2 requires rows % 128 == 0 and cols % 4 == 0, got "
            f"w13=({w13_rows}, {w13_cols}), w2=({w2_rows}, {w2_cols})"
        )
    rg13, cg13 = w13_rows // 128, w13_cols // 4
    rg2, cg2 = w2_rows // 128, w2_cols // 4
    cb = 256 if bits == 4 else 64

    off_w13_bases = 0
    off_w13_codes = off_w13_bases + rg13 * 128
    off_w2_bases = off_w13_codes + rg13 * cg13 * cb
    off_w2_codes = off_w2_bases + rg2 * 128
    off_w13_exc_beg = off_w2_codes + rg2 * cg2 * cb
    off_w2_exc_beg = (off_w13_exc_beg + (rg13 + 1) * 4 + 15) & ~15
    off_exc_packed = (off_w2_exc_beg + (rg2 + 1) * 4 + 15) & ~15
    return CsfTmaV2RowLayout(
        w13_rows=w13_rows,
        w13_cols=w13_cols,
        w2_rows=w2_rows,
        w2_cols=w2_cols,
        bits=bits,
        w13=CsfTmaV2PlaneOffsets(off_w13_bases, off_w13_codes, off_w13_exc_beg, off_exc_packed),
        w2=CsfTmaV2PlaneOffsets(off_w2_bases, off_w2_codes, off_w2_exc_beg, off_exc_packed),
    )


def encode_csf_tma_v2_plane(
    raw_u8: np.ndarray,
    row_perm: np.ndarray | None,
    *,
    bits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized lossless encoder for one expert scale plane into csf_tma_v2 arrays.

    Returns ``(bases_u8, codes_u8, row_exc_beg_u32, exc_packed_u32)`` where each
    packed uint32 exception encodes ``(k_group_idx << 17) | (val << 9) | f8_byte_off``.
    """
    if bits not in (1, 4):
        raise ValueError(f"csf_tma_v2 bits must be 1 or 4, got {bits}")
    p = np.ascontiguousarray(raw_u8 if row_perm is None else raw_u8[row_perm], dtype=np.uint8)
    rows, cols = p.shape
    if rows % 128 or cols % 4:
        raise ValueError(f"Expected rows%128==0 and cols%4==0, got {(rows, cols)}")
    rg, cg = rows // 128, cols // 4
    max_code = (1 << bits) - 1

    # Optimal per-row base in [0, 255 - max_code] maximizing in-window hits.
    counts_mat = np.zeros((rows, 256), dtype=np.int32)
    np.add.at(counts_mat, (np.arange(rows)[:, None], p), 1)
    csum = np.cumsum(counts_mat, axis=1)
    win = csum[:, max_code:] - np.concatenate(
        [np.zeros((rows, 1), dtype=np.int32), csum[:, : -(max_code + 1)]],
        axis=1,
    )
    bases = np.argmax(win, axis=1).astype(np.uint8)

    # Permute bases per 128-row group into (32 lanes x 4 bytes) order:
    # lane rlo owns rows [rlo, rlo+32, rlo+64, rlo+96].
    bases_out = np.ascontiguousarray(
        bases.reshape(rg, 4, 32).transpose(0, 2, 1).reshape(rg * 128),
        dtype=np.uint8,
    )

    diff = p.astype(np.int16) - bases[:, None].astype(np.int16)
    clamped = np.clip(diff, 0, max_code).astype(np.uint8)
    c5 = clamped.reshape(rg, 4, 32, cg, 4).transpose(0, 3, 2, 1, 4)  # (rg, cg, rlo, rhi, c)
    if bits == 4:
        codes_out = np.ascontiguousarray(
            (c5[..., 0::2] | (c5[..., 1::2] << 4)).reshape(rg * cg * 256),
            dtype=np.uint8,
        )
    else:
        nib = c5[..., 0] | (c5[..., 1] << 1) | (c5[..., 2] << 2) | (c5[..., 3] << 3)
        packed_1b = np.empty((rg, cg, 32, 2), dtype=np.uint8)
        packed_1b[..., 0] = nib[..., 0] | (nib[..., 1] << 4)
        packed_1b[..., 1] = nib[..., 2] | (nib[..., 3] << 4)
        codes_out = np.ascontiguousarray(packed_1b.reshape(rg * cg * 64), dtype=np.uint8)

    exc5 = ((diff < 0) | (diff > max_code)).reshape(rg, 4, 32, cg, 4).transpose(0, 3, 2, 1, 4)
    p5 = p.reshape(rg, 4, 32, cg, 4).transpose(0, 3, 2, 1, 4)
    rg_i, cg_i, rlo_i, rhi_i, c_i = np.nonzero(exc5)
    foff = (
        (rlo_i.astype(np.uint32) << 4)
        | (rhi_i.astype(np.uint32) << 2)
        | c_i.astype(np.uint32)
    )
    vals = p5[exc5].astype(np.uint32)
    exc_packed = np.ascontiguousarray(
        (cg_i.astype(np.uint32) << 17) | (vals << 9) | foff,
        dtype=np.uint32,
    )
    row_counts = np.bincount(rg_i, minlength=rg).astype(np.uint32)
    row_exc_beg = np.zeros(rg + 1, dtype=np.uint32)
    np.cumsum(row_counts, out=row_exc_beg[1:])
    return bases_out, codes_out, row_exc_beg, exc_packed


def pack_csf_tma_v2_pair_rows(
    s13_scales: Sequence[np.ndarray],
    s13_row_perm: np.ndarray | None,
    s2_scales: Sequence[np.ndarray],
    s2_row_perm: np.ndarray | None,
    *,
    bits: int,
    workers: int = 16,
    row_align: int = 256,
) -> tuple[np.ndarray, int, CsfTmaV2RowLayout]:
    """Pack a layer's experts into uniform-stride csf_tma_v2 rows ``[E, row_bytes]``.

    Supports both 4-bit NVFP4 and 1-bit MXFP8 layers with zero header overhead.
    ``row_align`` must be a positive multiple of 256 bytes (pass ``65536`` for
    Elastic VMM 32-slot bands aligned to 2 MiB VMM granularity).
    """
    if row_align <= 0 or row_align % 256 != 0:
        raise ValueError(f"row_align must be a positive multiple of 256, got {row_align}")
    n_experts = len(s13_scales)
    if n_experts != len(s2_scales) or n_experts == 0:
        raise ValueError(f"Mismatched or empty scale lists: {n_experts} vs {len(s2_scales)}")
    w13_rows, w13_cols = s13_scales[0].shape
    w2_rows, w2_cols = s2_scales[0].shape
    layout = compute_csf_tma_v2_layout(
        w13_rows=w13_rows,
        w13_cols=w13_cols,
        w2_rows=w2_rows,
        w2_cols=w2_cols,
        bits=bits,
    )

    def _encode_one(i: int):
        b13, c13, beg13, exc13 = encode_csf_tma_v2_plane(s13_scales[i], s13_row_perm, bits=bits)
        b2, c2, beg2, exc2 = encode_csf_tma_v2_plane(s2_scales[i], s2_row_perm, bits=bits)
        beg2_shifted = (beg2 + np.uint32(exc13.size)).astype(np.uint32, copy=False)
        total_exc_bytes = (exc13.size + exc2.size) * 4
        return b13, c13, b2, c2, beg13, beg2_shifted, exc13, exc2, total_exc_bytes

    if workers > 1 and n_experts > 1:
        with ThreadPoolExecutor(max_workers=min(workers, n_experts)) as ex:
            encoded = list(ex.map(_encode_one, range(n_experts)))
    else:
        encoded = [_encode_one(i) for i in range(n_experts)]

    max_total_bytes = max(layout.w13.off_exc_packed + item[-1] for item in encoded)
    row_bytes = ((max_total_bytes + row_align - 1) // row_align) * row_align
    table = np.zeros((n_experts, row_bytes), dtype=np.uint8)
    o13, o2 = layout.w13, layout.w2
    for i, (b13, c13, b2, c2, beg13, beg2_shifted, exc13, exc2, _) in enumerate(encoded):
        row = table[i]
        row[o13.off_bases : o13.off_bases + b13.nbytes] = b13
        row[o13.off_codes : o13.off_codes + c13.nbytes] = c13
        row[o2.off_bases : o2.off_bases + b2.nbytes] = b2
        row[o2.off_codes : o2.off_codes + c2.nbytes] = c2
        beg13_u8 = beg13.view(np.uint8)
        beg2_u8 = beg2_shifted.view(np.uint8)
        row[o13.off_row_exc_beg : o13.off_row_exc_beg + beg13_u8.nbytes] = beg13_u8
        row[o2.off_row_exc_beg : o2.off_row_exc_beg + beg2_u8.nbytes] = beg2_u8
        cur = o13.off_exc_packed
        if exc13.nbytes:
            row[cur : cur + exc13.nbytes] = exc13.view(np.uint8)
            cur += exc13.nbytes
        if exc2.nbytes:
            row[cur : cur + exc2.nbytes] = exc2.view(np.uint8)
    return table, row_bytes, layout


# ---------------------------------------------------------------------------
# PTX primitives for TMA 1D bulk copy, in-place SMEM CSF decode, & exceptions
# ---------------------------------------------------------------------------


@dsl_user_op
def _load_u32_gmem_nc(addr, loc=None, ip=None):
    """Non-coherent global u32 load."""
    res = llvm.inline_asm(
        cutlass.Uint32.mlir_type,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.u32 $0, [$1];",
        "=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _tma_bulk_load_1d(smem_dst, gmem_src, size_bytes, mbar_ptr, cache_hint, loc=None, ip=None):
    """1D TMA bulk copy global -> CTA-local shared memory with L2 cache hint."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_dst.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gmem_src).ir_value(loc=loc, ip=ip),
            cutlass.Int32(size_bytes).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int64(cache_hint).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[$0], [$1], $2, [$3], $4;",
        "r,l,r,r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_exc_window4(exc_base, win_base, exc_end, lane, loc=None, ip=None):
    """Load 128 packed uint32 exceptions (4 per lane) in 4 parallel coalesced bursts.

    Out-of-range slots return ``0xFFFFFFFF`` so their ``k_g = 0x7FFF`` sentinel
    never matches a live K-group.
    """
    res_ty = llvm.StructType.get_literal([cutlass.Uint32.mlir_type] * 4)
    ptx = (
        "{ .reg .u32 ri0, ri1, ri2, ri3; "
        ".reg .u64 rp0, rp1, rp2, rp3; "
        ".reg .pred p0, p1, p2, p3; "
        "add.u32 ri0, $5, $7; "
        "add.u32 ri1, ri0, 32; "
        "add.u32 ri2, ri0, 64; "
        "add.u32 ri3, ri0, 96; "
        "setp.lt.u32 p0, ri0, $6; "
        "setp.lt.u32 p1, ri1, $6; "
        "setp.lt.u32 p2, ri2, $6; "
        "setp.lt.u32 p3, ri3, $6; "
        "mov.u32 $0, 0xFFFFFFFF; "
        "mov.u32 $1, 0xFFFFFFFF; "
        "mov.u32 $2, 0xFFFFFFFF; "
        "mov.u32 $3, 0xFFFFFFFF; "
        "mad.wide.u32 rp0, ri0, 4, $4; "
        "mad.wide.u32 rp1, ri1, 4, $4; "
        "mad.wide.u32 rp2, ri2, 4, $4; "
        "mad.wide.u32 rp3, ri3, 4, $4; "
        "@p0 ld.global.nc.u32 $0, [rp0]; "
        "@p1 ld.global.nc.u32 $1, [rp1]; "
        "@p2 ld.global.nc.u32 $2, [rp2]; "
        "@p3 ld.global.nc.u32 $3, [rp3]; }"
    )
    out = llvm.inline_asm(
        res_ty,
        [
            cutlass.Int64(exc_base).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(win_base).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(exc_end).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(lane).ir_value(loc=loc, ip=ip),
        ],
        ptx,
        "=r,=r,=r,=r,l,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    e0 = cutlass.Uint32(llvm.extractvalue(cutlass.Uint32.mlir_type, out, [0], loc=loc, ip=ip))
    e1 = cutlass.Uint32(llvm.extractvalue(cutlass.Uint32.mlir_type, out, [1], loc=loc, ip=ip))
    e2 = cutlass.Uint32(llvm.extractvalue(cutlass.Uint32.mlir_type, out, [2], loc=loc, ip=ip))
    e3 = cutlass.Uint32(llvm.extractvalue(cutlass.Uint32.mlir_type, out, [3], loc=loc, ip=ip))
    return e0, e1, e2, e3


@dsl_user_op
def _decode_csf_smem_inplace(
    smem_stage_dst,
    base_word,
    lane,
    code_smem_offset: cutlass.Constexpr[int],
    num_groups: cutlass.Constexpr[int],
    bits: cutlass.Constexpr[int],
    loc=None,
    ip=None,
):
    """Decode ``num_groups`` (1..8) CSF groups purely from TMA-loaded SMEM into ``sSFA`` in-place.

    Reads all ``num_groups`` compressed codes from ``smem_stage_dst + code_smem_offset``
    into registers first, syncs the warp to prevent any WAR hazard, unpacks against
    ``base_word``, and stores 512-byte ``F8_128x4`` groups via ``st.shared.v4.u32``.
    """
    if not 1 <= num_groups <= 8:
        raise ValueError(f"Unsupported CSF stage num_groups={num_groups}")
    if bits not in (1, 4):
        raise ValueError(f"Unsupported CSF bits={bits}")

    decls = [
        ".reg .u32 r_csrc, r_raw, r_sh, r_t, r_b0, r_b1, r_b2, r_b3, r_v0, r_v1, r_v2, r_v3, r_loff, r_sdst;",
    ]
    for g in range(num_groups):
        if bits == 4:
            decls.append(f".reg .u32 r_lo{g}, r_hi{g};")
        else:
            decls.append(f".reg .u32 r_lo{g};")

    # 1. Read all compressed codes out of the tail of sSFA[stage] into registers first.
    loads = []
    if bits == 4:
        loads.append("shl.b32 r_csrc, $2, 3;")
        loads.append(f"add.u32 r_csrc, r_csrc, {code_smem_offset};")
        loads.append("add.u32 r_csrc, r_csrc, $0;")
        for g in range(num_groups):
            loads.append(f"ld.shared.v2.u32 {{r_lo{g}, r_hi{g}}}, [r_csrc + {g * 256}];")
    else:
        loads.append("shl.b32 r_csrc, $2, 1;")
        loads.append(f"add.u32 r_csrc, r_csrc, {code_smem_offset};")
        loads.append("add.u32 r_csrc, r_csrc, $0;")
        for g in range(num_groups):
            loads.append(f"ld.shared.u16 r_lo{g}, [r_csrc + {g * 64}];")

    # Ensure all 32 lanes finished reading compressed codes before overwriting sSFA[stage].
    body = [
        "bar.warp.sync 0xffffffff;",
        "shl.b32 r_loff, $2, 4;",
        "add.u32 r_loff, r_loff, $0;",
        "prmt.b32 r_b0, $1, $1, 0x0000;",
        "prmt.b32 r_b1, $1, $1, 0x1111;",
        "prmt.b32 r_b2, $1, $1, 0x2222;",
        "prmt.b32 r_b3, $1, $1, 0x3333;",
    ]
    for g in range(num_groups):
        if bits == 4:
            body.append(
                f"shr.u32 r_sh, r_lo{g}, 4; "
                f"prmt.b32 r_t, r_lo{g}, r_sh, 0x5140; "
                "and.b32 r_t, r_t, 0x0F0F0F0F; "
                "add.u32 r_v0, r_b0, r_t; "
                f"shr.u32 r_raw, r_lo{g}, 16; "
                "shr.u32 r_sh, r_raw, 4; "
                "prmt.b32 r_t, r_raw, r_sh, 0x5140; "
                "and.b32 r_t, r_t, 0x0F0F0F0F; "
                "add.u32 r_v1, r_b1, r_t; "
                f"shr.u32 r_sh, r_hi{g}, 4; "
                f"prmt.b32 r_t, r_hi{g}, r_sh, 0x5140; "
                "and.b32 r_t, r_t, 0x0F0F0F0F; "
                "add.u32 r_v2, r_b2, r_t; "
                f"shr.u32 r_raw, r_hi{g}, 16; "
                "shr.u32 r_sh, r_raw, 4; "
                "prmt.b32 r_t, r_raw, r_sh, 0x5140; "
                "and.b32 r_t, r_t, 0x0F0F0F0F; "
                "add.u32 r_v3, r_b3, r_t; "
            )
        else:
            body.append(
                f"and.b32 r_raw, r_lo{g}, 0xF; "
                "mul.lo.u32 r_t, r_raw, 0x00204081; "
                "and.b32 r_t, r_t, 0x01010101; "
                "add.u32 r_v0, r_b0, r_t; "
                f"shr.u32 r_raw, r_lo{g}, 4; "
                "and.b32 r_raw, r_raw, 0xF; "
                "mul.lo.u32 r_t, r_raw, 0x00204081; "
                "and.b32 r_t, r_t, 0x01010101; "
                "add.u32 r_v1, r_b1, r_t; "
                f"shr.u32 r_raw, r_lo{g}, 8; "
                "and.b32 r_raw, r_raw, 0xF; "
                "mul.lo.u32 r_t, r_raw, 0x00204081; "
                "and.b32 r_t, r_t, 0x01010101; "
                "add.u32 r_v2, r_b2, r_t; "
                f"shr.u32 r_raw, r_lo{g}, 12; "
                "and.b32 r_raw, r_raw, 0xF; "
                "mul.lo.u32 r_t, r_raw, 0x00204081; "
                "and.b32 r_t, r_t, 0x01010101; "
                "add.u32 r_v3, r_b3, r_t; "
            )
        body.append(
            f"add.u32 r_sdst, r_loff, {g * 512}; "
            "st.shared.v4.u32 [r_sdst], {r_v0, r_v1, r_v2, r_v3}; "
        )
    # Wait for all lanes' vector stores before exception byte patches overwrite individual bytes.
    body.append("bar.warp.sync 0xffffffff;")

    ptx = "{ " + " ".join(decls) + " " + " ".join(loads) + " " + " ".join(body) + " }"
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_stage_dst.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(base_word).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(lane).ir_value(loc=loc, ip=ip),
        ],
        ptx,
        "r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _patch_exc_window4(smem_stage_dst, e0, e1, e2, e3, k_g_base, k_g_end, loc=None, ip=None):
    """Apply all exceptions in register window ``(e0, e1, e2, e3)`` matching ``[k_g_base, k_g_end)``."""
    parts = [
        "{ .reg .u32 r_kg, r_dk, r_foff, r_val, r_sbyte; "
        ".reg .pred p_ge, p_lt, p_hit;"
    ]
    for reg_op in ("$1", "$2", "$3", "$4"):
        parts.append(
            f"shr.u32 r_kg, {reg_op}, 17; "
            "setp.ge.u32 p_ge, r_kg, $5; "
            "setp.lt.u32 p_lt, r_kg, $6; "
            "and.pred p_hit, p_ge, p_lt; "
            "@p_hit sub.u32 r_dk, r_kg, $5; "
            "@p_hit shl.b32 r_dk, r_dk, 9; "
            f"@p_hit and.b32 r_foff, {reg_op}, 0x1FF; "
            "@p_hit add.u32 r_sbyte, $0, r_dk; "
            "@p_hit add.u32 r_sbyte, r_sbyte, r_foff; "
            f"@p_hit shr.u32 r_val, {reg_op}, 9; "
            "@p_hit st.shared.u8 [r_sbyte], r_val;"
        )
    parts.append("}")
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_stage_dst.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(e0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(e1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(e2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(e3).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(k_g_base).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(k_g_end).ir_value(loc=loc, ip=ip),
        ],
        " ".join(parts),
        "r,r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Sm103FusedCsfGroupedGemmKernel(Sm100BlockScaledGroupedGemmKernel):
    """Block-scaled swap-AB MoE GEMM with TMA-native inline CSF decode and optional dual-tier HBM/Grace TMA."""

    def __init__(
        self,
        *args,
        csf_off_bases: int,
        csf_off_codes: int,
        csf_off_row_exc_beg: int,
        csf_off_exc_packed: int,
        csf_bits: int = 4,
        dual_tier: bool = False,
        per_expert_norm_const: bool = False,
        **kwargs,
    ):
        if csf_bits not in (1, 4):
            raise ValueError(f"csf_bits must be 4 (NVFP4) or 1 (MXFP8), got {csf_bits}")
        self.csf_off_bases = int(csf_off_bases)
        self.csf_off_codes = int(csf_off_codes)
        self.csf_off_row_exc_beg = int(csf_off_row_exc_beg)
        self.csf_off_exc_packed = int(csf_off_exc_packed)
        self.csf_bits = int(csf_bits)
        self.csf_code_bytes_per_group = 256 if self.csf_bits == 4 else 64
        self.dual_tier = bool(dual_tier)
        self.per_expert_norm_const = bool(per_expert_norm_const)
        # Dedicate warp 3 (idle schedule_warp) to async inline CSF scale decoding.
        kwargs["use_clc_scheduler"] = False
        super().__init__(*args, **kwargs)
        if self.tile_k % self.sf_block_k != 0:
            raise ValueError(
                f"Inline CSF decode requires tile_k ({self.tile_k}) divisible by sf_block_k ({self.sf_block_k})"
            )
        self.csf_k_groups_per_tile = self.tile_k // self.sf_block_k
        self.csf_warp = self.schedule_warp

    @staticmethod
    def _pipeline_metadata_bytes(
        num_stages,
        acc_stages,
        use_clc_scheduler,
        num_tile_info_stages,
        operand_alignment=128,
        gather_input=False,
    ):
        scheduler_bytes = 32 * num_tile_info_stages + 48 if use_clc_scheduler else 0
        return (
            (
                # +2 mbarriers per stage: csf_tma_barriers (weight_warp 1D TMA -> csf_warp)
                # and csf_barriers (csf_warp -> mma_warp sSFA publication)
                (num_stages * (4 + 2 * gather_input) + acc_stages * 2) * 8
                + 4
                + scheduler_bytes
                + 127
            )
            // 128
        ) * 128 + operand_alignment

    @cute.jit
    def wrapper(
        self,
        weight_ptr: cute.Pointer,
        weight_host_ptr: Optional[cute.Pointer],
        csf_hbm_addr: cutlass.Int64,
        csf_host_addr: cutlass.Int64,
        csf_row_stride: cutlass.Int64,
        active_slot_map_ptr: Optional[cute.Pointer],
        activation_ptr: cute.Pointer,
        activation_sf_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        output_sf_ptr: Optional[cute.Pointer],
        alpha_ptr: cute.Pointer,
        norm_const_ptr: Optional[cute.Pointer],
        token_mapping_ptr: cute.Pointer,
        expert_idx_ptr: cute.Pointer,
        mn_limit_ptr: cute.Pointer,
        num_tiles_ptr: cute.Pointer,
        token_final_scales_ptr: Optional[cute.Pointer],
        per_token_scale_ptr: Optional[cute.Pointer],
        clamped_relu2_limit_ptr: Optional[cute.Pointer],
        num_channels: cutlass.Constexpr,
        num_routes: cutlass.Int64,
        reduction_size: cutlass.Constexpr,
        num_hbm_experts: cutlass.Constexpr,
        num_host_experts: cutlass.Constexpr,
        num_experts: cutlass.Constexpr,
        num_tokens: cutlass.Int64,
        stream: cuda.CUstream,
    ):
        num_channels = cute.assume(num_channels, divby=128)
        reduction_size = cute.assume(reduction_size, divby=self.sf_block_k)
        out_channels = cute.assume(
            num_channels // (2 if self.epilogue.gated else 1), divby=16
        )
        source_rows = num_tokens if self.gather_input else num_routes
        per_token_scale_rows = (
            num_routes if self.per_token_scale_is_routed else num_tokens
        )
        output_rows = num_routes
        if cutlass.const_expr(self.use_fused_finalize):
            output_rows = num_tokens
        weights = cute.make_tensor(
            weight_ptr,
            cute.make_layout(
                (num_channels, reduction_size, num_hbm_experts),
                stride=(reduction_size, 1, num_channels * reduction_size),
            ),
        )
        weights_host = None
        active_slot_map = None
        alpha_experts = num_hbm_experts
        if cutlass.const_expr(self.dual_tier):
            weights_host = cute.make_tensor(
                weight_host_ptr,
                cute.make_layout(
                    (num_channels, reduction_size, num_host_experts),
                    stride=(reduction_size, 1, num_channels * reduction_size),
                ),
            )
            active_slot_map = cute.make_tensor(
                active_slot_map_ptr, cute.make_layout((num_experts,))
            )
            alpha_experts = num_experts
        activations = cute.make_tensor(
            activation_ptr,
            cute.make_layout((source_rows, reduction_size), stride=(reduction_size, 1)),
        )
        activation_sf_size = (
            source_rows * reduction_size // self.sf_vec_size
            if self.gather_input
            else cute.ceil_div(source_rows, self.route_tile)
            * self.sfb_row_blocks
            * 128
            * cute.ceil_div(reduction_size, self.sf_block_k)
            * 4
        )
        activations_sf = cute.make_tensor(
            activation_sf_ptr, cute.make_layout((activation_sf_size,))
        )
        output = cute.make_tensor(
            output_ptr,
            cute.make_layout((output_rows, out_channels), stride=(out_channels, 1)),
        )
        output_sf = None
        if cutlass.const_expr(output_sf_ptr is not None):
            sf_layout = blockscaled_utils.tile_atom_to_shape_SF(
                (
                    cute.ceil_div(num_routes, self.route_tile)
                    * self.sfb_row_blocks
                    * 128,
                    out_channels,
                    1,
                ),
                self.sf_vec_size,
            )
            output_sf = cute.make_tensor(output_sf_ptr, sf_layout)[(None, None, 0)]
        alpha = cute.make_tensor(alpha_ptr, cute.make_layout((alpha_experts,)))
        norm_const = None
        if cutlass.const_expr(norm_const_ptr is not None):
            norm_const_len = alpha_experts if cutlass.const_expr(self.per_expert_norm_const) else 1
            norm_const = cute.make_tensor(norm_const_ptr, cute.make_layout((norm_const_len,)))
        token_mapping = cute.make_tensor(
            token_mapping_ptr, cute.make_layout((num_routes,))
        )
        expert_idx = cute.make_tensor(
            expert_idx_ptr, cute.make_layout((num_routes // self.route_tile,))
        )
        mn_limit = cute.make_tensor(mn_limit_ptr, expert_idx.layout)
        num_tiles = cute.make_tensor(num_tiles_ptr, cute.make_layout((1,)))
        token_final_scales = None
        if cutlass.const_expr(token_final_scales_ptr is not None):
            token_final_scales = cute.make_tensor(
                token_final_scales_ptr,
                cute.make_layout((num_tokens, self.top_k), stride=(self.top_k, 1)),
            )
        per_token_scale = None
        if cutlass.const_expr(per_token_scale_ptr is not None):
            per_token_scale = cute.make_tensor(
                per_token_scale_ptr, cute.make_layout((per_token_scale_rows,))
            )
        clamped_relu2_limit = None
        if cutlass.const_expr(clamped_relu2_limit_ptr is not None):
            clamped_relu2_limit = cute.make_tensor(
                clamped_relu2_limit_ptr, cute.make_layout((1,))
            )
        self(
            weights,
            weights_host,
            csf_hbm_addr,
            csf_host_addr,
            csf_row_stride,
            active_slot_map,
            activations,
            activations_sf,
            output,
            output_sf,
            alpha,
            norm_const,
            token_mapping,
            expert_idx,
            mn_limit,
            num_tiles,
            token_final_scales,
            per_token_scale,
            clamped_relu2_limit,
            stream,
        )

    @cute.jit
    def __call__(
        self,
        weights,
        weights_host,
        csf_hbm_addr: cutlass.Int64,
        csf_host_addr: cutlass.Int64,
        csf_row_stride: cutlass.Int64,
        active_slot_map,
        activations,
        activations_sf,
        output,
        output_sf,
        alpha,
        norm_const,
        token_mapping,
        expert_idx,
        mn_limit,
        num_tiles,
        token_final_scales,
        per_token_scale,
        clamped_relu2_limit,
        stream: cuda.CUstream,
    ):
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.weight_dtype,
            self.activation_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            (self.mma_m, self.allocated_n),
        )
        cluster_layout = cute.tiled_divide(
            cute.make_layout((self.cta_group_size, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        self._configure_pipeline_storage(tiled_mma)
        acc_layout = tiled_mma.make_fragment_C(
            tiled_mma.partition_shape_C((self.mma_m, self.allocated_n))
        ).layout

        tma_output = None
        if cutlass.const_expr(self.epilogue.bulk_tokens > 0):
            output_smem_layout = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout((self.epilogue.bulk_tokens, 64), stride=(64, 1)),
            )
            tma_output, _ = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                output,
                output_smem_layout,
                (self.epilogue.bulk_tokens, 64),
            )

        tma_atom_a, tma_weights = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            weights,
            cute.slice_(self.a_layout, (None, None, None, 0)),
            self.physical_tiler,
            tiled_mma,
            cluster_layout.shape,
            internal_type=self.a_storage_dtype if self.unpack_weights else None,
        )
        tma_atom_a_host = None
        tma_weights_host = None
        if cutlass.const_expr(self.dual_tier):
            tma_atom_a_host, tma_weights_host = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
                weights_host,
                cute.slice_(self.a_layout, (None, None, None, 0)),
                self.physical_tiler,
                tiled_mma,
                cluster_layout.shape,
                internal_type=self.a_storage_dtype if self.unpack_weights else None,
            )

        b_copy_layout = cute.composition(
            self.b_layout,
            cute.make_layout(
                (self.b_copy_rows, self.tile_k, self.num_stages),
                stride=(1, self.b_rows, self.b_rows * self.tile_k),
            ),
        )
        tma_atom_sfb = None
        if cutlass.const_expr(self.gather_input):
            tma_activations = cute.make_tensor(
                activations.iterator,
                cute.make_layout(
                    (cutlass.Int32(activations.shape[0]), cutlass.Int32(activations.shape[1])),
                    stride=activations.stride,
                ),
            )
            gather_layout = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout((1, self.gather_k), stride=(self.gather_k, 1)),
            )
            tma_atom_b, _ = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                tma_activations,
                gather_layout,
                (1, self.gather_k),
            )
        else:
            tma_atom_b, tma_activations = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
                activations,
                cute.slice_(b_copy_layout, (None, None, 0)),
                (self.b_copy_rows, self.tile_k),
            )
            sf_k_blocks = cute.ceil_div(weights.shape[1], self.sf_block_k)
            sf_row_blocks = cute.ceil_div(activations.shape[0], self.route_tile) * self.sfb_row_blocks
            sf_source = cute.make_tensor(
                cute.recast_ptr(activations_sf.iterator, dtype=cutlass.Int16),
                cute.make_layout(
                    (256, cutlass.Int32(sf_k_blocks), cutlass.Int32(sf_row_blocks)),
                    stride=(1, 256, sf_k_blocks * 256),
                ),
            )
            sf_tile = (256, self.tile_k // self.sf_block_k, 1)
            sf_destination = cute.make_layout(sf_tile, stride=(1, 256, self.tile_k // self.sf_block_k * 256))
            tma_atom_sfb, _ = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                sf_source,
                sf_destination,
                sf_tile,
            )

        self.overlap_acc = (
            self.can_overlap_accumulators and self.channel_tiles == 1 and self.epilogue.bulk_tokens > 0
        ) or self.overlap_activation_accumulators
        sf_footprint = self.sf_cols * self.channel_tiles + self.sfb_cols
        self.protected_acc_cols = ((sf_footprint + 31) // 32) * 32 if self.overlap_activation_accumulators else 64
        self.acc_window_stride = self.acc_cols - self.protected_acc_cols
        self.acc_reserved_cols = (
            self.acc_cols + self.acc_window_stride if self.overlap_acc else self.acc_stages * self.acc_cols
        )
        self.epilogue.overlap_acc = self.overlap_acc
        self.epilogue.overlap_activation_steps = self.protected_acc_cols // 32

        @cute.struct
        class SharedStorage:
            operand_barriers: cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            csf_tma_barriers: cute.struct.MemRange[cutlass.Int64, self.num_stages]
            csf_barriers: cute.struct.MemRange[cutlass.Int64, self.num_stages]
            gather_barriers: cute.struct.MemRange[cutlass.Int64, self.num_stages if self.gather_input else 0]
            gather_local_barriers: cute.struct.MemRange[cutlass.Int64, self.num_stages if self.gather_input else 0]
            acc_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.acc_stages]
            tmem_holding: cutlass.Int32
            epilogue_scratch: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self.epilogue_scratch_floats], 128
            ]
            tmem_dealloc_mbar: cutlass.Int64
            a: cute.struct.Align[
                cute.struct.MemRange[self.a_storage_dtype, cute.cosize(self.a_layout.outer)],
                self.operand_alignment,
            ]
            b: cute.struct.Align[
                cute.struct.MemRange[self.activation_dtype, cute.cosize(self.b_layout.outer)],
                self.operand_alignment,
            ]
            sfa: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_layout)],
                128,
            ]
            sfb: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_layout)],
                128,
            ]

        self.storage_type = SharedStorage
        if cutlass.const_expr(SharedStorage.size_in_bytes() > utils.get_smem_capacity_in_bytes("sm_100")):
            raise ValueError("SharedStorage exceeds SM100 shared memory capacity")
        work_clusters = cute.ceil_div(weights.shape[0], self.mma_m * self.channel_tiles) * expert_idx.shape[0]
        launch_grid = (
            cutlass.max(1, cutlass.min(self.max_active_clusters // self.cta_group_size, work_clusters))
            * self.cta_group_size,
            1,
            1,
        )
        self.kernel(
            tiled_mma,
            cluster_layout,
            self.a_layout,
            self.b_layout,
            b_copy_layout,
            self.sfa_layout,
            self.sfb_layout,
            acc_layout,
            tma_atom_a,
            tma_weights,
            tma_atom_a_host,
            tma_weights_host,
            csf_hbm_addr,
            csf_host_addr,
            csf_row_stride,
            active_slot_map,
            tma_atom_b,
            tma_activations,
            tma_atom_sfb,
            activations_sf if self.gather_input else None,
            output,
            output_sf,
            tma_output,
            alpha,
            norm_const,
            token_mapping,
            expert_idx,
            mn_limit,
            num_tiles,
            token_final_scales,
            per_token_scale,
            clamped_relu2_limit,
        ).launch(
            grid=launch_grid,
            cluster=(self.cta_group_size, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def load_weight_and_csf_tma_stage(
        self,
        operand_pipe,
        producer,
        tma_atom_a,
        tAgA,
        tma_atom_a_host,
        tAgA_host,
        tAsA,
        sSFA,
        csf_tma_bar,
        codes_base: cutlass.Int64,
        csf_col_groups: cutlass.Constexpr[int],
        m_base,
        cta_rank,
        k_tile,
        is_cold,
        tma_expert,
        weight_cache_hint,
        stage_groups: cutlass.Constexpr[int],
    ):
        """Non-blocking TMA producer: issues weight TMA + 1D CSF codes TMA into tail of sSFA[stage]."""
        operand_pipe.producer_acquire(
            producer,
            expected_tx=self.cta_group_size
            * (
                (128 * self.tile_k * self.weight_dtype.width // 8) * self.channel_tiles
                + (
                    0
                    if self.gather_input
                    else self.b_copy_rows * self.tile_k * self.activation_dtype.width // 8
                )
                + (0 if self.gather_input else self.sfb_stage_bytes)
            ),
        )
        stage_code_bytes = stage_groups * self.csf_code_bytes_per_group
        code_smem_offset = self.sf_stage_bytes - stage_code_bytes
        k_g_base = k_tile * self.csf_k_groups_per_tile
        csf_hint = cutlass.Int64(0x12F0000000000000) if is_cold else weight_cache_hint

        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                csf_tma_bar,
                self.channel_tiles * stage_code_bytes,
            )
            for ct in cutlass.range_constexpr(self.channel_tiles):
                rg = (m_base + ct) * self.cta_group_size + cta_rank
                src_addr = codes_base + cutlass.Int64(rg * csf_col_groups + k_g_base) * self.csf_code_bytes_per_group
                dst_sfa = (
                    sSFA.iterator
                    + (producer.index * self.channel_tiles + ct) * self.sf_stage_bytes
                    + code_smem_offset
                )
                _tma_bulk_load_1d(dst_sfa, src_addr, stage_code_bytes, csf_tma_bar, csf_hint)

        for channel_tile in cutlass.range_constexpr(self.channel_tiles):
            m_idx = m_base + channel_tile
            dst_s = tAsA[(None, producer.index * self.channel_tiles + channel_tile)]
            bar = operand_pipe.producer_get_barrier(producer)
            if cutlass.const_expr(self.dual_tier):
                if is_cold:
                    cute.copy(
                        tma_atom_a_host,
                        tAgA_host[(None, m_idx, k_tile, tma_expert)],
                        dst_s,
                        tma_bar_ptr=bar,
                        cache_policy=cutlass.Int64(0x12F0000000000000),
                    )
                else:
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, m_idx, k_tile, tma_expert)],
                        dst_s,
                        tma_bar_ptr=bar,
                        cache_policy=weight_cache_hint,
                    )
            else:
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, m_idx, k_tile, tma_expert)],
                    dst_s,
                    tma_bar_ptr=bar,
                    cache_policy=weight_cache_hint,
                )

    @cute.jit
    def _apply_exc_stream(
        self,
        smem_stage_dst,
        exc_base: cutlass.Int64,
        win_base: cutlass.Uint32,
        exc_end: cutlass.Uint32,
        e0: cutlass.Uint32,
        e1: cutlass.Uint32,
        e2: cutlass.Uint32,
        e3: cutlass.Uint32,
        k_g_base: cutlass.Uint32,
        k_g_end: cutlass.Uint32,
        lane: cutlass.Uint32,
    ):
        """Patch all exceptions in ``[k_g_base, k_g_end)`` and refill 128-exc register window only if needed."""
        _patch_exc_window4(smem_stage_dst, e0, e1, e2, e3, k_g_base, k_g_end)
        last_kg = cute.arch.shuffle_sync(e3 >> cutlass.Uint32(17), 31)
        while (last_kg < k_g_end) & (win_base + cutlass.Uint32(128) < exc_end):
            win_base = win_base + cutlass.Uint32(128)
            e0, e1, e2, e3 = _load_exc_window4(exc_base, win_base, exc_end, lane)
            _patch_exc_window4(smem_stage_dst, e0, e1, e2, e3, k_g_base, k_g_end)
            last_kg = cute.arch.shuffle_sync(e3 >> cutlass.Uint32(17), 31)
        return win_base, e0, e1, e2, e3

    @cute.kernel
    def kernel(
        self,
        tiled_mma,
        cluster_layout,
        a_layout,
        b_layout,
        b_copy_layout,
        sfa_layout,
        sfb_layout,
        acc_layout,
        tma_atom_a,
        weights,
        tma_atom_a_host,
        weights_host,
        csf_hbm_addr: cutlass.Int64,
        csf_host_addr: cutlass.Int64,
        csf_row_stride: cutlass.Int64,
        active_slot_map,
        tma_atom_b,
        tma_activations,
        tma_atom_sfb,
        gather_activations_sf,
        output,
        output_sf,
        tma_output,
        alpha,
        norm_const,
        token_mapping,
        expert_idx,
        mn_limit,
        num_tiles,
        token_final_scales,
        per_token_scale,
        clamped_relu2_limit,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = cutlass.Uint32(tidx & 31)
        block, block_y, block_z = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        cta_rank = (
            cutlass.Int32(0)
            if cutlass.const_expr(self.cta_group_size == 1)
            else cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        )
        publishes_ancestors = (block == 0) and (block_y == 0) and (block_z == 0)
        block = block // self.cta_group_size
        grid = grid // self.cta_group_size
        storage = utils.SmemAllocator().allocate(self.storage_type)
        operand_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operand_barriers.data_ptr(),
            defer_sync=True,
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            cta_layout_vmnk=cluster_layout,
            tx_count=0,
        )
        acc_pipe = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_barriers.data_ptr(),
            defer_sync=True,
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128 * self.cta_group_size),
            cta_layout_vmnk=cluster_layout,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=3, num_threads=self.threads_per_cta),
            allocator_warp_id=0,
            is_two_cta=self.cta_group_size == 2,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr
            if self.cta_group_size == 2
            else None,
        )
        if tidx == 0:
            for stage in cutlass.range_constexpr(self.num_stages):
                cute.arch.mbarrier_init(storage.csf_tma_barriers.data_ptr() + stage, 1)
                cute.arch.mbarrier_init(storage.csf_barriers.data_ptr() + stage, self.cta_group_size)
                if cutlass.const_expr(self.gather_input):
                    cute.arch.mbarrier_init(storage.gather_barriers.data_ptr() + stage, self.cta_group_size)
                    cute.arch.mbarrier_init(
                        storage.gather_local_barriers.data_ptr() + stage,
                        1 + min(self.route_tile, 128),
                    )
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.cta_group_size == 2):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
        sA = storage.a.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.b.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        sB_copy = storage.b.get_tensor(b_copy_layout.outer, swizzle=b_copy_layout.inner)
        sSFA = storage.sfa.get_tensor(sfa_layout)
        sSFB = storage.sfb.get_tensor(sfb_layout)
        total_m_tiles = cute.ceil_div(weights.shape[0], self.mma_m * self.channel_tiles)
        k_tiles = cute.ceil_div(weights.shape[1], self.tile_k)
        full_k_tiles = weights.shape[1] // self.tile_k
        tail_k = weights.shape[1] % self.tile_k
        csf_col_groups = weights.shape[1] // self.sf_block_k
        if cutlass.const_expr(self.enable_pdl):
            waits_for_payload = cutlass.Boolean(True)
            if cutlass.const_expr(self.prefetch_weights_before_wait):
                waits_for_payload = (warp == self.activation_warp) | (warp >= 4)
            if waits_for_payload:
                griddepcontrol_wait()
        if cutlass.const_expr(self.enable_pdl and self.pdl_signal_at == "startup"):
            if warp == self.activation_warp:
                if cutlass.const_expr(
                    self.publish_routing_before_signal or (self.scatter_output and not self.use_fused_finalize)
                ):
                    if publishes_ancestors:
                        release_gpu()
                griddepcontrol_launch_dependents()
        num_routed_tiles = num_tiles[0]
        total_tiles = num_routed_tiles * total_m_tiles

        if warp < 4:
            if cutlass.const_expr(self.gather_input):
                cute.arch.setmaxregister_decrease(128)
            if warp == self.csf_warp:
                # Dedicated TMA-fed inline-CSF producer warp: zero global loads for codes,
                # 128-exception coalesced register window loaded once per tile.
                csf_consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_stages)
                tile = cutlass.Int32(block)
                while tile < total_tiles:
                    route_idx = tile // total_m_tiles
                    expert = expert_idx[route_idx]
                    csf_row_ptr = csf_hbm_addr + cutlass.Int64(expert) * csf_row_stride
                    if cutlass.const_expr(self.dual_tier):
                        slot = active_slot_map[expert]
                        csf_row_ptr = (
                            (csf_host_addr + cutlass.Int64(expert) * csf_row_stride)
                            if (slot < 0)
                            else (csf_hbm_addr + cutlass.Int64(slot) * csf_row_stride)
                        )
                    bases_base = csf_row_ptr + cutlass.Int64(self.csf_off_bases)
                    row_exc_beg_base = csf_row_ptr + cutlass.Int64(self.csf_off_row_exc_beg)
                    exc_packed_base = csf_row_ptr + cutlass.Int64(self.csf_off_exc_packed)

                    m_base = (tile % total_m_tiles) * self.channel_tiles
                    rg0 = m_base * self.cta_group_size + cta_rank
                    base_word0 = _load_u32_gmem_nc(bases_base + cutlass.Int64(rg0) * 128 + cutlass.Int64(lane) * 4)
                    win_base0 = _load_u32_gmem_nc(row_exc_beg_base + cutlass.Int64(rg0) * 4)
                    exc_end0 = _load_u32_gmem_nc(row_exc_beg_base + cutlass.Int64(rg0 + 1) * 4)
                    e0_0, e0_1, e0_2, e0_3 = _load_exc_window4(exc_packed_base, win_base0, exc_end0, lane)

                    base_word1 = base_word0
                    win_base1 = win_base0
                    exc_end1 = exc_end0
                    e1_0 = e0_0
                    e1_1 = e0_1
                    e1_2 = e0_2
                    e1_3 = e0_3
                    if cutlass.const_expr(self.channel_tiles == 2):
                        rg1 = (m_base + 1) * self.cta_group_size + cta_rank
                        base_word1 = _load_u32_gmem_nc(bases_base + cutlass.Int64(rg1) * 128 + cutlass.Int64(lane) * 4)
                        win_base1 = _load_u32_gmem_nc(row_exc_beg_base + cutlass.Int64(rg1) * 4)
                        exc_end1 = _load_u32_gmem_nc(row_exc_beg_base + cutlass.Int64(rg1 + 1) * 4)
                        e1_0, e1_1, e1_2, e1_3 = _load_exc_window4(exc_packed_base, win_base1, exc_end1, lane)

                    for section in cutlass.range_constexpr(1 + (tail_k != 0)):
                        first_stage = 0 if section == 0 else full_k_tiles
                        last_stage = full_k_tiles if section == 0 else k_tiles
                        stage_groups = self.csf_k_groups_per_tile if section == 0 else (tail_k // self.sf_block_k)
                        code_smem_offset = self.sf_stage_bytes - stage_groups * self.csf_code_bytes_per_group
                        for k_tile in cutlass.range(first_stage, last_stage, unroll_full=(section == 1)):
                            cute.arch.mbarrier_wait(
                                storage.csf_tma_barriers.data_ptr() + csf_consumer.index,
                                csf_consumer.phase,
                            )
                            k_g_base = cutlass.Uint32(k_tile * self.csf_k_groups_per_tile)
                            k_g_end = k_g_base + cutlass.Uint32(stage_groups)
                            dst0 = sSFA.iterator + (csf_consumer.index * self.channel_tiles) * self.sf_stage_bytes
                            _decode_csf_smem_inplace(
                                dst0,
                                base_word0,
                                lane,
                                code_smem_offset,
                                stage_groups,
                                self.csf_bits,
                            )
                            win_base0, e0_0, e0_1, e0_2, e0_3 = self._apply_exc_stream(
                                dst0,
                                exc_packed_base,
                                win_base0,
                                exc_end0,
                                e0_0,
                                e0_1,
                                e0_2,
                                e0_3,
                                k_g_base,
                                k_g_end,
                                lane,
                            )
                            if cutlass.const_expr(self.channel_tiles == 2):
                                dst1 = (
                                    sSFA.iterator
                                    + (csf_consumer.index * self.channel_tiles + 1) * self.sf_stage_bytes
                                )
                                _decode_csf_smem_inplace(
                                    dst1,
                                    base_word1,
                                    lane,
                                    code_smem_offset,
                                    stage_groups,
                                    self.csf_bits,
                                )
                                win_base1, e1_0, e1_1, e1_2, e1_3 = self._apply_exc_stream(
                                    dst1,
                                    exc_packed_base,
                                    win_base1,
                                    exc_end1,
                                    e1_0,
                                    e1_1,
                                    e1_2,
                                    e1_3,
                                    k_g_base,
                                    k_g_end,
                                    lane,
                                )
                            cute.arch.sync_warp()
                            cute.arch.fence_view_async_shared()
                            with cute.arch.elect_one():
                                _gather_mbarrier_arrive(
                                    storage.csf_barriers.data_ptr() + csf_consumer.index,
                                    self.cta_group_size,
                                )
                            csf_consumer.advance()
                    tile = tile + grid
            elif warp == self.weight_warp:
                gA = cute.local_tile(weights, (self.mma_m, self.tile_k), (None, None, None))
                tCgA = tiled_mma.get_slice(cta_rank).partition_A(gA)
                tAsA, tAgA = cpasync.tma_partition(
                    tma_atom_a,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(tCgA, 0, 3),
                )
                tAgA_host = None
                if cutlass.const_expr(self.dual_tier):
                    gA_host = cute.local_tile(weights_host, (self.mma_m, self.tile_k), (None, None, None))
                    tCgA_host = tiled_mma.get_slice(cta_rank).partition_A(gA_host)
                    _, tAgA_host = cpasync.tma_partition(
                        tma_atom_a_host,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sA, 0, 3),
                        cute.group_modes(tCgA_host, 0, 3),
                    )
                producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
                tile = cutlass.Int32(block)
                while tile < total_tiles:
                    route_idx = tile // total_m_tiles
                    expert = expert_idx[route_idx]
                    weight_hint = self.weight_cache_hint(route_idx, expert, expert_idx, num_routed_tiles)
                    m_base = (tile % total_m_tiles) * self.channel_tiles
                    is_cold = cutlass.Boolean(False)
                    tma_expert = expert
                    csf_row_ptr = csf_hbm_addr + cutlass.Int64(expert) * csf_row_stride
                    if cutlass.const_expr(self.dual_tier):
                        slot = active_slot_map[expert]
                        is_cold = slot < 0
                        tma_expert = expert if is_cold else slot
                        csf_row_ptr = (
                            (csf_host_addr + cutlass.Int64(expert) * csf_row_stride)
                            if is_cold
                            else (csf_hbm_addr + cutlass.Int64(slot) * csf_row_stride)
                        )
                    codes_base = csf_row_ptr + cutlass.Int64(self.csf_off_codes)
                    for section in cutlass.range_constexpr(1 + (tail_k != 0)):
                        first_stage = 0 if section == 0 else full_k_tiles
                        last_stage = full_k_tiles if section == 0 else k_tiles
                        stage_groups = self.csf_k_groups_per_tile if section == 0 else (tail_k // self.sf_block_k)
                        for k_tile in cutlass.range(first_stage, last_stage, unroll_full=(section == 1)):
                            self.load_weight_and_csf_tma_stage(
                                operand_pipe,
                                producer,
                                tma_atom_a,
                                tAgA,
                                tma_atom_a_host,
                                tAgA_host,
                                tAsA,
                                sSFA,
                                storage.csf_tma_barriers.data_ptr() + producer.index,
                                codes_base,
                                csf_col_groups,
                                m_base,
                                cta_rank,
                                k_tile,
                                is_cold,
                                tma_expert,
                                weight_hint,
                                stage_groups,
                            )
                            producer.advance()
                    tile = tile + grid
                if cutlass.const_expr(self.enable_pdl and self.prefetch_weights_before_wait):
                    griddepcontrol_wait()
                if cutlass.const_expr(self.enable_pdl and self.pdl_signal_at == "producer_exit"):
                    if cutlass.const_expr(self.scatter_output and not self.use_fused_finalize):
                        if publishes_ancestors:
                            release_gpu()
                    griddepcontrol_launch_dependents()
                operand_pipe.producer_tail(producer.clone())
            elif warp == self.activation_warp:
                if cutlass.const_expr(not self.gather_input):
                    producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
                    tile = cutlass.Int32(block)
                    while tile < total_tiles:
                        route_idx = tile // total_m_tiles
                        route_start = route_idx * self.route_tile
                        valid = cutlass.min(self.route_tile, mn_limit[route_idx] - route_start)
                        gB = cute.local_tile(
                            cute.domain_offset(
                                (route_start + cta_rank * (((valid + 15) & -16) // self.cta_group_size), 0),
                                tma_activations,
                            ),
                            (self.b_copy_rows, self.tile_k),
                            (0, None),
                        )
                        tBsB, tBgB = cpasync.tma_partition(
                            tma_atom_b,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sB_copy, 0, 2),
                            cute.group_modes(gB, 0, 2),
                        )
                        for k_tile in cutlass.range(k_tiles):
                            operand_pipe.sync_object_empty.wait(producer.index, producer.phase)
                            cute.copy(
                                tma_atom_b,
                                tBgB[(None, k_tile)],
                                tBsB[(None, producer.index)],
                                tma_bar_ptr=operand_pipe.producer_get_barrier(producer),
                                cache_policy=cutlass.Int64(self.activation_cache_policy),
                            )
                            for row_block in cutlass.range_constexpr(self.sfb_row_blocks):
                                with cute.arch.elect_one():
                                    _blockscaled_tma_sfb(
                                        tma_atom_sfb,
                                        sSFB.iterator
                                        + producer.index * self.sfb_stage_bytes
                                        + row_block * self.sf_stage_bytes,
                                        operand_pipe.producer_get_barrier(producer),
                                        k_tile * (self.tile_k // self.sf_block_k),
                                        route_idx * self.sfb_row_blocks + row_block,
                                        self.cta_group_size,
                                        self.activation_cache_policy,
                                    )
                            producer.advance()
                        tile = tile + grid
                else:
                    gather_consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_stages)
                    tile = cutlass.Int32(block)
                    while tile < total_tiles:
                        for _k_tile in cutlass.range(k_tiles):
                            cute.arch.mbarrier_wait(
                                storage.gather_local_barriers.data_ptr() + gather_consumer.index,
                                gather_consumer.phase,
                            )
                            cute.arch.fence_view_async_shared()
                            with cute.arch.elect_one():
                                _gather_mbarrier_arrive(
                                    storage.gather_barriers.data_ptr() + gather_consumer.index,
                                    self.cta_group_size,
                                )
                            gather_consumer.advance()
                        tile = tile + grid
            elif (warp == self.mma_warp) & (cta_rank == 0):
                tSFA = cute.make_tensor(
                    cute.recast_ptr(tmem_ptr + self.acc_reserved_cols, dtype=self.sf_dtype),
                    blockscaled_utils.make_tmem_layout_sfa(
                        tiled_mma,
                        self.physical_tiler,
                        self.sf_vec_size,
                        cute.slice_(sfa_layout, (None, None, None, 0)),
                    ),
                )
                tSFA1 = None
                if cutlass.const_expr(self.channel_tiles == 2):
                    tSFA1 = cute.make_tensor(
                        cute.recast_ptr(tmem_ptr + self.acc_reserved_cols + self.sf_cols, dtype=self.sf_dtype),
                        tSFA.layout,
                    )
                tSFB = cute.make_tensor(
                    cute.recast_ptr(
                        tmem_ptr + self.acc_reserved_cols + self.sf_cols * self.channel_tiles,
                        dtype=self.sf_dtype,
                    ),
                    blockscaled_utils.make_tmem_layout_sfb(
                        tiled_mma,
                        self.physical_tiler,
                        self.sf_vec_size,
                        cute.slice_(sfb_layout, (None, None, None, 0)),
                    ),
                )
                copy_a, source_a, target_a = self._s2t_partition(sSFA, tSFA)
                copy_a1 = source_a1 = target_a1 = None
                if cutlass.const_expr(self.channel_tiles == 2):
                    copy_a1, source_a1, target_a1 = self._s2t_partition(sSFA, tSFA1)
                copy_b, source_b, target_b = self._s2t_partition(sSFB, tSFB)
                if cutlass.const_expr(self.native_mma_k == 96):
                    sfa_iter = cute.make_layout(
                        ((((32, 4), 1), (self.sf_vec_size, 1)), 1, self.sf_cols)
                    )
                    sfb_iter = cute.make_layout(
                        ((((32, 4), self.sfb_row_blocks), (self.sf_vec_size, 1)), 1, self.sf_cols)
                    )
                    sfa_mma_layout = blockscaled_utils.make_tmem_layout_sfa(
                        tiled_mma, self.physical_tiler, self.sf_vec_size, sfa_iter
                    )
                    sfb_mma_layout = blockscaled_utils.make_tmem_layout_sfb(
                        tiled_mma, self.physical_tiler, self.sf_vec_size, sfb_iter
                    )
                    tSFA = cute.make_tensor(tSFA.iterator, sfa_mma_layout)
                    tSFB = cute.make_tensor(tSFB.iterator, sfb_mma_layout)
                    if cutlass.const_expr(self.channel_tiles == 2):
                        tSFA1 = cute.make_tensor(tSFA1.iterator, sfa_mma_layout)
                    fragment_a = sA
                    fragment_b = sB
                else:
                    fragment_a = tiled_mma.make_fragment_A(sA)
                    fragment_b = tiled_mma.make_fragment_B(sB)
                consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_stages)
                producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stages)
                tile = cutlass.Int32(block)
                while tile < total_tiles:
                    route_idx = tile // total_m_tiles
                    route_start = route_idx * self.route_tile
                    valid = cutlass.min(self.route_tile, mn_limit[route_idx] - route_start)
                    tile_target_b = target_b
                    tile_sfb = tSFB
                    if cutlass.const_expr(self.native_mma_k == 96 and self.sfb_row_blocks > 1):
                        wide_sf = cutlass.Int32(valid > 128)
                        sf_words = self.sf_cols // 4
                        sf_word_stride = target_b.stride[1]
                        sf_k_stride = sf_word_stride * (1 + wide_sf)
                        sf_n_stride = sf_word_stride * (sf_words - (sf_words - 1) * wide_sf)
                        tile_target_b = cute.make_tensor(
                            target_b.iterator,
                            cute.make_layout(
                                target_b.shape,
                                stride=(target_b.stride[0], sf_n_stride, 0, sf_k_stride),
                            ),
                        )
                        tile_sfb = cute.make_tensor(
                            tSFB.iterator,
                            cute.make_layout(tSFB.shape, stride=(tSFB.stride[0], 0, (1, sf_k_stride))),
                        )
                    mma_accumulator = cute.make_tensor(
                        tmem_ptr
                        + cute.assume(
                            (producer.phase ^ 1) * self.acc_window_stride
                            if self.overlap_acc
                            else producer.index * self.acc_cols,
                            divby=32,
                        ),
                        acc_layout,
                    )
                    acc_pipe.producer_acquire(producer)
                    for section in cutlass.range_constexpr(1 + (tail_k != 0)):
                        first_stage = 0 if section == 0 else full_k_tiles
                        last_stage = full_k_tiles if section == 0 else k_tiles
                        stage_k = self.tile_k if section == 0 else tail_k
                        for k_tile in cutlass.range(first_stage, last_stage, unroll_full=(section == 1)):
                            operand_pipe.consumer_wait(consumer)
                            _gather_mbarrier_wait(
                                storage.csf_barriers.data_ptr() + consumer.index,
                                consumer.phase,
                                self.cta_group_size,
                            )
                            sf_stage = (None, None, None, None, consumer.index)
                            sf_stage_a = (None, None, None, None, consumer.index * self.channel_tiles)
                            self._copy_sf(copy_a, source_a[sf_stage_a], target_a, stage_k)
                            if cutlass.const_expr(self.channel_tiles == 2):
                                sf_stage_a1 = (None, None, None, None, consumer.index * self.channel_tiles + 1)
                                self._copy_sf(copy_a1, source_a1[sf_stage_a1], target_a1, stage_k)
                            if cutlass.const_expr(self.gather_input):
                                _gather_mbarrier_wait(
                                    storage.gather_barriers.data_ptr() + consumer.index,
                                    consumer.phase,
                                    self.cta_group_size,
                                )
                            self._copy_sf(copy_b, source_b[sf_stage], tile_target_b, stage_k)
                            for channel_tile in cutlass.range_constexpr(self.channel_tiles):
                                tile_accumulator = mma_accumulator
                                tile_sfa = tSFA
                                if cutlass.const_expr(channel_tile > 0):
                                    tile_accumulator = cute.make_tensor(
                                        mma_accumulator.iterator
                                        + cute.assume(channel_tile * self.allocated_n, divby=32),
                                        acc_layout,
                                    )
                                    tile_sfa = tSFA1
                                _blockscaled_dynamic_mma(
                                    tile_accumulator,
                                    fragment_a[(None, None, None, consumer.index * self.channel_tiles + channel_tile)],
                                    fragment_b[(None, None, None, consumer.index)],
                                    tile_sfa,
                                    tile_sfb,
                                    valid,
                                    k_tile,
                                    self.instruction,
                                    self.descriptor,
                                    tiled_mma,
                                    stage_k,
                                    self.native_mma_k,
                                )
                            operand_pipe.consumer_release(consumer)
                            consumer.advance()
                    acc_pipe.producer_commit(producer)
                    producer.advance()
                    tile = tile + grid
        elif warp < 8:
            if cutlass.const_expr(self.gather_input):
                cute.arch.setmaxregister_increase(248)
            norm = cutlass.Float32(1.0)
            if cutlass.const_expr(norm_const is not None and not self.per_expert_norm_const):
                norm = norm_const[0]
            epilogue = copy(self.epilogue)
            if cutlass.const_expr(epilogue.activation_type == ActivationType.ClampedRelu2.value):
                epilogue.clamped_relu2_limit = clamped_relu2_limit[0]
                epilogue.clamped_relu2_inv_limit = cutlass.Float32(1.0) / epilogue.clamped_relu2_limit
            consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stages)
            tile = cutlass.Int32(block)
            while tile < total_tiles:
                route_idx = tile // total_m_tiles
                channel_start = (tile % total_m_tiles) * self.mma_m * self.channel_tiles + cta_rank * 128
                route_start = route_idx * self.route_tile
                expert = expert_idx[route_idx]
                if cutlass.const_expr(norm_const is not None and self.per_expert_norm_const):
                    norm = norm_const[expert]
                valid = cutlass.min(self.route_tile, mn_limit[route_idx] - route_start)
                acc_pipe.consumer_wait(consumer)
                if cutlass.const_expr(self.overlap_activation_accumulators):
                    epi_accumulator = cute.make_tensor(
                        tmem_ptr + cute.assume(consumer.phase * self.acc_window_stride, divby=32),
                        acc_layout,
                    )
                    Sm100BlockScaledMoeEpilogue.run_overlapping_fc1(
                        epilogue,
                        epi_accumulator,
                        output,
                        output_sf,
                        alpha[expert],
                        norm,
                        per_token_scale,
                        token_mapping,
                        channel_start,
                        route_start,
                        valid,
                        tidx - 128,
                        storage.epilogue_scratch.data_ptr(),
                        acc_pipe,
                        consumer,
                        self.mma_m,
                        self.channel_tiles,
                    )
                else:
                    for channel_tile in cutlass.range_constexpr(self.channel_tiles):
                        epi_accumulator = cute.make_tensor(
                            tmem_ptr
                            + cute.assume(
                                (
                                    consumer.phase * self.acc_window_stride
                                    if self.overlap_acc
                                    else consumer.index * self.acc_cols
                                )
                                + channel_tile * self.allocated_n,
                                divby=32,
                            ),
                            acc_layout,
                        )
                        Sm100BlockScaledMoeEpilogue.run(
                            epilogue,
                            epi_accumulator,
                            output,
                            output_sf,
                            alpha[expert],
                            norm,
                            per_token_scale,
                            token_mapping,
                            token_final_scales,
                            channel_start + channel_tile * self.mma_m,
                            route_start,
                            valid,
                            tidx - 128,
                            storage.epilogue_scratch.data_ptr(),
                            acc_pipe,
                            consumer,
                            tma_output,
                        )
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(not self.overlap_acc):
                    acc_pipe.consumer_release(consumer)
                consumer.advance()
                tile = tile + grid
        else:
            if cutlass.const_expr(self.gather_input):
                cute.arch.setmaxregister_decrease(128)
                gather_warp = warp - 8
                gather_thread = tidx - 256
                producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
                tile = cutlass.Int32(block)
                while tile < total_tiles:
                    route_idx = tile // total_m_tiles
                    route_start = route_idx * self.route_tile
                    valid = cutlass.min(self.route_tile, mn_limit[route_idx] - route_start)
                    groups_per_warp = cute.ceil_div(self.b_copy_rows, 16)
                    groups_per_load = min(8, 1 << (groups_per_warp - 1).bit_length())
                    row_ids = cute.make_rmem_tensor((4 * groups_per_warp,), cutlass.Int32)
                    for batch in cutlass.range_constexpr(cute.ceil_div(groups_per_warp, groups_per_load)):
                        group = batch * groups_per_load + ((gather_thread >> 2) & (groups_per_load - 1))
                        row_base = ((gather_warp + group * 4) % (self.b_copy_rows // 4)) * 4
                        source_row = (
                            row_base
                            + cta_rank * (((valid + 15) & -16) // self.cta_group_size)
                            + (gather_thread & 3)
                        )
                        row_id = cutlass.Int32(tma_activations.shape[0])
                        if source_row < valid:
                            row_id = cutlass.Int32(
                                cutlass.Uint32(token_mapping[route_start + source_row]) // self.top_k
                            )
                        for i in cutlass.range_constexpr(min(groups_per_load, groups_per_warp - batch * groups_per_load)):
                            for j in cutlass.range_constexpr(4):
                                row_ids[4 * (batch * groups_per_load + i) + j] = cute.arch.shuffle_sync(
                                    row_id, 4 * i + j
                                )
                    sf_row = 8 * gather_warp + 32 * ((gather_thread & 31) >> 3) + (gather_thread & 7)
                    sf_offsets = cute.make_rmem_tensor((self.sfb_row_blocks,), cutlass.Int64)
                    for row_block in cutlass.range_constexpr(self.sfb_row_blocks):
                        row = sf_row + row_block * 128
                        source_row = cutlass.Int32(0)
                        if row < valid:
                            source_row = cutlass.Int32(
                                cutlass.Uint32(token_mapping[route_start + row]) // self.top_k
                            )
                        sf_offsets[row_block] = cutlass.Int64(source_row) * (weights.shape[1] // self.sf_vec_size)
                    shared_sf_offset = (sf_row & 31) * 16 + (sf_row >> 5) * 4
                    mma_n_alignment = 8 * self.cta_group_size
                    mma_n = (valid + mma_n_alignment - 1) & -mma_n_alignment
                    for k_tile in cutlass.range(k_tiles):
                        operand_pipe.sync_object_empty.wait(producer.index, producer.phase)
                        if gather_thread == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                storage.gather_local_barriers.data_ptr() + producer.index,
                                self.b_copy_rows * self.tile_k * self.activation_dtype.width // 8,
                            )
                        for row_block in cutlass.range_constexpr(self.sfb_row_blocks):
                            row = sf_row + row_block * 128
                            for sf_block in cutlass.range_constexpr(self.tile_k // self.sf_block_k):
                                channel = k_tile * self.tile_k + sf_block * self.sf_block_k
                                source = gather_activations_sf.iterator + cute.assume(
                                    sf_offsets[row_block] + channel // self.sf_vec_size, divby=4
                                )
                                destination = sSFB.iterator + cute.assume(
                                    producer.index * self.sfb_stage_bytes
                                    + row_block * self.sf_stage_bytes
                                    + sf_block * 512
                                    + shared_sf_offset,
                                    divby=4,
                                )
                                _copy_gather_sf(
                                    destination,
                                    source,
                                    row < mma_n,
                                    (row < valid) & (channel < weights.shape[1]),
                                )
                        if sf_row < self.route_tile:
                            cute.arch.cp_async_mbarrier_arrive_noinc(
                                storage.gather_local_barriers.data_ptr() + producer.index
                            )
                        row_groups = self.b_copy_rows // 4
                        tasks = row_groups * (self.k_steps // 4)
                        for task_group in cutlass.range_constexpr(cute.ceil_div(tasks, 4)):
                            task = gather_warp + task_group * 4
                            row_base = (task % row_groups) * 4
                            k_chunk = task // row_groups
                            if task < tasks:
                                offset = cute.assume(
                                    producer.index * self.b_rows * self.tile_k
                                    + k_chunk * self.b_rows * self.gather_k
                                    + row_base * self.gather_k,
                                    divby=4 * self.gather_k,
                                )
                                first = (task_group % cute.ceil_div(row_groups, 4)) * 4
                                with cute.arch.elect_one():
                                    _blockscaled_tma_gather4(
                                        tma_atom_b,
                                        sB.iterator + offset,
                                        storage.gather_local_barriers.data_ptr() + producer.index,
                                        k_tile * self.tile_k + k_chunk * self.gather_k,
                                        row_ids[first],
                                        row_ids[first + 1],
                                        row_ids[first + 2],
                                        row_ids[first + 3],
                                        1,
                                        self.activation_cache_policy,
                                    )
                        producer.advance()
                    tile = tile + grid
        if cutlass.const_expr(self.enable_pdl and self.prefetch_weights_before_wait):
            if (warp == self.mma_warp) | (warp == self.csf_warp):
                griddepcontrol_wait()
        pipeline.NamedBarrier(barrier_id=1, num_threads=self.threads_per_cta).arrive_and_wait()
        if warp == 0:
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr, num_columns=self.tmem_cols)


_fused_csf_kernel_cache: Dict[Tuple, Any] = {}


def _run_fused_csf_gemm(
    *,
    weight: torch.Tensor,
    weight_host: torch.Tensor | None,
    csf_hbm: torch.Tensor,
    csf_host: torch.Tensor | None,
    csf_row_stride: int,
    csf_plane_offsets: CsfTmaV2PlaneOffsets,
    active_slot_map: torch.Tensor | None,
    csf_bits: int,
    activation: torch.Tensor,
    activation_sf: torch.Tensor,
    output: torch.Tensor,
    output_sf: torch.Tensor | None,
    alpha: torch.Tensor,
    norm_const: torch.Tensor | None,
    token_mapping: torch.Tensor,
    expert_idx: torch.Tensor,
    mn_limit: torch.Tensor,
    num_tiles: torch.Tensor,
    token_final_scales: torch.Tensor | None,
    per_token_scale: torch.Tensor | None,
    num_tokens: int,
    top_k: int,
    mma_tiler_mn: tuple[int, int],
    cluster_shape_mn: tuple[int, int],
    activation_type: int | None,
    swiglu_alpha: float,
    swiglu_beta: float,
    swiglu_limit: float,
    situ_beta: float | None,
    situ_linear_beta: float | None,
    use_fused_finalize: bool,
    enable_pdl: bool,
    per_expert_norm_const: bool = False,
    activation_dtype,
    weight_dtype,
    sf_dtype,
    sf_vec_size: int,
    gather_input: bool,
    scatter_output: bool,
    per_token_scale_is_routed: bool,
    k_steps: int | None,
    overlap_activation_accumulators: bool | None,
    pdl_signal_at: str,
    sm_count: int | None = None,
    publish_routing_before_signal: bool = False,
    activation_cache_policy: str = "normal",
) -> None:
    dual_tier = weight_host is not None
    if dual_tier:
        assert csf_host is not None and active_slot_map is not None
    cache_policies = {
        "normal": 0,
        "evict_first": 0x12F0000000000000,
        "evict_last": 0x14F0000000000000,
    }
    activation_cache_hint = cache_policies[activation_cache_policy]
    output_dtype = (
        cutlass.Float4E2M1FN if output.dtype == torch.uint8 else torch_to_cutlass_dtype(output.dtype)
    )
    scale_dtype = (
        cutlass.Float32
        if token_final_scales is None
        else torch_to_cutlass_dtype(token_final_scales.dtype)
    )
    channels = int(weight.shape[1])
    reduction = int(weight.shape[2]) * (2 if weight_dtype is cutlass.Float4E2M1FN else 1)
    hbm_experts = int(weight.shape[0])
    host_experts = int(weight_host.shape[0]) if dual_tier else hbm_experts
    total_experts = int(active_slot_map.shape[0]) if dual_tier else hbm_experts
    routes = int(token_mapping.numel())
    if not Sm103FusedCsfGroupedGemmKernel.can_implement(
        m=channels,
        n=routes,
        k=reduction,
        output_dtype=output_dtype,
        activation_dtype=activation_dtype,
        weight_dtype=weight_dtype,
        sf_dtype=sf_dtype,
        sf_vec_size=sf_vec_size,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        k_steps=k_steps,
    ):
        raise ValueError("Unsupported SM103 fused CSF GEMM shape, dtype, or K steps")

    mma_m, route_tile = mma_tiler_mn
    stream = current_cuda_stream()
    csf_hbm_addr = cutlass.Int64(int(csf_hbm.data_ptr()))
    csf_host_addr = cutlass.Int64(int(csf_host.data_ptr()) if dual_tier else 0)
    row_stride_i64 = cutlass.Int64(int(csf_row_stride))

    pointers = (
        _blockscaled_ptr(weight, weight_dtype, 32),
        _blockscaled_ptr(weight_host, weight_dtype, 32) if dual_tier else None,
        csf_hbm_addr,
        csf_host_addr,
        row_stride_i64,
        _blockscaled_ptr(active_slot_map, cutlass.Int32, 16) if dual_tier else None,
        _blockscaled_ptr(activation, activation_dtype, 32),
        _blockscaled_ptr(activation_sf, sf_dtype, 4 if gather_input else 16),
        _blockscaled_ptr(output, output_dtype, 32),
        _blockscaled_ptr(
            output_sf,
            cutlass.Uint8
            if output_dtype is cutlass.Float8E4M3FN
            and sf_dtype is cutlass.Float8E8M0FNU
            and sf_vec_size == 32
            else sf_dtype,
        ),
        _blockscaled_ptr(alpha, cutlass.Float32),
        _blockscaled_ptr(norm_const, cutlass.Float32),
        _blockscaled_ptr(token_mapping, cutlass.Int32),
        _blockscaled_ptr(expert_idx, cutlass.Int32),
        _blockscaled_ptr(mn_limit, cutlass.Int32),
        _blockscaled_ptr(num_tiles, cutlass.Int32),
        _blockscaled_ptr(token_final_scales, scale_dtype),
        _blockscaled_ptr(per_token_scale, cutlass.Float32),
        None,
    )

    device_sms = get_num_sm(activation.device)
    num_sms = device_sms if sm_count is None else int(sm_count)
    key = (
        activation.device.index,
        mma_tiler_mn,
        cluster_shape_mn,
        output_dtype,
        activation_dtype,
        weight_dtype,
        sf_dtype,
        sf_vec_size,
        csf_plane_offsets,
        csf_bits,
        dual_tier,
        output_sf is not None,
        norm_const is not None,
        per_expert_norm_const,
        scale_dtype,
        channels,
        reduction,
        hbm_experts,
        host_experts,
        total_experts,
        num_sms,
        top_k,
        gather_input,
        scatter_output,
        per_token_scale_is_routed,
        k_steps,
        overlap_activation_accumulators,
        pdl_signal_at,
        publish_routing_before_signal,
        activation_cache_hint,
        activation_type,
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
        situ_beta,
        situ_linear_beta,
        per_token_scale is not None,
        use_fused_finalize,
        enable_pdl,
    )
    compiled = _fused_csf_kernel_cache.get(key)
    if compiled is None:
        tile_k, native_mma_k = (
            (256, 64)
            if activation_dtype is cutlass.Float4E2M1FN
            and weight_dtype is cutlass.Float4E2M1FN
            else (128, 32)
        )
        if (
            native_mma_k == 64
            and sf_vec_size == 16
            and get_compute_capability(activation.device) == (10, 3)
        ):
            native_mma_k = 96
        kernel = Sm103FusedCsfGroupedGemmKernel(
            mma_tiler_mnk=(mma_m, route_tile, tile_k),
            activation_type=activation_type,
            activation_dtype=activation_dtype,
            weight_dtype=weight_dtype,
            sf_dtype=sf_dtype,
            sf_vec_size=sf_vec_size,
            native_mma_k=native_mma_k,
            gather_input=gather_input,
            scatter_output=scatter_output,
            per_token_scale_is_routed=per_token_scale_is_routed,
            k_steps=k_steps,
            num_stages=None,
            overlap_activation_accumulators=overlap_activation_accumulators,
            pdl_signal_at=pdl_signal_at,
            use_clc_scheduler=False,
            num_tile_info_stages=1,
            prefetch_weights_before_wait=enable_pdl and not gather_input,
            publish_routing_before_signal=publish_routing_before_signal,
            activation_cache_policy=activation_cache_hint,
            generate_sfc=output_sf is not None,
            output_dtype=output_dtype,
            final_scale_dtype=scale_dtype,
            top_k=top_k,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_per_token_scale=per_token_scale is not None,
            use_fused_finalize=use_fused_finalize,
            enable_pdl=enable_pdl,
            max_active_clusters=num_sms,
            csf_off_bases=csf_plane_offsets.off_bases,
            csf_off_codes=csf_plane_offsets.off_codes,
            csf_off_row_exc_beg=csf_plane_offsets.off_row_exc_beg,
            csf_off_exc_packed=csf_plane_offsets.off_exc_packed,
            csf_bits=csf_bits,
            dual_tier=dual_tier,
            per_expert_norm_const=per_expert_norm_const,
        )
        args = (*pointers, channels, routes, reduction, hbm_experts, host_experts, total_experts, num_tokens)
        compiled = cute.compile(kernel.wrapper, *args, stream=stream)
        _fused_csf_kernel_cache[key] = compiled
    compiled(*pointers, routes, num_tokens, stream=stream)


def launch_fused_csf_gather_gemm(
    *,
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    csf_hbm: torch.Tensor,
    csf_row_stride: int,
    csf_layout: CsfTmaV2RowLayout,
    alpha: torch.Tensor,
    tile_idx_to_expert_idx: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    token_id_mapping: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    out: torch.Tensor,
    out_scale: torch.Tensor | None = None,
    b_host: torch.Tensor | None = None,
    csf_host: torch.Tensor | None = None,
    active_slot_map: torch.Tensor | None = None,
    a_per_token_scale: torch.Tensor | None = None,
    topk: int = 8,
    a_dtype: str = "float4_e2m1fn",
    b_dtype: str = "float4_e2m1fn",
    sf_dtype: str = "float8_e4m3fn",
    sf_vec_size: int = 16,
    mma_tiler_mn: tuple[int, int] = (128, 16),
    cluster_shape_mn: tuple[int, int] = (1, 1),
    sm_count: int | None = None,
    enable_pdl: bool = True,
    activation_type: int = ActivationType.Swiglu.value,
    situ_beta: float | None = 4.0,
    situ_linear_beta: float | None = 25.0,
    norm_const: torch.Tensor | None = None,
    per_expert_norm_const: bool = False,
    k_steps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch FC1 (gather + gated activation + TMA-native inline CSF + optional dual-tier HBM/Grace TMA)."""
    _check_gemm_inputs(a, b, a_dtype, b_dtype, a_per_token_scale, k_steps)
    act_type, expected_gated = normalize_cute_dsl_moe_activation_type(activation_type)
    if not expected_gated:
        raise ValueError(f"Expected gated activation type, got {act_type!r}")
    validate_cute_dsl_moe_situ_config(act_type, situ_beta, situ_linear_beta)
    _run_fused_csf_gemm(
        weight=b,
        weight_host=b_host,
        csf_hbm=csf_hbm,
        csf_host=csf_host,
        csf_row_stride=csf_row_stride,
        csf_plane_offsets=csf_layout.w13,
        active_slot_map=active_slot_map,
        csf_bits=csf_layout.bits,
        activation=a,
        activation_sf=a_scale,
        output=out,
        output_sf=out_scale,
        alpha=alpha,
        norm_const=norm_const,
        per_expert_norm_const=per_expert_norm_const,
        token_mapping=token_id_mapping,
        expert_idx=tile_idx_to_expert_idx,
        mn_limit=tile_idx_to_mn_limit,
        num_tiles=num_non_exiting_tiles,
        token_final_scales=None,
        per_token_scale=a_per_token_scale,
        num_tokens=int(a.shape[0]),
        top_k=topk,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        activation_type=act_type,
        swiglu_alpha=DEFAULT_SWIGLU_ALPHA,
        swiglu_beta=DEFAULT_SWIGLU_BETA,
        swiglu_limit=DEFAULT_SWIGLU_LIMIT,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        use_fused_finalize=False,
        enable_pdl=enable_pdl,
        activation_dtype=get_cutlass_dtype(a_dtype),
        weight_dtype=get_cutlass_dtype(b_dtype),
        sf_dtype=get_cutlass_dtype(sf_dtype),
        sf_vec_size=sf_vec_size,
        gather_input=True,
        scatter_output=False,
        per_token_scale_is_routed=False,
        k_steps=k_steps,
        overlap_activation_accumulators=None,
        pdl_signal_at="producer_exit",
        sm_count=sm_count,
    )
    return out, out_scale


def launch_fused_csf_finalize_gemm(
    *,
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    csf_hbm: torch.Tensor,
    csf_row_stride: int,
    csf_layout: CsfTmaV2RowLayout,
    alpha: torch.Tensor,
    tile_idx_to_expert_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    token_final_scales: torch.Tensor,
    out: torch.Tensor,
    b_host: torch.Tensor | None = None,
    csf_host: torch.Tensor | None = None,
    active_slot_map: torch.Tensor | None = None,
    a_per_token_scale: torch.Tensor | None = None,
    a_dtype: str = "float4_e2m1fn",
    b_dtype: str = "float4_e2m1fn",
    sf_dtype: str = "float8_e4m3fn",
    sf_vec_size: int = 16,
    mma_tiler_mn: tuple[int, int] = (128, 16),
    cluster_shape_mn: tuple[int, int] = (1, 1),
    sm_count: int | None = None,
    enable_pdl: bool = True,
    k_steps: int | None = None,
) -> torch.Tensor:
    """Launch FC2 (finalize + TMA-native inline CSF + optional dual-tier HBM/Grace TMA)."""
    _check_gemm_inputs(a, b, a_dtype, b_dtype, a_per_token_scale, k_steps)
    _run_fused_csf_gemm(
        weight=b,
        weight_host=b_host,
        csf_hbm=csf_hbm,
        csf_host=csf_host,
        csf_row_stride=csf_row_stride,
        csf_plane_offsets=csf_layout.w2,
        active_slot_map=active_slot_map,
        csf_bits=csf_layout.bits,
        activation=a,
        activation_sf=a_scale,
        output=out,
        output_sf=None,
        alpha=alpha,
        norm_const=None,
        token_mapping=permuted_idx_to_expanded_idx,
        expert_idx=tile_idx_to_expert_idx,
        mn_limit=tile_idx_to_mn_limit,
        num_tiles=num_non_exiting_tiles,
        token_final_scales=token_final_scales,
        per_token_scale=a_per_token_scale,
        num_tokens=int(token_final_scales.shape[0]),
        top_k=int(token_final_scales.shape[1]),
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        activation_type=None,
        swiglu_alpha=DEFAULT_SWIGLU_ALPHA,
        swiglu_beta=DEFAULT_SWIGLU_BETA,
        swiglu_limit=DEFAULT_SWIGLU_LIMIT,
        situ_beta=None,
        situ_linear_beta=None,
        use_fused_finalize=True,
        enable_pdl=enable_pdl,
        activation_dtype=get_cutlass_dtype(a_dtype),
        weight_dtype=get_cutlass_dtype(b_dtype),
        sf_dtype=get_cutlass_dtype(sf_dtype),
        sf_vec_size=sf_vec_size,
        gather_input=False,
        scatter_output=True,
        per_token_scale_is_routed=True,
        k_steps=k_steps,
        overlap_activation_accumulators=False,
        pdl_signal_at="startup",
        sm_count=sm_count,
    )
    return out
