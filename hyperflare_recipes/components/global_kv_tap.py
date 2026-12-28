# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable zero-extra-VRAM read-only cross-attention bridge over frozen compressed global KV caches."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

from .collectives import order_barrier
from .compressed_mla import (
    PreparedCompressedMLA,
    supports_prefill_mg_q_angles,
    validate_mla_compute_mode,
)

_GLOBAL_KV_TAP_EXTEND_MIN_ROWS = 65
_GLOBAL_KV_TAP_FUSED_MAX_ROWS = 64
_GLOBAL_KV_TAP_SINGLE_PASS_NORM_MAX_DIM = 8192


@triton.jit
def _global_kv_tap_rmsnorm_kernel(
    X,
    W,
    Positions,
    OUT,
    ROW_STRIDE,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    MASK_POS: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """Fused RMSNorm for BF16 rows of width ``D``, optionally zeroing ``Positions[row] < 0``."""
    row = tl.program_id(0).to(tl.int64)
    row_x = X + row * ROW_STRIDE
    row_o = OUT + row * D
    if SINGLE_PASS:
        c = tl.arange(0, BLOCK_D)
        m = c < D
        x = tl.load(row_x + c, mask=m, other=0.0).to(tl.float32)
        w = tl.load(W + c, mask=m, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / float(D) + EPS)
        y = (x * inv * w).to(tl.bfloat16)
        if MASK_POS:
            pos_ok = tl.load(Positions + row) >= 0
            y = tl.where(pos_ok, y, tl.zeros([BLOCK_D], dtype=tl.bfloat16))
        tl.store(row_o + c, y, mask=m)
        return
    if MASK_POS:
        if tl.load(Positions + row) < 0:
            zeros = tl.zeros([BLOCK_D], dtype=tl.bfloat16)
            for off in tl.static_range(0, D, BLOCK_D):
                c = off + tl.arange(0, BLOCK_D)
                tl.store(row_o + c, zeros, mask=c < D)
            return
    ss = tl.full((), 0.0, tl.float32)
    for off in tl.static_range(0, D, BLOCK_D):
        c = off + tl.arange(0, BLOCK_D)
        m = c < D
        x = tl.load(row_x + c, mask=m, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    inv = tl.rsqrt(ss / float(D) + EPS)
    for off in tl.static_range(0, D, BLOCK_D):
        c = off + tl.arange(0, BLOCK_D)
        m = c < D
        x = tl.load(row_x + c, mask=m, other=0.0).to(tl.float32)
        w = tl.load(W + c, mask=m, other=0.0).to(tl.float32)
        tl.store(row_o + c, (x * inv * w).to(tl.bfloat16), mask=m)



@triton.jit
def _draft_collapse_and_rmsnorm_kernel(
    Res,
    Mix,
    W,
    Positions,
    HeadOut,
    NormOut,
    RES_STRIDE,
    MIX_STRIDE,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    MASK_POS: tl.constexpr,
):
    """Single-pass 4-stream mHC collapse (BF16 seam) fused with RMSNorm over width ``D``."""
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK_D)
    m = c < D
    rb = Res + row * RES_STRIDE
    mb = Mix + row * MIX_STRIDE
    h = tl.load(rb + 0 * D + c, mask=m, other=0.0).to(tl.float32) * tl.load(mb + 0).to(tl.float32)
    h += tl.load(rb + 1 * D + c, mask=m, other=0.0).to(tl.float32) * tl.load(mb + 1).to(tl.float32)
    h += tl.load(rb + 2 * D + c, mask=m, other=0.0).to(tl.float32) * tl.load(mb + 2).to(tl.float32)
    h += tl.load(rb + 3 * D + c, mask=m, other=0.0).to(tl.float32) * tl.load(mb + 3).to(tl.float32)
    hb = h.to(tl.bfloat16)
    tl.store(HeadOut + row * D + c, hb, mask=m)
    hf = hb.to(tl.float32)
    inv = tl.rsqrt(tl.sum(hf * hf, axis=0) / float(D) + EPS)
    w = tl.load(W + c, mask=m, other=0.0).to(tl.float32)
    y = (hf * inv * w).to(tl.bfloat16)
    if MASK_POS:
        pos_ok = tl.load(Positions + row) >= 0
        y = tl.where(pos_ok, y, tl.zeros([BLOCK_D], dtype=tl.bfloat16))
    tl.store(NormOut + row * D + c, y, mask=m)


def _draft_collapse_and_rmsnorm(
    residual: torch.Tensor,
    mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse 4-stream mHC collapse with single-pass RMSNorm, preserving the BF16 intermediate seam."""
    rows = int(residual.shape[0])
    dim = int(residual.shape[2])
    if rows == 0:
        return (
            torch.empty((0, dim), dtype=torch.bfloat16, device=residual.device),
            torch.empty((0, dim), dtype=torch.bfloat16, device=residual.device),
        )
    if (
        residual.is_cuda
        and residual.ndim == 3
        and int(residual.shape[1]) == 4
        and residual.dtype == torch.bfloat16
        and dim <= _GLOBAL_KV_TAP_SINGLE_PASS_NORM_MAX_DIM
    ):
        res_c = residual if (residual.stride(2) == 1 and residual.stride(1) == dim) else residual.contiguous()
        mix_c = mix if mix.stride(1) == 1 else mix.contiguous()
        w_c = weight.contiguous()
        head_out = torch.empty((rows, dim), dtype=torch.bfloat16, device=residual.device)
        norm_out = torch.empty((rows, dim), dtype=torch.bfloat16, device=residual.device)
        block_d = max(64, triton.next_power_of_2(dim))
        warps = 8 if block_d >= 2048 else 4
        pos_c = (
            positions.to(torch.int64).contiguous()
            if positions is not None
            else torch.empty((1,), dtype=torch.int64, device=residual.device)
        )
        torch.library.wrap_triton(_draft_collapse_and_rmsnorm_kernel)[(rows,)](
            res_c,
            mix_c,
            w_c,
            pos_c,
            head_out,
            norm_out,
            res_c.stride(0),
            mix_c.stride(0),
            D=dim,
            BLOCK_D=block_d,
            EPS=float(eps),
            MASK_POS=positions is not None,
            num_warps=warps,
        )
        return head_out, norm_out
    head_out = (residual.float() * mix[:, :, None]).sum(1).bfloat16()
    if head_out.is_cuda:
        norm_out = _fast_rmsnorm_cuda(head_out, weight, eps)
    else:
        norm_out = F.rms_norm(head_out.float(), (dim,), weight.float(), eps).to(head_out.dtype)
    if positions is not None:
        norm_out = torch.where((positions >= 0).unsqueeze(-1), norm_out, torch.zeros_like(norm_out))
    return head_out, norm_out


@triton.jit
def _draft_final_rmsnorm_from_ss_kernel(
    X,
    W,
    SSPartials,
    Out,
    D: tl.constexpr,
    NUM_SS: tl.constexpr,
    SS_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
    EPS: tl.constexpr,
):
    """High-parallelism BF16 RMSNorm using pre-accumulated per-tile sum-of-squares partials."""
    row = tl.program_id(0).to(tl.int64)
    cid = tl.program_id(1).to(tl.int64)
    s_idx = tl.arange(0, SS_PAD)
    ss = tl.sum(tl.load(SSPartials + row * NUM_SS + s_idx, mask=s_idx < NUM_SS, other=0.0), axis=0)
    inv = tl.rsqrt(ss / float(D) + EPS)
    c = cid * CHUNK + tl.arange(0, CHUNK)
    m = c < D
    x = tl.load(X + row * D + c, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + c, mask=m, other=0.0).to(tl.float32)
    tl.store(Out + row * D + c, (x * inv * w).to(tl.bfloat16), mask=m)



def _fast_rmsnorm_cuda(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-kernel BF16 RMSNorm on CUDA (single-pass register path for width <= 8192)."""
    x_c = x if x.stride(1) == 1 else x.contiguous()
    w_c = weight.contiguous()
    dim = int(x_c.shape[1])
    rows = int(x_c.shape[0])
    out = torch.empty((rows, dim), dtype=x_c.dtype, device=x_c.device)
    if rows == 0:
        return out
    single_pass = dim <= _GLOBAL_KV_TAP_SINGLE_PASS_NORM_MAX_DIM
    block_d = max(64, triton.next_power_of_2(dim)) if single_pass else 1024
    warps = 8 if (single_pass and block_d >= 2048) else 4
    torch.library.wrap_triton(_global_kv_tap_rmsnorm_kernel)[(rows,)](
        x_c,
        w_c,
        x_c,
        out,
        x_c.stride(0),
        D=dim,
        BLOCK_D=block_d,
        EPS=float(eps),
        MASK_POS=False,
        SINGLE_PASS=single_pass,
        num_warps=warps,
    )
    return out



@triton.jit
def _global_kv_tap_rope_kernel(
    Values,
    Positions,
    Frequencies,
    ROW_STRIDE,
    HEAD_STRIDE,
    OFFSET: tl.constexpr,
    HEADS: tl.constexpr,
    SIGN: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
):
    """In-place interleaved compressed-RoPE (or inverse) on trailing 64 dims of ``[rows, H, D]``."""
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)
    pos = tl.maximum(tl.load(Positions + row), 0).to(tl.float32)
    pair = tl.arange(0, 32)
    angle = pos * tl.load(Frequencies + pair).to(tl.float32)
    cos = tl.cos(angle)
    sin = tl.sin(angle) * SIGN
    row_base = Values + row * ROW_STRIDE + OFFSET + 2 * pair
    h0 = h_block * HEADS_PER_CTA
    for hi in tl.static_range(HEADS_PER_CTA):
        h = h0 + hi
        if h < HEADS:
            base = row_base + h * HEAD_STRIDE
            a = tl.load(base).to(tl.float32)
            b = tl.load(base + 1).to(tl.float32)
            tl.store(base, (a * cos - b * sin).to(Values.dtype.element_ty))
            tl.store(base + 1, (a * sin + b * cos).to(Values.dtype.element_ty))



@triton.jit
def _global_kv_tap_rope_angles_kernel(
    Values,
    Angles,
    ROW_STRIDE,
    HEAD_STRIDE,
    OFFSET: tl.constexpr,
    HEADS: tl.constexpr,
    SIGN: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
):
    """In-place interleaved compressed-RoPE (or inverse) using precomputed split cos/sin ``[rows, 64]``."""
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)
    pair = tl.arange(0, 32)
    cos = tl.load(Angles + row * 64 + pair).to(tl.float32)
    sin = tl.load(Angles + row * 64 + 32 + pair).to(tl.float32) * SIGN
    row_base = Values + row * ROW_STRIDE + OFFSET + 2 * pair
    h0 = h_block * HEADS_PER_CTA
    for hi in tl.static_range(HEADS_PER_CTA):
        h = h0 + hi
        if h < HEADS:
            base = row_base + h * HEAD_STRIDE
            a = tl.load(base).to(tl.float32)
            b = tl.load(base + 1).to(tl.float32)
            tl.store(base, (a * cos - b * sin).to(Values.dtype.element_ty))
            tl.store(base + 1, (a * sin + b * cos).to(Values.dtype.element_ty))



@triton.jit
def _global_kv_tap_map_slots_table_kernel(
    IndexSrc,
    StateRows,
    MemCap,
    PageTable,
    CommittedLens,
    Positions,
    Frequencies,
    OutPhysSlots,
    OutLengths,
    OutAngles,
    IDX_STRIDE,
    PT_STRIDE,
    INDEX_CAP,
    NUM_PAGES,
    MAX_BLOCKS,
    M: tl.constexpr,
    K_SEL: tl.constexpr,
    BK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    USE_STATE_TABLE: tl.constexpr,
    MIN_ROW: tl.constexpr = 0,
    HAS_MEM_CAP: tl.constexpr = False,
):
    """Map logical global-KV indices (direct or state-table indexed) to physical slots and RoPE angles."""
    b = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BK)
    km = k < K_SEL

    if USE_STATE_TABLE:
        srow = tl.load(StateRows + b).to(tl.int64)
        eff_cap = tl.minimum(INDEX_CAP, tl.load(MemCap).to(tl.int64)) if HAS_MEM_CAP else INDEX_CAP
        valid_srow = (srow >= MIN_ROW) & (srow < eff_cap)
        safe_srow = tl.where(valid_srow, srow, 0)
        slot = tl.load(IndexSrc + safe_srow * IDX_STRIDE + k, mask=km & valid_srow, other=-1).to(tl.int64)
    else:
        slot = tl.load(IndexSrc + b * IDX_STRIDE + k, mask=km, other=-1).to(tl.int64)

    committed = tl.maximum(tl.load(CommittedLens + b).to(tl.int64), 0)
    valid_slot = km & (slot >= 0) & (slot < committed)
    logical_page = slot // PAGE_SIZE
    page_off = slot - logical_page * PAGE_SIZE
    valid_lp = valid_slot & (logical_page >= 0) & (logical_page < MAX_BLOCKS)
    safe_lp = tl.where(valid_lp, logical_page, 0)
    phys_page = tl.load(PageTable + b * PT_STRIDE + safe_lp, mask=valid_lp, other=-1).to(tl.int64)
    valid = valid_lp & (phys_page >= 0) & (phys_page < NUM_PAGES)
    phys_slot = tl.where(valid, phys_page * PAGE_SIZE + page_off, -1).to(tl.int32)
    any_valid = tl.max(valid.to(tl.int32), axis=0) != 0
    neg_one = tl.full([BK], -1, tl.int32)

    pair = tl.arange(0, 32)
    freqs = tl.load(Frequencies + pair).to(tl.float32)
    if M <= 16:
        for m in tl.static_range(M):
            row = b * M + m
            pos = tl.load(Positions + row).to(tl.int64)
            live_row = (pos >= 0) & any_valid
            tl.store(OutPhysSlots + row * K_SEL + k, tl.where(live_row, phys_slot, neg_one), mask=km)
            tl.store(OutLengths + row, tl.where(live_row, K_SEL, 0).to(tl.int32))
            ang = tl.maximum(pos, 0).to(tl.float32) * freqs
            tl.store(OutAngles + row * 64 + pair, tl.cos(ang))
            tl.store(OutAngles + row * 64 + 32 + pair, tl.sin(ang))
    else:
        for m in tl.range(0, M):
            row = b * M + m
            pos = tl.load(Positions + row).to(tl.int64)
            live_row = (pos >= 0) & any_valid
            tl.store(OutPhysSlots + row * K_SEL + k, tl.where(live_row, phys_slot, neg_one), mask=km)
            tl.store(OutLengths + row, tl.where(live_row, K_SEL, 0).to(tl.int32))
            ang = tl.maximum(pos, 0).to(tl.float32) * freqs
            tl.store(OutAngles + row * 64 + pair, tl.cos(ang))
            tl.store(OutAngles + row * 64 + 32 + pair, tl.sin(ang))



@torch.library.custom_op(
    "flare::start_global_kv_tap_map_slots",
    mutates_args=("phys_slots", "idx_lens", "angles"),
)
def _start_global_kv_tap_map_slots(
    index_src: torch.Tensor,
    state_rows: torch.Tensor,
    mem_cap: torch.Tensor,
    page_table: torch.Tensor,
    starts: torch.Tensor,
    positions: torch.Tensor,
    frequencies: torch.Tensor,
    phys_slots: torch.Tensor,
    idx_lens: torch.Tensor,
    angles: torch.Tensor,
    num_pages: int,
    m_len: int,
    k_sel: int,
    page_size: int,
    use_state_table: bool,
    min_row: int,
    has_mem_cap: bool,
    stream_handle: int,
) -> None:
    """Launch global-KV slot mapping and RoPE angle generation on an auxiliary CUDA stream."""
    dev = phys_slots.device
    batch = int(starts.numel())
    bk = max(16, triton.next_power_of_2(k_sel))
    main = torch.cuda.current_stream(dev)
    aux = torch.cuda.ExternalStream(stream_handle, device=dev)
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        _global_kv_tap_map_slots_table_kernel[(batch,)](
            index_src,
            state_rows,
            mem_cap,
            page_table,
            starts,
            positions,
            frequencies,
            phys_slots,
            idx_lens,
            angles,
            index_src.stride(0),
            page_table.stride(0),
            int(index_src.shape[0]),
            int(num_pages),
            int(page_table.shape[1]),
            M=int(m_len),
            K_SEL=int(k_sel),
            BK=bk,
            PAGE_SIZE=int(page_size),
            USE_STATE_TABLE=bool(use_state_table),
            MIN_ROW=int(min_row),
            HAS_MEM_CAP=bool(has_mem_cap),
            num_warps=4 if bk >= 256 else 1,
        )



@_start_global_kv_tap_map_slots.register_fake
def _fake_start_global_kv_tap_map_slots(
    index_src,
    state_rows,
    mem_cap,
    page_table,
    starts,
    positions,
    frequencies,
    phys_slots,
    idx_lens,
    angles,
    num_pages,
    m_len,
    k_sel,
    page_size,
    use_state_table,
    min_row,
    has_mem_cap,
    stream_handle,
) -> None:
    pass



@torch.library.custom_op(
    "flare::join_global_kv_tap_map_slots",
    mutates_args=("phys_slots", "idx_lens", "angles"),
)
def _join_global_kv_tap_map_slots(
    dependency: torch.Tensor,
    index_src: torch.Tensor,
    state_rows: torch.Tensor,
    mem_cap: torch.Tensor,
    page_table: torch.Tensor,
    starts: torch.Tensor,
    positions: torch.Tensor,
    phys_slots: torch.Tensor,
    idx_lens: torch.Tensor,
    angles: torch.Tensor,
    stream_handle: int,
) -> None:
    """Join auxiliary global-KV slot mapping back onto the main CUDA stream."""
    dev = phys_slots.device
    torch.cuda.current_stream(dev).wait_stream(torch.cuda.ExternalStream(stream_handle, device=dev))



@_join_global_kv_tap_map_slots.register_fake
def _fake_join_global_kv_tap_map_slots(
    dependency,
    index_src,
    state_rows,
    mem_cap,
    page_table,
    starts,
    positions,
    phys_slots,
    idx_lens,
    angles,
    stream_handle,
) -> None:
    pass



@triton.jit
def _global_kv_tap_q_down_splitk_kernel(
    X,
    W,
    OutPartials,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Deterministic split-K BF16 Tensor-Core GEMM for ``q_down`` emitting FP32 partials."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    pid_m = tl.program_id(2).to(tl.int64)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < M
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < N
    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_rel in tl.static_range(0, k_per_split, BLOCK_K):
        k_off = k_start + k_rel + tl.arange(0, BLOCK_K)
        a = tl.load(X + m_off[:, None] * K + k_off[None, :], mask=m_mask[:, None], other=0.0)
        b = tl.load(W + n_off[:, None] * K + k_off[None, :], mask=n_mask[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b), out_dtype=tl.float32)
    tl.store(
        OutPartials + pid_k * (M * N) + m_off[:, None] * N + n_off[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )



@triton.jit
def _global_kv_tap_reduce_q_norm_kernel(
    QPartials,
    QNormW,
    OutQLow,
    M: tl.constexpr,
    Q_RANK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EPS: tl.constexpr,
):
    """Deterministically sum ``q_down`` FP32 partials and apply BF16-seam RMSNorm over ``Q_RANK``."""
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, Q_RANK)
    s = tl.zeros((Q_RANK,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        s += tl.load(QPartials + (sk * M + row) * Q_RANK + k)
    q_raw = s.to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) / float(Q_RANK) + EPS)
    w = tl.load(QNormW + k).to(tl.float32)
    tl.store(OutQLow + row * Q_RANK + k, (q_raw * inv * w).to(tl.bfloat16))



@triton.jit
def _global_kv_tap_q_up_rope_kernel(
    QLow,
    WUp,
    Positions,
    Frequencies,
    OutQ,
    M: tl.constexpr,
    Q_RANK: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused ``q_up`` BF16 GEMM with inline forward compressed RoPE on each head's trailing 64 dims."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < M
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_rel in tl.static_range(0, Q_RANK, BLOCK_K):
        k_off = k_rel + tl.arange(0, BLOCK_K)
        a = tl.load(QLow + m_off[:, None] * Q_RANK + k_off[None, :], mask=m_mask[:, None], other=0.0)
        b = tl.load(WUp + n_off[:, None] * Q_RANK + k_off[None, :])
        acc += tl.dot(a, tl.trans(b), out_dtype=tl.float32)

    tiles_per_head: tl.constexpr = HEAD_DIM // BLOCK_N
    tile_in_head = pid_n % tiles_per_head
    if tile_in_head == tiles_per_head - 1:
        v = acc.to(tl.bfloat16).to(tl.float32)
        ra, rb = tl.split(tl.reshape(v, (BLOCK_M, 32, 2)))
        pos = tl.maximum(tl.load(Positions + m_off, mask=m_mask, other=0), 0).to(tl.float32)
        pair = tl.arange(0, 32)
        ang = pos[:, None] * tl.load(Frequencies + pair).to(tl.float32)[None, :]
        cos = tl.cos(ang)
        sin = tl.sin(ang)
        re = (ra * cos - rb * sin).to(tl.bfloat16)
        ro = (ra * sin + rb * cos).to(tl.bfloat16)
        out_val = tl.reshape(tl.join(re, ro), (BLOCK_M, 64))
    else:
        out_val = acc.to(tl.bfloat16)

    tl.store(OutQ + m_off[:, None] * (NUM_HEADS * HEAD_DIM) + n_off[None, :], out_val, mask=m_mask[:, None])



@triton.jit
def _global_kv_tap_o_down_inv_rope_splitk_kernel(
    Attended,
    WODown,
    Angles,
    OutPartials,
    M: tl.constexpr,
    O_RANK: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Uniform BLOCK_K=128 split-K ``o_down`` GEMM (2 splits/head) with fused inverse compressed RoPE."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    pid_m = tl.program_id(2).to(tl.int64)
    h = pid_s >> 1
    half = pid_s & 1

    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < M
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < O_RANK

    total_k: tl.constexpr = NUM_HEADS * HEAD_DIM
    h_k_base = h * HEAD_DIM
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if half == 0:
        for k_rel in tl.static_range(0, 256, 128):
            k_off = h_k_base + k_rel + tl.arange(0, 128)
            a = tl.load(Attended + m_off[:, None] * total_k + k_off[None, :], mask=m_mask[:, None], other=0.0)
            b = tl.load(WODown + n_off[:, None] * total_k + k_off[None, :], mask=n_mask[:, None], other=0.0)
            acc += tl.dot(a, tl.trans(b), out_dtype=tl.float32)
    else:
        k_256 = h_k_base + 256 + tl.arange(0, 128)
        a0 = tl.load(Attended + m_off[:, None] * total_k + k_256[None, :], mask=m_mask[:, None], other=0.0)
        b0 = tl.load(WODown + n_off[:, None] * total_k + k_256[None, :], mask=n_mask[:, None], other=0.0)
        acc += tl.dot(a0, tl.trans(b0), out_dtype=tl.float32)

        k_384 = h_k_base + 384 + tl.arange(0, 128)
        a_raw = tl.load(
            Attended + m_off[:, None] * total_k + k_384[None, :], mask=m_mask[:, None], other=0.0
        ).to(tl.float32)
        ar, br = tl.split(tl.reshape(a_raw, (BLOCK_M, 64, 2)))
        p64 = tl.arange(0, 64)
        is_rope = p64 >= 32
        p_idx = tl.where(is_rope, p64 - 32, 0)
        cos_r = tl.load(
            Angles + m_off[:, None] * 64 + p_idx[None, :], mask=m_mask[:, None] & is_rope[None, :], other=1.0
        ).to(tl.float32)
        sin_r = -tl.load(
            Angles + m_off[:, None] * 64 + 32 + p_idx[None, :], mask=m_mask[:, None] & is_rope[None, :], other=0.0
        ).to(tl.float32)
        cos = tl.where(is_rope[None, :], cos_r, 1.0)
        sin = tl.where(is_rope[None, :], sin_r, 0.0)
        re = (ar * cos - br * sin).to(tl.bfloat16)
        ro = (ar * sin + br * cos).to(tl.bfloat16)
        a_rot = tl.reshape(tl.join(re, ro), (BLOCK_M, 128))
        b1 = tl.load(WODown + n_off[:, None] * total_k + k_384[None, :], mask=n_mask[:, None], other=0.0)
        acc += tl.dot(a_rot, tl.trans(b1), out_dtype=tl.float32)

    tl.store(
        OutPartials + pid_s * (M * O_RANK) + m_off[:, None] * O_RANK + n_off[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )



@triton.jit
def _global_kv_tap_reduce_o_low_kernel(
    OPartials,
    OutOLow,
    M: tl.constexpr,
    O_RANK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Multi-CTA deterministic 2D reduction of ``o_down`` FP32 partials into BF16 ``[M, O_RANK]``."""
    row = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    sk = tl.arange(0, SPLITS_PAD)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    vals = tl.load(
        OPartials + (sk[:, None] * M + row) * O_RANK + n[None, :],
        mask=(sk[:, None] < NUM_SPLITS) & (n[None, :] < O_RANK),
        other=0.0,
    )
    tl.store(OutOLow + row * O_RANK + n, tl.sum(vals, axis=0).to(tl.bfloat16), mask=n < O_RANK)



@triton.jit
def _global_kv_tap_o_up_epilogue_kernel(
    OLow,
    WOUp,
    Residual,
    HeadOut,
    SSPartials,
    M: tl.constexpr,
    O_RANK: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    EMIT_SS: tl.constexpr,
    INJECT_4LANE: tl.constexpr = False,
):
    """Fused ``o_up`` BF16 GEMM with optional 1-lane/4-lane residual addition and sum-of-squares emission."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < M
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < DIM
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_rel in tl.static_range(0, O_RANK, BLOCK_K):
        k_off = k_rel + tl.arange(0, BLOCK_K)
        a = tl.load(OLow + m_off[:, None] * O_RANK + k_off[None, :], mask=m_mask[:, None], other=0.0)
        b = tl.load(WOUp + n_off[:, None] * O_RANK + k_off[None, :], mask=n_mask[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b), out_dtype=tl.float32)
    delta = acc.to(tl.bfloat16)
    if INJECT_4LANE:
        delta_f32 = delta.to(tl.float32)
        for s in tl.static_range(4):
            lane_off = (m_off[:, None] * 4 + s) * DIM + n_off[None, :]
            h_s = tl.load(Residual + lane_off, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
            out_s = (h_s.to(tl.float32) + delta_f32).to(tl.bfloat16)
            tl.store(HeadOut + lane_off, out_s, mask=m_mask[:, None] & n_mask[None, :])
        return
    if ADD_RESIDUAL:
        res = tl.load(
            Residual + m_off[:, None] * DIM + n_off[None, :],
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        out_bf16 = (res.to(tl.float32) + delta.to(tl.float32)).to(tl.bfloat16)
    else:
        out_bf16 = delta
    tl.store(HeadOut + m_off[:, None] * DIM + n_off[None, :], out_bf16, mask=m_mask[:, None] & n_mask[None, :])
    if EMIT_SS:
        of = out_bf16.to(tl.float32)
        tl.store(SSPartials + m_off * (DIM // BLOCK_N) + pid_n, tl.sum(of * of, axis=1), mask=m_mask)



@triton.jit
def _global_kv_tap_map_slots_q_rope_kernel(
    PageTable,
    Indices,
    CommittedLens,
    Positions,
    Frequencies,
    Q,
    OutPhysSlots,
    OutLengths,
    OutAngles,
    PT_STRIDE,
    IDX_STRIDE,
    Q_ROW_STRIDE,
    Q_HEAD_STRIDE,
    NUM_PAGES,
    MAX_BLOCKS,
    M: tl.constexpr,
    HEADS: tl.constexpr,
    OFFSET: tl.constexpr,
    K_SEL: tl.constexpr,
    BK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Parallel per-row slot mapping, split RoPE angle generation, and in-place forward Q-RoPE."""
    b = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    row = b * M + m

    k = tl.arange(0, BK)
    km = k < K_SEL
    slot = tl.load(Indices + b * IDX_STRIDE + k, mask=km, other=-1).to(tl.int64)
    committed = tl.maximum(tl.load(CommittedLens + b).to(tl.int64), 0)
    valid_slot = km & (slot >= 0) & (slot < committed)
    logical_page = slot // PAGE_SIZE
    page_off = slot - logical_page * PAGE_SIZE
    valid_lp = valid_slot & (logical_page >= 0) & (logical_page < MAX_BLOCKS)
    safe_lp = tl.where(valid_lp, logical_page, 0)
    phys_page = tl.load(PageTable + b * PT_STRIDE + safe_lp, mask=valid_lp, other=-1).to(tl.int64)
    valid = valid_lp & (phys_page >= 0) & (phys_page < NUM_PAGES)
    phys_slot = tl.where(valid, phys_page * PAGE_SIZE + page_off, -1).to(tl.int32)
    any_valid = tl.max(valid.to(tl.int32), axis=0) != 0

    pos = tl.load(Positions + row).to(tl.int64)
    live_row = (pos >= 0) & any_valid
    neg_one = tl.full([BK], -1, tl.int32)
    tl.store(OutPhysSlots + row * K_SEL + k, tl.where(live_row, phys_slot, neg_one), mask=km)
    tl.store(OutLengths + row, tl.where(live_row, K_SEL, 0).to(tl.int32))

    pair = tl.arange(0, 32)
    ang = tl.maximum(pos, 0).to(tl.float32) * tl.load(Frequencies + pair).to(tl.float32)
    cos = tl.cos(ang)
    sin = tl.sin(ang)
    tl.store(OutAngles + row * 64 + pair, cos)
    tl.store(OutAngles + row * 64 + 32 + pair, sin)

    q_row_base = Q + row * Q_ROW_STRIDE + OFFSET + 2 * pair
    for h in tl.static_range(HEADS):
        base = q_row_base + h * Q_HEAD_STRIDE
        a = tl.load(base).to(tl.float32)
        b_val = tl.load(base + 1).to(tl.float32)
        tl.store(base, (a * cos - b_val * sin).to(Q.dtype.element_ty))
        tl.store(base + 1, (a * sin + b_val * cos).to(Q.dtype.element_ty))



@triton.jit
def _global_kv_tap_gather_dequant_kernel(
    LatentPage,
    PageTable,
    Indices,
    CommittedLens,
    OutKVPacked,
    OutValid,
    PAGE_STRIDE,
    PT_STRIDE,
    IDX_STRIDE,
    NUM_PAGES,
    MAX_BLOCKS,
    K_SEL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Gather and NVFP4-dequantize 288-byte packed NVFP4 latent records with coalesced BF16x2 stores."""
    b = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)

    slot = tl.load(Indices + b * IDX_STRIDE + k).to(tl.int64)
    committed = tl.maximum(tl.load(CommittedLens + b).to(tl.int64), 0)
    valid_slot = (slot >= 0) & (slot < committed)
    logical_page = slot // PAGE_SIZE
    page_off = slot - logical_page * PAGE_SIZE
    valid_lp = valid_slot & (logical_page >= 0) & (logical_page < MAX_BLOCKS)
    safe_lp = tl.where(valid_lp, logical_page, 0)
    phys_page = tl.load(PageTable + b * PT_STRIDE + safe_lp, mask=valid_lp, other=-1).to(tl.int64)
    valid = valid_lp & (phys_page >= 0) & (phys_page < NUM_PAGES)

    rec_base = tl.where(valid, phys_page * PAGE_STRIDE + page_off * 288, 0)
    j = tl.arange(0, 256)
    packed = tl.load(LatentPage + rec_base + j, mask=valid, other=0).to(tl.int32)
    group = j >> 3
    scale_u8 = tl.load(LatentPage + rec_base + 256 + group, mask=valid, other=0).to(tl.int32)

    s_sign = (scale_u8 >> 7) & 1
    s_exp = (scale_u8 >> 3) & 15
    s_man = scale_u8 & 7
    s_nan = (s_exp == 15) & (s_man == 7)
    s_norm = ((s_sign << 31) | ((s_exp + 120) << 23) | (s_man << 20)).to(tl.float32, bitcast=True)
    s_sub = s_man.to(tl.float32) * 0.001953125
    s_sub = tl.where(s_sign != 0, -s_sub, s_sub)
    scale = tl.where(valid & (~s_nan), tl.where(s_exp == 0, s_sub, s_norm), 0.0)

    lo = packed & 15
    lo_m = lo & 7
    lo_e = lo_m >> 1
    lo_f = (lo_m & 1).to(tl.float32)
    lo_pow2 = ((lo_e + 126) << 23).to(tl.float32, bitcast=True)
    lo_mag = tl.where(lo_e == 0, lo_f * 0.5, (1.0 + 0.5 * lo_f) * lo_pow2)
    val_lo = tl.where((lo & 8) != 0, -lo_mag, lo_mag) * scale

    hi = (packed >> 4) & 15
    hi_m = hi & 7
    hi_e = hi_m >> 1
    hi_f = (hi_m & 1).to(tl.float32)
    hi_pow2 = ((hi_e + 126) << 23).to(tl.float32, bitcast=True)
    hi_mag = tl.where(hi_e == 0, hi_f * 0.5, (1.0 + 0.5 * hi_f) * hi_pow2)
    val_hi = tl.where((hi & 8) != 0, -hi_mag, hi_mag) * scale

    lo_u32 = tl.where(valid, val_lo, 0.0).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    hi_u32 = tl.where(valid, val_hi, 0.0).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    out_base = (b * K_SEL + k) * 256
    tl.store(OutKVPacked + out_base + j, (lo_u32 | (hi_u32 << 16)).to(tl.int32, bitcast=True))
    tl.store(OutValid + b * K_SEL + k, valid.to(tl.int8))



@triton.jit
def _global_kv_tap_sink_softmax_kernel(
    Scores,
    ValidKV,
    Positions,
    AttnSink,
    OutProbs,
    M: tl.constexpr,
    H: tl.constexpr,
    K_SEL: tl.constexpr,
    BK: tl.constexpr,
    SCALE: tl.constexpr,
):
    """Fused FP32 scaled + masked + ``attn_sink`` softmax emitting BF16 probabilities."""
    b = tl.program_id(0).to(tl.int64)
    mh = tl.program_id(1).to(tl.int64)
    m = mh // H
    h = mh - m * H

    k = tl.arange(0, BK)
    km = k < K_SEL
    live_q = tl.load(Positions + b * M + m) >= 0
    vk = (tl.load(ValidKV + b * K_SEL + k, mask=km, other=0) != 0) & km & live_q

    row_off = (b * (M * H) + mh) * K_SEL
    s = tl.load(Scores + row_off + k, mask=km, other=0.0).to(tl.float32) * SCALE
    s_masked = tl.where(vk, s, -float("inf"))
    sink = tl.load(AttnSink + h).to(tl.float32)
    mx = tl.maximum(tl.max(s_masked, axis=0), sink)
    e = tl.where(vk, tl.exp(s_masked - mx), 0.0)
    denom = tl.sum(e, axis=0) + tl.exp(sink - mx)
    probs = tl.where(vk, e / denom, 0.0)
    tl.store(OutProbs + row_off + k, probs.to(tl.bfloat16), mask=km)



def dequantize_packed_global_kv_cpu(
    latent_page: torch.Tensor,
    page_table: torch.Tensor,
    selected_indices: torch.Tensor,
    committed_lens: torch.Tensor,
    *,
    page_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference CPU dequantizer for 288-byte packed NVFP4 latent records."""
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
        raise ValueError(f"dequantize_packed_global_kv_cpu requires positive int page_size, got {page_size!r}")
    if latent_page.ndim != 2 or int(latent_page.shape[1]) != page_size * 288:
        raise ValueError(
            f"dequantize_packed_global_kv_cpu expects 2D latent_page with width page_size * 288 ({page_size * 288}), "
            f"got {tuple(latent_page.shape)}"
        )
    batch, k_sel = int(selected_indices.shape[0]), int(selected_indices.shape[1])
    num_pages = int(latent_page.shape[0])
    max_blocks = int(page_table.shape[1])
    device = latent_page.device
    out_kv = torch.zeros((batch, k_sel, 512), dtype=torch.bfloat16, device=device)
    out_valid = torch.zeros((batch, k_sel), dtype=torch.bool, device=device)
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=device,
    )
    for b in range(batch):
        committed = max(0, int(committed_lens[b].item()))
        for k in range(k_sel):
            slot = int(selected_indices[b, k].item())
            if slot < 0 or slot >= committed:
                continue
            lp = slot // page_size
            po = slot - lp * page_size
            if lp < 0 or lp >= max_blocks:
                continue
            pp = int(page_table[b, lp].item())
            if pp < 0 or pp >= num_pages:
                continue
            rec = latent_page[pp, po * 288 : (po + 1) * 288]
            packed = rec[:256].to(torch.int64)
            scales_u8 = rec[256:288]
            scales = scales_u8.view(torch.float8_e4m3fn).float()
            scales = torch.where(torch.isfinite(scales), scales, torch.zeros_like(scales))
            lo = e2m1_lut[packed & 0xF]
            hi = e2m1_lut[(packed >> 4) & 0xF]
            vals = torch.stack((lo, hi), dim=-1).reshape(32, 16) * scales[:, None]
            out_kv[b, k].copy_(vals.reshape(512).to(torch.bfloat16))
            out_valid[b, k] = True
    return out_kv, out_valid



class PreparedGlobalKVTap:
    """Zero-VRAM read-only cross-attention bridge into a frozen target global KV layer."""

    def __init__(
        self,
        weights,
        latent_page: torch.Tensor,
        rotary,
        *,
        eps: float = 1e-6,
        page_size: int | None = None,
        rope_dim: int = 64,
        cache_format: str = "deepseek_v41",
        session=None,
        name: str | None = None,
        workspace=None,
        max_rows: int | None = None,
        k_sel: int = 512,
        mla_compute_mode: str = "bf16",
        fused_max_rows: int = _GLOBAL_KV_TAP_FUSED_MAX_ROWS,
    ) -> None:
        if isinstance(rope_dim, bool) or not isinstance(rope_dim, int) or rope_dim != 64:
            raise ValueError(f"PreparedGlobalKVTap requires rope_dim=64, got {rope_dim!r}")
        if not isinstance(latent_page, torch.Tensor) or latent_page.ndim != 2:
            raise ValueError(
                "PreparedGlobalKVTap requires a 2D latent_page [num_pages, page_size * 288], "
                f"got {None if not isinstance(latent_page, torch.Tensor) else tuple(latent_page.shape)}"
            )
        if page_size is None:
            if int(latent_page.shape[1]) <= 0 or int(latent_page.shape[1]) % 288 != 0:
                raise ValueError(
                    f"PreparedGlobalKVTap cannot infer page_size from latent_page width {int(latent_page.shape[1])}; "
                    "expected a positive multiple of 288 bytes"
                )
            resolved_page_size = int(latent_page.shape[1]) // 288
        else:
            if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
                raise ValueError(f"PreparedGlobalKVTap page_size must be a positive integer, got {page_size!r}")
            resolved_page_size = page_size
            if int(latent_page.shape[1]) != resolved_page_size * 288:
                raise ValueError(
                    f"PreparedGlobalKVTap latent_page width ({int(latent_page.shape[1])}) does not match "
                    f"page_size * 288 ({resolved_page_size * 288})"
                )
        self.weights = weights
        self.latent_page = latent_page
        self._rotary = rotary
        self.frequencies = rotary if isinstance(rotary, torch.Tensor) else rotary.frequencies[True]
        if self.frequencies.ndim != 1 or int(self.frequencies.shape[0]) < 32:
            raise ValueError(
                f"PreparedGlobalKVTap requires 1D rotary frequencies of length >= 32, got {tuple(self.frequencies.shape)}"
            )
        self.rope_dim = rope_dim
        self.cache_format = str(cache_format)
        self.fused_max_rows = int(fused_max_rows)
        record_numeric_tensor(self.frequencies)
        self.eps = float(eps)
        self.page_size = resolved_page_size
        self.dim = int(weights.dim)
        self.head_dim = int(weights.head_dim)
        self.num_heads = int(weights.num_heads)
        self.q_rank = int(weights.q_rank)
        self.o_rank = int(weights.o_rank)
        self.softmax_scale = float(self.head_dim ** -0.5)
        self._in_norm_single_pass = self.dim <= _GLOBAL_KV_TAP_SINGLE_PASS_NORM_MAX_DIM
        self._in_norm_block = (
            max(64, triton.next_power_of_2(self.dim))
            if self._in_norm_single_pass
            else 1024
        )
        self._q_norm_single_pass = self.q_rank <= _GLOBAL_KV_TAP_SINGLE_PASS_NORM_MAX_DIM
        self._q_norm_block = (
            max(64, triton.next_power_of_2(self.q_rank))
            if self._q_norm_single_pass
            else 1024
        )
        self._aux_stream = (
            workspace.auxiliary_stream
            if isinstance(workspace, ScratchArena) and getattr(workspace, "overlap", False)
            else None
        )
        self._has_aux_stream = self._aux_stream is not None
        self._aux_stream_handle = int(self._aux_stream.cuda_stream) if self._has_aux_stream else 0
        self._q_down_split_k = next(
            (sk for sk in (20, 16, 10, 8, 4, 1) if self.dim % (sk * 128) == 0),
            1,
        )

        self._mla = None
        self._mla_rows: int | None = None
        self._mla_k_sel: int | None = None
        self._mla_fused_q_rope = False
        self._use_fused_small_m = False
        self._dummy_swa = None
        self._swa_indices = None
        self._swa_lengths = None
        if (
            session is not None
            and workspace is not None
            and max_rows is not None
            and int(max_rows) > 0
            and int(k_sel) > 0
            and latent_page.is_cuda
            and self.head_dim == 512
            and self.num_heads >= 16
            and self.num_heads % 16 == 0
            and latent_page.ndim == 2
            and int(latent_page.shape[1]) == self.page_size * 288
        ):
            resolved_mode = str(mla_compute_mode)
            try:
                validate_mla_compute_mode(resolved_mode)
            except ValueError:
                resolved_mode = "auto"
            dev = latent_page.device
            mla_rows = int(max_rows)
            mla_k_sel = int(k_sel)
            use_extend = mla_rows >= _GLOBAL_KV_TAP_EXTEND_MIN_ROWS and supports_prefill_mg_q_angles()
            swa_width = 1 if use_extend else 0
            self._dummy_swa = persistent_copy(torch.zeros((1, 528), dtype=torch.uint8, device=dev))
            record_numeric_tensor(self._dummy_swa)
            self._swa_lengths = persistent_copy(torch.zeros((mla_rows,), dtype=torch.int32, device=dev))
            record_numeric_tensor(self._swa_lengths)
            if swa_width > 0:
                self._swa_indices = persistent_copy(
                    torch.full((mla_rows, swa_width), -1, dtype=torch.int32, device=dev)
                )
                record_numeric_tensor(self._swa_indices)
            sink_f32 = (
                weights.attn_sink
                if weights.attn_sink.dtype == torch.float32
                else persistent_copy(weights.attn_sink.float().contiguous())
            )
            record_numeric_tensor(sink_f32)
            q_ex = torch.empty((mla_rows, self.num_heads, self.head_dim), dtype=torch.bfloat16, device=dev)
            out_ex = torch.empty_like(q_ex)
            swa_idx_ex = (
                self._swa_indices
                if self._swa_indices is not None
                else torch.empty((mla_rows, 0), dtype=torch.int32, device=dev)
            )
            idx_ex = torch.full((mla_rows, mla_k_sel), -1, dtype=torch.int32, device=dev)
            idx_len_ex = torch.zeros((mla_rows,), dtype=torch.int32, device=dev)
            mla_kwargs = dict(
                indexed=latent_page,
                indexed_indices=idx_ex,
                indexed_lengths=idx_len_ex,
                page_table=None,
                window_page_size=1,
                indexed_page_size=self.page_size,
                mode="extend" if use_extend else "decode",
                session=session,
                name=(name or "global_kv_tap") + ".mla",
                workspace=workspace,
                cache_format=self.cache_format,
                compute_mode=resolved_mode,
            )
            if use_extend:
                mla_kwargs["q_angles_present"] = True
            else:
                mla_kwargs["decode_row_capacity"] = mla_rows
            self._mla = PreparedCompressedMLA(
                q_ex,
                self._dummy_swa,
                swa_idx_ex,
                self._swa_lengths,
                sink_f32,
                out_ex,
                **mla_kwargs,
            ).functional(session=session)
            self._mla_rows = mla_rows
            self._mla_k_sel = mla_k_sel
            self._mla_fused_q_rope = bool(use_extend)

            def _finalize_tap_q_rope():
                self._mla_fused_q_rope = bool(self._mla is not None and self._mla.uses_q_rope())

            register_finalizer(session, _finalize_tap_q_rope)
            self._use_fused_small_m = bool(
                not use_extend
                and mla_rows <= self.fused_max_rows
                and self.dim % 128 == 0
                and self.dim <= _GLOBAL_KV_TAP_SINGLE_PASS_NORM_MAX_DIM
                and self.q_rank in (64, 128, 256, 512)
                and self.o_rank in (64, 128, 256, 512)
                and self.head_dim == 512
                and self.num_heads >= 1
            )

    def _can_use_fused_draft_tail(self, total_rows: int, k_sel: int) -> bool:
        return bool(
            self._use_fused_small_m
            and self._mla is not None
            and total_rows == self._mla_rows
            and k_sel == self._mla_k_sel
        )

    def _rmsnorm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        block_d: int,
        *,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.is_cuda:
            out = torch.empty_like(x)
            dim = int(x.shape[1])
            single_pass = dim <= _GLOBAL_KV_TAP_SINGLE_PASS_NORM_MAX_DIM and block_d >= dim
            warps = 8 if (single_pass and block_d >= 2048) else 4
            torch.library.wrap_triton(_global_kv_tap_rmsnorm_kernel)[(x.shape[0],)](
                x,
                weight,
                x if positions is None else positions,
                out,
                x.stride(0),
                D=dim,
                BLOCK_D=block_d,
                EPS=self.eps,
                MASK_POS=positions is not None,
                SINGLE_PASS=single_pass,
                num_warps=warps,
            )
            return out
        xf = x.float()
        res = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps) * weight.float()).to(x.dtype)
        if positions is not None:
            return torch.where((positions >= 0).unsqueeze(-1), res, torch.zeros_like(res))
        return res

    def _apply_compressed_rope(self, tensor: torch.Tensor, positions: torch.Tensor, *, inverse: bool = False) -> None:
        if tensor.is_cuda:
            heads = int(tensor.shape[1])
            per_cta = 8 if heads % 8 == 0 else (4 if heads % 4 == 0 else 1)
            torch.library.wrap_triton(_global_kv_tap_rope_kernel)[
                (int(tensor.shape[0]), triton.cdiv(heads, per_cta))
            ](
                tensor,
                positions,
                self.frequencies,
                tensor.stride(0),
                tensor.stride(1),
                OFFSET=int(tensor.shape[2]) - 64,
                HEADS=heads,
                SIGN=-1 if inverse else 1,
                HEADS_PER_CTA=per_cta,
                num_warps=1,
            )
            return
        pos_f = positions.clamp_min(0).float()
        angles = pos_f[:, None] * self.frequencies[None, :].to(tensor.device)
        cos = torch.cos(angles)[:, None, :]
        sin = torch.sin(angles)[:, None, :] * (-1.0 if inverse else 1.0)
        rope = tensor[..., -64:].float()
        a = rope[..., 0::2]
        b = rope[..., 1::2]
        rot = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2).to(tensor.dtype)
        tensor[..., -64:].copy_(rot)

    def _apply_compressed_rope_angles(
        self,
        tensor: torch.Tensor,
        angles: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> None:
        rows = int(tensor.shape[0])
        heads = int(tensor.shape[1])
        per_cta = 1 if rows * heads <= 256 else (4 if heads % 4 == 0 else 1)
        torch.library.wrap_triton(_global_kv_tap_rope_angles_kernel)[
            (rows, triton.cdiv(heads, per_cta))
        ](
            tensor,
            angles,
            tensor.stride(0),
            tensor.stride(1),
            OFFSET=int(tensor.shape[2]) - 64,
            HEADS=heads,
            SIGN=-1 if inverse else 1,
            HEADS_PER_CTA=per_cta,
            num_warps=1,
        )

    def forward_with_dequantized_kv(
        self,
        hidden: torch.Tensor,
        *,
        positions: torch.Tensor,
        kv: torch.Tensor,
        kv_valid: torch.Tensor,
        pre_normed: bool = False,
    ) -> torch.Tensor:
        """Execute cross-attention delta using pre-dequantized ``kv [B, K, 512]`` BF16."""
        w = self.weights
        batch = int(kv.shape[0])
        k_sel = int(kv.shape[1])
        total_rows = int(hidden.shape[0])
        if k_sel == 0 or batch == 0 or total_rows == 0:
            return torch.zeros_like(hidden)
        m_len = total_rows // batch
        if m_len * batch != total_rows:
            raise ValueError(f"GlobalKVTap rows ({total_rows}) must be divisible by batch ({batch})")

        x = hidden.contiguous()
        pos_c = positions.to(torch.int64).contiguous()
        if pre_normed:
            x_norm = torch.where((pos_c >= 0).unsqueeze(-1), x, torch.zeros_like(x))
        else:
            x_norm = self._rmsnorm(x, w.in_norm, self._in_norm_block, positions=pos_c)
        q_low = self._rmsnorm(F.linear(x_norm, w.q_down), w.q_norm, self._q_norm_block)
        q = F.linear(q_low, w.q_up).view(total_rows, self.num_heads, self.head_dim)
        self._apply_compressed_rope(q, pos_c, inverse=False)

        q_bmm = q.view(batch, m_len * self.num_heads, self.head_dim)
        kv_c = kv.to(dtype=torch.bfloat16).contiguous()
        scores = torch.bmm(q_bmm, kv_c.transpose(1, 2))

        if hidden.is_cuda:
            probs = torch.empty((batch, m_len * self.num_heads, k_sel), dtype=torch.bfloat16, device=hidden.device)
            valid_i8 = kv_valid.to(torch.int8).contiguous()
            bk = max(16, triton.next_power_of_2(k_sel))
            torch.library.wrap_triton(_global_kv_tap_sink_softmax_kernel)[(batch, m_len * self.num_heads)](
                scores.contiguous(),
                valid_i8,
                pos_c.view(batch, m_len),
                w.attn_sink,
                probs,
                M=m_len,
                H=self.num_heads,
                K_SEL=k_sel,
                BK=bk,
                SCALE=self.softmax_scale,
                num_warps=4 if bk >= 256 else 1,
            )
        else:
            live_q = pos_c.view(batch, m_len) >= 0
            vk = kv_valid.bool()[:, None, :] & live_q[:, :, None]
            s_f = scores.view(batch, m_len, self.num_heads, k_sel).float() * self.softmax_scale
            s_f = s_f.masked_fill(~vk.unsqueeze(2), -float("inf"))
            sink = w.attn_sink.float().view(1, 1, self.num_heads, 1).expand(batch, m_len, self.num_heads, 1)
            probs = torch.softmax(torch.cat((s_f, sink), dim=-1), dim=-1)[..., :k_sel]
            probs = probs.reshape(batch, m_len * self.num_heads, k_sel).to(torch.bfloat16)

        attended = torch.bmm(probs, kv_c).view(total_rows, self.num_heads, self.head_dim)
        self._apply_compressed_rope(attended, pos_c, inverse=True)
        o_low = F.linear(attended.reshape(total_rows, self.num_heads * self.head_dim), w.o_down)
        delta = F.linear(o_low, w.o_up)
        if hidden.is_cuda:
            return delta
        live_flat = (pos_c >= 0).unsqueeze(-1)
        return torch.where(live_flat, delta, torch.zeros_like(delta))

    @staticmethod
    def _resolve_index_source(
        selected_indices: torch.Tensor | None,
        index_table: torch.Tensor | None,
        state_rows: torch.Tensor | None,
    ) -> tuple[torch.Tensor, bool]:
        use_state_table = selected_indices is None
        index_src = index_table if use_state_table else selected_indices
        if index_src is None:
            raise ValueError("GlobalKVTap requires either selected_indices or index_table")
        if use_state_table and state_rows is None:
            raise ValueError("GlobalKVTap requires state_rows when using index_table")
        return index_src, use_state_table

    @staticmethod
    def _gather_index_table(
        index_table: torch.Tensor,
        state_rows: torch.Tensor,
        *,
        memory_capacity: torch.Tensor | None = None,
        allow_zero: bool = True,
    ) -> torch.Tensor:
        cap = int(index_table.shape[0])
        if cap == 0:
            return torch.full(
                (int(state_rows.numel()), int(index_table.shape[1])),
                -1,
                dtype=index_table.dtype,
                device=index_table.device,
            )
        min_row = 0 if allow_zero else 1
        srows64 = state_rows.to(torch.int64)
        if memory_capacity is not None:
            eff_cap = memory_capacity.reshape(-1)[0].to(torch.int64).clamp(0, cap)
            valid = (srows64 >= min_row) & (srows64 < eff_cap)
        else:
            valid = (srows64 >= min_row) & (srows64 < cap)
        safe = torch.where(valid, srows64, torch.zeros_like(srows64))
        gathered = index_table.index_select(0, safe)
        return torch.where(valid[:, None], gathered, torch.full_like(gathered, -1))

    def _gather_dequantized_kv(
        self,
        *,
        page_table: torch.Tensor,
        selected_indices: torch.Tensor,
        starts: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.head_dim != 512:
            raise ValueError(
                f"PreparedGlobalKVTap packed 288-byte NVFP4 cache requires head_dim=512, got {self.head_dim}"
            )
        batch, k_sel = int(selected_indices.shape[0]), int(selected_indices.shape[1])
        if device.type == "cuda":
            pt_c = page_table.contiguous()
            idx_c = selected_indices.contiguous()
            starts_c = starts.to(torch.int64).contiguous()
            kv = torch.empty((batch, k_sel, 512), dtype=torch.bfloat16, device=device)
            kv_valid = torch.empty((batch, k_sel), dtype=torch.int8, device=device)
            torch.library.wrap_triton(_global_kv_tap_gather_dequant_kernel)[(batch, k_sel)](
                self.latent_page,
                pt_c,
                idx_c,
                starts_c,
                kv.view(torch.int32),
                kv_valid,
                self.latent_page.stride(0),
                pt_c.stride(0),
                idx_c.stride(0),
                int(self.latent_page.shape[0]),
                int(pt_c.shape[1]),
                K_SEL=k_sel,
                PAGE_SIZE=self.page_size,
                num_warps=4,
            )
            return kv, kv_valid
        return dequantize_packed_global_kv_cpu(
            self.latent_page,
            page_table,
            selected_indices,
            starts,
            page_size=self.page_size,
        )

    def _forward_b12x_mla_fused(
        self,
        x_norm: torch.Tensor,
        *,
        positions: torch.Tensor,
        starts: torch.Tensor,
        page_table: torch.Tensor,
        index_src: torch.Tensor,
        state_rows: torch.Tensor | None,
        use_state_table: bool,
        batch: int,
        k_sel: int,
        residual_add: torch.Tensor | None = None,
        residual_4lane: torch.Tensor | None = None,
        draft_norm_weight: torch.Tensor | None = None,
        order_anchor: torch.Tensor | None = None,
        index_memory_capacity: torch.Tensor | None = None,
        index_allow_zero: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Execute fused split-K Q/O projections, inline RoPE, overlapped slot mapping, and b12x MLA."""
        w = self.weights
        dev = x_norm.device
        total_rows = int(x_norm.shape[0])
        if not self._can_use_fused_draft_tail(total_rows, k_sel):
            raise RuntimeError(
                f"PreparedGlobalKVTap fused small-M path unavailable for rows={total_rows}, k_sel={k_sel} "
                f"(prepared mla_rows={self._mla_rows}, mla_k_sel={self._mla_k_sel}, fused={self._use_fused_small_m})"
            )
        if use_state_table and state_rows is None:
            raise ValueError("GlobalKVTap requires state_rows when using index_table")
        m_len = total_rows // batch
        if m_len * batch != total_rows:
            raise ValueError(f"GlobalKVTap rows ({total_rows}) must be divisible by batch ({batch})")

        x_norm_c = x_norm.contiguous()
        pos_c = positions.to(torch.int64).contiguous()
        pt_c = page_table.contiguous()
        idx_c = index_src if index_src.stride(1) == 1 else index_src.contiguous()
        starts_c = starts.to(torch.int64).contiguous()
        srows_c = state_rows.to(torch.int64).contiguous() if use_state_table else starts_c
        has_mem_cap = bool(use_state_table and index_memory_capacity is not None)
        mem_cap_c = index_memory_capacity if has_mem_cap else starts_c
        min_row = 0 if (not use_state_table or index_allow_zero) else 1

        phys_slots = torch.empty((total_rows, k_sel), dtype=torch.int32, device=dev)
        idx_lens = torch.empty((total_rows,), dtype=torch.int32, device=dev)
        angles = torch.empty((total_rows, 64), dtype=torch.float32, device=dev)
        bk = max(16, triton.next_power_of_2(k_sel))

        if self._has_aux_stream:
            _start_global_kv_tap_map_slots(
                idx_c,
                srows_c,
                mem_cap_c,
                pt_c,
                starts_c,
                pos_c,
                self.frequencies,
                phys_slots,
                idx_lens,
                angles,
                int(self.latent_page.shape[0]),
                m_len,
                k_sel,
                self.page_size,
                use_state_table,
                min_row,
                has_mem_cap,
                self._aux_stream_handle,
            )
            anchor = x_norm_c if (order_anchor is None or order_anchor is x_norm) else order_anchor
            order_barrier(anchor, [phys_slots, idx_lens, angles])
        else:
            torch.library.wrap_triton(_global_kv_tap_map_slots_table_kernel)[(batch,)](
                idx_c,
                srows_c,
                mem_cap_c,
                pt_c,
                starts_c,
                pos_c,
                self.frequencies,
                phys_slots,
                idx_lens,
                angles,
                idx_c.stride(0),
                pt_c.stride(0),
                int(idx_c.shape[0]),
                int(self.latent_page.shape[0]),
                int(pt_c.shape[1]),
                M=m_len,
                K_SEL=k_sel,
                BK=bk,
                PAGE_SIZE=self.page_size,
                USE_STATE_TABLE=use_state_table,
                MIN_ROW=min_row,
                HAS_MEM_CAP=has_mem_cap,
                num_warps=4 if bk >= 256 else 1,
            )

        block_m = 16
        m_tiles = triton.cdiv(total_rows, block_m)
        sk_q = self._q_down_split_k
        bn_q = 32 if self.q_rank >= 32 else self.q_rank
        q_part = torch.empty((sk_q, total_rows, self.q_rank), dtype=torch.float32, device=dev)
        torch.library.wrap_triton(_global_kv_tap_q_down_splitk_kernel)[
            (triton.cdiv(self.q_rank, bn_q), sk_q, m_tiles)
        ](
            x_norm_c,
            w.q_down,
            q_part,
            M=total_rows,
            N=self.q_rank,
            K=self.dim,
            BLOCK_M=block_m,
            BLOCK_N=bn_q,
            BLOCK_K=128,
            SPLIT_K=sk_q,
            num_warps=4,
            num_stages=3,
        )

        q_low = torch.empty((total_rows, self.q_rank), dtype=torch.bfloat16, device=dev)
        torch.library.wrap_triton(_global_kv_tap_reduce_q_norm_kernel)[(total_rows,)](
            q_part,
            w.q_norm,
            q_low,
            M=total_rows,
            Q_RANK=self.q_rank,
            SPLIT_K=sk_q,
            EPS=self.eps,
            num_warps=4,
        )

        q = torch.empty((total_rows, self.num_heads, self.head_dim), dtype=torch.bfloat16, device=dev)
        bk_qup = min(256, self.q_rank)
        torch.library.wrap_triton(_global_kv_tap_q_up_rope_kernel)[(self.num_heads * (self.head_dim // 64), m_tiles)](
            q_low,
            w.q_up,
            pos_c,
            self.frequencies,
            q,
            M=total_rows,
            Q_RANK=self.q_rank,
            NUM_HEADS=self.num_heads,
            HEAD_DIM=self.head_dim,
            BLOCK_M=block_m,
            BLOCK_N=64,
            BLOCK_K=bk_qup,
            num_warps=4,
            num_stages=2,
        )

        if self._has_aux_stream:
            _join_global_kv_tap_map_slots(
                q,
                idx_c,
                srows_c,
                mem_cap_c,
                pt_c,
                starts_c,
                pos_c,
                phys_slots,
                idx_lens,
                angles,
                self._aux_stream_handle,
            )

        swa_indices = torch.empty((total_rows, 0), dtype=torch.int32, device=dev)
        attended = self._mla(
            q,
            swa_indices,
            self._swa_lengths,
            indexed_indices=phys_slots,
            indexed_lengths=idx_lens,
        )

        num_o_splits = self.num_heads * 2
        bn_od = 64 if self.o_rank >= 64 else self.o_rank
        o_part = torch.empty((num_o_splits, total_rows, self.o_rank), dtype=torch.float32, device=dev)
        torch.library.wrap_triton(_global_kv_tap_o_down_inv_rope_splitk_kernel)[
            (triton.cdiv(self.o_rank, bn_od), num_o_splits, m_tiles)
        ](
            attended,
            w.o_down,
            angles,
            o_part,
            M=total_rows,
            O_RANK=self.o_rank,
            NUM_HEADS=self.num_heads,
            HEAD_DIM=self.head_dim,
            BLOCK_M=block_m,
            BLOCK_N=bn_od,
            num_warps=4,
            num_stages=3,
        )

        o_low = torch.empty((total_rows, self.o_rank), dtype=torch.bfloat16, device=dev)
        bn_red = 32 if self.o_rank >= 32 else self.o_rank
        torch.library.wrap_triton(_global_kv_tap_reduce_o_low_kernel)[
            (total_rows, triton.cdiv(self.o_rank, bn_red))
        ](
            o_part,
            o_low,
            M=total_rows,
            O_RANK=self.o_rank,
            NUM_SPLITS=num_o_splits,
            SPLITS_PAD=triton.next_power_of_2(num_o_splits),
            BLOCK_N=bn_red,
            num_warps=4,
        )

        inject_4lane = residual_4lane is not None
        add_res = (residual_add is not None) and not inject_4lane
        emit_ss = add_res and draft_norm_weight is not None
        bn_ou = 64
        num_ss = self.dim // bn_ou
        if inject_4lane:
            head_out = torch.empty((total_rows, 4, self.dim), dtype=torch.bfloat16, device=dev)
            res_src = residual_4lane.contiguous()
        else:
            head_out = torch.empty((total_rows, self.dim), dtype=torch.bfloat16, device=dev)
            res_src = (
                residual_add.contiguous()
                if add_res
                else torch.empty((1,), dtype=torch.bfloat16, device=dev)
            )
        ss_part = (
            torch.empty((total_rows, num_ss), dtype=torch.float32, device=dev)
            if emit_ss
            else torch.empty((1,), dtype=torch.float32, device=dev)
        )
        bk_oup = min(256, self.o_rank)
        torch.library.wrap_triton(_global_kv_tap_o_up_epilogue_kernel)[(num_ss, m_tiles)](
            o_low,
            w.o_up,
            res_src,
            head_out,
            ss_part,
            M=total_rows,
            O_RANK=self.o_rank,
            DIM=self.dim,
            BLOCK_M=block_m,
            BLOCK_N=bn_ou,
            BLOCK_K=bk_oup,
            ADD_RESIDUAL=add_res,
            EMIT_SS=emit_ss,
            INJECT_4LANE=inject_4lane,
            num_warps=4,
            num_stages=2,
        )

        if not emit_ss:
            return head_out

        hidden = torch.empty((total_rows, self.dim), dtype=torch.bfloat16, device=dev)
        chunk = 256
        torch.library.wrap_triton(_draft_final_rmsnorm_from_ss_kernel)[(total_rows, triton.cdiv(self.dim, chunk))](
            head_out,
            draft_norm_weight.contiguous(),
            ss_part,
            hidden,
            D=self.dim,
            NUM_SS=num_ss,
            SS_PAD=triton.next_power_of_2(num_ss),
            CHUNK=chunk,
            EPS=self.eps,
            num_warps=4,
        )
        return head_out, hidden

    def forward_fused_draft_tail(
        self,
        residual: torch.Tensor,
        mix: torch.Tensor,
        *,
        draft_norm_weight: torch.Tensor,
        positions: torch.Tensor,
        starts: torch.Tensor,
        page_table: torch.Tensor,
        selected_indices: torch.Tensor | None = None,
        index_table: torch.Tensor | None = None,
        state_rows: torch.Tensor | None = None,
        index_memory_capacity: torch.Tensor | None = None,
        index_allow_zero: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse 4-stream mHC collapse, ``GlobalKVTap``, residual addition, and final draft RMSNorm."""
        w = self.weights
        index_src, use_state_table = self._resolve_index_source(selected_indices, index_table, state_rows)
        batch = int(starts.numel())
        total_rows = int(residual.shape[0])
        k_sel = int(index_src.shape[1])
        if total_rows == 0:
            return (
                torch.empty((0, self.dim), dtype=torch.bfloat16, device=residual.device),
                torch.empty((0, self.dim), dtype=torch.bfloat16, device=residual.device),
            )
        head_in, x_norm = _draft_collapse_and_rmsnorm(
            residual,
            mix,
            w.in_norm,
            self.eps,
            positions=positions,
        )
        if k_sel == 0 or batch == 0:
            hidden = (
                _fast_rmsnorm_cuda(head_in, draft_norm_weight, self.eps)
                if head_in.is_cuda
                else F.rms_norm(head_in.float(), (self.dim,), draft_norm_weight.float(), self.eps).to(head_in.dtype)
            )
            return head_in, hidden
        if residual.is_cuda and self._can_use_fused_draft_tail(total_rows, k_sel):
            return self._forward_b12x_mla_fused(
                x_norm,
                positions=positions,
                starts=starts,
                page_table=page_table,
                index_src=index_src,
                state_rows=state_rows,
                use_state_table=use_state_table,
                batch=batch,
                k_sel=k_sel,
                residual_add=head_in,
                draft_norm_weight=draft_norm_weight,
                order_anchor=x_norm,
                index_memory_capacity=index_memory_capacity,
                index_allow_zero=index_allow_zero,
            )
        kv_idx = (
            self._gather_index_table(
                index_table, state_rows, memory_capacity=index_memory_capacity, allow_zero=index_allow_zero
            )
            if use_state_table
            else selected_indices
        )
        delta = self._forward_delta_from_x_norm(
            x_norm,
            positions=positions,
            starts=starts,
            page_table=page_table,
            selected_indices=kv_idx,
        )
        head_out = (head_in.float() + delta.float()).to(head_in.dtype)
        hidden = (
            _fast_rmsnorm_cuda(head_out, draft_norm_weight, self.eps)
            if head_out.is_cuda
            else F.rms_norm(head_out.float(), (self.dim,), draft_norm_weight.float(), self.eps).to(head_out.dtype)
        )
        return head_out, hidden

    def forward_pre_ffn_4lane(
        self,
        x_norm: torch.Tensor,
        residual_4lane: torch.Tensor,
        *,
        positions: torch.Tensor,
        starts: torch.Tensor,
        page_table: torch.Tensor,
        selected_indices: torch.Tensor | None = None,
        index_table: torch.Tensor | None = None,
        state_rows: torch.Tensor | None = None,
        index_memory_capacity: torch.Tensor | None = None,
        index_allow_zero: bool = True,
    ) -> torch.Tensor:
        """Apply pre-normalized ``GlobalKVTap`` and inject ``delta`` into all 4 mHC residual lanes."""
        index_src, use_state_table = self._resolve_index_source(selected_indices, index_table, state_rows)
        batch = int(starts.numel())
        total_rows = int(x_norm.shape[0])
        k_sel = int(index_src.shape[1])
        if k_sel == 0 or batch == 0 or total_rows == 0:
            return residual_4lane
        if (
            x_norm.is_cuda
            and residual_4lane.is_cuda
            and self._can_use_fused_draft_tail(total_rows, k_sel)
        ):
            return self._forward_b12x_mla_fused(
                x_norm,
                positions=positions,
                starts=starts,
                page_table=page_table,
                index_src=index_src,
                state_rows=state_rows,
                use_state_table=use_state_table,
                batch=batch,
                k_sel=k_sel,
                residual_4lane=residual_4lane,
                order_anchor=x_norm,
                index_memory_capacity=index_memory_capacity,
                index_allow_zero=index_allow_zero,
            )
        kv_idx = (
            self._gather_index_table(
                index_table, state_rows, memory_capacity=index_memory_capacity, allow_zero=index_allow_zero
            )
            if use_state_table
            else selected_indices
        )
        delta = self._forward_delta_from_x_norm(
            x_norm,
            positions=positions,
            starts=starts,
            page_table=page_table,
            selected_indices=kv_idx,
        )
        return (residual_4lane.float() + delta.float().unsqueeze(1)).to(residual_4lane.dtype)

    def _forward_delta_from_x_norm(
        self,
        x_norm: torch.Tensor,
        *,
        positions: torch.Tensor,
        starts: torch.Tensor,
        page_table: torch.Tensor,
        selected_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ``GlobalKVTap`` delta from pre-normalized ``x_norm [B*M, dim]``."""
        batch, k_sel = int(selected_indices.shape[0]), int(selected_indices.shape[1])
        total_rows = int(x_norm.shape[0])
        if k_sel == 0 or batch == 0 or total_rows == 0:
            return torch.zeros_like(x_norm)
        if (
            self._mla is not None
            and x_norm.is_cuda
            and total_rows == self._mla_rows
            and k_sel == self._mla_k_sel
        ):
            return self._forward_b12x_mla(
                x_norm,
                positions=positions,
                starts=starts,
                page_table=page_table,
                selected_indices=selected_indices,
                pre_normed=True,
            )
        kv, kv_valid = self._gather_dequantized_kv(
            page_table=page_table,
            selected_indices=selected_indices,
            starts=starts,
            device=x_norm.device,
        )
        return self.forward_with_dequantized_kv(
            x_norm,
            positions=positions,
            kv=kv,
            kv_valid=kv_valid,
            pre_normed=True,
        )

    def _forward_b12x_mla(
        self,
        hidden: torch.Tensor,
        *,
        positions: torch.Tensor,
        starts: torch.Tensor,
        page_table: torch.Tensor,
        selected_indices: torch.Tensor,
        pre_normed: bool = False,
    ) -> torch.Tensor:
        w = self.weights
        batch, k_sel = int(selected_indices.shape[0]), int(selected_indices.shape[1])
        total_rows = int(hidden.shape[0])
        m_len = total_rows // batch
        if m_len * batch != total_rows:
            raise ValueError(f"GlobalKVTap rows ({total_rows}) must be divisible by batch ({batch})")

        x = hidden.contiguous()
        pos_c = positions.to(torch.int64).contiguous()
        if pre_normed:
            x_norm = torch.where((pos_c >= 0).unsqueeze(-1), x, torch.zeros_like(x))
        else:
            x_norm = self._rmsnorm(x, w.in_norm, self._in_norm_block, positions=pos_c)
        if self._use_fused_small_m:
            return self._forward_b12x_mla_fused(
                x_norm,
                positions=pos_c,
                starts=starts,
                page_table=page_table,
                index_src=selected_indices,
                state_rows=None,
                use_state_table=False,
                batch=batch,
                k_sel=k_sel,
                order_anchor=x_norm,
            )

        pt_c = page_table.contiguous()
        idx_c = selected_indices.contiguous()
        starts_c = starts.to(torch.int64).contiguous()

        q_low = self._rmsnorm(F.linear(x_norm, w.q_down), w.q_norm, self._q_norm_block)
        q = F.linear(q_low, w.q_up).view(total_rows, self.num_heads, self.head_dim)

        phys_slots = torch.empty((total_rows, k_sel), dtype=torch.int32, device=hidden.device)
        idx_lens = torch.empty((total_rows,), dtype=torch.int32, device=hidden.device)
        angles = torch.empty((total_rows, 64), dtype=torch.float32, device=hidden.device)
        bk = max(16, triton.next_power_of_2(k_sel))

        if self._mla_fused_q_rope:
            torch.library.wrap_triton(_global_kv_tap_map_slots_table_kernel)[(batch,)](
                idx_c,
                starts_c,
                starts_c,
                pt_c,
                starts_c,
                pos_c,
                self.frequencies,
                phys_slots,
                idx_lens,
                angles,
                idx_c.stride(0),
                pt_c.stride(0),
                int(idx_c.shape[0]),
                int(self.latent_page.shape[0]),
                int(pt_c.shape[1]),
                M=m_len,
                K_SEL=k_sel,
                BK=bk,
                PAGE_SIZE=self.page_size,
                USE_STATE_TABLE=False,
                MIN_ROW=0,
                HAS_MEM_CAP=False,
                num_warps=4 if bk >= 256 else 1,
            )
            attended = self._mla(
                q,
                self._swa_indices,
                self._swa_lengths,
                indexed_indices=phys_slots,
                indexed_lengths=idx_lens,
                q_angles=angles,
            )
        else:
            torch.library.wrap_triton(_global_kv_tap_map_slots_q_rope_kernel)[(batch, m_len)](
                pt_c,
                idx_c,
                starts_c,
                pos_c,
                self.frequencies,
                q,
                phys_slots,
                idx_lens,
                angles,
                pt_c.stride(0),
                idx_c.stride(0),
                q.stride(0),
                q.stride(1),
                int(self.latent_page.shape[0]),
                int(pt_c.shape[1]),
                M=m_len,
                HEADS=self.num_heads,
                OFFSET=self.head_dim - 64,
                K_SEL=k_sel,
                BK=bk,
                PAGE_SIZE=self.page_size,
                num_warps=4 if bk >= 256 else 1,
            )
            swa_indices = (
                self._swa_indices
                if self._swa_indices is not None
                else torch.empty((total_rows, 0), dtype=torch.int32, device=hidden.device)
            )
            attended = self._mla(
                q,
                swa_indices,
                self._swa_lengths,
                indexed_indices=phys_slots,
                indexed_lengths=idx_lens,
            )

        self._apply_compressed_rope_angles(attended, angles, inverse=True)
        o_low = F.linear(attended.reshape(total_rows, self.num_heads * self.head_dim), w.o_down)
        return F.linear(o_low, w.o_up)

    def __call__(
        self,
        hidden: torch.Tensor,
        *,
        positions: torch.Tensor,
        starts: torch.Tensor,
        page_table: torch.Tensor,
        selected_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Gather global KV records at ``selected_indices`` and return ``[B*M, dim]`` delta."""
        batch, k_sel = int(selected_indices.shape[0]), int(selected_indices.shape[1])
        total_rows = int(hidden.shape[0])
        if k_sel == 0 or batch == 0 or total_rows == 0:
            return torch.zeros_like(hidden)
        if (
            self._mla is not None
            and hidden.is_cuda
            and total_rows == self._mla_rows
            and k_sel == self._mla_k_sel
        ):
            return self._forward_b12x_mla(
                hidden,
                positions=positions,
                starts=starts,
                page_table=page_table,
                selected_indices=selected_indices,
            )
        kv, kv_valid = self._gather_dequantized_kv(
            page_table=page_table,
            selected_indices=selected_indices,
            starts=starts,
            device=hidden.device,
        )
        return self.forward_with_dequantized_kv(hidden, positions=positions, kv=kv, kv_valid=kv_valid)


dequantize_dsv41_global_kv_cpu = dequantize_packed_global_kv_cpu

__all__ = [
    "PreparedGlobalKVTap",
    "dequantize_packed_global_kv_cpu",
    "dequantize_dsv41_global_kv_cpu",
]
