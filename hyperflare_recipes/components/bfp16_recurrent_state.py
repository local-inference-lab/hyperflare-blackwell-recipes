# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stateless row-wise 1xD block-floating-point int16 recurrent state compression.

Stores each recurrent state matrix row of length ``head_dim`` (typically 128) as
a contiguous ``int16`` mantissa array (15-bit signed precision) paired with one
``float32`` scale per row:

- Footprint: ``2 + 4 / head_dim`` bytes/element (``2.03125`` B/elem at
  ``head_dim = 128``, a 49.2% reduction relative to FP32 recurrent state).
- Layout: caller-owned ``mantissa`` of shape ``(slots, value_heads, head_dim, head_dim)``
  and ``scales`` of shape ``(slots, value_heads, head_dim)``, with slot ``0``
  reserved as the null index and caller-owned FP32 ``staging`` of
  ``2 * max_seqs + 1`` slots for chunked prefill unpack/pack boundaries.
- Scope: model-agnostic across Gated DeltaNet and linear-attention layers with
  power-of-two ``head_dim >= 4`` and ``value_heads % key_heads == 0``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:  # pragma: no cover - CPU-only test environments without Triton
    triton = None
    tl = None
    libdevice = None


@dataclass(frozen=True)
class Bfp16RecurrentStateSpec:
    """Tensor layout specification for one layer of BFP16-Row recurrent state."""

    value_heads: int
    head_dim: int = 128

    def __post_init__(self) -> None:
        if type(self.value_heads) is not int or self.value_heads < 1:
            raise ValueError("value_heads must be a positive integer")
        if type(self.head_dim) is not int or self.head_dim < 4 or (self.head_dim & (self.head_dim - 1)) != 0:
            raise ValueError("head_dim must be a power-of-two integer >= 4")

    @property
    def mantissa_shape(self) -> tuple[int, int, int]:
        return (self.value_heads, self.head_dim, self.head_dim)

    @property
    def scale_shape(self) -> tuple[int, int]:
        return (self.value_heads, self.head_dim)

    @property
    def bytes_per_element(self) -> float:
        return 2.0 + 4.0 / float(self.head_dim)

    @property
    def bytes_per_slot(self) -> int:
        return self.value_heads * self.head_dim * (self.head_dim * 2 + 4)

    def staging_slots(self, max_seqs: int) -> int:
        """Return FP32 prefill staging slot count (slot 0 null, 1..N initial/final, N+1..2N checkpoint)."""
        if type(max_seqs) is not int or max_seqs < 1:
            raise ValueError("max_seqs must be a positive integer")
        return 2 * max_seqs + 1

    def staging_shape(self, max_seqs: int) -> tuple[int, int, int, int]:
        """Return caller-owned FP32 prefill staging shape for ``max_seqs`` concurrent sequences."""
        return (self.staging_slots(max_seqs), self.value_heads, self.head_dim, self.head_dim)


def quantize_bfp16_row(state: torch.Tensor, eps: float = 1.0e-12) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last dimension of ``state`` into ``(int16_mantissa, fp32_row_scale)``."""
    if state.ndim < 1 or state.shape[-1] < 1:
        raise ValueError("state must have at least one non-empty dimension")
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    s_f32 = state.to(torch.float32)
    row_max = s_f32.abs().amax(dim=-1)
    scale = (row_max / 32767.0).clamp(min=eps)
    mantissa = torch.round(s_f32 / scale.unsqueeze(-1)).clamp(-32767.0, 32767.0).to(torch.int16)
    return mantissa, scale


def dequantize_bfp16_row(mantissa: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Reconstruct FP32 recurrent state from ``(int16_mantissa, fp32_row_scale)``."""
    if mantissa.ndim < 1 or scale.shape != mantissa.shape[:-1]:
        raise ValueError("scale shape must match mantissa.shape[:-1]")
    return mantissa.to(torch.float32) * scale.to(torch.float32).unsqueeze(-1)


def _validate_bfp16_pool(mantissa: torch.Tensor, scales: torch.Tensor) -> tuple[int, int, int]:
    if mantissa.device.type != "cuda":
        raise ValueError("BFP16-Row GPU kernels require CUDA tensors")
    if mantissa.ndim != 4 or mantissa.dtype != torch.int16:
        raise ValueError("mantissa requires 4D int16 (slots, value_heads, head_dim, head_dim) storage")
    slots, value_heads, d0, head_dim = mantissa.shape
    if slots < 1 or value_heads < 1 or d0 != head_dim or head_dim < 4 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError("mantissa requires square power-of-two head_dim >= 4 and positive slots/value_heads")
    if not mantissa[0].is_contiguous():
        raise ValueError("each mantissa slot slice must be contiguous")
    if (
        scales.shape != (slots, value_heads, head_dim)
        or scales.dtype != torch.float32
        or scales.device != mantissa.device
        or not scales[0].is_contiguous()
    ):
        raise ValueError("scales requires float32 (slots, value_heads, head_dim) storage matching mantissa")
    return slots, value_heads, head_dim


if triton is not None:

    @triton.jit
    def _bfp16_unpack_kernel(
        mantissa_ptr,
        scale_ptr,
        staging_ptr,
        init_idx_ptr,
        final_idx_ptr,
        ckpt_idx_ptr,
        local_init_ptr,
        local_final_ptr,
        local_ckpt_ptr,
        num_seqs_ptr,
        mantissa_stride,
        scale_stride,
        MAX_SEQS: tl.constexpr,
        ROW_ELEMS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_b = tl.program_id(1)
        n_seqs = tl.load(num_seqs_ptr)
        if pid_b == 0:
            if pid_s < n_seqs:
                init_i = tl.load(init_idx_ptr + pid_s)
                fin_i = tl.load(final_idx_ptr + pid_s)
                ck_i = tl.load(ckpt_idx_ptr + pid_s)
                tl.store(local_init_ptr + pid_s, tl.where(init_i > 0, pid_s + 1, 0).to(tl.int64))
                tl.store(local_final_ptr + pid_s, tl.where(fin_i > 0, pid_s + 1, 0).to(tl.int64))
                tl.store(
                    local_ckpt_ptr + pid_s,
                    tl.where(ck_i > 0, MAX_SEQS + 1 + pid_s, 0).to(tl.int64),
                )
            else:
                tl.store(local_init_ptr + pid_s, tl.full((), 0, dtype=tl.int64))
                tl.store(local_final_ptr + pid_s, tl.full((), 0, dtype=tl.int64))
                tl.store(local_ckpt_ptr + pid_s, tl.full((), 0, dtype=tl.int64))
        if pid_s >= n_seqs:
            return
        src_slot = tl.load(init_idx_ptr + pid_s).to(tl.int64)
        # Fresh prefills read the permanently zero null slot (local_init == 0); skip redundant zero writes.
        if src_slot <= 0:
            return
        dst_slot = (pid_s + 1).to(tl.int64)
        ROWS_B: tl.constexpr = BLOCK // HEAD_DIM
        row_i = pid_b * ROWS_B + tl.arange(0, ROWS_B)
        col_i = tl.arange(0, HEAD_DIM)
        offs = row_i[:, None] * HEAD_DIM + col_i[None, :]
        mask_e = offs < ROW_ELEMS
        mask_r = (row_i * HEAD_DIM) < ROW_ELEMS
        sc = tl.load(scale_ptr + src_slot * scale_stride + row_i, mask=mask_r, other=0.0).to(tl.float32)
        q16 = tl.load(mantissa_ptr + src_slot * mantissa_stride + offs, mask=mask_e, other=0).to(tl.float32)
        tl.store(staging_ptr + dst_slot * ROW_ELEMS + offs, q16 * sc[:, None], mask=mask_e)

    @triton.jit
    def _bfp16_pack_kernel(
        staging_ptr,
        mantissa_ptr,
        scale_ptr,
        final_idx_ptr,
        ckpt_idx_ptr,
        num_seqs_ptr,
        mantissa_stride,
        scale_stride,
        MAX_SEQS: tl.constexpr,
        ROW_ELEMS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        if pid_s >= tl.load(num_seqs_ptr):
            return
        pid_b = tl.program_id(1)
        ROWS_B: tl.constexpr = BLOCK // HEAD_DIM
        row_i = pid_b * ROWS_B + tl.arange(0, ROWS_B)
        col_i = tl.arange(0, HEAD_DIM)
        offs = row_i[:, None] * HEAD_DIM + col_i[None, :]
        mask_e = offs < ROW_ELEMS
        mask_r = (row_i * HEAD_DIM) < ROW_ELEMS

        fin_slot = tl.load(final_idx_ptr + pid_s).to(tl.int64)
        if fin_slot > 0:
            src_fin = (pid_s + 1).to(tl.int64)
            val = tl.load(staging_ptr + src_fin * ROW_ELEMS + offs, mask=mask_e, other=0.0)
            sc = tl.maximum(tl.max(tl.abs(val), axis=1) / 32767.0, 1.0e-12)
            tl.store(
                mantissa_ptr + fin_slot * mantissa_stride + offs,
                libdevice.rint(val / sc[:, None]).to(tl.int16),
                mask=mask_e,
            )
            tl.store(scale_ptr + fin_slot * scale_stride + row_i, sc, mask=mask_r)

        ck_slot = tl.load(ckpt_idx_ptr + pid_s).to(tl.int64)
        if ck_slot > 0:
            src_ck = (MAX_SEQS + 1 + pid_s).to(tl.int64)
            val = tl.load(staging_ptr + src_ck * ROW_ELEMS + offs, mask=mask_e, other=0.0)
            sc = tl.maximum(tl.max(tl.abs(val), axis=1) / 32767.0, 1.0e-12)
            tl.store(
                mantissa_ptr + ck_slot * mantissa_stride + offs,
                libdevice.rint(val / sc[:, None]).to(tl.int16),
                mask=mask_e,
            )
            tl.store(scale_ptr + ck_slot * scale_stride + row_i, sc, mask=mask_r)

    @triton.jit
    def _bfp16_gdn_decode_fused_kernel(
        qkv_ptr,
        a_ptr,
        b_ptr,
        z_ptr,
        alog_ptr,
        dt_bias_ptr,
        norm_w_ptr,
        mantissa_ptr,
        scale_ptr,
        query_start_ptr,
        accepted_ptr,
        state_idx_ptr,
        num_seqs_ptr,
        out_gated_ptr,
        eps,
        scale,
        mantissa_stride,
        scale_stride,
        qkv_stride,
        a_stride,
        b_stride,
        z_tok_stride,
        slot_stride,
        COLS: tl.constexpr,
        KEY_HEADS: tl.constexpr,
        VALUE_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Fused single-kernel BFP16-Row Gated DeltaNet decode and SiLU-gated RMSNorm."""
        pid_s = tl.program_id(0)
        if pid_s >= tl.load(num_seqs_ptr):
            return
        t_start = tl.load(query_start_ptr + pid_s)
        t_end = tl.load(query_start_ptr + pid_s + 1)
        if t_end <= t_start:
            return
        acc_n = tl.load(accepted_ptr + pid_s)
        src_col = tl.minimum(tl.maximum(acc_n - 1, 0), COLS - 1)
        src_slot = tl.load(state_idx_ptr + pid_s * slot_stride + src_col).to(tl.int64)
        if src_slot <= 0:
            return

        pid_hv = tl.program_id(1)
        group_size: tl.constexpr = VALUE_HEADS // KEY_HEADS
        pid_hk = pid_hv // group_size
        offs_k = tl.arange(0, HEAD_DIM)
        head_off = pid_hv * (HEAD_DIM * HEAD_DIM)
        alog = tl.load(alog_ptr + pid_hv).to(tl.float32)
        dt_b = tl.load(dt_bias_ptr + pid_hv).to(tl.float32)
        neg_exp_alog = -tl.exp(alog)

        tile: tl.constexpr = HEAD_DIM // 4
        o0 = tl.arange(0, tile)
        o1 = o0 + tile
        o2 = o0 + 2 * tile
        o3 = o0 + 3 * tile

        s_hi = mantissa_ptr + src_slot * mantissa_stride + head_off
        s_sc = scale_ptr + src_slot * scale_stride + pid_hv * HEAD_DIM
        s0 = tl.load(s_hi + o0[:, None] * HEAD_DIM + offs_k[None, :]).to(tl.float32) * tl.load(s_sc + o0).to(tl.float32)[:, None]
        s1 = tl.load(s_hi + o1[:, None] * HEAD_DIM + offs_k[None, :]).to(tl.float32) * tl.load(s_sc + o1).to(tl.float32)[:, None]
        s2 = tl.load(s_hi + o2[:, None] * HEAD_DIM + offs_k[None, :]).to(tl.float32) * tl.load(s_sc + o2).to(tl.float32)[:, None]
        s3 = tl.load(s_hi + o3[:, None] * HEAD_DIM + offs_k[None, :]).to(tl.float32) * tl.load(s_sc + o3).to(tl.float32)[:, None]

        nw0 = tl.load(norm_w_ptr + o0).to(tl.float32)
        nw1 = tl.load(norm_w_ptr + o1).to(tl.float32)
        nw2 = tl.load(norm_w_ptr + o2).to(tl.float32)
        nw3 = tl.load(norm_w_ptr + o3).to(tl.float32)

        n_tok = t_end - t_start
        for step in range(n_tok):
            tok = t_start + step
            qkv_base = tok * qkv_stride
            q_raw = tl.load(qkv_ptr + qkv_base + pid_hk * HEAD_DIM + offs_k).to(tl.float32)
            k_raw = tl.load(qkv_ptr + qkv_base + (KEY_HEADS + pid_hk) * HEAD_DIM + offs_k).to(tl.float32)
            q = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1.0e-6) * scale
            k = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1.0e-6)

            a_val = tl.load(a_ptr + tok * a_stride + pid_hv).to(tl.float32)
            b_val = tl.load(b_ptr + tok * b_stride + pid_hv).to(tl.float32)
            x_sp = a_val + dt_b
            sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
            alpha = tl.exp(neg_exp_alog * sp)
            beta = tl.sigmoid(b_val)

            v_base = qkv_ptr + qkv_base + (2 * KEY_HEADS + pid_hv) * HEAD_DIM
            v0 = tl.load(v_base + o0).to(tl.float32)
            v1 = tl.load(v_base + o1).to(tl.float32)
            v2 = tl.load(v_base + o2).to(tl.float32)
            v3 = tl.load(v_base + o3).to(tl.float32)

            s0 = s0 * alpha
            s0 = s0 + (beta * (v0 - tl.sum(s0 * k[None, :], axis=1)))[:, None] * k[None, :]
            r0 = tl.sum(s0 * q[None, :], axis=1)
            s1 = s1 * alpha
            s1 = s1 + (beta * (v1 - tl.sum(s1 * k[None, :], axis=1)))[:, None] * k[None, :]
            r1 = tl.sum(s1 * q[None, :], axis=1)
            s2 = s2 * alpha
            s2 = s2 + (beta * (v2 - tl.sum(s2 * k[None, :], axis=1)))[:, None] * k[None, :]
            r2 = tl.sum(s2 * q[None, :], axis=1)
            s3 = s3 * alpha
            s3 = s3 + (beta * (v3 - tl.sum(s3 * k[None, :], axis=1)))[:, None] * k[None, :]
            r3 = tl.sum(s3 * q[None, :], axis=1)

            ss = tl.sum(r0 * r0, axis=0) + tl.sum(r1 * r1, axis=0) + tl.sum(r2 * r2, axis=0) + tl.sum(r3 * r3, axis=0)
            inv_rms = tl.rsqrt(ss / HEAD_DIM + eps)
            z_base = z_ptr + tok * z_tok_stride + pid_hv * HEAD_DIM
            out_base = out_gated_ptr + (tok * VALUE_HEADS + pid_hv) * HEAD_DIM
            z0 = tl.load(z_base + o0).to(tl.float32)
            tl.store(out_base + o0, ((r0 * inv_rms * nw0) * (z0 * tl.sigmoid(z0))).to(tl.bfloat16))
            z1 = tl.load(z_base + o1).to(tl.float32)
            tl.store(out_base + o1, ((r1 * inv_rms * nw1) * (z1 * tl.sigmoid(z1))).to(tl.bfloat16))
            z2 = tl.load(z_base + o2).to(tl.float32)
            tl.store(out_base + o2, ((r2 * inv_rms * nw2) * (z2 * tl.sigmoid(z2))).to(tl.bfloat16))
            z3 = tl.load(z_base + o3).to(tl.float32)
            tl.store(out_base + o3, ((r3 * inv_rms * nw3) * (z3 * tl.sigmoid(z3))).to(tl.bfloat16))

            dst_slot = tl.load(state_idx_ptr + pid_s * slot_stride + step).to(tl.int64)
            if dst_slot > 0:
                d_hi = mantissa_ptr + dst_slot * mantissa_stride + head_off
                d_sc = scale_ptr + dst_slot * scale_stride + pid_hv * HEAD_DIM
                sc0 = tl.maximum(tl.max(tl.abs(s0), axis=1) / 32767.0, 1.0e-12)
                tl.store(d_hi + o0[:, None] * HEAD_DIM + offs_k[None, :], libdevice.rint(s0 / sc0[:, None]).to(tl.int16))
                tl.store(d_sc + o0, sc0)
                sc1 = tl.maximum(tl.max(tl.abs(s1), axis=1) / 32767.0, 1.0e-12)
                tl.store(d_hi + o1[:, None] * HEAD_DIM + offs_k[None, :], libdevice.rint(s1 / sc1[:, None]).to(tl.int16))
                tl.store(d_sc + o1, sc1)
                sc2 = tl.maximum(tl.max(tl.abs(s2), axis=1) / 32767.0, 1.0e-12)
                tl.store(d_hi + o2[:, None] * HEAD_DIM + offs_k[None, :], libdevice.rint(s2 / sc2[:, None]).to(tl.int16))
                tl.store(d_sc + o2, sc2)
                sc3 = tl.maximum(tl.max(tl.abs(s3), axis=1) / 32767.0, 1.0e-12)
                tl.store(d_hi + o3[:, None] * HEAD_DIM + offs_k[None, :], libdevice.rint(s3 / sc3[:, None]).to(tl.int16))
                tl.store(d_sc + o3, sc3)


def recurrent_bfp16_unpack(
    mantissa: torch.Tensor,
    scales: torch.Tensor,
    staging: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    local_init: torch.Tensor,
    local_final: torch.Tensor,
    local_ckpt: torch.Tensor,
    num_seqs: torch.Tensor,
) -> None:
    """Unpack active BFP16-Row recurrent slots into caller-owned FP32 prefill staging."""
    if triton is None:
        raise RuntimeError("Triton is required for GPU BFP16-Row recurrent unpack")
    _, value_heads, head_dim = _validate_bfp16_pool(mantissa, scales)
    dev = mantissa.device
    if initial_state_indices.ndim != 1 or initial_state_indices.shape[0] < 1:
        raise ValueError("initial_state_indices must be a non-empty 1D tensor")
    max_seqs = initial_state_indices.shape[0]
    row_elems = value_heads * head_dim * head_dim
    if (
        staging.dtype != torch.float32
        or staging.device != dev
        or not staging.is_contiguous()
        or staging.numel() < (2 * max_seqs + 1) * row_elems
    ):
        raise ValueError("staging requires contiguous float32 storage of at least (2 * max_seqs + 1) slots")
    for tensor, name in (
        (initial_state_indices, "initial_state_indices"),
        (final_state_indices, "final_state_indices"),
        (checkpoint_state_indices, "checkpoint_state_indices"),
        (local_init, "local_init"),
        (local_final, "local_final"),
        (local_ckpt, "local_ckpt"),
    ):
        if tensor.shape != (max_seqs,) or tensor.device != dev or not tensor.is_contiguous():
            raise ValueError(f"{name} requires contiguous ({max_seqs},) storage on {dev}")
    if num_seqs.numel() != 1 or num_seqs.device != dev:
        raise ValueError("num_seqs requires a 1-element tensor on mantissa.device")

    block = max(head_dim * 8, 1024)
    torch.library.wrap_triton(_bfp16_unpack_kernel)[(max_seqs, triton.cdiv(row_elems, block))](
        mantissa,
        scales,
        staging,
        initial_state_indices,
        final_state_indices,
        checkpoint_state_indices,
        local_init,
        local_final,
        local_ckpt,
        num_seqs,
        int(mantissa.stride(0)),
        int(scales.stride(0)),
        MAX_SEQS=max_seqs,
        ROW_ELEMS=row_elems,
        HEAD_DIM=head_dim,
        BLOCK=block,
        num_warps=4,
    )


def recurrent_bfp16_pack(
    staging: torch.Tensor,
    mantissa: torch.Tensor,
    scales: torch.Tensor,
    final_state_indices: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
) -> None:
    """Pack caller-owned FP32 prefill final and checkpoint states into BFP16-Row storage."""
    if triton is None:
        raise RuntimeError("Triton is required for GPU BFP16-Row recurrent pack")
    _, value_heads, head_dim = _validate_bfp16_pool(mantissa, scales)
    dev = mantissa.device
    if final_state_indices.ndim != 1 or final_state_indices.shape[0] < 1:
        raise ValueError("final_state_indices must be a non-empty 1D tensor")
    max_seqs = final_state_indices.shape[0]
    row_elems = value_heads * head_dim * head_dim
    if (
        staging.dtype != torch.float32
        or staging.device != dev
        or not staging.is_contiguous()
        or staging.numel() < (2 * max_seqs + 1) * row_elems
    ):
        raise ValueError("staging requires contiguous float32 storage of at least (2 * max_seqs + 1) slots")
    for tensor, name in (
        (final_state_indices, "final_state_indices"),
        (checkpoint_state_indices, "checkpoint_state_indices"),
    ):
        if tensor.shape != (max_seqs,) or tensor.device != dev or not tensor.is_contiguous():
            raise ValueError(f"{name} requires contiguous ({max_seqs},) storage on {dev}")
    if num_seqs.numel() != 1 or num_seqs.device != dev:
        raise ValueError("num_seqs requires a 1-element tensor on mantissa.device")

    block = max(head_dim * 8, 1024)
    torch.library.wrap_triton(_bfp16_pack_kernel)[(max_seqs, triton.cdiv(row_elems, block))](
        staging,
        mantissa,
        scales,
        final_state_indices,
        checkpoint_state_indices,
        num_seqs,
        int(mantissa.stride(0)),
        int(scales.stride(0)),
        MAX_SEQS=max_seqs,
        ROW_ELEMS=row_elems,
        HEAD_DIM=head_dim,
        BLOCK=block,
        num_warps=4,
    )


def recurrent_bfp16_decode(
    convolved: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    z: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    mantissa: torch.Tensor,
    scales: torch.Tensor,
    query_start_loc: torch.Tensor,
    accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    *,
    eps: float,
    scale: float,
    key_heads: int,
    value_heads: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run single-kernel fused BFP16-Row recurrent decode and SiLU-gated RMSNorm."""
    if triton is None:
        raise RuntimeError("Triton is required for GPU BFP16-Row recurrent decode")
    _, pool_value_heads, head_dim = _validate_bfp16_pool(mantissa, scales)
    if value_heads != pool_value_heads:
        raise ValueError(f"value_heads={value_heads} does not match mantissa value_heads={pool_value_heads}")
    if key_heads < 1 or value_heads % key_heads != 0:
        raise ValueError("value_heads must be a positive multiple of key_heads")
    dev = mantissa.device
    tokens = convolved.shape[0]
    expected_qkv = (2 * key_heads + value_heads) * head_dim
    if convolved.ndim != 2 or tokens < 1 or convolved.shape[1] != expected_qkv or convolved.stride(1) != 1 or convolved.device != dev:
        raise ValueError(f"convolved requires 2D row-contiguous (tokens, {expected_qkv}) storage on {dev}")
    for gate, name in ((a, "a"), (b, "b")):
        if gate.shape != (tokens, value_heads) or gate.stride(1) != 1 or gate.device != dev:
            raise ValueError(f"{name} requires 2D row-contiguous (tokens, {value_heads}) storage on {dev}")
    if z.ndim == 2:
        if z.shape != (tokens, value_heads * head_dim) or z.stride(1) != 1 or z.device != dev:
            raise ValueError(f"2D z requires row-contiguous (tokens, {value_heads * head_dim}) storage on {dev}")
        z_tok_stride = int(z.stride(0))
    elif z.ndim == 3:
        if z.shape != (tokens, value_heads, head_dim) or z.stride(2) != 1 or z.stride(1) != head_dim or z.device != dev:
            raise ValueError(f"3D z requires head-contiguous (tokens, {value_heads}, {head_dim}) storage on {dev}")
        z_tok_stride = int(z.stride(0))
    else:
        raise ValueError("z must be a 2D or 3D tensor")

    for vec, length, name in (
        (a_log, value_heads, "a_log"),
        (dt_bias, value_heads, "dt_bias"),
        (norm_weight, head_dim, "norm_weight"),
    ):
        if vec.shape != (length,) or vec.device != dev or not vec.is_contiguous():
            raise ValueError(f"{name} requires contiguous ({length},) storage on {dev}")

    if state_indices.ndim != 2 or state_indices.shape[0] < 1 or state_indices.shape[1] < 1 or state_indices.stride(1) != 1 or state_indices.device != dev:
        raise ValueError("state_indices requires 2D row-contiguous (max_seqs, cols) storage on mantissa.device")
    max_seqs = state_indices.shape[0]
    if query_start_loc.shape != (max_seqs + 1,) or query_start_loc.device != dev or not query_start_loc.is_contiguous():
        raise ValueError("query_start_loc requires contiguous (max_seqs + 1,) storage")
    if accepted_tokens.shape != (max_seqs,) or accepted_tokens.device != dev or not accepted_tokens.is_contiguous():
        raise ValueError("accepted_tokens requires contiguous (max_seqs,) storage")
    if num_seqs.numel() != 1 or num_seqs.device != dev:
        raise ValueError("num_seqs requires a 1-element tensor on mantissa.device")

    if out is None:
        out_gated = torch.empty((tokens, value_heads, head_dim), dtype=torch.bfloat16, device=dev)
        return_view = out_gated
    else:
        if (
            out.dtype != torch.bfloat16
            or out.device != dev
            or not out.is_contiguous()
            or out.shape not in ((tokens, value_heads, head_dim), (tokens, value_heads * head_dim))
        ):
            raise ValueError("out requires contiguous bfloat16 (tokens, value_heads, head_dim) or (tokens, value_heads * head_dim)")
        out_gated = out.view(tokens, value_heads, head_dim)
        return_view = out

    torch.library.wrap_triton(_bfp16_gdn_decode_fused_kernel)[(max_seqs, value_heads)](
        convolved,
        a,
        b,
        z,
        a_log,
        dt_bias,
        norm_weight,
        mantissa,
        scales,
        query_start_loc,
        accepted_tokens,
        state_indices,
        num_seqs,
        out_gated,
        eps,
        scale,
        int(mantissa.stride(0)),
        int(scales.stride(0)),
        int(convolved.stride(0)),
        int(a.stride(0)),
        int(b.stride(0)),
        z_tok_stride,
        int(state_indices.stride(0)),
        COLS=state_indices.shape[1],
        KEY_HEADS=key_heads,
        VALUE_HEADS=value_heads,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return return_view
