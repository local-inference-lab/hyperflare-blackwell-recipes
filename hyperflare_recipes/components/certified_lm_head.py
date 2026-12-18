# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Model-agnostic hardware-MXFP8 grammar-sparse and penalty-certified LM head.

Combines three exact output-projection mechanisms for an MXFP8 ``lm_head`` of
arbitrary vocabulary size ``V`` and hidden width ``D`` (a multiple of 256) on
SM100/SM103/SM120/SM121 GPUs:

1. **Zero-HBM grammar-bitmask tile skipping with hardware MXFP8 (`e4m3`):**
   Each 64-row vocabulary tile maps to two 32-bit words of the request grammar
   bitmask. When all active rows in the batch are grammar-constrained and both
   words are zero, the tile writes ``-inf`` without reading LM head weights
   from HBM. Active tiles compute exact MXFP8 dot products via
   ``tl.dot_scaled("e4m3")``.
2. **Lipschitz-certified MXFP4 screen with exact MXFP8 refinement:**
   Within the configured decode/verification batch regime (``B <= max_batch``,
   default 8), a persistent MXFP4 (``e2m1``) screening table paired with
   precomputed per-row L2 residual bounds ``rho[v]`` computes certified upper
   bounds ``z_up = z_hat + rho * ||h||_2``; the top-``k_cand`` shortlisted rows
   are refined against unmodified MXFP8 weights so shortlisted logits match
   exact MXFP8 evaluation.
3. **Penalty-aware candidate ranking:**
   When request sampling parameters include repetition, presence, or frequency
   penalties, upper bounds pass through the monotonic penalty operator before
   ``topk`` selection so penalized frequent tokens do not displace unpenalized
   runner-ups from exact MXFP8 refinement.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only test environments without Triton
    triton = None
    tl = None

from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor

_E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _quantize_chunk_mxfp4_with_residual(
    wb: torch.Tensor,
    mids: torch.Tensor,
    lut: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a float32 ``(rows, D)`` chunk into MXFP4 ``(fp4, e8m0_scales, fp16_rho)``."""
    d = wb.shape[1]
    wb32 = wb.view(-1, d // 32, 32)
    exp = torch.ceil(torch.log2(wb32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 6.0)).clamp(-126.0, 127.0)
    sc = torch.exp2(exp)
    wn = wb32 / sc
    codes = (((wn < 0).to(torch.uint8) << 3) | torch.bucketize(wn.abs(), mids).to(torch.uint8)).view(-1, d)
    fp4 = (codes[:, 0::2] & 0xF) | ((codes[:, 1::2] & 0xF) << 4)
    scales = (exp.to(torch.int32) + 127).to(torch.uint8).squeeze(-1)
    recon = (lut[codes.long()].view(-1, d // 32, 32) * sc).view(-1, d)
    # Conservative upward margin guarantees z_hat + rho * ||h||_2 >= z_true after FP16 rounding.
    err = (wb - recon).norm(dim=-1) * 1.002 + 1e-4
    return fp4, scales, err.to(torch.float16)


@torch.no_grad()
def pack_mxfp4_with_residual_norms(
    weight_fp32: torch.Tensor,
    chunk_rows: int = 32768,
    *,
    allocate=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a dense ``(V, D)`` weight matrix (``D % 32 == 0``) into MXFP4 ``(w_fp4, w_sc, rho)``."""
    if weight_fp32.ndim != 2 or min(weight_fp32.shape) < 1:
        raise ValueError("weight_fp32 must be a non-empty 2D tensor")
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    v, d = weight_fp32.shape
    if d % 32 != 0:
        raise ValueError(f"hidden dimension must be a multiple of 32, got {d}")
    dev = weight_fp32.device
    mids = torch.tensor(_E2M1_MIDS, device=dev, dtype=torch.float32)
    lut = torch.tensor(_E2M1_LUT, device=dev, dtype=torch.float32)

    def alloc(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=dev) if allocate is None else allocate(shape, dtype, dev)

    w_fp4 = alloc((v, d // 2), torch.uint8)
    w_sc = alloc((v, d // 32), torch.uint8)
    rho = alloc((v,), torch.float16)

    for lo in range(0, v, chunk_rows):
        hi = min(v, lo + chunk_rows)
        fp4_c, sc_c, rho_c = _quantize_chunk_mxfp4_with_residual(weight_fp32[lo:hi].float(), mids, lut)
        w_fp4[lo:hi].copy_(fp4_c)
        w_sc[lo:hi].copy_(sc_c)
        rho[lo:hi].copy_(rho_c)
    return w_fp4, w_sc, rho


def _extract_mxfp8_planes(weight) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and extract contiguous ``(values_e4m3, scale_rows_e8m0)`` from an ``MXFP8LinearWeight``."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    if not isinstance(weight, MXFP8LinearWeight):
        raise ValueError("certified LM head requires an MXFP8LinearWeight")
    packed = weight.weight
    w_fp8 = packed.values
    if (
        w_fp8.ndim != 2
        or min(w_fp8.shape) < 1
        or w_fp8.dtype != torch.float8_e4m3fn
        or not w_fp8.is_contiguous()
    ):
        raise ValueError("MXFP8LinearWeight values must be a non-empty contiguous 2D float8_e4m3fn tensor")
    v, d = w_fp8.shape
    if d % 256 != 0 or weight.in_features != d or weight.padded_in_features != d:
        raise ValueError(f"certified LM head requires unpadded 256-aligned MXFP8 hidden width, got {d}")
    if packed.scale_rows is None:
        raise ValueError("certified LM head requires MXFP8LinearWeight with retained scale_rows")
    sc_view = packed.scale_rows.view(torch.uint8).reshape(v, d // 32)
    w_fp8_sc = sc_view if sc_view.is_contiguous() else persistent_copy(sc_view.contiguous())
    return w_fp8, w_fp8_sc


@torch.no_grad()
def pack_mxfp8_weight_to_mxfp4(
    weight,
    *,
    chunk_rows: int = 32768,
    allocate=persistent_empty,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream-convert an ``MXFP8LinearWeight`` into persistent ``(w_fp4, w_fp4_sc, rho, w_fp8, w_fp8_sc)``."""
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    w_fp8, w_fp8_sc = _extract_mxfp8_planes(weight)
    v, d = w_fp8.shape
    dev = w_fp8.device
    mids = torch.tensor(_E2M1_MIDS, device=dev, dtype=torch.float32)
    lut = torch.tensor(_E2M1_LUT, device=dev, dtype=torch.float32)

    w_fp4 = allocate((v, d // 2), torch.uint8, dev)
    w_fp4_sc = allocate((v, d // 32), torch.uint8, dev)
    rho = allocate((v,), torch.float16, dev)

    for lo in range(0, v, chunk_rows):
        hi = min(v, lo + chunk_rows)
        sc_f = torch.exp2(w_fp8_sc[lo:hi].to(torch.float32) - 127.0).unsqueeze(-1)
        wb = (w_fp8[lo:hi].to(torch.float32).view(-1, d // 32, 32) * sc_f).view(-1, d)
        fp4_c, sc_c, rho_c = _quantize_chunk_mxfp4_with_residual(wb, mids, lut)
        w_fp4[lo:hi].copy_(fp4_c)
        w_fp4_sc[lo:hi].copy_(sc_c)
        rho[lo:hi].copy_(rho_c)

    for tensor in (w_fp4, w_fp4_sc, rho, w_fp8, w_fp8_sc):
        record_numeric_tensor(tensor)
    return w_fp4, w_fp4_sc, rho, w_fp8, w_fp8_sc


def apply_exact_penalty_upper_bound(
    z_upper: torch.Tensor,
    histogram: torch.Tensor,
    *,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
) -> torch.Tensor:
    """Apply monotonic repetition, presence, and frequency penalties to upper-bound logits."""
    if repetition_penalty <= 0.0:
        raise ValueError("repetition_penalty must be positive")
    if z_upper.shape != histogram.shape:
        raise ValueError("z_upper and histogram must have identical shapes")
    if repetition_penalty == 1.0 and presence_penalty == 0.0 and frequency_penalty == 0.0:
        return z_upper
    cnt = histogram.to(z_upper.dtype)
    seen = cnt > 0
    rep_applied = torch.where(
        z_upper > 0,
        z_upper / repetition_penalty,
        z_upper * repetition_penalty,
    )
    return torch.where(seen, rep_applied - presence_penalty - cnt * frequency_penalty, z_upper)


if triton is not None:

    @triton.jit
    def _grammar_mxfp8_lmhead_kernel(
        h_ptr,
        w_fp8_ptr,
        w_fp8_sc_ptr,
        mask_ptr,
        enabled_ptr,
        slot_ids_ptr,
        out_ptr,
        V,
        B_real,
        mask_stride,
        cap,
        D: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Hardware MXFP8 (`e4m3`) LM head with zero-HBM 64-row grammar tile skip."""
        pid_v = tl.program_id(0)
        v0 = pid_v * BLOCK_V
        w0_idx = pid_v * 2
        w1_idx = w0_idx + 1

        any_active = 0
        for b in range(16):
            if b < B_real:
                slot = tl.load(slot_ids_ptr + b)
                in_cap = (slot >= 0) & (slot < cap)
                en = tl.load(enabled_ptr + tl.where(in_cap, slot, 0), mask=in_cap, other=0)
                if in_cap:
                    if en == 0:
                        any_active = 1
                    else:
                        m0 = tl.load(mask_ptr + slot * mask_stride + w0_idx, mask=(w0_idx < mask_stride), other=0)
                        m1 = tl.load(mask_ptr + slot * mask_stride + w1_idx, mask=(w1_idx < mask_stride), other=0)
                        if (m0 | m1) != 0:
                            any_active = 1

        offs_v = v0 + tl.arange(0, BLOCK_V)
        mask_v = offs_v < V
        offs_b = tl.arange(0, 16)
        mask_b = offs_b < B_real
        mask_out = mask_v[:, None] & mask_b[None, :]
        out_ptrs = offs_b[None, :] * V + offs_v[:, None]

        if any_active == 0:
            tl.store(out_ptr + out_ptrs, tl.full((BLOCK_V, 16), -float("inf"), dtype=tl.bfloat16), mask=mask_out)
            return

        offs_k = tl.arange(0, BLOCK_K)
        offs_ks = tl.arange(0, BLOCK_K // 32)
        acc = tl.zeros((BLOCK_V, 16), dtype=tl.float32)
        for ks in range(D // BLOCK_K):
            kb = ks * BLOCK_K
            w_f8 = tl.load(w_fp8_ptr + offs_v[:, None] * D + (kb + offs_k[None, :]), mask=mask_v[:, None], other=0.0)
            sc_u8 = tl.load(
                w_fp8_sc_ptr + offs_v[:, None] * (D // 32) + (ks * (BLOCK_K // 32) + offs_ks[None, :]),
                mask=mask_v[:, None],
                other=127,
            )
            h_tile = tl.load(h_ptr + offs_b[None, :] * D + (kb + offs_k[:, None]), mask=mask_b[None, :], other=0.0)
            acc = tl.dot_scaled(w_f8, sc_u8, "e4m3", h_tile, None, "bf16", acc=acc)

        tl.store(out_ptr + out_ptrs, acc.to(tl.bfloat16), mask=mask_out)

    @triton.jit
    def _certified_screen_kernel(
        h_ptr,
        h_norm_ptr,
        w_fp4_ptr,
        w_sc_ptr,
        rho_ptr,
        mask_ptr,
        enabled_ptr,
        slot_ids_ptr,
        hist_ptr,
        params_ptr,
        z_hat_ptr,
        z_up_ptr,
        V,
        B_real,
        mask_stride,
        cap,
        D: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PENALTY_AWARE: tl.constexpr,
    ):
        """Zero-HBM grammar skip + Lipschitz MXFP4 screen + penalty-aware candidate ranking."""
        pid_v = tl.program_id(0)
        v0 = pid_v * BLOCK_V
        w0_idx = pid_v * 2
        w1_idx = w0_idx + 1

        any_active = 0
        for b in range(16):
            if b < B_real:
                slot = tl.load(slot_ids_ptr + b)
                in_cap = (slot >= 0) & (slot < cap)
                en = tl.load(enabled_ptr + tl.where(in_cap, slot, 0), mask=in_cap, other=0)
                if in_cap:
                    if en == 0:
                        any_active = 1
                    else:
                        m0 = tl.load(mask_ptr + slot * mask_stride + w0_idx, mask=(w0_idx < mask_stride), other=0)
                        m1 = tl.load(mask_ptr + slot * mask_stride + w1_idx, mask=(w1_idx < mask_stride), other=0)
                        if (m0 | m1) != 0:
                            any_active = 1

        offs_v = v0 + tl.arange(0, BLOCK_V)
        mask_v = offs_v < V
        offs_b = tl.arange(0, 16)
        mask_b = offs_b < B_real
        mask_out = mask_v[:, None] & mask_b[None, :]
        out_ptrs = offs_b[None, :] * V + offs_v[:, None]

        if any_active == 0:
            ninf = tl.full((BLOCK_V, 16), -float("inf"), dtype=tl.bfloat16)
            tl.store(z_hat_ptr + out_ptrs, ninf, mask=mask_out)
            tl.store(z_up_ptr + out_ptrs, ninf, mask=mask_out)
            return

        offs_k = tl.arange(0, BLOCK_K)
        offs_k2 = tl.arange(0, BLOCK_K // 2)
        offs_ks = tl.arange(0, BLOCK_K // 32)
        acc = tl.zeros((BLOCK_V, 16), dtype=tl.float32)
        for ks in range(D // BLOCK_K):
            w_u8 = tl.load(
                w_fp4_ptr + offs_v[:, None] * (D // 2) + (ks * (BLOCK_K // 2) + offs_k2[None, :]),
                mask=mask_v[:, None],
                other=0,
            )
            w_sc = tl.load(
                w_sc_ptr + offs_v[:, None] * (D // 32) + (ks * (BLOCK_K // 32) + offs_ks[None, :]),
                mask=mask_v[:, None],
                other=127,
            )
            h_tile = tl.load(h_ptr + offs_b[None, :] * D + (ks * BLOCK_K + offs_k[:, None]), mask=mask_b[None, :], other=0.0)
            acc = tl.dot_scaled(w_u8, w_sc, "e2m1", h_tile, None, "bf16", acc=acc)

        tl.store(z_hat_ptr + out_ptrs, acc.to(tl.bfloat16), mask=mask_out)
        rho = tl.load(rho_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)[:, None]
        hn = tl.load(h_norm_ptr + offs_b, mask=mask_b, other=0.0).to(tl.float32)[None, :]
        z_up = acc + rho * hn

        if PENALTY_AWARE:
            for b in range(16):
                if b < B_real:
                    slot = tl.load(slot_ids_ptr + b)
                    in_cap = (slot >= 0) & (slot < cap)
                    s_safe = tl.where(in_cap, slot, 0)
                    rep_p = tl.load(params_ptr + s_safe * 6 + 3, mask=in_cap, other=1.0).to(tl.float32)
                    pres_p = tl.load(params_ptr + s_safe * 6 + 4, mask=in_cap, other=0.0).to(tl.float32)
                    freq_p = tl.load(params_ptr + s_safe * 6 + 5, mask=in_cap, other=0.0).to(tl.float32)
                    if (rep_p != 1.0) | (pres_p != 0.0) | (freq_p != 0.0):
                        cnt = tl.load(hist_ptr + s_safe * V + offs_v, mask=mask_v & in_cap, other=0).to(tl.float32)
                        col_mask = (offs_b == b)[None, :]
                        z_col = tl.where(
                            cnt[:, None] > 0.0,
                            tl.where(z_up > 0.0, z_up / rep_p, z_up * rep_p) - pres_p - cnt[:, None] * freq_p,
                            z_up,
                        )
                        z_up = tl.where(col_mask, z_col, z_up)

        tl.store(z_up_ptr + out_ptrs, z_up.to(tl.bfloat16), mask=mask_out)

    @triton.jit
    def _exact_mxfp8_refine_scatter_kernel(
        h_ptr,
        w_fp8_ptr,
        w_fp8_sc_ptr,
        idx_ptr,
        out_ptr,
        V,
        K_CAND: tl.constexpr,
        D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        row_id = tl.load(idx_ptr + pid_b * K_CAND + pid_c).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for ks in range(D // BLOCK_K):
            kb = ks * BLOCK_K
            h_v = tl.load(h_ptr + pid_b * D + kb + offs_k).to(tl.float32)
            w_v = tl.load(w_fp8_ptr + row_id * D + kb + offs_k, eviction_policy="evict_first").to(tl.float32)
            s_u8 = tl.load(
                w_fp8_sc_ptr + row_id * (D // 32) + ((kb + offs_k) // 32),
                eviction_policy="evict_first",
            ).to(tl.int32)
            sc = tl.exp2((s_u8 - 127).to(tl.float32))
            acc += h_v * (w_v * sc)
        tl.store(out_ptr + pid_b * V + row_id, tl.sum(acc, axis=0).to(tl.bfloat16))


def _certified_chunk16(
    h_c: torch.Tensor,
    w_fp8: torch.Tensor,
    w_fp8_sc: torch.Tensor,
    grammar_mask: torch.Tensor,
    grammar_enabled: torch.Tensor,
    row_slot_ids: torch.Tensor,
    *,
    w_fp4: torch.Tensor | None,
    w_fp4_sc: torch.Tensor | None,
    rho: torch.Tensor | None,
    histogram: torch.Tensor | None,
    parameters: torch.Tensor | None,
    k_cand: int,
    penalty_aware: bool,
) -> torch.Tensor:
    b, d = h_c.shape
    v = w_fp8.shape[0]
    if w_fp4 is None or w_fp4_sc is None or rho is None:
        out = torch.empty((b, v), device=h_c.device, dtype=torch.bfloat16)
        torch.library.wrap_triton(_grammar_mxfp8_lmhead_kernel)[(triton.cdiv(v, 64),)](
            h_c, w_fp8, w_fp8_sc, grammar_mask, grammar_enabled, row_slot_ids, out,
            v, b, grammar_mask.shape[1], grammar_mask.shape[0],
            D=d, BLOCK_V=64, BLOCK_K=256, num_warps=4, num_stages=2,
        )
        return out

    h_norm = h_c.float().norm(dim=-1)
    z_hat = torch.empty((b, v), device=h_c.device, dtype=torch.bfloat16)
    z_up = torch.empty((b, v), device=h_c.device, dtype=torch.bfloat16)
    use_pen = bool(penalty_aware and histogram is not None and parameters is not None)
    hist_arg = histogram if use_pen else grammar_mask
    params_arg = parameters if use_pen else grammar_enabled
    torch.library.wrap_triton(_certified_screen_kernel)[(triton.cdiv(v, 64),)](
        h_c, h_norm, w_fp4, w_fp4_sc, rho,
        grammar_mask, grammar_enabled, row_slot_ids, hist_arg, params_arg,
        z_hat, z_up, v, b, grammar_mask.shape[1], grammar_mask.shape[0],
        D=d, BLOCK_V=64, BLOCK_K=256, PENALTY_AWARE=use_pen, num_warps=4, num_stages=3,
    )
    k_eff = min(k_cand, v)
    _, top_idx = torch.topk(z_up, k=k_eff, dim=-1, sorted=False)
    torch.library.wrap_triton(_exact_mxfp8_refine_scatter_kernel)[(b, k_eff)](
        h_c, w_fp8, w_fp8_sc, top_idx, z_hat,
        v, K_CAND=k_eff, D=d, BLOCK_K=256, num_warps=4,
    )
    return z_hat


def certified_grammar_mxfp8_lm_head(
    hidden: torch.Tensor,
    w_fp8: torch.Tensor,
    w_fp8_sc: torch.Tensor,
    grammar_mask: torch.Tensor,
    grammar_enabled: torch.Tensor,
    row_slot_ids: torch.Tensor,
    *,
    w_fp4: torch.Tensor | None = None,
    w_fp4_sc: torch.Tensor | None = None,
    rho: torch.Tensor | None = None,
    histogram: torch.Tensor | None = None,
    parameters: torch.Tensor | None = None,
    k_cand: int = 512,
    penalty_aware: bool = True,
) -> torch.Tensor:
    """Compute certified MXFP8 LM head logits for ``(B, D)`` (``D % 256 == 0``) and ``V``."""
    if triton is None:
        raise RuntimeError("Triton is required for GPU certified MXFP8 LM head")
    if hidden.device.type != "cuda":
        raise ValueError("certified_grammar_mxfp8_lm_head requires CUDA tensors")
    if hidden.ndim != 2 or hidden.shape[0] < 1:
        raise ValueError("hidden must be a non-empty 2D tensor")
    if hidden.dtype != torch.bfloat16:
        raise ValueError(f"hidden must have dtype torch.bfloat16, got {hidden.dtype}")
    b, d = hidden.shape
    if d % 256 != 0:
        raise ValueError(f"hidden dimension must be a multiple of 256, got {d}")
    if w_fp8.ndim != 2 or w_fp8.shape[1] != d or w_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError("w_fp8 must be a 2D float8_e4m3fn tensor matching hidden width")
    v = w_fp8.shape[0]
    if w_fp8_sc.shape != (v, d // 32) or w_fp8_sc.dtype != torch.uint8:
        raise ValueError("w_fp8_sc must have shape (V, D // 32) and dtype uint8")
    if type(k_cand) is not int or k_cand < 1:
        raise ValueError("k_cand must be a positive integer")
    if row_slot_ids.shape != (b,):
        raise ValueError(f"row_slot_ids must have shape ({b},), got {tuple(row_slot_ids.shape)}")

    h_c = hidden.contiguous()
    slots_c = row_slot_ids.contiguous()
    if b <= 16:
        return _certified_chunk16(
            h_c,
            w_fp8,
            w_fp8_sc,
            grammar_mask,
            grammar_enabled,
            slots_c,
            w_fp4=w_fp4,
            w_fp4_sc=w_fp4_sc,
            rho=rho,
            histogram=histogram,
            parameters=parameters,
            k_cand=k_cand,
            penalty_aware=penalty_aware,
        )
    parts = [
        _certified_chunk16(
            h_c[b0 : min(b0 + 16, b)],
            w_fp8,
            w_fp8_sc,
            grammar_mask,
            grammar_enabled,
            slots_c[b0 : min(b0 + 16, b)],
            w_fp4=w_fp4,
            w_fp4_sc=w_fp4_sc,
            rho=rho,
            histogram=histogram,
            parameters=parameters,
            k_cand=k_cand,
            penalty_aware=penalty_aware,
        )
        for b0 in range(0, b, 16)
    ]
    return torch.cat(parts, dim=0)


class PreparedCertifiedLMHead:
    """Prepared MXFP8 vocabulary projection with grammar tile skipping and Lipschitz MXFP4 screening.

    Batch capacities within ``1 .. min(max_batch, 16)`` on SM100+ GPUs execute
    the certified hardware-MXFP8/MXFP4 kernels; larger batch capacities delegate
    to ``QuantizedProjection`` so prefill and wide verification graphs use tuned
    dense blockscaled GEMMs without altering checkpoint weights.
    """

    def __init__(
        self,
        source: torch.Tensor,
        weight,
        output: torch.Tensor | None = None,
        *,
        session,
        name: str,
        grammar_mask: torch.Tensor | None = None,
        grammar_enabled: torch.Tensor | None = None,
        row_slot_ids: torch.Tensor | None = None,
        histogram: torch.Tensor | None = None,
        parameters: torch.Tensor | None = None,
        workspace=None,
        activation_mode: str = "a16",
        use_mxfp4_screen: bool = True,
        k_cand: int = 512,
        max_batch: int = 8,
        penalty_aware: bool = True,
    ):
        from hyperflare_recipes.components.linear import QuantizedProjection

        if type(use_mxfp4_screen) is not bool:
            raise ValueError("use_mxfp4_screen must be a bool")
        if type(penalty_aware) is not bool:
            raise ValueError("penalty_aware must be a bool")
        if type(k_cand) is not int or k_cand < 1:
            raise ValueError("k_cand must be a positive integer")
        if type(max_batch) is not int or max_batch < 1:
            raise ValueError("max_batch must be a positive integer")

        w_fp8, w_fp8_sc = _extract_mxfp8_planes(weight)
        v, d = w_fp8.shape
        if (
            source.ndim != 2
            or source.shape[0] < 1
            or source.shape[1] != d
            or source.dtype != torch.bfloat16
            or source.device != w_fp8.device
        ):
            raise ValueError("PreparedCertifiedLMHead requires BF16 2D source activations matching weight width and device")
        rows = source.shape[0]
        if output is None:
            output = torch.empty((rows, v), dtype=torch.bfloat16, device=source.device)
        elif (
            output.shape != (rows, v)
            or output.dtype != torch.bfloat16
            or output.device != source.device
        ):
            raise ValueError("output must match (rows, out_features) in BF16 on source.device")

        grammar_args = (grammar_mask, grammar_enabled, row_slot_ids)
        if any(arg is not None for arg in grammar_args) and not all(arg is not None for arg in grammar_args):
            raise ValueError("grammar_mask, grammar_enabled, and row_slot_ids must be provided together or omitted together")
        self._explicit_grammar = grammar_mask is not None
        if self._explicit_grammar:
            if (
                grammar_mask.ndim != 2
                or grammar_mask.shape[0] < 1
                or grammar_mask.dtype != torch.int32
                or grammar_mask.device != source.device
                or not grammar_mask.is_contiguous()
            ):
                raise ValueError("grammar_mask requires contiguous int32 [capacity, mask_words] storage on source.device")
            cap = grammar_mask.shape[0]
            if (
                grammar_enabled.shape != (cap,)
                or grammar_enabled.dtype != torch.int32
                or grammar_enabled.device != source.device
                or not grammar_enabled.is_contiguous()
            ):
                raise ValueError("grammar_enabled requires contiguous int32 [capacity] storage matching grammar_mask")
            if (
                row_slot_ids.shape != (rows,)
                or row_slot_ids.dtype != torch.int32
                or row_slot_ids.device != source.device
                or not row_slot_ids.is_contiguous()
            ):
                raise ValueError("row_slot_ids requires contiguous int32 [rows] storage on source.device")

        if (histogram is None) != (parameters is None):
            raise ValueError("histogram and parameters must be provided together or omitted together")
        if histogram is not None:
            if (
                histogram.ndim != 2
                or histogram.shape[1] != v
                or histogram.dtype != torch.int32
                or histogram.device != source.device
                or not histogram.is_contiguous()
            ):
                raise ValueError("histogram requires contiguous int32 [capacity, vocab_size] storage on source.device")
            if (
                parameters.shape != (histogram.shape[0], 6)
                or parameters.dtype != torch.float32
                or parameters.device != source.device
                or not parameters.is_contiguous()
            ):
                raise ValueError("parameters requires contiguous float32 [capacity, 6] storage matching histogram")
            if self._explicit_grammar and histogram.shape[0] != grammar_mask.shape[0]:
                raise ValueError("histogram capacity must match grammar_mask capacity")

        self.source = source
        self.output = output
        self.output_layout = None
        self.use_mxfp4_screen = use_mxfp4_screen
        self.k_cand = k_cand
        self.max_batch = max_batch
        self.penalty_aware = penalty_aware

        can_certify = (
            triton is not None
            and source.device.type == "cuda"
            and torch.cuda.get_device_capability(source.device)[0] >= 10
            and 1 <= rows <= min(max_batch, 16)
        )
        if can_certify:
            self.fallback = None
            if self._explicit_grammar:
                self.grammar_mask = grammar_mask
                self.grammar_enabled = grammar_enabled
                self.row_slot_ids = row_slot_ids
            else:
                cap = 1 if histogram is None else histogram.shape[0]
                self.grammar_mask = persistent_zeros((cap, 1), torch.int32, source.device)
                self.grammar_enabled = persistent_zeros((cap,), torch.int32, source.device)
                self.row_slot_ids = persistent_zeros((rows,), torch.int32, source.device)
                for tensor in (self.grammar_mask, self.grammar_enabled, self.row_slot_ids):
                    record_numeric_tensor(tensor)

            self.histogram = histogram
            self.parameters = parameters
            if use_mxfp4_screen:
                cache = None
                if session is not None:
                    cache = getattr(session, "_certified_lm_head_mxfp4_cache", None)
                    if cache is None:
                        cache = {}
                        setattr(session, "_certified_lm_head_mxfp4_cache", cache)
                cache_key = id(w_fp8)
                if cache is not None and cache_key in cache and cache[cache_key][0] is w_fp8:
                    _, self.w_fp4, self.w_fp4_sc, self.rho, self.w_fp8, self.w_fp8_sc = cache[cache_key]
                else:
                    self.w_fp4, self.w_fp4_sc, self.rho, self.w_fp8, self.w_fp8_sc = pack_mxfp8_weight_to_mxfp4(weight)
                    if cache is not None:
                        cache[cache_key] = (w_fp8, self.w_fp4, self.w_fp4_sc, self.rho, self.w_fp8, self.w_fp8_sc)
            else:
                self.w_fp4 = self.w_fp4_sc = self.rho = None
                self.w_fp8, self.w_fp8_sc = w_fp8, w_fp8_sc
                record_numeric_tensor(self.w_fp8)
                record_numeric_tensor(self.w_fp8_sc)
        else:
            self.w_fp4 = self.w_fp4_sc = self.rho = self.w_fp8 = self.w_fp8_sc = None
            self.grammar_mask = self.grammar_enabled = self.row_slot_ids = None
            self.histogram = self.parameters = None
            self.fallback = QuantizedProjection(
                source,
                weight,
                output,
                session=session,
                name=name,
                activation_mode=activation_mode,
                workspace=workspace,
            )

    def functional(self, *, session=None, release_weight: bool = False, dynamic_inputs: bool = False):
        """Release bound input/output templates so compiled forwards allocate local results."""
        if self.fallback is not None:
            self.fallback.functional(session=session, release_weight=release_weight)
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        self.source = None
        if dynamic_inputs and self._explicit_grammar:
            self.row_slot_ids = None
        return self

    def __call__(
        self,
        source: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
        *,
        row_slot_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from hyperflare_recipes.components.linear import _resolve_projection_output

        active_source = self.source if source is None else source
        if active_source is None:
            raise ValueError("functional PreparedCertifiedLMHead requires an explicit source tensor")
        if self.fallback is not None:
            return self.fallback(active_source, output=output)

        active_slots = self.row_slot_ids if row_slot_ids is None else row_slot_ids
        if active_slots is None:
            raise ValueError("PreparedCertifiedLMHead with dynamic_inputs=True requires runtime row_slot_ids")

        logits = certified_grammar_mxfp8_lm_head(
            active_source,
            self.w_fp8,
            self.w_fp8_sc,
            self.grammar_mask,
            self.grammar_enabled,
            active_slots,
            w_fp4=self.w_fp4,
            w_fp4_sc=self.w_fp4_sc,
            rho=self.rho,
            histogram=self.histogram,
            parameters=self.parameters,
            k_cand=self.k_cand,
            penalty_aware=self.penalty_aware,
        )
        if self.output is None and output is None:
            shape, stride, dtype = self.output_layout
            if tuple(logits.shape) == shape and logits.stride() == stride and logits.dtype == dtype:
                return logits
        destination = _resolve_projection_output(self.output, self.output_layout, output, active_source.device)
        destination.copy_(logits)
        return destination
