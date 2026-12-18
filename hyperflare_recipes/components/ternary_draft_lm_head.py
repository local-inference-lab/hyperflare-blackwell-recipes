# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Model-agnostic L2-resident 5-trits-per-byte ternary speculative draft LM head.

Speculative draft models evaluate their vocabulary projection across proposal
positions while the target model verifies every drafted token against unmodified
target weights. Packing an MXFP8 draft LM head into base-3 ternary
``{-1, 0, +1}`` at 5 trits per byte (``3^5 = 243 <= 255``) reduces weight
traffic by ~5x relative to 8-bit formats:

- At ``V = 248,320, D = 2,048``: ``410`` bytes/row = ``97.10 MiB`` packed trits
  plus ``0.47 MiB`` FP16 row scales (``97.57 MiB`` total), remaining inside a
  128 MiB L2 cache across sequential draft steps.
- Optional Tier-2 refinement recomputes the top-``k_ref`` shortlisted candidates
  per row against unmodified MXFP8 weights so high-probability draft rankings
  preserve exact MXFP8 dot products.
- Supports arbitrary vocabulary size ``V`` and hidden size ``D`` for ternary
  screening (with ``D % 256 == 0`` when MXFP8 Top-``k_ref`` refinement is active).
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only test environments without Triton
    triton = None
    tl = None

from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor


def _pack_ternary_chunk(wb: torch.Tensor, bytes_per_row: int, pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a float32 ``(rows, D)`` chunk into ``(uint8_trits, fp16_row_scale)``."""
    sc = wb.abs().mean(dim=-1, keepdim=True).clamp(min=1e-12)
    tr = torch.clamp(torch.round(wb / sc), -1.0, 1.0).to(torch.int32) + 1  # {0, 1, 2}
    if pad > 0:
        tr = torch.nn.functional.pad(tr, (0, pad), value=1)
    tr5 = tr.view(-1, bytes_per_row, 5)
    packed = (
        tr5[..., 0]
        + 3 * tr5[..., 1]
        + 9 * tr5[..., 2]
        + 27 * tr5[..., 3]
        + 81 * tr5[..., 4]
    ).to(torch.uint8)
    return packed, sc.squeeze(-1).to(torch.float16)


@torch.no_grad()
def pack_ternary_5_per_byte(
    weight_fp32: torch.Tensor,
    chunk_rows: int = 32768,
    *,
    allocate=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a dense ``(V, D)`` weight matrix into 5-trits-per-byte ``(w_trit, w_scale)``."""
    if weight_fp32.ndim != 2 or min(weight_fp32.shape) < 1:
        raise ValueError("weight_fp32 must be a non-empty 2D tensor")
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    v, d = weight_fp32.shape
    bytes_per_row = math.ceil(d / 5)
    pad = bytes_per_row * 5 - d
    dev = weight_fp32.device

    def alloc(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=dev) if allocate is None else allocate(shape, dtype, dev)

    w_trit = alloc((v, bytes_per_row), torch.uint8)
    w_scale = alloc((v,), torch.float16)
    for lo in range(0, v, chunk_rows):
        hi = min(v, lo + chunk_rows)
        tr_c, sc_c = _pack_ternary_chunk(weight_fp32[lo:hi].float(), bytes_per_row, pad)
        w_trit[lo:hi].copy_(tr_c)
        w_scale[lo:hi].copy_(sc_c)
    return w_trit, w_scale


def unpack_ternary_5_per_byte(
    w_trit: torch.Tensor,
    w_scale: torch.Tensor,
    hidden_dim: int,
) -> torch.Tensor:
    """Reference base-3 decoder reconstructing ``(V, hidden_dim)`` FP32 ternary weights."""
    if w_trit.ndim != 2 or w_trit.dtype != torch.uint8:
        raise ValueError("w_trit must be a 2D uint8 tensor")
    if type(hidden_dim) is not int or hidden_dim < 1 or w_trit.shape[1] != math.ceil(hidden_dim / 5):
        raise ValueError("w_trit second dimension must equal ceil(hidden_dim / 5)")
    if w_scale.shape != (w_trit.shape[0],):
        raise ValueError("w_scale must be a 1D tensor matching w_trit rows")
    p = w_trit.to(torch.int32)
    t0 = (p % 3) - 1
    p = p // 3
    t1 = (p % 3) - 1
    p = p // 3
    t2 = (p % 3) - 1
    p = p // 3
    t3 = (p % 3) - 1
    p = p // 3
    t4 = (p % 3) - 1
    tr = torch.stack((t0, t1, t2, t3, t4), dim=-1).reshape(w_trit.shape[0], -1)[:, :hidden_dim]
    return tr.to(torch.float32) * w_scale.to(torch.float32).unsqueeze(-1)


def _extract_mxfp8_planes(weight, *, require_256_aligned: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and extract contiguous ``(values_e4m3, scale_rows_e8m0)`` from an ``MXFP8LinearWeight``."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    if not isinstance(weight, MXFP8LinearWeight):
        raise ValueError("ternary draft LM head requires an MXFP8LinearWeight")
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
    if d % 32 != 0 or weight.in_features != d or weight.padded_in_features != d:
        raise ValueError(f"ternary draft LM head requires unpadded 32-aligned MXFP8 hidden width, got {d}")
    if require_256_aligned and d % 256 != 0:
        raise ValueError(f"MXFP8 candidate refinement requires hidden width divisible by 256, got {d}")
    if packed.scale_rows is None:
        raise ValueError("ternary draft LM head requires MXFP8LinearWeight with retained scale_rows")
    sc_view = packed.scale_rows.view(torch.uint8).reshape(v, d // 32)
    w_fp8_sc = sc_view if sc_view.is_contiguous() else persistent_copy(sc_view.contiguous())
    return w_fp8, w_fp8_sc


@torch.no_grad()
def pack_mxfp8_weight_to_ternary(
    weight,
    *,
    chunk_rows: int = 32768,
    require_256_aligned: bool = False,
    allocate=persistent_empty,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream-convert an ``MXFP8LinearWeight`` into persistent ``(w_trit, w_scale, w_fp8, w_fp8_sc)``."""
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    w_fp8, w_fp8_sc = _extract_mxfp8_planes(weight, require_256_aligned=require_256_aligned)
    v, d = w_fp8.shape
    bytes_per_row = math.ceil(d / 5)
    pad = bytes_per_row * 5 - d
    dev = w_fp8.device

    w_trit = allocate((v, bytes_per_row), torch.uint8, dev)
    w_scale = allocate((v,), torch.float16, dev)
    for lo in range(0, v, chunk_rows):
        hi = min(v, lo + chunk_rows)
        sc_f = torch.exp2(w_fp8_sc[lo:hi].to(torch.float32) - 127.0).unsqueeze(-1)
        wb = (w_fp8[lo:hi].to(torch.float32).view(-1, d // 32, 32) * sc_f).view(-1, d)
        tr_c, sc_c = _pack_ternary_chunk(wb, bytes_per_row, pad)
        w_trit[lo:hi].copy_(tr_c)
        w_scale[lo:hi].copy_(sc_c)

    for tensor in (w_trit, w_scale, w_fp8, w_fp8_sc):
        record_numeric_tensor(tensor)
    return w_trit, w_scale, w_fp8, w_fp8_sc


def should_use_ternary_draft_head(batch_size: int, *, max_batch: int = 256) -> bool:
    """Return True when batch size sits in the L2-resident ternary draft regime."""
    if type(max_batch) is not int or max_batch < 1:
        raise ValueError("max_batch must be a positive integer")
    return 1 <= batch_size <= max_batch


if triton is not None:

    @triton.jit
    def _trit5_batched_screen_kernel(
        h_ptr,
        w_trit_ptr,
        w_sc_ptr,
        out_ptr,
        V,
        B_real,
        D: tl.constexpr,
        BYTES_PER_ROW: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """2D-tiled base-3 5-trits-per-byte L2-resident ternary draft screen for (V, D, B)."""
        pid_v = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < V
        offs_b = pid_b * 16 + tl.arange(0, 16)
        mask_b = offs_b < B_real

        acc = tl.zeros((BLOCK_V, 16), dtype=tl.float32)
        offs_by = tl.arange(0, 64)
        for chunk in range(N_CHUNKS):
            bi = chunk * 64 + offs_by
            m_b = bi < BYTES_PER_ROW
            p = tl.load(
                w_trit_ptr + offs_v[:, None] * BYTES_PER_ROW + bi[None, :],
                mask=mask_v[:, None] & m_b[None, :],
                other=121,
                eviction_policy="evict_last",
            ).to(tl.int32)
            t0 = ((p % 3) - 1).to(tl.bfloat16)
            p = p // 3
            t1 = ((p % 3) - 1).to(tl.bfloat16)
            p = p // 3
            t2 = ((p % 3) - 1).to(tl.bfloat16)
            p = p // 3
            t3 = ((p % 3) - 1).to(tl.bfloat16)
            p = p // 3
            t4 = ((p % 3) - 1).to(tl.bfloat16)

            k0 = bi * 5
            h0 = tl.load(h_ptr + offs_b[None, :] * D + (k0[:, None] + 0), mask=mask_b[None, :] & ((k0[:, None] + 0) < D), other=0.0)
            h1 = tl.load(h_ptr + offs_b[None, :] * D + (k0[:, None] + 1), mask=mask_b[None, :] & ((k0[:, None] + 1) < D), other=0.0)
            h2 = tl.load(h_ptr + offs_b[None, :] * D + (k0[:, None] + 2), mask=mask_b[None, :] & ((k0[:, None] + 2) < D), other=0.0)
            h3 = tl.load(h_ptr + offs_b[None, :] * D + (k0[:, None] + 3), mask=mask_b[None, :] & ((k0[:, None] + 3) < D), other=0.0)
            h4 = tl.load(h_ptr + offs_b[None, :] * D + (k0[:, None] + 4), mask=mask_b[None, :] & ((k0[:, None] + 4) < D), other=0.0)

            acc = tl.dot(t0, h0, acc=acc)
            acc = tl.dot(t1, h1, acc=acc)
            acc = tl.dot(t2, h2, acc=acc)
            acc = tl.dot(t3, h3, acc=acc)
            acc = tl.dot(t4, h4, acc=acc)

        sc = tl.load(w_sc_ptr + offs_v, mask=mask_v, other=0.0, eviction_policy="evict_last").to(tl.float32)[:, None]
        tl.store(
            out_ptr + offs_b[None, :] * V + offs_v[:, None],
            (acc * sc).to(tl.bfloat16),
            mask=mask_v[:, None] & mask_b[None, :],
            eviction_policy="evict_first",
        )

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
        """Exact MXFP8 dot-product refinement scattered onto shortlisted vocabulary columns."""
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


def ternary_draft_lm_head(
    hidden: torch.Tensor,
    w_trit: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    w_fp8: torch.Tensor | None = None,
    w_fp8_sc: torch.Tensor | None = None,
    k_ref: int = 64,
) -> torch.Tensor:
    """Run 5-trits-per-byte L2-resident draft LM head with optional Top-``k_ref`` exact MXFP8 refinement."""
    if triton is None:
        raise RuntimeError("Triton is required for GPU ternary draft LM head")
    if hidden.device.type != "cuda":
        raise ValueError("ternary_draft_lm_head requires CUDA tensors")
    if hidden.ndim != 2 or hidden.shape[0] < 1:
        raise ValueError("hidden must be a non-empty 2D tensor")
    if hidden.dtype != torch.bfloat16:
        raise ValueError(f"hidden must have dtype torch.bfloat16, got {hidden.dtype}")
    if type(k_ref) is not int or k_ref < 0:
        raise ValueError("k_ref must be a non-negative integer")
    b, d = hidden.shape
    expected_bytes = math.ceil(d / 5)
    if w_trit.ndim != 2 or w_trit.shape[1] != expected_bytes or w_trit.dtype != torch.uint8:
        raise ValueError(f"w_trit must be uint8 (V, {expected_bytes})")
    v = w_trit.shape[0]
    if w_scale.shape != (v,) or w_scale.dtype != torch.float16:
        raise ValueError("w_scale must be float16 (V,) matching w_trit")

    bytes_per_row = w_trit.shape[1]
    n_chunks = triton.cdiv(bytes_per_row, 64)
    h_c = hidden.contiguous()
    out = torch.empty((b, v), dtype=torch.bfloat16, device=h_c.device)
    torch.library.wrap_triton(_trit5_batched_screen_kernel)[(triton.cdiv(v, 64), triton.cdiv(b, 16))](
        h_c,
        w_trit,
        w_scale,
        out,
        v,
        b,
        D=d,
        BYTES_PER_ROW=bytes_per_row,
        N_CHUNKS=n_chunks,
        BLOCK_V=64,
        num_warps=4,
    )
    if k_ref > 0 and w_fp8 is not None and w_fp8_sc is not None:
        if d % 256 != 0:
            raise ValueError(f"MXFP8 candidate refinement requires hidden width divisible by 256, got {d}")
        if w_fp8.shape != (v, d) or w_fp8.dtype != torch.float8_e4m3fn:
            raise ValueError("w_fp8 must match (V, D) in float8_e4m3fn")
        if w_fp8_sc.shape != (v, d // 32) or w_fp8_sc.dtype != torch.uint8:
            raise ValueError("w_fp8_sc must match (V, D // 32) in uint8")
        k_eff = min(k_ref, v)
        _, top_idx = torch.topk(out, k=k_eff, dim=-1, sorted=False)
        torch.library.wrap_triton(_exact_mxfp8_refine_scatter_kernel)[(b, k_eff)](
            h_c, w_fp8, w_fp8_sc, top_idx, out, v, K_CAND=k_eff, D=d, BLOCK_K=256, num_warps=4,
        )
    return out


class PreparedTernaryDraftLMHead:
    """Prepared 5-trits-per-byte L2-resident MXFP8 draft LM head with Top-``k_ref`` exact refinement.

    Row capacities within ``1 .. max_batch`` run the ternary screen and exact
    MXFP8 Top-``k_ref`` scatter refinement; capacities above ``max_batch``
    delegate to ``QuantizedProjection``. Packed ternary buffers are shared
    across graph capacities within one ``PreparationSession`` without global
    caches.
    """

    def __init__(
        self,
        source: torch.Tensor,
        weight,
        output: torch.Tensor | None = None,
        *,
        session,
        name: str,
        workspace=None,
        activation_mode: str = "a16",
        k_ref: int = 64,
        max_batch: int = 256,
    ):
        from hyperflare_recipes.components.linear import QuantizedProjection

        if type(k_ref) is not int or k_ref < 0:
            raise ValueError("k_ref must be a non-negative integer")
        if type(max_batch) is not int or max_batch < 1:
            raise ValueError("max_batch must be a positive integer")

        w_fp8, _ = _extract_mxfp8_planes(weight, require_256_aligned=k_ref > 0)
        v, d = w_fp8.shape
        if (
            source.ndim != 2
            or source.shape[0] < 1
            or source.shape[1] != d
            or source.dtype != torch.bfloat16
            or source.device != w_fp8.device
        ):
            raise ValueError("PreparedTernaryDraftLMHead requires BF16 2D source activations matching weight width and device")
        rows = source.shape[0]
        if output is None:
            output = torch.empty((rows, v), dtype=torch.bfloat16, device=source.device)
        elif output.shape != (rows, v) or output.dtype != torch.bfloat16 or output.device != source.device:
            raise ValueError("output must match (rows, out_features) in BF16 on source.device")

        self.source = source
        self.output = output
        self.output_layout = None
        self.k_ref = k_ref
        self.max_batch = max_batch

        if triton is not None and source.device.type == "cuda" and should_use_ternary_draft_head(rows, max_batch=max_batch):
            self.fallback = None
            cache = None
            if session is not None:
                cache = getattr(session, "_ternary_draft_lm_head_cache", None)
                if cache is None:
                    cache = {}
                    setattr(session, "_ternary_draft_lm_head_cache", cache)
            cache_key = id(w_fp8)
            if cache is not None and cache_key in cache and cache[cache_key][0] is w_fp8:
                _, self.w_trit, self.w_scale, self.w_fp8, self.w_fp8_sc = cache[cache_key]
            else:
                self.w_trit, self.w_scale, self.w_fp8, self.w_fp8_sc = pack_mxfp8_weight_to_ternary(
                    weight,
                    require_256_aligned=k_ref > 0,
                )
                if cache is not None:
                    cache[cache_key] = (w_fp8, self.w_trit, self.w_scale, self.w_fp8, self.w_fp8_sc)
        else:
            self.w_trit = self.w_scale = self.w_fp8 = self.w_fp8_sc = None
            self.fallback = QuantizedProjection(
                source,
                weight,
                output,
                session=session,
                name=name,
                activation_mode=activation_mode,
                workspace=workspace,
            )

    def functional(self, *, session=None, release_weight: bool = False):
        """Release bound input/output templates so compiled forwards allocate local results."""
        if self.fallback is not None:
            self.fallback.functional(session=session, release_weight=release_weight)
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        self.source = None
        return self

    def __call__(
        self,
        source: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from hyperflare_recipes.components.linear import _resolve_projection_output

        active_source = self.source if source is None else source
        if active_source is None:
            raise ValueError("functional PreparedTernaryDraftLMHead requires an explicit source tensor")
        if self.fallback is not None:
            return self.fallback(active_source, output=output)

        logits = ternary_draft_lm_head(
            active_source,
            self.w_trit,
            self.w_scale,
            w_fp8=self.w_fp8 if self.k_ref > 0 else None,
            w_fp8_sc=self.w_fp8_sc if self.k_ref > 0 else None,
            k_ref=self.k_ref,
        )
        if self.output is None and output is None:
            shape, stride, dtype = self.output_layout
            if tuple(logits.shape) == shape and logits.stride() == stride and logits.dtype == dtype:
                return logits
        destination = _resolve_projection_output(self.output, self.output_layout, output, active_source.device)
        destination.copy_(logits)
        return destination
