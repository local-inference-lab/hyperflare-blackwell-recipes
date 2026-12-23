# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-MoE-DSA 656-byte Interleaved-RoPE Sparse MLA on SM103 (ModelType.GLM_NSA).

Each 656-byte latent KV record stores:
  * bytes [0:512]   — 512 x E4M3 quantized ``kv_a_layernorm(kv_pass)`` (4 tiles of 128)
  * bytes [512:528] — 4 x FP32 inline group-128 scales (``absmax / 448.0``)
  * bytes [528:656] — 64 x BF16 interleaved-RoPE ``k_rope``

Note on ``GlmMoeDsa`` config trap: raw ``config.json`` checkpoints set
``"head_dim": 192`` (equal to ``qk_nope_head_dim``), while ``GlmMoeDsaConfig``
overrides ``head_dim = qk_rope_head_dim = 64`` at load time. Rotary frequencies
MUST always be derived from ``qk_rope_head_dim = 64`` with ``rope_theta = 8,000,000``
and ``rope_interleave = True``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparedCall

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, warmup_triton
from ignition.preparation.tuning import declare, register_finalizer

from .native_operator import native_contract, native_plan
from .sparse_mla_sm103 import (
    CAKE_DECODE_ROWS,
    CAKE_PREFILL_ROWS,
    PARTIAL_ROWS,
    TRITON_ROWS,
    _BLOCK_H,
    _BLOCK_N,
    _CONFIG,
    _COPY_BLOCK,
    _COPY_CONFIG,
    _MERGE_CONFIG,
    _merge_splits,
    splits_for,
)

from hyperflare_recipes.components.handle_registry import WeakHandleRegistry

GLM_NSA_RECORD_BYTES = 656
GLM_NSA_NOPE_DIM = 512
GLM_NSA_ROPE_DIM = 64
GLM_NSA_HEADS = 64
GLM_NSA_PAGE_TOKENS = 64

_OWNERS: WeakHandleRegistry[object] = WeakHandleRegistry("GLM_NSA sparse MLA owner")


@dataclass(frozen=True)
class GlmNsaCakeQuery:
    rows: int
    slice_rows: int
    latent_rows: int


GLM_NSA_CAKE_CONTRACT = native_contract(
    component_id="flare.sm103_cake_glm_nsa_mla",
    query_type=GlmNsaCakeQuery,
    tactics=lambda query: ("cake",),
)


# ---------------------------------------------------------------------------
# Interleaved RoPE (qk_rope_head_dim=64, rope_theta=8_000_000, interleave=True)
# ---------------------------------------------------------------------------


def compute_glm_dsa_inv_freq(
    *,
    qk_rope_head_dim: int = GLM_NSA_ROPE_DIM,
    rope_theta: float = 8_000_000.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Compute inverse rotary frequencies using ``qk_rope_head_dim`` (never ``head_dim``)."""
    if type(qk_rope_head_dim) is not int or qk_rope_head_dim != GLM_NSA_ROPE_DIM:
        raise ValueError(f"GlmMoeDsa rotary requires qk_rope_head_dim == 64, got {qk_rope_head_dim!r}")
    if rope_theta <= 0:
        raise ValueError("rope_theta must be positive")
    exponents = torch.arange(0, qk_rope_head_dim, 2, dtype=torch.float32, device=device) / float(qk_rope_head_dim)
    return 1.0 / (float(rope_theta) ** exponents)


def apply_interleaved_rope_reference(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Bit-exact PyTorch match to ``transformers.models.glm_moe_dsa.apply_rotary_pos_emb_interleave``.

    ``x`` has shape ``[rows, ..., 64]`` (BF16 or FP32) and ``positions`` has shape ``[rows]``.
    Even/odd input pairs ``(x[..., 0::2], x[..., 1::2])`` rotate into half-split output
    ``cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)``.
    """
    if x.shape[-1] != GLM_NSA_ROPE_DIM:
        raise ValueError(f"interleaved RoPE slice requires trailing dim 64, got {x.shape[-1]}")
    orig_dtype = x.dtype
    safe_pos = positions.clamp_min(0).to(torch.float32)
    freqs = safe_pos[:, None] * inv_freq.to(device=x.device, dtype=torch.float32)[None, :]
    cos = (freqs.cos() * float(attention_scaling)).to(orig_dtype).to(torch.float32)
    sin = (freqs.sin() * float(attention_scaling)).to(orig_dtype).to(torch.float32)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    xf = x.to(torch.float32)
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(orig_dtype)
    valid = (positions >= 0).view(positions.shape[0], *([1] * (x.ndim - 1)))
    return torch.where(valid, rotated, torch.zeros_like(rotated))


@triton.jit
def _interleaved_rope_qk_kernel(
    QPtr,
    KPtr,
    PosPtr,
    InvFreqPtr,
    QOutPtr,
    KOutPtr,
    q_row_stride,
    q_head_stride,
    k_row_stride,
    q_out_row_stride,
    q_out_head_stride,
    k_out_row_stride,
    attention_scaling,
    HEADS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    pos = tl.load(PosPtr + row)
    pair = tl.arange(0, 32)
    valid = pos >= 0
    safe_pos = tl.where(valid, pos, 0).to(tl.float32)
    freq = safe_pos * tl.load(InvFreqPtr + pair).to(tl.float32)
    cos = (tl.cos(freq) * attention_scaling).to(tl.bfloat16).to(tl.float32)
    sin = (tl.sin(freq) * attention_scaling).to(tl.bfloat16).to(tl.float32)

    if head < HEADS:
        q_base = QPtr + row * q_row_stride + head * q_head_stride
        q1 = tl.load(q_base + 2 * pair).to(tl.float32)
        q2 = tl.load(q_base + 2 * pair + 1).to(tl.float32)
        qr_lo = tl.where(valid, (q1 * cos - q2 * sin).to(tl.bfloat16), 0.0)
        qr_hi = tl.where(valid, (q2 * cos + q1 * sin).to(tl.bfloat16), 0.0)
        qo_base = QOutPtr + row * q_out_row_stride + head * q_out_head_stride
        tl.store(qo_base + pair, qr_lo)
        tl.store(qo_base + 32 + pair, qr_hi)
    else:
        k_base = KPtr + row * k_row_stride
        k1 = tl.load(k_base + 2 * pair).to(tl.float32)
        k2 = tl.load(k_base + 2 * pair + 1).to(tl.float32)
        kr_lo = tl.where(valid, (k1 * cos - k2 * sin).to(tl.bfloat16), 0.0)
        kr_hi = tl.where(valid, (k2 * cos + k1 * sin).to(tl.bfloat16), 0.0)
        ko_base = KOutPtr + row * k_out_row_stride
        tl.store(ko_base + pair, kr_lo)
        tl.store(ko_base + 32 + pair, kr_hi)


def apply_interleaved_rope_qk(
    q_rope: torch.Tensor,
    k_rope: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    attention_scaling: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate ``q_rope [rows, heads, 64]`` and ``k_rope [rows, 64]`` with 64-dim interleaved RoPE."""
    rows, heads, q_dim = q_rope.shape
    if q_dim != GLM_NSA_ROPE_DIM or k_rope.shape != (rows, GLM_NSA_ROPE_DIM):
        raise ValueError("GLM_NSA RoPE expects q_rope [rows, heads, 64] and k_rope [rows, 64]")
    if q_rope.device.type != "cuda":
        qr = apply_interleaved_rope_reference(q_rope, positions, inv_freq, attention_scaling=attention_scaling)
        kr = apply_interleaved_rope_reference(k_rope, positions, inv_freq, attention_scaling=attention_scaling)
        if q_out is not None:
            q_out.copy_(qr)
            qr = q_out
        if k_out is not None:
            k_out.copy_(kr)
            kr = k_out
        return qr, kr
    q_dst = torch.empty_like(q_rope) if q_out is None else q_out
    k_dst = torch.empty_like(k_rope) if k_out is None else k_out
    torch.library.wrap_triton(_interleaved_rope_qk_kernel)[(rows, heads + 1)](
        q_rope,
        k_rope,
        positions,
        inv_freq,
        q_dst,
        k_dst,
        q_rope.stride(0),
        q_rope.stride(1),
        k_rope.stride(0),
        q_dst.stride(0),
        q_dst.stride(1),
        k_dst.stride(0),
        float(attention_scaling),
        HEADS=heads,
        num_warps=2,
    )
    return q_dst, k_dst


# ---------------------------------------------------------------------------
# 656-byte GLM_NSA Latent + BF16 k_rope Cache Writer & Dequantizer
# ---------------------------------------------------------------------------


@triton.jit
def _write_glm_nsa_cache_kernel(
    LatentPtr,
    KRopePtr,
    SlotsPtr,
    CacheU8Ptr,
    CacheF32Ptr,
    CacheBF16Ptr,
    latent_row_stride,
    krope_row_stride,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(SlotsPtr + row).to(tl.int64)
    if slot < 0:
        return
    # Quantize 512-dim BF16 latent into 4 x 128 E4M3 groups + 4 x FP32 scales.
    for g in tl.static_range(4):
        cols = g * 128 + tl.arange(0, 128)
        vals = tl.load(LatentPtr + row * latent_row_stride + cols).to(tl.float32)
        amax = tl.max(tl.abs(vals), axis=0)
        scale = tl.where(amax > 0.0, tl.div_rn(amax, 448.0), 1.0)
        scaled = tl.where(amax > 0.0, tl.div_rn(vals, scale), 0.0)
        q = tl.minimum(tl.maximum(scaled, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(CacheU8Ptr + slot * 656 + cols, q.to(tl.uint8, bitcast=True))
        tl.store(CacheF32Ptr + slot * (656 // 4) + (512 // 4) + g, tl.where(amax > 0.0, scale, 0.0))

    rope_cols = tl.arange(0, 64)
    k_rope = tl.load(KRopePtr + row * krope_row_stride + rope_cols).to(tl.bfloat16)
    tl.store(CacheBF16Ptr + slot * (656 // 2) + (528 // 2) + rope_cols, k_rope)


def write_glm_nsa_mla_cache(
    kv_nope_normed: torch.Tensor,
    k_rope_rotated: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
) -> None:
    """Write ``[rows, 512]`` BF16 latent + ``[rows, 64]`` BF16 k_rope into 656-byte cache records."""
    rows = kv_nope_normed.shape[0]
    if (
        kv_nope_normed.shape != (rows, GLM_NSA_NOPE_DIM)
        or kv_nope_normed.dtype != torch.bfloat16
        or k_rope_rotated.shape != (rows, GLM_NSA_ROPE_DIM)
        or k_rope_rotated.dtype != torch.bfloat16
        or slots.shape != (rows,)
        or cache.dtype != torch.uint8
        or cache.shape[-1] != GLM_NSA_RECORD_BYTES
        or not cache.is_contiguous()
    ):
        raise ValueError(
            "GLM_NSA cache writer requires BF16 [rows, 512] latent, BF16 [rows, 64] k_rope, "
            "1D slots, and contiguous uint8 [..., 656] cache"
        )
    flat = cache.reshape(-1, GLM_NSA_RECORD_BYTES)
    if kv_nope_normed.device.type != "cuda":
        for r in range(rows):
            slot = int(slots[r].item())
            if slot < 0:
                continue
            groups = kv_nope_normed[r].float().view(4, 128)
            amax = groups.abs().amax(dim=1)
            scales = torch.where(amax > 0, amax / 448.0, torch.zeros_like(amax))
            safe_scales = torch.where(amax > 0, scales, torch.ones_like(scales))
            q_e4m3 = (groups / safe_scales[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            flat[slot, :512].copy_(q_e4m3.view(torch.uint8).reshape(512))
            flat[slot, 512:528].view(torch.float32).copy_(scales)
            flat[slot, 528:656].view(torch.bfloat16).copy_(k_rope_rotated[r])
        return
    torch.library.wrap_triton(_write_glm_nsa_cache_kernel)[(rows,)](
        kv_nope_normed,
        k_rope_rotated,
        slots,
        flat,
        flat.view(torch.float32),
        flat.view(torch.bfloat16),
        kv_nope_normed.stride(0),
        k_rope_rotated.stride(0),
        num_warps=4,
    )


def dequantize_glm_nsa_records_cpu(records: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference CPU reader unpacking 656-byte GLM_NSA records into ``(latent [N, 512], k_rope [N, 64])`` BF16."""
    flat = records.reshape(-1, GLM_NSA_RECORD_BYTES)
    n = flat.shape[0]
    q = flat[:, :512].view(torch.float8_e4m3fn).to(torch.float32).view(n, 4, 128)
    scales = flat[:, 512:528].view(torch.float32).view(n, 4, 1)
    latent = (q * scales).reshape(n, 512).to(torch.bfloat16)
    k_rope = flat[:, 528:656].view(torch.bfloat16).reshape(n, 64).clone()
    return latent, k_rope


# ---------------------------------------------------------------------------
# SM103 Sparse MLA Kernels over 656-byte GLM_NSA Records
# ---------------------------------------------------------------------------


@triton.jit
def _dequantize_glm_nsa(
    RecordsU8,
    RecordsF32,
    RecordsBF16,
    record,
    valid,
    BLOCK: tl.constexpr,
):
    dims = tl.arange(0, 512)
    groups = tl.arange(0, 4)
    rope_dims = tl.arange(0, 64)
    safe = tl.maximum(record, 0).to(tl.int64)
    values = tl.load(RecordsU8 + safe[:, None] * 656 + dims[None, :], mask=valid[:, None], other=0)
    scales = tl.load(
        RecordsF32 + safe[:, None] * (656 // 4) + (512 // 4) + groups[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    latent = values.to(tl.float8e4nv, bitcast=True).to(tl.float32).reshape(BLOCK, 4, 128)
    latent_bf16 = (latent * scales[:, :, None]).reshape(BLOCK, 512).to(tl.bfloat16)
    k_rope_bf16 = tl.load(
        RecordsBF16 + safe[:, None] * (656 // 2) + (528 // 2) + rope_dims[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    return latent_bf16, k_rope_bf16


@triton.autotune(configs=[_CONFIG], key=[])
@triton.jit
def _glm_nsa_sparse_mla(
    QNope,
    QRope,
    RecordsU8,
    RecordsF32,
    RecordsBF16,
    Selected,
    Counts,
    PageTable,
    Output,
    PartialOut,
    PartialLse,
    qnope_row_stride,
    qnope_head_stride,
    qrope_row_stride,
    qrope_head_stride,
    selected_row_stride,
    page_table_row_stride,
    table_width,
    output_row_stride,
    output_head_stride,
    SCALE_LOG2: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    USE_PAGE_TABLE: tl.constexpr,
):
    row = tl.program_id(0)
    head_block = tl.program_id(1)
    split = tl.program_id(2)
    heads = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    dims = tl.arange(0, 512)
    rope_dims = tl.arange(0, 64)
    columns = tl.arange(0, BLOCK_N)
    count = tl.load(Counts + row)

    q_nope = tl.load(
        QNope + row.to(tl.int64) * qnope_row_stride + heads[:, None] * qnope_head_stride + dims[None, :],
        mask=heads[:, None] < HEADS,
        other=0.0,
    )
    q_rope = tl.load(
        QRope + row.to(tl.int64) * qrope_row_stride + heads[:, None] * qrope_head_stride + rope_dims[None, :],
        mask=heads[:, None] < HEADS,
        other=0.0,
    )

    maximum = tl.full((BLOCK_H,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BLOCK_H,), tl.float32)
    accumulator = tl.zeros((BLOCK_H, 512), tl.float32)

    n_blocks = tl.cdiv(tl.minimum(tl.maximum(count.to(tl.int32), 0), WIDTH), BLOCK_N)
    for tile in range(split, n_blocks, SPLITS):
        column = tile * BLOCK_N + columns
        raw_idx = tl.load(
            Selected + row.to(tl.int64) * selected_row_stride + column,
            mask=(column < WIDTH) & (column < count),
            other=-1,
        )
        if USE_PAGE_TABLE:
            log_valid = raw_idx >= 0
            safe_log = tl.maximum(raw_idx, 0)
            page_col = safe_log // PAGE_TOKENS
            in_table = log_valid & (page_col < table_width)
            safe_col = tl.minimum(page_col, table_width - 1).to(tl.int64)
            phys_page = tl.load(
                PageTable + row.to(tl.int64) * page_table_row_stride + safe_col,
                mask=in_table,
                other=-1,
            )
            valid = in_table & (phys_page >= 0)
            record = tl.where(valid, phys_page * PAGE_TOKENS + (safe_log % PAGE_TOKENS), -1)
        else:
            record = raw_idx
            valid = record >= 0
        latent, k_rope = _dequantize_glm_nsa(RecordsU8, RecordsF32, RecordsBF16, record, valid, BLOCK_N)
        scores = (tl.dot(q_nope, tl.trans(latent)) + tl.dot(q_rope, tl.trans(k_rope))) * SCALE_LOG2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        following = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.math.exp2(maximum - following)
        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - following[:, None]), 0.0)
        accumulator = accumulator * alpha[:, None] + tl.dot(probabilities.to(tl.bfloat16), latent)
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        maximum = following

    attended = normalizer > 0
    output = tl.where(attended[:, None], accumulator / tl.maximum(normalizer, 1.0e-20)[:, None], 0.0)
    if SPLITS == 1:
        tl.store(
            Output + row.to(tl.int64) * output_row_stride + heads[:, None] * output_head_stride + dims[None, :],
            output.to(Output.dtype.element_ty),
            mask=heads[:, None] < HEADS,
        )
    else:
        lse = tl.where(attended, maximum + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
        partial = (split * ROWS + row).to(tl.int64)
        tl.store(PartialOut + (partial * HEADS + heads[:, None]) * 512 + dims[None, :], output, mask=heads[:, None] < HEADS)
        tl.store(PartialLse + partial * HEADS + heads, lse, mask=heads < HEADS)


@triton.autotune(configs=[_COPY_CONFIG], key=[])
@triton.jit
def _gather_glm_nsa_records(
    RecordsU8,
    RecordsF32,
    RecordsBF16,
    Selected,
    Counts,
    PageTable,
    GatheredLatents,
    GatheredKRope,
    Indices,
    selected_row_stride,
    page_table_row_stride,
    table_width,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    USE_PAGE_TABLE: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = column < WIDTH
    count = tl.load(Counts + row)
    raw_idx = tl.load(
        Selected + row.to(tl.int64) * selected_row_stride + column,
        mask=inside & (column < count),
        other=-1,
    )
    if USE_PAGE_TABLE:
        log_valid = raw_idx >= 0
        safe_log = tl.maximum(raw_idx, 0)
        page_col = safe_log // PAGE_TOKENS
        in_table = log_valid & (page_col < table_width)
        safe_col = tl.minimum(page_col, table_width - 1).to(tl.int64)
        phys_page = tl.load(
            PageTable + row.to(tl.int64) * page_table_row_stride + safe_col,
            mask=in_table,
            other=-1,
        )
        valid = in_table & (phys_page >= 0)
        record = tl.where(valid, phys_page * PAGE_TOKENS + (safe_log % PAGE_TOKENS), -1)
    else:
        record = raw_idx
        valid = record >= 0
    slot = row * WIDTH + column
    tl.store(Indices + slot, tl.where(valid, slot, -1), mask=inside)
    latent, k_rope = _dequantize_glm_nsa(RecordsU8, RecordsF32, RecordsBF16, record, valid, BLOCK)
    dims = tl.arange(0, 512)
    rope_dims = tl.arange(0, 64)
    tl.store(GatheredLatents + slot.to(tl.int64)[:, None] * 512 + dims[None, :], latent, mask=valid[:, None])
    tl.store(GatheredKRope + slot.to(tl.int64)[:, None] * 64 + rope_dims[None, :], k_rope, mask=valid[:, None])


@triton.autotune(configs=[_COPY_CONFIG], key=[])
@triton.jit
def _pull_glm_nsa_context(
    RecordsU8,
    RecordsF32,
    RecordsBF16,
    Table,
    End,
    LatentSlab,
    KRopeSlab,
    table_width,
    PAGE_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    first = tl.program_id(0) * BLOCK
    end = tl.load(End)
    if first < end:
        token = first + tl.arange(0, BLOCK)
        live = token < end
        page = tl.load(Table + tl.minimum(token // PAGE_TOKENS, table_width - 1), mask=live, other=0).to(tl.int64)
        record = tl.where(live, page * PAGE_TOKENS + token % PAGE_TOKENS, -1)
        latent, k_rope = _dequantize_glm_nsa(RecordsU8, RecordsF32, RecordsBF16, record, live, BLOCK)
        dims = tl.arange(0, 512)
        rope_dims = tl.arange(0, 64)
        tl.store(LatentSlab + token.to(tl.int64)[:, None] * 512 + dims[None, :], latent, mask=live[:, None])
        tl.store(KRopeSlab + token.to(tl.int64)[:, None] * 64 + rope_dims[None, :], k_rope, mask=live[:, None])


@torch.library.custom_op("flare::sm103_cake_glm_nsa_mla", mutates_args=("output", "scratch"))
def _cake_glm_nsa(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    records: torch.Tensor,
    reads: list[torch.Tensor],
    output: torch.Tensor,
    scratch: list[torch.Tensor],
    handle: int,
) -> None:
    owner = _OWNERS[handle]
    if owner.q_nope is None:
        owner.run_functional(q_nope, q_rope, records, reads, output, scratch)
    else:
        owner.run_cake()


@_cake_glm_nsa.register_fake
def _fake_cake_glm_nsa(q_nope, q_rope, records, reads, output, scratch, handle) -> None:
    pass


def _records_656(cache: torch.Tensor):
    if cache.dtype != torch.uint8 or cache.shape[-1] != GLM_NSA_RECORD_BYTES or not cache.is_contiguous():
        raise ValueError("SM103 GLM_NSA sparse MLA requires contiguous 656-byte uint8 latent records")
    records = cache.reshape(-1, GLM_NSA_RECORD_BYTES)
    return records, records.view(torch.float32), records.view(torch.bfloat16)


def _check_glm_nsa_attention(q_nope: torch.Tensor, q_rope: torch.Tensor, output: torch.Tensor, lengths: torch.Tensor):
    rows, heads, dim = q_nope.shape
    if (
        dim != GLM_NSA_NOPE_DIM
        or q_nope.dtype != torch.bfloat16
        or q_nope.stride(2) != 1
        or q_rope.shape != (rows, heads, GLM_NSA_ROPE_DIM)
        or q_rope.dtype != torch.bfloat16
        or q_rope.stride(2) != 1
        or output.shape != q_nope.shape
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or lengths.shape != (rows,)
        or lengths.dtype != torch.int32
    ):
        raise ValueError(
            "SM103 GLM_NSA sparse MLA requires BF16 [rows, heads, 512] q_nope, BF16 [rows, heads, 64] q_rope, "
            "contiguous BF16 outputs, and int32 selected counts"
        )


def _check_page_table(page_table: torch.Tensor, rows: int) -> None:
    if (
        page_table.ndim != 2
        or page_table.dtype != torch.int32
        or page_table.shape[0] != rows
        or page_table.shape[1] < 1
        or page_table.stride(1) != 1
    ):
        raise ValueError(
            "SM103 GLM_NSA sparse MLA requires int32 [rows, blocks>=1] row-contiguous page_table"
        )


class _GlmNsaCakeAttention:
    """FlashInfer Cake DSA runners over 656-byte records with non-zero 64-dim interleaved RoPE."""

    def __init__(self, q_nope, q_rope, lengths, output, scale, *, slice_rows, latent_rows, session, name, workspace):
        if q_nope.shape[1] != GLM_NSA_HEADS:
            raise ValueError("Cake GLM_NSA sparse MLA requires 64 query heads")
        self.q_nope, self.q_rope, self.lengths, self.output, self.scale = q_nope, q_rope, lengths, output, scale
        self.workspace = workspace
        rows = q_nope.shape[0]
        self.slice_rows = min(rows, slice_rows)
        self.slices = [(start, min(start + self.slice_rows, rows)) for start in range(0, rows, self.slice_rows)]
        try:
            from flashinfer.experimental.cake.cake_dsa_sparse_attention_nondet_train.cake_backend import (
                dsa_train_workspace_size,
            )
        except ModuleNotFoundError:
            from flashinfer.experimental.cake_dsa_train.cake_backend import dsa_train_workspace_size

        width = self.slice_indices(*self.slices[0]).shape[1]
        workspace_bytes = max(
            dsa_train_workspace_size(count, latent_rows, width, device=q_nope.device, backward=False)
            for count in {end - start for start, end in self.slices}
        )
        self.specs = (
            ((latent_rows, GLM_NSA_NOPE_DIM), torch.bfloat16),
            ((latent_rows, GLM_NSA_ROPE_DIM), torch.bfloat16),
            ((workspace_bytes,), torch.uint8),
            ((self.slice_rows, GLM_NSA_HEADS), torch.float32),
            ((self.slice_rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), torch.bfloat16),
        )
        self.handle = _OWNERS.register(self)
        self.latents = torch.empty(0, dtype=torch.bfloat16, device=q_nope.device)
        self.k_rope = torch.empty(0, dtype=torch.bfloat16, device=q_nope.device)
        nbytes = sum((prod(shape) * dtype.itemsize + 255) // 256 * 256 for shape, dtype in self.specs)
        self.plan = native_plan(
            contract=GLM_NSA_CAKE_CONTRACT,
            query=GlmNsaCakeQuery(rows, self.slice_rows, latent_rows),
            device=q_nope.device,
            scratch_bytes=lambda tactic: nbytes,
            materialize=lambda tactic: tactic,
        )
        declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(run=lambda: None)),))
        register_finalizer(session, self.bind, workspace=workspace)

    def views(self):
        if isinstance(self.workspace, ScratchArena):
            return self.workspace.views(*self.specs)
        if not hasattr(self, "_private"):
            self._private = tuple(torch.empty(shape, dtype=dtype, device=self.q_nope.device) for shape, dtype in self.specs)
        return self._private

    def slice_indices(self, start, end):
        raise NotImplementedError

    def prepare_slice(self, q_nope, q_rope, latents, k_rope, indices, lengths, output, lse, residual, workspace):
        try:
            from flashinfer.experimental.cake.cake_dsa_sparse_attention_nondet_train.cake_backend import (
                prepare_dsa_train,
            )
        except ModuleNotFoundError:
            from flashinfer.experimental.cake_dsa_train.cake_backend import prepare_dsa_train

        return prepare_dsa_train(
            q_nope,
            q_rope,
            latents,
            k_rope,
            indices,
            topk_length=lengths,
            softmax_scale=self.scale,
            out=output,
            lse=lse,
            o_lo=residual,
            workspace_buffer=workspace,
            backward=False,
        )

    def bind(self):
        if self.q_nope is None:
            return
        self.latents, self.k_rope, self.forward_workspace, lse, residual = self.views()
        self.lse, self.residual = lse, residual
        self.runners = []
        for start, end in self.slices:
            count = end - start
            self.runners.append(
                self.prepare_slice(
                    self.q_nope[start:end],
                    self.q_rope[start:end],
                    self.latents,
                    self.k_rope,
                    self.slice_indices(start, end),
                    self.lengths[start:end],
                    self.output[start:end],
                    lse[:count],
                    residual[:count],
                    self.forward_workspace,
                )
            )

    def functional(self, *, session):
        self.output_shape = tuple(self.output.shape)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        if self.q_nope is None:
            return
        self.runners = None
        self.q_nope = self.q_rope = self.lengths = self.output = self.workspace = None
        self.latents = self.k_rope = self.forward_workspace = self.lse = self.residual = None
        self._private = None
        if isinstance(self, _GatheredGlmNsaCake):
            self.selected = self.page_table = self.local = None
        else:
            self.positions = self.table = self.end = None

    def local_scratch(self, device):
        return [torch.zeros(shape, dtype=dtype, device=device) for shape, dtype in self.specs]


class _GatheredGlmNsaCake(_GlmNsaCakeAttention):
    """Medium/large decode batches: gather selected 656B records into BF16 latents + k_rope and run Cake."""

    def __init__(
        self,
        q_nope,
        q_rope,
        records,
        selected,
        lengths,
        output,
        scale,
        *,
        page_table=None,
        page_tokens: int = GLM_NSA_PAGE_TOKENS,
        session,
        name,
        workspace,
        examples=None,
    ):
        self.records, self.selected, self.page_table = records, selected, page_table
        self.use_page_table = page_table is not None
        self.width = selected.shape[1]
        slice_rows = min(q_nope.shape[0], CAKE_DECODE_ROWS)
        self.local = declaration_tensor(examples, "glm_nsa.cake.local", (slice_rows, self.width), torch.int32, q_nope.device)
        super().__init__(
            q_nope,
            q_rope,
            lengths,
            output,
            scale,
            slice_rows=slice_rows,
            latent_rows=slice_rows * self.width,
            session=session,
            name=name,
            workspace=workspace,
        )
        self.gather_options = {
            "WIDTH": self.width,
            "BLOCK": _COPY_BLOCK,
            "PAGE_TOKENS": int(page_tokens),
            "USE_PAGE_TABLE": self.use_page_table,
        }
        start, end = self.slices[0]
        self.gather = warmup_triton(
            _gather_glm_nsa_records.fn,
            self._gather_args(start, end),
            self._gather_grid(start, end),
            num_warps=_COPY_CONFIG.num_warps,
            num_stages=_COPY_CONFIG.num_stages,
            **self.gather_options,
        )

    def slice_indices(self, start, end):
        return self.local[: end - start]

    def _gather_args(self, start, end):
        rec_u8, rec_f32, rec_bf16 = self.records
        if self.use_page_table:
            pt_slice = self.page_table[start:end]
            pt_stride = self.page_table.stride(0)
            table_width = int(self.page_table.shape[1])
        else:
            pt_slice = self.selected[start:end]
            pt_stride = 0
            table_width = 1
        return (
            rec_u8,
            rec_f32,
            rec_bf16,
            self.selected[start:end],
            self.lengths[start:end],
            pt_slice,
            self.latents,
            self.k_rope,
            self.local,
            self.selected.stride(0),
            pt_stride,
            table_width,
        )

    def _gather_grid(self, start, end):
        return (end - start, triton.cdiv(self.width, _COPY_BLOCK), 1)

    def rebind_records(self, records):
        self.records = records

    def run_cake(self):
        for (start, end), runner in zip(self.slices, self.runners, strict=True):
            launch_triton(
                _gather_glm_nsa_records,
                self.gather,
                self._gather_args(start, end),
                self._gather_grid(start, end),
                **self.gather_options,
            )
            runner.forward()

    def run_functional(self, q_nope, q_rope, records, reads, output, scratch):
        if self.use_page_table:
            selected, lengths, page_table = reads
            pt_stride = page_table.stride(0)
            table_width = int(page_table.shape[1])
        else:
            selected, lengths = reads
            page_table = None
            pt_stride = 0
            table_width = 1
        latents, k_rope, workspace, lse, residual, local = scratch
        rec_f32 = records.view(torch.float32)
        rec_bf16 = records.view(torch.bfloat16)
        for start, end in self.slices:
            pt_slice = page_table[start:end] if page_table is not None else selected[start:end]
            launch_triton(
                _gather_glm_nsa_records,
                self.gather,
                (
                    records,
                    rec_f32,
                    rec_bf16,
                    selected[start:end],
                    lengths[start:end],
                    pt_slice,
                    latents,
                    k_rope,
                    local,
                    selected.stride(0),
                    pt_stride,
                    table_width,
                ),
                self._gather_grid(start, end),
                **self.gather_options,
            )
            count = end - start
            self.prepare_slice(
                q_nope[start:end],
                q_rope[start:end],
                latents,
                k_rope,
                local[:count],
                lengths[start:end],
                output[start:end],
                lse[:count],
                residual[:count],
                workspace,
            ).forward()


class Sm103GlmNsaSparseMLA:
    """Sparse MLA on SM103 over 656-byte GLM_NSA records (BF16 q_nope [R, 64, 512] + BF16 q_rope [R, 64, 64]).

    When ``page_table`` (int32 ``[rows, blocks]``) is supplied, ``selected`` carries logical token positions
    and logical-to-physical page-table remapping executes fused inside the Triton decode/gather kernels.
    When ``page_table`` is ``None``, ``selected`` carries physical record indices directly.
    """

    def __init__(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        cache: torch.Tensor,
        selected: torch.Tensor,
        cache_lengths: torch.Tensor,
        selected_lengths: torch.Tensor,
        output: torch.Tensor,
        *,
        softmax_scale: float = 0.0625,
        page_table: torch.Tensor | None = None,
        page_tokens: int = GLM_NSA_PAGE_TOKENS,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        del cache_lengths
        rows, heads, _ = q_nope.shape
        _check_glm_nsa_attention(q_nope, q_rope, output, selected_lengths)
        if selected.dtype != torch.int32 or selected.shape[0] != rows or selected.stride(1) != 1:
            raise ValueError("SM103 GLM_NSA sparse MLA requires int32 [rows, width] selections")
        if page_table is not None:
            _check_page_table(page_table, rows)
        self.q_nope, self.q_rope = q_nope, q_rope
        self.selected, self.counts, self.output = selected, selected_lengths, output
        self.page_table = page_table
        self.use_page_table = page_table is not None
        self.records = _records_656(cache)
        self.cake = None
        if rows > TRITON_ROWS:
            self.cake = _GatheredGlmNsaCake(
                q_nope,
                q_rope,
                self.records,
                selected,
                selected_lengths,
                output,
                float(softmax_scale),
                page_table=page_table,
                page_tokens=int(page_tokens),
                session=session,
                name=name,
                workspace=workspace,
                examples=examples,
            )
            return
        self.splits = splits_for(rows)
        self.options = {
            "SCALE_LOG2": float(softmax_scale) * 1.4426950408889634,
            "HEADS": heads,
            "WIDTH": selected.shape[1],
            "ROWS": rows,
            "BLOCK_H": _BLOCK_H,
            "BLOCK_N": _BLOCK_N,
            "SPLITS": self.splits,
            "PAGE_TOKENS": int(page_tokens),
            "USE_PAGE_TABLE": self.use_page_table,
        }
        self.grid = (rows, triton.cdiv(heads, _BLOCK_H), self.splits)
        self.partial = declaration_tensor(examples, "glm_nsa.mla.partial", (PARTIAL_ROWS, heads, GLM_NSA_NOPE_DIM), torch.float32, q_nope.device)
        self.partial_lse = declaration_tensor(examples, "glm_nsa.mla.partial_lse", (PARTIAL_ROWS, heads), torch.float32, q_nope.device)
        self._bind_triton()
        self.compiled = warmup_triton(
            _glm_nsa_sparse_mla.fn,
            self.args,
            self.grid,
            num_warps=_CONFIG.num_warps,
            num_stages=_CONFIG.num_stages,
            **self.options,
        )
        if self.splits > 1:
            self.merge_args = (self.partial, self.partial_lse, output, output.stride(0), output.stride(1))
            self.merge_options = {"HEADS": heads, "DIM": GLM_NSA_NOPE_DIM, "ROWS": rows, "SPLITS": self.splits}
            self.merge_grid = (rows, heads, 1)
            self.merge = warmup_triton(
                _merge_splits.fn,
                self.merge_args,
                self.merge_grid,
                num_warps=_MERGE_CONFIG.num_warps,
                num_stages=_MERGE_CONFIG.num_stages,
                **self.merge_options,
            )

    def _bind_triton(self):
        qn, qr, s, o = self.q_nope, self.q_rope, self.selected, self.output
        rec_u8, rec_f32, rec_bf16 = self.records
        if self.use_page_table:
            pt, pt_stride, table_width = self.page_table, self.page_table.stride(0), int(self.page_table.shape[1])
        else:
            pt, pt_stride, table_width = s, 0, 1
        self.args = (
            qn,
            qr,
            rec_u8,
            rec_f32,
            rec_bf16,
            s,
            self.counts,
            pt,
            o,
            self.partial,
            self.partial_lse,
            qn.stride(0),
            qn.stride(1),
            qr.stride(0),
            qr.stride(1),
            s.stride(0),
            pt_stride,
            table_width,
            o.stride(0),
            o.stride(1),
        )

    def rebind_cache(self, cache: torch.Tensor):
        self.records = _records_656(cache)
        if self.cake is not None:
            self.cake.rebind_records(self.records)
        elif self.q_nope is not None:
            self._bind_triton()

    def functional(self, *, session):
        self.output_shape = tuple(self.output.shape)
        if self.cake is not None:
            self.cake.functional(session=session)
            register_finalizer(session, self._release_examples)
        else:
            self._release_examples()
        return self

    def _release_examples(self):
        self.q_nope = self.q_rope = self.selected = self.counts = self.output = self.page_table = None
        self.args = self.partial = self.partial_lse = self.merge_args = None

    def __call__(
        self,
        q_nope=None,
        q_rope=None,
        selected=None,
        cache_lengths=None,
        selected_lengths=None,
        *,
        page_table=None,
        cache=None,
    ):
        del cache_lengths
        if self.q_nope is None:
            rows = self.output_shape[0]
            if self.use_page_table:
                if page_table is None:
                    raise ValueError("paged Sm103GlmNsaSparseMLA requires page_table at call time")
                _check_page_table(page_table, rows)
            elif page_table is not None:
                raise ValueError("physical-slot Sm103GlmNsaSparseMLA cannot accept page_table at call time")
            records = self.records if cache is None else _records_656(cache)
            output = torch.zeros(self.output_shape, dtype=torch.bfloat16, device=q_nope.device)
            if self.cake is not None:
                scratch = self.cake.local_scratch(q_nope.device)
                scratch.append(torch.empty((self.cake.slice_rows, self.cake.width), dtype=torch.int32, device=q_nope.device))
                reads = [selected, selected_lengths, page_table] if self.use_page_table else [selected, selected_lengths]
                _cake_glm_nsa(q_nope, q_rope, records[0], reads, output, scratch, self.cake.handle)
                return output
            rows, heads, dim = self.output_shape
            partial = torch.empty((self.splits * rows, heads, dim), dtype=torch.float32, device=q_nope.device)
            lse = torch.empty((self.splits * rows, heads), dtype=torch.float32, device=q_nope.device)
            if self.use_page_table:
                pt, pt_stride, table_width = page_table, page_table.stride(0), int(page_table.shape[1])
            else:
                pt, pt_stride, table_width = selected, 0, 1
            args = (
                q_nope,
                q_rope,
                *records,
                selected,
                selected_lengths,
                pt,
                output,
                partial,
                lse,
                q_nope.stride(0),
                q_nope.stride(1),
                q_rope.stride(0),
                q_rope.stride(1),
                selected.stride(0),
                pt_stride,
                table_width,
                output.stride(0),
                output.stride(1),
            )
            launch_triton(_glm_nsa_sparse_mla, self.compiled, args, self.grid, **self.options)
            if self.splits > 1:
                launch_triton(
                    _merge_splits,
                    self.merge,
                    (partial, lse, output, output.stride(0), output.stride(1)),
                    self.merge_grid,
                    **self.merge_options,
                )
            return output
        if self.cake is not None:
            reads = [self.selected, self.counts, self.page_table] if self.use_page_table else [self.selected, self.counts]
            _cake_glm_nsa(
                self.q_nope,
                self.q_rope,
                self.records[0],
                reads,
                self.output,
                [
                    self.cake.latents,
                    self.cake.k_rope,
                    self.cake.forward_workspace,
                    self.cake.lse,
                    self.cake.residual,
                    self.cake.local,
                ],
                self.cake.handle,
            )
            return self.output
        launch_triton(_glm_nsa_sparse_mla, self.compiled, self.args, self.grid, **self.options)
        if self.splits > 1:
            launch_triton(_merge_splits, self.merge, self.merge_args, self.merge_grid, **self.merge_options)
        return self.output


class Sm103GlmNsaPrefillSparseMLA(_GlmNsaCakeAttention):
    """Single-request prefill on SM103 over 64-token 656-byte GLM_NSA pages."""

    def __init__(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        cache: torch.Tensor,
        positions: torch.Tensor,
        selected_lengths: torch.Tensor,
        table: torch.Tensor,
        end: torch.Tensor,
        output: torch.Tensor,
        *,
        softmax_scale: float = 0.0625,
        page_tokens: int = GLM_NSA_PAGE_TOKENS,
        session,
        name: str,
        workspace,
    ):
        _check_glm_nsa_attention(q_nope, q_rope, output, selected_lengths)
        if (
            positions.dtype != torch.int32
            or positions.shape[0] != q_nope.shape[0]
            or positions.stride(1) != 1
            or table.dtype != torch.int32
            or table.ndim != 1
            or table.stride(0) != 1
            or end.shape != (1,)
            or end.dtype != torch.int64
        ):
            raise ValueError(
                "SM103 GLM_NSA prefill sparse MLA requires int32 positions, int32 1D block table, and int64[1] end"
            )
        self.records, self.positions, self.table, self.end = _records_656(cache), positions, table, end
        super().__init__(
            q_nope,
            q_rope,
            selected_lengths,
            output,
            float(softmax_scale),
            slice_rows=CAKE_PREFILL_ROWS,
            latent_rows=table.shape[0] * int(page_tokens),
            session=session,
            name=name,
            workspace=workspace,
        )
        self.pull_options = {"PAGE_TOKENS": int(page_tokens), "BLOCK": _COPY_BLOCK}
        self.pull_grid = (triton.cdiv(table.shape[0] * int(page_tokens), _COPY_BLOCK), 1, 1)
        self.pull = warmup_triton(
            _pull_glm_nsa_context.fn,
            self._pull_args(),
            self.pull_grid,
            num_warps=_COPY_CONFIG.num_warps,
            num_stages=_COPY_CONFIG.num_stages,
            **self.pull_options,
        )

    def slice_indices(self, start, end):
        return self.positions[start:end]

    def _pull_args(self):
        rec_u8, rec_f32, rec_bf16 = self.records
        return (rec_u8, rec_f32, rec_bf16, self.table, self.end, self.latents, self.k_rope, self.table.shape[0])

    def rebind_cache(self, cache: torch.Tensor):
        self.records = _records_656(cache)

    def run_cake(self):
        launch_triton(_pull_glm_nsa_context, self.pull, self._pull_args(), self.pull_grid, **self.pull_options)
        for runner in self.runners:
            runner.forward()

    def run_functional(self, q_nope, q_rope, records, reads, output, scratch):
        positions, lengths, table, end = reads
        latents, k_rope, workspace, lse, residual = scratch
        launch_triton(
            _pull_glm_nsa_context,
            self.pull,
            (records, records.view(torch.float32), records.view(torch.bfloat16), table, end, latents, k_rope, table.shape[0]),
            self.pull_grid,
            **self.pull_options,
        )
        for start, stop in self.slices:
            count = stop - start
            self.prepare_slice(
                q_nope[start:stop],
                q_rope[start:stop],
                latents,
                k_rope,
                positions[start:stop],
                lengths[start:stop],
                output[start:stop],
                lse[:count],
                residual[:count],
                workspace,
            ).forward()

    def __call__(self, q_nope=None, q_rope=None, positions=None, selected_lengths=None, table=None, end=None, *, cache=None):
        if self.q_nope is None:
            output = torch.zeros(self.output_shape, dtype=torch.bfloat16, device=q_nope.device)
            records = self.records if cache is None else _records_656(cache)
            _cake_glm_nsa(
                q_nope,
                q_rope,
                records[0],
                [positions, selected_lengths, table, end],
                output,
                self.local_scratch(q_nope.device),
                self.handle,
            )
            return output
        _cake_glm_nsa(
            self.q_nope,
            self.q_rope,
            self.records[0],
            [self.positions, self.lengths, self.table, self.end],
            self.output,
            [self.latents, self.k_rope, self.forward_workspace, self.lse, self.residual],
            self.handle,
        )
        return self.output
