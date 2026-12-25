"""Headwise RMS normalization and NeoX rotary embeddings into fixed or fresh outputs."""

import contextlib
import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hyperflare_recipes.components.grouped_convolution import _round


@triton.jit
def _norm_rope(source, weight, cosine, sine, output,
               ROWS: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr,
               TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
               ROTARY: tl.constexpr, COS_STRIDE: tl.constexpr, SIN_STRIDE: tl.constexpr,
               EPS: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tl.arange(0, WIDTH)
    token, head = rows // HEADS, rows % HEADS
    values = tl.load(source + token[:, None] * TOKEN_STRIDE + head[:, None] * HEAD_STRIDE
                     + columns[None, :], rows[:, None] < ROWS, 0, eviction_policy="evict_first").to(tl.float32)
    gains = tl.load(weight + columns).to(tl.float32) + 1.0
    inverse = tl.rsqrt(tl.sum(values * values, 1) / WIDTH + EPS)
    normalized = (values * inverse[:, None] * gains[None, :]).to(tl.bfloat16).to(tl.float32)
    partner_columns = tl.where(columns < ROTARY // 2, columns + ROTARY // 2,
                               columns - ROTARY // 2)
    partner_columns = tl.where(columns < ROTARY, partner_columns, columns)
    partners = tl.gather(normalized, tl.broadcast_to(partner_columns[None, :],
                                                   (BLOCK_ROWS, WIDTH)), 1)
    partners = tl.where(columns[None, :] < ROTARY // 2, -partners, partners)
    valid = (rows[:, None] < ROWS) & (columns[None, :] < ROTARY)
    cos = tl.load(cosine + token[:, None] * COS_STRIDE + columns[None, :], valid, 0).to(tl.float32)
    sin = tl.load(sine + token[:, None] * SIN_STRIDE + columns[None, :], valid, 0).to(tl.float32)
    left = (normalized * cos).to(tl.bfloat16).to(tl.float32)
    right = (partners * sin).to(tl.bfloat16).to(tl.float32)
    rotated = (left + right).to(tl.bfloat16).to(tl.float32)
    result = tl.where(columns[None, :] < ROTARY, rotated, normalized)
    tl.store(output + rows[:, None] * WIDTH + columns[None, :], result, rows[:, None] < ROWS)


def head_norm_rope(source, weight, cosine, sine, output, *, eps):
    """Write BF16-rounded head normalization and partial rotation without temporary storage."""
    torch.library.wrap_triton(_norm_rope)[(triton.cdiv(source.shape[0] * source.shape[1], 4),)](
        source, weight, cosine, sine, output, source.shape[0] * source.shape[1],
        source.shape[1], source.shape[2], source.stride(0), source.stride(1),
        cosine.shape[-1], cosine.stride(0), sine.stride(0), eps, 4,
        num_warps=4, enable_fp_fusion=False)


def _launch_device_context(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" and torch.cuda.is_available() else contextlib.nullcontext()


@triton.jit
def _apply_head_norm_mrope(
    values,
    weight,
    token64,
    cols,
    POSITIONS,
    ROPE_COS,
    ROPE_SIN,
    POS_ROW_STRIDE,
    COS_ROW_STRIDE,
    SIN_ROW_STRIDE,
    ROPE_CAPACITY,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    MROPE_SECTION_0: tl.constexpr,
    MROPE_SECTION_1: tl.constexpr,
    EPS: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
):
    if ZERO_CENTERED:
        weight = weight + 1.0
    inverse = tl.rsqrt(tl.sum(values * values, axis=0) / HEAD_DIM + EPS)
    normalized = (values * inverse * weight).to(tl.bfloat16).to(tl.float32)

    half_rot = ROTARY_DIM // 2
    in_rot = cols < ROTARY_DIM
    partner_cols = tl.where(cols < half_rot, cols + half_rot, cols - half_rot)
    partner_cols = tl.where(in_rot, partner_cols, cols)
    partner = tl.gather(normalized, partner_cols, 0)
    partner = tl.where(cols < half_rot, -partner, partner)

    pair = cols % half_rot
    is_height = (pair % 3 == 1) & (pair < 3 * MROPE_SECTION_1)
    is_width = (pair % 3 == 2) & (pair < 3 * (half_rot - MROPE_SECTION_0 - MROPE_SECTION_1))
    axis = tl.where(is_height, 1, tl.where(is_width, 2, 0))
    pos = tl.minimum(
        tl.maximum(
            tl.load(POSITIONS + token64 * POS_ROW_STRIDE + axis, mask=in_rot, other=0).to(tl.int64),
            0,
        ),
        ROPE_CAPACITY - 1,
    )
    cos = tl.load(ROPE_COS + pos * COS_ROW_STRIDE + pair, mask=in_rot, other=1.0).to(tl.bfloat16).to(tl.float32)
    sin = tl.load(ROPE_SIN + pos * SIN_ROW_STRIDE + pair, mask=in_rot, other=0.0).to(tl.bfloat16).to(tl.float32)

    left = (normalized * cos).to(tl.bfloat16).to(tl.float32)
    right = (partner * sin).to(tl.bfloat16).to(tl.float32)
    rotated = (left + right).to(tl.bfloat16).to(tl.float32)
    return tl.where(in_rot, rotated, normalized).to(tl.bfloat16)


@triton.jit
def _qk_head_norm_mrope(QKV, QW, KW, POSITIONS, ROPE_COS, ROPE_SIN, Q_OUT, K_OUT,
                        QKV_ROW_STRIDE, POS_ROW_STRIDE, COS_ROW_STRIDE, SIN_ROW_STRIDE,
                        ROPE_CAPACITY,
                        Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                        ROTARY_DIM: tl.constexpr, MROPE_SECTION_0: tl.constexpr,
                        MROPE_SECTION_1: tl.constexpr, EPS: tl.constexpr,
                        ZERO_CENTERED: tl.constexpr):
    pid = tl.program_id(0)
    total_heads = Q_HEADS + KV_HEADS
    token = pid // total_heads
    head = pid % total_heads
    token64 = token.to(tl.int64)
    is_q = head < Q_HEADS
    cols = tl.arange(0, HEAD_DIM)
    if is_q:
        src_offset = token64 * QKV_ROW_STRIDE + head * (2 * HEAD_DIM) + cols
        weight = tl.load(QW + cols).to(tl.float32)
    else:
        k_head = head - Q_HEADS
        src_offset = (
            token64 * QKV_ROW_STRIDE
            + Q_HEADS * (2 * HEAD_DIM)
            + k_head * HEAD_DIM
            + cols
        )
        weight = tl.load(KW + cols).to(tl.float32)
    values = tl.load(QKV + src_offset, eviction_policy="evict_first").to(tl.float32)
    result = _apply_head_norm_mrope(
        values,
        weight,
        token64,
        cols,
        POSITIONS,
        ROPE_COS,
        ROPE_SIN,
        POS_ROW_STRIDE,
        COS_ROW_STRIDE,
        SIN_ROW_STRIDE,
        ROPE_CAPACITY,
        HEAD_DIM=HEAD_DIM,
        ROTARY_DIM=ROTARY_DIM,
        MROPE_SECTION_0=MROPE_SECTION_0,
        MROPE_SECTION_1=MROPE_SECTION_1,
        EPS=EPS,
        ZERO_CENTERED=ZERO_CENTERED,
    )

    if is_q:
        tl.store(Q_OUT + (token64 * Q_HEADS + head) * HEAD_DIM + cols, result)
    else:
        k_head = head - Q_HEADS
        tl.store(K_OUT + (token64 * KV_HEADS + k_head) * HEAD_DIM + cols, result)


def qk_head_norm_mrope(
    projected_qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_positions: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    *,
    q_heads: int,
    kv_heads: int,
    eps: float,
    head_dim: int = 256,
    rotary_dim: int = 64,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    zero_centered: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm and 3-axis interleaved MRoPE from packed [Q, gate, K, V]."""
    if (
        type(q_heads) is not int
        or type(kv_heads) is not int
        or q_heads <= 0
        or kv_heads <= 0
        or type(eps) not in (int, float)
        or not (eps >= 0)
    ):
        raise ValueError("qk_head_norm_mrope requires positive integer head counts and nonnegative numeric eps")
    expected_cols = q_heads * 2 * head_dim + kv_heads * 2 * head_dim
    if (
        projected_qkv.ndim != 2
        or projected_qkv.shape[0] <= 0
        or projected_qkv.stride(1) != 1
        or projected_qkv.shape[1] != expected_cols
        or projected_qkv.dtype != torch.bfloat16
    ):
        raise ValueError("packed QKV projection must be non-empty row-contiguous BF16 [tokens, q_heads*2*D + kv_heads*2*D]")
    tokens = projected_qkv.shape[0]
    if (
        head_dim <= 0
        or (head_dim & (head_dim - 1)) != 0
        or rotary_dim <= 0
        or rotary_dim > head_dim
        or rotary_dim % 2 != 0
        or len(mrope_section) != 3
        or any(type(section) is not int or section < 0 for section in mrope_section)
        or sum(mrope_section) != rotary_dim // 2
    ):
        raise ValueError("invalid head_dim, rotary_dim, or 3-axis mrope_section geometry")
    if (
        q_weight.shape != (head_dim,)
        or k_weight.shape != (head_dim,)
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
    ):
        raise ValueError("Q/K RMSNorm weights must be contiguous 1D tensors of length head_dim")
    if (
        rope_positions.shape != (tokens, 3)
        or rope_positions.stride(1) != 1
        or rope_cos.ndim != 2
        or rope_cos.shape[0] <= 0
        or rope_cos.shape[1] != rotary_dim // 2
        or rope_sin.shape != rope_cos.shape
        or rope_cos.stride(1) != 1
        or rope_sin.stride(1) != 1
    ):
        raise ValueError("3-axis MRoPE requires [tokens, 3] positions and [capacity, rotary_dim // 2] cos/sin tables")
    device = projected_qkv.device
    if any(tensor.device != device for tensor in (q_weight, k_weight, rope_positions, rope_cos, rope_sin)):
        raise ValueError("qk_head_norm_mrope operands must reside on the same device")

    q_out = torch.empty((tokens, q_heads, head_dim), dtype=projected_qkv.dtype, device=device)
    k_out = torch.empty((tokens, kv_heads, head_dim), dtype=projected_qkv.dtype, device=device)
    with _launch_device_context(device):
        torch.library.wrap_triton(_qk_head_norm_mrope)[(tokens * (q_heads + kv_heads),)](
            projected_qkv,
            q_weight,
            k_weight,
            rope_positions,
            rope_cos,
            rope_sin,
            q_out,
            k_out,
            projected_qkv.stride(0),
            rope_positions.stride(0),
            rope_cos.stride(0),
            rope_sin.stride(0),
            rope_cos.shape[0],
            Q_HEADS=q_heads,
            KV_HEADS=kv_heads,
            HEAD_DIM=head_dim,
            ROTARY_DIM=rotary_dim,
            MROPE_SECTION_0=mrope_section[0],
            MROPE_SECTION_1=mrope_section[1],
            EPS=float(eps),
            ZERO_CENTERED=bool(zero_centered),
            num_warps=2 if tokens >= 512 else 4,
            enable_fp_fusion=False,
        )
    return q_out, k_out


@triton.jit
def _k_head_norm_mrope(KV, KW, POSITIONS, ROPE_COS, ROPE_SIN, K_OUT,
                       KV_ROW_STRIDE, POS_ROW_STRIDE, COS_ROW_STRIDE, SIN_ROW_STRIDE,
                       ROPE_CAPACITY,
                       KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                       ROTARY_DIM: tl.constexpr, MROPE_SECTION_0: tl.constexpr,
                       MROPE_SECTION_1: tl.constexpr, EPS: tl.constexpr,
                       ZERO_CENTERED: tl.constexpr):
    pid = tl.program_id(0)
    token = pid // KV_HEADS
    k_head = pid % KV_HEADS
    token64 = token.to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)
    src_offset = token64 * KV_ROW_STRIDE + k_head * HEAD_DIM + cols
    weight = tl.load(KW + cols).to(tl.float32)
    values = tl.load(KV + src_offset, eviction_policy="evict_first").to(tl.float32)
    result = _apply_head_norm_mrope(
        values,
        weight,
        token64,
        cols,
        POSITIONS,
        ROPE_COS,
        ROPE_SIN,
        POS_ROW_STRIDE,
        COS_ROW_STRIDE,
        SIN_ROW_STRIDE,
        ROPE_CAPACITY,
        HEAD_DIM=HEAD_DIM,
        ROTARY_DIM=ROTARY_DIM,
        MROPE_SECTION_0=MROPE_SECTION_0,
        MROPE_SECTION_1=MROPE_SECTION_1,
        EPS=EPS,
        ZERO_CENTERED=ZERO_CENTERED,
    )

    tl.store(K_OUT + (token64 * KV_HEADS + k_head) * HEAD_DIM + cols, result)


def k_head_norm_mrope(
    projected_kv: torch.Tensor,
    k_weight: torch.Tensor,
    rope_positions: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    *,
    kv_heads: int,
    eps: float,
    head_dim: int = 256,
    rotary_dim: int = 64,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    zero_centered: bool = True,
) -> torch.Tensor:
    """Fused K-only RMSNorm and 3-axis interleaved MRoPE from packed [K, V]."""
    if (
        type(kv_heads) is not int
        or kv_heads <= 0
        or type(eps) not in (int, float)
        or not (eps >= 0)
    ):
        raise ValueError("k_head_norm_mrope requires positive integer kv_heads and nonnegative numeric eps")
    expected_cols = kv_heads * 2 * head_dim
    if (
        projected_kv.ndim != 2
        or projected_kv.shape[0] <= 0
        or projected_kv.stride(1) != 1
        or projected_kv.shape[1] != expected_cols
        or projected_kv.dtype != torch.bfloat16
    ):
        raise ValueError("packed KV projection must be non-empty row-contiguous BF16 [tokens, kv_heads*2*D]")
    tokens = projected_kv.shape[0]
    if (
        head_dim <= 0
        or (head_dim & (head_dim - 1)) != 0
        or rotary_dim <= 0
        or rotary_dim > head_dim
        or rotary_dim % 2 != 0
        or len(mrope_section) != 3
        or any(type(section) is not int or section < 0 for section in mrope_section)
        or sum(mrope_section) != rotary_dim // 2
    ):
        raise ValueError("invalid head_dim, rotary_dim, or 3-axis mrope_section geometry")
    if k_weight.shape != (head_dim,) or not k_weight.is_contiguous():
        raise ValueError("K RMSNorm weight must be a contiguous 1D tensor of length head_dim")
    if (
        rope_positions.shape != (tokens, 3)
        or rope_positions.stride(1) != 1
        or rope_cos.ndim != 2
        or rope_cos.shape[0] <= 0
        or rope_cos.shape[1] != rotary_dim // 2
        or rope_sin.shape != rope_cos.shape
        or rope_cos.stride(1) != 1
        or rope_sin.stride(1) != 1
    ):
        raise ValueError("3-axis MRoPE requires [tokens, 3] positions and [capacity, rotary_dim // 2] cos/sin tables")
    device = projected_kv.device
    if any(tensor.device != device for tensor in (k_weight, rope_positions, rope_cos, rope_sin)):
        raise ValueError("k_head_norm_mrope operands must reside on the same device")

    k_out = torch.empty((tokens, kv_heads, head_dim), dtype=projected_kv.dtype, device=device)
    with _launch_device_context(device):
        torch.library.wrap_triton(_k_head_norm_mrope)[(tokens * kv_heads,)](
            projected_kv,
            k_weight,
            rope_positions,
            rope_cos,
            rope_sin,
            k_out,
            projected_kv.stride(0),
            rope_positions.stride(0),
            rope_cos.stride(0),
            rope_sin.stride(0),
            rope_cos.shape[0],
            KV_HEADS=kv_heads,
            HEAD_DIM=head_dim,
            ROTARY_DIM=rotary_dim,
            MROPE_SECTION_0=mrope_section[0],
            MROPE_SECTION_1=mrope_section[1],
            EPS=float(eps),
            ZERO_CENTERED=bool(zero_centered),
            num_warps=2 if tokens >= 512 else 4,
            enable_fp_fusion=False,
        )
    return k_out


@triton.jit
def _qk_head_norm_mrope_kv_write(
    QKV, QW, KW, POSITIONS, ROPE_COS, ROPE_SIN, SLOTS,
    Q_OUT, K_CACHE, V_CACHE, K_SCALE, V_SCALE,
    QKV_ROW_STRIDE, POS_ROW_STRIDE, COS_ROW_STRIDE, SIN_ROW_STRIDE,
    CACHE_PAGE_STRIDE, CACHE_TOK_STRIDE, CACHE_HEAD_STRIDE,
    V_CACHE_PAGE_STRIDE, V_CACHE_TOK_STRIDE, V_CACHE_HEAD_STRIDE,
    SLOT_CAPACITY, ROPE_CAPACITY,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr, MROPE_SECTION_0: tl.constexpr,
    MROPE_SECTION_1: tl.constexpr, PAGE_SIZE: tl.constexpr, EPS: tl.constexpr,
    ZERO_CENTERED: tl.constexpr, KV_FP8: tl.constexpr,
):
    pid = tl.program_id(0)
    total_heads = Q_HEADS + KV_HEADS
    token = pid // total_heads
    head = pid % total_heads
    is_q = head < Q_HEADS
    token64 = token.to(tl.int64)
    slot = tl.load(SLOTS + token64).to(tl.int64)
    if (not is_q) & ((slot < 0) | (slot >= SLOT_CAPACITY)):
        return
    cols = tl.arange(0, HEAD_DIM)
    if is_q:
        src_offset = token64 * QKV_ROW_STRIDE + head * (2 * HEAD_DIM) + cols
        weight = tl.load(QW + cols).to(tl.float32)
    else:
        k_head = head - Q_HEADS
        src_offset = (
            token64 * QKV_ROW_STRIDE
            + Q_HEADS * (2 * HEAD_DIM)
            + k_head * HEAD_DIM
            + cols
        )
        weight = tl.load(KW + cols).to(tl.float32)
    values = tl.load(QKV + src_offset, eviction_policy="evict_first").to(tl.float32)
    result = _apply_head_norm_mrope(
        values,
        weight,
        token64,
        cols,
        POSITIONS,
        ROPE_COS,
        ROPE_SIN,
        POS_ROW_STRIDE,
        COS_ROW_STRIDE,
        SIN_ROW_STRIDE,
        ROPE_CAPACITY,
        HEAD_DIM=HEAD_DIM,
        ROTARY_DIM=ROTARY_DIM,
        MROPE_SECTION_0=MROPE_SECTION_0,
        MROPE_SECTION_1=MROPE_SECTION_1,
        EPS=EPS,
        ZERO_CENTERED=ZERO_CENTERED,
    )

    if is_q:
        tl.store(Q_OUT + (token64 * Q_HEADS + head) * HEAD_DIM + cols, result)
    else:
        k_head = head - Q_HEADS
        k_head64 = k_head.to(tl.int64)
        page = slot // PAGE_SIZE
        offset = slot - page * PAGE_SIZE
        k_cache_off = (
            page * CACHE_PAGE_STRIDE
            + offset * CACHE_TOK_STRIDE
            + k_head64 * CACHE_HEAD_STRIDE
            + cols
        )
        v_cache_off = (
            page * V_CACHE_PAGE_STRIDE
            + offset * V_CACHE_TOK_STRIDE
            + k_head64 * V_CACHE_HEAD_STRIDE
            + cols
        )
        v_offset = (
            token64 * QKV_ROW_STRIDE
            + Q_HEADS * (2 * HEAD_DIM)
            + (KV_HEADS + k_head) * HEAD_DIM
            + cols
        )
        v_vals = tl.load(QKV + v_offset, eviction_policy="evict_first")
        if KV_FP8:
            k_scale = tl.load(K_SCALE).to(tl.float32)
            v_scale = tl.load(V_SCALE).to(tl.float32)
            k_q = tl.div_rn(result.to(tl.float32), k_scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            v_q = tl.div_rn(v_vals.to(tl.float32), v_scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            tl.store(K_CACHE + k_cache_off, k_q)
            tl.store(V_CACHE + v_cache_off, v_q)
        else:
            tl.store(K_CACHE + k_cache_off, result)
            tl.store(V_CACHE + v_cache_off, v_vals)


@triton.jit
def _k_head_norm_mrope_kv_write(
    KV, KW, POSITIONS, ROPE_COS, ROPE_SIN, SLOTS,
    K_CACHE, V_CACHE, K_SCALE, V_SCALE,
    KV_ROW_STRIDE, POS_ROW_STRIDE, COS_ROW_STRIDE, SIN_ROW_STRIDE,
    CACHE_PAGE_STRIDE, CACHE_TOK_STRIDE, CACHE_HEAD_STRIDE,
    V_CACHE_PAGE_STRIDE, V_CACHE_TOK_STRIDE, V_CACHE_HEAD_STRIDE,
    SLOT_CAPACITY, ROPE_CAPACITY,
    KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr, MROPE_SECTION_0: tl.constexpr,
    MROPE_SECTION_1: tl.constexpr, PAGE_SIZE: tl.constexpr, EPS: tl.constexpr,
    ZERO_CENTERED: tl.constexpr, KV_FP8: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // KV_HEADS
    k_head = pid % KV_HEADS
    token64 = token.to(tl.int64)
    slot = tl.load(SLOTS + token64).to(tl.int64)
    if (slot < 0) | (slot >= SLOT_CAPACITY):
        return
    cols = tl.arange(0, HEAD_DIM)
    src_offset = token64 * KV_ROW_STRIDE + k_head * HEAD_DIM + cols
    weight = tl.load(KW + cols).to(tl.float32)
    values = tl.load(KV + src_offset, eviction_policy="evict_first").to(tl.float32)
    result = _apply_head_norm_mrope(
        values,
        weight,
        token64,
        cols,
        POSITIONS,
        ROPE_COS,
        ROPE_SIN,
        POS_ROW_STRIDE,
        COS_ROW_STRIDE,
        SIN_ROW_STRIDE,
        ROPE_CAPACITY,
        HEAD_DIM=HEAD_DIM,
        ROTARY_DIM=ROTARY_DIM,
        MROPE_SECTION_0=MROPE_SECTION_0,
        MROPE_SECTION_1=MROPE_SECTION_1,
        EPS=EPS,
        ZERO_CENTERED=ZERO_CENTERED,
    )

    k_head64 = k_head.to(tl.int64)
    page = slot // PAGE_SIZE
    offset = slot - page * PAGE_SIZE
    k_cache_off = (
        page * CACHE_PAGE_STRIDE
        + offset * CACHE_TOK_STRIDE
        + k_head64 * CACHE_HEAD_STRIDE
        + cols
    )
    v_cache_off = (
        page * V_CACHE_PAGE_STRIDE
        + offset * V_CACHE_TOK_STRIDE
        + k_head64 * V_CACHE_HEAD_STRIDE
        + cols
    )
    v_offset = token64 * KV_ROW_STRIDE + (KV_HEADS + k_head) * HEAD_DIM + cols
    v_vals = tl.load(KV + v_offset, eviction_policy="evict_first")
    if KV_FP8:
        k_scale = tl.load(K_SCALE).to(tl.float32)
        v_scale = tl.load(V_SCALE).to(tl.float32)
        k_q = tl.div_rn(result.to(tl.float32), k_scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        v_q = tl.div_rn(v_vals.to(tl.float32), v_scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(K_CACHE + k_cache_off, k_q)
        tl.store(V_CACHE + v_cache_off, v_q)
    else:
        tl.store(K_CACHE + k_cache_off, result)
        tl.store(V_CACHE + v_cache_off, v_vals)


def _validate_mrope_kv_cache(
    tokens: int,
    kv_heads: int,
    head_dim: int,
    slots: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    device: torch.device,
) -> tuple[int, bool]:
    if slots.shape != (tokens,) or slots.dtype not in (torch.int32, torch.int64) or not slots.is_contiguous():
        raise ValueError("slot_mapping must be a contiguous 1D int32/int64 tensor of length tokens")
    if (
        k_cache.ndim != 4
        or v_cache.shape != k_cache.shape
        or k_cache.dtype != v_cache.dtype
        or k_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
        or k_cache.shape[0] <= 0
        or k_cache.shape[1] <= 0
        or k_cache.shape[2] != kv_heads
        or k_cache.shape[3] != head_dim
        or k_cache.stride(3) != 1
        or v_cache.stride(3) != 1
        or k_cache.stride(2) < head_dim
        or v_cache.stride(2) < head_dim
        or k_cache.stride(1) < kv_heads * k_cache.stride(2)
        or v_cache.stride(1) < kv_heads * v_cache.stride(2)
        or k_cache.stride(0) < k_cache.shape[1] * k_cache.stride(1)
        or v_cache.stride(0) < v_cache.shape[1] * v_cache.stride(1)
    ):
        raise ValueError("KV caches must be matching 4D FP8/BF16 [pages, page_size, kv_heads, head_dim] tensors")
    kv_fp8 = k_cache.dtype == torch.float8_e4m3fn
    if kv_fp8:
        if (
            k_scale is None
            or v_scale is None
            or k_scale.numel() != 1
            or v_scale.numel() != 1
            or k_scale.dtype != torch.float32
            or v_scale.dtype != torch.float32
        ):
            raise ValueError("FP8 KV cache write requires 1-element float32 k_scale and v_scale tensors")
    check_tensors = (slots, k_cache, v_cache) + ((k_scale, v_scale) if kv_fp8 else ())
    if any(t.device != device for t in check_tensors):
        raise ValueError("mrope KV cache write operands must reside on the same device")
    return k_cache.shape[0] * k_cache.shape[1], kv_fp8


def qk_head_norm_mrope_kv_write(
    projected_qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_positions: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    slots: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    q_heads: int,
    kv_heads: int,
    eps: float,
    head_dim: int = 256,
    rotary_dim: int = 64,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    zero_centered: bool = True,
) -> torch.Tensor:
    """Fused Q/K RMSNorm, 3-axis interleaved MRoPE, and paged FP8/BF16 KV cache append."""
    if (
        type(q_heads) is not int
        or type(kv_heads) is not int
        or q_heads <= 0
        or kv_heads <= 0
        or type(eps) not in (int, float)
        or not (eps >= 0)
    ):
        raise ValueError("qk_head_norm_mrope_kv_write requires positive integer head counts and nonnegative eps")
    expected_cols = q_heads * 2 * head_dim + kv_heads * 2 * head_dim
    if (
        projected_qkv.ndim != 2
        or projected_qkv.shape[0] <= 0
        or projected_qkv.stride(1) != 1
        or projected_qkv.shape[1] != expected_cols
        or projected_qkv.dtype != torch.bfloat16
    ):
        raise ValueError("packed QKV projection must be non-empty row-contiguous BF16 [tokens, q_heads*2*D + kv_heads*2*D]")
    tokens = projected_qkv.shape[0]
    if (
        head_dim <= 0
        or (head_dim & (head_dim - 1)) != 0
        or rotary_dim <= 0
        or rotary_dim > head_dim
        or rotary_dim % 2 != 0
        or len(mrope_section) != 3
        or any(type(section) is not int or section < 0 for section in mrope_section)
        or sum(mrope_section) != rotary_dim // 2
    ):
        raise ValueError("invalid head_dim, rotary_dim, or 3-axis mrope_section geometry")
    if (
        q_weight.shape != (head_dim,)
        or k_weight.shape != (head_dim,)
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
    ):
        raise ValueError("Q/K RMSNorm weights must be contiguous 1D tensors of length head_dim")
    if (
        rope_positions.shape != (tokens, 3)
        or rope_positions.stride(1) != 1
        or rope_cos.ndim != 2
        or rope_cos.shape[0] <= 0
        or rope_cos.shape[1] != rotary_dim // 2
        or rope_sin.shape != rope_cos.shape
        or rope_cos.stride(1) != 1
        or rope_sin.stride(1) != 1
    ):
        raise ValueError("3-axis MRoPE requires [tokens, 3] positions and [capacity, rotary_dim // 2] cos/sin tables")
    device = projected_qkv.device
    if any(tensor.device != device for tensor in (q_weight, k_weight, rope_positions, rope_cos, rope_sin)):
        raise ValueError("qk_head_norm_mrope_kv_write operands must reside on the same device")
    slot_capacity, kv_fp8 = _validate_mrope_kv_cache(
        tokens, kv_heads, head_dim, slots, k_cache, v_cache, k_scale, v_scale, device
    )
    q_out = torch.empty((tokens, q_heads, head_dim), dtype=projected_qkv.dtype, device=device)
    k_dst = k_cache.view(torch.uint8) if kv_fp8 else k_cache
    v_dst = v_cache.view(torch.uint8) if kv_fp8 else v_cache
    dummy_scale = q_weight if not kv_fp8 else k_scale
    with _launch_device_context(device):
        torch.library.wrap_triton(_qk_head_norm_mrope_kv_write)[(tokens * (q_heads + kv_heads),)](
            projected_qkv,
            q_weight,
            k_weight,
            rope_positions,
            rope_cos,
            rope_sin,
            slots,
            q_out,
            k_dst,
            v_dst,
            k_scale if kv_fp8 else dummy_scale,
            v_scale if kv_fp8 else dummy_scale,
            projected_qkv.stride(0),
            rope_positions.stride(0),
            rope_cos.stride(0),
            rope_sin.stride(0),
            k_dst.stride(0),
            k_dst.stride(1),
            k_dst.stride(2),
            v_dst.stride(0),
            v_dst.stride(1),
            v_dst.stride(2),
            slot_capacity,
            rope_cos.shape[0],
            Q_HEADS=q_heads,
            KV_HEADS=kv_heads,
            HEAD_DIM=head_dim,
            ROTARY_DIM=rotary_dim,
            MROPE_SECTION_0=mrope_section[0],
            MROPE_SECTION_1=mrope_section[1],
            PAGE_SIZE=k_cache.shape[1],
            EPS=float(eps),
            ZERO_CENTERED=bool(zero_centered),
            KV_FP8=kv_fp8,
            num_warps=2 if tokens >= 512 else 4,
            enable_fp_fusion=False,
        )
    return q_out


def k_head_norm_mrope_kv_write(
    projected_kv: torch.Tensor,
    k_weight: torch.Tensor,
    rope_positions: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    slots: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    kv_heads: int,
    eps: float,
    head_dim: int = 256,
    rotary_dim: int = 64,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    zero_centered: bool = True,
) -> None:
    """Cache-only fused K RMSNorm, 3-axis interleaved MRoPE, and paged FP8/BF16 KV cache append."""
    if type(kv_heads) is not int or kv_heads <= 0 or type(eps) not in (int, float) or not (eps >= 0):
        raise ValueError("k_head_norm_mrope_kv_write requires positive integer kv_heads and nonnegative eps")
    expected_cols = kv_heads * 2 * head_dim
    if (
        projected_kv.ndim != 2
        or projected_kv.shape[0] <= 0
        or projected_kv.stride(1) != 1
        or projected_kv.shape[1] != expected_cols
        or projected_kv.dtype != torch.bfloat16
    ):
        raise ValueError("packed KV projection must be non-empty row-contiguous BF16 [tokens, kv_heads*2*D]")
    tokens = projected_kv.shape[0]
    if (
        head_dim <= 0
        or (head_dim & (head_dim - 1)) != 0
        or rotary_dim <= 0
        or rotary_dim > head_dim
        or rotary_dim % 2 != 0
        or len(mrope_section) != 3
        or any(type(section) is not int or section < 0 for section in mrope_section)
        or sum(mrope_section) != rotary_dim // 2
    ):
        raise ValueError("invalid head_dim, rotary_dim, or 3-axis mrope_section geometry")
    if k_weight.shape != (head_dim,) or not k_weight.is_contiguous():
        raise ValueError("K RMSNorm weight must be a contiguous 1D tensor of length head_dim")
    if (
        rope_positions.shape != (tokens, 3)
        or rope_positions.stride(1) != 1
        or rope_cos.ndim != 2
        or rope_cos.shape[0] <= 0
        or rope_cos.shape[1] != rotary_dim // 2
        or rope_sin.shape != rope_cos.shape
        or rope_cos.stride(1) != 1
        or rope_sin.stride(1) != 1
    ):
        raise ValueError("3-axis MRoPE requires [tokens, 3] positions and [capacity, rotary_dim // 2] cos/sin tables")
    device = projected_kv.device
    if any(tensor.device != device for tensor in (k_weight, rope_positions, rope_cos, rope_sin)):
        raise ValueError("k_head_norm_mrope_kv_write operands must reside on the same device")
    slot_capacity, kv_fp8 = _validate_mrope_kv_cache(
        tokens, kv_heads, head_dim, slots, k_cache, v_cache, k_scale, v_scale, device
    )
    k_dst = k_cache.view(torch.uint8) if kv_fp8 else k_cache
    v_dst = v_cache.view(torch.uint8) if kv_fp8 else v_cache
    dummy_scale = k_weight if not kv_fp8 else k_scale
    with _launch_device_context(device):
        torch.library.wrap_triton(_k_head_norm_mrope_kv_write)[(tokens * kv_heads,)](
            projected_kv,
            k_weight,
            rope_positions,
            rope_cos,
            rope_sin,
            slots,
            k_dst,
            v_dst,
            k_scale if kv_fp8 else dummy_scale,
            v_scale if kv_fp8 else dummy_scale,
            projected_kv.stride(0),
            rope_positions.stride(0),
            rope_cos.stride(0),
            rope_sin.stride(0),
            k_dst.stride(0),
            k_dst.stride(1),
            k_dst.stride(2),
            v_dst.stride(0),
            v_dst.stride(1),
            v_dst.stride(2),
            slot_capacity,
            rope_cos.shape[0],
            KV_HEADS=kv_heads,
            HEAD_DIM=head_dim,
            ROTARY_DIM=rotary_dim,
            MROPE_SECTION_0=mrope_section[0],
            MROPE_SECTION_1=mrope_section[1],
            PAGE_SIZE=k_cache.shape[1],
            EPS=float(eps),
            ZERO_CENTERED=bool(zero_centered),
            KV_FP8=kv_fp8,
            num_warps=2 if tokens >= 512 else 4,
            enable_fp_fusion=False,
        )


@triton.jit
def _qk_head_norm_rope_kv_write(
    Q_SRC, K_SRC, V_SRC, QW, KW, COS, SIN, SLOTS,
    Q_OUT, K_CACHE, V_CACHE,
    Q_TOK_STRIDE, Q_HEAD_STRIDE, K_TOK_STRIDE, K_HEAD_STRIDE,
    V_TOK_STRIDE, V_HEAD_STRIDE,
    COS_STRIDE, SIN_STRIDE,
    CACHE_PAGE_STRIDE, CACHE_TOK_STRIDE, CACHE_HEAD_STRIDE,
    SLOT_CAPACITY,
    Q_ROWS: tl.constexpr, K_ROWS: tl.constexpr,
    Q_BLOCKS: tl.constexpr,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, WIDTH: tl.constexpr,
    ROTARY: tl.constexpr, PAGE_SIZE: tl.constexpr, EPS: tl.constexpr,
    ZERO_CENTERED: tl.constexpr, BLOCK_ROWS: tl.constexpr,
):
    """Fused Q/K headwise RMSNorm, partial NeoX RoPE, and paged KV cache append."""
    pid = tl.program_id(0)
    cols = tl.arange(0, WIDTH)
    half_rot = ROTARY // 2
    in_rot = cols < ROTARY
    partner_cols = tl.where(cols < half_rot, cols + half_rot, cols - half_rot)
    partner_cols = tl.where(in_rot, partner_cols, cols)

    if pid < Q_BLOCKS:
        rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        row_mask = rows < Q_ROWS
        row_mask_2d = row_mask[:, None]
        token = rows // Q_HEADS
        head = rows % Q_HEADS
        src_ptr = Q_SRC + token[:, None].to(tl.int64) * Q_TOK_STRIDE + head[:, None] * Q_HEAD_STRIDE + cols[None, :]
        values = tl.load(src_ptr, mask=row_mask_2d, other=0.0, eviction_policy="evict_first").to(tl.float32)
        gains = tl.load(QW + cols).to(tl.float32)
        if ZERO_CENTERED:
            gains = gains + 1.0
        inverse = tl.rsqrt(tl.sum(values * values, axis=1) / WIDTH + EPS)
        normalized = (values * inverse[:, None] * gains[None, :]).to(tl.bfloat16).to(tl.float32)
        partners = tl.gather(normalized, tl.broadcast_to(partner_cols[None, :], (BLOCK_ROWS, WIDTH)), 1)
        partners = tl.where(cols[None, :] < half_rot, -partners, partners)
        valid = row_mask_2d & in_rot[None, :]
        cos = tl.load(COS + token[:, None].to(tl.int64) * COS_STRIDE + cols[None, :], mask=valid, other=0.0).to(tl.float32)
        sin = tl.load(SIN + token[:, None].to(tl.int64) * SIN_STRIDE + cols[None, :], mask=valid, other=0.0).to(tl.float32)
        left = (normalized * cos).to(tl.bfloat16).to(tl.float32)
        right = (partners * sin).to(tl.bfloat16).to(tl.float32)
        rotated = (left + right).to(tl.bfloat16).to(tl.float32)
        result = tl.where(in_rot[None, :], rotated, normalized)
        tl.store(Q_OUT + rows[:, None].to(tl.int64) * WIDTH + cols[None, :], result, mask=row_mask_2d)
    else:
        k_pid = pid - Q_BLOCKS
        rows = k_pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        row_mask = rows < K_ROWS
        token = rows // KV_HEADS
        k_head = rows % KV_HEADS
        slots = tl.load(SLOTS + token, mask=row_mask, other=-1).to(tl.int64)
        active = row_mask & (slots >= 0) & (slots < SLOT_CAPACITY)
        active_2d = active[:, None]
        src_ptr = K_SRC + token[:, None].to(tl.int64) * K_TOK_STRIDE + k_head[:, None] * K_HEAD_STRIDE + cols[None, :]
        values = tl.load(src_ptr, mask=active_2d, other=0.0, eviction_policy="evict_first").to(tl.float32)
        gains = tl.load(KW + cols).to(tl.float32)
        if ZERO_CENTERED:
            gains = gains + 1.0
        inverse = tl.rsqrt(tl.sum(values * values, axis=1) / WIDTH + EPS)
        normalized = (values * inverse[:, None] * gains[None, :]).to(tl.bfloat16).to(tl.float32)
        partners = tl.gather(normalized, tl.broadcast_to(partner_cols[None, :], (BLOCK_ROWS, WIDTH)), 1)
        partners = tl.where(cols[None, :] < half_rot, -partners, partners)
        valid = active_2d & in_rot[None, :]
        cos = tl.load(COS + token[:, None].to(tl.int64) * COS_STRIDE + cols[None, :], mask=valid, other=0.0).to(tl.float32)
        sin = tl.load(SIN + token[:, None].to(tl.int64) * SIN_STRIDE + cols[None, :], mask=valid, other=0.0).to(tl.float32)
        left = (normalized * cos).to(tl.bfloat16).to(tl.float32)
        right = (partners * sin).to(tl.bfloat16).to(tl.float32)
        rotated = (left + right).to(tl.bfloat16).to(tl.float32)
        result = tl.where(in_rot[None, :], rotated, normalized)

        page = slots // PAGE_SIZE
        offset = slots - page * PAGE_SIZE
        cache_off = (
            page[:, None] * CACHE_PAGE_STRIDE
            + offset[:, None] * CACHE_TOK_STRIDE
            + k_head[:, None] * CACHE_HEAD_STRIDE
            + cols[None, :]
        )
        tl.store(K_CACHE + cache_off, result.to(tl.bfloat16).to(K_CACHE.dtype.element_ty), mask=active_2d)
        v_ptr = V_SRC + token[:, None].to(tl.int64) * V_TOK_STRIDE + k_head[:, None] * V_HEAD_STRIDE + cols[None, :]
        v_vals = tl.load(v_ptr, mask=active_2d, other=0.0, eviction_policy="evict_first")
        tl.store(V_CACHE + cache_off, v_vals.to(V_CACHE.dtype.element_ty), mask=active_2d)


@triton.jit
def _k_head_norm_rope_kv_write(
    K_SRC, V_SRC, KW, COS, SIN, SLOTS,
    K_CACHE, V_CACHE,
    K_TOK_STRIDE, K_HEAD_STRIDE,
    V_TOK_STRIDE, V_HEAD_STRIDE,
    COS_STRIDE, SIN_STRIDE,
    CACHE_PAGE_STRIDE, CACHE_TOK_STRIDE, CACHE_HEAD_STRIDE,
    SLOT_CAPACITY,
    K_ROWS: tl.constexpr,
    KV_HEADS: tl.constexpr, WIDTH: tl.constexpr,
    ROTARY: tl.constexpr, PAGE_SIZE: tl.constexpr, EPS: tl.constexpr,
    ZERO_CENTERED: tl.constexpr, BLOCK_ROWS: tl.constexpr,
):
    """Cache-only K headwise RMSNorm, partial NeoX RoPE, and paged KV cache append."""
    pid = tl.program_id(0)
    cols = tl.arange(0, WIDTH)
    half_rot = ROTARY // 2
    in_rot = cols < ROTARY
    partner_cols = tl.where(cols < half_rot, cols + half_rot, cols - half_rot)
    partner_cols = tl.where(in_rot, partner_cols, cols)

    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row_mask = rows < K_ROWS
    token = rows // KV_HEADS
    k_head = rows % KV_HEADS
    slots = tl.load(SLOTS + token, mask=row_mask, other=-1).to(tl.int64)
    active = row_mask & (slots >= 0) & (slots < SLOT_CAPACITY)
    active_2d = active[:, None]
    src_ptr = K_SRC + token[:, None].to(tl.int64) * K_TOK_STRIDE + k_head[:, None] * K_HEAD_STRIDE + cols[None, :]
    values = tl.load(src_ptr, mask=active_2d, other=0.0, eviction_policy="evict_first").to(tl.float32)
    gains = tl.load(KW + cols).to(tl.float32)
    if ZERO_CENTERED:
        gains = gains + 1.0
    inverse = tl.rsqrt(tl.sum(values * values, axis=1) / WIDTH + EPS)
    normalized = (values * inverse[:, None] * gains[None, :]).to(tl.bfloat16).to(tl.float32)
    partners = tl.gather(normalized, tl.broadcast_to(partner_cols[None, :], (BLOCK_ROWS, WIDTH)), 1)
    partners = tl.where(cols[None, :] < half_rot, -partners, partners)
    valid = active_2d & in_rot[None, :]
    cos = tl.load(COS + token[:, None].to(tl.int64) * COS_STRIDE + cols[None, :], mask=valid, other=0.0).to(tl.float32)
    sin = tl.load(SIN + token[:, None].to(tl.int64) * SIN_STRIDE + cols[None, :], mask=valid, other=0.0).to(tl.float32)
    left = (normalized * cos).to(tl.bfloat16).to(tl.float32)
    right = (partners * sin).to(tl.bfloat16).to(tl.float32)
    rotated = (left + right).to(tl.bfloat16).to(tl.float32)
    result = tl.where(in_rot[None, :], rotated, normalized)

    page = slots // PAGE_SIZE
    offset = slots - page * PAGE_SIZE
    cache_off = (
        page[:, None] * CACHE_PAGE_STRIDE
        + offset[:, None] * CACHE_TOK_STRIDE
        + k_head[:, None] * CACHE_HEAD_STRIDE
        + cols[None, :]
    )
    tl.store(K_CACHE + cache_off, result.to(tl.bfloat16).to(K_CACHE.dtype.element_ty), mask=active_2d)
    v_ptr = V_SRC + token[:, None].to(tl.int64) * V_TOK_STRIDE + k_head[:, None] * V_HEAD_STRIDE + cols[None, :]
    v_vals = tl.load(v_ptr, mask=active_2d, other=0.0, eviction_policy="evict_first")
    tl.store(V_CACHE + cache_off, v_vals.to(V_CACHE.dtype.element_ty), mask=active_2d)


def qk_head_norm_rope_kv_write(
    query: torch.Tensor | None,
    key: torch.Tensor,
    value: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    slots: torch.Tensor,
    q_out: torch.Tensor | None,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    eps: float,
    zero_centered: bool = True,
) -> None:
    """Fused Q/K headwise RMSNorm, partial NeoX RoPE, and paged KV cache write in one launch.

    When ``query``, ``q_weight``, and ``q_out`` are all ``None``, only the K normalization,
    rotation, and K/V cache writes execute (cache-only prefill tail layer).
    """
    cache_only = query is None
    if (q_weight is None) != cache_only or (q_out is None) != cache_only:
        raise ValueError("query, q_weight, and q_out must either all be provided or all be None")
    if type(eps) not in (int, float) or not (eps >= 0):
        raise ValueError("qk_head_norm_rope_kv_write requires nonnegative numeric eps")
    if (
        key.ndim != 3
        or value.ndim != 3
        or key.shape != value.shape
        or key.shape[0] <= 0
        or key.shape[1] <= 0
        or key.stride(2) != 1
        or value.stride(2) != 1
        or key.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
    ):
        raise ValueError("key and value must be non-empty BF16 [tokens, kv_heads, head_dim] with unit inner stride")
    tokens, kv_heads, head_dim = key.shape
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError("head_dim must be a positive power of two")
    if (
        k_weight.shape != (head_dim,)
        or not k_weight.is_contiguous()
        or k_weight.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("k_weight must be a contiguous 1D BF16/FP32 tensor of length head_dim")
    if (
        cosine.ndim != 2
        or sine.ndim != 2
        or cosine.shape != sine.shape
        or cosine.shape[0] != tokens
        or not 0 < cosine.shape[1] <= head_dim
        or cosine.shape[1] % 2 != 0
        or cosine.stride(1) != 1
        or sine.stride(1) != 1
        or cosine.dtype not in (torch.bfloat16, torch.float32)
        or sine.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("cosine and sine must be [tokens, rotary_dim] BF16/FP32 tensors with unit inner stride")
    if (
        slots.shape != (tokens,)
        or not slots.is_contiguous()
        or slots.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("slots must be a contiguous 1D int32/int64 tensor of length tokens")
    if (
        k_cache.ndim != 4
        or v_cache.shape != k_cache.shape
        or v_cache.stride() != k_cache.stride()
        or v_cache.dtype != k_cache.dtype
        or k_cache.shape[0] <= 0
        or k_cache.shape[1] <= 0
        or k_cache.shape[2:] != (kv_heads, head_dim)
        or k_cache.stride(3) != 1
        or k_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
    ):
        raise ValueError("k_cache and v_cache must match as 4D [pages, page_size, kv_heads, head_dim] FP8/BF16 caches")
    device = key.device
    operands = [key, value, k_weight, cosine, sine, slots, k_cache, v_cache]
    if not cache_only:
        if (
            query.ndim != 3
            or query.shape[0] != tokens
            or query.shape[1] <= 0
            or query.shape[2] != head_dim
            or query.stride(2) != 1
            or query.dtype != torch.bfloat16
        ):
            raise ValueError("query must be BF16 [tokens, q_heads, head_dim] with unit inner stride")
        if (
            q_weight.shape != (head_dim,)
            or not q_weight.is_contiguous()
            or q_weight.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError("q_weight must be a contiguous 1D BF16/FP32 tensor of length head_dim")
        if (
            q_out.shape != query.shape
            or not q_out.is_contiguous()
            or q_out.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        ):
            raise ValueError("q_out must be contiguous BF16/FP8 [tokens, q_heads, head_dim]")
        operands.extend((query, q_weight, q_out))
    if any(tensor.device != device for tensor in operands):
        raise ValueError("qk_head_norm_rope_kv_write operands must reside on the same device")

    rotary_dim = cosine.shape[1]
    page_size = k_cache.shape[1]
    slot_capacity = k_cache.shape[0] * page_size
    block_rows = 4
    k_rows = tokens * kv_heads
    k_blocks = triton.cdiv(k_rows, block_rows)

    if cache_only:
        torch.library.wrap_triton(_k_head_norm_rope_kv_write)[(k_blocks,)](
            key,
            value,
            k_weight,
            cosine,
            sine,
            slots,
            k_cache,
            v_cache,
            key.stride(0),
            key.stride(1),
            value.stride(0),
            value.stride(1),
            cosine.stride(0),
            sine.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            slot_capacity,
            K_ROWS=k_rows,
            KV_HEADS=kv_heads,
            WIDTH=head_dim,
            ROTARY=rotary_dim,
            PAGE_SIZE=page_size,
            EPS=float(eps),
            ZERO_CENTERED=bool(zero_centered),
            BLOCK_ROWS=block_rows,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return

    q_heads = query.shape[1]
    q_rows = tokens * q_heads
    q_blocks = triton.cdiv(q_rows, block_rows)
    torch.library.wrap_triton(_qk_head_norm_rope_kv_write)[(q_blocks + k_blocks,)](
        query,
        key,
        value,
        q_weight,
        k_weight,
        cosine,
        sine,
        slots,
        q_out,
        k_cache,
        v_cache,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        cosine.stride(0),
        sine.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        slot_capacity,
        Q_ROWS=q_rows,
        K_ROWS=k_rows,
        Q_BLOCKS=q_blocks,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        WIDTH=head_dim,
        ROTARY=rotary_dim,
        PAGE_SIZE=page_size,
        EPS=float(eps),
        ZERO_CENTERED=bool(zero_centered),
        BLOCK_ROWS=block_rows,
        num_warps=4,
        enable_fp_fusion=False,
    )


_MAX_QKV_QWEN3_HEAD_DIM = 256


@triton.jit
def _qkv_qwen3_norm_rope(
    QKV,
    QW,
    KW,
    CosSin,
    QOut,
    KOut,
    VOut,
    QKV_STRIDE: tl.constexpr,
    CS_STRIDE: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    H_PER_CTA: tl.constexpr,
):
    group = tl.program_id(0)
    token = tl.program_id(1)
    head0 = group * H_PER_CTA
    heads = head0 + tl.arange(0, H_PER_CTA)
    cols = tl.arange(0, HALF_BLOCK)
    col_valid = cols < HALF
    valid = col_valid[None, :]
    src_base = token * QKV_STRIDE + heads[:, None] * HEAD_DIM
    if head0 < Q_HEADS + KV_HEADS:
        is_q = head0 < Q_HEADS
        w_ptr = QW if is_q else KW
        w0 = tl.load(w_ptr + cols, mask=col_valid, other=0.0).to(tl.float32)[None, :]
        w1 = tl.load(w_ptr + HALF + cols, mask=col_valid, other=0.0).to(tl.float32)[None, :]
        cs_base = token * CS_STRIDE
        c = tl.load(CosSin + cs_base + cols, mask=col_valid, other=0.0).to(tl.float32)[None, :]
        s = tl.load(CosSin + cs_base + HALF + cols, mask=col_valid, other=0.0).to(tl.float32)[None, :]
        x0 = tl.load(QKV + src_base + cols[None, :], mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x1 = tl.load(QKV + src_base + HALF + cols[None, :], mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        sum_sq = tl.sum(x0 * x0 + x1 * x1, axis=1)
        inv = libdevice.rsqrt(tl.div_rn(sum_sq, float(HEAD_DIM)) + EPS)[:, None]
        y0 = _round(w0 * _round(x0 * inv).to(tl.float32)).to(tl.float32)
        y1 = _round(w1 * _round(x1 * inv).to(tl.float32)).to(tl.float32)
        out0 = _round(_round(y0 * c).to(tl.float32) + _round((-y1) * s).to(tl.float32))
        out1 = _round(_round(y1 * c).to(tl.float32) + _round(y0 * s).to(tl.float32))
        if is_q:
            dst_base = (token * Q_HEADS + heads[:, None]) * HEAD_DIM
            tl.store(QOut + dst_base + cols[None, :], out0, mask=valid)
            tl.store(QOut + dst_base + HALF + cols[None, :], out1, mask=valid)
        else:
            k_heads = heads - Q_HEADS
            dst_base = (token * KV_HEADS + k_heads[:, None]) * HEAD_DIM
            tl.store(KOut + dst_base + cols[None, :], out0, mask=valid)
            tl.store(KOut + dst_base + HALF + cols[None, :], out1, mask=valid)
    else:
        v_heads = heads - (Q_HEADS + KV_HEADS)
        v0 = tl.load(QKV + src_base + cols[None, :], mask=valid, other=0, eviction_policy="evict_first")
        v1 = tl.load(QKV + src_base + HALF + cols[None, :], mask=valid, other=0, eviction_policy="evict_first")
        dst_base = (token * KV_HEADS + v_heads[:, None]) * HEAD_DIM
        tl.store(VOut + dst_base + cols[None, :], v0, mask=valid)
        tl.store(VOut + dst_base + HALF + cols[None, :], v1, mask=valid)


def _head_group_launch_config(head_dim: int, *head_counts: int) -> tuple[int, int, int]:
    half_block = max(16, triton.next_power_of_2(head_dim // 2))
    max_heads = 8 if half_block <= 64 else 4
    heads_per_cta = 1
    for candidate in (8, 4, 2, 1):
        if candidate <= max_heads and all(count % candidate == 0 for count in head_counts):
            heads_per_cta = candidate
            break
    if half_block <= 64:
        num_warps = heads_per_cta if heads_per_cta >= 4 else 1
    else:
        num_warps = max(2, heads_per_cta)
    return half_block, heads_per_cta, num_warps


def _qkv_qwen3_norm_rope_config(q_heads: int, kv_heads: int, head_dim: int) -> tuple[int, int, int]:
    return _head_group_launch_config(head_dim, q_heads, kv_heads)


def rotary_cos_sin(
    positions: torch.Tensor,
    inverse: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute packed [tokens, rotary_dim] (cos, sin) values for one step.

    Accepts either 1D token positions or 2D per-axis positions whose first
    column holds the temporal position. Negative positions clamp to zero.
    """
    if positions.ndim == 2:
        positions = positions[:, 0]
    frequencies = positions.clamp_min(0).float()[:, None] * inverse[None]
    return torch.cat((frequencies.cos().to(dtype), frequencies.sin().to(dtype)), -1)


def can_qkv_qwen3_norm_rope(
    projected_qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    value_dim: int | None = None,
    eps: float = 1e-6,
) -> bool:
    """Return whether operands satisfy the fused BF16 Q/K Qwen3RMSNorm + NeoX RoPE + V kernel."""
    if (
        type(q_heads) is not int
        or type(kv_heads) is not int
        or type(head_dim) is not int
        or q_heads <= 0
        or kv_heads <= 0
        or not 2 <= head_dim <= _MAX_QKV_QWEN3_HEAD_DIM
        or head_dim % 2 != 0
        or (value_dim is not None and (type(value_dim) is not int or value_dim != head_dim))
        or type(eps) not in (int, float)
        or not math.isfinite(eps)
        or eps < 0
    ):
        return False
    expected_cols = (q_heads + 2 * kv_heads) * head_dim
    if (
        not projected_qkv.is_cuda
        or projected_qkv.dtype != torch.bfloat16
        or projected_qkv.ndim != 2
        or not 0 < projected_qkv.shape[0] <= 65535
        or projected_qkv.shape[1] != expected_cols
        or projected_qkv.stride(0) < 0
        or projected_qkv.stride(1) != 1
    ):
        return False
    device = projected_qkv.device
    tokens = projected_qkv.shape[0]
    if (
        not q_weight.is_cuda
        or not k_weight.is_cuda
        or not cos_sin.is_cuda
        or q_weight.device != device
        or k_weight.device != device
        or cos_sin.device != device
        or q_weight.dtype != torch.bfloat16
        or k_weight.dtype != torch.bfloat16
        or cos_sin.dtype != torch.bfloat16
        or q_weight.shape != (head_dim,)
        or k_weight.shape != (head_dim,)
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
        or cos_sin.ndim != 2
        or cos_sin.shape != (tokens, head_dim)
        or cos_sin.stride(0) < 0
        or cos_sin.stride(1) != 1
    ):
        return False
    max_stride = max(projected_qkv.stride(0), expected_cols, cos_sin.stride(0))
    return tokens * max_stride < 2**31


def qkv_qwen3_norm_rope(
    projected_qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K Qwen3RMSNorm, full NeoX RoPE, and contiguous V extraction from packed [Q, K, V].

    Matches Qwen3RMSNorm BF16 rounding (rounding normalized values to BF16 before multiplying
    by BF16 weights) and BF16 NeoX rotary rounding while emitting contiguous (q, k, v) tensors.
    """
    if not can_qkv_qwen3_norm_rope(
        projected_qkv, q_weight, k_weight, cos_sin,
        q_heads=q_heads, kv_heads=kv_heads, head_dim=head_dim, eps=eps,
    ):
        raise ValueError(
            "qkv_qwen3_norm_rope requires matching CUDA BF16 packed [Q, K, V], "
            "contiguous Q/K norm weights, and [tokens, head_dim] (cos, sin) with even head_dim <= 256"
        )
    tokens = projected_qkv.shape[0]
    device = projected_qkv.device
    half = head_dim // 2
    half_block, heads_per_cta, num_warps = _qkv_qwen3_norm_rope_config(q_heads, kv_heads, head_dim)
    q_out = torch.empty((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    k_out = torch.empty((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    v_out = torch.empty((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    grid = ((q_heads + 2 * kv_heads) // heads_per_cta, tokens)
    torch.library.wrap_triton(_qkv_qwen3_norm_rope)[grid](
        projected_qkv,
        q_weight,
        k_weight,
        cos_sin,
        q_out,
        k_out,
        v_out,
        projected_qkv.stride(0),
        cos_sin.stride(0),
        q_heads,
        kv_heads,
        head_dim,
        half,
        half_block,
        float(eps),
        heads_per_cta,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return q_out, k_out, v_out


@triton.jit
def _context_kv_qwen3_norm_rope_scatter(
    KV, KWeights, CosSin, Slots, CacheBase, KVOffsets,
    KV_STRIDE: tl.constexpr, CS_STRIDE: tl.constexpr,
    CACHE_ROW_STRIDE, CACHE_TOK_STRIDE, CACHE_HEAD_STRIDE, SLOT_CAPACITY,
    WINDOW: tl.constexpr, KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr, HALF_BLOCK: tl.constexpr, EPS: tl.constexpr, H_PER_CTA: tl.constexpr,
    CACHE_BF16: tl.constexpr = False,
):
    token = tl.program_id(0)
    slot = tl.load(Slots + token).to(tl.int64)
    if (slot < 0) | (slot >= SLOT_CAPACITY):
        return
    groups_per_layer: tl.constexpr = KV_HEADS // H_PER_CTA
    pid_y = tl.program_id(1)
    layer = pid_y // groups_per_layer
    heads = (pid_y % groups_per_layer) * H_PER_CTA + tl.arange(0, H_PER_CTA)
    cols = tl.arange(0, HALF_BLOCK)
    col_valid = cols < HALF
    valid = col_valid[None, :]

    layer64 = layer.to(tl.int64)
    w_base = layer64 * HEAD_DIM
    w0 = tl.load(KWeights + w_base + cols, mask=col_valid, other=0.0).to(tl.float32)[None, :]
    w1 = tl.load(KWeights + w_base + HALF + cols, mask=col_valid, other=0.0).to(tl.float32)[None, :]

    token64 = token.to(tl.int64)
    cs_base = token64 * CS_STRIDE
    c = tl.load(CosSin + cs_base + cols, mask=col_valid, other=0.0).to(tl.float32)[None, :]
    s = tl.load(CosSin + cs_base + HALF + cols, mask=col_valid, other=0.0).to(tl.float32)[None, :]

    layer_cols: tl.constexpr = 2 * KV_HEADS * HEAD_DIM
    k_src = token64 * KV_STRIDE + layer64 * layer_cols + heads[:, None].to(tl.int64) * HEAD_DIM
    v_src = k_src + KV_HEADS * HEAD_DIM

    x0 = tl.load(KV + k_src + cols[None, :], mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x1 = tl.load(KV + k_src + HALF + cols[None, :], mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
    inv = libdevice.rsqrt(tl.div_rn(tl.sum(x0 * x0 + x1 * x1, axis=1), float(HEAD_DIM)) + EPS)[:, None]
    y0 = _round(w0 * _round(x0 * inv).to(tl.float32)).to(tl.float32)
    y1 = _round(w1 * _round(x1 * inv).to(tl.float32)).to(tl.float32)
    k0_bf16 = _round(_round(y0 * c).to(tl.float32) + _round((-y1) * s).to(tl.float32))
    k1_bf16 = _round(_round(y1 * c).to(tl.float32) + _round(y0 * s).to(tl.float32))
    v0_bf16 = tl.load(KV + v_src + cols[None, :], mask=valid, other=0.0, eviction_policy="evict_first")
    v1_bf16 = tl.load(KV + v_src + HALF + cols[None, :], mask=valid, other=0.0, eviction_policy="evict_first")

    page = slot // WINDOW
    offset = slot - page * WINDOW
    k_off = tl.load(KVOffsets + layer64 * 2)
    v_off = tl.load(KVOffsets + layer64 * 2 + 1)
    if CACHE_BF16:
        elem_base = offset * CACHE_TOK_STRIDE + heads[:, None].to(tl.int64) * CACHE_HEAD_STRIDE
        k_ptr = (CacheBase + page * CACHE_ROW_STRIDE + k_off).to(tl.pointer_type(tl.bfloat16))
        v_ptr = (CacheBase + page * CACHE_ROW_STRIDE + v_off).to(tl.pointer_type(tl.bfloat16))
        tl.store(k_ptr + elem_base + cols[None, :], k0_bf16, mask=valid)
        tl.store(k_ptr + elem_base + HALF + cols[None, :], k1_bf16, mask=valid)
        tl.store(v_ptr + elem_base + cols[None, :], v0_bf16, mask=valid)
        tl.store(v_ptr + elem_base + HALF + cols[None, :], v1_bf16, mask=valid)
    else:
        k0_u8 = k0_bf16.to(tl.float32).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        k1_u8 = k1_bf16.to(tl.float32).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        v0_u8 = v0_bf16.to(tl.float32).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        v1_u8 = v1_bf16.to(tl.float32).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        row_base = page * CACHE_ROW_STRIDE + offset * CACHE_TOK_STRIDE + heads[:, None].to(tl.int64) * CACHE_HEAD_STRIDE
        tl.store(CacheBase + row_base + k_off + cols[None, :], k0_u8, mask=valid)
        tl.store(CacheBase + row_base + k_off + HALF + cols[None, :], k1_u8, mask=valid)
        tl.store(CacheBase + row_base + v_off + cols[None, :], v0_u8, mask=valid)
        tl.store(CacheBase + row_base + v_off + HALF + cols[None, :], v1_u8, mask=valid)


def _context_kv_scatter_config(kv_heads: int, head_dim: int) -> tuple[int, int, int]:
    return _head_group_launch_config(head_dim, kv_heads)


def can_context_kv_qwen3_norm_rope_scatter(
    projected_kv: torch.Tensor,
    k_weights: torch.Tensor,
    cos_sin: torch.Tensor | None,
    slots: torch.Tensor,
    cache_base: torch.Tensor,
    kv_offsets: torch.Tensor,
    *,
    kv_heads: int,
    head_dim: int,
    window: int,
    cache_tok_stride: int,
    cache_head_stride: int,
    value_dim: int | None = None,
    eps: float = 1e-6,
    cache_dtype: torch.dtype = torch.float8_e4m3fn,
) -> bool:
    """Return whether operands satisfy fused multi-layer K Qwen3RMSNorm + NeoX RoPE + FP8/BF16 ring scatter."""
    if cache_dtype not in (torch.float8_e4m3fn, torch.bfloat16):
        return False
    elem_bytes = 2 if cache_dtype == torch.bfloat16 else 1
    if (type(kv_heads) is not int or type(head_dim) is not int or type(window) is not int
            or type(cache_tok_stride) is not int or type(cache_head_stride) is not int
            or kv_heads <= 0 or not 2 <= head_dim <= _MAX_QKV_QWEN3_HEAD_DIM or head_dim % 2 != 0
            or window <= 0 or cache_tok_stride < 0 or cache_head_stride < 0
            or (value_dim is not None and (type(value_dim) is not int or value_dim != head_dim))
            or type(eps) not in (int, float) or not math.isfinite(eps) or eps < 0):
        return False
    if (not k_weights.is_cuda or k_weights.dtype != torch.bfloat16 or k_weights.ndim != 2
            or k_weights.shape[0] <= 0 or k_weights.shape[1] != head_dim or not k_weights.is_contiguous()):
        return False
    device = k_weights.device
    num_layers = k_weights.shape[0]
    expected_cols = num_layers * 2 * kv_heads * head_dim
    if (not projected_kv.is_cuda or projected_kv.device != device or projected_kv.dtype != torch.bfloat16
            or projected_kv.ndim != 2 or not 0 < projected_kv.shape[0] < 2**31
            or projected_kv.shape[1] != expected_cols or projected_kv.stride(0) < 0 or projected_kv.stride(1) != 1):
        return False
    tokens = projected_kv.shape[0]
    if (not slots.is_cuda or slots.device != device or slots.ndim != 1 or slots.numel() != tokens
            or not slots.is_contiguous() or slots.dtype not in (torch.int32, torch.int64)):
        return False
    if cos_sin is not None and (
            not cos_sin.is_cuda or cos_sin.device != device or cos_sin.dtype != torch.bfloat16
            or cos_sin.ndim != 2 or cos_sin.shape != (tokens, head_dim)
            or cos_sin.stride(0) < 0 or cos_sin.stride(1) != 1):
        return False
    ring_span_bytes = ((window - 1) * cache_tok_stride + (kv_heads - 1) * cache_head_stride + head_dim) * elem_bytes
    if (not cache_base.is_cuda or cache_base.device != device or cache_base.dtype != torch.uint8
            or cache_base.ndim != 2 or cache_base.shape[0] <= 0 or cache_base.shape[1] < ring_span_bytes
            or cache_base.stride(0) <= 0 or cache_base.stride(1) != 1
            or cache_base.stride(0) % elem_bytes != 0):
        return False
    if (not kv_offsets.is_cuda or kv_offsets.device != device or kv_offsets.dtype != torch.int64
            or kv_offsets.shape != (num_layers, 2) or not kv_offsets.is_contiguous()):
        return False
    _, heads_per_cta, _ = _context_kv_scatter_config(kv_heads, head_dim)
    return num_layers * (kv_heads // heads_per_cta) <= 65535


def context_kv_qwen3_norm_rope_scatter(
    projected_kv: torch.Tensor,
    k_weights: torch.Tensor,
    cos_sin: torch.Tensor,
    slots: torch.Tensor,
    cache_base: torch.Tensor,
    kv_offsets: torch.Tensor,
    *,
    kv_heads: int,
    head_dim: int,
    window: int,
    cache_tok_stride: int,
    cache_head_stride: int,
    eps: float,
    cache_dtype: torch.dtype = torch.float8_e4m3fn,
) -> None:
    """Fused multi-layer K Qwen3RMSNorm, full NeoX RoPE, optional FP8 saturation, and ring scatter.

    Writes directly into a shared ``uint8`` continuation backing tensor using per-layer byte
    offsets so Inductor mutation analysis and Heliopause ``STATE_ROWS`` relocation observe the
    single mutated backing directly. Negative or out-of-range slots perform no writes.
    Callers must ensure ``cache_base`` and every entry in ``kv_offsets`` are aligned to
    ``cache_dtype.itemsize`` bytes (validated eagerly at setup time in ``dflash2.PreparedContext``
    since ``can_context_kv_qwen3_norm_rope_scatter`` runs inside ``torch.compile`` tracing).
    """
    if cos_sin is None or not can_context_kv_qwen3_norm_rope_scatter(
        projected_kv, k_weights, cos_sin, slots, cache_base, kv_offsets,
        kv_heads=kv_heads, head_dim=head_dim, window=window,
        cache_tok_stride=cache_tok_stride, cache_head_stride=cache_head_stride,
        eps=eps, cache_dtype=cache_dtype,
    ):
        raise ValueError(
            "context_kv_qwen3_norm_rope_scatter requires matching CUDA BF16 packed context KV, "
            "stacked key norm weights, [tokens, head_dim] (cos, sin), slots, uint8 cache_base, and int64 kv_offsets"
        )
    num_layers, tokens = k_weights.shape[0], projected_kv.shape[0]
    half = head_dim // 2
    half_block, heads_per_cta, num_warps = _context_kv_scatter_config(kv_heads, head_dim)
    grid = (tokens, num_layers * (kv_heads // heads_per_cta))
    torch.library.wrap_triton(_context_kv_qwen3_norm_rope_scatter)[grid](
        projected_kv, k_weights, cos_sin, slots, cache_base, kv_offsets,
        projected_kv.stride(0), cos_sin.stride(0),
        cache_base.stride(0), cache_tok_stride, cache_head_stride, cache_base.shape[0] * window,
        window, kv_heads, head_dim, half, half_block, float(eps), heads_per_cta,
        cache_dtype == torch.bfloat16,
        num_warps=num_warps, enable_fp_fusion=False,
    )
