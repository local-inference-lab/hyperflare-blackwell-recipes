# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 Pixtral vision encoder, 2x2 patch merger, and vision-language adapter.

Implements NemoChonk's 30-layer, 2048-dim, 16-head Pixtral ViT (14x14 patches,
1540 px max edge, interleaved complex 2D axial RoPE, SwiGLU SiLU FFN),
post-ViT RMSNorm, channel-major 2x2 patch merger, and tanh-GELU vision-language
adapter as zero-allocation CUDA-graph-capturable SM103 kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.triton import launch_triton, prepare_triton


@dataclass(frozen=True)
class PixtralVisionConfig:
    """Validated Pixtral vision tower and multimodal projector geometry."""

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    num_channels: int = 3
    patch_size: int = 14
    image_size: int = 1540
    max_image_size: int = 1540
    spatial_merge_size: int = 2
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    text_hidden_size: int = 3072
    image_token_id: int = 10
    image_break_token_id: int = 12
    image_end_token_id: int = 13
    projector_gelu_tanh_approximate: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def patch_features(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def patches_per_feature(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def max_grid(self) -> int:
        return self.max_image_size // self.patch_size

    @property
    def max_patches(self) -> int:
        return self.max_grid * self.max_grid

    @property
    def max_merged_grid(self) -> int:
        return self.max_grid // self.spatial_merge_size

    @property
    def max_features(self) -> int:
        return self.max_merged_grid * self.max_merged_grid

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> PixtralVisionConfig:
        ve = params.get("vision_encoder")
        if not isinstance(ve, dict):
            raise ValueError("params.json does not contain a vision_encoder block")
        cfg = cls(
            hidden_size=int(ve["hidden_size"]),
            intermediate_size=int(ve["intermediate_size"]),
            num_hidden_layers=int(ve["num_hidden_layers"]),
            num_attention_heads=int(ve["num_attention_heads"]),
            num_channels=int(ve.get("num_channels", 3)),
            patch_size=int(ve["patch_size"]),
            image_size=int(ve.get("image_size", ve["max_image_size"])),
            max_image_size=int(ve["max_image_size"]),
            spatial_merge_size=int(ve.get("spatial_merge_size", 2)),
            rope_theta=float(ve.get("rope_theta", 10000.0)),
            norm_eps=float(params.get("norm_eps", 1e-5)),
            text_hidden_size=int(params["dim"]),
            image_token_id=int(ve.get("image_token_id", 10)),
            image_break_token_id=int(ve.get("image_break_token_id", 12)),
            image_end_token_id=int(ve.get("image_end_token_id", 13)),
            projector_gelu_tanh_approximate=bool(
                ve.get("projector_gelu_tanh_approximate", True)
            ),
        )
        if cfg.hidden_size % cfg.num_attention_heads != 0:
            raise ValueError("vision hidden_size must be divisible by num_attention_heads")
        if cfg.head_dim % 4 != 0:
            raise ValueError("vision head_dim must be divisible by 4 for 2D axial RoPE")
        if cfg.spatial_merge_size != 2:
            raise ValueError(
                f"PixtralVisionEncoderSm103 requires spatial_merge_size=2, got {cfg.spatial_merge_size}"
            )
        if cfg.max_image_size % (cfg.patch_size * cfg.spatial_merge_size) != 0:
            raise ValueError("max_image_size must be divisible by patch_size * spatial_merge_size")
        if bool(ve.get("adapter_bias", False)):
            raise ValueError("PixtralVisionEncoderSm103 requires bias-free vision_language_adapter")
        if not bool(ve.get("add_pre_mm_projector_layer_norm", True)):
            raise ValueError("PixtralVisionEncoderSm103 requires pre_mm_projector_norm")
        if ve.get("mm_projector_id", "patch_merge") != "patch_merge":
            raise ValueError(f"unsupported mm_projector_id {ve.get('mm_projector_id')!r}")
        return cfg


@weight_container(("attention_norm", "wqkv", "wo", "ffn_norm", "w13", "w2"))
@dataclass(frozen=True)
class PixtralLayerWeights:
    """Packed BF16 weights for one Pixtral ViT transformer block."""

    attention_norm: torch.Tensor  # [H] bf16
    wqkv: torch.Tensor  # [3*H, H] bf16 (cat([wq, wk, wv], dim=0))
    wo: torch.Tensor  # [H, H] bf16
    ffn_norm: torch.Tensor  # [H] bf16
    w13: torch.Tensor  # [2*I, H] bf16 (cat([w1, w3], dim=0))
    w2: torch.Tensor  # [H, I] bf16


@weight_container(
    (
        "patch_conv",
        "ln_pre",
        "layers",
        "pre_mm_projector_norm",
        "patch_merger",
        "adapter_w_in",
        "adapter_w_out",
    )
)
@dataclass(frozen=True)
class PixtralVisionWeights:
    """Complete BF16 weights for NemoChonk's Pixtral vision tower and multimodal adapter."""

    config: PixtralVisionConfig
    patch_conv: torch.Tensor  # [H, 3 * P * P] bf16
    ln_pre: torch.Tensor  # [H] bf16
    layers: tuple[PixtralLayerWeights, ...]
    pre_mm_projector_norm: torch.Tensor  # [H] bf16
    patch_merger: torch.Tensor  # [H, H * 4] bf16
    adapter_w_in: torch.Tensor  # [text_dim, H] bf16
    adapter_w_out: torch.Tensor  # [text_dim, text_dim] bf16
    staged: bool = False


@dataclass(frozen=True)
class PixtralVisionMetadata:
    """Per-call device metadata for one captured Pixtral vision bucket."""

    position_ids: torch.Tensor  # [capacity, 2] int64 (row, col), -1 for padding
    cu_seqlens: torch.Tensor  # [2] int32 ([0, num_patches])
    num_patches: torch.Tensor  # [1] int32

    @classmethod
    def allocate(cls, capacity: int, device: torch.device) -> PixtralVisionMetadata:
        if capacity <= 0 or capacity % 4 != 0:
            raise ValueError("Pixtral vision capacity must be positive and divisible by 4")
        return cls(
            position_ids=torch.full((capacity, 2), -1, dtype=torch.int64, device=device),
            cu_seqlens=torch.zeros(2, dtype=torch.int32, device=device),
            num_patches=torch.zeros(1, dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class PixtralVisionScratch:
    """Reusable GPU scratch buffers sized for the largest Pixtral patch bucket."""

    patch_input: torch.Tensor  # [P, 588] bf16
    hidden: torch.Tensor  # [P, H] bf16
    normed: torch.Tensor  # [P, H] bf16
    qkv: torch.Tensor  # [P, 3*H] bf16
    query: torch.Tensor  # [P, heads, head_dim] bf16
    key: torch.Tensor  # [P, heads, head_dim] bf16
    value: torch.Tensor  # [P, heads, head_dim] bf16
    attn_out: torch.Tensor  # [P, H] bf16
    projected: torch.Tensor  # [P, H] bf16
    gate_up: torch.Tensor  # [P, 2*I] bf16
    ffn_act: torch.Tensor  # [P, I] bf16
    merged_in: torch.Tensor  # [P//4, 4*H] bf16
    merged_out: torch.Tensor  # [P//4, H] bf16
    adapter_mid: torch.Tensor  # [P//4, text_dim] bf16
    output: torch.Tensor  # [P//4, text_dim] bf16

    @classmethod
    def allocate(
        cls,
        capacity: int,
        config: PixtralVisionConfig,
        device: torch.device,
        *,
        alloc=None,
    ) -> PixtralVisionScratch:
        if capacity <= 0 or capacity % 4 != 0:
            raise ValueError("Pixtral vision capacity must be positive and divisible by 4")
        h = config.hidden_size
        i = config.intermediate_size
        f = capacity // 4
        t = config.text_hidden_size

        def empty(*shape: int) -> torch.Tensor:
            if alloc is not None:
                return alloc(shape, torch.bfloat16)
            return torch.empty(shape, dtype=torch.bfloat16, device=device)

        return cls(
            patch_input=empty(capacity, config.patch_features),
            hidden=empty(capacity, h),
            normed=empty(capacity, h),
            qkv=empty(capacity, 3 * h),
            query=empty(capacity, config.num_attention_heads, config.head_dim),
            key=empty(capacity, config.num_attention_heads, config.head_dim),
            value=empty(capacity, config.num_attention_heads, config.head_dim),
            attn_out=empty(capacity, h),
            projected=empty(capacity, h),
            gate_up=empty(capacity, 2 * i),
            ffn_act=empty(capacity, i),
            merged_in=empty(f, 4 * h),
            merged_out=empty(f, h),
            adapter_mid=empty(f, t),
            output=empty(f, t),
        )

    def rows(self, capacity: int) -> PixtralVisionScratch:
        if capacity <= 0 or capacity % 4 != 0 or capacity > self.hidden.shape[0]:
            raise ValueError(
                f"Pixtral vision slice {capacity} exceeds scratch capacity {self.hidden.shape[0]}"
            )
        f = capacity // 4
        merged_fields = {"merged_in", "merged_out", "adapter_mid", "output"}
        return PixtralVisionScratch(
            **{
                name: getattr(self, name)[: f if name in merged_fields else capacity]
                for name in self.__dataclass_fields__
            }
        )

    def zeroable_tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, name) for name in self.__dataclass_fields__)


@dataclass(frozen=True)
class _PixtralStagingBuffers:
    """Reusable GPU staging buffers for host-parked Pixtral weights (one layer at a time)."""

    patch_conv: torch.Tensor
    ln_pre: torch.Tensor
    attention_norm: torch.Tensor
    wqkv: torch.Tensor
    wo: torch.Tensor
    ffn_norm: torch.Tensor
    w13: torch.Tensor
    w2: torch.Tensor
    pre_mm_projector_norm: torch.Tensor
    patch_merger: torch.Tensor
    adapter_w_in: torch.Tensor
    adapter_w_out: torch.Tensor

    @classmethod
    def allocate(
        cls,
        config: PixtralVisionConfig,
        device: torch.device,
        *,
        alloc=None,
    ) -> _PixtralStagingBuffers:
        h = config.hidden_size
        i = config.intermediate_size
        t = config.text_hidden_size

        def empty(*shape: int) -> torch.Tensor:
            if alloc is not None:
                return alloc(shape, torch.bfloat16)
            return torch.empty(shape, dtype=torch.bfloat16, device=device)

        return cls(
            patch_conv=empty(h, config.patch_features),
            ln_pre=empty(h),
            attention_norm=empty(h),
            wqkv=empty(3 * h, h),
            wo=empty(h, h),
            ffn_norm=empty(h),
            w13=empty(2 * i, h),
            w2=empty(h, i),
            pre_mm_projector_norm=empty(h),
            patch_merger=empty(h, 4 * h),
            adapter_w_in=empty(t, h),
            adapter_w_out=empty(t, t),
        )

    def zeroable_tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, name) for name in self.__dataclass_fields__)


def build_pixtral_rope2d_tables(
    config: PixtralVisionConfig, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build persistent FP32 axial 2D RoPE cos/sin lookup tables matching raw Mistral interleaved weights.

    Returns ``(cos_h, sin_h, cos_w, sin_w)`` each of shape ``[max_grid, head_dim // 4]`` FP32.
    """
    from ignition.preparation.persistent import persistent_copy

    freqs = 1.0 / (
        config.rope_theta
        ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32, device=device) / config.head_dim)
    )
    freqs_h = freqs[0::2]  # [head_dim // 4]
    freqs_w = freqs[1::2]  # [head_dim // 4]
    pos = torch.arange(config.max_grid, dtype=torch.float32, device=device)
    angles_h = pos[:, None] * freqs_h[None, :]
    angles_w = pos[:, None] * freqs_w[None, :]
    return (
        persistent_copy(torch.cos(angles_h).contiguous()),
        persistent_copy(torch.sin(angles_h).contiguous()),
        persistent_copy(torch.cos(angles_w).contiguous()),
        persistent_copy(torch.sin(angles_w).contiguous()),
    )


# ---------------------------------------------------------------------------
# Fused SM103 Triton kernels
# ---------------------------------------------------------------------------


@triton.jit
def _cast_mask_pixels_kernel(
    PixelsF32,
    NumPatches,
    OutBf16,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Cast FP32 patch pixels to BF16 while zeroing inactive rows >= num_patches."""
    row = tl.program_id(0).to(tl.int64)
    if row >= ROWS:
        return
    c = tl.arange(0, BLOCK_C)
    mask = c < COLS
    n_p = tl.load(NumPatches).to(tl.int64)
    if row < n_p:
        val = tl.load(PixelsF32 + row * COLS + c, mask=mask, other=0.0).to(tl.bfloat16)
    else:
        val = tl.zeros((BLOCK_C,), dtype=tl.bfloat16)
    tl.store(OutBf16 + row * COLS + c, val, mask=mask)


@triton.jit
def _pixtral_rmsnorm_kernel(
    X,
    W,
    Out,
    EPS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """FP32-accumulated RMSNorm on [rows, DIM] BF16."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < DIM
    x = tl.load(X + row * DIM + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / DIM
    inv = tl.rsqrt(ms + EPS)
    tl.store(Out + row * DIM + offs, (x * inv * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _pixtral_residual_add_rmsnorm_kernel(
    Residual,
    Delta,
    W,
    OutNorm,
    EPS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """In-place residual add ``Residual += Delta`` fused with ``OutNorm = rmsnorm(Residual, W)``."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < DIM
    base = row * DIM + offs
    r = tl.load(Residual + base, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(Delta + base, mask=mask, other=0.0).to(tl.float32)
    x = r + d
    x_bf16 = x.to(tl.bfloat16)
    tl.store(Residual + base, x_bf16, mask=mask)
    x_norm_in = x_bf16.to(tl.float32)
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x_norm_in * x_norm_in, axis=0) / DIM
    inv = tl.rsqrt(ms + EPS)
    tl.store(OutNorm + base, (x_norm_in * inv * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _pixtral_qkv_rope2d_split_kernel(
    QKV,
    PosIds,
    NumPatches,
    CosH,
    SinH,
    CosW,
    SinW,
    OutQ,
    OutK,
    OutV,
    MAX_GRID: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QUARTER_D: tl.constexpr,
):
    """Split fused QKV [N, 3*H], apply interleaved complex 2D RoPE to Q and K, write Q/K/V."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    n_p = tl.load(NumPatches).to(tl.int64)
    hidden = HEADS * HEAD_DIM
    dst_base = (row * HEADS + head) * HEAD_DIM

    j = tl.arange(0, QUARTER_D)
    even_h = 2 * j
    odd_h = 2 * j + 1
    even_w = 2 * (j + QUARTER_D)
    odd_w = 2 * (j + QUARTER_D) + 1

    if row >= n_p:
        z = tl.zeros((QUARTER_D,), dtype=tl.bfloat16)
        tl.store(OutQ + dst_base + even_h, z)
        tl.store(OutQ + dst_base + odd_h, z)
        tl.store(OutQ + dst_base + even_w, z)
        tl.store(OutQ + dst_base + odd_w, z)
        tl.store(OutK + dst_base + even_h, z)
        tl.store(OutK + dst_base + odd_h, z)
        tl.store(OutK + dst_base + even_w, z)
        tl.store(OutK + dst_base + odd_w, z)
        tl.store(OutV + dst_base + even_h, z)
        tl.store(OutV + dst_base + odd_h, z)
        tl.store(OutV + dst_base + even_w, z)
        tl.store(OutV + dst_base + odd_w, z)
        return

    h_idx = tl.minimum(tl.maximum(tl.load(PosIds + row * 2 + 0).to(tl.int64), 0), MAX_GRID - 1)
    w_idx = tl.minimum(tl.maximum(tl.load(PosIds + row * 2 + 1).to(tl.int64), 0), MAX_GRID - 1)

    ch = tl.load(CosH + h_idx * QUARTER_D + j)
    sh = tl.load(SinH + h_idx * QUARTER_D + j)
    cw = tl.load(CosW + w_idx * QUARTER_D + j)
    sw = tl.load(SinW + w_idx * QUARTER_D + j)

    q_base = row * (3 * hidden) + head * HEAD_DIM
    k_base = row * (3 * hidden) + hidden + head * HEAD_DIM
    v_base = row * (3 * hidden) + 2 * hidden + head * HEAD_DIM

    # Q interleaved complex rotation (h on pairs 0..31, w on pairs 32..63)
    qe_h = tl.load(QKV + q_base + even_h).to(tl.float32)
    qo_h = tl.load(QKV + q_base + odd_h).to(tl.float32)
    tl.store(OutQ + dst_base + even_h, (qe_h * ch - qo_h * sh).to(tl.bfloat16))
    tl.store(OutQ + dst_base + odd_h, (qe_h * sh + qo_h * ch).to(tl.bfloat16))

    qe_w = tl.load(QKV + q_base + even_w).to(tl.float32)
    qo_w = tl.load(QKV + q_base + odd_w).to(tl.float32)
    tl.store(OutQ + dst_base + even_w, (qe_w * cw - qo_w * sw).to(tl.bfloat16))
    tl.store(OutQ + dst_base + odd_w, (qe_w * sw + qo_w * cw).to(tl.bfloat16))

    # K interleaved complex rotation
    ke_h = tl.load(QKV + k_base + even_h).to(tl.float32)
    ko_h = tl.load(QKV + k_base + odd_h).to(tl.float32)
    tl.store(OutK + dst_base + even_h, (ke_h * ch - ko_h * sh).to(tl.bfloat16))
    tl.store(OutK + dst_base + odd_h, (ke_h * sh + ko_h * ch).to(tl.bfloat16))

    ke_w = tl.load(QKV + k_base + even_w).to(tl.float32)
    ko_w = tl.load(QKV + k_base + odd_w).to(tl.float32)
    tl.store(OutK + dst_base + even_w, (ke_w * cw - ko_w * sw).to(tl.bfloat16))
    tl.store(OutK + dst_base + odd_w, (ke_w * sw + ko_w * cw).to(tl.bfloat16))

    # V direct copy
    tl.store(OutV + dst_base + even_h, tl.load(QKV + v_base + even_h))
    tl.store(OutV + dst_base + odd_h, tl.load(QKV + v_base + odd_h))
    tl.store(OutV + dst_base + even_w, tl.load(QKV + v_base + even_w))
    tl.store(OutV + dst_base + odd_w, tl.load(QKV + v_base + odd_w))


@triton.jit
def _pixtral_swiglu_silu_kernel(
    GateUp,
    Out,
    INTERMEDIATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused ``silu(gate) * up`` over ``GateUp [rows, 2 * INTERMEDIATE]`` BF16."""
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    offs = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = offs < INTERMEDIATE
    base = row * (2 * INTERMEDIATE)
    g = tl.load(GateUp + base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GateUp + base + INTERMEDIATE + offs, mask=mask, other=0.0).to(tl.float32)
    act = (g * tl.sigmoid(g)) * u
    tl.store(Out + row * INTERMEDIATE + offs, act.to(tl.bfloat16), mask=mask)


@triton.jit
def _pixtral_patch_merge_gather_kernel(
    X,
    PosIds,
    NumPatches,
    OutMerged,
    MAX_PATCHES: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Channel-major 2x2 patch merge matching ``F.unfold(kernel_size=2, stride=2)`` exactly.

    Supports both spatial merge-block order ``(bh, bw, dh, dw)`` (Helios v0.7.6
    ``max_side_patch_merge``, including multi-image batches) and row-major patch
    order by inspecting patch 2's ``(row, col)`` coordinate: in merge-block order
    (or ``W_p == 2`` where both coincide), patch 2 is ``(1, 0)`` so the 4 patches
    for feature ``m`` are contiguous at ``4*m + {0,1,2,3}``.
    """
    m = tl.program_id(0).to(tl.int64)
    d_block = tl.program_id(1).to(tl.int64)
    d = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d < DIM

    n_p = tl.load(NumPatches).to(tl.int64)
    n_f = n_p // 4
    out_base = m * (4 * DIM)

    if (n_p <= 0) | (m >= n_f):
        z = tl.zeros((BLOCK_D,), dtype=tl.bfloat16)
        tl.store(OutMerged + out_base + 4 * d + 0, z, mask=d_mask)
        tl.store(OutMerged + out_base + 4 * d + 1, z, mask=d_mask)
        tl.store(OutMerged + out_base + 4 * d + 2, z, mask=d_mask)
        tl.store(OutMerged + out_base + 4 * d + 3, z, mask=d_mask)
        return

    p2_h = tl.load(PosIds + 2 * 2 + 0).to(tl.int64)
    p2_w = tl.load(PosIds + 2 * 2 + 1).to(tl.int64)
    is_merge_block = (p2_h == 1) & (p2_w == 0)

    last_p = tl.minimum(n_p - 1, MAX_PATCHES - 1)
    w_p = tl.maximum(tl.load(PosIds + last_p * 2 + 1).to(tl.int64) + 1, 2)
    w_tok = tl.maximum(w_p // 2, 1)
    oh = m // w_tok
    ow = m % w_tok

    p00 = tl.minimum(tl.where(is_merge_block, 4 * m + 0, (2 * oh) * w_p + (2 * ow)), MAX_PATCHES - 1)
    p01 = tl.minimum(tl.where(is_merge_block, 4 * m + 1, (2 * oh) * w_p + (2 * ow + 1)), MAX_PATCHES - 1)
    p10 = tl.minimum(tl.where(is_merge_block, 4 * m + 2, (2 * oh + 1) * w_p + (2 * ow)), MAX_PATCHES - 1)
    p11 = tl.minimum(tl.where(is_merge_block, 4 * m + 3, (2 * oh + 1) * w_p + (2 * ow + 1)), MAX_PATCHES - 1)

    v00 = tl.load(X + p00 * DIM + d, mask=d_mask, other=0)
    v01 = tl.load(X + p01 * DIM + d, mask=d_mask, other=0)
    v10 = tl.load(X + p10 * DIM + d, mask=d_mask, other=0)
    v11 = tl.load(X + p11 * DIM + d, mask=d_mask, other=0)

    tl.store(OutMerged + out_base + 4 * d + 0, v00, mask=d_mask)
    tl.store(OutMerged + out_base + 4 * d + 1, v01, mask=d_mask)
    tl.store(OutMerged + out_base + 4 * d + 2, v10, mask=d_mask)
    tl.store(OutMerged + out_base + 4 * d + 3, v11, mask=d_mask)


@triton.jit
def _pixtral_gelu_tanh_inplace_kernel(
    X,
    NumPatches,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_TANH: tl.constexpr,
):
    """In-place FP32-accumulated GELU (tanh approximate or exact) with inactive-row zeroing."""
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    offs = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = offs < DIM
    base = row * DIM + offs
    n_f = tl.load(NumPatches).to(tl.int64) // 4
    if row >= n_f:
        tl.store(X + base, tl.zeros((BLOCK,), dtype=tl.bfloat16), mask=mask)
        return
    x = tl.load(X + base, mask=mask, other=0.0).to(tl.float32)
    if USE_TANH:
        # sqrt(2 / pi) = 0.7978845608028654
        inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
        # tanh(u) = (exp(2u) - 1) / (exp(2u) + 1), clamped for FP32 stability
        u = tl.minimum(tl.maximum(inner, -10.0), 10.0)
        e2u = tl.exp(2.0 * u)
        th = (e2u - 1.0) / (e2u + 1.0)
        y = 0.5 * x * (1.0 + th)
    else:
        # 1 / sqrt(2) = 0.7071067811865476
        y = 0.5 * x * (1.0 + tl.extra.cuda.libdevice.erf(x * 0.7071067811865476))
    tl.store(X + base, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _mask_features_rows_kernel(
    X,
    NumPatches,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Zero feature rows ``>= num_patches // 4`` in-place."""
    row = tl.program_id(0).to(tl.int64)
    n_f = tl.load(NumPatches).to(tl.int64) // 4
    if row < n_f:
        return
    col_block = tl.program_id(1).to(tl.int64)
    offs = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = offs < DIM
    tl.store(X + row * DIM + offs, tl.zeros((BLOCK,), dtype=tl.bfloat16), mask=mask)


class PreparedPixtralVisionEncoder:
    """Zero-allocation SM103 Pixtral vision encoder + patch merger + adapter for one bucket."""

    def __init__(
        self,
        weights: PixtralVisionWeights,
        scratch: PixtralVisionScratch,
        metadata: PixtralVisionMetadata,
        *,
        session,
        workspace,
        name: str = "vision",
        staging: _PixtralStagingBuffers | None = None,
        rope_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        gemm_workspace: torch.Tensor | None = None,
    ) -> None:
        cfg = weights.config
        device = scratch.hidden.device
        capacity = scratch.hidden.shape[0]
        if capacity <= 0 or capacity % 4 != 0:
            raise ValueError("Pixtral vision capacity must be positive and divisible by 4")
        if metadata.position_ids.shape != (capacity, 2):
            raise ValueError("Pixtral vision metadata and scratch capacities differ")

        self.weights = weights
        self.config = cfg
        self.scratch = scratch
        self.metadata = metadata
        self.capacity = capacity
        self.features_capacity = capacity // 4
        self.staged = weights.staged
        self.staging = (
            staging
            if staging is not None
            else (_PixtralStagingBuffers.allocate(cfg, device) if self.staged else None)
        )
        self.rope_tables = (
            rope_tables if rope_tables is not None else build_pixtral_rope2d_tables(cfg, device)
        )
        self.gemm_workspace = gemm_workspace

        # Prepared BF16 projections (SM103 dense FlashInfer GEMMs via UnquantizedProjection).
        if self.staged:
            assert self.staging is not None
            st = self.staging
            self.patch_proj = UnquantizedProjection(
                scratch.patch_input, st.patch_conv, scratch.hidden, session=session, name=f"{name}.patch_conv"
            )
            self.shared_wqkv = UnquantizedProjection(
                scratch.normed, st.wqkv, scratch.qkv, session=session, name=f"{name}.wqkv"
            )
            self.shared_wo = UnquantizedProjection(
                scratch.attn_out, st.wo, scratch.projected, session=session, name=f"{name}.wo"
            )
            self.shared_w13 = UnquantizedProjection(
                scratch.normed, st.w13, scratch.gate_up, session=session, name=f"{name}.w13"
            )
            self.shared_w2 = UnquantizedProjection(
                scratch.ffn_act, st.w2, scratch.projected, session=session, name=f"{name}.w2"
            )
            self.layer_projs = None
            self.merger_proj = UnquantizedProjection(
                scratch.merged_in, st.patch_merger, scratch.merged_out, session=session, name=f"{name}.patch_merger"
            )
            self.adapter_in_proj = UnquantizedProjection(
                scratch.merged_out, st.adapter_w_in, scratch.adapter_mid, session=session, name=f"{name}.adapter_in"
            )
            self.adapter_out_proj = UnquantizedProjection(
                scratch.adapter_mid, st.adapter_w_out, scratch.output, session=session, name=f"{name}.adapter_out"
            )
        else:
            self.patch_proj = UnquantizedProjection(
                scratch.patch_input,
                weights.patch_conv,
                scratch.hidden,
                session=session,
                name=f"{name}.patch_conv",
            )
            self.shared_wqkv = self.shared_wo = self.shared_w13 = self.shared_w2 = None
            projs = []
            for idx, lw in enumerate(weights.layers):
                projs.append(
                    (
                        UnquantizedProjection(
                            scratch.normed, lw.wqkv, scratch.qkv, session=session, name=f"{name}.l{idx}.wqkv"
                        ),
                        UnquantizedProjection(
                            scratch.attn_out, lw.wo, scratch.projected, session=session, name=f"{name}.l{idx}.wo"
                        ),
                        UnquantizedProjection(
                            scratch.normed, lw.w13, scratch.gate_up, session=session, name=f"{name}.l{idx}.w13"
                        ),
                        UnquantizedProjection(
                            scratch.ffn_act, lw.w2, scratch.projected, session=session, name=f"{name}.l{idx}.w2"
                        ),
                    )
                )
            self.layer_projs = tuple(projs)
            self.merger_proj = UnquantizedProjection(
                scratch.merged_in,
                weights.patch_merger,
                scratch.merged_out,
                session=session,
                name=f"{name}.patch_merger",
            )
            self.adapter_in_proj = UnquantizedProjection(
                scratch.merged_out,
                weights.adapter_w_in,
                scratch.adapter_mid,
                session=session,
                name=f"{name}.adapter_in",
            )
            self.adapter_out_proj = UnquantizedProjection(
                scratch.adapter_mid,
                weights.adapter_w_out,
                scratch.output,
                session=session,
                name=f"{name}.adapter_out",
            )

        # Shared bidirectional varlen FlashAttention across all 30 layers for this bucket.
        # Bound directly to scratch.attn_out (no .functional()) so graph capture allocates zero bytes.
        self.attention = PreparedVarlenAttention(
            scratch.query,
            scratch.key,
            scratch.value,
            metadata.cu_seqlens,
            scratch.attn_out.view_as(scratch.query),
            session=session,
            workspace=workspace,
            name=f"{name}.attn",
            softmax_scale=cfg.head_dim ** -0.5,
        )

        # Pre-compile all fused Triton kernels for zero-overhead CUDA graph replay.
        h = cfg.hidden_size
        block_h = triton.next_power_of_2(h)
        block_pix = triton.next_power_of_2(cfg.patch_features)
        dummy_pixels = torch.empty((capacity, cfg.patch_features), dtype=torch.float32, device=device)
        cos_h, sin_h, cos_w, sin_w = self.rope_tables

        self._cast_grid = (capacity, 1, 1)
        self._cast_block = block_pix
        self._cast_compiled = prepare_triton(
            _cast_mask_pixels_kernel,
            (dummy_pixels, metadata.num_patches, scratch.patch_input, capacity, cfg.patch_features, block_pix),
            self._cast_grid,
            num_warps=4,
        ).compiled

        self._norm_grid = (capacity, 1, 1)
        self._norm_block = block_h
        dummy_w = self.staging.ln_pre if self.staged else weights.ln_pre
        self._norm_compiled = prepare_triton(
            _pixtral_rmsnorm_kernel,
            (scratch.hidden, dummy_w, scratch.normed, cfg.norm_eps, h, block_h),
            self._norm_grid,
            num_warps=4,
        ).compiled

        self._res_norm_compiled = prepare_triton(
            _pixtral_residual_add_rmsnorm_kernel,
            (scratch.hidden, scratch.projected, dummy_w, scratch.normed, cfg.norm_eps, h, block_h),
            self._norm_grid,
            num_warps=4,
        ).compiled

        self._qkv_grid = (capacity, cfg.num_attention_heads, 1)
        self._qkv_compiled = prepare_triton(
            _pixtral_qkv_rope2d_split_kernel,
            (
                scratch.qkv,
                metadata.position_ids,
                metadata.num_patches,
                cos_h,
                sin_h,
                cos_w,
                sin_w,
                scratch.query,
                scratch.key,
                scratch.value,
                cfg.max_grid,
                cfg.num_attention_heads,
                cfg.head_dim,
                cfg.head_dim // 4,
            ),
            self._qkv_grid,
            num_warps=2,
        ).compiled

        self._swiglu_block = 1024
        self._swiglu_grid = (capacity, triton.cdiv(cfg.intermediate_size, self._swiglu_block), 1)
        self._swiglu_compiled = prepare_triton(
            _pixtral_swiglu_silu_kernel,
            (scratch.gate_up, scratch.ffn_act, cfg.intermediate_size, self._swiglu_block),
            self._swiglu_grid,
            num_warps=4,
        ).compiled

        self._merge_block_d = 256
        self._merge_grid = (self.features_capacity, triton.cdiv(h, self._merge_block_d), 1)
        self._merge_compiled = prepare_triton(
            _pixtral_patch_merge_gather_kernel,
            (
                scratch.normed,
                metadata.position_ids,
                metadata.num_patches,
                scratch.merged_in,
                capacity,
                h,
                self._merge_block_d,
            ),
            self._merge_grid,
            num_warps=4,
        ).compiled

        self._gelu_block = 1024
        self._gelu_grid = (
            self.features_capacity,
            triton.cdiv(cfg.text_hidden_size, self._gelu_block),
            1,
        )
        self._gelu_compiled = prepare_triton(
            _pixtral_gelu_tanh_inplace_kernel,
            (
                scratch.adapter_mid,
                metadata.num_patches,
                cfg.text_hidden_size,
                self._gelu_block,
                cfg.projector_gelu_tanh_approximate,
            ),
            self._gelu_grid,
            num_warps=4,
        ).compiled

        self._mask_out_compiled = prepare_triton(
            _mask_features_rows_kernel,
            (scratch.output, metadata.num_patches, cfg.text_hidden_size, self._gelu_block),
            self._gelu_grid,
            num_warps=4,
        ).compiled

    def __call__(self, pixels_f32: torch.Tensor) -> torch.Tensor:
        """Encode ``pixels_f32 [capacity, 588]`` using bound ``self.metadata`` -> ``[capacity // 4, text_dim]``."""
        s = self.scratch
        m = self.metadata
        w = self.weights
        cfg = self.config
        h = cfg.hidden_size
        cos_h, sin_h, cos_w, sin_w = self.rope_tables

        # 1. Cast FP32 pixels -> BF16 (masked by num_patches) + patch_conv + ln_pre
        launch_triton(
            _cast_mask_pixels_kernel,
            self._cast_compiled,
            (pixels_f32, m.num_patches, s.patch_input, self.capacity, cfg.patch_features, self._cast_block),
            self._cast_grid,
            num_warps=4,
        )
        if self.staged:
            assert self.staging is not None
            self.staging.patch_conv.copy_(w.patch_conv, non_blocking=True)
            self.staging.ln_pre.copy_(w.ln_pre, non_blocking=True)
            ln_pre_w = self.staging.ln_pre
        else:
            ln_pre_w = w.ln_pre

        self.patch_proj(s.patch_input, workspace=self.gemm_workspace)
        launch_triton(
            _pixtral_rmsnorm_kernel,
            self._norm_compiled,
            (s.hidden, ln_pre_w, s.hidden, cfg.norm_eps, h, self._norm_block),
            self._norm_grid,
            num_warps=4,
        )

        # 2. 30-layer bidirectional ViT transformer
        for idx, lw in enumerate(w.layers):
            if self.staged:
                assert self.staging is not None
                st = self.staging
                st.attention_norm.copy_(lw.attention_norm, non_blocking=True)
                st.wqkv.copy_(lw.wqkv, non_blocking=True)
                st.wo.copy_(lw.wo, non_blocking=True)
                st.ffn_norm.copy_(lw.ffn_norm, non_blocking=True)
                st.w13.copy_(lw.w13, non_blocking=True)
                st.w2.copy_(lw.w2, non_blocking=True)
                attn_norm_w = st.attention_norm
                ffn_norm_w = st.ffn_norm
                wqkv_p, wo_p, w13_p, w2_p = (
                    self.shared_wqkv,
                    self.shared_wo,
                    self.shared_w13,
                    self.shared_w2,
                )
            else:
                assert self.layer_projs is not None
                attn_norm_w = lw.attention_norm
                ffn_norm_w = lw.ffn_norm
                wqkv_p, wo_p, w13_p, w2_p = self.layer_projs[idx]

            # Pre-attention RMSNorm (layer 0 runs standalone; layers > 0 fused with prior FFN residual add)
            if idx == 0:
                launch_triton(
                    _pixtral_rmsnorm_kernel,
                    self._norm_compiled,
                    (s.hidden, attn_norm_w, s.normed, cfg.norm_eps, h, self._norm_block),
                    self._norm_grid,
                    num_warps=4,
                )
            else:
                launch_triton(
                    _pixtral_residual_add_rmsnorm_kernel,
                    self._res_norm_compiled,
                    (s.hidden, s.projected, attn_norm_w, s.normed, cfg.norm_eps, h, self._norm_block),
                    self._norm_grid,
                    num_warps=4,
                )

            wqkv_p(s.normed, workspace=self.gemm_workspace)
            launch_triton(
                _pixtral_qkv_rope2d_split_kernel,
                self._qkv_compiled,
                (
                    s.qkv,
                    m.position_ids,
                    m.num_patches,
                    cos_h,
                    sin_h,
                    cos_w,
                    sin_w,
                    s.query,
                    s.key,
                    s.value,
                    cfg.max_grid,
                    cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.head_dim // 4,
                ),
                self._qkv_grid,
                num_warps=2,
            )
            self.attention()
            wo_p(s.attn_out, workspace=self.gemm_workspace)

            # Fused attention residual add + pre-FFN RMSNorm
            launch_triton(
                _pixtral_residual_add_rmsnorm_kernel,
                self._res_norm_compiled,
                (s.hidden, s.projected, ffn_norm_w, s.normed, cfg.norm_eps, h, self._norm_block),
                self._norm_grid,
                num_warps=4,
            )

            w13_p(s.normed, workspace=self.gemm_workspace)
            launch_triton(
                _pixtral_swiglu_silu_kernel,
                self._swiglu_compiled,
                (s.gate_up, s.ffn_act, cfg.intermediate_size, self._swiglu_block),
                self._swiglu_grid,
                num_warps=4,
            )
            w2_p(s.ffn_act, workspace=self.gemm_workspace)

        # 3. Final FFN residual add fused with pre_mm_projector_norm
        if self.staged:
            assert self.staging is not None
            st = self.staging
            st.pre_mm_projector_norm.copy_(w.pre_mm_projector_norm, non_blocking=True)
            st.patch_merger.copy_(w.patch_merger, non_blocking=True)
            st.adapter_w_in.copy_(w.adapter_w_in, non_blocking=True)
            st.adapter_w_out.copy_(w.adapter_w_out, non_blocking=True)
            post_norm_w = st.pre_mm_projector_norm
        else:
            post_norm_w = w.pre_mm_projector_norm

        launch_triton(
            _pixtral_residual_add_rmsnorm_kernel,
            self._res_norm_compiled,
            (s.hidden, s.projected, post_norm_w, s.normed, cfg.norm_eps, h, self._norm_block),
            self._norm_grid,
            num_warps=4,
        )

        # 4. Channel-major 2x2 patch merger + tanh-GELU vision-language adapter
        launch_triton(
            _pixtral_patch_merge_gather_kernel,
            self._merge_compiled,
            (s.normed, m.position_ids, m.num_patches, s.merged_in, self.capacity, h, self._merge_block_d),
            self._merge_grid,
            num_warps=4,
        )
        self.merger_proj(s.merged_in, workspace=self.gemm_workspace)
        self.adapter_in_proj(s.merged_out, workspace=self.gemm_workspace)
        launch_triton(
            _pixtral_gelu_tanh_inplace_kernel,
            self._gelu_compiled,
            (
                s.adapter_mid,
                m.num_patches,
                cfg.text_hidden_size,
                self._gelu_block,
                cfg.projector_gelu_tanh_approximate,
            ),
            self._gelu_grid,
            num_warps=4,
        )
        self.adapter_out_proj(s.adapter_mid, workspace=self.gemm_workspace)
        launch_triton(
            _mask_features_rows_kernel,
            self._mask_out_compiled,
            (s.output, m.num_patches, cfg.text_hidden_size, self._gelu_block),
            self._gelu_grid,
            num_warps=4,
        )
        return s.output


def reference_pixtral_vision_forward(
    pixels_f32: torch.Tensor,
    h_patches: int,
    w_patches: int,
    raw_weights: dict[str, torch.Tensor],
    config: PixtralVisionConfig,
) -> torch.Tensor:
    """Exact PyTorch reference matching Mistral's native Pixtral ViT + PatchMerger + Adapter.

    Takes ``pixels_f32`` of shape ``[h_patches * w_patches, 3 * P * P]`` (channel-first per patch)
    and raw checkpoint weight dict (unpacked ``wq/wk/wv/w1/w3``) and returns
    ``[(h_patches // 2) * (w_patches // 2), text_hidden_size]`` BF16.
    """
    import torch.nn.functional as F

    device = pixels_f32.device
    eps = config.norm_eps
    h = config.hidden_size
    n_heads = config.num_attention_heads
    head_dim = config.head_dim

    def rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(
            torch.bfloat16
        )

    # Patch conv (channel-first [N, 3*P*P] -> [N, H])
    patch_w = raw_weights["vision_encoder.patch_conv.weight"].reshape(h, -1)
    x = F.linear(pixels_f32.to(torch.bfloat16), patch_w)
    x = rmsnorm(x, raw_weights["vision_encoder.ln_pre.weight"])

    # Interleaved complex 2D axial RoPE
    freqs = 1.0 / (
        config.rope_theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    freqs_h = freqs[0::2]
    freqs_w = freqs[1::2]
    grid_h = torch.arange(h_patches, dtype=torch.float32, device=device)
    grid_w = torch.arange(w_patches, dtype=torch.float32, device=device)
    hh, ww = torch.meshgrid(grid_h, grid_w, indexing="ij")
    angles = torch.cat(
        (hh.reshape(-1, 1) * freqs_h[None, :], ww.reshape(-1, 1) * freqs_w[None, :]), dim=-1
    )
    freqs_cis = torch.polar(torch.ones_like(angles), angles)  # [N, head_dim // 2] complex64

    def apply_rope(t: torch.Tensor) -> torch.Tensor:
        tc = torch.view_as_complex(t.float().reshape(*t.shape[:-1], -1, 2))
        out = torch.view_as_real(tc * freqs_cis[:, None, :]).flatten(-2)
        return out.to(t.dtype)

    for i in range(config.num_hidden_layers):
        p = f"vision_encoder.transformer.layers.{i}"
        xn = rmsnorm(x, raw_weights[f"{p}.attention_norm.weight"])
        q = apply_rope(F.linear(xn, raw_weights[f"{p}.attention.wq.weight"]).view(-1, n_heads, head_dim))
        k = apply_rope(F.linear(xn, raw_weights[f"{p}.attention.wk.weight"]).view(-1, n_heads, head_dim))
        v = F.linear(xn, raw_weights[f"{p}.attention.wv.weight"]).view(-1, n_heads, head_dim)
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            is_causal=False,
        ).squeeze(0).transpose(0, 1).reshape(-1, h)
        x = x + F.linear(attn, raw_weights[f"{p}.attention.wo.weight"])

        xn = rmsnorm(x, raw_weights[f"{p}.ffn_norm.weight"])
        g = F.linear(xn, raw_weights[f"{p}.feed_forward.w1.weight"])
        u = F.linear(xn, raw_weights[f"{p}.feed_forward.w3.weight"])
        x = x + F.linear(F.silu(g.float()).to(torch.bfloat16) * u, raw_weights[f"{p}.feed_forward.w2.weight"])

    x = rmsnorm(x, raw_weights["pre_mm_projector_norm.weight"])
    # Exact F.unfold 2x2 patch merger
    x_2d = x.view(h_patches, w_patches, h).permute(2, 0, 1).unsqueeze(0)
    merged = F.unfold(x_2d, kernel_size=2, stride=2).squeeze(0).transpose(0, 1).contiguous()
    x = F.linear(merged, raw_weights["patch_merger.merging_layer.weight"])
    x = F.linear(x, raw_weights["vision_language_adapter.w_in.weight"])
    approx = "tanh" if config.projector_gelu_tanh_approximate else "none"
    x = F.gelu(x.float(), approximate=approx).to(torch.bfloat16)
    x = F.linear(x, raw_weights["vision_language_adapter.w_out.weight"])
    return x
