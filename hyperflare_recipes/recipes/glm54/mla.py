# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Head-sharded GLM-5.4 absorbed MLA with IndexShare and cycle-1 dual-bank SWA attention."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from b12x.attention import sparse_mla
from b12x.attention._shared.mrope import compute_inv_freq, pack_mrope_axes_mask, plan_mrope, run_mrope
from b12x.attention.dsa_indexer import glm_unpooled
from b12x.gemm.blockscaled import NVFP4LinearWeight
from b12x.preparation import PreparedCall
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components.linear import BatchedUnquantizedProjection, prepare_projection
from hyperflare_recipes.components.sparse_mla import PreparedGlmNsaLatentCacheWriter, PreparedSparseMLA
from hyperflare_recipes.components.swa_slot_builder import PreparedSwaSlotBuilder
from ignition.preparation.triton import warmup_triton
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare

from .contract import LATENT_RECORD_BYTES, LOOP_SWA_WINDOW, PAGE_RECORDS
from .dcp import DCP_SWA_EXTRA_WIDTH, compute_dcp_local_visible
from .dcp_ops import Dcp9HeadExchange, PreparedPdlKvBv
from .indexer import (
    INDEX_HEAD_DIM,
    INDEX_K_NORM_EPS,
    INDEX_ROPE_DIM,
    INDEX_TOPK,
    IndexMetadata,
    IndexScratch,
    PreparedGlm54Indexer,
)
from .model import DEFAULT_MROPE_SECTION, DEFAULT_TEXT_ROPE_THETA
from .state import MLAState

HIDDEN_SIZE = 6144
NUM_HEADS = 64
Q_LORA_RANK = 2048
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 192
QK_ROPE_HEAD_DIM = 64
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM
V_HEAD_DIM = 256
ABSORBED_HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM
QKV_A_WIDTH = Q_LORA_RANK + KV_LORA_RANK + QK_ROPE_HEAD_DIM
QKV_A_WK_WIDTH = QKV_A_WIDTH + INDEX_HEAD_DIM
SUPPORTED_LOCAL_HEADS = (8, 16, 32, 64)


@triton.jit(do_not_specialize=("proj_stride", "q_out_stride", "kv_out_stride"))
def _glm54_dual_rms_norm_kernel(
    proj_ptr,
    q_w_ptr,
    kv_w_ptr,
    q_out_ptr,
    kv_out_ptr,
    proj_stride,
    q_out_stride,
    kv_out_stride,
    Q_EPS: tl.constexpr,
    KV_EPS: tl.constexpr,
    Q_N: tl.constexpr,
    KV_N: tl.constexpr,
):
    """Fused q_a_layernorm (2048) + kv_a_layernorm (512) with 0-ULP round_before_weight=True."""
    row = tl.program_id(0).to(tl.int64)
    which = tl.program_id(1)
    if which == 0:
        q_offs = tl.arange(0, Q_N)
        q_x = tl.load(proj_ptr + row * proj_stride + q_offs).to(tl.float32)
        q_inv_rms = tl.rsqrt(tl.sum(q_x * q_x) / Q_N + Q_EPS)
        q_w = tl.load(q_w_ptr + q_offs).to(tl.float32)
        q_y = ((q_x * q_inv_rms).to(tl.bfloat16).to(tl.float32) * q_w).to(tl.bfloat16)
        tl.store(q_out_ptr + row * q_out_stride + q_offs, q_y)
    else:
        kv_offs = tl.arange(0, KV_N)
        kv_x = tl.load(proj_ptr + row * proj_stride + Q_N + kv_offs).to(tl.float32)
        kv_inv_rms = tl.rsqrt(tl.sum(kv_x * kv_x) / KV_N + KV_EPS)
        kv_w = tl.load(kv_w_ptr + kv_offs).to(tl.float32)
        kv_y = ((kv_x * kv_inv_rms).to(tl.bfloat16).to(tl.float32) * kv_w).to(tl.bfloat16)
        tl.store(kv_out_ptr + row * kv_out_stride + kv_offs, kv_y)


@torch.library.custom_op(
    "flare::glm54_dual_rms_norm",
    mutates_args=("q_out", "kv_out"),
)
def _glm54_dual_rms_norm_op(
    projected: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    q_out: torch.Tensor,
    kv_out: torch.Tensor,
    q_eps: float,
    kv_eps: float,
) -> None:
    rows = int(projected.shape[0])
    if rows <= 0:
        return
    with torch.cuda.device(projected.device):
        _glm54_dual_rms_norm_kernel[(rows, 2)](
            projected,
            q_weight,
            kv_weight,
            q_out,
            kv_out,
            int(projected.stride(0)),
            int(q_out.stride(0)),
            int(kv_out.stride(0)),
            Q_EPS=float(q_eps),
            KV_EPS=float(kv_eps),
            Q_N=Q_LORA_RANK,
            KV_N=KV_LORA_RANK,
            num_warps=8,
        )


@_glm54_dual_rms_norm_op.register_fake
def _glm54_dual_rms_norm_fake(
    projected: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    q_out: torch.Tensor,
    kv_out: torch.Tensor,
    q_eps: float,
    kv_eps: float,
) -> None:
    pass


@triton.jit
def _round_fp32_to_bf16_mla(value):
    bits = value.to(tl.uint32, bitcast=True)
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    rounded_bits = (bits + rounding_bias) & 0xFFFF0000
    return rounded_bits.to(tl.float32, bitcast=True)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_heads",
        "nope_row_stride",
        "nope_head_stride",
        "q_rope_row_stride",
        "q_rope_head_stride",
        "k_in_row_stride",
        "abs_row_stride",
        "abs_head_stride",
        "k_out_row_stride",
        "pos_axis_stride",
        "pos_tok_stride",
    ]
)
def _glm54_mrope_assemble_kernel(
    nope_ptr,
    q_rope_ptr,
    k_in_ptr,
    pos_ptr,
    inv_freq_ptr,
    abs_out_ptr,
    k_out_ptr,
    num_tokens,
    num_heads,
    nope_row_stride,
    nope_head_stride,
    q_rope_row_stride,
    q_rope_head_stride,
    k_in_row_stride,
    abs_row_stride,
    abs_head_stride,
    k_out_row_stride,
    pos_axis_stride,
    pos_tok_stride,
    NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    POSITION_AXES: tl.constexpr,
    AXES_MASK: tl.constexpr,
):
    """Fused absorbed_query assembly (512 nope copy + 64 MRoPE) + k_pe MRoPE with pos<0 zeroing.

    Matches b12x mrope.py interleaved BF16 arithmetic to 0 ULP while replacing
    ``zeros(q_rope) + zeros(k_pe) + run_mrope + torch.cat`` with a single launch.
    """
    HALF: tl.constexpr = ROPE_DIM // 2
    tok = tl.program_id(0)
    by = tl.program_id(1)
    if tok >= num_tokens:
        return
    tok64 = tok.to(tl.int64)
    p = tl.arange(0, HALF)

    # First copy the 512-dim nope slice for head blocks (independent of pos<0).
    if by < num_heads:
        h64 = by.to(tl.int64)
        n_offs = tl.arange(0, NOPE_DIM)
        nope_vals = tl.load(nope_ptr + tok64 * nope_row_stride + h64 * nope_head_stride + n_offs)
        tl.store(abs_out_ptr + tok64 * abs_row_stride + h64 * abs_head_stride + n_offs, nope_vals)

    # Check active position; zero rotary outputs when inactive (pos < 0).
    if POSITION_AXES == 1:
        pos0 = tl.load(pos_ptr + tok64 * pos_tok_stride).to(tl.int64)
        inactive = pos0 < 0
        pos = tl.full((HALF,), 0.0, tl.float32) + pos0.to(tl.float32)
    else:
        pos_t = tl.load(pos_ptr + tok64 * pos_tok_stride).to(tl.int64)
        pos_h = tl.load(pos_ptr + pos_axis_stride + tok64 * pos_tok_stride).to(tl.int64)
        pos_w = tl.load(pos_ptr + 2 * pos_axis_stride + tok64 * pos_tok_stride).to(tl.int64)
        inactive = (pos_t < 0) | (pos_h < 0) | (pos_w < 0)
        mask_u64 = tl.full((), AXES_MASK, tl.uint64)
        axis = ((mask_u64 >> (2 * p).to(tl.uint64)) & tl.full((), 3, tl.uint64)).to(tl.int32)
        pos = tl.where(
            axis == 0,
            pos_t.to(tl.float32),
            tl.where(axis == 1, pos_h.to(tl.float32), pos_w.to(tl.float32)),
        )

    if inactive:
        zeros = tl.zeros((HALF,), dtype=tl.bfloat16)
        if by < num_heads:
            h64 = by.to(tl.int64)
            dst = abs_out_ptr + tok64 * abs_row_stride + h64 * abs_head_stride + NOPE_DIM
            tl.store(dst + p, zeros)
            tl.store(dst + HALF + p, zeros)
        else:
            dst = k_out_ptr + tok64 * k_out_row_stride
            tl.store(dst + p, zeros)
            tl.store(dst + HALF + p, zeros)
        return

    inv_f = tl.load(inv_freq_ptr + p).to(tl.float32)
    angle = pos * inv_f
    c = _round_fp32_to_bf16_mla(libdevice.cos(angle))
    s = _round_fp32_to_bf16_mla(libdevice.sin(angle))

    if by < num_heads:
        h64 = by.to(tl.int64)
        src = q_rope_ptr + tok64 * q_rope_row_stride + h64 * q_rope_head_stride
        dst = abs_out_ptr + tok64 * abs_row_stride + h64 * abs_head_stride + NOPE_DIM
    else:
        src = k_in_ptr + tok64 * k_in_row_stride
        dst = k_out_ptr + tok64 * k_out_row_stride

    x0 = tl.load(src + 2 * p).to(tl.float32)
    x1 = tl.load(src + 2 * p + 1).to(tl.float32)
    y0 = _round_fp32_to_bf16_mla(
        _round_fp32_to_bf16_mla(x0 * c) - _round_fp32_to_bf16_mla(x1 * s)
    ).to(tl.bfloat16)
    y1 = _round_fp32_to_bf16_mla(
        _round_fp32_to_bf16_mla(x1 * c) + _round_fp32_to_bf16_mla(x0 * s)
    ).to(tl.bfloat16)
    tl.store(dst + p, y0)
    tl.store(dst + HALF + p, y1)


@torch.library.custom_op(
    "flare::glm54_mrope_assemble",
    mutates_args=("absorbed_out", "k_pe_out"),
)
def _glm54_mrope_assemble_op(
    q_absorbed_nope: torch.Tensor,
    q_rope_in: torch.Tensor,
    k_pe_in: torch.Tensor,
    pos_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    absorbed_out: torch.Tensor,
    k_pe_out: torch.Tensor,
    position_axes: int,
    axes_mask_lo: int,
    axes_mask_hi: int,
) -> None:
    num_tokens = int(q_absorbed_nope.shape[0])
    num_heads = int(q_absorbed_nope.shape[1])
    if num_tokens <= 0 or num_heads <= 0:
        return
    axes_mask = ((int(axes_mask_hi) & 0xFFFFFFFF) << 32) | (int(axes_mask_lo) & 0xFFFFFFFF)
    pos_axis_stride = int(pos_ids.stride(0)) if position_axes == 3 else 0
    pos_tok_stride = int(pos_ids.stride(1)) if position_axes == 3 else int(pos_ids.stride(0))
    with torch.cuda.device(q_absorbed_nope.device):
        _glm54_mrope_assemble_kernel[(num_tokens, num_heads + 1)](
            q_absorbed_nope,
            q_rope_in,
            k_pe_in,
            pos_ids,
            inv_freq,
            absorbed_out,
            k_pe_out,
            num_tokens,
            num_heads,
            int(q_absorbed_nope.stride(0)),
            int(q_absorbed_nope.stride(1)),
            int(q_rope_in.stride(0)),
            int(q_rope_in.stride(1)),
            int(k_pe_in.stride(0)),
            int(absorbed_out.stride(0)),
            int(absorbed_out.stride(1)),
            int(k_pe_out.stride(0)),
            pos_axis_stride,
            pos_tok_stride,
            NOPE_DIM=KV_LORA_RANK,
            ROPE_DIM=QK_ROPE_HEAD_DIM,
            POSITION_AXES=int(position_axes),
            AXES_MASK=axes_mask,
            num_warps=4,
        )


@_glm54_mrope_assemble_op.register_fake
def _glm54_mrope_assemble_fake(
    q_absorbed_nope: torch.Tensor,
    q_rope_in: torch.Tensor,
    k_pe_in: torch.Tensor,
    pos_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    absorbed_out: torch.Tensor,
    k_pe_out: torch.Tensor,
    position_axes: int,
    axes_mask_lo: int,
    axes_mask_hi: int,
) -> None:
    pass


def _warmup_mla_fused_ops(
    device: torch.device,
    *,
    position_axes: int,
    axes_mask: int,
    q_eps: float,
    kv_eps: float,
    pos_dtype: torch.dtype,
) -> None:
    proj = torch.zeros((1, QKV_A_WIDTH), dtype=torch.bfloat16, device=device)
    q_w = torch.ones((Q_LORA_RANK,), dtype=torch.bfloat16, device=device)
    kv_w = torch.ones((KV_LORA_RANK,), dtype=torch.bfloat16, device=device)
    q_out = torch.zeros((1, Q_LORA_RANK), dtype=torch.bfloat16, device=device)
    kv_out = torch.zeros((1, KV_LORA_RANK), dtype=torch.bfloat16, device=device)
    nope = torch.zeros((1, 8, KV_LORA_RANK), dtype=torch.bfloat16, device=device)
    q_rope = torch.zeros((1, 8, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device)
    k_in = torch.zeros((1, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device)
    pos = torch.zeros((3, 1) if position_axes == 3 else (1,), dtype=pos_dtype, device=device)
    inv_f = torch.ones((QK_ROPE_HEAD_DIM // 2,), dtype=torch.float32, device=device)
    abs_out = torch.zeros((1, 8, ABSORBED_HEAD_DIM), dtype=torch.bfloat16, device=device)
    k_out = torch.zeros((1, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device)
    pos_axis_stride = int(pos.stride(0)) if position_axes == 3 else 0
    pos_tok_stride = int(pos.stride(1)) if position_axes == 3 else int(pos.stride(0))
    with torch.cuda.device(device):
        warmup_triton(
            _glm54_dual_rms_norm_kernel,
            (proj, q_w, kv_w, q_out, kv_out, int(proj.stride(0)), int(q_out.stride(0)), int(kv_out.stride(0))),
            (1, 2),
            Q_EPS=float(q_eps),
            KV_EPS=float(kv_eps),
            Q_N=Q_LORA_RANK,
            KV_N=KV_LORA_RANK,
            num_warps=8,
        )
        warmup_triton(
            _glm54_mrope_assemble_kernel,
            (
                nope, q_rope, k_in, pos, inv_f, abs_out, k_out,
                1, 8,
                int(nope.stride(0)), int(nope.stride(1)),
                int(q_rope.stride(0)), int(q_rope.stride(1)),
                int(k_in.stride(0)),
                int(abs_out.stride(0)), int(abs_out.stride(1)),
                int(k_out.stride(0)),
                pos_axis_stride, pos_tok_stride,
            ),
            (1, 9),
            NOPE_DIM=KV_LORA_RANK,
            ROPE_DIM=QK_ROPE_HEAD_DIM,
            POSITION_AXES=int(position_axes),
            AXES_MASK=int(axes_mask),
            num_warps=4,
        )


def _output_width(weight) -> int:
    """Return output row count of a BF16 tensor or packed projection weight."""
    return int(weight.shape[0]) if isinstance(weight, torch.Tensor) else int(weight.out_features)


def _projection_activation_mode(weight) -> str:
    """Select A16 activations for uncalibrated NVFP4 projections and auto otherwise."""
    parts = getattr(weight, "parts", (weight,))
    for part in parts:
        if isinstance(part, NVFP4LinearWeight) and getattr(part, "activation_global_scale", None) is None:
            return "a16"
    return "auto"


def _validate_blocks_per_page(page_tokens: int) -> int:
    if type(page_tokens) is not int or page_tokens <= 0 or page_tokens % PAGE_RECORDS != 0:
        raise ValueError(f"GLM-5.4 page_tokens must be a positive multiple of {PAGE_RECORDS}, got {page_tokens!r}")
    return page_tokens // PAGE_RECORDS


@dataclass(frozen=True)
class MLAScratch:
    """Caller-owned intermediate and selection buffers for one GLM-5.4 MLA layer."""

    projected_input: torch.Tensor
    query_input: torch.Tensor
    query_residual: torch.Tensor
    latent_input: torch.Tensor
    k_pe_input: torch.Tensor
    latent: torch.Tensor
    k_pe: torch.Tensor
    query: torch.Tensor
    absorbed_query: torch.Tensor
    attended: torch.Tensor
    expanded: torch.Tensor
    output: torch.Tensor
    visible: torch.Tensor
    index: IndexScratch | None
    selected_indices: torch.Tensor
    selected_lengths: torch.Tensor
    swa_selected_indices: torch.Tensor | None = None
    swa_selected_lengths: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        heads: int,
        blocks: int,
        mode: str,
        device,
        *,
        page_tokens: int = PAGE_RECORDS,
        loop_swa_window: int = LOOP_SWA_WINDOW,
        dcp_size: int = 1,
        has_indexer: bool = True,
        has_swa: bool = True,
        empty: bool = False,
    ) -> MLAScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f"GLM-5.4 MLA scratch requires positive token capacity, got {tokens!r}")
        if heads not in SUPPORTED_LOCAL_HEADS:
            raise ValueError(
                f"GLM-5.4 MLA requires TP1/TP2/TP4/TP8 local head count in {SUPPORTED_LOCAL_HEADS}, got {heads!r}"
            )
        if type(blocks) is not int or blocks <= 0:
            raise ValueError(f"GLM-5.4 MLA scratch requires positive block capacity, got {blocks!r}")
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 MLA scratch requires mode 'decode' or 'prefill', got {mode!r}")
        _validate_blocks_per_page(page_tokens // dcp_size)

        alloc = torch.empty if empty else torch.zeros

        def buf(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return alloc(shape, dtype=dtype, device=device)

        projected = buf(tokens, QKV_A_WIDTH)
        index = (
            IndexScratch.allocate(
                tokens, blocks, mode, device, page_tokens=page_tokens, dcp_size=dcp_size, empty=empty
            )
            if has_indexer
            else None
        )
        selected_indices = (
            index.topk_indices if index is not None else buf(tokens, INDEX_TOPK, dtype=torch.int32)
        )
        selected_lengths = (
            index.selected_lengths if index is not None else buf(tokens, dtype=torch.int32)
        )
        swa_width = DCP_SWA_EXTRA_WIDTH if (dcp_size > 1 and mode == "decode") else loop_swa_window
        swa_selected_indices = buf(tokens, swa_width, dtype=torch.int32) if has_swa else None
        swa_selected_lengths = buf(tokens, dtype=torch.int32) if has_swa else None
        return cls(
            projected_input=projected,
            query_input=projected[:, :Q_LORA_RANK],
            query_residual=buf(tokens, Q_LORA_RANK),
            latent_input=projected[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK],
            k_pe_input=projected[:, Q_LORA_RANK + KV_LORA_RANK :],
            latent=buf(tokens, KV_LORA_RANK),
            k_pe=buf(tokens, QK_ROPE_HEAD_DIM),
            query=buf(tokens, heads, QK_HEAD_DIM),
            absorbed_query=buf(tokens, heads, ABSORBED_HEAD_DIM),
            attended=buf(tokens, heads, KV_LORA_RANK),
            expanded=buf(tokens, heads, V_HEAD_DIM),
            output=buf(tokens, HIDDEN_SIZE),
            visible=buf(tokens, dtype=torch.int32),
            index=index,
            selected_indices=selected_indices,
            selected_lengths=selected_lengths,
            swa_selected_indices=swa_selected_indices,
            swa_selected_lengths=swa_selected_lengths,
        )

    def rows(self, tokens: int, mode: str) -> MLAScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("GLM-5.4 MLA rows exceed scratch capacity")
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 MLA rows require mode 'decode' or 'prefill', got {mode!r}")
        index = None if self.index is None else self.index.rows(tokens, mode)
        return MLAScratch(
            projected_input=self.projected_input[:tokens],
            query_input=self.query_input[:tokens],
            query_residual=self.query_residual[:tokens],
            latent_input=self.latent_input[:tokens],
            k_pe_input=self.k_pe_input[:tokens],
            latent=self.latent[:tokens],
            k_pe=self.k_pe[:tokens],
            query=self.query[:tokens],
            absorbed_query=self.absorbed_query[:tokens],
            attended=self.attended[:tokens],
            expanded=self.expanded[:tokens],
            output=self.output[:tokens],
            visible=self.visible[:tokens],
            index=index,
            selected_indices=index.topk_indices if index is not None else self.selected_indices[:tokens],
            selected_lengths=index.selected_lengths if index is not None else self.selected_lengths[:tokens],
            swa_selected_indices=None if self.swa_selected_indices is None else self.swa_selected_indices[:tokens],
            swa_selected_lengths=None if self.swa_selected_lengths is None else self.swa_selected_lengths[:tokens],
        )


def _validate_cache_tensor(
    cache: torch.Tensor,
    device: torch.device,
    label: str,
    *,
    expected_page_size: int = PAGE_RECORDS,
) -> None:
    if (
        not isinstance(cache, torch.Tensor)
        or cache.dtype != torch.uint8
        or cache.ndim != 3
        or tuple(cache.shape[1:]) != (expected_page_size, LATENT_RECORD_BYTES)
        or cache.device != device
    ):
        raise ValueError(
            f"{label} must be uint8 [blocks, {expected_page_size}, {LATENT_RECORD_BYTES}] on {device}"
        )
    min_block_stride = expected_page_size * LATENT_RECORD_BYTES
    if (
        cache.stride(2) != 1
        or cache.stride(1) != LATENT_RECORD_BYTES
        or cache.stride(0) < min_block_stride
        or cache.stride(0) % 16 != 0
        or cache.data_ptr() % 16 != 0
    ):
        raise ValueError(
            f"{label} must have packed 656-byte records and 16-byte-aligned block stride >= {min_block_stride}, "
            f"got strides {tuple(cache.stride())}"
        )


def _declare_mrope_plan(
    *,
    session,
    name: str,
    device: torch.device,
    position_axes: int,
    mrope_section: tuple[int, int, int],
    pos_tensor: torch.Tensor,
    inv_freq: torch.Tensor,
    example_q_rot: torch.Tensor,
    example_k_rot: torch.Tensor | None,
    example_q_out: torch.Tensor,
    example_k_out: torch.Tensor | None,
):
    plan = plan_mrope(
        device=device,
        rope_dim=QK_ROPE_HEAD_DIM,
        position_axes=position_axes,
        mrope_section=mrope_section,
        mrope_interleaved=True,
        dtype=torch.bfloat16,
        position_dtype=pos_tensor.dtype,
    )
    declare(
        session,
        (
            plan.request(
                name=f"{name}.mrope",
                prepare_call=lambda plan_state: PreparedCall(
                    run=lambda: plan_state.run(
                        example_q_rot,
                        example_k_rot,
                        pos_tensor,
                        inv_freq,
                        q_out=example_q_out,
                        k_out=example_k_out,
                    )
                ),
            ),
        ),
    )
    return plan


class PreparedGlm54MLA:
    """Head-sharded absorbed GLM-5.4 MLA for single-bank, IndexShare, and cycle-1 dual-bank execution.

    In single-bank mode (``dual_bank=False``, used by prelude layers 0..25,
    loop cycle 0 layers 26..53, coda layers 54..77, and MTP layer 78), the
    operator writes 656-byte FP8 latent plus BF16 interleaved 3D MRoPE records
    into ``state.cache`` at ``metadata.token_slots``. Full-indexer layers run
    ``PreparedGlm54Indexer`` to select physical top-k slots; shared layers reuse
    the preceding full-indexer layer's ``(prev_topk_indices, prev_selected_lengths)``.

    In dual-bank mode (``dual_bank=True``, used by loop cycle 1 layers 26..53),
    the operator writes cycle 1's latent records into ``state.loop.cache`` at
    ``metadata.swa_token_slots``, skips indexing, and runs single-softmax
    dual-bank ``PreparedSparseMLA`` over cycle 0's ``state.cache`` (indexed by
    cycle 0's top-k slots) concatenated with cycle 1's ``state.loop.cache``
    (indexed by causal SWA=128 slots). Physical loop layers share all projection,
    absorption, expansion, and normalization weights between cycle 0 and cycle 1
    by constructing cycle 1 through ``prepare_cycle1(...)``.

    Output projection returns this rank's partial ``[tokens, 6144]`` contribution
    before the decoder layer's tensor-parallel reduction.
    """

    def __init__(
        self,
        module,
        weights: dict[str, object],
        source: torch.Tensor,
        scratch: MLAScratch,
        state: MLAState,
        metadata: IndexMetadata,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        page_tokens: int = PAGE_RECORDS,
        max_cache_pages: int | None = None,
        dual_bank: bool = False,
        cache_only: bool = False,
        swa_slot_builder: PreparedSwaSlotBuilder | None = None,
        position_axes: int = 3,
        mrope_section: tuple[int, int, int] | None = None,
        rope_theta: float | None = None,
        inv_freq: torch.Tensor | None = None,
        dcp=None,
        extra_prefetch_weights: tuple[torch.Tensor, ...] = (),
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 MLA mode must be 'decode' or 'prefill', got {mode!r}")
        if position_axes not in (1, 3):
            raise ValueError(f"GLM-5.4 MLA position_axes must be 1 or 3, got {position_axes!r}")
        if dual_bank and cache_only:
            raise ValueError("GLM-5.4 MLA cannot combine dual_bank=True with cache_only=True")

        dcp_size = 1 if dcp is None else int(dcp.dcp_size)
        blocks_per_page = _validate_blocks_per_page(page_tokens // dcp_size)
        rows, heads = int(scratch.query.shape[0]), int(scratch.query.shape[1])
        device = source.device
        if heads not in SUPPORTED_LOCAL_HEADS:
            raise ValueError(
                f"GLM-5.4 MLA requires local head count in {SUPPORTED_LOCAL_HEADS}, got {heads!r}"
            )
        if (
            source.ndim != 2
            or source.shape != (rows, HIDDEN_SIZE)
            or source.dtype != torch.bfloat16
            or scratch.query.device != device
            or scratch.projected_input.shape != (rows, QKV_A_WIDTH)
            or scratch.query_residual.shape != (rows, Q_LORA_RANK)
            or scratch.latent.shape != (rows, KV_LORA_RANK)
            or scratch.k_pe.shape != (rows, QK_ROPE_HEAD_DIM)
            or scratch.absorbed_query.shape != (rows, heads, ABSORBED_HEAD_DIM)
            or scratch.attended.shape != (rows, heads, KV_LORA_RANK)
            or scratch.expanded.shape != (rows, heads, V_HEAD_DIM)
            or scratch.output.shape != (rows, HIDDEN_SIZE)
        ):
            raise ValueError(
                f"GLM-5.4 MLA requires BF16 [{rows}, {HIDDEN_SIZE}] source and matching scratch on {device}"
            )
        if (
            module.hidden_size,
            module.num_heads,
            module.q_lora_rank,
            module.kv_lora_rank,
            module.qk_nope_head_dim,
            module.qk_rope_head_dim,
            module.qk_head_dim,
            module.v_head_dim,
        ) != (
            HIDDEN_SIZE,
            NUM_HEADS,
            Q_LORA_RANK,
            KV_LORA_RANK,
            QK_NOPE_HEAD_DIM,
            QK_ROPE_HEAD_DIM,
            QK_HEAD_DIM,
            V_HEAD_DIM,
        ):
            raise ValueError("GLM-5.4 MLA module geometry does not match canonical GLM-5.4 dimensions")
        _validate_cache_tensor(state.cache, device, "GLM-5.4 main latent cache")
        extra_page_size = 0
        if dual_bank:
            if state.loop is None:
                raise ValueError("dual-bank GLM-5.4 MLA requires state.loop to be allocated")
            extra_page_size = (
                int(state.loop.window_tokens) if state.loop.ring_capacity > 0 else PAGE_RECORDS
            )
            _validate_cache_tensor(
                state.loop.cache,
                device,
                "GLM-5.4 cycle-1 SWA latent cache",
                expected_page_size=extra_page_size,
            )
            if scratch.swa_selected_indices is None or scratch.swa_selected_lengths is None:
                raise ValueError("dual-bank GLM-5.4 MLA requires scratch SWA selection buffers")

        config = getattr(module, "config", None)
        resolved_section = (
            tuple(mrope_section)
            if mrope_section is not None
            else (tuple(config.mrope_section) if config is not None else DEFAULT_MROPE_SECTION)
        )
        resolved_theta = (
            float(rope_theta)
            if rope_theta is not None
            else (float(config.rope_theta) if config is not None else DEFAULT_TEXT_ROPE_THETA)
        )

        self.module = module
        self.dcp = dcp
        self.dcp_size = dcp_size
        self.state = state
        self.cache = state.cache
        self.extra_cache: torch.Tensor | None = state.loop.cache if dual_bank else None
        self.scratch: MLAScratch | None = scratch
        self.metadata: IndexMetadata | None = metadata
        self.mode = mode
        self.rows = rows
        self.heads = heads
        self.device = device
        self.page_tokens = page_tokens
        self.blocks_per_page = blocks_per_page
        self.dual_bank = bool(dual_bank)
        self.cache_only = bool(cache_only)
        self._extra_page_size = extra_page_size
        self.position_axes = position_axes
        self.mrope_section = resolved_section
        self.rope_theta = resolved_theta
        self._functional = False
        self._max_cache_pages = max_cache_pages

        q_a_norm = weights["q_a_layernorm.weight"]
        kv_a_norm = weights["kv_a_layernorm.weight"]
        if not isinstance(q_a_norm, torch.Tensor) or not isinstance(kv_a_norm, torch.Tensor):
            raise TypeError("q_a_layernorm.weight and kv_a_layernorm.weight must be tensors")
        record_numeric_tensor(q_a_norm)
        record_numeric_tensor(kv_a_norm)
        module.q_a_layernorm.weight = torch.nn.Parameter(q_a_norm, requires_grad=False)
        module.kv_a_layernorm.weight = torch.nn.Parameter(kv_a_norm, requires_grad=False)
        self.q_a_layernorm_weight = q_a_norm
        self.kv_a_layernorm_weight = kv_a_norm
        self.q_a_eps = float(module.q_a_layernorm.variance_epsilon)
        self.kv_a_eps = float(module.kv_a_layernorm.variance_epsilon)

        if inv_freq is None:
            self.inv_freq = persistent_copy(
                compute_inv_freq(QK_ROPE_HEAD_DIM, resolved_theta, device=device)
            )
        else:
            if (
                inv_freq.shape != (QK_ROPE_HEAD_DIM // 2,)
                or inv_freq.dtype != torch.float32
                or inv_freq.device != device
                or not inv_freq.is_contiguous()
            ):
                raise ValueError(
                    f"inv_freq must be contiguous float32 ({QK_ROPE_HEAD_DIM // 2},) on {device}"
                )
            self.inv_freq = inv_freq

        pos_tensor = metadata.mrope_positions if position_axes == 3 else metadata.positions
        self.mrope_plan = _declare_mrope_plan(
            session=session,
            name=name,
            device=device,
            position_axes=position_axes,
            mrope_section=resolved_section,
            pos_tensor=pos_tensor,
            inv_freq=self.inv_freq,
            example_q_rot=scratch.k_pe_input if cache_only else scratch.query[:, :, QK_NOPE_HEAD_DIM:],
            example_k_rot=None if cache_only else scratch.k_pe_input,
            example_q_out=scratch.k_pe if cache_only else scratch.absorbed_query[:, :, KV_LORA_RANK:],
            example_k_out=None if cache_only else scratch.k_pe,
        )

        self.projections: dict[str, object] = {}
        qkv_a_weight = weights["qkv_a_proj"]
        qkv_a_width = _output_width(qkv_a_weight)
        if qkv_a_width not in (QKV_A_WIDTH, QKV_A_WK_WIDTH):
            raise ValueError(
                f"GLM-5.4 qkv_a_proj requires output width {QKV_A_WIDTH} or {QKV_A_WK_WIDTH}, got {qkv_a_width}"
            )
        self._qkv_a_includes_wk = qkv_a_width == QKV_A_WK_WIDTH
        self._mrope_axes_mask = pack_mrope_axes_mask(resolved_section) if position_axes == 3 else 0
        if not cache_only:
            _warmup_mla_fused_ops(
                device,
                position_axes=position_axes,
                axes_mask=self._mrope_axes_mask,
                q_eps=self.q_a_eps,
                kv_eps=self.kv_a_eps,
                pos_dtype=pos_tensor.dtype,
            )
        qkv_a_out_ex = (
            torch.zeros((rows, QKV_A_WK_WIDTH), dtype=torch.bfloat16, device=device)
            if self._qkv_a_includes_wk
            else scratch.projected_input
        )
        self.projections["qkv_a_proj"] = prepare_projection(
            source,
            qkv_a_weight,
            qkv_a_out_ex,
            session=session,
            name=f"{name}.qkv_a_proj",
            workspace=workspace,
            activation_mode=_projection_activation_mode(qkv_a_weight),
            staging=scratch.output,
        )

        writer_cache = state.loop.cache if dual_bank else state.cache
        writer_slots = metadata.swa_token_slots if dual_bank else metadata.token_slots
        self.writer = PreparedGlmNsaLatentCacheWriter(
            scratch.latent,
            scratch.k_pe,
            writer_cache,
            writer_slots,
            session=session,
            name=f"{name}.cache_write",
        )

        self.indexer: PreparedGlm54Indexer | None = None
        self._absorb_key_projection = None
        self._absorb_key_plan = None
        self._absorb_k_norm_weight: torch.Tensor | None = None
        self._absorb_k_norm_bias: torch.Tensor | None = None
        self._absorb_k_norm_eps: float = INDEX_K_NORM_EPS
        self._absorb_index_cache: torch.Tensor | None = None

        if cache_only:
            self.query_absorption = None
            self.value_expansion = None
            self.absorb_weights = None
            self.expand_weights = None
            self.attention = None
            self.swa_slot_builder = None
            if module.indexer is not None and not module.skip_topk:
                if state.index is None:
                    raise ValueError("cache_only GLM-5.4 full-indexer layer requires state.index")
                k_norm_weight = weights["indexer.k_norm.weight"]
                k_norm_bias = weights["indexer.k_norm.bias"]
                if not isinstance(k_norm_weight, torch.Tensor) or not isinstance(k_norm_bias, torch.Tensor):
                    raise TypeError("indexer.k_norm.weight and indexer.k_norm.bias must be tensors")
                record_numeric_tensor(k_norm_weight)
                record_numeric_tensor(k_norm_bias)
                key_buf = (
                    scratch.index.key
                    if scratch.index is not None
                    else torch.zeros((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
                )
                self._absorb_key_projection = (
                    None
                    if self._qkv_a_includes_wk
                    else prepare_projection(
                        source,
                        weights["indexer.wk"],
                        key_buf,
                        session=session,
                        name=f"{name}.indexer.wk",
                        workspace=workspace,
                        activation_mode="auto",
                    )
                )
                self._absorb_k_norm_weight = k_norm_weight
                self._absorb_k_norm_bias = k_norm_bias
                self._absorb_k_norm_eps = float(getattr(module.indexer.k_norm, "eps", INDEX_K_NORM_EPS))
                self._absorb_index_cache = state.index.cache
                section_arg = resolved_section if position_axes == 3 else None
                self._absorb_key_plan = glm_unpooled.plan_write_keys(
                    device,
                    head_dim=INDEX_HEAD_DIM,
                    rope_dim=INDEX_ROPE_DIM,
                    page_size=PAGE_RECORDS,
                    hadamard=True,
                    apply_mrope=True,
                    position_axes=position_axes,
                    mrope_section=section_arg,
                    power_of_two_scale=True,
                    norm_dtype=k_norm_weight.dtype,
                )
                eps_val = self._absorb_k_norm_eps
                inv_freq_ref = self.inv_freq
                declare(
                    session,
                    (
                        self._absorb_key_plan.request(
                            name=f"{name}.indexer.write_keys",
                            prepare_call=lambda plan_state: PreparedCall(
                                run=lambda: plan_state.write_keys(
                                    key_buf,
                                    k_norm_weight,
                                    k_norm_bias,
                                    state.index.cache,
                                    metadata.token_slots,
                                    position_ids=pos_tensor,
                                    inv_freq=inv_freq_ref,
                                    eps=eps_val,
                                )
                            ),
                        ),
                    ),
                )
            return

        q_b_weight = weights["q_b_proj"]
        o_weight = weights["o_proj"]
        if _output_width(q_b_weight) != heads * QK_HEAD_DIM:
            raise ValueError(
                f"GLM-5.4 q_b_proj requires output width {heads * QK_HEAD_DIM}, got {_output_width(q_b_weight)}"
            )
        if _output_width(o_weight) != HIDDEN_SIZE:
            raise ValueError(f"GLM-5.4 o_proj requires output width {HIDDEN_SIZE}, got {_output_width(o_weight)}")
        def _prefetch_tensors(weight_obj) -> tuple[torch.Tensor, ...]:
            """Return original contiguous weight tensors directly (no uint8 view pollution)."""
            if isinstance(weight_obj, torch.Tensor) and weight_obj.is_contiguous():
                return (weight_obj,)
            inner = getattr(weight_obj, "weight", None)
            vals = getattr(inner, "values", None)
            if isinstance(vals, torch.Tensor) and vals.is_contiguous():
                return (vals,)
            parts = getattr(weight_obj, "parts", None)
            if parts is not None:
                out_views: list[torch.Tensor] = []
                for p in parts:
                    out_views.extend(_prefetch_tensors(p))
                return tuple(out_views)
            return ()

        kv_b = weights["kv_b_proj"]
        if not isinstance(kv_b, torch.Tensor) or kv_b.dtype != torch.bfloat16 or kv_b.device != device:
            raise ValueError("GLM-5.4 absorbed kv_b_proj must be a BF16 tensor on the MLA device")
        kv_head_width = QK_NOPE_HEAD_DIM + V_HEAD_DIM
        if kv_b.shape == (heads * kv_head_width, KV_LORA_RANK):
            kv_b = kv_b.view(heads, kv_head_width, KV_LORA_RANK)
        elif kv_b.shape != (heads, kv_head_width, KV_LORA_RANK):
            raise ValueError(
                f"GLM-5.4 kv_b_proj must have shape ({heads}, {kv_head_width}, {KV_LORA_RANK}), "
                f"got {tuple(kv_b.shape)}"
            )
        self.absorb_weights = kv_b[:, :QK_NOPE_HEAD_DIM, :]
        self.expand_weights = kv_b[:, QK_NOPE_HEAD_DIM:, :]
        o_pf = _prefetch_tensors(o_weight) if (self.dcp is not None and mode == "decode") else ()
        self._o_proj_prefetch_u8: torch.Tensor | None = o_pf[0] if o_pf else None
        extra_pf: list[torch.Tensor] = []
        if self.dcp is not None and mode == "decode":
            extra_pf.extend(o_pf[1:])
            for w in extra_prefetch_weights:
                extra_pf.extend(_prefetch_tensors(w))
        self._extra_prefetch_u8: tuple[torch.Tensor, ...] = tuple(extra_pf)
        self.pdl_kv_b_v: PreparedPdlKvBv | None = (
            PreparedPdlKvBv(max_rows=rows, device=device)
            if (self.dcp is not None and mode == "decode" and rows <= 128)
            else None
        )
        self._aux_stream_handle: int = (
            int(workspace.auxiliary_stream.cuda_stream)
            if (self.dcp is not None and mode == "decode" and getattr(workspace, "overlap", False))
            else 0
        )
        self._overlap_qag: bool = self._aux_stream_handle != 0

        self.projections["q_b_proj"] = prepare_projection(
            scratch.query_residual,
            q_b_weight,
            scratch.query.view(rows, heads * QK_HEAD_DIM),
            session=session,
            name=f"{name}.q_b_proj",
            workspace=workspace,
            activation_mode=_projection_activation_mode(q_b_weight),
        )
        self.projections["o_proj"] = prepare_projection(
            scratch.expanded.view(rows, heads * V_HEAD_DIM),
            o_weight,
            scratch.output,
            session=session,
            name=f"{name}.o_proj",
            workspace=workspace,
            activation_mode=_projection_activation_mode(o_weight),
        )
        self.query_absorption = BatchedUnquantizedProjection(
            scratch.query.reshape(-1)[: heads * rows * QK_NOPE_HEAD_DIM].view(heads, rows, QK_NOPE_HEAD_DIM),
            self.absorb_weights,
            scratch.attended.transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb_query",
        )
        self.value_expansion = BatchedUnquantizedProjection(
            scratch.attended.transpose(0, 1),
            self.expand_weights,
            scratch.expanded.transpose(0, 1),
            major="k",
            session=session,
            name=f"{name}.expand_value",
        )

        if not dual_bank and module.indexer is not None and not module.skip_topk:
            if state.index is None:
                raise ValueError("GLM-5.4 full-indexer MLA layer requires state.index")
            if scratch.index is None:
                raise ValueError("GLM-5.4 full-indexer MLA layer requires scratch.index")
            self.indexer = PreparedGlm54Indexer(
                module.indexer,
                weights,
                source,
                scratch.query_residual,
                scratch.index,
                state.index,
                metadata,
                mode=mode,
                session=session,
                name=f"{name}.indexer",
                workspace=workspace,
                page_tokens=page_tokens,
                position_axes=position_axes,
                mrope_section=resolved_section,
                rope_theta=resolved_theta,
                inv_freq=self.inv_freq,
                skip_key_projection=self._qkv_a_includes_wk,
                dcp=self.dcp,
            )

        self.attention, self.swa_slot_builder = self._init_attention(
            scratch=scratch,
            state=state,
            metadata=metadata,
            session=session,
            name=name,
            workspace=workspace,
            dual_bank=dual_bank,
            swa_slot_builder=swa_slot_builder,
            max_cache_pages=max_cache_pages,
        )

    def _init_attention(
        self,
        *,
        scratch: MLAScratch,
        state: MLAState,
        metadata: IndexMetadata,
        session,
        name: str,
        workspace,
        dual_bank: bool,
        swa_slot_builder: PreparedSwaSlotBuilder | None,
        max_cache_pages: int | None,
    ) -> tuple[PreparedSparseMLA, PreparedSwaSlotBuilder | None]:
        dcp_decode = self.dcp is not None and self.mode == "decode"
        dcp_prefill = self.dcp is not None and self.mode == "prefill"
        if dcp_prefill:
            from ignition.preparation.examples import declaration_tensor

            linear_pages = self.dcp.max_superpages * self.dcp_size
            max_kv_rows = linear_pages * PAGE_RECORDS
            attn_cache = declaration_tensor(
                self.dcp.examples,
                "glm54_dcp_linear_latent_ex",
                (linear_pages, PAGE_RECORDS, LATENT_RECORD_BYTES),
                torch.uint8,
                self.device,
            )
            attn_heads = self.heads
            attn_q = scratch.absorbed_query
            attn_out = scratch.attended
            attn_lse = None
            return_lse = False
        elif dcp_decode:
            from ignition.preparation.examples import declaration_tensor

            max_kv_rows = max(state.cache.shape[0], self.blocks_per_page * (max_cache_pages or 0)) * PAGE_RECORDS
            attn_cache = state.cache
            attn_heads = NUM_HEADS
            attn_q = declaration_tensor(
                self.dcp.examples,
                f"glm54_dcp_q64_r{self.rows}",
                (self.rows, NUM_HEADS, ABSORBED_HEAD_DIM),
                torch.bfloat16,
                self.device,
            )
            attn_out = declaration_tensor(
                self.dcp.examples,
                f"glm54_dcp_o64_r{self.rows}",
                (self.rows, NUM_HEADS, KV_LORA_RANK),
                torch.bfloat16,
                self.device,
            )
            attn_lse = declaration_tensor(
                self.dcp.examples,
                f"glm54_dcp_lse64_r{self.rows}",
                (self.rows, NUM_HEADS),
                torch.float32,
                self.device,
            )
            return_lse = True
        else:
            max_kv_rows = max(state.cache.shape[0], self.blocks_per_page * (max_cache_pages or 0)) * PAGE_RECORDS
            attn_cache = state.cache
            attn_heads = self.heads
            attn_q = scratch.absorbed_query
            attn_out = scratch.attended
            attn_lse = None
            return_lse = False
        sparse_mode = "decode" if self.mode == "decode" else "extend"
        if not dual_bank:
            caps = sparse_mla.Caps(
                device=self.device,
                num_q_heads=attn_heads,
                max_q_rows=self.rows,
                max_width=INDEX_TOPK,
                softmax_scale=self.module.scaling,
                max_batch=self.rows,
                max_kv_rows=max_kv_rows,
                kv_dtype=torch.uint8,
                head_dim=ABSORBED_HEAD_DIM,
                v_head_dim=KV_LORA_RANK,
                page_size=PAGE_RECORDS,
                model_type=sparse_mla.ModelType.GLM_NSA,
                cache_record_bytes=LATENT_RECORD_BYTES,
                has_extra_cache=False,
                mode=sparse_mode,
                return_lse=return_lse,
                lse_scale="base2",
            )
            attention = PreparedSparseMLA(
                attn_q,
                attn_cache,
                scratch.selected_indices,
                scratch.visible,
                scratch.selected_lengths,
                attn_out,
                caps=caps,
                session=session,
                name=f"{name}.attention",
                workspace=workspace,
                lse=attn_lse,
            )
            return attention, None

        assert state.loop is not None
        assert scratch.swa_selected_indices is not None and scratch.swa_selected_lengths is not None
        window_tokens = int(state.loop.window_tokens)
        extra_width = DCP_SWA_EXTRA_WIDTH if dcp_decode else window_tokens
        extra_page_size = self._extra_page_size
        caps = sparse_mla.Caps(
            device=self.device,
            num_q_heads=attn_heads,
            max_q_rows=self.rows,
            max_width=INDEX_TOPK,
            softmax_scale=self.module.scaling,
            max_batch=self.rows,
            max_kv_rows=max_kv_rows,
            kv_dtype=torch.uint8,
            head_dim=ABSORBED_HEAD_DIM,
            v_head_dim=KV_LORA_RANK,
            page_size=PAGE_RECORDS,
            model_type=sparse_mla.ModelType.GLM_NSA,
            cache_record_bytes=LATENT_RECORD_BYTES,
            has_extra_cache=True,
            max_extra_width=extra_width,
            extra_page_size=extra_page_size,
            mode=sparse_mode,
            return_lse=return_lse,
            lse_scale="base2",
        )
        attention = PreparedSparseMLA(
            attn_q,
            attn_cache,
            scratch.selected_indices,
            scratch.visible,
            scratch.selected_lengths,
            attn_out,
            caps=caps,
            session=session,
            name=f"{name}.attention",
            workspace=workspace,
            lse=attn_lse,
            extra_cache=state.loop.cache,
            extra_selected=scratch.swa_selected_indices,
            extra_selected_lengths=scratch.swa_selected_lengths,
        )
        if dcp_decode:
            return attention, None
        builder = (
            swa_slot_builder
            if swa_slot_builder is not None
            else PreparedSwaSlotBuilder(
                page_size=extra_page_size if state.loop.ring_capacity > 0 else self.page_tokens,
                window_size=window_tokens,
                max_window=int(scratch.swa_selected_indices.shape[1]),
                ring_capacity=int(state.loop.ring_capacity),
                device=self.device,
                positions_dtype=metadata.positions.dtype,
                requests_dtype=metadata.requests.dtype,
                extra_selected_indices=scratch.swa_selected_indices,
                extra_selected_lengths=scratch.swa_selected_lengths,
            )
        )
        return attention, builder

    def prepare_cycle1(
        self,
        *,
        session,
        name: str,
        workspace,
        scratch: MLAScratch | None = None,
        metadata: IndexMetadata | None = None,
        swa_slot_builder: PreparedSwaSlotBuilder | None = None,
        max_cache_pages: int | None = None,
    ) -> PreparedGlm54MLA:
        """Build a dual-bank cycle-1 view sharing all projection, BMM, norm, and MRoPE state.

        Only the cycle-1 SWA cache writer, dual-bank ``PreparedSparseMLA`` plan,
        and optional ``PreparedSwaSlotBuilder`` are declared; physical layer
        weights and linear plans are reused without duplication.
        """
        if self.dual_bank:
            raise RuntimeError("prepare_cycle1 requires a single-bank cycle-0 PreparedGlm54MLA")
        if self.cache_only:
            raise RuntimeError("prepare_cycle1 is not supported for cache_only PreparedGlm54MLA")
        if self._functional:
            raise RuntimeError("prepare_cycle1 must be called before functional()")
        if self.state.loop is None:
            raise ValueError("prepare_cycle1 requires state.loop to be allocated on this layer")

        cycle1_scratch = self.scratch if scratch is None else scratch
        cycle1_metadata = self.metadata if metadata is None else metadata
        if cycle1_scratch is None or cycle1_metadata is None:
            raise ValueError("prepare_cycle1 requires active scratch and metadata")
        if cycle1_scratch.swa_selected_indices is None or cycle1_scratch.swa_selected_lengths is None:
            raise ValueError("prepare_cycle1 requires scratch SWA selection buffers")
        if int(cycle1_scratch.query.shape[0]) != self.rows or int(cycle1_scratch.query.shape[1]) != self.heads:
            raise ValueError("prepare_cycle1 scratch rows and heads must match cycle 0")

        extra_page_size = (
            int(self.state.loop.window_tokens) if self.state.loop.ring_capacity > 0 else PAGE_RECORDS
        )
        _validate_cache_tensor(
            self.state.loop.cache,
            self.device,
            "GLM-5.4 cycle-1 SWA latent cache",
            expected_page_size=extra_page_size,
        )

        view = object.__new__(PreparedGlm54MLA)
        view.module = self.module
        view.dcp = self.dcp
        view.dcp_size = self.dcp_size
        view.state = self.state
        view.cache = self.state.cache
        view.extra_cache = self.state.loop.cache
        view.scratch = cycle1_scratch
        view.metadata = cycle1_metadata
        view.mode = self.mode
        view.rows = self.rows
        view.heads = self.heads
        view.device = self.device
        view.page_tokens = self.page_tokens
        view.blocks_per_page = self.blocks_per_page
        view.dual_bank = True
        view.cache_only = False
        view._extra_page_size = extra_page_size
        view.position_axes = self.position_axes
        view.mrope_section = self.mrope_section
        view.rope_theta = self.rope_theta
        view._functional = False
        view._max_cache_pages = self._max_cache_pages if max_cache_pages is None else max_cache_pages

        view.q_a_layernorm_weight = self.q_a_layernorm_weight
        view.kv_a_layernorm_weight = self.kv_a_layernorm_weight
        view.q_a_eps = self.q_a_eps
        view.kv_a_eps = self.kv_a_eps
        view.inv_freq = self.inv_freq
        view.mrope_plan = self.mrope_plan
        view._qkv_a_includes_wk = self._qkv_a_includes_wk
        view._mrope_axes_mask = self._mrope_axes_mask
        view.projections = self.projections
        view.absorb_weights = self.absorb_weights
        view.expand_weights = self.expand_weights
        view.query_absorption = self.query_absorption
        view.value_expansion = self.value_expansion
        view.pdl_kv_b_v = self.pdl_kv_b_v
        view._o_proj_prefetch_u8 = self._o_proj_prefetch_u8
        view._extra_prefetch_u8 = self._extra_prefetch_u8
        view._aux_stream_handle = self._aux_stream_handle
        view._overlap_qag = self._overlap_qag
        view.indexer = None
        view._absorb_key_projection = None
        view._absorb_key_plan = None
        view._absorb_k_norm_weight = None
        view._absorb_k_norm_bias = None
        view._absorb_k_norm_eps = INDEX_K_NORM_EPS
        view._absorb_index_cache = None

        view.writer = PreparedGlmNsaLatentCacheWriter(
            cycle1_scratch.latent,
            cycle1_scratch.k_pe,
            self.state.loop.cache,
            cycle1_metadata.swa_token_slots,
            session=session,
            name=f"{name}.cache_write",
        )
        view.attention, view.swa_slot_builder = view._init_attention(
            scratch=cycle1_scratch,
            state=self.state,
            metadata=cycle1_metadata,
            session=session,
            name=name,
            workspace=workspace,
            dual_bank=True,
            swa_slot_builder=swa_slot_builder,
            max_cache_pages=view._max_cache_pages,
        )
        return view

    def _position_ids(self, metadata: IndexMetadata) -> torch.Tensor:
        return metadata.mrope_positions if self.position_axes == 3 else metadata.positions

    def rebind_cache(self, cache: torch.Tensor) -> None:
        """Bind replacement main-bank latent storage before CUDA graph capture."""
        _validate_cache_tensor(cache, self.device, "replacement main latent cache")
        self.cache = cache
        if not self.dual_bank:
            self.writer.rebind_cache(cache)
        if self.attention is not None and not (self.dcp is not None and self.mode == "prefill"):
            self.attention.rebind_cache(cache)

    def rebind_extra_cache(self, extra_cache: torch.Tensor) -> None:
        """Bind replacement cycle-1 SWA latent storage before CUDA graph capture."""
        if not self.dual_bank:
            raise ValueError("rebind_extra_cache requires dual-bank GLM-5.4 MLA")
        _validate_cache_tensor(
            extra_cache,
            self.device,
            "replacement cycle-1 SWA latent cache",
            expected_page_size=self._extra_page_size,
        )
        self.extra_cache = extra_cache
        self.writer.rebind_cache(extra_cache)
        if self.attention is not None:
            self.attention.rebind_extra_cache(extra_cache)

    def rebind_pages(self) -> None:
        """Rebind cache writers, indexer, and sparse attention to ``self.state`` after pool resize."""
        self.rebind_cache(self.state.cache)
        if self.dual_bank:
            if self.state.loop is None:
                raise ValueError("dual-bank GLM-5.4 MLA state is missing loop SWA storage")
            self.rebind_extra_cache(self.state.loop.cache)
        if self.indexer is not None:
            self.indexer.rebind_pages()
        if self._absorb_key_plan is not None and self.state.index is not None:
            self._absorb_index_cache = self.state.index.cache

    def functional(self, *, session) -> PreparedGlm54MLA:
        """Release declaration scratch so forward invocations allocate intermediates locally."""
        if self._functional:
            return self
        for projection in self.projections.values():
            projection.functional(session=session)
        if self.query_absorption is not None:
            self.query_absorption.functional(session=session)
        if self.value_expansion is not None:
            self.value_expansion.functional(session=session)
        self.writer.functional(session=session)
        if self.indexer is not None:
            self.indexer.functional(session=session)
        if self._absorb_key_projection is not None:
            self._absorb_key_projection.functional(session=session)
        if self.attention is not None:
            self.attention.functional(session=session)
        if self.swa_slot_builder is not None:
            self.swa_slot_builder.functional()
        self.scratch = None
        self.metadata = None
        self._functional = True
        return self

    def absorb(self, source: torch.Tensor, metadata: IndexMetadata) -> None:
        """Write latent KV records (with MRoPE) and optional unpooled index keys without attention."""
        rows = int(source.shape[0])
        pos_ids = self._position_ids(metadata)
        slots = metadata.swa_token_slots if self.dual_bank else metadata.token_slots

        if self._functional:
            projected = self.projections["qkv_a_proj"](source)
            latent = torch.empty((rows, KV_LORA_RANK), dtype=torch.bfloat16, device=source.device)
            rms_norm(
                projected[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK],
                self.kv_a_layernorm_weight,
                latent,
                self.kv_a_eps,
                round_before_weight=True,
            )
            k_pe = torch.zeros((rows, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=source.device)
            run_mrope(
                self.mrope_plan,
                projected[:, Q_LORA_RANK + KV_LORA_RANK : QKV_A_WIDTH],
                None,
                pos_ids,
                self.inv_freq,
                q_out=k_pe,
            )
            self.writer(latent, k_pe, slots)
            if self.indexer is not None:
                self.indexer.write_keys(
                    source,
                    metadata,
                    precomputed_key=(projected[:, QKV_A_WIDTH:] if self._qkv_a_includes_wk else None),
                )
            elif self._absorb_key_plan is not None:
                k_proj = (
                    projected[:, QKV_A_WIDTH:]
                    if self._qkv_a_includes_wk
                    else self._absorb_key_projection(source)
                )
                glm_unpooled.write_unpooled_keys(
                    k_proj,
                    self._absorb_k_norm_weight,
                    self._absorb_k_norm_bias,
                    self._absorb_index_cache,
                    metadata.token_slots,
                    position_ids=pos_ids,
                    inv_freq=self.inv_freq,
                    eps=self._absorb_k_norm_eps,
                    plan=self._absorb_key_plan,
                )
            return

        s = self.scratch
        if s is None:
            raise RuntimeError("bound PreparedGlm54MLA requires active MLAScratch")
        projected = self.projections["qkv_a_proj"](source)
        if projected[:, :QKV_A_WIDTH] is not s.projected_input:
            s.projected_input.copy_(projected[:, :QKV_A_WIDTH])
        rms_norm(
            s.latent_input,
            self.kv_a_layernorm_weight,
            s.latent,
            self.kv_a_eps,
            round_before_weight=True,
        )
        s.k_pe.zero_()
        run_mrope(
            self.mrope_plan,
            s.k_pe_input,
            None,
            pos_ids,
            self.inv_freq,
            q_out=s.k_pe,
        )
        self.writer(s.latent, s.k_pe, slots)
        if self.indexer is not None:
            self.indexer.write_keys(
                source,
                metadata,
                precomputed_key=(projected[:, QKV_A_WIDTH:] if self._qkv_a_includes_wk else None),
            )
        elif self._absorb_key_plan is not None:
            k_proj = (
                projected[:, QKV_A_WIDTH:]
                if self._qkv_a_includes_wk
                else self._absorb_key_projection(source)
            )
            glm_unpooled.write_unpooled_keys(
                k_proj,
                self._absorb_k_norm_weight,
                self._absorb_k_norm_bias,
                self._absorb_index_cache,
                metadata.token_slots,
                position_ids=pos_ids,
                inv_freq=self.inv_freq,
                eps=self._absorb_k_norm_eps,
                plan=self._absorb_key_plan,
            )

    def __call__(
        self,
        source: torch.Tensor,
        metadata: IndexMetadata,
        *,
        prev_topk_indices: torch.Tensor | None = None,
        prev_selected_lengths: torch.Tensor | None = None,
        swa_selected_indices: torch.Tensor | None = None,
        swa_selected_lengths: torch.Tensor | None = None,
        reuse_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_cache: torch.Tensor | None = None,
        extra_slots: torch.Tensor | None = None,
        linear_latent_cache: torch.Tensor | None = None,
        linear_index_cache: torch.Tensor | None = None,
        dcp_visible: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward(
            source,
            metadata,
            prev_topk_indices=prev_topk_indices,
            prev_selected_lengths=prev_selected_lengths,
            swa_selected_indices=swa_selected_indices,
            swa_selected_lengths=swa_selected_lengths,
            reuse_topk=reuse_topk,
            extra_cache=extra_cache,
            extra_slots=extra_slots,
            linear_latent_cache=linear_latent_cache,
            linear_index_cache=linear_index_cache,
            dcp_visible=dcp_visible,
        )

    def forward(
        self,
        source: torch.Tensor,
        metadata: IndexMetadata,
        *,
        prev_topk_indices: torch.Tensor | None = None,
        prev_selected_lengths: torch.Tensor | None = None,
        swa_selected_indices: torch.Tensor | None = None,
        swa_selected_lengths: torch.Tensor | None = None,
        reuse_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_cache: torch.Tensor | None = None,
        extra_slots: torch.Tensor | None = None,
        linear_latent_cache: torch.Tensor | None = None,
        linear_index_cache: torch.Tensor | None = None,
        dcp_visible: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.cache_only:
            raise RuntimeError("cache_only PreparedGlm54MLA only supports absorb()")
        if not self.dual_bank and (extra_cache is not None or extra_slots is not None):
            raise ValueError("extra_cache and extra_slots require dual-bank GLM-5.4 MLA")
        if (swa_selected_indices is None) != (swa_selected_lengths is None):
            raise ValueError("swa_selected_indices and swa_selected_lengths must both be provided or both be None")
        if reuse_topk is not None:
            if prev_topk_indices is not None or prev_selected_lengths is not None:
                raise ValueError("pass either reuse_topk or prev_topk_indices/prev_selected_lengths, not both")
            prev_topk_indices, prev_selected_lengths = reuse_topk
        if (prev_topk_indices is None) != (prev_selected_lengths is None):
            raise ValueError("prev_topk_indices and prev_selected_lengths must both be provided or both be None")

        rows = int(source.shape[0])
        device = source.device
        pos_ids = self._position_ids(metadata)

        if self._functional:
            projected = self.projections["qkv_a_proj"](source)
            query_residual = torch.empty((rows, Q_LORA_RANK), dtype=torch.bfloat16, device=device)
            latent = torch.empty((rows, KV_LORA_RANK), dtype=torch.bfloat16, device=device)
            _glm54_dual_rms_norm_op(
                projected,
                self.q_a_layernorm_weight,
                self.kv_a_layernorm_weight,
                query_residual,
                latent,
                self.q_a_eps,
                self.kv_a_eps,
            )
            query = self.projections["q_b_proj"](query_residual).view(rows, self.heads, QK_HEAD_DIM)
            # Contiguous [heads, rows, 192] avoids cuBLAS 13.2 strided-BMM segment-end overread on SM120.
            q_absorbed_nope = self.query_absorption(
                query[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1).contiguous()
            ).transpose(0, 1)
            # Single fused Triton launch copies nope[512] + rotates q_rope[64] & k_pe[64]
            # and zeros inactive rows (pos < 0), eliminating zeros() + run_mrope + torch.cat.
            absorbed_query = torch.empty((rows, self.heads, ABSORBED_HEAD_DIM), dtype=torch.bfloat16, device=device)
            k_pe = torch.empty((rows, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device)
            _glm54_mrope_assemble_op(
                q_absorbed_nope,
                query[:, :, QK_NOPE_HEAD_DIM:],
                projected[:, Q_LORA_RANK + KV_LORA_RANK : QKV_A_WIDTH],
                pos_ids,
                self.inv_freq,
                absorbed_query,
                k_pe,
                self.position_axes,
                self._mrope_axes_mask & 0xFFFFFFFF,
                (self._mrope_axes_mask >> 32) & 0xFFFFFFFF,
            )

            resolved_extra_cache = self.extra_cache if extra_cache is None else extra_cache
            if self.dcp is not None and self.mode == "decode":
                from hyperflare_recipes.components.collectives import order_barrier

                # Pure DCP=9 Decode:
                #   1. Launch 64-head Query AllGather on the auxiliary stream right after
                #      mrope assembly so it overlaps KV writes (and indexer compute on
                #      full-indexer layers).
                #   2. Fuse SparseMLA and DcpAllToAll LSE reduce-scatter without intermediate copies.
                #   3. Run register-preloaded W_v BMM with inline TMA o_proj L2 prefetch.
                visible = (
                    dcp_visible
                    if dcp_visible is not None
                    else compute_dcp_local_visible(
                        metadata.positions,
                        dcp_rank=self.dcp.rank_tensor,
                        dcp_size=self.dcp_size,
                    )
                )
                q_ag_pf = None
                pending_q = None
                if self._overlap_qag:
                    pending_q = self.dcp.head_exchange.start_q_ag(
                        absorbed_query,
                        stream_handle=self._aux_stream_handle,
                        prefetch_weight=q_ag_pf,
                    )
                    order_barrier(latent, [pending_q[2]])

                if self.dual_bank:
                    slots = metadata.swa_token_slots if extra_slots is None else extra_slots
                    self.writer(latent, k_pe, slots, cache=resolved_extra_cache)
                else:
                    self.writer(latent, k_pe, metadata.token_slots)

                if self.dual_bank:
                    if prev_topk_indices is None or prev_selected_lengths is None:
                        raise ValueError("dual-bank GLM-5.4 MLA requires cycle-0 top-k")
                    topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                    if swa_selected_indices is None or swa_selected_lengths is None:
                        raise ValueError("DCP=9 dual-bank decode requires pre-filtered SWA indices")
                    swa_indices, swa_lengths = swa_selected_indices, swa_selected_lengths
                    # Include resolved_extra_cache so FX schedules writer BEFORE finish_q_ag join!
                    join_deps = (
                        (latent, k_pe, resolved_extra_cache)
                        if resolved_extra_cache is not None
                        else (latent, k_pe)
                    )
                    gathered_q = (
                        Dcp9HeadExchange.finish_q_ag(pending_q, join_deps)
                        if pending_q is not None
                        else self.dcp.head_exchange.q_ag(absorbed_query, prefetch_weight=q_ag_pf)
                    )
                elif self.indexer is not None and reuse_topk is None:
                    pre_k = projected[:, QKV_A_WIDTH:] if self._qkv_a_includes_wk else None
                    if pending_q is not None:
                        order_barrier(query_residual, [pending_q[2]])
                        local_ids, local_scores = self.indexer.score_local_dcp(
                            source,
                            query_residual,
                            metadata,
                            precomputed_key=pre_k,
                            dcp_visible=visible,
                        )
                        topk_indices, selected_lengths = self.indexer.merge_dcp(
                            local_ids, local_scores, metadata
                        )
                        gathered_q = Dcp9HeadExchange.finish_q_ag(
                            pending_q, (topk_indices, selected_lengths, self.cache)
                        )
                    else:
                        gathered_q = self.dcp.head_exchange.q_ag(absorbed_query, prefetch_weight=q_ag_pf)
                        local_ids, local_scores = self.indexer.score_local_dcp(
                            source,
                            query_residual,
                            metadata,
                            precomputed_key=pre_k,
                            dcp_visible=visible,
                        )
                        topk_indices, selected_lengths = self.indexer.merge_dcp(
                            local_ids, local_scores, metadata, dependencies=(gathered_q,)
                        )
                    swa_indices = swa_lengths = None
                else:
                    if prev_topk_indices is None or prev_selected_lengths is None:
                        raise ValueError("shared-indexer GLM-5.4 MLA requires cycle-0 top-k")
                    topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                    gathered_q = (
                        Dcp9HeadExchange.finish_q_ag(pending_q, (latent, k_pe, self.cache))
                        if pending_q is not None
                        else self.dcp.head_exchange.q_ag(absorbed_query, prefetch_weight=q_ag_pf)
                    )
                    swa_indices = swa_lengths = None

                assert self.attention is not None and self.value_expansion is not None
                if self.dual_bank:
                    attended = self.dcp.head_exchange.attend_and_lse_reduce_scatter(
                        self.attention,
                        gathered_q,
                        topk_indices,
                        visible,
                        selected_lengths,
                        cache=self.cache,
                        extra_cache=resolved_extra_cache,
                        extra_selected=swa_indices,
                        extra_selected_lengths=swa_lengths,
                        natural_log=False,
                    )
                else:
                    attended = self.dcp.head_exchange.attend_and_lse_reduce_scatter(
                        self.attention,
                        gathered_q,
                        topk_indices,
                        visible,
                        selected_lengths,
                        cache=self.cache,
                        natural_log=False,
                    )
                if self.pdl_kv_b_v is not None:
                    expanded = self.pdl_kv_b_v(
                        attended,
                        self.expand_weights,
                        prefetch_weight=self._o_proj_prefetch_u8,
                        prefetch_extra=self._extra_prefetch_u8,
                    )
                else:
                    expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1)
                output = self.projections["o_proj"](expanded.reshape(rows, self.heads * V_HEAD_DIM))
                return output, topk_indices, selected_lengths

            if self.dual_bank:
                slots = metadata.swa_token_slots if extra_slots is None else extra_slots
                self.writer(latent, k_pe, slots, cache=resolved_extra_cache)
            else:
                self.writer(latent, k_pe, metadata.token_slots)
                if self.dcp is not None and self.mode == "prefill":
                    if linear_latent_cache is None:
                        raise RuntimeError("DCP prefill MLA requires linear_latent_cache slab")
                    self.writer(latent, k_pe, metadata.positions, cache=linear_latent_cache)

            if self.dual_bank:
                if prev_topk_indices is None or prev_selected_lengths is None:
                    raise ValueError("dual-bank GLM-5.4 MLA requires cycle-0 (prev_topk_indices, prev_selected_lengths)")
                topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                if swa_selected_indices is None:
                    assert self.swa_slot_builder is not None
                    swa_indices, swa_lengths = self.swa_slot_builder(
                        metadata.positions,
                        metadata.requests,
                        metadata.swa_block_table,
                    )
                else:
                    swa_indices, swa_lengths = swa_selected_indices, swa_selected_lengths
            elif self.indexer is not None and reuse_topk is None:
                topk_indices, selected_lengths = self.indexer(
                    source,
                    query_residual,
                    metadata,
                    precomputed_key=(projected[:, QKV_A_WIDTH:] if self._qkv_a_includes_wk else None),
                    linear_index_cache=linear_index_cache,
                )
                swa_indices = swa_lengths = None
            else:
                if prev_topk_indices is None or prev_selected_lengths is None:
                    raise ValueError(
                        "shared-indexer GLM-5.4 MLA requires (prev_topk_indices, prev_selected_lengths)"
                    )
                topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                swa_indices = swa_lengths = None

            visible = (metadata.positions + 1).clamp_min(0).to(torch.int32)
            resolved_main_cache = (
                linear_latent_cache
                if (self.dcp is not None and self.mode == "prefill")
                else self.cache
            )
            assert self.attention is not None and self.value_expansion is not None
            if self.attention.output is None and not self.attention.return_lse:
                if self.dual_bank:
                    expanded = self.attention.attend_and_expand(
                        absorbed_query,
                        topk_indices,
                        visible,
                        selected_lengths,
                        self.value_expansion.weight,
                        cache=resolved_main_cache,
                        extra_cache=resolved_extra_cache,
                        extra_selected=swa_indices,
                        extra_selected_lengths=swa_lengths,
                    )
                else:
                    expanded = self.attention.attend_and_expand(
                        absorbed_query,
                        topk_indices,
                        visible,
                        selected_lengths,
                        self.value_expansion.weight,
                        cache=resolved_main_cache,
                    )
            else:
                if self.dual_bank:
                    attended = self.attention(
                        absorbed_query,
                        topk_indices,
                        visible,
                        selected_lengths,
                        cache=resolved_main_cache,
                        extra_cache=resolved_extra_cache,
                        extra_selected=swa_indices,
                        extra_selected_lengths=swa_lengths,
                    )
                else:
                    attended = self.attention(
                        absorbed_query,
                        topk_indices,
                        visible,
                        selected_lengths,
                        cache=resolved_main_cache,
                    )
                expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1)

            output = self.projections["o_proj"](expanded.reshape(rows, self.heads * V_HEAD_DIM))
            return output, topk_indices, selected_lengths

        # Bound (non-functional) execution writes into caller-owned MLAScratch.
        if self.dcp is not None:
            raise RuntimeError("DCP-enabled PreparedGlm54MLA requires functional(session=...) before execution")
        if extra_cache is not None:
            raise ValueError("bound PreparedGlm54MLA does not support per-call extra_cache override; call functional()")
        s = self.scratch
        if s is None:
            raise RuntimeError("bound PreparedGlm54MLA requires active MLAScratch")
        projected = self.projections["qkv_a_proj"](source)
        if projected[:, :QKV_A_WIDTH] is not s.projected_input:
            s.projected_input.copy_(projected[:, :QKV_A_WIDTH])
        _glm54_dual_rms_norm_op(
            s.projected_input,
            self.q_a_layernorm_weight,
            self.kv_a_layernorm_weight,
            s.query_residual,
            s.latent,
            self.q_a_eps,
            self.kv_a_eps,
        )
        q_flat = self.projections["q_b_proj"](s.query_residual)
        if q_flat.data_ptr() != s.query.data_ptr():
            s.query.view(rows, -1).copy_(q_flat)
        q_abs_nope = self.query_absorption(
            s.query[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1).contiguous()
        ).transpose(0, 1)
        _glm54_mrope_assemble_op(
            q_abs_nope,
            s.query[:, :, QK_NOPE_HEAD_DIM:],
            s.k_pe_input,
            pos_ids,
            self.inv_freq,
            s.absorbed_query,
            s.k_pe,
            self.position_axes,
            self._mrope_axes_mask & 0xFFFFFFFF,
            (self._mrope_axes_mask >> 32) & 0xFFFFFFFF,
        )

        if self.dual_bank:
            slots = metadata.swa_token_slots if extra_slots is None else extra_slots
        else:
            slots = metadata.token_slots
        self.writer(s.latent, s.k_pe, slots)

        if self.dual_bank:
            if prev_topk_indices is None or prev_selected_lengths is None:
                raise ValueError("dual-bank GLM-5.4 MLA requires cycle-0 (prev_topk_indices, prev_selected_lengths)")
            if prev_topk_indices is not s.selected_indices:
                s.selected_indices.copy_(prev_topk_indices)
            if prev_selected_lengths is not s.selected_lengths:
                s.selected_lengths.copy_(prev_selected_lengths)
            topk_indices, selected_lengths = s.selected_indices, s.selected_lengths
            if swa_selected_indices is None:
                assert self.swa_slot_builder is not None
                self.swa_slot_builder(
                    metadata.positions,
                    metadata.requests,
                    metadata.swa_block_table,
                    extra_selected_indices=s.swa_selected_indices,
                    extra_selected_lengths=s.swa_selected_lengths,
                )
            else:
                assert s.swa_selected_indices is not None and s.swa_selected_lengths is not None
                if swa_selected_indices is not s.swa_selected_indices:
                    s.swa_selected_indices.copy_(swa_selected_indices)
                if swa_selected_lengths is not s.swa_selected_lengths:
                    s.swa_selected_lengths.copy_(swa_selected_lengths)
        elif self.indexer is not None and reuse_topk is None:
            topk_indices, selected_lengths = self.indexer(
                source,
                s.query_residual,
                metadata,
                s.index,
                precomputed_key=(projected[:, QKV_A_WIDTH:] if self._qkv_a_includes_wk else None),
            )
            if topk_indices is not s.selected_indices:
                s.selected_indices.copy_(topk_indices)
            if selected_lengths is not s.selected_lengths:
                s.selected_lengths.copy_(selected_lengths)
        else:
            if prev_topk_indices is None or prev_selected_lengths is None:
                raise ValueError("shared-indexer GLM-5.4 MLA requires (prev_topk_indices, prev_selected_lengths)")
            if prev_topk_indices is not s.selected_indices:
                s.selected_indices.copy_(prev_topk_indices)
            if prev_selected_lengths is not s.selected_lengths:
                s.selected_lengths.copy_(prev_selected_lengths)
            topk_indices, selected_lengths = s.selected_indices, s.selected_lengths

        s.visible.copy_((metadata.positions + 1).clamp_min(0).to(torch.int32))
        assert self.attention is not None and self.value_expansion is not None
        attended = self.attention()
        expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1)
        if expanded is not s.expanded:
            s.expanded.copy_(expanded)
        output = self.projections["o_proj"](s.expanded.view(rows, self.heads * V_HEAD_DIM))
        return output, topk_indices, selected_lengths


__all__ = [
    "ABSORBED_HEAD_DIM",
    "HIDDEN_SIZE",
    "KV_LORA_RANK",
    "NUM_HEADS",
    "QK_HEAD_DIM",
    "QK_NOPE_HEAD_DIM",
    "QK_ROPE_HEAD_DIM",
    "QKV_A_WIDTH",
    "Q_LORA_RANK",
    "SUPPORTED_LOCAL_HEADS",
    "V_HEAD_DIM",
    "MLAScratch",
    "PreparedGlm54MLA",
]
