# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 LocalSpark operators for Mistral 5 multi-token prediction (MTP).

Implements two opt-in mechanisms for the 1-layer Mistral 5 MTP drafter:

1. Read-only global cross-attention bridge (``GlobalKVTapWeights`` and
   ``PreparedMistral5GlobalKVTap``): a 16-head, rank-256 bottleneck
   cross-attention module inserted immediately after ``mtp_linear`` and its
   tensor-parallel all-reduce, before ``attention_norm`` and
   ``shortcut_moe_pre_norm``. It reads Block 22 (``layers.39``) paged FP8
   block-128 key/value rows at Block 36 (``layers.64``) top-2048 sparse DSA
   positions with a learned per-head virtual attention sink and no positional
   embeddings (NoPE). Weights are replicated across tensor-parallel ranks with
   zero additional KV cache pages, zero extra DSA indexing, and zero extra
   all-reduce traffic.
2. Fixed-window sliding BF16 MTP ring buffer (``LocalMTPPool`` and Triton
   kernels): replaces paged full-context BF16 MTP KV caches and the draft DSA
   lightning indexer with a per-request contiguous ``[W, 256]`` BF16 ring buffer
   stored inside each continuation row, paired with a rollback-safe
   ``[B, MAX_LOCAL_DRAFT_DEPTH, 256]`` draft scratch buffer. Continuation
   snapshots preserve the ring buffer atomically while reducing logical page
   footprint from 411,904 to 337,920 bytes per 64-token page.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl
from b12x.preparation import PreparationSession, get_active_sm_count

from hyperflare_recipes.components._cuda_device import cuda_device_context
from hyperflare_recipes.components.linear import UnquantizedProjection
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.triton import launch_triton, prepare_triton

from .config import Mistral5Config
from .pool import PAGE_TOKENS, SparseMQACacheView

DONOR_KV_BLOCK_IDX = 22
DONOR_INDEXER_BLOCK_IDX = 36
DONOR_TOPK = 2048
LOCALSPARK_NUM_HEADS = 16
LOCALSPARK_HEAD_DIM = 256
LOCALSPARK_RANK = 256
MAX_LOCAL_DRAFT_DEPTH = 8


def validate_donor_blocks(config: Mistral5Config) -> None:
    """Verify backbone sparse-MQA donor block topology required by GlobalKVTap."""
    if len(config.blocks) <= max(DONOR_KV_BLOCK_IDX, DONOR_INDEXER_BLOCK_IDX):
        raise ValueError(
            f"GlobalKVTap requires at least {max(DONOR_KV_BLOCK_IDX, DONOR_INDEXER_BLOCK_IDX) + 1} "
            f"fused blocks, got {len(config.blocks)}"
        )
    kv_block = config.blocks[DONOR_KV_BLOCK_IDX]
    if not kv_block.is_sparse_mqa:
        raise ValueError(
            f"GlobalKVTap donor KV block {DONOR_KV_BLOCK_IDX} must be 'sparse_mqa', "
            f"got {kv_block.mixer_type!r}"
        )
    if not config.dsa.fp8_kv_cache:
        raise ValueError("GlobalKVTap requires FP8 block-128 donor KV cache (dsa.fp8_kv_cache=True)")
    if config.n_kv_heads != 1:
        raise ValueError(f"GlobalKVTap requires single-KV-head donor MQA (n_kv_heads=1), got {config.n_kv_heads}")
    if config.head_dim != LOCALSPARK_HEAD_DIM:
        raise ValueError(
            f"GlobalKVTap requires head_dim={LOCALSPARK_HEAD_DIM}, got {config.head_dim}"
        )
    idx_block = config.blocks[DONOR_INDEXER_BLOCK_IDX]
    if not idx_block.is_sparse_mqa or not idx_block.has_indexer:
        raise ValueError(
            f"GlobalKVTap donor indexer block {DONOR_INDEXER_BLOCK_IDX} must be a 'sparse_mqa' "
            f"block with has_indexer=True, got mixer_type={idx_block.mixer_type!r}, "
            f"has_indexer={idx_block.has_indexer}"
        )
    # DecoderScratch.allocate(..., dedicated_selected_positions=True) keeps
    # selected_positions outside overlay_slab so trailing GDP / dense-FFN blocks
    # after DONOR_INDEXER_BLOCK_IDX cannot overwrite its top-K indices.
    sparse_indices = [block.block_idx for block in config.blocks if block.is_sparse_mqa]
    if not sparse_indices or sparse_indices[-1] != DONOR_INDEXER_BLOCK_IDX:
        raise ValueError(
            f"GlobalKVTap expects block {DONOR_INDEXER_BLOCK_IDX} to be the final sparse_mqa block "
            f"so shared decoder selected_positions holds its indices at readout, "
            f"got final sparse_mqa block {sparse_indices[-1] if sparse_indices else None}"
        )
    if config.dsa.topk != DONOR_TOPK:
        raise ValueError(
            f"GlobalKVTap requires dsa.topk={DONOR_TOPK}, got {config.dsa.topk}"
        )
    if config.mtp is None or not config.mtp.shortcut_moe:
        raise ValueError("GlobalKVTap requires a Mistral 5 config with shortcut_moe=True MTP")


@weight_container((
    "in_norm",
    "q_down",
    "q_norm",
    "q_up",
    "attn_sink",
    "o_down",
    "o_up",
))
@dataclass(frozen=True)
class GlobalKVTapWeights:
    """Replicated 7-tensor LocalSpark GlobalKVTap weights for Mistral 5 MTP."""

    in_norm: torch.Tensor    # [dim] float32
    q_down: torch.Tensor     # [256, dim] bfloat16
    q_norm: torch.Tensor     # [256] float32
    q_up: torch.Tensor       # [4096, 256] bfloat16
    attn_sink: torch.Tensor  # [16] float32
    o_down: torch.Tensor     # [256, 4096] bfloat16
    o_up: torch.Tensor       # [dim, 256] bfloat16


@dataclass(frozen=True)
class LocalMTPPool:
    """Fixed-window per-request BF16 local KV ring buffer backed by continuation storage."""

    local_k: torch.Tensor  # [state_rows, window_size, head_dim] bfloat16
    local_v: torch.Tensor  # [state_rows, window_size, head_dim] bfloat16
    window_size: int

    def __post_init__(self) -> None:
        if type(self.window_size) is not int or self.window_size < 1:
            raise ValueError(f"LocalMTPPool window_size must be a positive integer, got {self.window_size!r}")
        if self.local_k.ndim != 3 or self.local_v.ndim != 3:
            raise ValueError(
                f"LocalMTPPool requires 3D [state_rows, window_size, head_dim] tensors, "
                f"got {tuple(self.local_k.shape)} and {tuple(self.local_v.shape)}"
            )
        if self.local_k.shape != self.local_v.shape:
            raise ValueError(
                f"LocalMTPPool local_k shape {tuple(self.local_k.shape)} != "
                f"local_v shape {tuple(self.local_v.shape)}"
            )
        if self.local_k.dtype != torch.bfloat16 or self.local_v.dtype != torch.bfloat16:
            raise ValueError(
                f"LocalMTPPool requires bfloat16 K/V buffers, got {self.local_k.dtype} and {self.local_v.dtype}"
            )
        if self.local_k.device != self.local_v.device:
            raise ValueError(
                f"LocalMTPPool local_k and local_v must share one device, "
                f"got {self.local_k.device} and {self.local_v.device}"
            )
        if self.local_k.stride() != self.local_v.stride():
            raise ValueError(
                f"LocalMTPPool requires matching K/V strides, "
                f"got {self.local_k.stride()} and {self.local_v.stride()}"
            )
        if self.local_k.stride(2) != 1:
            raise ValueError(
                f"LocalMTPPool requires unit head-dimension stride, got stride {self.local_k.stride()}"
            )
        if self.local_k.stride(0) % 16 != 0 or self.local_k.stride(1) % 16 != 0:
            raise ValueError(
                f"LocalMTPPool requires 16-element-aligned row and slot strides, "
                f"got stride {self.local_k.stride()}"
            )
        if not torch.compiler.is_compiling() and get_proxy_mode() is None:
            for name, tensor in (("local_k", self.local_k), ("local_v", self.local_v)):
                if (
                    not tensor.is_meta
                    and not is_fake(tensor)
                    and tensor.numel() > 0
                    and tensor.data_ptr() % 16 != 0
                ):
                    raise ValueError(
                        f"LocalMTPPool {name} requires 16-byte-aligned storage, "
                        f"got data_ptr={tensor.data_ptr()}"
                    )
        if int(self.local_k.shape[0]) < 1:
            raise ValueError("LocalMTPPool requires at least one state row")
        if int(self.local_k.shape[1]) != self.window_size:
            raise ValueError(
                f"LocalMTPPool tensor window dimension {int(self.local_k.shape[1])} != "
                f"window_size {self.window_size}"
            )
        if int(self.local_k.shape[2]) != LOCALSPARK_HEAD_DIM:
            raise ValueError(
                f"LocalMTPPool requires head_dim={LOCALSPARK_HEAD_DIM}, got {int(self.local_k.shape[2])}"
            )

    @property
    def device(self) -> torch.device:
        return self.local_k.device

    @property
    def head_dim(self) -> int:
        return int(self.local_k.shape[2])

    @property
    def num_slots(self) -> int:
        return int(self.local_k.shape[0])

    def zero_(self) -> None:
        self.local_k.zero_()
        self.local_v.zero_()


# ---------------------------------------------------------------------------
# Donor selected-position handoff and round-once physical slot resolution
# ---------------------------------------------------------------------------


@triton.jit
def _save_donor_selected_positions_kernel(
    src_sel_ptr,
    src_row_indices_ptr,
    dst_pool_ptr,
    dst_state_rows_ptr,
    active_ptr,
    src_row_stride,
    dst_row_stride,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Persist Block 36 top-K logical positions into per-request continuation storage."""
    req = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    is_active = tl.load(active_ptr + req)
    if is_active == 0:
        return
    dst_row = tl.load(dst_state_rows_ptr + req).to(tl.int64)
    if dst_row <= 0:
        return
    src_row = tl.load(src_row_indices_ptr + req).to(tl.int64)
    if src_row < 0:
        return
    cols = tile * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = cols < TOPK
    val = tl.load(src_sel_ptr + src_row * src_row_stride + cols, mask=mask, other=-1)
    tl.store(dst_pool_ptr + dst_row * dst_row_stride + cols, val, mask=mask)


@triton.jit
def _gather_donor_selected_positions_kernel(
    pool_ptr,
    state_rows_ptr,
    dst_ptr,
    pool_row_stride,
    dst_row_stride,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Gather persisted Block 36 top-K logical positions for a speculative decode batch."""
    req = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    state_row = tl.load(state_rows_ptr + req).to(tl.int64)
    cols = tile * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = cols < TOPK
    valid_row = state_row > 0
    val = tl.load(
        pool_ptr + tl.where(valid_row, state_row, 0) * pool_row_stride + cols,
        mask=mask & valid_row,
        other=-1,
    )
    tl.store(dst_ptr + req * dst_row_stride + cols, tl.where(valid_row, val, -1), mask=mask)


@triton.jit(do_not_specialize=["sel_row_stride", "pt_row_stride", "num_pages"])
def _map_donor_phys_slots_kernel(
    donor_sel_ptr,
    page_table_ptr,
    committed_lens_ptr,
    out_phys_slots_ptr,
    out_k_limit_ptr,
    sel_row_stride,
    pt_row_stride,
    num_pages,
    MAX_PAGES: tl.constexpr,
    K_SEL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Resolve Block 36 logical indices to Block 22 physical slots once per verify round.

    Also writes ``out_k_limit[b] = max_valid_index + 1`` (0 when no valid slots
    exist) so the split-K cross-attention kernel skips empty tail splits at short
    contexts.
    """
    b = tl.program_id(0).to(tl.int64)
    committed = tl.maximum(tl.load(committed_lens_ptr + b).to(tl.int64), 0)
    num_pages_i64 = num_pages.to(tl.int64)
    max_valid_plus1 = tl.zeros((), dtype=tl.int32)

    for k0 in tl.static_range(0, K_SEL, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        km = k < K_SEL
        pos = tl.load(donor_sel_ptr + b * sel_row_stride + k, mask=km, other=-1).to(tl.int64)
        valid_pos = km & (pos >= 0) & (pos < committed)
        logical_page = pos // PAGE_SIZE
        page_off = pos - logical_page * PAGE_SIZE
        valid_lp = valid_pos & (logical_page >= 0) & (logical_page < MAX_PAGES)
        safe_lp = tl.where(valid_lp, logical_page, 0)
        phys_page = tl.load(page_table_ptr + b * pt_row_stride + safe_lp, mask=valid_lp, other=-1).to(tl.int64)
        valid = valid_lp & (phys_page >= 0) & (phys_page < num_pages_i64)
        phys_slot = tl.where(valid, phys_page * PAGE_SIZE + page_off, -1).to(tl.int32)
        tl.store(out_phys_slots_ptr + b * K_SEL + k, phys_slot, mask=km)
        tile_max = tl.max(tl.where(valid, (k + 1).to(tl.int32), 0), axis=0)
        max_valid_plus1 = tl.maximum(max_valid_plus1, tile_max)

    tl.store(out_k_limit_ptr + b, max_valid_plus1)


# ---------------------------------------------------------------------------
# Fused GlobalKVTap SM120 Triton kernels (NoPE, H=16, D=256, r=256, FP8-b128)
# ---------------------------------------------------------------------------


@triton.jit
def _rms_norm_f32w_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    x_stride,
    out_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """FP32-variance RMSNorm with FP32 weight vector downcasting to BF16."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / float(DIM) + EPS)
    tl.store(out_ptr + row * out_stride + cols, (x * inv * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _gkv_q_norm_up_kernel(
    q_low_raw_ptr,
    q_norm_w_ptr,
    w_up_ptr,
    out_q_ptr,
    M: tl.constexpr,
    Q_RANK: tl.constexpr,
    OUT_DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused ``rms_norm(q_low_raw, q_norm_w) @ w_up.T`` without an intermediate HBM write."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < M
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < OUT_DIM

    k_off = tl.arange(0, Q_RANK)
    x = tl.load(
        q_low_raw_ptr + m_off[:, None] * Q_RANK + k_off[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    w_norm = tl.load(q_norm_w_ptr + k_off).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) / float(Q_RANK) + EPS)
    x_norm = (x * inv[:, None] * w_norm[None, :]).to(tl.bfloat16)

    w_up = tl.load(
        w_up_ptr + n_off[:, None] * Q_RANK + k_off[None, :],
        mask=n_mask[:, None],
        other=0.0,
    )
    acc = tl.dot(x_norm, tl.trans(w_up), out_dtype=tl.float32)
    tl.store(
        out_q_ptr + m_off[:, None] * OUT_DIM + n_off[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["total_slots"])
def _gkv_fp8_splitk_attn_kernel(
    q_ptr,              # [B, 16, 256] BF16
    k_cache_ptr,        # flat [total_slots, 256] FP8 E4M3FN
    v_cache_ptr,        # flat [total_slots, 256] FP8 E4M3FN
    k_scales_ptr,       # flat [total_slots, 2] FP32
    v_scales_ptr,       # flat [total_slots, 2] FP32
    phys_slots_ptr,     # [B, K_SEL] int32 (-1 invalid)
    k_limit_ptr,        # [B] int32 (max valid k + 1)
    positions_ptr,      # [B] int64 (<0 inactive)
    partial_o_ptr,      # [B, SPLITS, 16, 256] FP32
    partial_m_ptr,      # [B, SPLITS, 16] FP32
    partial_l_ptr,      # [B, SPLITS, 16] FP32
    total_slots,
    SOFTMAX_SCALE: tl.constexpr,
    K_SEL: tl.constexpr,
    SPLITS: tl.constexpr,
    CHUNK_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """SM120 Tensor-Core Split-K MQA FP8-Block128 cross-attention over Block 22 donor KV.

    Processes all 16 query heads in one CTA so each FP8 KV row is loaded once
    per split, splitting the 256-dim head into two 128-dim scale halves:
    ``q @ k^T = (q_lo @ k_lo^T) * ks0 + (q_hi @ k_hi^T) * ks1`` and
    ``p @ v = ((p * vs0) @ v_lo, (p * vs1) @ v_hi)``.
    """
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)

    h = tl.arange(0, 16)
    d = tl.arange(0, 128)
    neg_inf = tl.full([16], float("-inf"), dtype=tl.float32)
    zeros_16 = tl.zeros([16], dtype=tl.float32)

    out_ml_base = (b * SPLITS + s) * 16
    out_o_base = (b * SPLITS + s) * (16 * 256)

    pos_q = tl.load(positions_ptr + b)
    k_limit = tl.load(k_limit_ptr + b)
    split_start = (s * CHUNK_K).to(tl.int32)

    if (pos_q < 0) or (split_start >= k_limit):
        tl.store(partial_m_ptr + out_ml_base + h, neg_inf)
        tl.store(partial_l_ptr + out_ml_base + h, zeros_16)
        zeros_o = tl.zeros((16, 128), dtype=tl.float32)
        tl.store(
            partial_o_ptr + out_o_base + h[:, None] * 256 + d[None, :],
            zeros_o,
            eviction_policy="evict_first",
        )
        tl.store(
            partial_o_ptr + out_o_base + h[:, None] * 256 + (128 + d[None, :]),
            zeros_o,
            eviction_policy="evict_first",
        )
        return

    split_end = tl.minimum(split_start + CHUNK_K, k_limit)
    total_slots_i64 = total_slots.to(tl.int64)

    # Load all 16 query heads [16, 256] once into registers (split into [16, 128] lo/hi halves).
    q_base = q_ptr + b * (16 * 256)
    q_lo = tl.load(q_base + h[:, None] * 256 + d[None, :]).to(tl.bfloat16)
    q_hi = tl.load(q_base + h[:, None] * 256 + (128 + d[None, :])).to(tl.bfloat16)

    m_i = tl.full([16], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc_lo = tl.zeros((16, 128), dtype=tl.float32)
    acc_hi = tl.zeros((16, 128), dtype=tl.float32)

    k_rel = tl.arange(0, BLOCK_K)
    for k0 in range(split_start, split_end, BLOCK_K):
        k_idx = k0 + k_rel
        in_range = k_idx < split_end
        slot = tl.load(phys_slots_ptr + b * K_SEL + k_idx, mask=in_range, other=-1).to(tl.int64)
        valid = in_range & (slot >= 0) & (slot < total_slots_i64)
        safe_slot = tl.where(valid, slot, 0)

        k_lo = tl.load(
            k_cache_ptr + safe_slot[:, None] * 256 + d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        k_hi = tl.load(
            k_cache_ptr + safe_slot[:, None] * 256 + (128 + d[None, :]),
            mask=valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        ks0 = tl.load(k_scales_ptr + safe_slot * 2 + 0, mask=valid, other=0.0)
        ks1 = tl.load(k_scales_ptr + safe_slot * 2 + 1, mask=valid, other=0.0)

        s_lo = tl.dot(q_lo, tl.trans(k_lo), out_dtype=tl.float32)
        s_hi = tl.dot(q_hi, tl.trans(k_hi), out_dtype=tl.float32)
        scores = (s_lo * ks0[None, :] + s_hi * ks1[None, :]) * SOFTMAX_SCALE
        scores = tl.where(valid[None, :], scores, float("-inf"))

        m_tile = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_tile)
        has_valid = m_new > float("-inf")
        alpha = tl.where(has_valid & (m_i > float("-inf")), tl.exp(m_i - m_new), 0.0)
        p = tl.where(valid[None, :] & has_valid[:, None], tl.exp(scores - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        v_lo = tl.load(
            v_cache_ptr + safe_slot[:, None] * 256 + d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        v_hi = tl.load(
            v_cache_ptr + safe_slot[:, None] * 256 + (128 + d[None, :]),
            mask=valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        vs0 = tl.load(v_scales_ptr + safe_slot * 2 + 0, mask=valid, other=0.0)
        vs1 = tl.load(v_scales_ptr + safe_slot * 2 + 1, mask=valid, other=0.0)

        p_lo = (p * vs0[None, :]).to(tl.bfloat16)
        p_hi = (p * vs1[None, :]).to(tl.bfloat16)
        acc_lo = acc_lo * alpha[:, None] + tl.dot(p_lo, v_lo, out_dtype=tl.float32)
        acc_hi = acc_hi * alpha[:, None] + tl.dot(p_hi, v_hi, out_dtype=tl.float32)

    tl.store(partial_m_ptr + out_ml_base + h, m_i)
    tl.store(partial_l_ptr + out_ml_base + h, l_i)
    tl.store(partial_o_ptr + out_o_base + h[:, None] * 256 + d[None, :], acc_lo)
    tl.store(partial_o_ptr + out_o_base + h[:, None] * 256 + (128 + d[None, :]), acc_hi)


@triton.jit
def _gkv_sink_reduce_kernel(
    partial_o_ptr,    # [B, SPLITS, 16, 256] FP32
    partial_m_ptr,    # [B, SPLITS, 16] FP32
    partial_l_ptr,    # [B, SPLITS, 16] FP32
    attn_sink_ptr,    # [16] FP32
    positions_ptr,    # [B] int64
    out_ptr,          # [B, 16, 256] BF16
    SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Reduce Split-K partials across splits and apply per-head learned virtual attention sink."""
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, HEAD_DIM)

    pos_q = tl.load(positions_ptr + b)
    if pos_q < 0:
        tl.store(out_ptr + (b * 16 + h) * HEAD_DIM + d, tl.zeros([HEAD_DIM], dtype=tl.bfloat16))
        return

    s_idx = tl.arange(0, SPLITS)
    ml_off = (b * SPLITS + s_idx) * 16 + h
    ms = tl.load(partial_m_ptr + ml_off)
    ls = tl.load(partial_l_ptr + ml_off)
    valid_s = ls > 0.0
    ms_safe = tl.where(valid_s, ms, float("-inf"))

    sink = tl.load(attn_sink_ptr + h).to(tl.float32)
    m_global = tl.maximum(tl.max(ms_safe, axis=0), sink)

    ws = tl.where(valid_s, tl.exp(ms_safe - m_global), 0.0)
    l_total = tl.sum(ls * ws, axis=0) + tl.exp(sink - m_global)
    inv_l = tl.where(l_total > 0.0, 1.0 / l_total, 0.0)

    o_base = (b * SPLITS + s_idx[:, None]) * (16 * HEAD_DIM) + h * HEAD_DIM + d[None, :]
    o_partials = tl.load(
        partial_o_ptr + o_base,
        mask=valid_s[:, None],
        other=0.0,
        eviction_policy="evict_first",
    )
    o_sum = tl.sum(o_partials * ws[:, None], axis=0)
    tl.store(out_ptr + (b * 16 + h) * HEAD_DIM + d, (o_sum * inv_l).to(tl.bfloat16))


@triton.jit
def _masked_add_dual_rms_norm_kernel(
    residual_ptr,
    delta_ptr,
    positions_ptr,
    attn_norm_w_ptr,
    shortcut_norm_w_ptr,
    normed_out_ptr,
    shortcut_out_ptr,
    res_stride,
    delta_stride,
    normed_stride,
    shortcut_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fuse ``residual += active * delta``, ``attention_norm``, and ``shortcut_moe_pre_norm`` in one pass.

    Eliminates two kernel launches and two global reads of ``residual`` on every
    speculative decode step.
    """
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM

    r = tl.load(residual_ptr + row * res_stride + cols, mask=mask, other=0.0).to(tl.float32)
    pos = tl.load(positions_ptr + row)
    if pos >= 0:
        d = tl.load(delta_ptr + row * delta_stride + cols, mask=mask, other=0.0).to(tl.float32)
        updated_bf16 = (r + d).to(tl.bfloat16)
    else:
        updated_bf16 = r.to(tl.bfloat16)

    tl.store(residual_ptr + row * res_stride + cols, updated_bf16, mask=mask)
    x = updated_bf16.to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / float(DIM) + EPS)

    wa = tl.load(attn_norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    ws = tl.load(shortcut_norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(normed_out_ptr + row * normed_stride + cols, (x * inv * wa).to(tl.bfloat16), mask=mask)
    tl.store(shortcut_out_ptr + row * shortcut_stride + cols, (x * inv * ws).to(tl.bfloat16), mask=mask)


# ---------------------------------------------------------------------------
# Fixed-window local BF16 ring-buffer MTP Triton kernels
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "src_tok_row_stride",
        "src_tok_col_stride",
        "src_hid_row_stride",
        "src_hid_col_stride",
    ]
)
def _pack_absorb_local_batch_kernel(
    src_tokens_ptr,
    src_hidden_ptr,
    start_positions_ptr,
    counts_ptr,
    state_rows_ptr,
    dst_tokens_ptr,
    dst_hidden_ptr,
    dst_state_rows_ptr,
    dst_positions_ptr,
    src_tok_row_stride,
    src_tok_col_stride,
    src_hid_row_stride,
    src_hid_col_stride,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Flatten batched accepted ``(token, target_hidden)`` pairs with ``(state_row, pos)`` for local ring absorption.

    Emits only the trailing ``min(cnt, WINDOW_SIZE)`` entries per sequence so
    every active row maps to a strictly unique ``pos % WINDOW_SIZE`` ring slot
    with zero concurrent write conflicts.
    """
    flat = tl.program_id(0).to(tl.int64)
    if flat >= MAX_TOKENS:
        return
    b = flat // WIDTH
    j = flat % WIDTH
    in_bounds = b < BATCH
    cnt = tl.load(counts_ptr + b, mask=in_bounds, other=0).to(tl.int64)
    start_pos = tl.load(start_positions_ptr + b, mask=in_bounds, other=-1).to(tl.int64)
    state_row = tl.load(state_rows_ptr + b, mask=in_bounds, other=0).to(tl.int64)
    min_j = tl.maximum(cnt - WINDOW_SIZE, 0)
    active = in_bounds & (j >= min_j) & (j < cnt) & (start_pos >= 0) & (state_row > 0)
    pos = start_pos + j

    tok = tl.load(src_tokens_ptr + b * src_tok_row_stride + j * src_tok_col_stride, mask=active, other=0).to(tl.int64)
    tl.store(dst_tokens_ptr + flat, tl.where(active, tok, 0))
    tl.store(dst_state_rows_ptr + flat, tl.where(active, state_row, 0))
    tl.store(dst_positions_ptr + flat, tl.where(active, pos, -1))

    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < DIM
    h = tl.load(
        src_hidden_ptr + b * src_hid_row_stride + j * src_hid_col_stride + cols,
        mask=active & d_mask,
        other=0.0,
    )
    tl.store(dst_hidden_ptr + flat * DIM + cols, tl.where(active, h, 0.0).to(tl.bfloat16), mask=d_mask)


# ``LocalMTPPool`` enforces 16-element-aligned ``lk_row_stride`` and
# ``lk_slot_stride`` plus 16-byte-aligned K/V base pointers, allowing Triton
# divisibility specialization to emit zero-SMEM coalesced vector stores instead
# of scalar ``st.global.b16`` through a 512 B SMEM bounce buffer.
@triton.jit
def _write_local_ring_kv_kernel(
    qkv_ptr,
    state_rows_ptr,
    positions_ptr,
    local_k_ptr,
    local_v_ptr,
    qkv_stride,
    lk_row_stride,
    lk_slot_stride,
    Q_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Write committed BF16 MTP K/V entries into per-request ``[WINDOW_SIZE, HEAD_DIM]`` ring buffers."""
    row = tl.program_id(0).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int64)
    state_row = tl.load(state_rows_ptr + row).to(tl.int64)
    if pos < 0 or state_row <= 0:
        return
    slot = pos % WINDOW_SIZE
    d = tl.arange(0, BLOCK_D)
    mask = d < HEAD_DIM
    dst_off = state_row * lk_row_stride + slot * lk_slot_stride + d
    k = tl.load(qkv_ptr + row * qkv_stride + Q_SIZE + d, mask=mask, other=0.0, eviction_policy="evict_first")
    v = tl.load(qkv_ptr + row * qkv_stride + Q_SIZE + HEAD_DIM + d, mask=mask, other=0.0, eviction_policy="evict_first")
    tl.store(local_k_ptr + dst_off, k, mask=mask)
    tl.store(local_v_ptr + dst_off, v, mask=mask)


# Keep only ``step_idx`` unspecialized (varies 0..MAX_DEPTH-1 across launches);
# ``LocalMTPPool`` enforces 16-element-aligned ``lk_row_stride`` and
# ``lk_slot_stride`` (covering both contiguous buffers and 128-element / 256-byte
# row-strided ``Mistral5StatePool`` views) plus 16-byte-aligned base pointers, so
# ``tt.divisibility=16`` enables 128-bit pipelined ``cp.async.cg.shared.global``
# loads instead of 16-bit scalar ``ld.global.b16``.
@triton.jit(do_not_specialize=["step_idx"])
def _local_window_mqa_bf16_kernel(
    qkv_ptr,             # [B, Q_SIZE + 512] BF16 (reads Q and K/V for step_idx)
    local_k_ptr,         # [state_rows, WINDOW_SIZE, 256] BF16
    local_v_ptr,         # [state_rows, WINDOW_SIZE, 256] BF16
    draft_k_ptr,         # [B, MAX_DEPTH, 256] BF16
    draft_v_ptr,         # [B, MAX_DEPTH, 256] BF16
    state_rows_ptr,      # [B] int64
    committed_lens_ptr,  # [B] int32 (= max(before - 1, 0), committed MTP token count)
    positions_ptr,       # [B] int64 (<0 inactive)
    out_ptr,             # [B, H_LOCAL, 256] BF16
    qkv_stride,
    lk_row_stride,
    lk_slot_stride,
    step_idx,            # 0..MAX_DEPTH-1 (prior draft keys: 0..step_idx-1; self key: step_idx in registers)
    Q_SIZE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    H_LOCAL: tl.constexpr,
    BLOCK_H: tl.constexpr,  # max(16, next_pow2(H_LOCAL)) for Tensor Core tl.dot
    WINDOW_SIZE: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused draft-KV write and dense BF16 local-window MQA over committed ``W`` plus draft ``[0..step_idx]``.

    Mistral 5 MTP attention uses NoPE (permutation-invariant over key/value
    rows), so scanning ``0 .. min(committed, WINDOW_SIZE)`` linearly reads the
    exact trailing ``WINDOW_SIZE`` committed tokens with coalesced loads.

    Race-free self-attention invariant: ``cur_k`` and ``cur_v`` loaded from
    ``qkv_ptr`` are stored to ``draft_k/draft_v[b, step_idx]`` solely for
    subsequent draft steps (``step_idx + 1 ..``) launched later on the stream.
    This CTA never reads row ``step_idx`` back from ``draft_k/draft_v``; the
    prior-draft phase attends strictly to ``0 .. step_idx - 1`` (skipped when
    ``step_idx == 0``), and self-attention against ``step_idx`` is folded
    directly in registers from ``cur_k_lo/hi`` and ``cur_v_lo/hi``.
    """
    b = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BLOCK_H)
    h_mask = h < H_LOCAL
    d = tl.arange(0, 128)

    pos_q = tl.load(positions_ptr + b)
    if pos_q < 0:
        z = tl.zeros((BLOCK_H, 128), dtype=tl.bfloat16)
        tl.store(out_ptr + b * (H_LOCAL * 256) + h[:, None] * 256 + d[None, :], z, mask=h_mask[:, None])
        tl.store(out_ptr + b * (H_LOCAL * 256) + h[:, None] * 256 + (128 + d[None, :]), z, mask=h_mask[:, None])
        return

    # Load step_idx K/V into registers and persist to draft_k/draft_v[b, step_idx] for later draft steps.
    q_base = qkv_ptr + b * qkv_stride
    cur_k_lo = tl.load(q_base + Q_SIZE + d).to(tl.bfloat16)
    cur_k_hi = tl.load(q_base + Q_SIZE + 128 + d).to(tl.bfloat16)
    cur_v_lo = tl.load(q_base + Q_SIZE + 256 + d).to(tl.bfloat16)
    cur_v_hi = tl.load(q_base + Q_SIZE + 384 + d).to(tl.bfloat16)
    cur_dst = (b * MAX_DEPTH + step_idx) * 256
    tl.store(draft_k_ptr + cur_dst + d, cur_k_lo)
    tl.store(draft_k_ptr + cur_dst + 128 + d, cur_k_hi)
    tl.store(draft_v_ptr + cur_dst + d, cur_v_lo)
    tl.store(draft_v_ptr + cur_dst + 128 + d, cur_v_hi)

    # Load Q directly from fused QKV buffer [BLOCK_H, 128] lo/hi halves.
    q_lo = tl.load(q_base + h[:, None] * 256 + d[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
    q_hi = tl.load(q_base + h[:, None] * 256 + (128 + d[None, :]), mask=h_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc_hi = tl.zeros((BLOCK_H, 128), dtype=tl.float32)

    state_row = tl.load(state_rows_ptr + b).to(tl.int64)
    committed = tl.load(committed_lens_ptr + b).to(tl.int32)
    n_commit = tl.where(state_row > 0, tl.minimum(tl.maximum(committed, 0), WINDOW_SIZE), 0)

    k_rel = tl.arange(0, BLOCK_K)
    if n_commit > 0:
        lk_base = local_k_ptr + state_row * lk_row_stride
        lv_base = local_v_ptr + state_row * lk_row_stride
        for k0 in range(0, n_commit, BLOCK_K):
            k_idx = k0 + k_rel
            valid = k_idx < n_commit
            k_off = k_idx[:, None].to(tl.int64) * lk_slot_stride
            k_lo = tl.load(lk_base + k_off + d[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
            k_hi = tl.load(lk_base + k_off + (128 + d[None, :]), mask=valid[:, None], other=0.0).to(tl.bfloat16)
            scores = (
                tl.dot(q_lo, tl.trans(k_lo), out_dtype=tl.float32)
                + tl.dot(q_hi, tl.trans(k_hi), out_dtype=tl.float32)
            ) * SOFTMAX_SCALE
            scores = tl.where(valid[None, :], scores, float("-inf"))

            m_tile = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_tile)
            has_valid = m_new > float("-inf")
            alpha = tl.where(has_valid & (m_i > float("-inf")), tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid[None, :] & has_valid[:, None], tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            v_lo = tl.load(lv_base + k_off + d[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
            v_hi = tl.load(lv_base + k_off + (128 + d[None, :]), mask=valid[:, None], other=0.0).to(tl.bfloat16)
            p_bf16 = p.to(tl.bfloat16)
            acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, v_lo, out_dtype=tl.float32)
            acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, v_hi, out_dtype=tl.float32)

    # Attend strictly to prior draft steps 0 .. step_idx - 1 written by earlier kernel launches.
    if step_idx > 0:
        d_idx = tl.arange(0, 16)
        d_valid = d_idx < step_idx
        dk_base = draft_k_ptr + b * (MAX_DEPTH * 256)
        dv_base = draft_v_ptr + b * (MAX_DEPTH * 256)
        dk_off = d_idx[:, None].to(tl.int64) * 256
        dk_lo = tl.load(dk_base + dk_off + d[None, :], mask=d_valid[:, None], other=0.0).to(tl.bfloat16)
        dk_hi = tl.load(dk_base + dk_off + (128 + d[None, :]), mask=d_valid[:, None], other=0.0).to(tl.bfloat16)
        d_scores = (
            tl.dot(q_lo, tl.trans(dk_lo), out_dtype=tl.float32)
            + tl.dot(q_hi, tl.trans(dk_hi), out_dtype=tl.float32)
        ) * SOFTMAX_SCALE
        d_scores = tl.where(d_valid[None, :], d_scores, float("-inf"))

        m_tile = tl.max(d_scores, axis=1)
        m_new = tl.maximum(m_i, m_tile)
        has_valid = m_new > float("-inf")
        alpha = tl.where(has_valid & (m_i > float("-inf")), tl.exp(m_i - m_new), 0.0)
        p = tl.where(d_valid[None, :] & has_valid[:, None], tl.exp(d_scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        dv_lo = tl.load(dv_base + dk_off + d[None, :], mask=d_valid[:, None], other=0.0).to(tl.bfloat16)
        dv_hi = tl.load(dv_base + dk_off + (128 + d[None, :]), mask=d_valid[:, None], other=0.0).to(tl.bfloat16)
        p_bf16 = p.to(tl.bfloat16)
        acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, dv_lo, out_dtype=tl.float32)
        acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, dv_hi, out_dtype=tl.float32)

    # Fold step_idx self-attention directly in registers without rereading draft_k/draft_v.
    cur_k_lo_f32 = cur_k_lo.to(tl.float32)
    cur_k_hi_f32 = cur_k_hi.to(tl.float32)
    self_score = (
        tl.sum(q_lo.to(tl.float32) * cur_k_lo_f32[None, :], axis=1)
        + tl.sum(q_hi.to(tl.float32) * cur_k_hi_f32[None, :], axis=1)
    ) * SOFTMAX_SCALE
    m_new = tl.maximum(m_i, self_score)
    alpha = tl.where(m_i > float("-inf"), tl.exp(m_i - m_new), 0.0)
    p_self = tl.exp(self_score - m_new)
    l_i = l_i * alpha + p_self
    acc_lo = acc_lo * alpha[:, None] + p_self[:, None] * cur_v_lo.to(tl.float32)[None, :]
    acc_hi = acc_hi * alpha[:, None] + p_self[:, None] * cur_v_hi.to(tl.float32)[None, :]

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(
        out_ptr + b * (H_LOCAL * 256) + h[:, None] * 256 + d[None, :],
        (acc_lo * inv_l[:, None]).to(tl.bfloat16),
        mask=h_mask[:, None],
    )
    tl.store(
        out_ptr + b * (H_LOCAL * 256) + h[:, None] * 256 + (128 + d[None, :]),
        (acc_hi * inv_l[:, None]).to(tl.bfloat16),
        mask=h_mask[:, None],
    )


# ---------------------------------------------------------------------------
# PreparedMistral5GlobalKVTap (CUDA-graph-safe, precompiled, zero host syncs)
# ---------------------------------------------------------------------------


_GKV_LARGE_SM_FLOOR = 96
_GKV_MIN_SPLITS = 4
_GKV_MAX_SPLITS = 32


def _resolve_gkv_active_sms(device: torch.device, session=None) -> int | None:
    if device.type == "cuda":
        return int(get_active_sm_count(device))
    identity = getattr(session, "device_identity", None)
    sm_count = getattr(identity, "sm_count", None)
    if sm_count is not None and not isinstance(sm_count, bool) and int(sm_count) > 0:
        return int(sm_count)
    return None


def _select_gkv_splits(rows: int, *, active_sms: int | None = None) -> int:
    """Select power-of-two Split-K count dividing ``DONOR_TOPK`` for ``rows`` and ``active_sms``."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError(f"rows must be a positive integer, got {rows!r}")
    if active_sms is not None and (
        isinstance(active_sms, bool) or not isinstance(active_sms, int) or active_sms <= 0
    ):
        raise ValueError(f"active_sms must be a positive integer, got {active_sms!r}")
    # Split-K sweep on SM120 (>=96 SMs) for B=1..16 and K=2048 selects 32 splits through B=16 and 16 above.
    if active_sms is None or active_sms >= _GKV_LARGE_SM_FLOOR:
        return 32 if rows <= 16 else 16
    # On smaller SM-count GPUs (e.g. 40-48 SM GB10 or Green Context partitions), target
    # at least one full SM wave (rows * splits >= active_sms) with a floor of 4 splits so
    # both disjoint-KV and shared-prefix workloads avoid excessive partial_o traffic.
    needed = (active_sms + rows - 1) // rows
    splits = min(_GKV_MAX_SPLITS, max(_GKV_MIN_SPLITS, 1 << (needed - 1).bit_length()))
    while splits > 1 and DONOR_TOPK % splits != 0:
        splits //= 2
    return splits


def _validate_donor_kv(donor_kv: SparseMQACacheView, *, device: torch.device | None = None) -> None:
    if not donor_kv.fp8_kv_cache or donor_kv.key_scales is None or donor_kv.value_scales is None:
        raise ValueError("PreparedMistral5GlobalKVTap requires FP8 block-128 donor KV cache (Block 22)")
    if donor_kv.key_cache.ndim != 4 or donor_kv.value_cache.shape != donor_kv.key_cache.shape:
        raise ValueError(
            f"donor_kv key/value cache must be matching 4D tensors, got "
            f"{tuple(donor_kv.key_cache.shape)} and {tuple(donor_kv.value_cache.shape)}"
        )
    num_pages, page_tokens, kv_heads, head_dim = (int(d) for d in donor_kv.key_cache.shape)
    if page_tokens != PAGE_TOKENS or kv_heads != 1 or head_dim != LOCALSPARK_HEAD_DIM:
        raise ValueError(
            f"donor_kv cache must have per-page shape ({PAGE_TOKENS}, 1, {LOCALSPARK_HEAD_DIM}), "
            f"got ({page_tokens}, {kv_heads}, {head_dim})"
        )
    if donor_kv.key_cache.dtype != torch.float8_e4m3fn or donor_kv.value_cache.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"donor_kv caches must be float8_e4m3fn, got {donor_kv.key_cache.dtype} and {donor_kv.value_cache.dtype}"
        )
    expected_scales = (num_pages, PAGE_TOKENS, 1, 2)
    if (
        donor_kv.key_scales.dtype != torch.float32
        or donor_kv.value_scales.dtype != torch.float32
        or tuple(donor_kv.key_scales.shape) != expected_scales
        or tuple(donor_kv.value_scales.shape) != expected_scales
    ):
        raise ValueError(
            f"donor_kv scales must be float32 {expected_scales}, got "
            f"{donor_kv.key_scales.dtype} {tuple(donor_kv.key_scales.shape)} and "
            f"{donor_kv.value_scales.dtype} {tuple(donor_kv.value_scales.shape)}"
        )
    expected_dev = donor_kv.key_cache.device if device is None else device
    for name, tensor in (
        ("key_cache", donor_kv.key_cache),
        ("value_cache", donor_kv.value_cache),
        ("key_scales", donor_kv.key_scales),
        ("value_scales", donor_kv.value_scales),
    ):
        if tensor.device != expected_dev:
            raise ValueError(f"donor_kv {name} must reside on {expected_dev}, got {tensor.device}")
        if not tensor.is_contiguous():
            raise ValueError(f"donor_kv {name} must be contiguous, got stride {tensor.stride()}")


class PreparedMistral5GlobalKVTap:
    """CUDA-graph-safe SM120 GlobalKVTap operator hooked before attention in Mistral 5 MTP."""

    def __init__(
        self,
        *,
        rows: int,
        max_pages: int,
        weights: GlobalKVTapWeights,
        donor_kv: SparseMQACacheView,
        norm_eps: float,
        session: PreparationSession,
        name: str,
    ) -> None:
        if type(rows) is not int or rows <= 0:
            raise ValueError(f"PreparedMistral5GlobalKVTap rows must be a positive integer, got {rows!r}")
        if type(max_pages) is not int or max_pages <= 0:
            raise ValueError(f"PreparedMistral5GlobalKVTap max_pages must be a positive integer, got {max_pages!r}")
        device = weights.in_norm.device
        if device.type != "cuda":
            raise ValueError(f"PreparedMistral5GlobalKVTap requires CUDA weights, got {device}")
        _validate_donor_kv(donor_kv, device=device)

        if weights.in_norm.ndim != 1 or weights.in_norm.dtype != torch.float32 or not weights.in_norm.is_contiguous():
            raise ValueError(
                f"GlobalKVTap in_norm must be contiguous 1D float32, got {weights.in_norm.dtype} "
                f"{tuple(weights.in_norm.shape)} stride={weights.in_norm.stride()}"
            )
        dim = int(weights.in_norm.shape[0])
        q_dim = LOCALSPARK_NUM_HEADS * LOCALSPARK_HEAD_DIM
        expected_specs = (
            ("q_down", weights.q_down, (LOCALSPARK_RANK, dim), torch.bfloat16),
            ("q_norm", weights.q_norm, (LOCALSPARK_RANK,), torch.float32),
            ("q_up", weights.q_up, (q_dim, LOCALSPARK_RANK), torch.bfloat16),
            ("attn_sink", weights.attn_sink, (LOCALSPARK_NUM_HEADS,), torch.float32),
            ("o_down", weights.o_down, (LOCALSPARK_RANK, q_dim), torch.bfloat16),
            ("o_up", weights.o_up, (dim, LOCALSPARK_RANK), torch.bfloat16),
        )
        for field_name, tensor, exp_shape, exp_dtype in expected_specs:
            if tensor.device != device:
                raise ValueError(f"GlobalKVTap {field_name} resides on {tensor.device}, expected {device}")
            if tensor.dtype != exp_dtype or tuple(tensor.shape) != exp_shape:
                raise ValueError(
                    f"GlobalKVTap {field_name} must be {exp_dtype} {exp_shape}, "
                    f"got {tensor.dtype} {tuple(tensor.shape)}"
                )
            if not tensor.is_contiguous():
                raise ValueError(
                    f"GlobalKVTap {field_name} must be contiguous, got stride {tensor.stride()}"
                )

        self.rows = rows
        self.max_pages = max_pages
        self.k_sel = DONOR_TOPK
        self.weights = weights
        self.donor_kv = donor_kv
        self.norm_eps = float(norm_eps)
        self.dim = dim
        self.rank = LOCALSPARK_RANK
        self.num_heads = LOCALSPARK_NUM_HEADS
        self.head_dim = LOCALSPARK_HEAD_DIM
        self.softmax_scale = self.head_dim**-0.5
        self.splits = _select_gkv_splits(self.rows, active_sms=_resolve_gkv_active_sms(device, session))
        self.chunk_k = DONOR_TOPK // self.splits
        if DONOR_TOPK % self.splits != 0:
            raise ValueError(f"DONOR_TOPK={DONOR_TOPK} must be divisible by splits={self.splits}")

        # Fixed-address scratch buffers (all disposable on export).
        self.phys_slots = torch.full((self.rows, DONOR_TOPK), -1, dtype=torch.int32, device=device)
        self.k_limit = torch.zeros((self.rows,), dtype=torch.int32, device=device)
        self.x_norm = torch.zeros((self.rows, self.dim), dtype=torch.bfloat16, device=device)
        self.q_low_raw = torch.zeros((self.rows, self.rank), dtype=torch.bfloat16, device=device)
        self.q = torch.zeros((self.rows, self.num_heads, self.head_dim), dtype=torch.bfloat16, device=device)
        self.partial_o = torch.zeros(
            (self.rows, self.splits, self.num_heads, self.head_dim), dtype=torch.float32, device=device
        )
        self.partial_m = torch.full((self.rows, self.splits, self.num_heads), float("-inf"), dtype=torch.float32, device=device)
        self.partial_l = torch.zeros((self.rows, self.splits, self.num_heads), dtype=torch.float32, device=device)
        self.attn_out = torch.zeros((self.rows, self.num_heads, self.head_dim), dtype=torch.bfloat16, device=device)
        self.o_low = torch.zeros((self.rows, self.rank), dtype=torch.bfloat16, device=device)
        self.delta = torch.zeros((self.rows, self.dim), dtype=torch.bfloat16, device=device)

        # Prepared BF16 GEMM/GEMV projections (cuBLASLt / b12x tuned per batch size).
        self.q_down_proj = UnquantizedProjection(
            self.x_norm, weights.q_down, self.q_low_raw, session=session, name=f"{name}.q_down"
        )
        self.o_down_proj = UnquantizedProjection(
            self.attn_out.view(self.rows, self.num_heads * self.head_dim),
            weights.o_down,
            self.o_low,
            session=session,
            name=f"{name}.o_down",
        )
        self.o_up_proj = UnquantizedProjection(
            self.o_low, weights.o_up, self.delta, session=session, name=f"{name}.o_up"
        )

        # Precompile all Triton kernels.
        dim_block = triton.next_power_of_2(self.dim)
        self._in_norm_opts = dict(DIM=self.dim, EPS=self.norm_eps, BLOCK=dim_block, num_warps=8)
        block_m = 16
        block_n = 64
        self._q_norm_up_grid = (triton.cdiv(self.num_heads * self.head_dim, block_n), triton.cdiv(self.rows, block_m), 1)
        self._q_norm_up_opts = dict(
            M=self.rows,
            Q_RANK=self.rank,
            OUT_DIM=self.num_heads * self.head_dim,
            EPS=self.norm_eps,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=2,
        )

        dummy_sel = torch.full((self.rows, DONOR_TOPK), -1, dtype=torch.int32, device=device)
        dummy_pt = torch.full((self.rows, self.max_pages), -1, dtype=torch.int32, device=device)
        dummy_lens = torch.zeros((self.rows,), dtype=torch.int32, device=device)
        dummy_pos = torch.full((self.rows,), -1, dtype=torch.int64, device=device)

        self._map_opts = dict(
            MAX_PAGES=self.max_pages,
            K_SEL=DONOR_TOPK,
            PAGE_SIZE=PAGE_TOKENS,
            BLOCK_K=256,
            num_warps=4,
        )
        total_slots = int(donor_kv.key_cache.shape[0] * PAGE_TOKENS)
        self._attn_opts = dict(
            SOFTMAX_SCALE=self.softmax_scale,
            K_SEL=DONOR_TOPK,
            SPLITS=self.splits,
            CHUNK_K=self.chunk_k,
            BLOCK_K=32,
            num_warps=4,
            num_stages=2,
        )
        self._reduce_opts = dict(SPLITS=self.splits, HEAD_DIM=self.head_dim, num_warps=4)
        self._dual_norm_opts = dict(DIM=self.dim, EPS=self.norm_eps, BLOCK=dim_block, num_warps=8)

        with cuda_device_context(device, tensor=self.delta):
            self._in_norm_prog = prepare_triton(
                _rms_norm_f32w_kernel,
                (self.delta, weights.in_norm, self.x_norm, self.delta.stride(0), self.x_norm.stride(0)),
                (self.rows, 1, 1),
                **self._in_norm_opts,
            ).compiled

            self._q_norm_up_prog = prepare_triton(
                _gkv_q_norm_up_kernel,
                (self.q_low_raw, weights.q_norm, weights.q_up, self.q.view(self.rows, -1)),
                self._q_norm_up_grid,
                **self._q_norm_up_opts,
            ).compiled

            self._map_prog = prepare_triton(
                _map_donor_phys_slots_kernel,
                (
                    dummy_sel,
                    dummy_pt,
                    dummy_lens,
                    self.phys_slots,
                    self.k_limit,
                    dummy_sel.stride(0),
                    dummy_pt.stride(0),
                    int(donor_kv.key_cache.shape[0]),
                ),
                (self.rows, 1, 1),
                **self._map_opts,
            ).compiled

            self._attn_prog = prepare_triton(
                _gkv_fp8_splitk_attn_kernel,
                (
                    self.q,
                    donor_kv.key_cache.view(-1, self.head_dim),
                    donor_kv.value_cache.view(-1, self.head_dim),
                    donor_kv.key_scales.view(-1, 2),
                    donor_kv.value_scales.view(-1, 2),
                    self.phys_slots,
                    self.k_limit,
                    dummy_pos,
                    self.partial_o,
                    self.partial_m,
                    self.partial_l,
                    total_slots,
                ),
                (self.rows, self.splits, 1),
                **self._attn_opts,
            ).compiled

            self._reduce_prog = prepare_triton(
                _gkv_sink_reduce_kernel,
                (
                    self.partial_o,
                    self.partial_m,
                    self.partial_l,
                    weights.attn_sink,
                    dummy_pos,
                    self.attn_out,
                ),
                (self.rows, self.num_heads, 1),
                **self._reduce_opts,
            ).compiled

            self._dual_norm_prog = prepare_triton(
                _masked_add_dual_rms_norm_kernel,
                (
                    self.delta,
                    self.delta,
                    dummy_pos,
                    self.x_norm[0],
                    self.x_norm[0],
                    self.x_norm,
                    self.x_norm,
                    self.delta.stride(0),
                    self.delta.stride(0),
                    self.x_norm.stride(0),
                    self.x_norm.stride(0),
                ),
                (self.rows, 1, 1),
                **self._dual_norm_opts,
            ).compiled

    def rebind_donor_kv(self, donor_kv: SparseMQACacheView) -> None:
        """Bind a replacement Block 22 FP8 donor KV view on the same CUDA device."""
        _validate_donor_kv(donor_kv, device=self.weights.in_norm.device)
        self.donor_kv = donor_kv

    def disposable_tensors(self) -> list[torch.Tensor]:
        """Return disposable CUDA scratch buffers owned by this GlobalKVTap instance."""
        return [
            self.phys_slots,
            self.k_limit,
            self.x_norm,
            self.q_low_raw,
            self.q,
            self.partial_o,
            self.partial_m,
            self.partial_l,
            self.attn_out,
            self.o_low,
            self.delta,
        ]

    @staticmethod
    def _validate_round_slot_inputs(
        donor_selected_positions: torch.Tensor,
        target_page_tables: torch.Tensor,
        committed_lens: torch.Tensor,
        *,
        rows: int,
        max_pages: int,
        k_sel: int,
    ) -> None:
        if tuple(donor_selected_positions.shape) != (rows, k_sel):
            raise ValueError(
                f"donor_selected_positions must have shape {(rows, k_sel)}, "
                f"got {tuple(donor_selected_positions.shape)}"
            )
        if donor_selected_positions.stride(-1) != 1:
            raise ValueError(
                "donor_selected_positions must have unit inner-dimension stride (stride(-1) == 1), "
                f"got strides {tuple(donor_selected_positions.stride())}"
            )
        if target_page_tables.ndim != 2:
            raise ValueError(
                f"target_page_tables must be 2D [>=rows, max_pages], got shape {tuple(target_page_tables.shape)}"
            )
        if target_page_tables.shape[0] < rows:
            raise ValueError(
                f"target_page_tables row count {target_page_tables.shape[0]} is smaller than {rows}"
            )
        if target_page_tables.shape[1] != max_pages:
            raise ValueError(
                f"target_page_tables page count {target_page_tables.shape[1]} != configured max_pages {max_pages}"
            )
        if target_page_tables.stride(-1) != 1:
            raise ValueError(
                "target_page_tables must have unit inner-dimension stride (stride(-1) == 1), "
                f"got strides {tuple(target_page_tables.stride())}"
            )
        if committed_lens.ndim != 1 or committed_lens.shape[0] < rows:
            raise ValueError(
                f"committed_lens must be 1D with at least {rows} entries, "
                f"got shape {tuple(committed_lens.shape)}"
            )
        if committed_lens.stride(-1) != 1:
            raise ValueError(
                "committed_lens must have unit stride (stride(-1) == 1), "
                f"got strides {tuple(committed_lens.stride())}"
            )

    def prepare_round_slots(
        self,
        donor_selected_positions: torch.Tensor,
        target_page_tables: torch.Tensor,
        committed_lens: torch.Tensor,
    ) -> None:
        """Resolve logical donor positions to Block 22 physical slots once per verify round."""
        self._validate_round_slot_inputs(
            donor_selected_positions,
            target_page_tables,
            committed_lens,
            rows=self.rows,
            max_pages=self.max_pages,
            k_sel=self.k_sel,
        )
        num_pages = int(self.donor_kv.key_cache.shape[0])
        launch_ctx = (
            nullcontext()
            if (torch.compiler.is_compiling() or get_proxy_mode() is not None)
            else cuda_device_context(donor_selected_positions.device, tensor=donor_selected_positions)
        )
        with launch_ctx:
            launch_triton(
                _map_donor_phys_slots_kernel,
                self._map_prog,
                (
                    donor_selected_positions,
                    target_page_tables,
                    committed_lens,
                    self.phys_slots,
                    self.k_limit,
                    donor_selected_positions.stride(0),
                    target_page_tables.stride(0),
                    num_pages,
                ),
                (self.rows, 1, 1),
                **self._map_opts,
            )

    def run_and_dual_norm(
        self,
        residual: torch.Tensor,
        positions: torch.Tensor,
        attention_norm_w: torch.Tensor,
        shortcut_norm_w: torch.Tensor,
        normed_out: torch.Tensor,
        shortcut_out: torch.Tensor,
    ) -> None:
        """Execute GlobalKVTap and fuse ``residual += active * delta``, ``attention_norm``, and ``shortcut_norm``."""
        launch_ctx = (
            nullcontext()
            if (torch.compiler.is_compiling() or get_proxy_mode() is not None)
            else cuda_device_context(residual.device, tensor=residual)
        )
        with launch_ctx:
            launch_triton(
                _rms_norm_f32w_kernel,
                self._in_norm_prog,
                (residual, self.weights.in_norm, self.x_norm, residual.stride(0), self.x_norm.stride(0)),
                (self.rows, 1, 1),
                **self._in_norm_opts,
            )
            self.q_down_proj(self.x_norm)
            launch_triton(
                _gkv_q_norm_up_kernel,
                self._q_norm_up_prog,
                (self.q_low_raw, self.weights.q_norm, self.weights.q_up, self.q.view(self.rows, -1)),
                self._q_norm_up_grid,
                **self._q_norm_up_opts,
            )

            total_slots = int(self.donor_kv.key_cache.shape[0] * PAGE_TOKENS)
            assert self.donor_kv.key_scales is not None and self.donor_kv.value_scales is not None
            launch_triton(
                _gkv_fp8_splitk_attn_kernel,
                self._attn_prog,
                (
                    self.q,
                    self.donor_kv.key_cache.view(-1, self.head_dim),
                    self.donor_kv.value_cache.view(-1, self.head_dim),
                    self.donor_kv.key_scales.view(-1, 2),
                    self.donor_kv.value_scales.view(-1, 2),
                    self.phys_slots,
                    self.k_limit,
                    positions,
                    self.partial_o,
                    self.partial_m,
                    self.partial_l,
                    total_slots,
                ),
                (self.rows, self.splits, 1),
                **self._attn_opts,
            )
            launch_triton(
                _gkv_sink_reduce_kernel,
                self._reduce_prog,
                (
                    self.partial_o,
                    self.partial_m,
                    self.partial_l,
                    self.weights.attn_sink,
                    positions,
                    self.attn_out,
                ),
                (self.rows, self.num_heads, 1),
                **self._reduce_opts,
            )
            self.o_down_proj(self.attn_out.view(self.rows, self.num_heads * self.head_dim))
            self.o_up_proj(self.o_low)
            launch_triton(
                _masked_add_dual_rms_norm_kernel,
                self._dual_norm_prog,
                (
                    residual,
                    self.delta,
                    positions,
                    attention_norm_w,
                    shortcut_norm_w,
                    normed_out,
                    shortcut_out,
                    residual.stride(0),
                    self.delta.stride(0),
                    normed_out.stride(0),
                    shortcut_out.stride(0),
                ),
                (self.rows, 1, 1),
                **self._dual_norm_opts,
            )


__all__ = [
    "DONOR_INDEXER_BLOCK_IDX",
    "DONOR_KV_BLOCK_IDX",
    "DONOR_TOPK",
    "GlobalKVTapWeights",
    "LOCALSPARK_HEAD_DIM",
    "LOCALSPARK_NUM_HEADS",
    "LOCALSPARK_RANK",
    "LocalMTPPool",
    "MAX_LOCAL_DRAFT_DEPTH",
    "PreparedMistral5GlobalKVTap",
    "validate_donor_blocks",
    "_gather_donor_selected_positions_kernel",
    "_local_window_mqa_bf16_kernel",
    "_masked_add_dual_rms_norm_kernel",
    "_pack_absorb_local_batch_kernel",
    "_save_donor_selected_positions_kernel",
    "_write_local_ring_kv_kernel",
]
