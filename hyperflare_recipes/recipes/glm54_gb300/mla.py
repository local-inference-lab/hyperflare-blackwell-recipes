# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 GLM-5.4 Sparse MLA + Dual-Bank Cycle-1 SWA + GlmLoopIndexer.

Zero-allocation, CUDA-graph-capturable implementation of exact GLM-5.4 ``GlmLoopAttention``
and ``GlmLoopIndexer`` over native 576-byte FP8 E4M3FN D576 MLA pages (no FP4 KV cache)
and planar 132-byte/token FP8 index pages:
  - Single-bank sparse MLA (2048 top-k from full-context KV) for Prelude, Loop Cycle 0, Coda, and MTP.
  - Dual-bank sparse MLA (Cycle-0 2048 top-k + Cycle-1 128-token SWA ring under one joint softmax)
    for Loop Cycle 1 via FlashInfer ``BatchSparseMLADecodePagedTSWrapper(..., extra_kv_cache=...)``.
  - Zero-overwrite Cycle-1 SWA linear staging for arbitrary prefill chunk sizes (up to 8192 tokens)
    paired with O(1) power-of-2 256-slot continuation rings during decode/verify.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
import flashinfer
from flashinfer.attention.prims_ts import BatchSparseMLADecodePagedTSWrapper

from hyperflare_recipes.components.sm103_indexer_prefill import (
    Sm103PrefillIndexer,
    Sm103PrefillSchedule,
    _load_prefill_indexer_ext,
)

from .config import CYCLE1_RING_TOKENS, Glm54Config, KV_ROW_BYTES, PAGE_TOKENS
from .linear import run_linear_into, swizzled_mxfp8_scale_bytes
from .sm103_ops import (
    glm54_indexer_k_norm_mrope_hadamard_fp8_write,
    glm54_indexer_q_mrope_hadamard_fp8_quant,
    glm54_kv_norm_mrope_fp8_write,
    glm54_q_mrope_fp8_pack,
)
from .weights import Glm54AttentionWeights


# ---------------------------------------------------------------------------
# CUDA-graph-safe Triton kernels (RMSNorm slice, index translation, SWA ring)
# ---------------------------------------------------------------------------


@triton.jit
def _rms_norm_strided_kernel(
    InPtr,
    InStride,
    WeightPtr,
    OutPtr,
    OutStride,
    NUM_TOKENS,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    RMS_EPS: tl.constexpr,
):
    """Strided BF16 RMSNorm avoiding non-contiguous ``.contiguous()`` allocations."""
    tok = tl.program_id(0)
    if tok >= NUM_TOKENS:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    x = tl.load(InPtr + tok.to(tl.int64) * InStride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(WeightPtr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / WIDTH)
    y = (x * tl.rsqrt(var + RMS_EPS)).to(tl.bfloat16).to(tl.float32) * w
    tl.store(OutPtr + tok.to(tl.int64) * OutStride + cols, y.to(tl.bfloat16), mask=mask)


def glm54_rms_norm_into(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, *, eps: float = 1e-5) -> torch.Tensor:
    """Zero-allocation RMSNorm accepting strided ``x [M, D]`` and writing ``out [M, D]``."""
    m, width = int(x.shape[0]), int(x.shape[1])
    block = triton.next_power_of_2(width)
    _rms_norm_strided_kernel[(m,)](
        x,
        int(x.stride(0)),
        weight,
        out,
        int(out.stride(0)),
        m,
        WIDTH=width,
        BLOCK=block,
        RMS_EPS=eps,
        num_warps=4 if block <= 2048 else 8,
    )
    return out


@triton.jit
def _compute_row_lens_kernel(
    SeqPositionsPtr,
    RowLensOutPtr,
    NUM_TOKENS,
    MAX_LEN: tl.constexpr,
):
    offs = tl.program_id(0) * 128 + tl.arange(0, 128)
    mask = offs < NUM_TOKENS
    pos = tl.load(SeqPositionsPtr + offs, mask=mask, other=-1).to(tl.int64)
    vis = tl.where(pos >= 0, tl.minimum(pos + 1, MAX_LEN), 0).to(tl.int32)
    tl.store(RowLensOutPtr + offs, vis, mask=mask)


@triton.jit
def _logical_to_phys_indices_kernel(
    LogicalTopkPtr,
    BlockTablePtr,
    RequestsPtr,
    SeqPositionsPtr,
    PhysIndicesOutPtr,
    LengthsOutPtr,
    NUM_TOKENS,
    TOPK: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    USE_DENSE_PREFIX: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Translate causal logical positions ``[M, TOPK]`` -> physical storage rows ``[M, TOPK]`` + live lengths."""
    tok = tl.program_id(0)
    k_blk = tl.program_id(1)
    if tok >= NUM_TOKENS:
        return
    req = tl.load(RequestsPtr + tok).to(tl.int64)
    seq_pos = tl.load(SeqPositionsPtr + tok).to(tl.int64)
    valid_req = (req >= 0) & (seq_pos >= 0)
    vis_len = tl.where(valid_req, seq_pos + 1, 0)
    use_dense = USE_DENSE_PREFIX & (vis_len <= TOPK)

    ks = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = ks < TOPK

    if k_blk == 0:
        out_len = tl.minimum(vis_len, TOPK).to(tl.int32)
        tl.store(LengthsOutPtr + tok, out_len)

    lpos = tl.where(
        use_dense,
        tl.where(ks < vis_len, ks.to(tl.int64), -1),
        tl.load(LogicalTopkPtr + tok.to(tl.int64) * TOPK + ks, mask=k_mask, other=-1).to(tl.int64),
    )
    ok = k_mask & valid_req & (lpos >= 0) & (lpos <= seq_pos)
    lpage = lpos // PAGE_SIZE
    ok = ok & (lpage < TABLE_WIDTH)
    phys_page = tl.load(BlockTablePtr + req * TABLE_WIDTH + lpage, mask=ok, other=-1).to(tl.int64)
    ok = ok & (phys_page >= 0)
    phys_row = tl.where(ok, phys_page * PAGE_SIZE + (lpos - lpage * PAGE_SIZE), -1).to(tl.int32)
    tl.store(PhysIndicesOutPtr + tok.to(tl.int64) * TOPK + ks, phys_row, mask=k_mask)


def glm54_logical_to_phys_indices(
    logical_topk: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    seq_positions: torch.Tensor,
    phys_indices_out: torch.Tensor,
    lengths_out: torch.Tensor,
    *,
    page_size: int = PAGE_TOKENS,
    use_dense_prefix: bool = True,
) -> None:
    num_tokens, topk = int(phys_indices_out.shape[0]), int(phys_indices_out.shape[1])
    block_k = 256
    grid = (num_tokens, triton.cdiv(topk, block_k))
    _logical_to_phys_indices_kernel[grid](
        logical_topk,
        block_table,
        requests,
        seq_positions,
        phys_indices_out,
        lengths_out,
        num_tokens,
        TOPK=topk,
        TABLE_WIDTH=int(block_table.shape[1]),
        PAGE_SIZE=int(page_size),
        USE_DENSE_PREFIX=use_dense_prefix,
        BLOCK_K=block_k,
        num_warps=4,
    )


@triton.jit
def _c1_decode_ring_slots_and_indices_kernel(
    StateSlotsPtr,
    SeqPositionsPtr,
    RingWriteSlotOutPtr,
    ExtraIndicesOutPtr,
    ExtraLengthsOutPtr,
    NUM_TOKENS,
    RING_ROW_STRIDE,
    SWA_WINDOW: tl.constexpr,
    RING_SIZE: tl.constexpr,
):
    """Compute Cycle-1 ring write slot and 128-token causal SWA indices for decode/verify."""
    tok = tl.program_id(0)
    if tok >= NUM_TOKENS:
        return
    slot = tl.load(StateSlotsPtr + tok).to(tl.int64)
    pos = tl.load(SeqPositionsPtr + tok).to(tl.int64)
    valid = (slot >= 0) & (pos >= 0)
    ring_mask = RING_SIZE - 1
    row_base = slot * RING_ROW_STRIDE.to(tl.int64)
    write_slot = tl.where(valid, row_base + (pos & ring_mask), -1).to(tl.int32)
    tl.store(RingWriteSlotOutPtr + tok, write_slot)

    win_len = tl.where(valid, tl.minimum(pos + 1, SWA_WINDOW), 0)
    tl.store(ExtraLengthsOutPtr + tok, win_len.to(tl.int32))
    start_pos = pos - win_len + 1

    offs = tl.arange(0, SWA_WINDOW)
    ok = valid & (offs < win_len)
    kpos = start_pos + offs
    r_idx = tl.where(ok, row_base + (kpos & ring_mask), -1).to(tl.int32)
    tl.store(ExtraIndicesOutPtr + tok.to(tl.int64) * SWA_WINDOW + offs, r_idx)


def glm54_build_c1_decode_swa_indices(
    state_slots: torch.Tensor,
    seq_positions: torch.Tensor,
    ring_write_slot_out: torch.Tensor,
    extra_indices_out: torch.Tensor,
    extra_lengths_out: torch.Tensor,
    *,
    ring_row_stride: int = CYCLE1_RING_TOKENS,
    swa_window: int = 128,
    ring_size: int = CYCLE1_RING_TOKENS,
) -> None:
    num_tokens = int(seq_positions.shape[0])
    _c1_decode_ring_slots_and_indices_kernel[(num_tokens,)](
        state_slots,
        seq_positions,
        ring_write_slot_out,
        extra_indices_out,
        extra_lengths_out,
        num_tokens,
        int(ring_row_stride),
        SWA_WINDOW=int(swa_window),
        RING_SIZE=int(ring_size),
        num_warps=4,
    )


@triton.jit
def _c1_prefill_copy_prefix_kernel(
    RingFp8Ptr,
    StateSlotsPtr,
    SeqPositionsPtr,
    SlabFp8Ptr,
    RING_ROW_STRIDE,
    SWA_WINDOW: tl.constexpr,
    RING_SIZE: tl.constexpr,
):
    """Copy up to ``SWA_WINDOW`` prior Cycle-1 SWA tokens of the prefill request into ``Slab[0..127]``."""
    off = tl.program_id(0)
    if off >= SWA_WINDOW:
        return
    slot = tl.load(StateSlotsPtr + 0).to(tl.int64)
    start_pos = tl.load(SeqPositionsPtr + 0).to(tl.int64)
    prefix_len = tl.where((slot >= 0) & (start_pos > 0), tl.minimum(start_pos, SWA_WINDOW), 0)
    if off >= prefix_len:
        return
    kpos = start_pos - prefix_len + off
    src_row = slot * RING_ROW_STRIDE.to(tl.int64) + (kpos & (RING_SIZE - 1))
    dst_row = SWA_WINDOW - prefix_len + off
    offs512 = tl.arange(0, 512)
    offs64 = tl.arange(0, 64)
    tl.store(SlabFp8Ptr + dst_row * 576 + offs512, tl.load(RingFp8Ptr + src_row * 576 + offs512))
    tl.store(SlabFp8Ptr + dst_row * 576 + 512 + offs64, tl.load(RingFp8Ptr + src_row * 576 + 512 + offs64))


@triton.jit
def _c1_prefill_build_indices_kernel(
    StateSlotsPtr,
    SeqPositionsPtr,
    SlabWriteSlotOutPtr,
    ExtraIndicesOutPtr,
    ExtraLengthsOutPtr,
    NUM_TOKENS,
    SWA_WINDOW: tl.constexpr,
):
    """Build linear ``[128 + T, 576]`` slab write slots and exact 128-tok SWA indices for prefill."""
    tok = tl.program_id(0)
    if tok >= NUM_TOKENS:
        return
    slot = tl.load(StateSlotsPtr + tok).to(tl.int64)
    pos = tl.load(SeqPositionsPtr + tok).to(tl.int64)
    valid = (slot >= 0) & (pos >= 0)
    slab_row = SWA_WINDOW + tok
    tl.store(SlabWriteSlotOutPtr + tok, tl.where(valid, slab_row, -1).to(tl.int32))
    win_len = tl.where(valid, tl.minimum(pos + 1, SWA_WINDOW), 0)
    tl.store(ExtraLengthsOutPtr + tok, win_len.to(tl.int32))

    offs = tl.arange(0, SWA_WINDOW)
    ok = valid & (offs < win_len)
    k_slab = slab_row - win_len + 1 + offs
    tl.store(ExtraIndicesOutPtr + tok.to(tl.int64) * SWA_WINDOW + offs, tl.where(ok, k_slab, -1).to(tl.int32))


@triton.jit
def _c1_prefill_commit_ring_kernel(
    SlabFp8Ptr,
    RingFp8Ptr,
    StateSlotsPtr,
    SeqPositionsPtr,
    NumLiveTokensPtr,
    NUM_TOKENS,
    RING_ROW_STRIDE,
    SWA_WINDOW: tl.constexpr,
    RING_SIZE: tl.constexpr,
):
    """Commit the trailing ``min(live_tokens, SWA_WINDOW)`` Cycle-1 tokens from ``Slab`` to ``Ring``."""
    off = tl.program_id(0)
    if off >= SWA_WINDOW:
        return
    live_t = tl.minimum(tl.load(NumLiveTokensPtr + 0).to(tl.int64), tl.full([], NUM_TOKENS, tl.int64))
    copy_n = tl.minimum(live_t, SWA_WINDOW)
    if off >= copy_n:
        return
    tok = live_t - copy_n + off
    slot = tl.load(StateSlotsPtr + tok).to(tl.int64)
    pos = tl.load(SeqPositionsPtr + tok).to(tl.int64)
    if slot < 0 or pos < 0:
        return
    src_row = SWA_WINDOW + tok
    dst_row = slot * RING_ROW_STRIDE.to(tl.int64) + (pos & (RING_SIZE - 1))
    offs512 = tl.arange(0, 512)
    offs64 = tl.arange(0, 64)
    tl.store(RingFp8Ptr + dst_row * 576 + offs512, tl.load(SlabFp8Ptr + src_row * 576 + offs512))
    tl.store(RingFp8Ptr + dst_row * 576 + 512 + offs64, tl.load(SlabFp8Ptr + src_row * 576 + 512 + offs64))


# ---------------------------------------------------------------------------
# Zero-allocation Preallocated MLA + Indexer Scratch
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Glm54MlaScratch:
    """Zero-allocation scratch buffers shared across all GLM-5.4 MLA layers for one capacity ``M``."""

    num_tokens: int
    max_seq_len: int
    qkv_a_out: torch.Tensor  # [M, 2816] bf16
    q_normed: torch.Tensor  # [M, 2048] bf16
    q_b_out: torch.Tensor  # [M, 64, 256] bf16
    q_abs: torch.Tensor  # [M, 64, 512] bf16
    q_fp8: torch.Tensor  # [M, 64, 576] float8_e4m3fn
    attn_out: torch.Tensor  # [M, 64, 512] bf16
    expanded: torch.Tensor  # [M, 64, 256] bf16
    o_out: torch.Tensor  # [M, 6144] bf16
    # Indexer scratch
    idx_wq_out: torch.Tensor  # [M, 32, 128] bf16
    idx_raw_w: torch.Tensor  # [M, 32] fp32
    idx_raw_w_bf16: torch.Tensor  # [M, 32] bf16
    idx_q_fp8: torch.Tensor  # [M, 32, 128] float8_e4m3fn
    idx_w_folded: torch.Tensor  # [M, 32] fp32
    idx_logits: torch.Tensor  # [tile_rows, max_logits_cols] fp32 (decode / small-prefill view)
    idx_logits_backing: torch.Tensor  # flat fp32 backing for chunked prefill virtual-batch scoring
    idx_row_lens: torch.Tensor  # [M] int32
    idx_schedule: torch.Tensor  # preallocated schedule metadata for fp8_paged_mqa_logits
    idx_tile_seq_lens: torch.Tensor  # [1] int32 for tiled single-request prefill scoring
    idx_gvr2_ws: torch.Tensor  # uint8 workspace for top_k_varlen
    # Shared topk buffer + Cycle-0 saved topk for the 7 full-indexer groups in L26..53
    cur_topk: torch.Tensor  # [M, 2048] int32
    loop_topk_backing: torch.Tensor  # [n_loop_full, M, 2048] int32 contiguous backing
    loop_topk_bank: tuple[torch.Tensor, ...]  # 7 views [M, 2048] int32 into loop_topk_backing
    phys_indices: torch.Tensor  # [M, 2048] int32
    phys_lengths: torch.Tensor  # [M] int32
    # Cycle-1 SWA buffers
    c1_write_slots: torch.Tensor  # [M] int32
    c1_extra_indices: torch.Tensor  # [M, 128] int32
    c1_extra_lengths: torch.Tensor  # [M] int32
    c1_prefill_slab: torch.Tensor | None  # [128 + M, 576] float8_e4m3fn (prefill only)
    qo_indptr: torch.Tensor  # [2] int32 = [0, M]
    # MXFP8 activation quantization scratch + GEMM workspace
    mxfp8_act_q: torch.Tensor
    mxfp8_act_sf: torch.Tensor
    mxfp8_out_pad: torch.Tensor
    gemm_workspace: torch.Tensor

    @classmethod
    def allocate(
        cls,
        num_tokens: int,
        max_seq_len: int,
        config: Glm54Config,
        device: torch.device,
        *,
        batch_size: int = 1,
        is_prefill: bool = False,
        gemm_workspace: torch.Tensor | None = None,
        idx_gvr2_ws: torch.Tensor | None = None,
        idx_logits: torch.Tensor | None = None,
    ) -> Glm54MlaScratch:
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes as gvr2_ws_bytes
        from flashinfer.gemm import gemm_base

        m = int(num_tokens)
        topk = config.index_topk
        # For H_idx=32, UMMA tile_n is capped at 8 (8 * 32 = 256) so logits width stays compact even at long context.
        tile_rows = min(m, max(batch_size, 8)) if is_prefill else m
        logits_cols = ((min(int(max_seq_len), 1_048_576) + 255) // 256) * 256

        if gemm_workspace is None:
            gemm_workspace = torch.empty((gemm_base.DEFAULT_WORKSPACE_SIZE,), dtype=torch.uint8, device=device)
        if idx_gvr2_ws is None:
            idx_gvr2_ws = torch.zeros((gvr2_ws_bytes(),), dtype=torch.uint8, device=device)
        dummy_lens = torch.ones((max(1, batch_size),), dtype=torch.int32, device=device)
        tile_nn = min(m // max(1, batch_size), 8) if (m % max(1, batch_size) == 0) else min(m, 8)
        idx_sched = flashinfer.compute_paged_mqa_logits_schedule(
            dummy_lens, device, next_n=max(1, tile_nn), variant="fp8", use_gpu_kernel=True
        )
        n_loop_full = sum(1 for i in config.loop_layer_indices if config.is_full_indexer(i))
        max_k = max(config.hidden_size, config.num_attention_heads * config.v_head_dim, 2 * config.hidden_size)
        h = config.num_attention_heads
        # Disjoint lifetime aliasing across MLA stages using direct strided BMMs (zero transpose copies):
        #   slab_a (max(m*H*512, m*24576) bf16): idx_logits_backing (Step 5) -> q_abs (Step 6) ->
        #                                        attn_out (Step 8) -> dense_gu / cold_out (post-MLA)
        #   slab_c (m*H*256 bf16):               q_b_out -> expanded (and dense_act post-MLA)
        #   q_fp8  (m*H*576 uint8):              packed FP8 D576 query
        out_pad_elems = m * max(h * config.qk_head_dim, 2 * config.intermediate_size)
        slab_a_elems = max(m * h * config.kv_lora_rank, out_pad_elems)
        slab_a = torch.empty((slab_a_elems,), dtype=torch.bfloat16, device=device)
        slab_c = torch.empty((m * h * config.qk_head_dim,), dtype=torch.bfloat16, device=device)
        q_fp8 = torch.empty((m, h, KV_ROW_BYTES), dtype=torch.float8_e4m3fn, device=device)
        loop_topk_backing = torch.full((max(n_loop_full, 1), m, topk), -1, dtype=torch.int32, device=device)

        if idx_logits is None:
            min_needed_floats = tile_rows * logits_cols
            slab_a_floats = slab_a.nbytes // 4
            if is_prefill and m > 32 and slab_a_floats >= min_needed_floats:
                # Alias prefill indexer logits backing directly onto disjoint slab_a (512 MiB at M=8192)
                # for zero extra VRAM and maximum chunk_q (496 rows/chunk at 1M context).
                idx_logits_backing = slab_a.view(torch.float32)
                idx_logits_buf = idx_logits_backing[:min_needed_floats].view(tile_rows, logits_cols)
            elif is_prefill and m > 32:
                win_cols = min(logits_cols, 262_400)
                prefill_rows = min(max(tile_rows, ((min(m, 256) + 7) // 8) * 8), max(tile_rows, (64 << 20) // max(win_cols, 1)))
                backing_floats = max(min_needed_floats, prefill_rows * win_cols)
                idx_logits_backing = torch.empty((backing_floats,), dtype=torch.float32, device=device)
                idx_logits_buf = idx_logits_backing[:min_needed_floats].view(tile_rows, logits_cols)
            else:
                idx_logits_buf = torch.empty((tile_rows, logits_cols), dtype=torch.float32, device=device)
                idx_logits_backing = idx_logits_buf.view(-1)
        else:
            if idx_logits.shape[0] < tile_rows or idx_logits.shape[1] < logits_cols:
                raise ValueError(
                    f"Shared idx_logits shape {tuple(idx_logits.shape)} smaller than required ({tile_rows}, {logits_cols})"
                )
            idx_logits_backing = idx_logits.reshape(-1)
            idx_logits_buf = idx_logits[:tile_rows, :logits_cols]

        return cls(
            num_tokens=m,
            max_seq_len=int(max_seq_len),
            qkv_a_out=torch.empty((m, 2816), dtype=torch.bfloat16, device=device),
            q_normed=torch.empty((m, config.q_lora_rank), dtype=torch.bfloat16, device=device),
            q_b_out=slab_c.view(m, h, config.qk_head_dim),
            q_abs=slab_a[: m * h * config.kv_lora_rank].view(m, h, config.kv_lora_rank),
            q_fp8=q_fp8,
            attn_out=slab_a[: m * h * config.kv_lora_rank].view(m, h, config.kv_lora_rank),
            expanded=slab_c.view(m, h, config.v_head_dim),
            o_out=torch.empty((m, config.hidden_size), dtype=torch.bfloat16, device=device),
            idx_wq_out=torch.empty((m, config.index_n_heads, config.index_head_dim), dtype=torch.bfloat16, device=device),
            idx_raw_w=torch.empty((m, config.index_n_heads), dtype=torch.float32, device=device),
            idx_raw_w_bf16=torch.empty((m, config.index_n_heads), dtype=torch.bfloat16, device=device),
            idx_q_fp8=torch.empty((m, config.index_n_heads, config.index_head_dim), dtype=torch.float8_e4m3fn, device=device),
            idx_w_folded=torch.empty((m, config.index_n_heads), dtype=torch.float32, device=device),
            idx_logits=idx_logits_buf,
            idx_logits_backing=idx_logits_backing,
            idx_row_lens=torch.zeros((m,), dtype=torch.int32, device=device),
            idx_schedule=idx_sched,
            idx_tile_seq_lens=torch.zeros((1,), dtype=torch.int32, device=device),
            idx_gvr2_ws=idx_gvr2_ws,
            cur_topk=torch.full((m, topk), -1, dtype=torch.int32, device=device),
            loop_topk_backing=loop_topk_backing,
            loop_topk_bank=tuple(loop_topk_backing[i] for i in range(max(n_loop_full, 1))),
            phys_indices=torch.full((m, topk), -1, dtype=torch.int32, device=device),
            phys_lengths=torch.zeros((m,), dtype=torch.int32, device=device),
            c1_write_slots=torch.full((m,), -1, dtype=torch.int32, device=device),
            c1_extra_indices=torch.full((m, config.loop_swa_window), -1, dtype=torch.int32, device=device),
            c1_extra_lengths=torch.zeros((m,), dtype=torch.int32, device=device),
            c1_prefill_slab=(
                torch.empty((config.loop_swa_window + m, KV_ROW_BYTES), dtype=torch.float8_e4m3fn, device=device)
                if is_prefill
                else None
            ),
            qo_indptr=torch.tensor([0, m], dtype=torch.int32, device=device),
            mxfp8_act_q=torch.empty((m * max_k,), dtype=torch.uint8, device=device),
            mxfp8_act_sf=torch.empty((swizzled_mxfp8_scale_bytes(m, max_k),), dtype=torch.uint8, device=device),
            mxfp8_out_pad=slab_a[:out_pad_elems],
            gemm_workspace=gemm_workspace,
        )

    def slice(
        self,
        num_tokens: int,
        config: Glm54Config,
        *,
        batch_size: int = 1,
        is_prefill: bool = False,
        idx_logits: torch.Tensor | None = None,
    ) -> Glm54MlaScratch:
        """Return a zero-copy capacity-``num_tokens`` view sharing backing buffers."""
        m = int(num_tokens)
        if m <= 0 or m > self.num_tokens:
            raise ValueError(f"Requested slice num_tokens={m} exceeds allocated capacity {self.num_tokens}")
        device = self.qkv_a_out.device
        dummy_lens = torch.ones((max(1, batch_size),), dtype=torch.int32, device=device)
        tile_nn = min(m // max(1, batch_size), 8) if (m % max(1, batch_size) == 0) else min(m, 8)
        idx_sched = flashinfer.compute_paged_mqa_logits_schedule(
            dummy_lens, device, next_n=max(1, tile_nn), variant="fp8", use_gpu_kernel=True
        )
        src_logits = self.idx_logits if idx_logits is None else idx_logits
        src_backing = self.idx_logits_backing if idx_logits is None else idx_logits.reshape(-1)
        tile_rows = min(m, max(batch_size, 8)) if is_prefill else min(m, int(src_logits.shape[0]))
        return Glm54MlaScratch(
            num_tokens=m,
            max_seq_len=self.max_seq_len,
            qkv_a_out=self.qkv_a_out[:m],
            q_normed=self.q_normed[:m],
            q_b_out=self.q_b_out[:m],
            q_abs=self.q_abs[:m],
            q_fp8=self.q_fp8[:m],
            attn_out=self.attn_out[:m],
            expanded=self.expanded[:m],
            o_out=self.o_out[:m],
            idx_wq_out=self.idx_wq_out[:m],
            idx_raw_w=self.idx_raw_w[:m],
            idx_raw_w_bf16=self.idx_raw_w_bf16[:m],
            idx_q_fp8=self.idx_q_fp8[:m],
            idx_w_folded=self.idx_w_folded[:m],
            idx_logits=src_logits[:tile_rows],
            idx_logits_backing=src_backing,
            idx_row_lens=self.idx_row_lens[:m],
            idx_schedule=idx_sched,
            idx_tile_seq_lens=self.idx_tile_seq_lens,
            idx_gvr2_ws=self.idx_gvr2_ws,
            cur_topk=self.cur_topk[:m],
            loop_topk_backing=self.loop_topk_backing,
            loop_topk_bank=tuple(b[:m] for b in self.loop_topk_bank),
            phys_indices=self.phys_indices[:m],
            phys_lengths=self.phys_lengths[:m],
            c1_write_slots=self.c1_write_slots[:m],
            c1_extra_indices=self.c1_extra_indices[:m],
            c1_extra_lengths=self.c1_extra_lengths[:m],
            c1_prefill_slab=(
                self.c1_prefill_slab[: config.loop_swa_window + m]
                if (is_prefill and self.c1_prefill_slab is not None)
                else None
            ),
            qo_indptr=torch.tensor([0, m], dtype=torch.int32, device=device),
            mxfp8_act_q=self.mxfp8_act_q,
            mxfp8_act_sf=self.mxfp8_act_sf,
            mxfp8_out_pad=self.mxfp8_out_pad,
            gemm_workspace=self.gemm_workspace,
        )


class _Glm54PrefillIndexScorer:
    """Zero-allocation SM103 virtual-batch prefill DSA scorer shared across all 21 full-indexer layers.

    Reuses ``Sm103PrefillIndexer``'s compiled CUDA kernels, window layout planner, and
    ``Sm103PrefillSchedule`` with ``virt_next_n=8`` (for ``H_idx=32``) while accepting
    per-layer ``index_cache`` and ``topk_out`` tensors directly.
    """

    def __init__(
        self,
        *,
        rows: int,
        n_heads: int,
        max_seq_len: int,
        logits_backing: torch.Tensor,
        topk_workspace: torch.Tensor,
        device: torch.device,
        page_size: int = PAGE_TOKENS,
    ) -> None:
        from flashinfer.attn_scores import (
            compute_paged_mqa_logits_schedule,
            fp8_paged_mqa_logits,
            padded_seq_len,
        )

        self.rows = int(rows)
        self.n_heads = int(n_heads)
        self.max_seq_len = int(max_seq_len)
        self.page_size = int(page_size)
        self.virt_next_n = 8
        self.device = device
        self._fp8_paged_mqa_logits = fp8_paged_mqa_logits
        self._compute_schedule = compute_paged_mqa_logits_schedule
        self._top_k_varlen = flashinfer.top_k_varlen
        self._ext = _load_prefill_indexer_ext(device)
        self._topk_ws_dict = {"gvr2_workspace": topk_workspace}
        self._logits_backing = logits_backing.reshape(-1)

        avail_floats = int(self._logits_backing.numel())
        win_cols, win_stride_toks, num_windows, chunk_q = Sm103PrefillIndexer._plan_window_layout(
            self.rows,
            self.max_seq_len,
            self.page_size,
            avail_floats,
            padded_seq_len_fn=padded_seq_len,
            virt_next_n=self.virt_next_n,
        )
        self.win_cols = win_cols
        self.win_stride_toks = win_stride_toks
        self.win_stride_pages = win_stride_toks // self.page_size
        self.win_pages = win_cols // self.page_size
        self.num_windows = num_windows
        self.chunk_q = chunk_q

        logits_floats = chunk_q * win_cols
        self._logits_win = self._logits_backing[:logits_floats].view(chunk_q, win_cols)
        if num_windows > 1:
            m_elems = chunk_q * 2048
            off0 = logits_floats
            self._merge_idx = self._logits_backing[off0 : off0 + m_elems].view(torch.int32).view(chunk_q, 2048)
            off1 = off0 + m_elems
            self._merge_val = self._logits_backing[off1 : off1 + m_elems].view(chunk_q, 2048)
            off2 = off1 + m_elems
            self._win_idx = self._logits_backing[off2 : off2 + m_elems].view(torch.int32).view(chunk_q, 2048)
        else:
            self._merge_idx = self._merge_val = self._win_idx = None

        vn = self.virt_next_n
        full_rows = (self.rows // vn) * vn
        rem_rows = self.rows - full_rows
        self._chunks: list[tuple[int, int, int, int, bool]] = []
        for c0 in range(0, full_rows, chunk_q):
            c_rows = min(chunk_q, full_rows - c0)
            self._chunks.append((c0, c_rows, c0 // vn, c_rows // vn, False))
        if rem_rows > 0:
            self._chunks.append((full_rows, rem_rows, full_rows // vn, 1, True))
            self._tail_q_fp8 = torch.zeros((vn, self.n_heads, 128), dtype=torch.float8_e4m3fn, device=device)
            self._tail_w_fp32 = torch.zeros((vn, self.n_heads), dtype=torch.float32, device=device)
        else:
            self._tail_q_fp8 = self._tail_w_fp32 = None

        self._total_groups = (self.rows + vn - 1) // vn
        self._gvr2_rl = torch.empty((self.rows,), dtype=torch.int32, device=device)
        self._win_rl = torch.empty((self.rows,), dtype=torch.int32, device=device)
        self._row_modes = torch.empty((self.rows,), dtype=torch.uint8, device=device)

        max_blocks = (self.max_seq_len + self.page_size - 1) // self.page_size
        safe_bt_len = max(max_blocks, (num_windows - 1) * self.win_stride_pages + self.win_pages)
        bt_safe = torch.zeros((safe_bt_len,), dtype=torch.int32, device=device)
        virt_seq_lens = torch.zeros((num_windows, self._total_groups), dtype=torch.int32, device=device)
        has_long = torch.zeros((1,), dtype=torch.int32, device=device)
        chunk_scheds: list[list[torch.Tensor]] = []
        for w in range(num_windows):
            w_scheds: list[torch.Tensor] = []
            for _c0, _c_rows, g0, b_virt, _is_tail in self._chunks:
                sl_slice = virt_seq_lens[w, g0 : g0 + b_virt]
                w_scheds.append(
                    self._compute_schedule(
                        sl_slice, device=device, next_n=self.virt_next_n, variant="fp8", use_gpu_kernel=True
                    )
                )
            chunk_scheds.append(w_scheds)

        self.schedule = Sm103PrefillSchedule(
            rows=self.rows,
            chunk_q=chunk_q,
            win_cols=win_cols,
            win_stride_toks=win_stride_toks,
            num_windows=num_windows,
            bt_safe=bt_safe,
            virt_seq_lens=virt_seq_lens,
            has_long=has_long,
            chunk_scheds=chunk_scheds,
        )
        self._bt_views: list[list[torch.Tensor]] = []
        for w in range(num_windows):
            p0 = w * self.win_stride_pages
            bt_w_1d = self.schedule.bt_safe[p0 : p0 + self.win_pages]
            self._bt_views.append(
                [bt_w_1d.unsqueeze(0).expand(b_virt, self.win_pages) for _c0, _c_rows, _g0, b_virt, _is_tail in self._chunks]
            )

    def _score_and_select_chunk(
        self,
        w: int,
        ci: int,
        c0: int,
        c_rows: int,
        g0: int,
        b_virt: int,
        is_tail: bool,
        q_fp8: torch.Tensor,
        w_fp32: torch.Tensor,
        kv_view: torch.Tensor,
        out_target: torch.Tensor,
    ) -> torch.Tensor:
        sched = self.schedule
        sl_slice = sched.virt_seq_lens[w, g0 : g0 + b_virt]
        sched_meta = sched.chunk_scheds[w][ci]
        bt_virt = self._bt_views[w][ci]
        vn = self.virt_next_n
        score_rows = b_virt * vn
        logits_score = self._logits_win[:score_rows]
        if is_tail:
            assert self._tail_q_fp8 is not None and self._tail_w_fp32 is not None
            self._ext.launch_copy_tail_qw(q_fp8, w_fp32, self._tail_q_fp8, self._tail_w_fp32, c0, c_rows)
            q_in = self._tail_q_fp8.view(1, vn, self.n_heads, 128)
            w_in = self._tail_w_fp32
        else:
            q_in = q_fp8[c0 : c0 + c_rows].view(b_virt, vn, self.n_heads, 128)
            w_in = w_fp32[c0 : c0 + c_rows]
        self._fp8_paged_mqa_logits(
            q_in,
            kv_view,
            w_in,
            bt_virt,
            sl_slice,
            self.win_cols,
            schedule_meta=sched_meta,
            output_dtype=torch.float32,
            out=logits_score,
        )
        logits_active = self._logits_win[:c_rows]
        self._ext.launch_probe_zero_tie_cliff(
            logits_active,
            self._win_rl[c0 : c0 + c_rows],
            self._gvr2_rl[c0 : c0 + c_rows],
            self._row_modes[c0 : c0 + c_rows],
            sched.has_long,
            w,
        )
        self._top_k_varlen(
            logits_active,
            self._gvr2_rl[c0 : c0 + c_rows],
            2048,
            out_indices=out_target,
            backend="gvr_2",
            workspace=self._topk_ws_dict,
        )
        self._ext.launch_special_topk_2048(
            logits_active,
            self._win_rl[c0 : c0 + c_rows],
            self._row_modes[c0 : c0 + c_rows],
            out_target,
            sched.has_long,
            w,
        )
        return logits_active

    def score_and_topk(
        self,
        *,
        q_fp8: torch.Tensor,
        w_fp32: torch.Tensor,
        row_lengths: torch.Tensor,
        block_table: torch.Tensor,
        index_cache: torch.Tensor,
        topk_out: torch.Tensor,
        compute_schedule: bool = True,
    ) -> None:
        sched = self.schedule
        if compute_schedule:
            self._ext.launch_build_prefill_schedule_meta(
                block_table[0],
                sched.bt_safe,
                row_lengths,
                sched.virt_seq_lens,
                sched.has_long,
                self.max_seq_len,
                self.win_stride_toks,
                self.win_cols,
                self.num_windows,
                self.virt_next_n,
            )
            for w in range(self.num_windows):
                w_scheds = sched.chunk_scheds[w]
                for ci, (_c0, _c_rows, g0, b_virt, _is_tail) in enumerate(self._chunks):
                    self._compute_schedule(
                        sched.virt_seq_lens[w, g0 : g0 + b_virt],
                        device=self.device,
                        next_n=self.virt_next_n,
                        variant="fp8",
                        use_gpu_kernel=True,
                        out=w_scheds[ci],
                    )

        num_pages = int(index_cache.shape[0])
        kv_view = index_cache.view(num_pages, self.page_size, 1, 132)
        if self.num_windows == 1:
            self._ext.launch_classify_window_rows(
                row_lengths,
                w_fp32,
                self._gvr2_rl,
                self._win_rl,
                self._row_modes,
                sched.has_long,
                self.n_heads,
                self.max_seq_len,
                0,
                self.win_stride_toks,
                0,
            )
            for ci, (c0, c_rows, g0, b_virt, is_tail) in enumerate(self._chunks):
                self._score_and_select_chunk(
                    0, ci, c0, c_rows, g0, b_virt, is_tail,
                    q_fp8, w_fp32, kv_view, topk_out[c0 : c0 + c_rows],
                )
            return

        assert self._merge_idx is not None and self._merge_val is not None and self._win_idx is not None
        for ci, (c0, c_rows, g0, b_virt, is_tail) in enumerate(self._chunks):
            out_slice = topk_out[c0 : c0 + c_rows]
            rl_slice = row_lengths[c0 : c0 + c_rows]
            m_idx_slice = self._merge_idx[:c_rows]
            m_val_slice = self._merge_val[:c_rows]
            w_idx_slice = self._win_idx[:c_rows]

            self._ext.launch_classify_window_rows(
                rl_slice,
                w_fp32[c0 : c0 + c_rows],
                self._gvr2_rl[c0 : c0 + c_rows],
                self._win_rl[c0 : c0 + c_rows],
                self._row_modes[c0 : c0 + c_rows],
                sched.has_long,
                self.n_heads,
                self.max_seq_len,
                0,
                self.win_stride_toks,
                0,
            )
            logits_w0 = self._score_and_select_chunk(
                0, ci, c0, c_rows, g0, b_virt, is_tail,
                q_fp8, w_fp32, kv_view, out_slice,
            )
            self._ext.launch_gather_window0_vals(
                logits_w0, rl_slice, out_slice, m_idx_slice, m_val_slice, sched.has_long, self.win_stride_toks
            )
            for w in range(1, self.num_windows):
                win_off = w * self.win_stride_toks
                self._ext.launch_classify_window_rows(
                    rl_slice,
                    w_fp32[c0 : c0 + c_rows],
                    self._gvr2_rl[c0 : c0 + c_rows],
                    self._win_rl[c0 : c0 + c_rows],
                    self._row_modes[c0 : c0 + c_rows],
                    sched.has_long,
                    self.n_heads,
                    self.max_seq_len,
                    win_off,
                    self.win_stride_toks,
                    w,
                )
                logits_w = self._score_and_select_chunk(
                    w, ci, c0, c_rows, g0, b_virt, is_tail,
                    q_fp8, w_fp32, kv_view, w_idx_slice,
                )
                self._ext.launch_merge_window_topk_2048(
                    logits_w,
                    rl_slice,
                    w_idx_slice,
                    m_idx_slice,
                    m_val_slice,
                    out_slice,
                    sched.has_long,
                    self.win_stride_toks,
                    win_off,
                    1 if (w == self.num_windows - 1) else 0,
                )


# ---------------------------------------------------------------------------
# Prepared GLM-5.4 Sparse MLA Engine (single-bank & dual-bank Cycle-1)
# ---------------------------------------------------------------------------


class PreparedGlm54MlaEngine:
    """Zero-allocation FlashInfer ``BatchSparseMLADecodePagedTSWrapper`` plans + GLM-5.4 MLA forward."""

    def __init__(
        self,
        config: Glm54Config,
        num_tokens: int,
        device: torch.device,
        *,
        inv_freq: torch.Tensor,
        mrope_axes: torch.Tensor,
        hadamard_128: torch.Tensor,
        is_prefill: bool = False,
        cache_only: bool = False,
        workspace_buffer: torch.Tensor | None = None,
        prefill_scratch: Glm54MlaScratch | None = None,
    ) -> None:
        self.config = config
        self.num_tokens = int(num_tokens)
        self.device = device
        self.inv_freq = inv_freq
        self.mrope_axes = mrope_axes
        self.hadamard_128 = hadamard_128
        self.is_prefill = bool(is_prefill)
        self.cache_only = bool(cache_only)

        self.packed = self.num_tokens > 1
        self.single_wrapper = None
        self.dual_wrapper = None
        self._prefill_scorer: _Glm54PrefillIndexScorer | None = None
        if (
            self.is_prefill
            and not self.cache_only
            and prefill_scratch is not None
            and Sm103PrefillIndexer.supports(1, self.num_tokens, config.index_topk, config.index_n_heads, PAGE_TOKENS)
        ):
            self._prefill_scorer = _Glm54PrefillIndexScorer(
                rows=self.num_tokens,
                n_heads=config.index_n_heads,
                max_seq_len=prefill_scratch.max_seq_len,
                logits_backing=prefill_scratch.idx_logits_backing,
                topk_workspace=prefill_scratch.idx_gvr2_ws,
                device=device,
                page_size=PAGE_TOKENS,
            )
        if not self.cache_only:
            self.single_wrapper = BatchSparseMLADecodePagedTSWrapper(workspace_buffer=workspace_buffer)
            self.single_wrapper.plan(
                device,
                batch_size=1,
                num_qo_heads=config.num_attention_heads,
                max_topk=config.index_topk,
                max_extra_topk=0,
                max_q_len=self.num_tokens,
                packed_query=self.packed,
                q_dtype=torch.float8_e4m3fn,
                qk_rope_head_dim=config.qk_rope_head_dim,
                kv_cache_format="native",
                kv_lora_rank=config.kv_lora_rank,
                softmax_scale=config.softmax_scale,
            )
            self.dual_wrapper = BatchSparseMLADecodePagedTSWrapper(workspace_buffer=workspace_buffer)
            self.dual_wrapper.plan(
                device,
                batch_size=1,
                num_qo_heads=config.num_attention_heads,
                max_topk=config.index_topk,
                max_extra_topk=config.loop_swa_window,
                max_q_len=self.num_tokens,
                packed_query=self.packed,
                q_dtype=torch.float8_e4m3fn,
                qk_rope_head_dim=config.qk_rope_head_dim,
                kv_cache_format="native",
                extra_kv_cache_format="native",
                kv_lora_rank=config.kv_lora_rank,
                softmax_scale=config.softmax_scale,
            )

    @staticmethod
    def allocate_shared_workspace(
        config: Glm54Config,
        capacities: tuple[int, ...],
        device: torch.device,
    ) -> torch.Tensor:
        """Compute exact maximum FlashInfer sparse-MLA workspace across all capacities and allocate once."""
        from flashinfer.attention.prims_ts import get_prims_ts_sparse_mla_decode_workspace_size

        max_bytes = 256
        for cap in capacities:
            q_len = int(cap)
            packed = q_len > 1
            for extra_k in (0, config.loop_swa_window):
                byte_end = get_prims_ts_sparse_mla_decode_workspace_size(
                    device,
                    batch_size=1,
                    num_qo_heads=config.num_attention_heads,
                    max_topk=config.index_topk,
                    max_extra_topk=extra_k,
                    max_q_len=q_len,
                    packed_query=packed,
                    q_dtype=torch.float8_e4m3fn,
                    qk_rope_head_dim=config.qk_rope_head_dim,
                    kv_cache_format="native",
                    extra_kv_cache_format="native" if extra_k > 0 else None,
                    kv_lora_rank=config.kv_lora_rank,
                    softmax_scale=config.softmax_scale,
                )
                if byte_end > max_bytes:
                    max_bytes = int(byte_end)
        return torch.empty((max_bytes,), dtype=torch.uint8, device=device)

    def run_layer(
        self,
        hidden_normed: torch.Tensor,
        weights: Glm54AttentionWeights,
        scratch: Glm54MlaScratch,
        *,
        positions: torch.Tensor,
        seq_positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        state_slots: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_cache: torch.Tensor,
        index_cache: torch.Tensor | None = None,
        cycle1_ring: torch.Tensor | None = None,
        cycle1_ring_row_stride: int = CYCLE1_RING_TOKENS,
        topk_buf: torch.Tensor | None = None,
        run_indexer: bool = True,
        is_cycle1: bool = False,
        num_live_tokens: torch.Tensor | None = None,
        cache_only: bool = False,
        compute_idx_schedule: bool = True,
        reuse_phys_indices: bool = False,
        build_c1_prefill_indices: bool = True,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute one GLM-5.4 MLA attention layer (zero-alloc, CUDA-graph safe)."""
        c = self.config
        m = self.num_tokens
        topk_target = scratch.cur_topk if topk_buf is None else topk_buf

        # 1. Fused qkv_a projection: [q_a (2048), kv_a (576), optional wk (128)]
        qkv_cols = c.q_lora_rank + KV_ROW_BYTES + (c.index_head_dim if weights.is_full_indexer else 0)
        qkv_view = scratch.qkv_a_out[:, :qkv_cols]
        run_linear_into(
            hidden_normed,
            weights.qkv_a,
            qkv_view,
            act_q=scratch.mxfp8_act_q,
            act_sf=scratch.mxfp8_act_sf,
            out_pad_buf=scratch.mxfp8_out_pad,
            workspace=scratch.gemm_workspace,
        )

        # 2. Write KV (full-context paged kv_cache for Cycle-0/prelude/coda/MTP, or Cycle-1 SWA ring/slab)
        if not is_cycle1:
            glm54_kv_norm_mrope_fp8_write(
                qkv_view,
                weights.kv_norm,
                positions,
                self.inv_freq,
                self.mrope_axes,
                slot_mapping,
                kv_cache,
                kv_a_col_offset=c.q_lora_rank,
                rms_eps=c.rms_norm_eps,
            )
        else:
            assert cycle1_ring is not None
            if self.is_prefill and scratch.c1_prefill_slab is not None:
                _c1_prefill_copy_prefix_kernel[(c.loop_swa_window,)](
                    cycle1_ring.reshape(-1),
                    state_slots,
                    seq_positions,
                    scratch.c1_prefill_slab.reshape(-1),
                    int(cycle1_ring_row_stride),
                    SWA_WINDOW=c.loop_swa_window,
                    RING_SIZE=CYCLE1_RING_TOKENS,
                    num_warps=4,
                )
                if build_c1_prefill_indices:
                    _c1_prefill_build_indices_kernel[(m,)](
                        state_slots,
                        seq_positions,
                        scratch.c1_write_slots,
                        scratch.c1_extra_indices,
                        scratch.c1_extra_lengths,
                        m,
                        SWA_WINDOW=c.loop_swa_window,
                        num_warps=4,
                    )
                glm54_kv_norm_mrope_fp8_write(
                    qkv_view,
                    weights.kv_norm,
                    positions,
                    self.inv_freq,
                    self.mrope_axes,
                    scratch.c1_write_slots,
                    scratch.c1_prefill_slab,
                    kv_a_col_offset=c.q_lora_rank,
                    rms_eps=c.rms_norm_eps,
                )
                live_t_buf = num_live_tokens if num_live_tokens is not None else scratch.qo_indptr[1:2]
                _c1_prefill_commit_ring_kernel[(c.loop_swa_window,)](
                    scratch.c1_prefill_slab.reshape(-1),
                    cycle1_ring.reshape(-1),
                    state_slots,
                    seq_positions,
                    live_t_buf,
                    m,
                    int(cycle1_ring_row_stride),
                    SWA_WINDOW=c.loop_swa_window,
                    RING_SIZE=CYCLE1_RING_TOKENS,
                    num_warps=4,
                )
            else:
                glm54_build_c1_decode_swa_indices(
                    state_slots,
                    seq_positions,
                    scratch.c1_write_slots,
                    scratch.c1_extra_indices,
                    scratch.c1_extra_lengths,
                    ring_row_stride=int(cycle1_ring_row_stride),
                    swa_window=c.loop_swa_window,
                    ring_size=CYCLE1_RING_TOKENS,
                )
                glm54_kv_norm_mrope_fp8_write(
                    qkv_view,
                    weights.kv_norm,
                    positions,
                    self.inv_freq,
                    self.mrope_axes,
                    scratch.c1_write_slots,
                    cycle1_ring,
                    kv_a_col_offset=c.q_lora_rank,
                    rms_eps=c.rms_norm_eps,
                )

        # 3. Full-indexer key write (runs even in cache_only MTP absorption mode)
        if weights.is_full_indexer and not is_cycle1:
            assert index_cache is not None and weights.idx_k_norm_w is not None and weights.idx_k_norm_b is not None
            glm54_indexer_k_norm_mrope_hadamard_fp8_write(
                qkv_view,
                weights.idx_k_norm_w,
                weights.idx_k_norm_b,
                self.hadamard_128,
                positions,
                self.inv_freq,
                self.mrope_axes,
                slot_mapping,
                index_cache,
                wk_col_offset=c.q_lora_rank + KV_ROW_BYTES,
                page_size=PAGE_TOKENS,
                ln_eps=1e-6,
            )

        if cache_only:
            return scratch.o_out if out is None else out

        # 4. Strided Q RMSNorm(2048) (zero-copy) + q_b_proj -> [M, 64, 256]
        glm54_rms_norm_into(qkv_view[:, : c.q_lora_rank], weights.q_norm, scratch.q_normed, eps=c.rms_norm_eps)
        run_linear_into(
            scratch.q_normed,
            weights.q_b,
            scratch.q_b_out.view(m, c.num_attention_heads * c.qk_head_dim),
            act_q=scratch.mxfp8_act_q,
            act_sf=scratch.mxfp8_act_sf,
            out_pad_buf=scratch.mxfp8_out_pad,
            workspace=scratch.gemm_workspace,
        )

        # 5. Full indexer scoring + top-2048 selection (skipped on shared layers and Cycle 1)
        if weights.is_full_indexer and run_indexer and not is_cycle1:
            assert index_cache is not None and weights.idx_wq_b is not None and weights.idx_weights_proj is not None
            torch.matmul(scratch.q_normed, weights.idx_wq_b.T, out=scratch.idx_wq_out.view(m, -1))
            if weights.idx_weights_proj.dtype == torch.bfloat16:
                torch.matmul(hidden_normed, weights.idx_weights_proj.T, out=scratch.idx_raw_w_bf16)
                raw_w = scratch.idx_raw_w_bf16
            else:
                torch.matmul(hidden_normed.float(), weights.idx_weights_proj.T, out=scratch.idx_raw_w)
                raw_w = scratch.idx_raw_w
            glm54_indexer_q_mrope_hadamard_fp8_quant(
                scratch.idx_wq_out,
                raw_w,
                self.hadamard_128,
                positions,
                self.inv_freq,
                self.mrope_axes,
                scratch.idx_q_fp8,
                scratch.idx_w_folded,
            )
            self._score_and_select_topk(
                scratch,
                index_cache=index_cache,
                block_table=block_table,
                seq_lens=seq_lens,
                seq_positions=seq_positions,
                topk_out=topk_target,
                compute_idx_schedule=compute_idx_schedule,
            )

        # 6. Zero-alloc direct strided absorb BMM [64, M, 192] x w_uk [64, 192, 512] -> [64, M, 512] -> FP8 D576 pack
        torch.bmm(
            scratch.q_b_out[:, :, : c.qk_nope_head_dim].transpose(0, 1),
            weights.w_uk,
            out=scratch.q_abs.transpose(0, 1),
        )
        glm54_q_mrope_fp8_pack(
            scratch.q_abs,
            scratch.q_b_out[:, :, c.qk_nope_head_dim :],
            positions,
            self.inv_freq,
            self.mrope_axes,
            scratch.q_fp8,
        )

        # 7. Resolve physical KV indices from paged block_table
        if not reuse_phys_indices:
            glm54_logical_to_phys_indices(
                topk_target,
                block_table,
                requests,
                seq_positions,
                scratch.phys_indices,
                scratch.phys_lengths,
                page_size=PAGE_TOKENS,
                use_dense_prefix=True,
            )
        phys_idx = scratch.phys_indices
        phys_len = scratch.phys_lengths

        # 8. Sparse MLA attention (single-bank Cycle-0/prelude/coda/MTP OR dual-bank Cycle-1 SWA)
        q_in = scratch.q_fp8 if self.packed else scratch.q_fp8.view(1, 1, c.num_attention_heads, KV_ROW_BYTES)
        att_view = scratch.attn_out if self.packed else scratch.attn_out.view(1, 1, c.num_attention_heads, c.kv_lora_rank)
        qo_ptr = scratch.qo_indptr if self.packed else None
        if not is_cycle1:
            self.single_wrapper.run(
                q_in,
                kv_cache,
                phys_idx,
                phys_len,
                qo_indptr=qo_ptr,
                out=att_view,
                validate=False,
            )
        else:
            extra_bank = (
                scratch.c1_prefill_slab.view(-1, 1, KV_ROW_BYTES)
                if (self.is_prefill and scratch.c1_prefill_slab is not None)
                else cycle1_ring.view(-1, 1, KV_ROW_BYTES)
            )
            self.dual_wrapper.run(
                q_in,
                kv_cache,
                phys_idx,
                phys_len,
                extra_kv_cache=extra_bank,
                extra_indices=scratch.c1_extra_indices,
                extra_lengths=scratch.c1_extra_lengths,
                qo_indptr=qo_ptr,
                out=att_view,
                validate=False,
            )

        # 9. Zero-alloc direct strided expand BMM [64, M, 512] x w_uv [64, 512, 256] -> [64, M, 256] + o_proj -> [M, 6144]
        torch.bmm(
            scratch.attn_out.transpose(0, 1),
            weights.w_uv,
            out=scratch.expanded.transpose(0, 1),
        )
        target_out = scratch.o_out if out is None else out
        run_linear_into(
            scratch.expanded.view(m, c.num_attention_heads * c.v_head_dim),
            weights.o_proj,
            target_out,
            act_q=scratch.mxfp8_act_q,
            act_sf=scratch.mxfp8_act_sf,
            out_pad_buf=scratch.mxfp8_out_pad,
            workspace=scratch.gemm_workspace,
        )
        return target_out

    def _score_and_select_topk(
        self,
        scratch: Glm54MlaScratch,
        *,
        index_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_positions: torch.Tensor,
        topk_out: torch.Tensor,
        compute_idx_schedule: bool = True,
    ) -> None:
        """Zero-alloc GPU-scheduled ``fp8_paged_mqa_logits`` + ``top_k_varlen`` (virtual-batch chunked in prefill)."""
        c = self.config
        m = self.num_tokens
        max_cols = int(scratch.idx_logits.shape[1])
        num_pages = int(index_cache.shape[0])
        kv_view = index_cache.view(num_pages, PAGE_TOKENS, 1, 132)
        _compute_row_lens_kernel[(triton.cdiv(m, 128),)](
            seq_positions,
            scratch.idx_row_lens,
            m,
            MAX_LEN=min(int(scratch.max_seq_len), 1_048_576) if self._prefill_scorer is not None else max_cols,
            num_warps=4,
        )
        if self._prefill_scorer is not None:
            self._prefill_scorer.score_and_topk(
                q_fp8=scratch.idx_q_fp8,
                w_fp32=scratch.idx_w_folded,
                row_lengths=scratch.idx_row_lens,
                block_table=block_table[:1],
                index_cache=index_cache,
                topk_out=topk_out,
                compute_schedule=compute_idx_schedule,
            )
            return
        ws = {"gvr2_workspace": scratch.idx_gvr2_ws}

        if not self.is_prefill:
            batch = int(block_table.shape[0])
            next_n = m // batch if (batch > 0 and m % batch == 0) else m
            if next_n > 8 or next_n * batch != m:
                batch = 1
                next_n = min(m, 8)
            if batch * next_n == m:
                if compute_idx_schedule:
                    flashinfer.compute_paged_mqa_logits_schedule(
                        seq_lens[:batch], self.device, next_n=next_n, variant="fp8", use_gpu_kernel=True, out=scratch.idx_schedule
                    )
                flashinfer.fp8_paged_mqa_logits(
                    scratch.idx_q_fp8.view(batch, next_n, c.index_n_heads, c.index_head_dim),
                    kv_view,
                    scratch.idx_w_folded,
                    block_table[:batch],
                    seq_lens[:batch],
                    max_cols,
                    schedule_meta=scratch.idx_schedule,
                    output_dtype=torch.float32,
                    out=scratch.idx_logits[:m],
                )
                flashinfer.top_k_varlen(
                    scratch.idx_logits[:m],
                    scratch.idx_row_lens,
                    c.index_topk,
                    out_indices=topk_out,
                    workspace=ws,
                )
                return

        # Tiled single-request scoring in 8-token slices (H=32 -> 8 * 32 = 256 UMMA cap)
        tile_n = min(m, int(scratch.idx_logits.shape[0]), 8)
        for start in range(0, m, tile_n):
            end = min(start + tile_n, m)
            cur_n = end - start
            # Causal end for this tile = seq_positions[end - 1] + 1 (or seq_lens[0] clamped)
            scratch.idx_tile_seq_lens.copy_(scratch.idx_row_lens[end - 1 : end])
            flashinfer.compute_paged_mqa_logits_schedule(
                scratch.idx_tile_seq_lens,
                self.device,
                next_n=cur_n,
                variant="fp8",
                use_gpu_kernel=True,
                out=scratch.idx_schedule,
            )
            flashinfer.fp8_paged_mqa_logits(
                scratch.idx_q_fp8[start:end].view(1, cur_n, c.index_n_heads, c.index_head_dim),
                kv_view,
                scratch.idx_w_folded[start:end],
                block_table[:1],
                scratch.idx_tile_seq_lens,
                max_cols,
                schedule_meta=scratch.idx_schedule,
                output_dtype=torch.float32,
                out=scratch.idx_logits[:cur_n],
            )
            flashinfer.top_k_varlen(
                scratch.idx_logits[:cur_n],
                scratch.idx_row_lens[start:end],
                c.index_topk,
                out_indices=topk_out[start:end],
                workspace=ws,
            )
