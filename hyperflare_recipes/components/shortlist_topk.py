# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-pass two-stage Triton packed top-k for DFlash2 vocabulary shortlists."""

import torch
import triton
import triton.language as tl
from b12x._lib.utils.device import get_active_sm_count
from triton.language.extra.cuda import libdevice

_MAX_TOP_K = 32
_MAX_STAGE2_CANDS = 2048
_MAX_CHUNK_ELEMS = 65536
_U32_PAD_MAX = tl.constexpr(0xFFFFFFFF)

# Single-warp Stage 1 CTAs (_topk_stage1 / _topk_lse_stage1) fit up to 24 CTAs/SM
# per resident wave on SM120/SM121 (32 CTAs/SM on SM103). On GPUs or Green Context
# partitions below 160 active SMs:
#   - Use the 4-warp 4096-element single-tile path only when its grid has fewer
#     than 2 CTAs/SM (where 1-warp CTAs would under-fill SM sub-partitions).
#   - Coalesce streaming chunks toward a 10 CTAs/SM floor when the compacted grid
#     stays inside one 24-CTA/SM resident wave, avoiding both multi-wave
#     serialization and partial-second-wave tails.
# Devices with >= 160 active SMs (SM103/SM120) retain the exact 2800-CTA schedule.
_STAGE1_FOUR_WARP_CTAS_PER_SM = 2
_STAGE1_CTAS_PER_SM = 10
_STAGE1_WAVE_CTAS_PER_SM = 24
_STAGE1_MAX_TARGET_CTAS = 2800
_STAGE1_LARGE_SM_FLOOR = 160


@torch.compiler.assume_constant_result
def _resolve_stage1_active_sms(device: torch.device, session=None) -> int | None:
    if device.type == "cuda":
        return int(get_active_sm_count(device))
    identity = getattr(session, "device_identity", None)
    sm_count = getattr(identity, "sm_count", None)
    if isinstance(sm_count, int) and not isinstance(sm_count, bool) and sm_count > 0:
        return int(sm_count)
    return None


def _plan_stage1(
    rows: int,
    local_vocab: int,
    top_k: int,
    *,
    active_sms: int | None = None,
) -> tuple[int, int, int, int]:
    """Choose Stage 1 tiling: ``(tile, tiles_per_chunk, num_chunks, num_warps)``."""
    if active_sms is not None and (
        isinstance(active_sms, bool) or not isinstance(active_sms, int) or active_sms <= 0
    ):
        raise ValueError(f"active_sms must be a positive integer, got {active_sms!r}")
    if local_vocab <= 2048:
        tile = max(64, triton.next_power_of_2(local_vocab))
        num_warps = 1 if tile <= 256 else (2 if tile <= 1024 else 4)
        return tile, 1, 1, num_warps
    chunks_4k = triton.cdiv(local_vocab, 4096)
    use_four_warp = rows <= 20 and chunks_4k * top_k <= _MAX_STAGE2_CANDS
    if active_sms is not None and active_sms < _STAGE1_LARGE_SM_FLOOR:
        use_four_warp = use_four_warp and rows * chunks_4k < active_sms * _STAGE1_FOUR_WARP_CTAS_PER_SM
    if use_four_warp:
        return 4096, 1, chunks_4k, 4
    tile, tpc = 512, 1
    while triton.cdiv(local_vocab, tile * tpc) * top_k > 1024 and tile * (tpc * 2) <= _MAX_CHUNK_ELEMS:
        tpc *= 2
    # Grow chunk length while total CTAs still fill the GPU (~16 single-warp CTAs per SM).
    while tile * (tpc * 2) <= _MAX_CHUNK_ELEMS:
        next_chunks = triton.cdiv(local_vocab, tile * (tpc * 2))
        if next_chunks < 1 or rows * next_chunks < _STAGE1_MAX_TARGET_CTAS:
            break
        tpc *= 2
    if active_sms is not None and active_sms < _STAGE1_LARGE_SM_FLOOR:
        target_ctas = active_sms * _STAGE1_CTAS_PER_SM
        compact_tpc = tpc
        while tile * (compact_tpc * 2) <= _MAX_CHUNK_ELEMS:
            next_chunks = triton.cdiv(local_vocab, tile * (compact_tpc * 2))
            if next_chunks < 1 or rows * next_chunks < target_ctas:
                break
            compact_tpc *= 2
        compact_chunks = triton.cdiv(local_vocab, tile * compact_tpc)
        if rows * compact_chunks <= active_sms * _STAGE1_WAVE_CTAS_PER_SM:
            tpc = compact_tpc
    return tile, tpc, triton.cdiv(local_vocab, tile * tpc), 1


def _stage2_launch_config(total_cands: int, k_pad: int) -> tuple[int, int]:
    block = max(32, k_pad, triton.next_power_of_2(total_cands))
    return block, 2 if block <= 256 else (4 if block <= 1024 else 8)


@triton.jit
def _bf16_u16_to_ord(u16):
    """Map raw BF16 bits to a monotonic uint16 key with +-NaN > +inf and -0.0 == +0.0."""
    is_nan = (u16 & 0x7FFF) > 0x7F80
    is_neg = (u16 & 0x8000) != 0
    is_neg_zero = u16 == 0x8000
    ord_val = tl.where(is_neg, u16 ^ 0xFFFF, u16 ^ 0x8000)
    ord_val = tl.where(is_neg_zero, 0x8000, ord_val)
    return tl.where(is_nan, 0xFFFF, ord_val)


@triton.jit
def _ord_u16_to_bf16_u16(ord_u16):
    """Invert _bf16_u16_to_ord (mapping 0xFFFF back to canonical quiet NaN 0x7FC0)."""
    raw = tl.where(ord_u16 >= 0x8000, ord_u16 ^ 0x8000, ord_u16 ^ 0xFFFF)
    return tl.where(ord_u16 == 0xFFFF, 0x7FC0, raw).to(tl.uint16)


@triton.jit
def f32_u32_to_ord(u32):
    """Map raw FP32 bits to a monotonic uint32 key with +-NaN > +inf and -0.0 == +0.0."""
    is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
    is_neg = (u32 & 0x80000000) != 0
    is_neg_zero = u32 == 0x80000000
    ord_val = tl.where(is_neg, u32 ^ 0xFFFFFFFF, u32 ^ 0x80000000)
    ord_val = tl.where(is_neg_zero, 0x80000000, ord_val)
    return tl.where(is_nan, 0xFFFFFFFF, ord_val)


_f32_u32_to_ord = f32_u32_to_ord


@triton.jit
def _ord_u32_to_f32_u32(ord_u32):
    """Invert _f32_u32_to_ord (mapping 0xFFFFFFFF back to canonical quiet NaN 0x7FC00000)."""
    raw = tl.where((ord_u32 & 0x80000000) != 0, ord_u32 ^ 0x80000000, ord_u32 ^ 0xFFFFFFFF)
    return tl.where(ord_u32 == 0xFFFFFFFF, 0x7FC00000, raw).to(tl.uint32)


@triton.jit
def _topk_stage1(
    Logits, VocabOffset, OutKeys,
    LS: tl.constexpr, LOCAL_VOCAB: tl.constexpr, VOCAB_SIZE: tl.constexpr,
    K: tl.constexpr, K_PAD: tl.constexpr,
    TILE: tl.constexpr, TILES_PER_CHUNK: tl.constexpr, NUM_CHUNKS: tl.constexpr,
    PADDED: tl.constexpr,
):
    """Extract top-K packed keys from one chunk of a BF16 logit row using chunk-local uint32 keys."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    chunk_base = chunk * (TILES_PER_CHUNK * TILE)
    logit_base = row.to(tl.int64) * LS
    if PADDED:
        vocab_off = tl.load(VocabOffset).to(tl.int32)
    offs = tl.arange(0, TILE)
    k_offs = tl.arange(0, K_PAD)

    # Active slots 0..K-1 start at 0 sentinel; inactive lanes hold UINT32_MAX so tl.min ignores them.
    top_u32 = tl.where(k_offs < K, tl.zeros((K_PAD,), dtype=tl.uint32), tl.full((K_PAD,), _U32_PAD_MAX, dtype=tl.uint32))
    min_u32 = tl.full((), 0, dtype=tl.uint32)
    min_ord = tl.full((), 0, dtype=tl.uint32)

    for t in range(TILES_PER_CHUNK):
        in_chunk = t * TILE + offs
        cols = chunk_base + in_chunk
        in_local = cols < LOCAL_VOCAB
        raw_u16 = tl.load(
            Logits + logit_base + cols, mask=in_local, other=0, eviction_policy="evict_first",
        ).to(tl.uint16, bitcast=True)
        if PADDED:
            # Keep padded in-local columns as -inf (ord 0x007F > 0) so small shards still emit K distinct IDs.
            raw_u16 = tl.where((cols + vocab_off) < VOCAB_SIZE, raw_u16, 0xFF80)
        ord_u32 = tl.where(in_local, _bf16_u16_to_ord(raw_u16).to(tl.uint32), 0)
        if t == 0:
            packed = tl.where(in_local, (ord_u32 << 16) | (0xFFFF ^ in_chunk.to(tl.uint32)), 0)
            for k_idx in range(K):
                best = tl.max(packed, axis=0)
                packed = tl.where(packed == best, 0, packed)
                top_u32 = tl.where(k_offs == k_idx, best, top_u32)
            if TILES_PER_CHUNK > 1:
                min_u32 = tl.min(top_u32, axis=0)
                min_ord = min_u32 >> 16
        else:
            # Strictly increasing chunk offsets mean ties at min_ord cannot beat min_u32, and all K entries
            # in top_u32 have unique low-16-bit offsets so replacing top_u32 == min_u32 updates one slot.
            if tl.max(ord_u32, axis=0) > min_ord:
                packed = tl.where(ord_u32 > min_ord, (ord_u32 << 16) | (0xFFFF ^ in_chunk.to(tl.uint32)), 0)
                best = tl.max(packed, axis=0)
                while best > min_u32:
                    top_u32 = tl.where(top_u32 == min_u32, best, top_u32)
                    min_u32 = tl.min(top_u32, axis=0)
                    packed = tl.where(packed == best, 0, packed)
                    best = tl.max(packed, axis=0)
                min_ord = min_u32 >> 16

    is_valid = (k_offs < K) & (top_u32 != 0)
    win_ord = (top_u32 >> 16) & 0xFFFF
    win_col = chunk_base + (0xFFFF ^ (top_u32 & 0xFFFF)).to(tl.int32)
    key64 = tl.where(is_valid, (win_ord.to(tl.int64) << 31) | (0x7FFFFFFF - win_col).to(tl.int64), -1)
    out_base = (row.to(tl.int64) * NUM_CHUNKS + chunk) * K
    tl.store(OutKeys + out_base + k_offs, key64, mask=k_offs < K)


@triton.jit
def _topk_stage2(
    InKeys, VocabOffset, OutA, OutB,
    TOTAL_CANDS: tl.constexpr, BLOCK_S2: tl.constexpr,
    K: tl.constexpr, K_PAD: tl.constexpr, VOCAB_SIZE: tl.constexpr, WORDS_PER_RANK: tl.constexpr,
    MULTIPLIER: tl.constexpr, SOFTCAP: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr, PADDED: tl.constexpr, PACK: tl.constexpr,
):
    """Merge Stage 1 chunk keys into FP32 scores/int64 IDs (PACK=False) or an int32 gather packet (PACK=True)."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S2)
    keys = tl.load(InKeys + row.to(tl.int64) * TOTAL_CANDS + offs, mask=offs < TOTAL_CANDS, other=-1)
    top_keys = tl.topk(keys, K_PAD, descending=True)

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < K
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    win_ord = ((top_keys >> 31) & 0xFFFF).to(tl.uint16)
    global_id = (0x7FFFFFFF - (top_keys & 0x7FFFFFFF)).to(tl.int32) + vocab_off
    val_f32 = _ord_u16_to_bf16_u16(win_ord).to(tl.bfloat16, bitcast=True).to(tl.float32) * MULTIPLIER
    if HAS_SOFTCAP:
        val_f32 = libdevice.tanh(val_f32 / SOFTCAP) * SOFTCAP
        if PADDED:
            val_f32 = tl.where(global_id < VOCAB_SIZE, val_f32, float("-inf"))

    if PACK:
        out_base = row.to(tl.int64) * WORDS_PER_RANK
        tl.store(OutA + out_base + k_offs, val_f32.to(tl.int32, bitcast=True), mask=k_mask)
        tl.store(OutA + out_base + K + k_offs, global_id, mask=k_mask)
        if WORDS_PER_RANK > 2 * K:
            pad_idx = 2 * K + offs
            tl.store(OutA + out_base + pad_idx, tl.zeros((BLOCK_S2,), dtype=tl.int32), mask=pad_idx < WORDS_PER_RANK)
    else:
        out_base = row.to(tl.int64) * K
        tl.store(OutA + out_base + k_offs, val_f32, mask=k_mask)
        tl.store(OutB + out_base + k_offs, global_id.to(tl.int64), mask=k_mask)


@triton.jit
def _topk_merge_gathered(
    GatheredI32, OutUnary, OutIds,
    GS: tl.constexpr, WORLD_SIZE: tl.constexpr, WORDS_PER_RANK: tl.constexpr,
    K: tl.constexpr, K_PAD: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """Single-CTA merge of all-gathered per-rank FP32 score/ID shortlist packets."""
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK_M)
    valid = idx < (WORLD_SIZE * K)
    rank_base = row.to(tl.int64) * GS + (idx // K) * WORDS_PER_RANK
    slot_idx = idx % K
    val_u32 = tl.load(GatheredI32 + rank_base + slot_idx, mask=valid, other=0).to(tl.uint32, bitcast=True)
    gid = tl.load(GatheredI32 + rank_base + K + slot_idx, mask=valid, other=0).to(tl.int32)
    ord_u32 = _f32_u32_to_ord(val_u32)
    # 32-bit ordered FP32 key + 31-bit descending global ID fits in 63 bits (bit 63 = 0 > -1 sentinel).
    keys = tl.where(valid, (ord_u32.to(tl.int64) << 31) | (0x7FFFFFFF - gid).to(tl.int64), -1)
    top_keys = tl.topk(keys, K_PAD, descending=True)

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < K
    win_ord = ((top_keys >> 31) & 0xFFFFFFFF).to(tl.uint32)
    win_gid = (0x7FFFFFFF - (top_keys & 0x7FFFFFFF)).to(tl.int32)
    out_base = row.to(tl.int64) * K
    tl.store(OutUnary + out_base + k_offs, _ord_u32_to_f32_u32(win_ord).to(tl.float32, bitcast=True), mask=k_mask)
    tl.store(OutIds + out_base + k_offs, win_gid.to(tl.int64), mask=k_mask)


@triton.jit
def _topk_lse_stage1(
    Logits, VocabOffset, OutKeys, OutChunkMax, OutChunkSum,
    LS: tl.constexpr, LOCAL_VOCAB: tl.constexpr, VOCAB_SIZE: tl.constexpr,
    K: tl.constexpr, K_PAD: tl.constexpr,
    TILE: tl.constexpr, TILES_PER_CHUNK: tl.constexpr, NUM_CHUNKS: tl.constexpr,
    PADDED: tl.constexpr,
):
    """Extract top-K keys and chunk log-sum-exp statistics in one pass over BF16 logits."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    chunk_base = chunk * (TILES_PER_CHUNK * TILE)
    logit_base = row.to(tl.int64) * LS
    if PADDED:
        vocab_off = tl.load(VocabOffset).to(tl.int32)
    offs = tl.arange(0, TILE)
    k_offs = tl.arange(0, K_PAD)

    top_u32 = tl.where(k_offs < K, tl.zeros((K_PAD,), dtype=tl.uint32), tl.full((K_PAD,), _U32_PAD_MAX, dtype=tl.uint32))
    min_u32 = tl.full((), 0, dtype=tl.uint32)
    min_ord = tl.full((), 0, dtype=tl.uint32)
    chunk_max = tl.full((), float("-inf"), dtype=tl.float32)
    chunk_sum = tl.full((), 0.0, dtype=tl.float32)

    for t in range(TILES_PER_CHUNK):
        in_chunk = t * TILE + offs
        cols = chunk_base + in_chunk
        in_local = cols < LOCAL_VOCAB
        raw_u16 = tl.load(
            Logits + logit_base + cols, mask=in_local, other=0, eviction_policy="evict_first",
        ).to(tl.uint16, bitcast=True)
        if PADDED:
            valid_col = in_local & ((cols + vocab_off) < VOCAB_SIZE)
            raw_u16 = tl.where((cols + vocab_off) < VOCAB_SIZE, raw_u16, 0xFF80)
        else:
            valid_col = in_local

        val_f32 = tl.where(valid_col, raw_u16.to(tl.bfloat16, bitcast=True).to(tl.float32), float("-inf"))
        tile_max = tl.max(val_f32, axis=0)
        new_max = tl.maximum(chunk_max, tile_max)
        safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
        rescale = tl.where(chunk_max == float("-inf"), 0.0, tl.exp(chunk_max - safe_max))
        chunk_sum = chunk_sum * rescale + tl.sum(tl.where(valid_col, tl.exp(val_f32 - safe_max), 0.0), axis=0)
        chunk_max = new_max

        ord_u32 = tl.where(in_local, _bf16_u16_to_ord(raw_u16).to(tl.uint32), 0)
        if t == 0:
            packed = tl.where(in_local, (ord_u32 << 16) | (0xFFFF ^ in_chunk.to(tl.uint32)), 0)
            for k_idx in range(K):
                best = tl.max(packed, axis=0)
                packed = tl.where(packed == best, 0, packed)
                top_u32 = tl.where(k_offs == k_idx, best, top_u32)
            if TILES_PER_CHUNK > 1:
                min_u32 = tl.min(top_u32, axis=0)
                min_ord = min_u32 >> 16
        else:
            if tl.max(ord_u32, axis=0) > min_ord:
                packed = tl.where(ord_u32 > min_ord, (ord_u32 << 16) | (0xFFFF ^ in_chunk.to(tl.uint32)), 0)
                best = tl.max(packed, axis=0)
                while best > min_u32:
                    top_u32 = tl.where(top_u32 == min_u32, best, top_u32)
                    min_u32 = tl.min(top_u32, axis=0)
                    packed = tl.where(packed == best, 0, packed)
                    best = tl.max(packed, axis=0)
                min_ord = min_u32 >> 16

    is_valid = (k_offs < K) & (top_u32 != 0)
    win_ord = (top_u32 >> 16) & 0xFFFF
    win_col = chunk_base + (0xFFFF ^ (top_u32 & 0xFFFF)).to(tl.int32)
    key64 = tl.where(is_valid, (win_ord.to(tl.int64) << 31) | (0x7FFFFFFF - win_col).to(tl.int64), -1)
    chunk_idx = row.to(tl.int64) * NUM_CHUNKS + chunk
    tl.store(OutKeys + chunk_idx * K + k_offs, key64, mask=k_offs < K)
    tl.store(OutChunkMax + chunk_idx, chunk_max)
    tl.store(OutChunkSum + chunk_idx, chunk_sum)


@triton.jit
def _topk_lse_stage2(
    InKeys, InChunkMax, InChunkSum, VocabOffset, OutUnary, OutIds, OutLogp,
    TOTAL_CANDS: tl.constexpr, NUM_CHUNKS: tl.constexpr,
    BLOCK_S2: tl.constexpr, BLOCK_C: tl.constexpr,
    K: tl.constexpr, K_PAD: tl.constexpr,
):
    """Merge Stage 1 chunk top-K keys and log-sum-exp statistics into unary, IDs, and log-probs."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S2)
    keys = tl.load(InKeys + row.to(tl.int64) * TOTAL_CANDS + offs, mask=offs < TOTAL_CANDS, other=-1)
    top_keys = tl.topk(keys, K_PAD, descending=True)

    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < NUM_CHUNKS
    c_base = row.to(tl.int64) * NUM_CHUNKS + c_offs
    c_max = tl.load(InChunkMax + c_base, mask=c_mask, other=float("-inf"))
    c_sum = tl.load(InChunkSum + c_base, mask=c_mask, other=0.0)
    row_max = tl.max(c_max, axis=0)
    safe_row_max = tl.where(row_max == float("-inf"), 0.0, row_max)
    row_sum = tl.sum(tl.where(c_mask & (c_max != float("-inf")), c_sum * tl.exp(c_max - safe_row_max), 0.0), axis=0)
    row_lse = tl.where(row_max == float("-inf"), float("-inf"), row_max + tl.log(row_sum))

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < K
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    win_ord = ((top_keys >> 31) & 0xFFFF).to(tl.uint16)
    global_id = (0x7FFFFFFF - (top_keys & 0x7FFFFFFF)).to(tl.int32) + vocab_off
    val_f32 = _ord_u16_to_bf16_u16(win_ord).to(tl.bfloat16, bitcast=True).to(tl.float32)

    out_base = row.to(tl.int64) * K
    tl.store(OutUnary + out_base + k_offs, val_f32, mask=k_mask)
    tl.store(OutIds + out_base + k_offs, global_id.to(tl.int64), mask=k_mask)
    tl.store(OutLogp + out_base + k_offs, val_f32 - row_lse, mask=k_mask)


def can_shortlist_topk(
    local_logits: torch.Tensor,
    vocab_offset: torch.Tensor | None,
    *,
    top_k: int,
    vocabulary_size: int,
    world_size: int,
    shortlist_cols: int = 0,
) -> bool:
    if (not local_logits.is_cuda or local_logits.dtype != torch.bfloat16
            or local_logits.ndim != 2 or local_logits.stride(1) != 1
            or local_logits.shape[0] <= 0 or local_logits.shape[1] < top_k
            or not 1 <= top_k <= _MAX_TOP_K
            or local_logits.shape[1] > (_MAX_STAGE2_CANDS // top_k) * _MAX_CHUNK_ELEMS
            or vocab_offset is None or not vocab_offset.is_cuda
            or vocab_offset.device != local_logits.device
            or vocab_offset.dtype != torch.int32 or vocab_offset.numel() != 1
            or vocabulary_size <= 0 or local_logits.shape[1] * world_size >= 2**31):
        return False
    if shortlist_cols > 0:
        words_per_rank = shortlist_cols // 2
        if shortlist_cols % 2 != 0 or words_per_rank < 2 * top_k or world_size * top_k > _MAX_STAGE2_CANDS:
            return False
    return True


def _run_two_stage(
    local_logits: torch.Tensor,
    vocab_offset: torch.Tensor,
    *,
    top_k: int,
    vocabulary_size: int,
    multiplier: float,
    softcap: float | None,
    padded: bool,
    words_per_rank: int = 0,
):
    rows, local_vocab = local_logits.shape
    active_sms = _resolve_stage1_active_sms(local_logits.device)
    tile, tpc, num_chunks, num_warps = _plan_stage1(
        rows, local_vocab, top_k, active_sms=active_sms,
    )
    k_pad = max(2, triton.next_power_of_2(top_k))
    total_cands = num_chunks * top_k
    stage1_keys = torch.empty((rows, total_cands), dtype=torch.int64, device=local_logits.device)
    torch.library.wrap_triton(_topk_stage1)[(rows, num_chunks)](
        local_logits, vocab_offset, stage1_keys,
        local_logits.stride(0), local_vocab, vocabulary_size,
        top_k, k_pad, tile, tpc, num_chunks, padded,
        num_warps=num_warps,
    )
    pack = words_per_rank > 0
    block_s2, nw_s2 = _stage2_launch_config(max(total_cands, words_per_rank), k_pad)
    has_softcap = softcap is not None
    softcap_val = float(softcap) if has_softcap else 1.0
    if pack:
        out_a = torch.empty((rows, words_per_rank), dtype=torch.int32, device=local_logits.device)
        out_b = torch.empty((0,), dtype=torch.int64, device=local_logits.device)
    else:
        out_a = torch.empty((rows, top_k), dtype=torch.float32, device=local_logits.device)
        out_b = torch.empty((rows, top_k), dtype=torch.int64, device=local_logits.device)
    torch.library.wrap_triton(_topk_stage2)[(rows,)](
        stage1_keys, vocab_offset, out_a, out_b,
        total_cands, block_s2, top_k, k_pad, vocabulary_size, words_per_rank,
        float(multiplier), softcap_val, has_softcap, padded, pack,
        num_warps=nw_s2,
    )
    return out_a.view(torch.bfloat16) if pack else (out_a, out_b)


def shortlist_topk(
    local_logits: torch.Tensor,
    vocab_offset: torch.Tensor,
    *,
    top_k: int,
    vocabulary_size: int,
    multiplier: float,
    softcap: float | None,
    padded: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass two-stage top-k returning FP32 unary scores [M, top_k] and int64 IDs [M, top_k]."""
    return _run_two_stage(
        local_logits, vocab_offset, top_k=top_k, vocabulary_size=vocabulary_size,
        multiplier=multiplier, softcap=softcap, padded=padded,
    )


def shortlist_topk_pack(
    local_logits: torch.Tensor,
    vocab_offset: torch.Tensor,
    *,
    top_k: int,
    vocabulary_size: int,
    multiplier: float,
    softcap: float | None,
    padded: bool,
    shortlist_cols: int,
) -> torch.Tensor:
    """Single-pass two-stage top-k packed directly into the BF16-viewed int32 all-gather packet."""
    return _run_two_stage(
        local_logits, vocab_offset, top_k=top_k, vocabulary_size=vocabulary_size,
        multiplier=multiplier, softcap=softcap, padded=padded, words_per_rank=shortlist_cols // 2,
    )


def shortlist_topk_merge(
    gathered: torch.Tensor,
    *,
    top_k: int,
    world_size: int,
    shortlist_cols: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-CTA merge over all-gathered per-rank shortlist packets."""
    rows = gathered.shape[0]
    k_pad = max(2, triton.next_power_of_2(top_k))
    gathered_i32 = gathered.view(torch.int32)
    block_m, num_warps = _stage2_launch_config(world_size * top_k, k_pad)
    out_unary = torch.empty((rows, top_k), dtype=torch.float32, device=gathered.device)
    out_ids = torch.empty((rows, top_k), dtype=torch.int64, device=gathered.device)
    torch.library.wrap_triton(_topk_merge_gathered)[(rows,)](
        gathered_i32, out_unary, out_ids,
        gathered_i32.stride(0), world_size, shortlist_cols // 2, top_k, k_pad, block_m,
        num_warps=num_warps,
    )
    return out_unary, out_ids


def shortlist_topk_logprobs(
    logits: torch.Tensor,
    vocab_offset: torch.Tensor,
    *,
    top_k: int,
    vocabulary_size: int,
    padded: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass two-stage BF16 top-k + log-sum-exp returning FP32 unary, int64 IDs, and FP32 log-probs."""
    rows, local_vocab = logits.shape
    active_sms = _resolve_stage1_active_sms(logits.device)
    tile, tpc, num_chunks, num_warps = _plan_stage1(
        rows, local_vocab, top_k, active_sms=active_sms,
    )
    k_pad = max(2, triton.next_power_of_2(top_k))
    total_cands = num_chunks * top_k
    stage1_keys = torch.empty((rows, total_cands), dtype=torch.int64, device=logits.device)
    stage1_max = torch.empty((rows, num_chunks), dtype=torch.float32, device=logits.device)
    stage1_sum = torch.empty((rows, num_chunks), dtype=torch.float32, device=logits.device)
    torch.library.wrap_triton(_topk_lse_stage1)[(rows, num_chunks)](
        logits, vocab_offset, stage1_keys, stage1_max, stage1_sum,
        logits.stride(0), local_vocab, vocabulary_size,
        top_k, k_pad, tile, tpc, num_chunks, padded,
        num_warps=num_warps,
    )
    block_s2, nw_s2 = _stage2_launch_config(total_cands, k_pad)
    block_c = max(32, triton.next_power_of_2(num_chunks))
    out_unary = torch.empty((rows, top_k), dtype=torch.float32, device=logits.device)
    out_ids = torch.empty((rows, top_k), dtype=torch.int64, device=logits.device)
    out_logp = torch.empty((rows, top_k), dtype=torch.float32, device=logits.device)
    torch.library.wrap_triton(_topk_lse_stage2)[(rows,)](
        stage1_keys, stage1_max, stage1_sum, vocab_offset, out_unary, out_ids, out_logp,
        total_cands, num_chunks, block_s2, block_c, top_k, k_pad,
        num_warps=nw_s2,
    )
    return out_unary, out_ids, out_logp
