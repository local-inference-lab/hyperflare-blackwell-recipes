# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Typed capability- and VRAM-driven policy for DeepSeek-V4.1 TP=3 and TP=4 serving.

Replaces ad-hoc ``FLARE_DS41_*`` environment variables with three
composable, frozen dataclasses grouped under :class:`DeepSeek41TP3Policy`:

- :class:`MemoryPlacementPolicy`: host-mapped tables/arenas, VRAM reclaim, VMM
  scratch-pool splitting, peer slabs, and zero-replication encoder attention.
- :class:`PrefillSchedulePolicy`: 2-microbatch row-sharded DMA prefill pipelining,
  peak-``pool0`` invariants (``<= 962 MiB`` at ``PREFILL=18432``), streamed sharded
  Engram, and staged compilation.
- :class:`DecodeFusionPolicy`: SM120 decode/verify graph catalog shaping, split-K
  ``mla_reduce_norm`` pinning, and decode side-stream overlaps.

All defaults are derived automatically from hardware/topology parameters
``(world_size, prefill_chunk_size, row_shard_prefill, row_shard_attention,
resident_budget_bytes, ...)`` without requiring environment-variable sprawl.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar

# DeepSeek-V4.1 physical byte sizes for host-offload planner accounting.
EMBED_TOKENS_BYTES = 129_280 * 5120 * 2  # 1,323,827,200 B (~1.233 GiB BF16)
MARKOV_EMBED_BYTES = 129_280 * 256 * 2  # 66,191,360 B (~63.1 MiB BF16)
DRAFT_EXPERT_LAYERS, DRAFT_EXPERTS = 3, 128
DRAFT_EXPERT_VALUE_BYTES = 3 * 5120 * 2304 // 2  # 17,694,720 B of MXFP4 values; scales stay on the GPU
VISION_TOWER_BYTES = 970_506_240  # ~925.5 MiB BF16 (32 ViT blocks + patch + norm + aligner)
VISION_ARENA_BYTES = 4 * 4096 * 5120 * 2  # 167,772,160 B (160 MiB at max_images=4)
ENGRAM_STAGING_BYTES = 77_856_768  # ~74.25 MiB per rank across L1 + L14

# Pinned SM120 decode qkv_a / q_b / norm plan thresholds and defaults.
PIN_SMALL_ROWS = 8
PIN_MID_QKV_ROWS = 96

PIN_SMALL_QPROJ: dict[str, dict[str, Any]] = {
    "qkv_a": {
        "backend": "cutedsl",
        "tile_m": 32,
        "tile_n": 64,
        "tile_k": 128,
        "load_path": "tma",
        "swap_ab": False,
        "split_k_slices": 5,
        "large_m_unroll": True,
        "target_occupancy": None,
        "programmatic_serialization": True,
        "evict_first": False,
    },
    "q_b": {
        "backend": "cutedsl",
        "tile_m": 16,
        "tile_n": 128,
        "tile_k": 128,
        "load_path": "tma",
        "swap_ab": False,
        "split_k_slices": 1,
        "large_m_unroll": False,
        "target_occupancy": None,
        "programmatic_serialization": True,
        "evict_first": False,
    },
    "norm": {"programmatic_serialization": True},
}

PIN_MID_QKV_NORM: dict[str, dict[str, Any]] = {
    "qkv_a": {
        "backend": "cutedsl",
        "tile_m": 32,
        "tile_n": 64,
        "tile_k": 128,
        "load_path": "tma",
        "swap_ab": False,
        "split_k_slices": 5,
        "large_m_unroll": True,
        "target_occupancy": None,
        "programmatic_serialization": True,
        "evict_first": False,
    },
    "q_b": {
        "backend": "cutedsl",
        "tile_m": 32,
        "tile_n": 128,
        "tile_k": 128,
        "load_path": "tma",
        "swap_ab": False,
        "split_k_slices": 1,
        "large_m_unroll": False,
        "target_occupancy": None,
        "programmatic_serialization": True,
        "evict_first": False,
    },
    "norm": {"programmatic_serialization": True},
}

# Canonical prefill capacity ladders for 768-aligned TP=3 chunks.
# Every bucket must be a positive multiple of 64 (required by Helios catalog.rs).
# The 6144 ladder retains 512 and terminates at 6144; 7680+ ladders drop 512 so
# every capacity >= 512 stays on the 768-aligned DMA path and omit redundant
# intermediate buckets (2304, 6144, 9216, 15360) while retaining 8448, 12288,
# and 18432 for tail balancing.
_TP3_PREFILL_LADDERS: dict[int, tuple[int, ...]] = {
    6144: (64, 128, 256, 512, 768, 1536, 3072, 6144),
    7680: (64, 128, 256, 768, 1536, 3072, 4608, 7680),
    9216: (64, 128, 256, 768, 1536, 3072, 4608, 8448, 9216),
    12288: (64, 128, 256, 768, 1536, 3072, 4608, 8448, 12288),
    15360: (64, 128, 256, 768, 1536, 3072, 4608, 8448, 12288, 15360),
    18432: (64, 128, 256, 768, 1536, 3072, 4608, 8448, 12288, 18432),
}

# Default encoder-only skip-suffix capacities for TP=3 chunks.
SKIP_SUFFIX_DEFAULT: tuple[int, ...] = (3072, 3584, 4096)

TRELLISMX_DUO_LAYOUTS: tuple[str, ...] = ("local512",)


def default_tp3_prefill_ladder(chunk_size: int) -> tuple[int, ...] | None:
    """Return the compact prefill ladder for a TP=3 chunk size, or None for default ladder."""
    return _TP3_PREFILL_LADDERS.get(int(chunk_size))


def default_tp3_skip_suffix(
    chunk_size: int,
    prefill_graphs: tuple[int, ...] | None = None,
) -> tuple[int, ...] | None:
    """Return the prefill capacities receiving an encoder-only twin for TP=3."""
    chunk = int(chunk_size)
    if chunk <= 128:
        return None
    if chunk in (9216, 12288, 15360, 18432):
        return (chunk,)
    if chunk == 7680:
        return (3072, 4608, 7680)
    if chunk == 3840:
        return (3072, 3584, 3840)
    if chunk == 4096:
        return SKIP_SUFFIX_DEFAULT
    if prefill_graphs is not None:
        selected = tuple(c for c in prefill_graphs if c >= 3072)
        return selected or (chunk,)
    return (chunk,) if chunk >= 3072 else None


def default_trellismx_prefill_ladder(
    chunk_size: int,
    *,
    world_size: int = 2,
) -> tuple[int, ...] | None:
    """Return the thinned prefill ladder for TrellisMX TP=1/TP=2, or None for default ladder."""
    chunk = int(chunk_size)
    if int(world_size) in (1, 2) and chunk == 8192:
        # Drop redundant intermediate 6144 bucket (4096 -> 8192 stays 2x).
        return (256, 512, 1024, 2048, 4096, 8192)
    return None


def default_trellismx_skip_suffix(
    chunk_size: int,
    *,
    world_size: int = 2,
) -> tuple[int, ...] | None:
    """Return encoder-only twin capacities for TrellisMX, dropping small duplicate terminal graphs."""
    chunk = int(chunk_size)
    if chunk < 3072:
        return None
    if int(world_size) in (1, 2):
        if chunk == 8192:
            return (4096, 8192)
        if chunk == 4096:
            return (3072, 4096)
    return (chunk,)


def _trellismx_host_staging_kwargs(
    *,
    use_dspark_markov: bool,
    use_vp: bool,
    shard_host_embed: bool,
    use_duo: bool,
) -> dict[str, Any]:
    """Shared host-staging and DUO layout fields for TrellisMX resident and offload policies."""
    return {
        "embed_host": True,
        "embed_rows": True,
        "host_embed_max_ctas": 128,
        "shard_host_embed": shard_host_embed,
        "vision_host": True,
        "vision_stage": True,
        "vision_stage_copy": "kernel",
        "vision_arena_host": True,
        "shared_vision_slab": True,
        "markov_embed_host": use_dspark_markov,
        "markov_stage_rows": use_dspark_markov and use_vp,
        "engram_staging_host": True,
        "admission_histogram_host": True,
        "engram_full_projection": not use_duo,
        "indexer_bench_mib": 32 if use_duo else 96,
    }


def compute_row_shard_splits(
    half_tokens: int,
    world: int,
    weights: tuple[int, ...] | None = None,
    *,
    align: int = 128,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Compute ``(rank_row_splits, rank_row_offsets)`` partitioning ``half_tokens`` across ``world`` ranks.

    Every rank receives a positive multiple of ``align`` (default 128) summing exactly to ``half_tokens``.
    When ``weights`` is ``None`` (or all weights are equal), returns the symmetric ``half_tokens // world``
    partition.
    """
    h = int(half_tokens)
    w = int(world)
    a = int(align)
    if w < 1 or h <= 0 or a <= 0:
        raise ValueError(f"invalid row-shard partition args: half_tokens={h}, world={w}, align={a}")
    if h % w != 0:
        raise ValueError(f"half_tokens={h} must be divisible by world={w}")
    if weights is None:
        s = h // w
        splits = (s,) * w
        offsets = tuple(r * s for r in range(w))
        return splits, offsets
    if len(weights) != w:
        raise ValueError(f"row_shard_weights length {len(weights)} does not match world_size={w}: {weights!r}")
    if any(val <= 0 for val in weights):
        raise ValueError(f"row_shard_weights must be positive: {weights!r}")
    if w == 1 or len(set(weights)) <= 1:
        s = h // w
        splits = (s,) * w
        offsets = tuple(r * s for r in range(w))
        return splits, offsets
    if h % a != 0 or h < w * a:
        s = h // w
        return (s,) * w, tuple(r * s for r in range(w))
    if sum(weights) == h and all(val >= a and val % a == 0 for val in weights):
        splits = tuple(int(val) for val in weights)
    else:
        total_blocks = h // a
        total_w = sum(weights)
        exact = [total_blocks * val / total_w for val in weights]
        blocks = [max(1, int(math.floor(x))) for x in exact]
        while sum(blocks) > total_blocks:
            idx = max((i for i in range(w) if blocks[i] > 1), key=lambda i: (blocks[i] - exact[i], i))
            blocks[idx] -= 1
        rem = total_blocks - sum(blocks)
        if rem > 0:
            order = sorted(range(w), key=lambda i: (exact[i] - blocks[i], weights[i], -i), reverse=True)
            for i in order[:rem]:
                blocks[i] += 1
        splits = tuple(b * a for b in blocks)
    offsets: list[int] = []
    cur = 0
    for s in splits:
        offsets.append(cur)
        cur += s
    assert cur == h, f"row-shard splits {splits} do not sum to half_tokens={h}"
    return splits, tuple(offsets)


@dataclass(frozen=True)
class MemoryPlacementPolicy:
    """Typed memory placement, host-offload, VRAM reclaim, and VMM pool policy."""

    # Host-mapped embedding table (-1.233 GiB/rank) via pure GPU Triton HostRowGather.
    embed_host: bool = False
    embed_rows: bool = False
    host_embed_max_ctas: int = 128
    shard_host_embed: bool = False

    # Host-mapped vision tower with per-block VRAM staging + host image feature arena.
    vision_host: bool = False
    vision_stage: bool = False
    vision_stage_copy: str = "kernel"
    vision_arena_host: bool = False
    shared_vision_slab: bool = False

    # Host-mapped DSpark Markov embedding (-63 MiB) with per-step VRAM row staging.
    markov_embed_host: bool = False
    markov_stage_rows: bool = False
    # Per DSpark layer, the routed experts kept in VRAM. The others are read from mapped host memory.
    # None keeps every expert in VRAM.
    draft_resident_experts: tuple[tuple[int, ...], ...] | None = None

    # Host-mapped Engram staging (-74 MiB) and admission histogram (-8 MiB).
    engram_staging_host: bool = False
    admission_histogram_host: bool = False

    # VRAM reclaim switches (~241 MiB/rank).
    share_engram_token_map: bool = False
    trim_vocab_gather: bool = False
    skip_draft_vocab_gather: bool = False
    share_vocab_columns: bool = False
    share_engram_residual: bool = False

    # Zero-replication encoder attention weight gather (-2.32 GiB/rank) & sharded Engram wkv (-206 MiB/rank).
    zero_rep_attention: bool = False
    rep_wob: bool = False
    engram_projection_gather: bool = False
    engram_full_projection: bool = True

    # Peer storage & VMM scratch-pool lifecycle.
    peer_slab: bool = False
    compact_oneshot: bool = False
    engram_single_chunk_decode: bool = False
    scratch_pool_split: int = 0
    examples_pool_flush_bytes: int = 0
    graph_overhead_bytes: int | None = None

    # Tight-VRAM TP=3 export safeguards (from cute-tp34 fixes).
    tight_vram_export: bool = False
    indexer_bench_mib: int = 96
    tuning_growth_mib: int | None = None
    compiler_worker_device_bytes: int | None = None
    unmap_dynamic_during_compile: bool = False

    def __post_init__(self) -> None:
        if self.vision_stage and not self.vision_host:
            object.__setattr__(self, "vision_host", True)
        if self.vision_stage_copy not in ("memcpy", "kernel"):
            raise ValueError(f"vision_stage_copy must be 'memcpy' or 'kernel', got {self.vision_stage_copy!r}")
        if self.markov_stage_rows and not self.markov_embed_host:
            raise ValueError("markov_stage_rows requires markov_embed_host=True")
        if self.draft_resident_experts is not None and (
            len(self.draft_resident_experts) != DRAFT_EXPERT_LAYERS
            or any(
                not kept or list(kept) != sorted(set(kept)) or kept[0] < 0 or kept[-1] >= DRAFT_EXPERTS
                for kept in self.draft_resident_experts
            )
        ):
            raise ValueError("draft_resident_experts requires ascending expert IDs for each DSpark layer")
        if self.embed_rows and not self.embed_host:
            raise ValueError("embed_rows requires embed_host=True")
        if self.shard_host_embed and not self.embed_rows:
            raise ValueError("shard_host_embed requires embed_rows=True")
        if self.host_embed_max_ctas <= 0:
            raise ValueError(f"host_embed_max_ctas must be positive, got {self.host_embed_max_ctas!r}")
        if self.scratch_pool_split not in (0, 8):
            raise ValueError(f"scratch_pool_split must be 0 or 8, got {self.scratch_pool_split!r}")
        if self.indexer_bench_mib <= 0:
            raise ValueError(f"indexer_bench_mib must be positive, got {self.indexer_bench_mib!r}")

    @property
    def draft_expert_host_bytes(self) -> int:
        """Bytes of DSpark expert values parked in mapped host RAM."""
        if self.draft_resident_experts is None:
            return 0
        resident = sum(map(len, self.draft_resident_experts))
        return (DRAFT_EXPERT_LAYERS * DRAFT_EXPERTS - resident) * DRAFT_EXPERT_VALUE_BYTES

    @property
    def host_offload_bytes(self) -> int:
        """Per-rank weight/arena bytes offloaded to mapped host RAM for planner accounting."""
        total = self.draft_expert_host_bytes
        if self.embed_host:
            total += EMBED_TOKENS_BYTES
        if self.markov_embed_host:
            total += MARKOV_EMBED_BYTES
        if self.vision_host or self.vision_stage:
            total += VISION_TOWER_BYTES
        if self.vision_arena_host:
            total += VISION_ARENA_BYTES
        return total

    def planner_host_offload_credit(
        self, world_size: int | None, *, per_rank_checkpoint_only: bool = False
    ) -> int:
        """Return per-rank planner weight credit for host-parked tensors."""
        if per_rank_checkpoint_only and world_size is not None:
            # base_weights_bytes() divides checkpoint device_bytes by world_size; credit
            # only the parked checkpoint share per rank (excluding runtime vision arena).
            checkpoint_bytes = self.host_offload_bytes - (VISION_ARENA_BYTES if self.vision_arena_host else 0)
            return checkpoint_bytes // world_size
        return self.host_offload_bytes


@dataclass(frozen=True)
class PrefillSchedulePolicy:
    """Typed 2-microbatch row-sharded prefill, weight-gather, peak-pool0, and Engram policy."""

    # DMA & packed-prefill shaping.
    prefill_dma: bool = False
    rs_only_dma: bool = False
    half_slot_prefill_ar: bool = False
    chunked_live_rows_ar: bool = False
    share_kv_on_prefill: bool = False
    non_ar_packed_prefill_max_tokens: int = 1024
    prefill_graphs: tuple[int, ...] | None = None
    prefill_skip_suffix: tuple[int, ...] | None = None

    # Zero-rep attention weight gather (components/weight_gather.py).
    weight_prepack: bool = False
    phased_wg_l1_19: bool = False
    asym_wg_dma: bool = False
    wg_segmented_dma: bool = False
    wg_scratch_views: bool = False
    wg_decouple_wob: bool = False
    wob_double_buf: bool = False
    vec_unpack_views3: bool = False
    wg_woa_views3: bool = False
    asym_wob_phased: bool = False
    direct_dst_wg: bool = False
    precompact_wob_mode: str = "off"
    unpack_evict_first: bool = False
    moe_reserve_sms: int | None = None

    # Peak-pool0 discipline (<= 962 MiB at PREFILL=18432).
    defer_qb_half_b: bool = False
    hide_wob_8k: bool = False
    hide_wob_max_h: int = 4224
    comp_views3: bool = False
    ffn_packed_views3: bool = False
    comp_pre_qb_half_b: bool = False

    # Prefill overlaps & scheduling.
    indexer_query_rows: int = 2048
    index_side_prefill: bool = False
    row_shard_index_overlap: bool = False
    prefill_shared_overlap: bool = False
    prefill_shared_preinit_scatter: bool = False
    prefill_strided_ffn_a: bool = False
    async_csf_decode: bool = False
    defer_cr_mlp1_mode: str = "off"  # "off" | "512" | "all"
    pace_cr_mlp1: bool = False
    defer_cr_mlp1_zero_copy: bool = False
    pace_comp_crmlp1: bool = False
    defer_ffna_behind_kvb: bool = False
    comp_early_kva: bool = False
    boundary_pace_mlp1: bool = False
    boundary_unblock_val_gather: bool = False
    boundary_overlap_cr_mlp1b: bool = False
    early_woa_ffnb: bool = False
    early_woa_ffnb_nonrep: bool = False
    decollide_l0_h2d: bool = False
    l0_decouple_qb: bool = False
    l0_decouple_h2d_wob: bool = False
    decollide_l0_qb_h2d: bool = False
    hide_wob_before_qb: bool = False
    defer_l0_engram_blk0: bool = False
    split_wo_wait: bool = False
    wo_micro_chunk: bool = False
    roce_asym_half_attn: bool = False
    packed_prefill_candidates: tuple[tuple[int, int, int], ...] | None = None

    # Streamed sharded Engram prefill.
    engram_proj_stream_dual: bool = False
    engram_proj_blocks: int = 4
    engram_views3_k6144: bool = False
    engram_dma_opt: bool = False
    engram_fused_layout: bool = False
    engram_quad_quant: bool = False
    packed_stream_engram_wg: bool = False
    overlap_engram_lookup: bool = False
    decouple_engram_dma: bool = False
    decollide_engram1_mlp0: bool = False
    pace_engram_cr_mlp1: int = 0
    fix_l14_engram_overlap: bool = False
    engram_prefill_chunk_rows: int = 6144
    engram_chunk_rows: int = 0
    engram_prefetch_blk0: int = 0
    engram_early_kconcat_prefetch: bool = False
    engram_split_mb_pool: bool = False
    engram_cute_blocks4: bool = False
    fused_post_engram_halfa: bool = False
    engram_overlap_cr_mlp1: bool = False
    overlap_l1_engram_w4a8: bool = False
    hoist_kv_engram_dma: bool = False
    engram_lookup_mode: str = "vec4"  # "vec4" | "legacy" | "h2d_hbm"
    engram_no_readiness_barrier: bool = False

    # Staged compilation (-12.7x compile speedup).
    staged_compile: bool = True
    staged_row_shard_max_tokens: int = 6144

    # Optional asymmetric row-shard weights across ranks.
    row_shard_weights: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.precompact_wob_mode not in ("off", "l0", "hiprio", "all"):
            raise ValueError(
                f"precompact_wob_mode must be 'off', 'l0', 'hiprio', or 'all', got {self.precompact_wob_mode!r}"
            )
        if self.defer_cr_mlp1_mode not in ("off", "512", "all"):
            raise ValueError(f"defer_cr_mlp1_mode must be 'off', '512', or 'all', got {self.defer_cr_mlp1_mode!r}")
        if self.engram_lookup_mode not in ("vec4", "legacy", "h2d_hbm"):
            raise ValueError(f"engram_lookup_mode must be 'vec4', 'legacy', or 'h2d_hbm', got {self.engram_lookup_mode!r}")
        if self.indexer_query_rows <= 0 or self.indexer_query_rows % 128 != 0:
            raise ValueError(f"indexer_query_rows must be a positive multiple of 128, got {self.indexer_query_rows!r}")
        if self.engram_chunk_rows < 0 or self.engram_chunk_rows % 128 != 0:
            raise ValueError(f"engram_chunk_rows must be a non-negative multiple of 128, got {self.engram_chunk_rows!r}")
        if self.hide_wob_max_h < 0:
            raise ValueError(f"hide_wob_max_h must be non-negative, got {self.hide_wob_max_h!r}")
        if self.engram_proj_blocks <= 0:
            raise ValueError(f"engram_proj_blocks must be positive, got {self.engram_proj_blocks!r}")
        if self.engram_prefetch_blk0 not in (0, 1, 2, 3):
            raise ValueError(f"engram_prefetch_blk0 must be in (0, 1, 2, 3), got {self.engram_prefetch_blk0!r}")
        if self.pace_engram_cr_mlp1 not in (0, 1, 2):
            raise ValueError(f"pace_engram_cr_mlp1 must be in (0, 1, 2), got {self.pace_engram_cr_mlp1!r}")


@dataclass(frozen=True)
class DecodeFusionPolicy:
    """Typed decode/verify graph catalog, overlap, and reduce-norm policy."""

    # Speculative graph catalog budget and token-capacity pruning.
    spec_graph_budget: int = 64
    prune_wide_p64: bool = False

    # Prologue, rotary, glue, and MMA scale padding.
    fuse_decode_prologue: bool = False
    rotary_once: bool = False
    glue_pass2: bool = False
    mma_pad_once: bool = False

    # Fused split-K qkv_a + mla_reduce_norm (native b12x.quantization.mla_norm_mxfp8).
    pin_small_qproj: bool = False
    pin_mid_qkv_norm: bool = False
    a16_qkv: bool = True
    qkva_tile_m: int = 32
    qkva_split_k: int = 5
    qkv_sk5_max_m: int = 64
    qb_tile_n: int = 128
    fuse_window_writer: bool = False

    # Decode side-stream overlaps (Engram, indexer, DSpark context, host embed, aux mHC).
    hoist_decode_l1_engram: bool = False
    engram_side_layers: frozenset[int] = field(default_factory=frozenset)
    engram_side_split: bool = False
    engram2_dsa_overlap: bool = False
    engram2_stage1_layer: int | None = None
    engram2_stage2_layer: int | None = None
    engram_low_prio_mode: str = "after_q_b"  # "off" | "after_q_b" | "stream_only"
    index_side_stream: bool = False
    dsa_r2_hoist_kva: bool = False
    context_side_stream: bool = False
    overlap_host_embed: bool = False
    defer_aux_mhc: bool = False

    # Sampling, draft-head activation, & verification kernel tuning.
    vocab_fused_summary: bool = False
    deferred_vocab_norm: bool = False
    markov_batched_opt: int = 3
    draft_head_auto_act: bool = False
    draft_head_act_scale: float = 1.0
    verify_score_block: int = 2048
    verify_correction_block: int = 256
    logprob_single_exchange: bool = False
    single_row_commit: bool = False

    # SM120 persistent post-attention decode megakernel (b12x.decode: W4A8 MXFP4 & TrellisMX P8).
    persistent_decode: bool = False
    persistent_decode_max_tokens: int = 128
    persistent_decode_wire_mode: str = "bf16"

    # Paced Blackwell TMA L2 weight prefetch overlapped with RoCE wait and attention.
    roce_l2_prefetch: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "engram_side_layers", frozenset(self.engram_side_layers))
        if self.engram_side_split and not self.engram_side_layers:
            raise ValueError("engram_side_split requires non-empty engram_side_layers")
        if self.engram_low_prio_mode not in ("off", "after_q_b", "stream_only"):
            raise ValueError(f"invalid engram_low_prio_mode: {self.engram_low_prio_mode!r}")
        if self.qkva_tile_m not in (16, 32):
            raise ValueError(f"qkva_tile_m must be 16 or 32, got {self.qkva_tile_m!r}")
        if self.qkva_split_k not in (4, 5, 8):
            raise ValueError(f"qkva_split_k must be 4, 5, or 8, got {self.qkva_split_k!r}")
        if self.qb_tile_n not in (64, 128):
            raise ValueError(f"qb_tile_n must be 64 or 128, got {self.qb_tile_n!r}")
        if self.markov_batched_opt not in (0, 1, 2, 3):
            raise ValueError(f"markov_batched_opt must be in 0..3, got {self.markov_batched_opt!r}")
        if not (self.draft_head_act_scale > 0.0):
            raise ValueError(f"draft_head_act_scale must be positive, got {self.draft_head_act_scale!r}")
        if self.engram2_stage1_layer is not None and self.engram2_stage1_layer < 0:
            raise ValueError(f"engram2_stage1_layer must be non-negative, got {self.engram2_stage1_layer!r}")
        if self.engram2_stage2_layer is not None and self.engram2_stage2_layer < 0:
            raise ValueError(f"engram2_stage2_layer must be non-negative, got {self.engram2_stage2_layer!r}")
        if (
            self.engram2_stage1_layer is not None
            and self.engram2_stage2_layer is not None
            and self.engram2_stage1_layer >= self.engram2_stage2_layer
        ):
            raise ValueError(
                f"engram2_stage1_layer ({self.engram2_stage1_layer}) must be < engram2_stage2_layer ({self.engram2_stage2_layer})"
            )
        if self.persistent_decode_max_tokens < 0 or self.persistent_decode_max_tokens > 128:
            raise ValueError(
                f"persistent_decode_max_tokens must be in 0..128, got {self.persistent_decode_max_tokens!r}"
            )
        if self.persistent_decode_wire_mode != "bf16":
            raise ValueError(
                f"persistent_decode_wire_mode must be 'bf16', got {self.persistent_decode_wire_mode!r}"
            )

    def pin_small_qproj_plans(self) -> dict[str, dict[str, Any]]:
        """Return pinned small-row (<= 8) split-K + PDL qkv_a/q_b/norm plans."""
        return {
            "qkv_a": {
                **PIN_SMALL_QPROJ["qkv_a"],
                "tile_m": self.qkva_tile_m,
                "split_k_slices": self.qkva_split_k,
                "evict_first": False,
            },
            "q_b": {
                **PIN_SMALL_QPROJ["q_b"],
                "tile_m": 16,
                "tile_n": self.qb_tile_n,
                "evict_first": False,
            },
            "norm": dict(PIN_SMALL_QPROJ["norm"]),
        }

    def pin_mid_qkv_norm_plans(self, rows: int) -> dict[str, dict[str, Any]]:
        """Return pinned split-K + PDL qkv_a/q_b/norm plans for 9..96 rows."""
        qkv_sk = 4 if rows > self.qkv_sk5_max_m else self.qkva_split_k
        qkv_tile_m = max(
            self.qkva_tile_m,
            16 if rows <= 16 else (32 if rows <= 32 else (64 if rows <= 64 else 128)),
        )
        qb_tile_m = 16 if rows <= 16 else (32 if rows <= 32 else (64 if rows <= 64 else 128))
        qb_tn = self.qb_tile_n if qb_tile_m == 16 else 128
        return {
            "qkv_a": {
                **PIN_MID_QKV_NORM["qkv_a"],
                "tile_m": qkv_tile_m,
                "split_k_slices": qkv_sk,
                "evict_first": False,
            },
            "q_b": {
                **PIN_MID_QKV_NORM["q_b"],
                "tile_m": qb_tile_m,
                "tile_n": qb_tn,
                "evict_first": False,
            },
            "norm": dict(PIN_MID_QKV_NORM["norm"]),
        }


LOCAL_PAGE_TOKENS = 128
SUPPORTED_DCP_DEGREES = (2, 3, 4)

_REQUIRED_DCP_B12X_MODULES: tuple[tuple[str, str], ...] = (
    ("b12x.comm.pcie.pcie_dcp_kv_gather", "PCIeDCPKVGather"),
    ("b12x.comm.pcie.pcie_dcp_topk", "PCIeDCPTopKOwnerExchange"),
    ("b12x.comm.pcie.pcie_sm_allgather", "PCIeSmP2PAllGather"),
    ("b12x.comm.pcie.pcie_dcp_kv_reconstruct", "PCIeDCPKVReconstruct"),
)
_REQUIRED_DSA_CAPS_FIELDS: tuple[str, ...] = ("emit_block_outputs", "dynamic_force_newest")
_REQUIRED_DSA_BIND_KWARGS: tuple[str, ...] = (
    "output_block_indices",
    "output_block_scores",
    "force_newest_rows",
)
_REQUIRED_DSA_HELPERS: tuple[str, ...] = (
    "local_to_global_dcp_index",
    "global_to_local_dcp_index",
    "filter_expand_dcp_blocks",
)


def validate_dcp_degree(
    dcp_degree: int | None,
    *,
    allow_none: bool = True,
    error_cls: type[Exception] = ValueError,
) -> int | None:
    """Validate an explicit DeepSeek V4.1 DCP shard degree (1, 2, 3, or 4)."""
    if dcp_degree is None:
        if allow_none:
            return None
        raise TypeError("dcp_degree must be an integer")
    if isinstance(dcp_degree, bool) or not isinstance(dcp_degree, int):
        raise TypeError("dcp_degree must be an integer")
    if dcp_degree not in (1, *SUPPORTED_DCP_DEGREES):
        raise error_cls(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {dcp_degree!r}")
    return dcp_degree


def dcp_page_tokens(dcp_degree: int) -> int:
    """Return logical superpage token span: 128 when DCP=1, or 128 * dcp_degree for DCP in (2, 3, 4)."""
    if isinstance(dcp_degree, bool):
        raise TypeError("dcp_degree must be an integer")
    degree = validate_dcp_degree(int(dcp_degree), allow_none=False)
    assert degree is not None
    return LOCAL_PAGE_TOKENS * degree


def load_dcp_b12x_module(
    mod_name: str,
    *required_attrs: str,
    context: str = "DeepSeek V4.1 DCP",
    error_cls: type[Exception] = RuntimeError,
) -> Any:
    """Import a required ``b12x`` DCP module and verify attributes, failing closed."""
    import importlib

    try:
        mod = importlib.import_module(mod_name)
    except ImportError as exc:
        raise error_cls(
            f"{context} requires {mod_name} from local-inference-lab/flashinfer@main"
        ) from exc
    missing = [name for name in required_attrs if getattr(mod, name, None) is None]
    if missing:
        joined = ", ".join(f"{mod_name}.{name}" for name in missing)
        raise error_cls(
            f"{context} requires {joined} from local-inference-lab/flashinfer@main"
        )
    return mod


def is_sm121_topology(capabilities: Sequence[tuple[int, int]] = ()) -> bool:
    """Return True when any device in ``capabilities`` reports SM121 capability."""
    return any(cap == (12, 1) for cap in capabilities)


def is_dcp_roce_topology(
    *,
    spans_hosts: bool = False,
    roce_ring: Any = None,
    roce_chain: Any = None,
) -> bool:
    """Return True when the topology runs over multi-host or explicit RoCE links."""
    return bool(spans_hosts or roce_ring or roce_chain)


def require_dcp_b12x_support(*, error_cls: type[Exception] = RuntimeError) -> None:
    """Fail closed when required b12x DCP communication or indexer extensions are unavailable."""
    import dataclasses
    import importlib
    import inspect

    missing: list[str] = []
    for mod_name, attr_name in _REQUIRED_DCP_B12X_MODULES:
        try:
            mod = load_dcp_b12x_module(mod_name, attr_name)
        except Exception:
            missing.append(f"{mod_name}.{attr_name}")
            continue
        attr = getattr(mod, attr_name)
        if attr_name == "PCIeDCPKVReconstruct" and not getattr(attr, "DYNAMIC_DCP_KV_RECONSTRUCT", False):
            missing.append(f"{mod_name}.{attr_name}.DYNAMIC_DCP_KV_RECONSTRUCT")
    try:
        dsa = importlib.import_module("b12x.attention.dsa_indexer")
    except Exception:
        missing.append("b12x.attention.dsa_indexer")
    else:
        caps_cls = getattr(dsa, "Caps", None)
        caps_fields = (
            {f.name for f in dataclasses.fields(caps_cls)}
            if caps_cls is not None and dataclasses.is_dataclass(caps_cls)
            else set()
        )
        missing_caps = [name for name in _REQUIRED_DSA_CAPS_FIELDS if name not in caps_fields]
        if missing_caps:
            missing.append(f"b12x.attention.dsa_indexer.Caps({', '.join(missing_caps)})")
        bind_fn = getattr(dsa, "bind", None)
        bind_params: set[str] = set()
        if callable(bind_fn):
            try:
                bind_params = set(inspect.signature(bind_fn).parameters)
            except (TypeError, ValueError):
                bind_params = set()
        missing_bind = [name for name in _REQUIRED_DSA_BIND_KWARGS if name not in bind_params]
        if missing_bind:
            missing.append(f"b12x.attention.dsa_indexer.bind({', '.join(missing_bind)})")
        missing_helpers = [name for name in _REQUIRED_DSA_HELPERS if not callable(getattr(dsa, name, None))]
        if missing_helpers:
            missing.append(f"b12x.attention.dsa_indexer({', '.join(missing_helpers)})")
    if missing:
        raise error_cls(
            "DeepSeek V4.1 --dcp requires b12x DCP support from local-inference-lab/flashinfer@main; "
            f"missing: {', '.join(missing)}"
        )


def validate_dcp_topology(
    *,
    dcp: bool = False,
    dcp_degree: int | None = None,
    world_size: int | None = None,
    is_dfly2: bool = False,
    is_sm103: bool = False,
    is_sm121: bool = False,
    is_roce: bool = False,
    check_b12x: bool = False,
    error_cls: type[Exception] = ValueError,
) -> int | None:
    """Validate and resolve DeepSeek V4.1 DCP degree across recipe, policy, and bootstrap.

    Returns ``1`` when disabled, ``2``/``3``/``4`` when active and resolved, or ``None`` when
    active with neither ``world_size`` nor ``dcp_degree`` specified yet (deferred to topology
    resolution). Passing ``dcp_degree=1`` explicitly disables DCP.
    """
    validate_dcp_degree(dcp_degree, allow_none=True, error_cls=error_cls)
    if dcp_degree == 1:
        return 1
    dcp_active = bool(dcp) or (dcp_degree is not None and dcp_degree > 1)
    if not dcp_active:
        return 1
    if is_dfly2:
        raise error_cls("DeepSeek V4.1 DCP supports Target + DSpark only; DFly2 is unsupported")
    if is_sm103:
        raise error_cls("DeepSeek V4.1 DCP is not supported on SM103; select SM120 GPUs")
    if is_sm121:
        raise error_cls("DeepSeek V4.1 DCP is not supported on SM121; select SM120 GPUs")
    if is_roce:
        raise error_cls("DeepSeek V4.1 DCP requires single-host PCIe TP=2/3/4")
    resolved: int | None
    if world_size is not None:
        world = int(world_size)
        if world not in SUPPORTED_DCP_DEGREES:
            raise error_cls(f"DeepSeek V4.1 DCP requires TP in (2, 3, 4), got TP={world}")
        resolved = world if dcp_degree is None else int(dcp_degree)
        if resolved not in SUPPORTED_DCP_DEGREES or world % resolved != 0:
            raise error_cls(
                f"DeepSeek V4.1 DCP degree ({resolved}) must be in (2, 3, 4) "
                f"and divide TP world size ({world})"
            )
    else:
        resolved = None if dcp_degree is None else int(dcp_degree)
    if check_b12x:
        require_dcp_b12x_support(error_cls=error_cls)
    return resolved


def validate_trellismx_duo_layout(
    *,
    trellismx_duo_layout: str | None,
    world_size: int | None = None,
    trellismx: bool = False,
    is_exl3: bool = False,
    is_dfly2: bool = False,
    is_sm103: bool = False,
    is_sm121: bool = False,
    is_roce: bool = False,
    is_discrete_sm120: bool = True,
    tiered_offload: bool = False,
    allow_tp1: bool = False,
    lcm_shards: int | None = None,
    row_shard_prefill: bool = False,
    row_shard_attention: bool = False,
    prefill_chunk_size: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> str | None:
    """Validate DeepSeek V4.1 TrellisMX DUO layout constraints across recipe, policy, and bootstrap."""
    if trellismx_duo_layout is None:
        return None
    if trellismx_duo_layout not in TRELLISMX_DUO_LAYOUTS:
        raise error_cls(
            f"trellismx_duo_layout must be one of {TRELLISMX_DUO_LAYOUTS} or None, got {trellismx_duo_layout!r}"
        )
    if is_exl3:
        raise error_cls("--trellismx-duo-layout is not supported for DeepSeek V4.1 EXL3 checkpoints")
    if not trellismx:
        raise error_cls("--trellismx-duo-layout requires a TrellisMX checkpoint")
    if is_dfly2:
        raise error_cls("--trellismx-duo-layout is not supported with --speculative-method dfly2")
    if is_sm103 or is_sm121 or is_roce or not is_discrete_sm120:
        raise error_cls(
            "--trellismx-duo-layout is supported only on single-host discrete SM120 GPUs"
        )
    if world_size is not None:
        world = int(world_size)
        if world > 2 or (world == 1 and not (tiered_offload or allow_tp1)):
            raise error_cls(
                f"--trellismx-duo-layout supports TP=1 offload or TP=2 (got TP={world})"
            )
    if lcm_shards is not None:
        resolved_lcm = int(lcm_shards)
        standalone_tp1 = (world_size is None or int(world_size) == 1) and (tiered_offload or allow_tp1)
        if resolved_lcm != 2 and not (standalone_tp1 and resolved_lcm == 1):
            raise error_cls(
                f"--trellismx-duo-layout requires LCM=2 when unified LCM sharding is set (got lcm_shards={lcm_shards})"
            )
    if row_shard_prefill or row_shard_attention:
        raise error_cls(
            f"--trellismx-duo-layout {trellismx_duo_layout} cannot accompany --row-shard-prefill or --row-shard-attention"
        )
    if prefill_chunk_size is not None:
        chunk = int(prefill_chunk_size)
        if chunk > 512 and chunk % 512 != 0:
            raise error_cls(
                f"--trellismx-duo-layout {trellismx_duo_layout} requires --prefill-chunk-size <= 512 or a multiple of 512 "
                f"(got {chunk})"
            )
    return trellismx_duo_layout


@dataclass(frozen=True)
class DeepSeek41TP3Policy:
    """Unified typed policy governing DeepSeek-V4.1 memory, prefill, and decode behavior."""

    _LEGACY_TARGET_WEIGHT_FIELDS: ClassVar[dict[str, Any]] = {
        "embed_host": False,
        "vision_host": False,
        "zero_rep_attention": False,
        "rep_wob": False,
        "weight_prepack": False,
        "engram_full_projection": True,
        "engram_projection_gather": False,
    }
    _LEGACY_DRAFT_WEIGHT_FIELDS: ClassVar[dict[str, Any]] = {
        "markov_embed_host": False,
    }

    world_size: int
    prefill_chunk_size: int
    row_shard_prefill: bool
    row_shard_attention: bool
    memory: MemoryPlacementPolicy = field(default_factory=MemoryPlacementPolicy)
    prefill: PrefillSchedulePolicy = field(default_factory=PrefillSchedulePolicy)
    decode: DecodeFusionPolicy = field(default_factory=DecodeFusionPolicy)
    resident_budget_bytes: int | None = None
    tiered_offload: bool = False
    dcp_degree: int = 1
    trellismx_duo_layout: str | None = None

    def __post_init__(self) -> None:
        validate_dcp_degree(self.dcp_degree, allow_none=False)
        if (
            self.dcp_degree > 1
            and self.row_shard_attention
            and self.prefill.row_shard_weights is not None
            and len(set(self.prefill.row_shard_weights)) > 1
        ):
            raise ValueError(
                "DeepSeek V4.1 DCP with row-sharded attention requires uniform row_shard_weights "
                f"(got {self.prefill.row_shard_weights!r})"
            )

    @classmethod
    def resolve(
        cls,
        *,
        world_size: int,
        prefill_chunk_size: int = 4096,
        row_shard_prefill: bool = False,
        row_shard_attention: bool = False,
        packed_prefill: bool = False,
        vocabulary_parallel_sampling: bool = False,
        stream_overlap: bool = True,
        dspark: bool = True,
        mtp_only: bool = False,
        is_dfly2: bool = False,
        is_sm103: bool = False,
        is_sm121: bool = False,
        is_roce: bool = False,
        is_discrete_sm120: bool = True,
        tiered_offload: bool = False,
        draft_resident_experts: tuple[tuple[int, ...], ...] | None = None,
        shared_extents: bool = False,
        multi_tp: bool = False,
        lcm_shards: int | None = None,
        trellismx: bool = False,
        is_exl3: bool = False,
        dcp: bool = False,
        dcp_degree: int | None = None,
        trellismx_duo_layout: str | None = None,
        speculative_graph_budget: int = 64,
        resident_budget_bytes: int | None = None,
        staged_compile: bool = True,
    ) -> "DeepSeek41TP3Policy":
        """Automatically resolve optimal SM120 / TP=1..4 (MXFP4 & TrellisMX) policies from topology & flags."""
        world = int(world_size)
        chunk = int(prefill_chunk_size)
        use_duo = (
            validate_trellismx_duo_layout(
                trellismx_duo_layout=trellismx_duo_layout,
                world_size=world,
                trellismx=trellismx,
                is_exl3=is_exl3,
                is_dfly2=is_dfly2,
                is_sm103=is_sm103,
                is_sm121=is_sm121,
                is_roce=is_roce,
                is_discrete_sm120=is_discrete_sm120,
                tiered_offload=tiered_offload,
                lcm_shards=lcm_shards,
                row_shard_prefill=row_shard_prefill,
                row_shard_attention=row_shard_attention,
                prefill_chunk_size=chunk,
                error_cls=ValueError,
            )
            is not None
        )
        resolved_dcp_degree = validate_dcp_topology(
            dcp=dcp,
            dcp_degree=dcp_degree,
            world_size=world,
            is_dfly2=is_dfly2,
            is_sm103=is_sm103,
            is_sm121=is_sm121,
            is_roce=is_roce,
        )
        assert resolved_dcp_degree is not None
        dcp_degree = resolved_dcp_degree
        is_pcie_resident = (
            not is_sm103
            and not is_sm121
            and not is_roce
            and not tiered_offload
            and not trellismx
        )
        # Keep TP=3 host-offload + zero-rep-attention strictly for standalone MXFP4 TP=3 resident
        # so unified shared-extent multi-TP exports never diverge in target weight layout.
        is_tp3_resident = is_pcie_resident and not shared_extents and world == 3
        is_tp4_resident = is_pcie_resident and world == 4
        is_roce_sm121_resident = bool(
            is_roce
            and is_sm121
            and not is_sm103
            and not tiered_offload
            and not trellismx
            and world in (3, 4)
        )
        is_roce_sm121_trellismx = bool(
            is_roce
            and is_sm121
            and not is_sm103
            and not tiered_offload
            and trellismx
            and world == 2
        )
        is_trellismx_pcie = not is_sm103 and not is_roce and bool(trellismx)
        is_trellismx_resident = is_trellismx_pcie and not tiered_offload
        is_trellismx_offload = is_trellismx_pcie and bool(tiered_offload)
        # Tight VRAM on 96 GiB SM120 cards at TP=3 all-resident (HOT=384, 0 parked experts).
        tight_tp3 = is_tp3_resident and (
            resident_budget_bytes is None or resident_budget_bytes <= (100 << 30)
        )

        if is_tp3_resident:
            use_dspark_markov = bool(dspark and not is_dfly2)
            use_vp = bool(vocabulary_parallel_sampling)
            use_rsa = bool(row_shard_prefill and row_shard_attention)
            use_rs = bool(row_shard_prefill and stream_overlap)

            memory = MemoryPlacementPolicy(
                embed_host=True,
                embed_rows=True,
                host_embed_max_ctas=128,
                shard_host_embed=use_rs,
                vision_host=True,
                vision_stage=True,
                vision_stage_copy="kernel",
                vision_arena_host=True,
                shared_vision_slab=True,
                markov_embed_host=use_dspark_markov,
                markov_stage_rows=use_dspark_markov and use_vp,
                engram_staging_host=True,
                admission_histogram_host=True,
                share_engram_token_map=True,
                trim_vocab_gather=use_vp,
                skip_draft_vocab_gather=use_vp and use_dspark_markov,
                share_vocab_columns=use_vp,
                share_engram_residual=True,
                zero_rep_attention=use_rsa,
                rep_wob=False,
                engram_projection_gather=True,
                engram_full_projection=True,
                peer_slab=True,
                compact_oneshot=True,
                engram_single_chunk_decode=True,
                scratch_pool_split=8,
                examples_pool_flush_bytes=16 << 20,
                graph_overhead_bytes=1 << 30,
                tight_vram_export=tight_tp3,
                indexer_bench_mib=32 if tight_tp3 else 96,
                tuning_growth_mib=320 if tight_tp3 else None,
                compiler_worker_device_bytes=(768 << 20) if tight_tp3 else None,
                unmap_dynamic_during_compile=tight_tp3,
            )

            ladder = default_tp3_prefill_ladder(chunk) if use_rs else None
            skip_suffix = default_tp3_skip_suffix(chunk, ladder)
            rs_only_dma = bool(use_rs and chunk >= 1024 and chunk % (2 * world * 128) == 0)
            idx_q_rows = 3072 if (use_rsa and chunk >= 3072) else 2048

            prefill = PrefillSchedulePolicy(
                prefill_dma=True,
                rs_only_dma=rs_only_dma,
                half_slot_prefill_ar=True,
                chunked_live_rows_ar=True,
                non_ar_packed_prefill_max_tokens=1024 if rs_only_dma else 2048,
                prefill_graphs=ladder,
                prefill_skip_suffix=skip_suffix,
                weight_prepack=use_rsa,
                phased_wg_l1_19=use_rsa,
                asym_wg_dma=use_rsa,
                wg_segmented_dma=use_rsa,
                wg_scratch_views=use_rsa,
                wg_decouple_wob=use_rsa,
                wob_double_buf=use_rsa,
                vec_unpack_views3=use_rsa,
                wg_woa_views3=use_rsa,
                asym_wob_phased=use_rsa,
                moe_reserve_sms=2 if use_rs else None,
                defer_qb_half_b=use_rsa,
                hide_wob_8k=use_rsa,
                hide_wob_max_h=4224,
                comp_views3=use_rsa,
                ffn_packed_views3=use_rs,
                comp_pre_qb_half_b=use_rsa,
                indexer_query_rows=idx_q_rows,
                index_side_prefill=True,
                row_shard_index_overlap=use_rsa,
                prefill_shared_overlap=True,
                prefill_shared_preinit_scatter=True,
                prefill_strided_ffn_a=True,
                async_csf_decode=True,
                defer_cr_mlp1_mode="512" if use_rsa else "off",
                pace_cr_mlp1=use_rsa,
                defer_cr_mlp1_zero_copy=use_rsa,
                pace_comp_crmlp1=use_rsa,
                defer_ffna_behind_kvb=use_rsa,
                comp_early_kva=use_rsa,
                boundary_pace_mlp1=use_rsa,
                boundary_unblock_val_gather=use_rsa,
                boundary_overlap_cr_mlp1b=use_rsa,
                early_woa_ffnb=use_rsa,
                early_woa_ffnb_nonrep=use_rsa,
                decollide_l0_h2d=False,
                l0_decouple_qb=False,
                l0_decouple_h2d_wob=False,
                decollide_l0_qb_h2d=False,
                hide_wob_before_qb=use_rsa,
                defer_l0_engram_blk0=use_rs,
                split_wo_wait=use_rsa,
                wo_micro_chunk=True,
                engram_proj_stream_dual=use_rs,
                engram_proj_blocks=4,
                engram_views3_k6144=use_rs,
                engram_dma_opt=use_rs,
                engram_fused_layout=use_rs,
                engram_quad_quant=use_rs,
                packed_stream_engram_wg=True,
                overlap_engram_lookup=use_rs,
                decouple_engram_dma=use_rs,
                decollide_engram1_mlp0=use_rs,
                pace_engram_cr_mlp1=1 if use_rsa else 0,
                fix_l14_engram_overlap=use_rs,
                engram_prefill_chunk_rows=6144,
                engram_chunk_rows=768,
                engram_prefetch_blk0=3 if use_rs else 0,
                engram_early_kconcat_prefetch=use_rs,
                engram_split_mb_pool=use_rs,
                engram_cute_blocks4=use_rs,
                fused_post_engram_halfa=use_rs,
                engram_overlap_cr_mlp1=use_rs,
                overlap_l1_engram_w4a8=use_rs,
                hoist_kv_engram_dma=use_rsa,
                engram_lookup_mode="vec4",
                engram_no_readiness_barrier=True,
                staged_compile=bool(staged_compile),
                staged_row_shard_max_tokens=0,
            )

            decode = DecodeFusionPolicy(
                spec_graph_budget=int(speculative_graph_budget),
                prune_wide_p64=False,
                fuse_decode_prologue=True,
                rotary_once=True,
                glue_pass2=True,
                mma_pad_once=True,
                pin_small_qproj=True,
                pin_mid_qkv_norm=True,
                a16_qkv=False,
                qkva_tile_m=32,
                qkva_split_k=5,
                qkv_sk5_max_m=64,
                qb_tile_n=128,
                fuse_window_writer=True,
                hoist_decode_l1_engram=True,
                engram_side_layers=frozenset({1, 14}),
                engram_side_split=True,
                engram2_dsa_overlap=True,
                engram2_stage1_layer=10,
                engram2_stage2_layer=13,
                engram_low_prio_mode="after_q_b",
                index_side_stream=True,
                dsa_r2_hoist_kva=True,
                context_side_stream=use_dspark_markov,
                overlap_host_embed=True,
                defer_aux_mhc=True,
                vocab_fused_summary=use_vp,
                deferred_vocab_norm=use_vp,
                markov_batched_opt=3,
                draft_head_auto_act=True,
                verify_score_block=2048,
                verify_correction_block=256,
                logprob_single_exchange=use_vp,
                single_row_commit=True,
                persistent_decode=True,
                persistent_decode_max_tokens=128,
                persistent_decode_wire_mode="bf16",
            )
            return cls(
                world_size=world,
                prefill_chunk_size=chunk,
                row_shard_prefill=bool(row_shard_prefill),
                row_shard_attention=bool(row_shard_attention),
                memory=memory,
                prefill=prefill,
                decode=decode,
                resident_budget_bytes=resident_budget_bytes,
                dcp_degree=dcp_degree,
            )

        if is_tp4_resident:
            use_dspark_markov = bool(dspark and not is_dfly2)
            use_vp = bool(vocabulary_parallel_sampling)
            use_rsa = bool(row_shard_prefill and row_shard_attention)
            use_rs = bool(row_shard_prefill and stream_overlap)
            # Keep per-rank staged row-shard peak consistent with TP=3's 6144 (2 * W * 1024 -> 8192 at TP=4).
            tp4_rs_stage_max = 2 * world * 1024
            memory = MemoryPlacementPolicy(
                vision_host=False,
                markov_embed_host=False,
                share_engram_token_map=True,
                trim_vocab_gather=use_vp,
                skip_draft_vocab_gather=use_vp and use_dspark_markov,
                share_vocab_columns=use_vp,
                share_engram_residual=True,
                zero_rep_attention=False,
                rep_wob=False,
                engram_projection_gather=False,
                engram_full_projection=True,
                peer_slab=True,
                compact_oneshot=True,
                engram_single_chunk_decode=True,
                scratch_pool_split=8,
                examples_pool_flush_bytes=16 << 20,
            )
            prefill = PrefillSchedulePolicy(
                prefill_dma=True,
                rs_only_dma=False,
                half_slot_prefill_ar=True,
                chunked_live_rows_ar=True,
                non_ar_packed_prefill_max_tokens=2048,
                moe_reserve_sms=2 if use_rs else None,
                indexer_query_rows=2048,
                index_side_prefill=True,
                row_shard_index_overlap=use_rsa,
                prefill_shared_overlap=True,
                prefill_shared_preinit_scatter=True,
                prefill_strided_ffn_a=True,
                async_csf_decode=True,
                defer_cr_mlp1_mode="512" if use_rsa else "off",
                pace_cr_mlp1=use_rsa,
                defer_cr_mlp1_zero_copy=use_rsa,
                pace_comp_crmlp1=use_rsa,
                boundary_pace_mlp1=use_rsa,
                boundary_unblock_val_gather=use_rsa,
                boundary_overlap_cr_mlp1b=use_rsa,
                wo_micro_chunk=True,
                # With engram_projection_gather=False, projection_full is resident in VRAM so
                # projection-gather streaming flags stay off while DMA chunk packing & L0/L1 overlap stay on.
                engram_dma_opt=use_rs,
                overlap_engram_lookup=use_rs,
                decouple_engram_dma=use_rs,
                decollide_engram1_mlp0=use_rs,
                fix_l14_engram_overlap=use_rs,
                engram_prefill_chunk_rows=tp4_rs_stage_max,
                engram_chunk_rows=0,
                engram_split_mb_pool=use_rs,
                overlap_l1_engram_w4a8=use_rs,
                hoist_kv_engram_dma=use_rsa,
                engram_lookup_mode="vec4",
                engram_no_readiness_barrier=True,
                staged_compile=bool(staged_compile),
                staged_row_shard_max_tokens=0 if dcp_degree > 1 else tp4_rs_stage_max,
            )
            decode = DecodeFusionPolicy(
                spec_graph_budget=int(speculative_graph_budget),
                prune_wide_p64=False,
                fuse_decode_prologue=True,
                rotary_once=True,
                glue_pass2=True,
                mma_pad_once=True,
                pin_small_qproj=True,
                pin_mid_qkv_norm=True,
                a16_qkv=False,
                qkva_tile_m=32,
                qkva_split_k=5,
                qkv_sk5_max_m=64,
                qb_tile_n=128,
                fuse_window_writer=True,
                hoist_decode_l1_engram=True,
                engram_side_layers=frozenset({1, 14}),
                engram_side_split=True,
                engram2_dsa_overlap=True,
                engram2_stage1_layer=10,
                engram2_stage2_layer=13,
                engram_low_prio_mode="after_q_b",
                index_side_stream=True,
                dsa_r2_hoist_kva=True,
                context_side_stream=use_dspark_markov,
                defer_aux_mhc=True,
                vocab_fused_summary=use_vp,
                deferred_vocab_norm=use_vp,
                markov_batched_opt=3,
                draft_head_auto_act=True,
                verify_score_block=2048,
                verify_correction_block=256,
                logprob_single_exchange=use_vp,
                single_row_commit=True,
                persistent_decode=True,
                persistent_decode_max_tokens=128,
                persistent_decode_wire_mode="bf16",
            )
            return cls(
                world_size=world,
                prefill_chunk_size=chunk,
                row_shard_prefill=bool(row_shard_prefill),
                row_shard_attention=bool(row_shard_attention),
                memory=memory,
                prefill=prefill,
                decode=decode,
                resident_budget_bytes=resident_budget_bytes,
                dcp_degree=dcp_degree,
            )

        if is_roce_sm121_resident or is_roce_sm121_trellismx:
            use_dspark_markov = bool(dspark and not is_dfly2)
            use_vp = bool(vocabulary_parallel_sampling)
            tight_roce_export = bool(
                (is_roce_sm121_resident and world == 3) or is_roce_sm121_trellismx
            )
            memory = MemoryPlacementPolicy(
                embed_host=False,
                vision_host=False,
                markov_embed_host=False,
                peer_slab=False,
                zero_rep_attention=False,
                share_engram_token_map=True,
                trim_vocab_gather=use_vp,
                skip_draft_vocab_gather=use_vp and use_dspark_markov,
                share_vocab_columns=use_vp,
                share_engram_residual=True,
                engram_single_chunk_decode=True,
                scratch_pool_split=8,
                examples_pool_flush_bytes=16 << 20,
                tight_vram_export=tight_roce_export,
                indexer_bench_mib=32 if tight_roce_export else 96,
                unmap_dynamic_during_compile=tight_roce_export,
            )
            roce_prefill_graphs: tuple[int, ...] | None = None
            if is_roce_sm121_resident and row_shard_prefill:
                if world == 3:
                    roce_prefill_graphs = default_tp3_prefill_ladder(chunk)
                elif world == 4 and chunk >= 1024 and chunk % 1024 == 0:
                    from hyperflare_recipes.components.prefill_capacity import (
                        aligned_prefill_capacities,
                    )

                    roce_prefill_graphs = (
                        64,
                        128,
                        *aligned_prefill_capacities(chunk, alignment=1024),
                    )
            roce_packed_candidates = (
                (
                    (8, 128, 256),
                    (4, 128, 512),
                    (8, 128, 1024),
                    (16, 128, 1024),
                    (16, 128, 2048),
                )
                if is_roce_sm121_resident
                else None
            )
            prefill = PrefillSchedulePolicy(
                prefill_graphs=roce_prefill_graphs,
                staged_compile=False,
                engram_no_readiness_barrier=True,
                engram_lookup_mode="vec4",
                index_side_prefill=True,
                prefill_shared_overlap=True,
                prefill_shared_preinit_scatter=True,
                prefill_strided_ffn_a=not is_roce_sm121_trellismx,
                async_csf_decode=not is_roce_sm121_trellismx,
                wo_micro_chunk=True,
                roce_asym_half_attn=bool(row_shard_prefill and row_shard_attention),
                packed_prefill_candidates=roce_packed_candidates,
            )
            decode = DecodeFusionPolicy(
                spec_graph_budget=int(speculative_graph_budget),
                fuse_decode_prologue=True,
                rotary_once=True,
                glue_pass2=True,
                mma_pad_once=True,
                fuse_window_writer=True,
                a16_qkv=True,
                pin_small_qproj=False,
                pin_mid_qkv_norm=False,
                hoist_decode_l1_engram=False,
                engram_side_layers=frozenset({1, 14}),
                engram_side_split=False,
                engram2_dsa_overlap=False,
                engram_low_prio_mode="after_q_b",
                index_side_stream=True,
                dsa_r2_hoist_kva=True,
                context_side_stream=use_dspark_markov,
                defer_aux_mhc=True,
                vocab_fused_summary=use_vp,
                deferred_vocab_norm=use_vp,
                markov_batched_opt=3,
                draft_head_auto_act=True,
                verify_score_block=2048,
                verify_correction_block=256,
                logprob_single_exchange=use_vp,
                single_row_commit=True,
                roce_l2_prefetch=True,
            )
            return cls(
                world_size=world,
                prefill_chunk_size=chunk,
                row_shard_prefill=bool(row_shard_prefill),
                row_shard_attention=bool(row_shard_attention),
                memory=memory,
                prefill=prefill,
                decode=decode,
                resident_budget_bytes=resident_budget_bytes,
                dcp_degree=dcp_degree,
            )

        engram_chunk_rows = 512 if use_duo else 0
        if is_trellismx_resident:
            use_dspark_markov = bool(dspark and not is_dfly2)
            use_vp = bool(vocabulary_parallel_sampling)
            sharded = world > 1
            use_rsa = bool(sharded and row_shard_prefill and row_shard_attention)
            use_rs = bool(sharded and row_shard_prefill and stream_overlap)
            # Zero-replication attention changes the weight layout and requires standalone TP2.
            use_tp2_zra = world == 2 and use_rsa and not shared_extents and not multi_tp and not use_duo
            rs_stage_max = 2 * world * 1024 if sharded else 0
            tmx_ladder = default_trellismx_prefill_ladder(chunk, world_size=world)
            tmx_skip_suffix = default_trellismx_skip_suffix(chunk, world_size=world)
            tmx_rs_only_dma = bool(
                use_rs
                and world in (2, 3)
                and chunk >= 1024
                and chunk % (2 * world * 128) == 0
            )
            memory = MemoryPlacementPolicy(
                **_trellismx_host_staging_kwargs(
                    use_dspark_markov=use_dspark_markov,
                    use_vp=use_vp,
                    shard_host_embed=use_rs and not use_duo,
                    use_duo=use_duo,
                ),
                share_engram_token_map=True,
                trim_vocab_gather=use_vp,
                skip_draft_vocab_gather=use_vp and use_dspark_markov,
                share_vocab_columns=use_vp,
                share_engram_residual=True,
                zero_rep_attention=use_tp2_zra,
                rep_wob=False,
                peer_slab=sharded,
                compact_oneshot=sharded,
                engram_single_chunk_decode=True,
                scratch_pool_split=8,
                examples_pool_flush_bytes=16 << 20,
                tight_vram_export=use_duo,
            )
            prefill = PrefillSchedulePolicy(
                prefill_dma=sharded,
                rs_only_dma=tmx_rs_only_dma,
                half_slot_prefill_ar=sharded,
                chunked_live_rows_ar=True,
                non_ar_packed_prefill_max_tokens=1024 if tmx_rs_only_dma else 2048,
                prefill_graphs=tmx_ladder,
                prefill_skip_suffix=tmx_skip_suffix,
                weight_prepack=use_tp2_zra,
                phased_wg_l1_19=use_tp2_zra,
                asym_wg_dma=use_tp2_zra,
                wg_segmented_dma=use_tp2_zra,
                wg_scratch_views=use_tp2_zra,
                wg_decouple_wob=use_tp2_zra,
                wob_double_buf=use_tp2_zra,
                moe_reserve_sms=2 if sharded else None,
                indexer_query_rows=2048,
                index_side_prefill=True,
                row_shard_index_overlap=use_rsa,
                prefill_shared_overlap=sharded,
                prefill_shared_preinit_scatter=sharded,
                prefill_strided_ffn_a=False,
                async_csf_decode=False,
                defer_cr_mlp1_mode="512" if use_rsa else "off",
                pace_cr_mlp1=use_rsa,
                defer_cr_mlp1_zero_copy=use_rsa,
                pace_comp_crmlp1=use_rsa,
                boundary_pace_mlp1=use_rsa,
                boundary_unblock_val_gather=use_rsa,
                boundary_overlap_cr_mlp1b=use_rsa,
                hide_wob_before_qb=use_tp2_zra,
                wo_micro_chunk=True,
                engram_dma_opt=use_rs,
                overlap_engram_lookup=use_rs,
                decouple_engram_dma=use_rs,
                decollide_engram1_mlp0=use_rs,
                fix_l14_engram_overlap=use_rs,
                engram_prefill_chunk_rows=rs_stage_max if rs_stage_max > 0 else 6144,
                engram_chunk_rows=engram_chunk_rows,
                engram_split_mb_pool=use_rs,
                overlap_l1_engram_w4a8=use_rs,
                hoist_kv_engram_dma=use_rsa,
                engram_lookup_mode="vec4",
                engram_no_readiness_barrier=True,
                staged_compile=bool(staged_compile),
                staged_row_shard_max_tokens=0 if dcp_degree > 1 else rs_stage_max,
            )
            decode = DecodeFusionPolicy(
                spec_graph_budget=int(speculative_graph_budget),
                prune_wide_p64=False,
                fuse_decode_prologue=True,
                rotary_once=True,
                glue_pass2=True,
                mma_pad_once=True,
                pin_small_qproj=True,
                pin_mid_qkv_norm=True,
                a16_qkv=False,
                qkva_tile_m=32,
                qkva_split_k=5,
                qkv_sk5_max_m=64,
                qb_tile_n=128,
                fuse_window_writer=True,
                hoist_decode_l1_engram=sharded,
                engram_side_layers=frozenset({1, 14}) if sharded else frozenset(),
                engram_side_split=sharded,
                engram2_dsa_overlap=sharded,
                engram2_stage1_layer=10 if sharded else None,
                engram2_stage2_layer=13 if sharded else None,
                engram_low_prio_mode="after_q_b",
                index_side_stream=True,
                dsa_r2_hoist_kva=True,
                context_side_stream=use_dspark_markov,
                overlap_host_embed=True,
                defer_aux_mhc=True,
                vocab_fused_summary=use_vp,
                deferred_vocab_norm=use_vp,
                markov_batched_opt=3,
                draft_head_auto_act=True,
                verify_score_block=2048,
                verify_correction_block=256,
                logprob_single_exchange=use_vp,
                single_row_commit=True,
                persistent_decode=not is_sm121,
                persistent_decode_max_tokens=128,
                persistent_decode_wire_mode="bf16",
            )
            return cls(
                world_size=world,
                prefill_chunk_size=chunk,
                row_shard_prefill=bool(row_shard_prefill),
                row_shard_attention=bool(row_shard_attention),
                memory=memory,
                prefill=prefill,
                decode=decode,
                resident_budget_bytes=resident_budget_bytes,
                dcp_degree=dcp_degree,
                trellismx_duo_layout=trellismx_duo_layout,
            )

        if is_trellismx_offload:
            use_dspark_markov = bool(dspark and not is_dfly2)
            use_vp = bool(vocabulary_parallel_sampling)
            sharded = world > 1
            tmx_ladder = default_trellismx_prefill_ladder(chunk, world_size=world)
            tmx_skip_suffix = default_trellismx_skip_suffix(chunk, world_size=world)
            memory = MemoryPlacementPolicy(
                **_trellismx_host_staging_kwargs(
                    use_dspark_markov=use_dspark_markov,
                    use_vp=use_vp,
                    shard_host_embed=False,
                    use_duo=use_duo,
                ),
                share_engram_token_map=True,
                trim_vocab_gather=use_vp,
                skip_draft_vocab_gather=use_vp and use_dspark_markov,
                share_vocab_columns=use_vp,
                share_engram_residual=True,
                zero_rep_attention=False,
                rep_wob=False,
                peer_slab=sharded,
                draft_resident_experts=(
                    draft_resident_experts if use_dspark_markov and not sharded and not is_sm121 else None
                ),
                scratch_pool_split=8,
                examples_pool_flush_bytes=16 << 20,
            )
            prefill = PrefillSchedulePolicy(
                prefill_dma=False,
                rs_only_dma=False,
                chunked_live_rows_ar=True,
                prefill_graphs=tmx_ladder,
                prefill_skip_suffix=tmx_skip_suffix,
                index_side_prefill=True,
                wo_micro_chunk=True,
                engram_chunk_rows=engram_chunk_rows,
                engram_lookup_mode="vec4",
                engram_no_readiness_barrier=True,
                staged_compile=bool(staged_compile),
                staged_row_shard_max_tokens=0 if dcp_degree > 1 else 6144,
            )
            decode = DecodeFusionPolicy(
                spec_graph_budget=int(speculative_graph_budget),
                prune_wide_p64=False,
                fuse_decode_prologue=True,
                rotary_once=True,
                glue_pass2=True,
                mma_pad_once=True,
                pin_small_qproj=True,
                pin_mid_qkv_norm=True,
                a16_qkv=False,
                qkva_tile_m=32,
                qkva_split_k=5,
                qkv_sk5_max_m=64,
                qb_tile_n=128,
                fuse_window_writer=True,
                hoist_decode_l1_engram=sharded,
                engram_side_layers=frozenset({1, 14}) if sharded else frozenset(),
                engram_side_split=sharded,
                engram2_dsa_overlap=sharded,
                engram2_stage1_layer=10 if sharded else None,
                engram2_stage2_layer=13 if sharded else None,
                engram_low_prio_mode="after_q_b",
                index_side_stream=True,
                dsa_r2_hoist_kva=True,
                context_side_stream=use_dspark_markov,
                defer_aux_mhc=True,
                vocab_fused_summary=use_vp,
                deferred_vocab_norm=use_vp,
                markov_batched_opt=3,
                draft_head_auto_act=True,
                verify_score_block=2048,
                verify_correction_block=256,
                logprob_single_exchange=use_vp,
                single_row_commit=True,
            )
            return cls(
                world_size=world,
                prefill_chunk_size=chunk,
                row_shard_prefill=bool(row_shard_prefill),
                row_shard_attention=bool(row_shard_attention),
                memory=memory,
                prefill=prefill,
                decode=decode,
                resident_budget_bytes=resident_budget_bytes,
                tiered_offload=True,
                dcp_degree=dcp_degree,
                trellismx_duo_layout=trellismx_duo_layout,
            )

        # Conservative baseline for SM103, cross-host RoCE, and non-TrellisMX offload/shared-extent entries.
        memory = MemoryPlacementPolicy(
            share_engram_token_map=not is_sm103,
            share_engram_residual=not is_sm103,
        )
        prefill = PrefillSchedulePolicy(
            staged_compile=bool(staged_compile) and not is_sm103,
            staged_row_shard_max_tokens=0 if dcp_degree > 1 else 6144,
        )
        decode = DecodeFusionPolicy(
            spec_graph_budget=int(speculative_graph_budget),
        )
        return cls(
            world_size=world,
            prefill_chunk_size=chunk,
            row_shard_prefill=bool(row_shard_prefill),
            row_shard_attention=bool(row_shard_attention),
            memory=memory,
            prefill=prefill,
            decode=decode,
            resident_budget_bytes=resident_budget_bytes,
            tiered_offload=bool(tiered_offload),
            dcp_degree=dcp_degree,
        )

    def target_weight_fingerprint_fields(self) -> dict[str, Any]:
        """Return TP-invariant target-weight-layout fields for ``--reuse-weights`` & LCM combine checks."""
        return {
            "embed_host": self.memory.embed_host,
            "vision_host": self.memory.vision_host,
            "zero_rep_attention": self.memory.zero_rep_attention,
            "rep_wob": self.memory.rep_wob,
            "weight_prepack": self.prefill.weight_prepack,
            "engram_full_projection": self.memory.engram_full_projection,
            "engram_projection_gather": self.memory.engram_projection_gather,
        }

    def draft_weight_fingerprint_fields(self) -> dict[str, Any]:
        """Return TP-invariant draft-weight-layout fields for ``--reuse-weights`` & LCM combine checks."""
        fields: dict[str, Any] = {"markov_embed_host": self.memory.markov_embed_host}
        if self.memory.draft_resident_experts is not None:
            fields["draft_resident_experts"] = self.memory.draft_resident_experts
        return fields

    def has_non_legacy_target_weight_layout(self, *, steering_sidecar_sha256: str | None = None) -> bool:
        """Return True when target weight layout diverges from legacy default cores."""
        return (
            steering_sidecar_sha256 is not None
            or self.target_weight_fingerprint_fields() != self._LEGACY_TARGET_WEIGHT_FIELDS
        )

    def has_non_legacy_draft_weight_layout(self) -> bool:
        """Return True when draft weight layout diverges from legacy default cores."""
        return self.draft_weight_fingerprint_fields() != self._LEGACY_DRAFT_WEIGHT_FIELDS

    def target_weight_layout_fingerprint(self, *, steering_sidecar_sha256: str | None = None) -> str:
        """Stable SHA-256 fingerprint of target-weight layout for ``--reuse-weights`` checks."""
        payload = self.target_weight_fingerprint_fields()
        if steering_sidecar_sha256 is not None:
            payload["steering_sidecar_sha256"] = steering_sidecar_sha256
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def draft_weight_layout_fingerprint(self) -> str:
        """Stable SHA-256 fingerprint of draft-weight layout for ``--reuse-weights`` checks."""
        payload = self.draft_weight_fingerprint_fields()
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def to_metadata(self) -> dict[str, Any]:
        """Serialize policy to a JSON-compatible dictionary for package/memory reporting."""
        raw = asdict(self)
        raw["decode"]["engram_side_layers"] = sorted(self.decode.engram_side_layers)
        if self.prefill.prefill_graphs is not None:
            raw["prefill"]["prefill_graphs"] = list(self.prefill.prefill_graphs)
        if self.prefill.prefill_skip_suffix is not None:
            raw["prefill"]["prefill_skip_suffix"] = list(self.prefill.prefill_skip_suffix)
        if self.prefill.row_shard_weights is not None:
            raw["prefill"]["row_shard_weights"] = list(self.prefill.row_shard_weights)
        return raw
