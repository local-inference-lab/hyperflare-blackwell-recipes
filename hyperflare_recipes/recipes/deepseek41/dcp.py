# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Grouped-superpage Decode Context Parallelism (DCP in {2, 3, 4}) geometry and runtime ops for DeepSeek-V4.1 Flash.

This module implements grouped-superpage DCP geometry, sharding descriptors,
block-expansion helpers, and runtime operators across ``D`` in ``{2, 3, 4}`` ranks:

- Each logical superpage spans ``PAGE_TOKENS = 128 * D`` global tokens
  (``LOCAL_PAGE_TOKENS = 128`` local tokens per rank).
- Intra-superpage interleaving uses ``GROUP_TOKENS = 16`` tokens per chunk
  (cycle = ``16 * D`` tokens), assigning global token ``t`` to rank
  ``(t // 16) % D``. This keeps both ``ratio=2`` token pairs ``(2k, 2k+1)``
  (``8`` records/chunk) and ``L20``'s 8-record hierarchical candidate blocks
  (``2`` aligned blocks/chunk) within one rank.
- ``DCPShards`` holds rank-local and subgroup rank tensors for rank-agnostic AOT
  compilation, and ``filter_expand_dcp_blocks_tensor`` filters and compacts global
  block indices into rank-local candidate records (backed on CUDA by a Triton
  prefix-sum compaction kernel).
- Runtime operators ``PreparedDCPKVGather`` (``flare::dcp_kv_gather``),
  ``PreparedDCPTopK``, ``PreparedDCPKVReconstruct``
  (``flare::dcp_kv_reconstruct_dynamic``), and ``DCPContext`` provide
  rank-local KV gather, distributed top-K merge, and dynamic SM-P2P active-KV /
  index prefill reconstruction (AoS 288 B/rec NVFP4 latents and planar SoA
  68 B/rec MXFP4 index pages).

Planned recipe integration (designed, not yet wired into CLI/pool/bootstrap/
attention/decoder in this PR): wiring ``DCPContext`` and these operators across
the 38 MLA consumer layers, 4 KV-source layers (L2, L8, L14 at ``ratio=2``; L20
at ``ratio=1``), and 8 index-source layers (L2, L8, L14, L20, L24, L28, L32, L36).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import itertools
import weakref

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl

from ignition.preparation.tuning import declare, register_finalizer

from hyperflare_recipes.components.row_ownership import (
    _capture_accepts_stream,
    _runtime_in_capture_context,
    enter_runtime_capture,
)

from .pool import (
    COMPRESSED_RECORD_BYTES as NVFP4_LATENT_RECORD_BYTES,
    INDEX_RECORD_BYTES,
    PAGE_TOKENS as LOCAL_PAGE_TOKENS,
)


def local_to_global_dcp_index(
    local_indices: torch.Tensor,
    rank: int,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Map rank-local record/block indices to global DCP indices (preserving < 0 as -1).

    Recipe-owned pure-PyTorch reference definition parity-tested against
    ``b12x.attention.dsa_indexer`` so geometry/CPU paths remain independent of
    companion ``b12x`` builds.
    """
    rank = int(rank)
    world_size = int(world_size)
    group_records = int(group_records)
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} out of range for world_size={world_size}")
    if group_records < 1:
        raise ValueError(f"group_records must be positive, got {group_records}")
    if local_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"local_indices must be int32 or int64, got {local_indices.dtype}")
    valid = local_indices >= 0
    safe = torch.where(valid, local_indices.to(torch.int64), torch.zeros_like(local_indices, dtype=torch.int64))
    group = torch.div(safe, group_records, rounding_mode="trunc")
    rem = safe - group * group_records
    global_idx = (group * world_size + rank) * group_records + rem
    return torch.where(
        valid,
        global_idx.to(local_indices.dtype),
        torch.full_like(local_indices, -1),
    )


def global_to_local_dcp_index(
    global_indices: torch.Tensor,
    rank: int,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Filter global DCP indices to ``rank`` and map to rank-local indices (-1 if unowned/invalid)."""
    rank = int(rank)
    world_size = int(world_size)
    group_records = int(group_records)
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} out of range for world_size={world_size}")
    if group_records < 1:
        raise ValueError(f"group_records must be positive, got {group_records}")
    if global_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"global_indices must be int32 or int64, got {global_indices.dtype}")
    valid = global_indices >= 0
    safe = torch.where(valid, global_indices.to(torch.int64), torch.zeros_like(global_indices, dtype=torch.int64))
    global_group = torch.div(safe, group_records, rounding_mode="trunc")
    owned = valid & ((global_group % world_size) == rank)
    cycle = torch.div(global_group, world_size, rounding_mode="trunc")
    rem = safe - global_group * group_records
    local_idx = cycle * group_records + rem
    return torch.where(
        owned,
        local_idx.to(global_indices.dtype),
        torch.full_like(global_indices, -1),
    )


def filter_expand_dcp_blocks(
    global_block_indices: torch.Tensor,
    rank: int,
    world_size: int,
    group_blocks: int = 2,
    *,
    block_size: int = 8,
    local_lengths: torch.Tensor | None = None,
    compact: bool = True,
    out_indices: torch.Tensor | None = None,
    out_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter global block IDs owned by ``rank`` and expand ``block_size``x."""
    rank = int(rank)
    world_size = int(world_size)
    gb = int(group_blocks)
    bs = int(block_size)
    if global_block_indices.ndim != 2:
        raise ValueError(
            f"global_block_indices must be 2D [rows, num_blocks], got shape {tuple(global_block_indices.shape)}"
        )
    if gb < 1 or bs < 1:
        raise ValueError(
            f"group_blocks ({group_blocks}) and block_size ({block_size}) must be positive"
        )
    if gb * bs != GROUP_TOKENS:
        raise ValueError(f"group_blocks * block_size ({gb * bs}) must equal GROUP_TOKENS ({GROUP_TOKENS})")
    group_blocks = gb
    block_size = bs
    rows, num_blocks = (int(v) for v in global_block_indices.shape)
    out_width = num_blocks * block_size
    device = global_block_indices.device
    local_blocks = global_to_local_dcp_index(
        global_block_indices.to(torch.int64),
        rank=rank,
        world_size=world_size,
        group_records=group_blocks,
    )
    valid_block = local_blocks >= 0
    offsets = torch.arange(block_size, device=device, dtype=torch.int64).view(1, 1, block_size)
    expanded = (local_blocks.unsqueeze(-1) * block_size + offsets).reshape(rows, out_width)
    valid_rec = valid_block.unsqueeze(-1).expand(rows, num_blocks, block_size).reshape(rows, out_width)
    if local_lengths is not None:
        valid_rec = valid_rec & (expanded < local_lengths.to(torch.int64).unsqueeze(1))
    neg_one = torch.full((1, 1), -1, dtype=torch.int32, device=device)
    expanded_i32 = torch.where(valid_rec, expanded.to(torch.int32), neg_one)
    counts = valid_rec.sum(dim=1, dtype=torch.int32)
    result_indices = (
        torch.full((rows, out_width), -1, dtype=torch.int32, device=device)
        if out_indices is None
        else out_indices
    )
    if out_lengths is None:
        result_lengths = counts
    else:
        out_lengths.copy_(counts)
        result_lengths = out_lengths
    if not compact:
        result_indices.copy_(expanded_i32)
        return result_indices, result_lengths
    if out_width > 0 and rows > 0:
        valid_pos = torch.cumsum(valid_rec.to(torch.int64), dim=1) - 1
        invalid_pos = (
            counts.to(torch.int64).unsqueeze(1)
            + torch.cumsum((~valid_rec).to(torch.int64), dim=1)
            - 1
        )
        dst_pos = torch.where(valid_rec, valid_pos, invalid_pos)
        result_indices.scatter_(1, dst_pos, expanded_i32)
    else:
        result_indices.fill_(-1)
    return result_indices, result_lengths


GROUP_TOKENS = 16
DCP_TOPK = 512
DCP_BLOCK_TOPK = 2048
DCP_BLOCK_SIZE = 8
DCP_GROUP_BLOCKS = GROUP_TOKENS // DCP_BLOCK_SIZE  # 2 aligned 8-record blocks per chunk
DCP_GATHER_INDEXED_PAGE_SIZE = 64
INDEX_DATA_BYTES = 64
INDEX_SCALE_BYTES = 4
DCP_RECON_R1_MAX_SUPERPAGES = 683  # ceil(262144 / 384) = 683 -> 262,272 tokens (~72.04 MiB latent at r=1)
# Downstream max_shard_bytes staging chunk-sizing budget (<= 8 MiB/rank) for PCIeDCPKVReconstruct.
DCP_RECON_MAX_CHUNK_BYTES = 8 << 20

_KV_GATHER_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_KV_GATHER_HANDLES = itertools.count()
_DYNAMIC_RECON_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_DYNAMIC_RECON_HANDLES = itertools.count()
_SESSION_PREPARED_VARIANTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _register_runtime_finalizer_once(session, runtime, variant_key, callback) -> bool:
    """Register ``callback`` on ``session`` at most once per ``(session, runtime, variant_key)``."""
    if session is None:
        register_finalizer(None, callback)
        return True
    try:
        by_runtime = _SESSION_PREPARED_VARIANTS.get(session)
        if by_runtime is None:
            by_runtime = weakref.WeakKeyDictionary()
            _SESSION_PREPARED_VARIANTS[session] = by_runtime
        variants = by_runtime.get(runtime)
        if variants is None:
            variants = set()
            by_runtime[runtime] = variants
        if variant_key in variants:
            return False
        variants.add(variant_key)
    except TypeError:
        pass
    register_finalizer(session, callback)
    return True


def _require_b12x_kv_gather():
    try:
        from b12x.comm.pcie import pcie_dcp_kv_gather
    except ImportError as exc:
        raise RuntimeError(
            "DeepSeek V4.1 DCP KV gather requires b12x.comm.pcie.pcie_dcp_kv_gather "
            "(local-inference-lab/flashinfer#581)"
        ) from exc
    return pcie_dcp_kv_gather


def as_compressed_mla_kv_view(
    scratch_view: torch.Tensor,
    *,
    indexed_page_size: int = DCP_GATHER_INDEXED_PAGE_SIZE,
):
    return _require_b12x_kv_gather().as_compressed_mla_kv_view(
        scratch_view, indexed_page_size=indexed_page_size
    )


def kv_gather_reference(*args, **kwargs):
    return _require_b12x_kv_gather().kv_gather_reference(*args, **kwargs)


def dcp_tile_rows(total_rows: int, max_tile: int) -> int:
    """Return the largest positive divisor of ``total_rows`` not exceeding ``max_tile``."""
    n = int(total_rows)
    cap = min(n, int(max_tile))
    if n <= 0 or cap <= 0:
        raise ValueError(f"total_rows ({total_rows}) and max_tile ({max_tile}) must be positive")
    for cand in range(cap, 0, -1):
        if n % cand == 0:
            return cand
    return 1



def dcp_global_record_counts(positions: torch.Tensor, ratio: int) -> torch.Tensor:
    """Return int32 global compressed record counts ``(pos + 1) // ratio`` (0 for inactive rows)."""
    r = int(ratio)
    if r not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    live = positions >= 0
    safe = positions.clamp_min(0).to(torch.int64)
    return torch.where(live, torch.div(safe + 1, r, rounding_mode="trunc"), 0).to(torch.int32)


def dcp_recon_latent_pages(max_superpages: int, ratio: int, world_size: int) -> int:
    """Return number of 64-record linear NVFP4 pages needed to reconstruct ``max_superpages``."""
    mp = int(max_superpages)
    w = int(world_size)
    if mp < 0:
        raise ValueError(f"max_superpages must be non-negative, got {max_superpages!r}")
    if w != 1 and w not in SUPPORTED_DCP_DEGREES:
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {world_size!r}")
    total_recs = mp * w * local_page_records_for_ratio(ratio)
    return total_recs // DCP_GATHER_INDEXED_PAGE_SIZE


def dcp_recon_index_pages(max_superpages: int, world_size: int) -> int:
    """Return number of ``(128 // ratio)``-record linear MXFP4 index pages for ``max_superpages``."""
    mp = int(max_superpages)
    w = int(world_size)
    if mp < 0:
        raise ValueError(f"max_superpages must be non-negative, got {max_superpages!r}")
    if w != 1 and w not in SUPPORTED_DCP_DEGREES:
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {world_size!r}")
    return mp * w


SUPPORTED_DCP_DEGREES = (2, 3, 4)


def dcp_recon_r1_max_superpages(dcp_degree: int) -> int:
    """Return max superpages for ratio=1 active-KV reconstruction (~72 MiB latent, ~262K ctx)."""
    degree = int(dcp_degree)
    if degree == 2:
        return 1024  # 1024 * 256 = 262,144 tokens (72 MiB latent)
    if degree == 3:
        return DCP_RECON_R1_MAX_SUPERPAGES  # 683 * 384 = 262,272 tokens (~72.04 MiB latent)
    if degree == 4:
        return 512  # 512 * 512 = 262,144 tokens (72 MiB latent)
    raise ValueError(f"unsupported DCP degree for r=1 prefill reconstruction: {dcp_degree!r} (expected 2, 3, or 4)")


def page_tokens_for_dcp(dcp_degree: int) -> int:
    """Return logical superpage token span: 128 when DCP=1, or 128 * dcp_degree for DCP in (2, 3, 4)."""
    degree = int(dcp_degree)
    if degree != 1 and degree not in SUPPORTED_DCP_DEGREES:
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {dcp_degree!r}")
    return LOCAL_PAGE_TOKENS * degree


def align_dcp_context(context: int, page_tokens: int) -> int:
    """Floor ``context`` down to the largest multiple of ``page_tokens``."""
    ctx = int(context)
    pt = int(page_tokens)
    if pt <= 0:
        raise ValueError(f"page_tokens must be positive, got {page_tokens!r}")
    if ctx < pt:
        raise ValueError(f"context ({ctx}) must be at least page_tokens ({pt})")
    return (ctx // pt) * pt


def group_records_for_ratio(ratio: int) -> int:
    """Return records per rank-interleaving chunk (16 for ratio=1, 8 for ratio=2)."""
    r = int(ratio)
    if r not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    return GROUP_TOKENS // r


def local_page_records_for_ratio(ratio: int) -> int:
    """Return rank-local records per physical page (128 for ratio=1, 64 for ratio=2)."""
    r = int(ratio)
    if r not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    return LOCAL_PAGE_TOKENS // r


def tokens_per_record_for_dcp(ratio: int, dcp_degree: int) -> int:
    """Return logical global tokens per stored record for Helios history_region sizing."""
    r = int(ratio)
    d = int(dcp_degree)
    if r not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    if d != 1 and d not in SUPPORTED_DCP_DEGREES:
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {dcp_degree!r}")
    return r * d


@dataclass(frozen=True)
class DCPShards:
    """Rank-local DCP shard descriptor with device rank tensor for rank-agnostic AOT compilation.

    When ``world < tp_world`` (e.g. sub-group ``DCP=2`` on ``TP=4`` with mirrored pairs
    ``{0, 1}`` and ``{2, 3}``), ``rank`` is the subgroup-local rank (``global_rank % world``)
    and ``group_ranks`` is a 1D ``int64`` device tensor of global TP ranks in this subgroup so
    rank-agnostic AOT graphs can slice RSA tensors identically across all TP ranks.
    """

    rank: int = 0
    world: int = 1
    index: torch.Tensor | None = None
    group_ranks: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if (self.world != 1 and self.world not in SUPPORTED_DCP_DEGREES) or not 0 <= self.rank < self.world:
            raise ValueError(
                f"DeepSeek V4.1 DCP requires world in (1, 2, 3, 4) and 0 <= rank < world, "
                f"got rank={self.rank}, world={self.world}"
            )
        if self.world > 1 and (
            self.index is None
            or self.index.shape != (1,)
            or self.index.dtype != torch.int64
        ):
            raise ValueError(
                "DeepSeek V4.1 DCP shards require rank as a 1-element int64 device tensor"
            )
        if self.group_ranks is not None and (
            self.group_ranks.shape != (self.world,)
            or self.group_ranks.dtype != torch.int64
        ):
            raise ValueError(
                f"DeepSeek V4.1 DCP group_ranks must be int64 ({self.world},), "
                f"got shape={tuple(self.group_ranks.shape)} dtype={self.group_ranks.dtype}"
            )

    @classmethod
    def on(
        cls,
        rank: int,
        world: int,
        device,
        *,
        global_rank: int | None = None,
        tp_world: int | None = None,
    ) -> "DCPShards":
        w = int(world)
        r = int(rank)
        if (w != 1 and w not in SUPPORTED_DCP_DEGREES) or not 0 <= r < w:
            raise ValueError(
                f"DeepSeek V4.1 DCP requires world in (1, 2, 3, 4) and 0 <= rank < world, "
                f"got rank={r}, world={w}"
            )
        if tp_world is not None:
            tp_w = int(tp_world)
            if tp_w < w or tp_w % w != 0:
                raise ValueError(
                    f"DeepSeek V4.1 DCP requires tp_world >= world and tp_world % world == 0, "
                    f"got tp_world={tp_w}, world={w}"
                )
        else:
            tp_w = None
        if global_rank is not None:
            gr = int(global_rank)
            upper = w if tp_w is None else tp_w
            if not 0 <= gr < upper:
                raise ValueError(
                    f"DeepSeek V4.1 DCP requires 0 <= global_rank < {upper}, got global_rank={gr}"
                )
            if gr % w != r:
                raise ValueError(
                    f"DeepSeek V4.1 DCP requires rank == global_rank % world, "
                    f"got rank={r}, global_rank={gr}, world={w}"
                )
        elif w > 1 and tp_w is not None and tp_w > w:
            raise ValueError(
                "DeepSeek V4.1 sub-group DCP (1 < world < tp_world) requires explicit global_rank"
            )
        else:
            gr = r
        dev = torch.device(device)
        idx = torch.tensor([r], dtype=torch.int64, device=dev) if w > 1 else None
        grp_ranks = None
        if w > 1 and tp_w is not None and tp_w > w:
            base = (gr // w) * w
            grp_ranks = torch.tensor(list(range(base, base + w)), dtype=torch.int64, device=dev)
        if dev.type == "cuda":
            from ignition.preparation.persistent import persistent_copy
            from ignition.preparation.tensor_metadata import record_numeric_tensor

            if idx is not None:
                idx = persistent_copy(idx)
                record_numeric_tensor(idx)
            if grp_ranks is not None:
                grp_ranks = persistent_copy(grp_ranks)
                record_numeric_tensor(grp_ranks)
        return cls(rank=r, world=w, index=idx, group_ranks=grp_ranks)

    @property
    def enabled(self) -> bool:
        return self.world > 1

    @property
    def owner(self):
        return 0 if self.index is None else self.index

    @property
    def page_tokens(self) -> int:
        return LOCAL_PAGE_TOKENS * self.world


def _validate_dcp_rank(rank: int | torch.Tensor, world_size: int) -> int | torch.Tensor:
    """Validate scalar int or 1-element int32/int64 rank tensor without device sync."""
    if isinstance(rank, torch.Tensor):
        if rank.numel() != 1 or rank.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"rank tensor must be 1-element int32/int64, got {rank.dtype} {tuple(rank.shape)}"
            )
        return rank
    r = int(rank)
    if not 0 <= r < world_size:
        raise ValueError(f"rank {r} out of range for world_size={world_size}")
    return r


def dcp_local_record_counts(
    global_lengths: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Count locally-owned records among global records ``[0, max(global_lengths, 0))``."""
    w = int(world_size)
    g = int(group_records)
    if w < 1 or g < 1:
        raise ValueError(f"world_size ({world_size}) and group_records ({group_records}) must be positive")
    validated_rank = _validate_dcp_rank(rank, w)
    gl = global_lengths.clamp_min(0).to(torch.int64)
    if w == 1:
        return gl.to(torch.int32)
    span = g * w
    r = (
        validated_rank.reshape(()).to(dtype=torch.int64, device=gl.device)
        if isinstance(validated_rank, torch.Tensor)
        else validated_rank
    )
    full_cycles = torch.div(gl, span, rounding_mode="trunc")
    rem = gl - full_cycles * span
    local = full_cycles * g + (rem - r * g).clamp(0, g)
    return local.to(torch.int32)


def dcp_force_newest_rows(
    positions: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    *,
    group_tokens: int = GROUP_TOKENS,
) -> torch.Tensor:
    """Return int32 [rows] mask: 1 iff row is live and ``rank`` owns global newest position."""
    w = int(world_size)
    g = int(group_tokens)
    if w < 1 or g < 1:
        raise ValueError(f"world_size ({world_size}) and group_tokens ({group_tokens}) must be positive")
    validated_rank = _validate_dcp_rank(rank, w)
    live = positions >= 0
    if w == 1:
        return live.to(torch.int32)
    safe_pos = positions.clamp_min(0).to(torch.int64)
    r = (
        validated_rank.reshape(()).to(dtype=torch.int64, device=positions.device)
        if isinstance(validated_rank, torch.Tensor)
        else validated_rank
    )
    owner = torch.div(safe_pos, g, rounding_mode="trunc") % w
    return (live & (owner == r)).to(torch.int32)


def dcp_local_slots(
    positions: torch.Tensor,
    pages: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    ratio: int,
) -> torch.Tensor:
    """Map global positions to local physical cache slots, or -1 if inactive/unowned."""
    w = int(world_size)
    r_comp = int(ratio)
    if w != 1 and w not in SUPPORTED_DCP_DEGREES:
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {world_size!r}")
    if r_comp not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    validated_rank = _validate_dcp_rank(rank, w)
    live = (positions >= 0) & (pages >= 0)
    safe_pos = positions.clamp_min(0).to(torch.int64)
    page_l = pages.to(torch.int64)
    local_page_recs = LOCAL_PAGE_TOKENS // r_comp
    if w == 1:
        return torch.where(
            live,
            page_l * local_page_recs + torch.div(safe_pos % LOCAL_PAGE_TOKENS, r_comp, rounding_mode="trunc"),
            -1,
        )
    page_toks = LOCAL_PAGE_TOKENS * w
    within = safe_pos % page_toks
    group_in_super = torch.div(within, GROUP_TOKENS, rounding_mode="trunc")
    owner = group_in_super % w
    local_group = torch.div(group_in_super, w, rounding_mode="trunc")
    offset_in_group = within - group_in_super * GROUP_TOKENS
    local_tok = local_group * GROUP_TOKENS + offset_in_group
    local_rec = torch.div(local_tok, r_comp, rounding_mode="trunc")
    r_val = (
        validated_rank.reshape(()).to(dtype=torch.int64, device=positions.device)
        if isinstance(validated_rank, torch.Tensor)
        else validated_rank
    )
    owned = live & (owner == r_val)
    return torch.where(owned, page_l * local_page_recs + local_rec, -1)


def local_to_global_dcp_index_tensor(
    local_indices: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Rank-tensor-compatible version of ``local_to_global_dcp_index``."""
    if not isinstance(rank, torch.Tensor):
        return local_to_global_dcp_index(local_indices, int(rank), int(world_size), int(group_records))
    w = int(world_size)
    g = int(group_records)
    if w < 1:
        raise ValueError(f"world_size must be positive, got {w}")
    validated_rank = _validate_dcp_rank(rank, w)
    if g < 1:
        raise ValueError(f"group_records must be positive, got {g}")
    if local_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"local_indices must be int32 or int64, got {local_indices.dtype}")
    valid = local_indices >= 0
    safe = torch.where(valid, local_indices.to(torch.int64), torch.zeros_like(local_indices, dtype=torch.int64))
    group = torch.div(safe, g, rounding_mode="trunc")
    rem = safe - group * g
    r = validated_rank.reshape(()).to(dtype=torch.int64, device=local_indices.device)
    global_idx = (group * w + r) * g + rem
    return torch.where(valid, global_idx.to(local_indices.dtype), torch.full_like(local_indices, -1))


def warmup_filter_expand_dcp_blocks_triton(
    device: torch.device | str,
    world_size: int,
    group_blocks: int = DCP_GROUP_BLOCKS,
    *,
    block_size: int = DCP_BLOCK_SIZE,
    has_local_len: bool = True,
    rows: int = 1,
    num_blocks: int = DCP_BLOCK_TOPK,
    gbi_dtype: torch.dtype = torch.int32,
    local_lengths_dtype: torch.dtype = torch.int32,
):
    """Pre-compile and initialize ``_dcp_filter_expand_compact_kernel`` before CUDA graph capture."""
    w = int(world_size)
    gb = int(group_blocks)
    bs = int(block_size)
    rows_i = int(rows)
    num_blocks_i = int(num_blocks)
    if w < 1 or gb < 1 or bs < 1 or (bs & (bs - 1)) != 0 or bs > 32:
        raise ValueError(
            f"world_size ({world_size}) and group_blocks ({group_blocks}) must be positive, "
            f"and block_size ({block_size}) must be a power of two <= 32"
        )
    if gb * bs != GROUP_TOKENS:
        raise ValueError(f"group_blocks * block_size ({gb * bs}) must equal GROUP_TOKENS ({GROUP_TOKENS})")
    if rows_i < 1 or num_blocks_i < 1:
        raise ValueError(f"rows ({rows}) and num_blocks ({num_blocks}) must be positive")
    width = num_blocks_i * bs
    if width > (1 << 31) - 1:
        raise ValueError(f"expanded candidate width ({width}) exceeds int32 range")
    if gbi_dtype not in (torch.int32, torch.int64):
        raise ValueError(f"gbi_dtype must be torch.int32 or torch.int64, got {gbi_dtype}")
    if local_lengths_dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"local_lengths_dtype must be torch.int32 or torch.int64, got {local_lengths_dtype}"
        )
    dev = torch.device(device)
    if dev.type != "cuda" or _dcp_filter_expand_compact_kernel is None:
        return None
    from ignition.preparation.triton import warmup_triton

    gbi = torch.empty((rows_i, num_blocks_i), dtype=gbi_dtype, device=dev)
    rank_t = torch.zeros((1,), dtype=torch.int64, device=dev)
    len_t = torch.empty((rows_i,), dtype=local_lengths_dtype, device=dev) if has_local_len else gbi
    out = torch.empty((rows_i, width), dtype=torch.int32, device=dev)
    counts = torch.empty((rows_i,), dtype=torch.int32, device=dev)
    compiled = warmup_triton(
        _dcp_filter_expand_compact_kernel,
        (gbi, rank_t, len_t, out, counts, num_blocks_i, gbi.stride(0), out.stride(0)),
        (rows_i,),
        WORLD=w,
        GB=gb,
        BS=bs,
        HAS_LOCAL_LEN=bool(has_local_len),
        BLOCK_B=256,
        FILL_BLK=1024,
        num_warps=8,
    )
    init_handles = getattr(compiled, "_init_handles", None)
    if callable(init_handles):
        init_handles()
    return compiled


def filter_expand_dcp_blocks_tensor(
    global_block_indices: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_blocks: int = DCP_GROUP_BLOCKS,
    *,
    block_size: int = DCP_BLOCK_SIZE,
    local_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-tensor-compatible version of ``filter_expand_dcp_blocks``.

    On CUDA with power-of-2 ``block_size <= 32`` (e.g. L20 ``block_size=8``), runs a single
    fused Triton prefix-sum compact kernel (1 CTA/row, zero CUB argsort / 11-kernel overhead)
    with bit-exact ordering parity against ``torch.argsort(..., stable=True)``.
    """
    if global_block_indices.ndim != 2 or global_block_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "global_block_indices must be a 2D int32/int64 tensor, "
            f"got ndim={global_block_indices.ndim} dtype={global_block_indices.dtype}"
        )
    w = int(world_size)
    gb = int(group_blocks)
    bs = int(block_size)
    if w < 1 or gb < 1 or bs < 1:
        raise ValueError(
            f"world_size ({world_size}), group_blocks ({group_blocks}), and block_size ({block_size}) must be positive"
        )
    if gb * bs != GROUP_TOKENS:
        raise ValueError(f"group_blocks * block_size ({gb * bs}) must equal GROUP_TOKENS ({GROUP_TOKENS})")
    rows, num_blocks = int(global_block_indices.shape[0]), int(global_block_indices.shape[1])
    width = num_blocks * bs
    if width > (1 << 31) - 1:
        raise ValueError(f"expanded candidate width ({width}) exceeds int32 range")
    device = global_block_indices.device
    if local_lengths is not None and (
        local_lengths.ndim != 1
        or int(local_lengths.shape[0]) != rows
        or local_lengths.dtype not in (torch.int32, torch.int64)
        or local_lengths.device != device
    ):
        raise ValueError(
            f"local_lengths must be 1D int32/int64 ({rows},) on {device}, "
            f"got {tuple(local_lengths.shape)} {local_lengths.dtype} on {local_lengths.device}"
        )
    validated_rank = _validate_dcp_rank(rank, w)
    if device.type == "cuda" and (
        torch.compiler.is_compiling()
        or get_proxy_mode() is not None
        or torch.cuda.is_current_stream_capturing()
    ):
        if isinstance(validated_rank, torch.Tensor):
            if validated_rank.device != device:
                raise RuntimeError(
                    "filter_expand_dcp_blocks_tensor requires a device rank tensor during CUDA graph capture or AOT compilation"
                )
        elif w > 1:
            raise RuntimeError(
                "filter_expand_dcp_blocks_tensor requires a device rank tensor during CUDA graph capture or AOT compilation"
            )
    if rows == 0 or num_blocks == 0:
        return (
            torch.full((rows, width), -1, dtype=torch.int32, device=device),
            torch.zeros((rows,), dtype=torch.int32, device=device),
        )
    if (
        device.type == "cuda"
        and _dcp_filter_expand_compact_kernel is not None
        and bs > 0
        and (bs & (bs - 1)) == 0
        and bs <= 32
    ):
        gbi_c = global_block_indices.contiguous()
        if isinstance(validated_rank, torch.Tensor):
            rank_1d = validated_rank.reshape(1)
            rank_t = (
                rank_1d
                if rank_1d.dtype == torch.int64 and rank_1d.device == device
                else rank_1d.to(dtype=torch.int64, device=device)
            )
        elif w == 1:
            rank_t = torch.zeros((1,), dtype=torch.int64, device=device)
        else:
            rank_t = torch.tensor([validated_rank], dtype=torch.int64, device=device)
        out = torch.empty((rows, width), dtype=torch.int32, device=device)
        counts = torch.empty((rows,), dtype=torch.int32, device=device)
        has_len = local_lengths is not None
        # When HAS_LOCAL_LEN=False the kernel never dereferences local_lengths_ptr;
        # pass read-only gbi_c as a non-aliasing placeholder instead of mutable counts.
        len_t = local_lengths.contiguous() if has_len else gbi_c
        torch.library.wrap_triton(_dcp_filter_expand_compact_kernel)[(rows,)](
            gbi_c,
            rank_t,
            len_t,
            out,
            counts,
            num_blocks,
            gbi_c.stride(0),
            out.stride(0),
            WORLD=w,
            GB=gb,
            BS=bs,
            HAS_LOCAL_LEN=has_len,
            BLOCK_B=256,
            FILL_BLK=1024,
            num_warps=8,
        )
        return out, counts
    if not isinstance(validated_rank, torch.Tensor):
        return filter_expand_dcp_blocks(
            global_block_indices,
            validated_rank,
            w,
            gb,
            block_size=bs,
            local_lengths=local_lengths,
            compact=True,
        )
    valid = global_block_indices >= 0
    safe_b = torch.where(valid, global_block_indices.to(torch.int64), torch.zeros_like(global_block_indices, dtype=torch.int64))
    global_group = torch.div(safe_b, gb, rounding_mode="trunc")
    r = validated_rank.reshape(()).to(dtype=torch.int64, device=device)
    owned_block = valid & ((global_group % w) == r)
    cycle = torch.div(global_group, w, rounding_mode="trunc")
    rem = safe_b - global_group * gb
    local_block = cycle * gb + rem
    offs = torch.arange(bs, dtype=torch.int64, device=device).view(1, 1, bs)
    expanded = local_block.unsqueeze(-1) * bs + offs
    exp_valid = owned_block.unsqueeze(-1).expand(rows, num_blocks, bs)
    if local_lengths is not None:
        exp_valid = exp_valid & (expanded < local_lengths.to(torch.int64).view(rows, 1, 1))
    flat_vals = torch.where(exp_valid, expanded.to(torch.int32), -1).reshape(rows, width)
    flat_mask = exp_valid.reshape(rows, width)
    # Compact valid entries densely to the front with -1 trailing padding (static-shape, graph-safe).
    counts = flat_mask.sum(dim=1, dtype=torch.int32)
    # Sort descending by validity using stable argsort on int8 mask (1 before 0).
    order = torch.argsort(flat_mask.to(torch.int8), dim=1, descending=True, stable=True)
    compacted = torch.gather(flat_vals, 1, order)
    col = torch.arange(width, dtype=torch.int32, device=device).view(1, width)
    compacted = torch.where(col < counts.unsqueeze(1), compacted, -1)
    return compacted.contiguous(), counts.contiguous()


@triton.jit(
    do_not_specialize=["num_blocks", "gbi_stride", "out_stride"],
    do_not_specialize_on_alignment=[
        "gbi_ptr",
        "rank_ptr",
        "local_lengths_ptr",
        "out_ptr",
        "counts_ptr",
    ],
)
def _dcp_filter_expand_compact_kernel(
    gbi_ptr,
    rank_ptr,
    local_lengths_ptr,
    out_ptr,
    counts_ptr,
    num_blocks,
    gbi_stride,
    out_stride,
    WORLD: tl.constexpr,
    GB: tl.constexpr,
    BS: tl.constexpr,
    HAS_LOCAL_LEN: tl.constexpr,
    BLOCK_B: tl.constexpr,
    FILL_BLK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    my_rank = tl.load(rank_ptr).to(tl.int64)
    local_len = tl.load(local_lengths_ptr + row).to(tl.int64) if HAS_LOCAL_LEN else 0
    row_count = tl.zeros((), dtype=tl.int32)
    b_offs = tl.arange(0, BLOCK_B)
    j_offs = tl.arange(0, BS)
    gbi_row = row * gbi_stride
    out_row = row * out_stride
    for b_base in range(0, num_blocks, BLOCK_B):
        col_b = b_base + b_offs
        in_bounds = col_b < num_blocks
        b_val = tl.load(gbi_ptr + gbi_row + col_b, mask=in_bounds, other=-1).to(tl.int64)
        valid_b = in_bounds & (b_val >= 0)
        safe_b = tl.where(valid_b, b_val, 0)
        global_group = safe_b // GB
        owned = valid_b & ((global_group % WORLD) == my_rank)
        local_block = (global_group // WORLD) * GB + (safe_b - global_group * GB)
        base_rec = local_block * BS
        if HAS_LOCAL_LEN:
            rem = tl.minimum(tl.maximum(local_len - base_rec, 0), BS).to(tl.int32)
            n_valid = tl.where(owned, rem, 0)
        else:
            n_valid = tl.where(owned, BS, 0).to(tl.int32)
        incl = tl.cumsum(n_valid, axis=0)
        excl = incl - n_valid
        chunk_total = tl.sum(n_valid, axis=0)
        dst_col = (row_count + excl[:, None] + j_offs[None, :]).to(tl.int64)
        emit_mask = j_offs[None, :] < n_valid[:, None]
        emit_val = (base_rec[:, None] + j_offs[None, :]).to(tl.int32)
        tl.store(out_ptr + out_row + dst_col, emit_val, mask=emit_mask)
        row_count = row_count + chunk_total
    tl.store(counts_ptr + row, row_count)
    width = (tl.zeros((), dtype=tl.int64) + num_blocks) * BS
    f_offs = tl.arange(0, FILL_BLK).to(tl.int64)
    neg_ones = tl.full((FILL_BLK,), -1, dtype=tl.int32)
    f_base = row_count.to(tl.int64)
    while f_base < width:
        c = f_base + f_offs
        tl.store(out_ptr + out_row + c, neg_ones, mask=c < width)
        f_base = f_base + FILL_BLK


def reset_kv_gather_slots(kv_gather) -> None:
    """Reset ping-pong gather slots to slot 0 via ``reset_slots()`` or guarded state reset."""
    if kv_gather is None:
        return
    reset_fn = getattr(kv_gather, "reset_slots", None)
    if callable(reset_fn):
        reset_fn()
        return
    if hasattr(kv_gather, "_next_slot"):
        kv_gather._next_slot = 0
    if hasattr(kv_gather, "_last_slot"):
        kv_gather._last_slot = None


class _KVGatherCaptureAdapter:
    """Expose ``capture(stream=...)`` for ``ignition.preparation.capture`` with deterministic slot-0 start."""

    def __init__(self, runtime):
        self.runtime = runtime
        cap_fn = getattr(runtime, "capture", None)
        self._accepts_stream = _capture_accepts_stream(cap_fn) if callable(cap_fn) else False

    @contextmanager
    def capture(self, stream=None):
        with enter_runtime_capture(self.runtime, stream=stream, accepts_stream=self._accepts_stream):
            # Call 0 inside capture() always issues an entry block_pair_barrier,
            # so slot 0 is guaranteed idle and deterministic across all captured graphs.
            reset_kv_gather_slots(self.runtime)
            yield self.runtime


@torch.library.custom_op("flare::dcp_kv_gather", mutates_args=("gathered_kv", "scratch_indices"))
def _dcp_kv_gather_op(
    global_indices: torch.Tensor,
    latent_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_ids: torch.Tensor | None,
    gathered_kv: torch.Tensor,
    scratch_indices: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    op = _KV_GATHER_OWNERS[handle]
    plan = op.plan_req if request_ids is not None else op.plan_no_req
    gather_kwargs = dict(
        group_records=op.group_records,
        local_page_records=op.local_page_records,
        scratch_indices=scratch_indices,
        request_ids=request_ids,
        slot=op.slot,
    )
    if plan is not None:
        gather_kwargs["plan"] = plan
    actual_kv, _ = op.runtime.gather(
        global_indices,
        latent_cache,
        page_table,
        **gather_kwargs,
    )
    if actual_kv.data_ptr() != gathered_kv.data_ptr():
        raise RuntimeError(
            "flare::dcp_kv_gather output view does not alias active PCIeDCPKVGather ping-pong slot; "
            f"expected slot {op.slot}, got mismatched pointer"
        )


@_dcp_kv_gather_op.register_fake
def _dcp_kv_gather_fake(
    global_indices,
    latent_cache,
    page_table,
    request_ids,
    gathered_kv,
    scratch_indices,
    dependencies,
    handle,
):
    pass


class PreparedDCPKVGather:
    """Graph-capture-safe Sender-Push selected-KV NVFP4 gather into ping-pong ``Memory::Peer`` scratch."""

    def __init__(
        self,
        *,
        runtime,
        rows: int,
        ratio: int,
        slot: int,
        session=None,
        coordinator=None,
        name: str | None = None,
        examples=None,
    ) -> None:
        if runtime is None:
            raise RuntimeError(
                "PreparedDCPKVGather requires a PCIeDCPKVGather runtime (local-inference-lab/flashinfer#581)"
            )
        if slot not in (0, 1):
            raise ValueError(f"ping-pong slot must be 0 or 1, got {slot!r}")
        if not 0 < int(rows) <= int(runtime.max_rows):
            raise ValueError(f"rows ({rows}) must be in (0, {runtime.max_rows}]")
        self.runtime = runtime
        self.rows = int(rows)
        self.topk = int(runtime.topk)
        self.record_bytes = int(runtime.record_bytes)
        self.ratio = int(ratio)
        self.group_records = group_records_for_ratio(self.ratio)
        self.local_page_records = local_page_records_for_ratio(self.ratio)
        self.slot = int(slot)
        self.plan_no_req = None
        self.plan_req = None
        rt_device = torch.device(runtime.device)
        self.scratch_view = (
            runtime.scratch_view(self.rows, slot=self.slot)
            if rt_device.type == "cuda"
            else torch.empty(
                (self.rows, self.topk, self.record_bytes),
                dtype=torch.uint8,
                device=rt_device,
            )
        )
        self.mla_kv_view = as_compressed_mla_kv_view(
            self.scratch_view, indexed_page_size=DCP_GATHER_INDEXED_PAGE_SIZE
        )
        self.handle = next(_KV_GATHER_HANDLES)
        _KV_GATHER_OWNERS[self.handle] = self
        has_group = (getattr(runtime, "group", None) or getattr(runtime, "exchange_group", None)) is not None
        if (
            session is not None
            and runtime.__class__.__name__ == "PCIeDCPKVGather"
            and has_group
        ):
            from b12x.comm import pcie

            buffers = _DeclarationBuffers(rt_device, examples=examples, prefix="dcp_kv_gather.")
            g_idx = buffers.zeros((self.rows, self.topk), torch.int32)
            g_idx.fill_(-1)
            cache = buffers.zeros((1, self.local_page_records * self.record_bytes), torch.uint8)
            pt = buffers.zeros((1, 1), torch.int32)
            s_idx = buffers.zeros((self.rows, self.topk), torch.int32)
            req_ids = buffers.zeros((self.rows,), torch.int32)
            base_name = name or f"dcp_kv_gather.r{self.rows}.s{self.slot}"
            common = dict(
                global_indices=g_idx,
                latent_cache=cache,
                page_table=pt,
                group_records=self.group_records,
                local_page_records=self.local_page_records,
                scratch_indices=s_idx,
                slot=self.slot,
                write_scratch_indices=True,
            )
            q_no_req = pcie.owner_query_from_runtime(
                runtime, surface="DcpKvGather.gather", call=common
            )
            self.plan_no_req = pcie.owner_plan(q_no_req, runtime=runtime)
            call_req = {**common, "request_ids": req_ids}
            q_req = pcie.owner_query_from_runtime(
                runtime, surface="DcpKvGather.gather", call=call_req
            )
            self.plan_req = pcie.owner_plan(q_req, runtime=runtime)
            declare(
                session,
                (
                    self.plan_no_req.request(
                        name=f"{base_name}.no_req",
                        prepare_call=lambda state, c=common: pcie.owner_prepared_call(state, **c),
                        collective=pcie.owner_collective(runtime, key=f"{base_name}.no_req"),
                    ),
                    self.plan_req.request(
                        name=f"{base_name}.req",
                        prepare_call=lambda state, c=call_req: pcie.owner_prepared_call(state, **c),
                        collective=pcie.owner_collective(runtime, key=f"{base_name}.req"),
                    ),
                ),
                coordinator=coordinator,
            )
        elif rt_device.type == "cuda":
            prepare_kernel = getattr(runtime, "prepare_kernel", None)
            if callable(prepare_kernel):
                _register_runtime_finalizer_once(
                    session, runtime, ("kv_gather",), self._prepare_kernels
                )

    def _prepare_kernels(self) -> None:
        prepare_kernel = getattr(self.runtime, "prepare_kernel", None)
        if not callable(prepare_kernel):
            return
        prepare_kernel(has_request_ids=False, write_scratch_indices=True)
        prepare_kernel(has_request_ids=True, write_scratch_indices=True)

    def __call__(
        self,
        global_indices: torch.Tensor,
        latent_cache: torch.Tensor,
        page_table: torch.Tensor,
        *,
        request_ids: torch.Tensor | None = None,
        scratch_indices: torch.Tensor | None = None,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.scratch_view.device
        if (
            tuple(global_indices.shape) != (self.rows, self.topk)
            or global_indices.dtype != torch.int32
            or global_indices.device != dev
        ):
            raise ValueError(
                f"global_indices must be int32 {(self.rows, self.topk)} on {dev}, "
                f"got {global_indices.dtype} {tuple(global_indices.shape)} on {global_indices.device}"
            )
        rec_bytes = self.record_bytes
        exp_page_bytes = self.local_page_records * rec_bytes
        valid_latent_shape = (
            (latent_cache.ndim == 2 and int(latent_cache.shape[1]) == exp_page_bytes)
            or (
                latent_cache.ndim == 3
                and int(latent_cache.shape[1]) == self.local_page_records
                and int(latent_cache.shape[2]) == rec_bytes
            )
        )
        if (
            not valid_latent_shape
            or latent_cache.dtype != torch.uint8
            or not latent_cache.is_contiguous()
            or latent_cache.device != dev
        ):
            raise ValueError(
                f"latent_cache must be contiguous uint8 [num_pages, {exp_page_bytes}] or "
                f"[num_pages, {self.local_page_records}, {rec_bytes}] on {dev}, "
                f"got {latent_cache.dtype} {tuple(latent_cache.shape)} on {latent_cache.device} "
                f"contiguous={latent_cache.is_contiguous()}"
            )
        if latent_cache.ndim == 3:
            latent_cache = latent_cache.view(int(latent_cache.shape[0]), exp_page_bytes)
        if (
            page_table.ndim != 2
            or page_table.dtype != torch.int32
            or not page_table.is_contiguous()
            or page_table.device != dev
            or int(page_table.shape[0]) < 1
        ):
            raise ValueError(
                f"page_table must be contiguous int32 [>=1, max_pages] on {dev}, "
                f"got {page_table.dtype} {tuple(page_table.shape)} on {page_table.device} "
                f"contiguous={page_table.is_contiguous()}"
            )
        if request_ids is not None and (
            tuple(request_ids.shape) != (self.rows,)
            or request_ids.dtype not in (torch.int32, torch.int64)
            or request_ids.device != dev
        ):
            raise ValueError(
                f"request_ids must be int32/int64 {(self.rows,)} on {dev}, "
                f"got {request_ids.dtype} {tuple(request_ids.shape)} on {request_ids.device}"
            )
        if scratch_indices is None:
            scratch_indices = torch.empty(
                (self.rows, self.topk),
                dtype=torch.int32,
                device=dev,
            )
        else:
            if (
                tuple(scratch_indices.shape) != (self.rows, self.topk)
                or scratch_indices.dtype != torch.int32
                or not scratch_indices.is_contiguous()
                or scratch_indices.device != dev
            ):
                raise ValueError(
                    f"scratch_indices must be contiguous int32 {(self.rows, self.topk)} on {dev}, "
                    f"got shape={tuple(scratch_indices.shape)} dtype={scratch_indices.dtype} device={scratch_indices.device}"
                )
        _dcp_kv_gather_op(
            global_indices.contiguous(),
            latent_cache,
            page_table,
            None if request_ids is None else request_ids.contiguous(),
            self.scratch_view,
            scratch_indices,
            list(dependencies),
            self.handle,
        )
        return self.mla_kv_view, scratch_indices


class _DeclarationBuffers:
    """Minimal buffer adapter matching ``PreparedOwnerTopK`` / ``PreparedCandidateSelection``."""

    def __init__(self, device, examples=None, prefix: str = "dcp."):
        self.device = device
        self.examples = examples
        self.prefix = prefix
        self._counter = 0

    def zeros(self, shape, dtype):
        self._counter += 1
        if self.examples is not None:
            from ignition.preparation.examples import declaration_tensor

            return declaration_tensor(
                self.examples, f"{self.prefix}{self._counter}", tuple(shape), dtype, self.device
            )
        return torch.zeros(tuple(shape), dtype=dtype, device=self.device)


class PreparedDCPTopK:
    """Exact rank-local -> global top-k merge (``K=512`` or ``K=2048``) over ``PCIeDCPTopKOwnerExchange``.

    Opts into ``PreparedOwnerTopK(..., fused=True)`` to fuse rank-local -> global
    ``GROUP_TOKENS=16`` index conversion directly inside ``owner_topk_fused``
    and broadcasts raw ``int32`` selected IDs via ``SmP2PAllGather`` when available
    (falling back cleanly to ``PreparedOwnedRowBroadcast`` on multi-host RoCE).
    """

    def __init__(
        self,
        rows: int,
        topk: int,
        *,
        group_records: int,
        shards: DCPShards,
        owner_runtime,
        reduction_runtime=None,
        allgather_runtime=None,
        session,
        coordinator,
        name: str,
        device,
        examples=None,
    ) -> None:
        from hyperflare_recipes.components.owner_topk import PreparedOwnerTopK

        self.rows = int(rows)
        self.topk = int(topk)
        self.group_records = int(group_records)
        if self.group_records <= 0:
            raise ValueError(f"PreparedDCPTopK requires positive group_records, got {group_records!r}")
        if shards.world <= 1 or shards.index is None:
            raise ValueError(
                f"PreparedDCPTopK requires enabled DCPShards (world > 1 and device rank index), "
                f"got world={shards.world}, index={shards.index!r}"
            )
        owner_world = getattr(owner_runtime, "world_size", None)
        owner_rank = getattr(owner_runtime, "rank", None)
        if isinstance(owner_world, bool) or owner_world is None or int(owner_world) != shards.world:
            raise ValueError(
                f"PreparedDCPTopK owner_runtime.world_size ({owner_world!r}) must match "
                f"shards.world ({shards.world})"
            )
        if isinstance(owner_rank, bool) or owner_rank is None or int(owner_rank) != shards.rank:
            raise ValueError(
                f"PreparedDCPTopK owner_runtime.rank ({owner_rank!r}) must match "
                f"shards.rank ({shards.rank})"
            )
        self.shards = shards
        self.tile_rows = min(self.rows, int(owner_runtime.max_rows))
        # Share declaration storage across layers/graphs (only used for tuning/shape setup).
        buffers = _DeclarationBuffers(device, examples=examples, prefix="dcp_topk.")
        local_ids = buffers.zeros((self.tile_rows, self.topk), torch.int32)
        local_scores = buffers.zeros((self.tile_rows, self.topk), torch.float32)
        active = buffers.zeros((self.tile_rows,), torch.bool)
        output = buffers.zeros((self.tile_rows, self.topk), torch.int32)
        self.owner = PreparedOwnerTopK(
            local_ids,
            local_scores,
            active,
            shards.index,
            output,
            owner_runtime=owner_runtime,
            reduction_runtime=reduction_runtime,
            allgather_runtime=allgather_runtime,
            fused=True,
            group_records=self.group_records,
            session=session,
            coordinator=coordinator,
            name=name,
            buffers=buffers,
        ).functional(session=session)

    def __call__(
        self,
        local_indices: torch.Tensor,
        local_scores: torch.Tensor,
        active: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        if (
            not isinstance(local_indices, torch.Tensor)
            or local_indices.ndim != 2
            or int(local_indices.shape[1]) != self.topk
            or local_indices.dtype != torch.int32
        ):
            got = (
                f"{local_indices.dtype} {tuple(local_indices.shape)} on {local_indices.device}"
                if isinstance(local_indices, torch.Tensor)
                else type(local_indices).__name__
            )
            raise ValueError(
                f"PreparedDCPTopK local_indices must be int32 [rows, {self.topk}], got {got}"
            )
        rows = int(local_indices.shape[0])
        dev = local_indices.device
        if (
            not isinstance(local_scores, torch.Tensor)
            or local_scores.shape != local_indices.shape
            or local_scores.dtype != torch.float32
            or local_scores.device != dev
        ):
            got = (
                f"{local_scores.dtype} {tuple(local_scores.shape)} on {local_scores.device}"
                if isinstance(local_scores, torch.Tensor)
                else type(local_scores).__name__
            )
            raise ValueError(
                f"PreparedDCPTopK local_scores must be float32 {tuple(local_indices.shape)} on {dev}, got {got}"
            )
        if (
            not isinstance(active, torch.Tensor)
            or tuple(active.shape) != (rows,)
            or active.dtype != torch.bool
            or active.device != dev
        ):
            got = (
                f"{active.dtype} {tuple(active.shape)} on {active.device}"
                if isinstance(active, torch.Tensor)
                else type(active).__name__
            )
            raise ValueError(
                f"PreparedDCPTopK active must be bool {(rows,)} on {dev}, got {got}"
            )
        use_out = out is not None
        if use_out and (
            not isinstance(out, torch.Tensor)
            or not out.is_contiguous()
            or out.dtype != torch.int32
            or tuple(out.shape) != (rows, self.topk)
            or out.device != dev
        ):
            got = (
                f"{out.dtype} {tuple(out.shape)} on {out.device} contiguous={out.is_contiguous()}"
                if isinstance(out, torch.Tensor)
                else type(out).__name__
            )
            raise ValueError(
                f"PreparedDCPTopK out must be contiguous int32 {(rows, self.topk)} on {dev}, got {got}"
            )
        if rows == 0:
            return out if use_out else torch.empty((0, self.topk), dtype=torch.int32, device=dev)
        in_ids = local_indices.contiguous()
        in_scores = local_scores.contiguous()
        active_c = active.contiguous()
        if rows == self.tile_rows:
            return self.owner(
                in_ids,
                in_scores,
                active_c,
                out=out if use_out else None,
                dependencies=dependencies,
            )
        parts = None if use_out else []
        prev_dep: torch.Tensor | None = None
        for start in range(0, rows, self.tile_rows):
            end = min(rows, start + self.tile_rows)
            chunk_n = end - start
            tile_deps = dependencies if prev_dep is None else (*dependencies, prev_dep)
            if chunk_n == self.tile_rows:
                part = self.owner(
                    in_ids[start:end].contiguous(),
                    in_scores[start:end].contiguous(),
                    active_c[start:end].contiguous(),
                    out=out[start:end] if use_out else None,
                    dependencies=tile_deps,
                )
            else:
                pad = self.tile_rows - chunk_n
                pad_ids = torch.full((pad, self.topk), -1, dtype=torch.int32, device=in_ids.device)
                pad_sc = torch.full((pad, self.topk), -float("inf"), dtype=torch.float32, device=in_scores.device)
                pad_act = torch.zeros((pad,), dtype=torch.bool, device=active_c.device)
                part = self.owner(
                    torch.cat((in_ids[start:end], pad_ids), dim=0).contiguous(),
                    torch.cat((in_scores[start:end], pad_sc), dim=0).contiguous(),
                    torch.cat((active_c[start:end], pad_act), dim=0).contiguous(),
                    dependencies=tile_deps,
                )[:chunk_n]
                if use_out:
                    out[start:end].copy_(part)
                    part = out[start:end]
            prev_dep = part
            if parts is not None:
                parts.append(part)
        if use_out:
            return out
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


@torch.library.custom_op("flare::dcp_kv_reconstruct_dynamic", mutates_args=("dst",))
def _dcp_kv_reconstruct_dynamic_op(
    cache: torch.Tensor,
    page_table: torch.Tensor,
    dst: torch.Tensor,
    start_sp: torch.Tensor,
    end_sp: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
    planar_index: bool = False,
) -> None:
    del dependencies
    op = _DYNAMIC_RECON_OWNERS[handle]
    capture = getattr(op.runtime, "capture", None)
    recon_kwargs = dict(
        max_superpages=op.max_superpages,
        local_page_bytes=op.local_page_bytes,
        group_bytes=op.group_bytes,
        planar_index=bool(planar_index or op.planar_index),
    )
    if getattr(op, "plan", None) is not None:
        recon_kwargs["plan"] = op.plan
    if (
        cache.is_cuda
        and torch.cuda.is_current_stream_capturing()
        and callable(capture)
        and not _runtime_in_capture_context(op.runtime)
    ):
        with enter_runtime_capture(
            op.runtime,
            stream=torch.cuda.current_stream(cache.device),
            accepts_stream=op._accepts_stream,
        ):
            op.runtime.reconstruct(
                cache,
                page_table,
                dst,
                start_sp,
                end_sp,
                **recon_kwargs,
            )
    else:
        op.runtime.reconstruct(
            cache,
            page_table,
            dst,
            start_sp,
            end_sp,
            **recon_kwargs,
        )


@_dcp_kv_reconstruct_dynamic_op.register_fake
def _dcp_kv_reconstruct_dynamic_fake(
    cache, page_table, dst, start_sp, end_sp, dependencies, handle, planar_index=False
):
    pass


class _DynamicReconOp:
    """Single dynamic-``(start_sp, end_sp)`` SM-P2P DCP reconstruct op (``PCIeDCPKVReconstruct``)."""

    def __init__(
        self,
        *,
        max_superpages: int,
        local_page_bytes: int,
        group_bytes: int,
        planar_index: bool = False,
        runtime,
        session,
        device,
        dst_shape: tuple[int, int] | None = None,
        coordinator=None,
        name: str | None = None,
        examples=None,
    ) -> None:
        self.max_superpages = int(max_superpages)
        self.local_page_bytes = int(local_page_bytes)
        self.group_bytes = int(group_bytes)
        self.planar_index = bool(planar_index)
        self.runtime = runtime
        self.plan = None
        cap_fn = getattr(runtime, "capture", None)
        self._accepts_stream = _capture_accepts_stream(cap_fn) if callable(cap_fn) else False
        dev = torch.device(device)
        has_group = (getattr(runtime, "group", None) or getattr(runtime, "exchange_group", None)) is not None
        if (
            session is not None
            and runtime.__class__.__name__ == "PCIeDCPKVReconstruct"
            and has_group
            and dst_shape is not None
        ):
            from b12x.comm import pcie

            buffers = _DeclarationBuffers(dev, examples=examples, prefix="dcp_kv_recon.")
            cache = buffers.zeros((1, self.local_page_bytes), torch.uint8)
            pt = buffers.zeros((1, self.max_superpages), torch.int32)
            dst = buffers.zeros(dst_shape, torch.uint8)
            start_sp = buffers.zeros((1,), torch.int32)
            end_sp = buffers.zeros((1,), torch.int32)
            call = dict(
                cache=cache,
                page_table=pt,
                dst=dst,
                start_sp=start_sp,
                end_sp=end_sp,
                max_superpages=self.max_superpages,
                local_page_bytes=self.local_page_bytes,
                group_bytes=self.group_bytes,
                planar_index=self.planar_index,
            )
            query = pcie.owner_query_from_runtime(
                runtime, surface="DcpKvReconstruct.reconstruct", call=call
            )
            self.plan = pcie.owner_plan(query, runtime=runtime)
            req_name = name or f"dcp_kv_reconstruct.planar_{int(self.planar_index)}"
            declare(
                session,
                (
                    self.plan.request(
                        name=req_name,
                        prepare_call=lambda state, c=call: pcie.owner_prepared_call(state, **c),
                        collective=pcie.owner_collective(runtime, key=req_name),
                    ),
                ),
                coordinator=coordinator,
            )
        elif dev.type == "cuda":
            prepare_kernel = getattr(runtime, "prepare_kernel", None)
            if callable(prepare_kernel):
                _register_runtime_finalizer_once(
                    session, runtime, ("dynamic_recon", self.planar_index), self._prepare_kernel
                )
        self.handle = next(_DYNAMIC_RECON_HANDLES)
        _DYNAMIC_RECON_OWNERS[self.handle] = self

    def _prepare_kernel(self) -> None:
        prepare_kernel = getattr(self.runtime, "prepare_kernel", None)
        if not callable(prepare_kernel):
            return
        try:
            sig = inspect.signature(prepare_kernel)
        except (TypeError, ValueError):
            sig = None
        if sig is not None and (
            "planar_index" in sig.parameters
            or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        ):
            prepare_kernel(planar_index=self.planar_index)
        else:
            prepare_kernel()


class PreparedDCPKVReconstruct:
    """Dynamic SM-P2P active-KV / planar-index reconstructor for ``C=1`` DCP in ``{2, 3, 4}`` prefill.

    Exchanges active superpages across ranks via ``PCIeDCPKVReconstruct``
    (``DYNAMIC_DCP_KV_RECONSTRUCT=True``, ``local-inference-lab/flashinfer#580``)
    and un-interleaves ``GROUP_TOKENS=16`` chunks directly into a flat linear
    ``pool0`` buffer for untiled ``PreparedCompressedMLA`` / local
    ``PreparedMXFP4Indexer``.
    """

    def __init__(
        self,
        *,
        max_superpages: int,
        ratio: int,
        record_bytes: int,
        world_size: int,
        runtime,
        session,
        coordinator,
        name: str,
        device,
        half_tokens: int = 0,
        examples=None,
    ) -> None:
        self.max_superpages = int(max_superpages)
        self.ratio = int(ratio)
        self.record_bytes = int(record_bytes)
        if self.record_bytes <= 0:
            raise ValueError(f"record_bytes must be positive, got {record_bytes!r}")
        self.planar_index = self.record_bytes == INDEX_RECORD_BYTES
        self.world_size = int(world_size)
        self.page_tokens = LOCAL_PAGE_TOKENS * self.world_size
        self.local_page_records = local_page_records_for_ratio(self.ratio)
        self.group_records = group_records_for_ratio(self.ratio)
        self.local_page_bytes = self.local_page_records * self.record_bytes
        self.group_bytes = self.group_records * self.record_bytes
        if self.local_page_bytes % 16 != 0 or self.group_bytes % 16 != 0:
            raise ValueError(
                f"dynamic SM-P2P DCP reconstruct requires 16B-aligned local_page_bytes "
                f"({self.local_page_bytes}) and group_bytes ({self.group_bytes})"
            )
        if self.record_bytes == NVFP4_LATENT_RECORD_BYTES:
            self.dst_shape = (
                dcp_recon_latent_pages(self.max_superpages, self.ratio, self.world_size),
                DCP_GATHER_INDEXED_PAGE_SIZE * self.record_bytes,
            )
        else:
            self.dst_shape = (
                dcp_recon_index_pages(self.max_superpages, self.world_size),
                self.local_page_records * self.record_bytes,
            )
        if runtime is None:
            raise ValueError("PreparedDCPKVReconstruct requires a non-None transport runtime")
        if not bool(getattr(runtime, "DYNAMIC_DCP_KV_RECONSTRUCT", False)):
            raise ValueError(
                "PreparedDCPKVReconstruct requires a dynamic SM-P2P runtime "
                "(DYNAMIC_DCP_KV_RECONSTRUCT=True, local-inference-lab/flashinfer#580)"
            )
        if not callable(getattr(runtime, "reconstruct", None)):
            raise ValueError(
                "dynamic SM-P2P DCP reconstruct runtime must expose callable reconstruct()"
            )
        self.is_dynamic_p2p = True
        self._incremental_half_b = int(half_tokens) > 0
        self._device = torch.device(device)
        self._dynamic_op = _DynamicReconOp(
            max_superpages=self.max_superpages,
            local_page_bytes=self.local_page_bytes,
            group_bytes=self.group_bytes,
            planar_index=self.planar_index,
            runtime=runtime,
            session=session,
            device=device,
            dst_shape=self.dst_shape,
            coordinator=coordinator,
            name=name,
            examples=examples,
        )
        self._dynamic_handle = self._dynamic_op.handle
        self.plan = self._dynamic_op.plan

    def _validate_reconstruct_tensors(
        self, cache: torch.Tensor, page_table: torch.Tensor, dst: torch.Tensor
    ) -> None:
        dev = cache.device
        if (
            cache.ndim != 2
            or cache.dtype != torch.uint8
            or not cache.is_contiguous()
            or int(cache.shape[1]) != self.local_page_bytes
        ):
            raise ValueError(
                f"cache must be contiguous uint8 [num_pages, {self.local_page_bytes}], "
                f"got {cache.dtype} {tuple(cache.shape)} contiguous={cache.is_contiguous()}"
            )
        if (
            page_table.ndim != 2
            or page_table.dtype != torch.int32
            or not page_table.is_contiguous()
            or page_table.device != dev
            or int(page_table.shape[0]) < 1
            or int(page_table.shape[1]) < self.max_superpages
        ):
            raise ValueError(
                f"page_table must be contiguous int32 [>=1, >={self.max_superpages}] on {dev}, "
                f"got {page_table.dtype} {tuple(page_table.shape)} on {page_table.device}"
            )
        if (
            dst.ndim != 2
            or dst.dtype != torch.uint8
            or not dst.is_contiguous()
            or dst.device != dev
            or tuple(dst.shape) != self.dst_shape
        ):
            raise ValueError(
                f"dst must be contiguous uint8 {self.dst_shape} on {dev}, "
                f"got {dst.dtype} {tuple(dst.shape)} on {dst.device}"
            )

    def reconstruct_full(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        positions: torch.Tensor,
        dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        """Reconstruct all active superpages ``[0, end_sp)`` into linear ``dst``."""
        self._validate_reconstruct_tensors(cache, page_table, dst)
        if positions.numel() == 0:
            return dst
        dev = cache.device
        has_live = (positions >= 0).any()
        max_pos = positions.clamp_min(0).to(torch.int64).amax()
        end_sp = torch.where(
            has_live,
            (torch.div(max_pos, self.page_tokens, rounding_mode="trunc") + 1).clamp(0, self.max_superpages),
            torch.zeros((), dtype=torch.int64, device=dev),
        ).to(torch.int32).view(1)
        start_sp = torch.zeros((1,), dtype=torch.int32, device=dev)
        _dcp_kv_reconstruct_dynamic_op(
            cache,
            page_table,
            dst,
            start_sp,
            end_sp,
            [*dependencies, cache, page_table, start_sp, end_sp],
            self._dynamic_handle,
            self.planar_index,
        )
        return dst

    def reconstruct_half_b(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        positions_b: torch.Tensor,
        dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        """Incrementally reconstruct only Half B's superpage window into linear ``dst``."""
        self._validate_reconstruct_tensors(cache, page_table, dst)
        if positions_b.numel() == 0:
            return dst
        if not self._incremental_half_b:
            return self.reconstruct_full(cache, page_table, positions_b, dst, dependencies=dependencies)
        dev = cache.device
        live_b = positions_b >= 0
        has_live = live_b.any()
        big_pos = torch.full_like(positions_b, 1 << 30, dtype=torch.int64)
        min_pos_b = torch.where(live_b, positions_b.to(torch.int64), big_pos).amin()
        max_pos_b = positions_b.clamp_min(0).to(torch.int64).amax()
        raw_start = torch.div((min_pos_b - 1).clamp_min(0), self.page_tokens, rounding_mode="trunc")
        zero64 = torch.zeros((), dtype=torch.int64, device=dev)
        end_sp = torch.where(
            has_live,
            (torch.div(max_pos_b, self.page_tokens, rounding_mode="trunc") + 1).clamp(0, self.max_superpages),
            zero64,
        ).to(torch.int32).view(1)
        start_sp = torch.where(
            has_live, raw_start.clamp(0, self.max_superpages), zero64
        ).to(torch.int32).view(1)
        _dcp_kv_reconstruct_dynamic_op(
            cache,
            page_table,
            dst,
            start_sp,
            end_sp,
            [*dependencies, cache, page_table, start_sp, end_sp],
            self._dynamic_handle,
            self.planar_index,
        )
        return dst


def dcp_reconstruct_reference(
    rank_caches: list[torch.Tensor],
    page_table: torch.Tensor,
    *,
    ratio: int,
    record_bytes: int,
    max_superpages: int,
    active_superpages: int | None = None,
) -> torch.Tensor:
    """Pure-CPU reference active-KV / planar SoA index-page reconstruction matching ``dcp_local_slots``.

    Planar SoA MXFP4 index-page reconstruction layout credited to Martin Vit.
    """
    world_size = len(rank_caches)
    num_pages = min(int(rc.shape[0]) for rc in rank_caches) if rank_caches else 0
    local_recs = local_page_records_for_ratio(ratio)
    group_recs = group_records_for_ratio(ratio)
    limit = max_superpages if active_superpages is None else min(max_superpages, int(active_superpages))
    pt = page_table[0]
    if record_bytes == INDEX_RECORD_BYTES:
        data_page_bytes = local_recs * INDEX_DATA_BYTES
        data_grp_bytes = group_recs * INDEX_DATA_BYTES
        scale_grp_bytes = group_recs * INDEX_SCALE_BYTES
        out_pages = torch.zeros(
            (dcp_recon_index_pages(max_superpages, world_size), local_recs * INDEX_RECORD_BYTES),
            dtype=torch.uint8,
        )
        for sp in range(limit):
            phys = int(pt[sp].item())
            if phys < 0 or phys >= num_pages:
                continue
            for r in range(world_size):
                page_u8 = rank_caches[r][phys]
                for cycle in range(8):
                    global_group = cycle * world_size + r
                    out_page = sp * world_size + (global_group // 8)
                    out_grp = global_group % 8
                    out_pages[
                        out_page, out_grp * data_grp_bytes : (out_grp + 1) * data_grp_bytes
                    ].copy_(page_u8[cycle * data_grp_bytes : (cycle + 1) * data_grp_bytes])
                    out_pages[
                        out_page,
                        data_page_bytes + out_grp * scale_grp_bytes : data_page_bytes + (out_grp + 1) * scale_grp_bytes,
                    ].copy_(
                        page_u8[
                            data_page_bytes + cycle * scale_grp_bytes : data_page_bytes + (cycle + 1) * scale_grp_bytes
                        ]
                    )
        return out_pages
    total_recs = max_superpages * world_size * local_recs
    out = torch.zeros((total_recs, record_bytes), dtype=torch.uint8)
    for sp in range(limit):
        phys = int(pt[sp].item())
        if phys < 0 or phys >= num_pages:
            continue
        for r in range(world_size):
            page_recs = rank_caches[r][phys].view(local_recs, record_bytes)
            for cycle in range(8):
                src_slice = page_recs[cycle * group_recs : (cycle + 1) * group_recs]
                dst_rec = sp * (world_size * local_recs) + (cycle * world_size + r) * group_recs
                out[dst_rec : dst_rec + group_recs].copy_(src_slice)
    if record_bytes == NVFP4_LATENT_RECORD_BYTES:
        return out.view(
            dcp_recon_latent_pages(max_superpages, ratio, world_size),
            DCP_GATHER_INDEXED_PAGE_SIZE * record_bytes,
        )
    return out.view(dcp_recon_index_pages(max_superpages, world_size), local_recs * record_bytes)


@dataclass(frozen=True)
class DCPContext:
    """Shared grouped-superpage DCP runtime handles and persistent views owned by bootstrap."""

    shards: DCPShards
    kv_gather: object  # PCIeDCPKVGather
    topk_512: object  # PCIeDCPTopKOwnerExchange(topk=512)
    topk_2048: object  # PCIeDCPTopKOwnerExchange(topk=2048)
    # Borrowed shared PCIe/RoCE AllReduce for PreparedOwnedRowBroadcast (not closed by
    # close_resources() unless explicitly also listed in owned_extra_runtimes).
    reduction_runtime: object
    coordinator: object
    iq_gather_runtime: object = None  # Dedicated AG-only PCIe DMA runtime for RSA dcp_iq_gather
    owned_extra_runtimes: tuple[object, ...] = ()
    # Active-KV reconstruct transport (dynamic SM-P2P, PCIeDCPKVReconstruct); borrowed unless
    # also listed in ``owned_extra_runtimes`` so ``close_resources()`` does not close shared runtimes.
    recon_runtime: object = None
    identity_page_table: torch.Tensor | None = None  # [1, max_superpages * world] int32 for linear MXFP4 indexer
    topk_allgather: object = None  # SmP2PAllGather for direct raw-int32 owner top-K row broadcast
    tile_scratch_indices: torch.Tensor | None = None  # [2, max_gather_rows, 512] int32 persistent slots for follower reuse

    @property
    def degree(self) -> int:
        return self.shards.world

    @property
    def page_tokens(self) -> int:
        return self.shards.page_tokens

    @property
    def max_gather_rows(self) -> int:
        return int(self.kv_gather.max_rows)

    def reset_slots(self) -> None:
        reset_kv_gather_slots(self.kv_gather)

    def capture_adapter(self) -> _KVGatherCaptureAdapter:
        return _KVGatherCaptureAdapter(self.kv_gather)

    def capture_collectives(self) -> tuple[object, ...]:
        return (self.capture_adapter(), *self.owned_extra_runtimes)

    def close_resources(self) -> tuple[object, ...]:
        out: list[object] = []
        for res in (
            self.kv_gather,
            self.topk_512,
            self.topk_2048,
            self.topk_allgather,
            self.iq_gather_runtime,
            *self.owned_extra_runtimes,
        ):
            if res is not None and not any(res is existing for existing in out):
                out.append(res)
        return tuple(out)


def dcp_topk_merge_reference(
    rank_local_indices: list[torch.Tensor],
    rank_local_scores: list[torch.Tensor],
    *,
    world_size: int,
    group_records: int,
    topk: int,
) -> torch.Tensor:
    """Pure-CPU multi-rank top-k reference returning exact selected IDs sorted by score descending.

    Ties are broken by ascending global ID (whereas ``owner_topk_fused`` / ``PreparedOrderedRowTopK``
    break cutoff ties by ascending input column and emit in ascending input-column order; when
    scores are unique, the selected ID sets match identically).
    """
    if len(rank_local_indices) != world_size or len(rank_local_scores) != world_size:
        raise ValueError("rank inputs must match world_size")
    global_ids_list = [
        local_to_global_dcp_index(idx, r, world_size, group_records)
        for r, idx in enumerate(rank_local_indices)
    ]
    all_ids = torch.cat(global_ids_list, dim=1)  # [rows, world * topk]
    all_scores = torch.cat(
        [
            torch.where(gid >= 0, sc.to(torch.float32), -float("inf"))
            for gid, sc in zip(global_ids_list, rank_local_scores, strict=True)
        ],
        dim=1,
    )
    rows = int(all_ids.shape[0])
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=all_ids.device)
    for row in range(rows):
        valid = all_ids[row] >= 0
        v_ids = all_ids[row][valid]
        v_sc = all_scores[row][valid]
        n_valid = int(v_ids.numel())
        if n_valid == 0:
            continue
        k_take = min(topk, n_valid)
        order = sorted(
            range(n_valid),
            key=lambda i: (-float(v_sc[i].item()), int(v_ids[i].item())),
        )[:k_take]
        out[row, :k_take] = torch.tensor(
            [int(v_ids[i].item()) for i in order], dtype=torch.int32, device=all_ids.device
        )
    return out


__all__ = [
    "DCPContext",
    "DCPShards",
    "DCP_BLOCK_SIZE",
    "DCP_BLOCK_TOPK",
    "DCP_GATHER_INDEXED_PAGE_SIZE",
    "DCP_GROUP_BLOCKS",
    "DCP_RECON_MAX_CHUNK_BYTES",
    "DCP_RECON_R1_MAX_SUPERPAGES",
    "DCP_TOPK",
    "GROUP_TOKENS",
    "INDEX_DATA_BYTES",
    "INDEX_RECORD_BYTES",
    "INDEX_SCALE_BYTES",
    "LOCAL_PAGE_TOKENS",
    "NVFP4_LATENT_RECORD_BYTES",
    "PreparedDCPKVGather",
    "PreparedDCPKVReconstruct",
    "PreparedDCPTopK",
    "SUPPORTED_DCP_DEGREES",
    "align_dcp_context",
    "as_compressed_mla_kv_view",
    "dcp_force_newest_rows",
    "dcp_global_record_counts",
    "dcp_local_record_counts",
    "dcp_local_slots",
    "dcp_recon_index_pages",
    "dcp_recon_latent_pages",
    "dcp_recon_r1_max_superpages",
    "dcp_reconstruct_reference",
    "dcp_tile_rows",
    "dcp_topk_merge_reference",
    "enter_runtime_capture",
    "filter_expand_dcp_blocks",
    "filter_expand_dcp_blocks_tensor",
    "global_to_local_dcp_index",
    "group_records_for_ratio",
    "kv_gather_reference",
    "local_page_records_for_ratio",
    "local_to_global_dcp_index",
    "local_to_global_dcp_index_tensor",
    "page_tokens_for_dcp",
    "reset_kv_gather_slots",
    "tokens_per_record_for_dcp",
    "warmup_filter_expand_dcp_blocks_triton",
]
