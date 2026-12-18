# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 lossless 1-bit MXFP4-CSF scale encoding and vectorized active-expert expansion.

NemoChonk's routed MXFP4 experts store 2.72 GiB (Nano) and 12.14 GiB (Flash) of
UE8M0 block-32 scale bytes. Lossless 1-bit palette+delta-exception encoding aligned
directly to Blackwell's 128x4 CuTe MMA scale tiles compresses real Nano and Flash
expert scales by 5.3x-5.9x (saving ~2.25 GiB on Nano and ~10.1 GiB on Flash) with
zero numerical loss.

Tile layout matches Blackwell's CuTe MMA 6D scale view
``[32, 4, N // 128, 4, K // 128, E]`` backed by contiguous physical storage
``[E, N // 128, K // 128, 32, 4, 4]`` (512 scale bytes per 128x4 tile):

- ``bases``: ``uint8 [E, N]`` — optimal UE8M0 palette base ``b in [0, 254]`` per row.
- ``codes``: ``uint8 [E, N // 128, K // 128, 64]`` — 512 1-bit offsets per 128x4
  tile packed in exact physical MMA byte order (64 bytes per 512-byte tile).
- ``tile_exc_offsets``: ``int32 [E * num_tiles + 1]`` — CSR prefix offsets into
  ``exc_u16`` per ``(expert, tile)``.
- ``exc_u16``: ``uint16 [num_near_exceptions]`` — compact 2-byte records packing
  ``pos_in_tile (9 bits) | ((delta + 63) << 9)`` for scales outside ``{b, b + 1}``
  with signed delta ``scale - b in [-63, +63]`` (100% of exceptions on real Nano
  and Flash checkpoints).
- ``tile_far_offsets`` / ``exc_far``: optional 32-bit overflow CSR (0 bytes on
  real checkpoints) guaranteeing lossless reconstruction for arbitrary uint8 inputs
  with ``|scale - b| > 63``.

During CUDA graph replay on GB300 (SM103), a 1-CTA shared-memory bitmap kernel
deduplicates active routed expert IDs and a vectorized warp-per-tile CUDA kernel
decompresses only those active experts directly into caller-owned CuTe MMA scratch
with 128-bit ``uint4`` stores and register-cached row bases.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.sm103_mxfp4_csf_kernel import load_mxfp4_csf_ext


@dataclass(frozen=True)
class Sm103Mxfp4CsfPlane:
    """HBM-resident lossless 1-bit MXFP4-CSF scale plane in CuTe 128x4 tile order."""

    bases: torch.Tensor  # uint8 [E, N]
    codes: torch.Tensor  # uint8 [E, N // 128, K_blocks // 4, 64]
    tile_exc_offsets: torch.Tensor  # int32 [E * num_tiles + 1]
    exc_u16: torch.Tensor  # uint16 [num_near_exceptions]
    tile_far_offsets: torch.Tensor  # int32 [0] or [E * num_tiles + 1]
    exc_far: torch.Tensor  # uint32 [num_far_exceptions]
    num_experts: int
    rows: int  # N (multiple of 128)
    scale_cols: int  # K // 32 (multiple of 4)

    @property
    def num_tiles_per_expert(self) -> int:
        return (self.rows // 128) * (self.scale_cols // 4)

    @property
    def compressed_nbytes(self) -> int:
        return (
            self.bases.numel() * self.bases.element_size()
            + self.codes.numel() * self.codes.element_size()
            + self.tile_exc_offsets.numel() * self.tile_exc_offsets.element_size()
            + self.exc_u16.numel() * self.exc_u16.element_size()
            + self.tile_far_offsets.numel() * self.tile_far_offsets.element_size()
            + self.exc_far.numel() * self.exc_far.element_size()
        )

    @property
    def uncompressed_nbytes(self) -> int:
        return self.num_experts * self.rows * self.scale_cols


def encode_mxfp4_csf_plane(linear_scales: torch.Tensor) -> Sm103Mxfp4CsfPlane:
    """Losslessly encode linear UE8M0 scales ``[E, N, K // 32]`` on GPU.

    Runs during layer-by-layer model preparation (never during graph capture).
    Finds the optimal per-row palette base ``b in [0, 254]`` maximizing ``{b, b+1}``
    coverage, permutes scales into Blackwell's ``[E, N//128, K//128, 32, 4, 4]``
    physical MMA tile layout, packs 1-bit offsets, and builds compact 16-bit delta
    exception records (with an empty 32-bit overflow table unless ``|diff| > 63``).
    """
    if linear_scales.ndim != 3 or linear_scales.dtype != torch.uint8:
        raise ValueError(
            f"Expected uint8 [E, N, K // 32] scales, got {linear_scales.dtype} {tuple(linear_scales.shape)}"
        )
    experts, rows, cols = linear_scales.shape
    if rows % 128 != 0 or cols % 4 != 0:
        raise ValueError(
            f"SM103 MXFP4-CSF requires N % 128 == 0 and (K // 32) % 4 == 0, got {(rows, cols)}"
        )
    device = linear_scales.device
    n_tiles_r = rows // 128
    n_tiles_c = cols // 4
    tiles_per_e = n_tiles_r * n_tiles_c
    total_tiles = experts * tiles_per_e

    # 1. Exact per-row optimal base b in [0, 254] maximizing count(s == b) + count(s == b + 1).
    flat_rows = linear_scales.reshape(experts * rows, cols)
    bases_flat = torch.empty(experts * rows, dtype=torch.uint8, device=device)
    chunk_rows = 65536
    for start in range(0, experts * rows, chunk_rows):
        end = min(start + chunk_rows, experts * rows)
        chunk = flat_rows[start:end].long()
        hist = torch.zeros((end - start, 256), dtype=torch.int32, device=device)
        hist.scatter_add_(1, chunk, torch.ones_like(chunk, dtype=torch.int32))
        pair_cov = hist[:, :-1] + hist[:, 1:]
        bases_flat[start:end] = pair_cov.argmax(dim=1).to(torch.uint8)
    bases = bases_flat.reshape(experts, rows).contiguous()

    # 2. Reorder scales and bases into physical CuTe MMA tile order:
    # Logical [E, N//128, 4_r4, 32_r32, K//128, 4_c4] -> physical [E, N//128, K//128, 32_r32, 4_r4, 4_c4].
    phys_scales = (
        linear_scales.reshape(experts, n_tiles_r, 4, 32, n_tiles_c, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(total_tiles, 512)
    )
    phys_bases = (
        bases.reshape(experts, n_tiles_r, 4, 32, 1, 1)
        .expand(experts, n_tiles_r, 4, 32, n_tiles_c, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(total_tiles, 512)
    )

    # 3. Pack 1-bit offsets (bit=1 where scale == base + 1, bit=0 otherwise) -> 64 B/tile.
    diff = phys_scales.to(torch.int16) - phys_bases.to(torch.int16)
    is_plus1 = (diff == 1).to(torch.uint8)
    is_exc = (diff != 0) & (diff != 1)
    is_near = is_exc & (diff >= -63) & (diff <= 63)
    is_far = is_exc & ~is_near

    bit_weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=device)
    codes = (
        (is_plus1.reshape(experts, tiles_per_e, 64, 8) * bit_weights)
        .sum(dim=-1, dtype=torch.int16)
        .to(torch.uint8)
        .reshape(experts, n_tiles_r, n_tiles_c, 64)
        .contiguous()
    )

    # 4. Build CSR 16-bit delta exception records: pos_in_tile (9b) | ((diff + 63) << 9).
    near_counts = is_near.sum(dim=1, dtype=torch.int32)
    tile_exc_offsets = torch.zeros(total_tiles + 1, dtype=torch.int32, device=device)
    torch.cumsum(near_counts, dim=0, out=tile_exc_offsets[1:])

    near_nz = torch.nonzero(is_near, as_tuple=False)
    if near_nz.numel() > 0:
        pos_in_tile = near_nz[:, 1].to(torch.int32)
        code7 = (diff[near_nz[:, 0], near_nz[:, 1]].to(torch.int32) + 63)
        exc_u16 = (pos_in_tile | (code7 << 9)).to(torch.uint16).contiguous()
    else:
        exc_u16 = torch.empty(0, dtype=torch.uint16, device=device)

    # 5. Optional 32-bit overflow CSR for |diff| > 63 (empty / 0 bytes on real checkpoints).
    far_nz = torch.nonzero(is_far, as_tuple=False)
    if far_nz.numel() > 0:
        far_counts = is_far.sum(dim=1, dtype=torch.int32)
        tile_far_offsets = torch.zeros(total_tiles + 1, dtype=torch.int32, device=device)
        torch.cumsum(far_counts, dim=0, out=tile_far_offsets[1:])
        pos_far = far_nz[:, 1].to(torch.int32)
        val_far = phys_scales[far_nz[:, 0], far_nz[:, 1]].to(torch.int32)
        exc_far = (pos_far | (val_far << 16)).to(torch.uint32).contiguous()
    else:
        tile_far_offsets = torch.empty(0, dtype=torch.int32, device=device)
        exc_far = torch.empty(0, dtype=torch.uint32, device=device)

    return Sm103Mxfp4CsfPlane(
        bases=bases,
        codes=codes,
        tile_exc_offsets=tile_exc_offsets,
        exc_u16=exc_u16,
        tile_far_offsets=tile_far_offsets,
        exc_far=exc_far,
        num_experts=experts,
        rows=rows,
        scale_cols=cols,
    )


def allocate_shared_mma_scale_scratch(
    num_experts: int,
    rows: int,
    scale_cols: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate one reusable CuTe MMA scale buffer shared across serialized MoE layers.

    Returns ``(physical_u8 [E, N//128, K//128, 32, 4, 4], cute_mma_view [32, 4, N//128, 4, K//128, E])``.
    """
    physical = torch.empty(
        (num_experts, rows // 128, scale_cols // 4, 32, 4, 4),
        dtype=torch.uint8,
        device=device,
    )
    return physical, physical.permute(3, 4, 1, 5, 2, 0)


@torch.library.custom_op(
    "flare::sm103_mxfp4_csf_expand_w1_w2",
    mutates_args=("active_ids", "active_count", "w1_out_phys", "w2_out_phys"),
)
def _expand_w1_w2_op(
    topk_ids: torch.Tensor,
    active_ids: torch.Tensor,
    active_count: torch.Tensor,
    w1_bases: torch.Tensor,
    w1_codes: torch.Tensor,
    w1_exc_offsets: torch.Tensor,
    w1_exc_u16: torch.Tensor,
    w1_far_offsets: torch.Tensor,
    w1_exc_far: torch.Tensor,
    w1_out_phys: torch.Tensor,
    w1_n_rows: int,
    w1_tiles_c: int,
    w1_tiles_per_e: int,
    w2_bases: torch.Tensor,
    w2_codes: torch.Tensor,
    w2_exc_offsets: torch.Tensor,
    w2_exc_u16: torch.Tensor,
    w2_far_offsets: torch.Tensor,
    w2_exc_far: torch.Tensor,
    w2_out_phys: torch.Tensor,
    w2_n_rows: int,
    w2_tiles_c: int,
    w2_tiles_per_e: int,
    num_experts: int,
    num_ctas: int,
) -> None:
    load_mxfp4_csf_ext().expand_active_mxfp4_csf(
        topk_ids,
        active_ids,
        active_count,
        w1_bases,
        w1_codes,
        w1_exc_offsets,
        w1_exc_u16,
        w1_far_offsets,
        w1_exc_far,
        w1_out_phys,
        w1_n_rows,
        w1_tiles_c,
        w1_tiles_per_e,
        w2_bases,
        w2_codes,
        w2_exc_offsets,
        w2_exc_u16,
        w2_far_offsets,
        w2_exc_far,
        w2_out_phys,
        w2_n_rows,
        w2_tiles_c,
        w2_tiles_per_e,
        num_experts,
        num_ctas,
    )


@_expand_w1_w2_op.register_fake
def _fake_expand_w1_w2_op(
    topk_ids,
    active_ids,
    active_count,
    w1_bases,
    w1_codes,
    w1_exc_offsets,
    w1_exc_u16,
    w1_far_offsets,
    w1_exc_far,
    w1_out_phys,
    w1_n_rows,
    w1_tiles_c,
    w1_tiles_per_e,
    w2_bases,
    w2_codes,
    w2_exc_offsets,
    w2_exc_u16,
    w2_far_offsets,
    w2_exc_far,
    w2_out_phys,
    w2_n_rows,
    w2_tiles_c,
    w2_tiles_per_e,
    num_experts,
    num_ctas,
) -> None:
    pass


@torch.library.custom_op(
    "flare::sm103_mxfp4_csf_collect_active",
    mutates_args=("active_ids", "active_count"),
)
def _collect_active_op(
    topk_ids: torch.Tensor,
    active_ids: torch.Tensor,
    active_count: torch.Tensor,
    num_experts: int,
) -> None:
    load_mxfp4_csf_ext().collect_active_experts(
        topk_ids, active_ids, active_count, num_experts
    )


@_collect_active_op.register_fake
def _fake_collect_active_op(topk_ids, active_ids, active_count, num_experts) -> None:
    pass


@torch.library.custom_op(
    "flare::sm103_mxfp4_csf_expand_plane",
    mutates_args=("out_phys",),
)
def _expand_plane_op(
    active_ids: torch.Tensor,
    active_count: torch.Tensor,
    bases: torch.Tensor,
    codes: torch.Tensor,
    tile_exc_offsets: torch.Tensor,
    exc_u16: torch.Tensor,
    tile_far_offsets: torch.Tensor,
    exc_far: torch.Tensor,
    out_phys: torch.Tensor,
    n_rows: int,
    tiles_c: int,
    tiles_per_e: int,
    num_ctas: int,
) -> None:
    load_mxfp4_csf_ext().expand_active_single_plane(
        active_ids,
        active_count,
        bases,
        codes,
        tile_exc_offsets,
        exc_u16,
        tile_far_offsets,
        exc_far,
        out_phys,
        n_rows,
        tiles_c,
        tiles_per_e,
        num_ctas,
    )


@_expand_plane_op.register_fake
def _fake_expand_plane_op(
    active_ids,
    active_count,
    bases,
    codes,
    tile_exc_offsets,
    exc_u16,
    tile_far_offsets,
    exc_far,
    out_phys,
    n_rows,
    tiles_c,
    tiles_per_e,
    num_ctas,
) -> None:
    pass


class PreparedSm103Mxfp4CsfExpand:
    """Prepared CUDA-graph-capturable active-expert MXFP4-CSF expander into CuTe MMA scratch.

    Deduplicates active experts from ``topk_ids`` via a 1-CTA shared-memory bitmap
    kernel, then expands both ``w1`` and ``w2`` compressed scale planes for only
    the active experts into shared caller-owned CuTe MMA scratch buffers in one
    vectorized CUDA launch. Zero host syncs or allocations occur during replay.
    """

    def __init__(
        self,
        topk_ids: torch.Tensor,
        w1_csf: Sm103Mxfp4CsfPlane,
        w2_csf: Sm103Mxfp4CsfPlane,
        w1_phys_scratch: torch.Tensor,
        w2_phys_scratch: torch.Tensor,
        *,
        active_ids_scratch: torch.Tensor | None = None,
        active_count_scratch: torch.Tensor | None = None,
        num_ctas: int = 608,
    ) -> None:
        if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
            raise ValueError("topk_ids must be contiguous int32 [rows, top_k]")
        num_experts = w1_csf.num_experts
        if w2_csf.num_experts != num_experts:
            raise ValueError("w1_csf and w2_csf must share num_experts")
        if num_experts <= 0 or num_experts > 1024:
            raise ValueError(f"num_experts must be in [1, 1024], got {num_experts}")
        device = topk_ids.device

        # Warm up JIT extension outside CUDA graph capture.
        load_mxfp4_csf_ext()

        self.topk_ids = topk_ids
        self.w1_csf = w1_csf
        self.w2_csf = w2_csf
        self.w1_phys_scratch = w1_phys_scratch
        self.w2_phys_scratch = w2_phys_scratch
        self.num_experts = num_experts
        self.num_ctas = int(num_ctas)
        self.active_ids = (
            torch.empty(num_experts, dtype=torch.int32, device=device)
            if active_ids_scratch is None
            else active_ids_scratch
        )
        self.active_count = (
            torch.empty(1, dtype=torch.int32, device=device)
            if active_count_scratch is None
            else active_count_scratch
        )

    def __call__(self) -> None:
        _expand_w1_w2_op(
            self.topk_ids,
            self.active_ids,
            self.active_count,
            self.w1_csf.bases,
            self.w1_csf.codes,
            self.w1_csf.tile_exc_offsets,
            self.w1_csf.exc_u16,
            self.w1_csf.tile_far_offsets,
            self.w1_csf.exc_far,
            self.w1_phys_scratch,
            self.w1_csf.rows,
            self.w1_csf.scale_cols // 4,
            self.w1_csf.num_tiles_per_expert,
            self.w2_csf.bases,
            self.w2_csf.codes,
            self.w2_csf.tile_exc_offsets,
            self.w2_csf.exc_u16,
            self.w2_csf.tile_far_offsets,
            self.w2_csf.exc_far,
            self.w2_phys_scratch,
            self.w2_csf.rows,
            self.w2_csf.scale_cols // 4,
            self.w2_csf.num_tiles_per_expert,
            self.num_experts,
            self.num_ctas,
        )

    def collect_active(self) -> None:
        """Run only active-expert deduplication (for split w1/w2 expansion)."""
        _collect_active_op(
            self.topk_ids, self.active_ids, self.active_count, self.num_experts
        )

    def expand_w1(self) -> None:
        """Expand only the active experts' w1 scale plane (call after collect_active)."""
        _expand_plane_op(
            self.active_ids,
            self.active_count,
            self.w1_csf.bases,
            self.w1_csf.codes,
            self.w1_csf.tile_exc_offsets,
            self.w1_csf.exc_u16,
            self.w1_csf.tile_far_offsets,
            self.w1_csf.exc_far,
            self.w1_phys_scratch,
            self.w1_csf.rows,
            self.w1_csf.scale_cols // 4,
            self.w1_csf.num_tiles_per_expert,
            self.num_ctas,
        )

    def expand_w2(self) -> None:
        """Expand only the active experts' w2 scale plane (call after collect_active)."""
        _expand_plane_op(
            self.active_ids,
            self.active_count,
            self.w2_csf.bases,
            self.w2_csf.codes,
            self.w2_csf.tile_exc_offsets,
            self.w2_csf.exc_u16,
            self.w2_csf.tile_far_offsets,
            self.w2_csf.exc_far,
            self.w2_phys_scratch,
            self.w2_csf.rows,
            self.w2_csf.scale_cols // 4,
            self.w2_csf.num_tiles_per_expert,
            self.num_ctas,
        )
