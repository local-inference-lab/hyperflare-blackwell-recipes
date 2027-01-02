# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 dual-tier Parallax MoE component built on TMA-native fused inline-CSF CuteDSL swap-AB.

Supports both native NVFP4 (per-token 4-over-6 quantization, 4-bit ``csf_tma_v2`` scales,
and SiTU activation) and native MXFP8 (fused FC1 output quantization, 1-bit ``csf_tma_v2``
scales, and SiTU activation) over:
  - 100% HBM-resident full-E layers (single-tier inline-CSF swap-AB, zero Dekker overhead)
  - Dynamic HBM + mapped Grace HOST_NUMA layers managed by ``SM103ExpertMoverRuntime``
    via three 16-byte-aligned TMA planes ``(w13, w2, csf)`` (plane 2 unused = 0 bytes):
      * Decode/verify & MXFP8 prefill: unified single-stream dual-tier inline-CSF GEMMs
        routing each tile through Dekker-snapshotted ``active_slot_map`` (zero cold stream,
        zero second ``moe_sort``, zero ``cold_out``/``accum_cold``, zero alpha scatter)
      * NVFP4 prefill (``M >= 128``): selective 3-plane TMA staging into compact HBM
        staging rows with inline-CSF swap-AB on both HBM and staged-cold tiers

All execution buffers are preallocated so ``forward_layer`` performs zero dynamic GPU
allocations during CUDA graph capture and Helios runtime-core export.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.sm103_fused_csf_moe_kernel import (
    CsfTmaV2RowLayout,
    Sm103FusedCsfGroupedGemmKernel,
    compute_csf_tma_v2_layout,
    launch_fused_csf_finalize_gemm,
    launch_fused_csf_gather_gemm,
    pack_csf_tma_v2_pair_rows,
)
from hyperflare_recipes.components.sm103_nvfp4_csf_kernel import prepare as prepare_csf_kernels
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor


SUPPORTED_QUANT_FORMATS = ("nvfp4", "nvfp4_static", "mxfp8")
NVFP4_4O6_E4M3_MAX = 256
NVFP4_4O6_GSCALE_INV = 1.0 / (6.0 * NVFP4_4O6_E4M3_MAX)


@cache
def _sm103_fp4_quantizer():
    from flashinfer.jit.fp4_quantization import gen_fp4_quantization_sm103_module

    return gen_fp4_quantization_sm103_module().build_and_load()


@cache
def _nvfp4_4o6_config():
    from flashinfer.quantization.nvfp4_quantization_utils import (
        NVFP44Over6Config,
        NVFP44Over6ErrMode,
    )

    return NVFP44Over6Config(
        e4m3_max=NVFP4_4O6_E4M3_MAX,
        err_mode=NVFP44Over6ErrMode.MAE,
        err_use_fast_math=False,
    )


def up_gate_block16_rows(tensor: torch.Tensor) -> torch.Tensor:
    """Reorder ``[E, 2*I, ...]`` from alternating ``(gate 2j, up 2j+1)`` to FlashInfer swap-AB block16 order.

    Within each 32-row block, rows 0..15 hold the 16 ``up`` channels and rows 16..31 hold
    the corresponding 16 ``gate`` channels. Works for both uint8/fp8 weights and byte scales.
    """
    if tensor.ndim != 3 or tensor.shape[1] % 32 != 0:
        raise ValueError(f"expected 3D tensor with dim1 divisible by 32, got {tuple(tensor.shape)}")
    rows = torch.arange(tensor.shape[1], device=tensor.device)
    index = 2 * (16 * (rows // 32) + (rows % 16)) + 1 - ((rows % 32) // 16)
    raw = tensor.view(torch.uint8)
    out = raw.index_select(1, index).contiguous()
    return out.view(tensor.dtype)


def up_gate_block16_row_perm_numpy(intermediate_size: int) -> np.ndarray:
    """Return the ``[2*I]`` int64 row permutation matching ``up_gate_block16_rows``."""
    rows = np.arange(2 * int(intermediate_size), dtype=np.int64)
    return 2 * (16 * (rows // 32) + (rows % 16)) + 1 - ((rows % 32) // 16)


def pack_up_gate_block16_pair(up: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Pack separate ``[I, ...]`` ``up`` and ``gate`` projections into FlashInfer block16 ``[2*I, ...]`` order.

    Within each 32-row block, rows 0..15 hold 16 ``up`` channels and rows 16..31 hold the
    matching 16 ``gate`` channels. Accepts 2D ``[I, K]`` or 3D ``[E, I, K]`` tensors.
    """
    if up.shape != gate.shape or up.dtype != gate.dtype:
        raise ValueError(f"up and gate must match in shape and dtype, got {up.shape}/{up.dtype} vs {gate.shape}/{gate.dtype}")
    if up.ndim == 2:
        inter, cols = up.shape
        if inter % 16 != 0:
            raise ValueError(f"intermediate_size must be divisible by 16, got {inter}")
        return torch.stack((up.view(inter // 16, 16, cols), gate.view(inter // 16, 16, cols)), dim=1).reshape(2 * inter, cols).contiguous()
    if up.ndim == 3:
        experts, inter, cols = up.shape
        if inter % 16 != 0:
            raise ValueError(f"intermediate_size must be divisible by 16, got {inter}")
        return torch.stack((up.view(experts, inter // 16, 16, cols), gate.view(experts, inter // 16, 16, cols)), dim=2).reshape(experts, 2 * inter, cols).contiguous()
    raise ValueError(f"expected 2D or 3D up/gate tensors, got ndim={up.ndim}")


@cache
def _csf32_stacked_geometry(tot_rows: int, cols: int):
    """Precompute and cache ``csf_32x2_v1`` block traversal tables for ``(tot_rows, cols)``."""
    from b12x.loader._csf_blocks import block_order, group_block_offsets

    blocks = block_order(tot_rows, cols)
    col_blocks = (cols + 1) // 2
    first = (blocks // col_blocks) * 32 * cols + (blocks % col_blocks) * 2
    width = np.minimum(2, cols - first % cols)
    local = np.arange(64)
    positions = first[:, None] + (local // 2) * cols + (local % 2)
    order = positions[local % 2 < width[:, None]]
    g_off = group_block_offsets(tot_rows, cols)
    pages = np.concatenate((g_off[:-1:32], g_off[-1:]))
    order_row = order // cols
    return first, order, order_row, pages


def decode_csf32_stacked_numpy(
    parts: dict[str, np.ndarray],
    num_experts: int,
    rows: int,
    cols: int,
    *,
    is_nvfp4: bool,
) -> np.ndarray:
    """Losslessly decode a stacked ``[E, rows, cols]`` ``csf_32x2_v1`` scale tensor.

    Supports both 4-bit offset streams (NVFP4 ``E4M3`` scales) and 1-bit offset streams
    (MXFP8 ``E8M0`` scales).
    """
    tot_rows = int(num_experts) * int(rows)
    first, order, order_row, pages = _csf32_stacked_geometry(tot_rows, int(cols))
    codes = np.asarray(parts["codes"], dtype=np.uint8).reshape(-1)
    if is_nvfp4:
        fields = np.empty(codes.size * 2, dtype=np.uint8)
        fields[0::2] = codes & 15
        fields[1::2] = codes >> 4
        if fields.size > order.size:
            fields = fields[: order.size]
    else:
        fields = np.unpackbits(codes, bitorder="little")[: order.size]

    bases = np.asarray(parts["bases"], dtype=np.uint8).reshape(-1)
    offsets_arr = np.asarray(parts["offsets"])
    page_bases = np.asarray(parts["page_bases"])
    exceptions = np.asarray(parts["exceptions"])

    out = np.empty(tot_rows * int(cols), dtype=np.uint8)
    out[order] = (bases[order_row].astype(np.uint16) + fields.astype(np.uint16)).astype(np.uint8)
    for page, (a, b) in enumerate(zip(pages[:-1], pages[1:], strict=True)):
        offsets = offsets_arr[a + page : b + page + 1].astype(np.int64)
        begin = int(page_bases[page]) // 2
        records = exceptions[begin : begin + int(offsets[-1])]
        if records.size:
            rblocks = np.repeat(first[a:b], np.diff(offsets))
            loc = (records & 255).astype(np.int64)
            out[rblocks + (loc // 2) * int(cols) + (loc % 2)] = (records >> 8).astype(np.uint8)
    return out.reshape(int(num_experts), int(rows), int(cols))


def interleave_expert_scales(scales_u8: torch.Tensor) -> torch.Tensor:
    """Apply FlashInfer CUTLASS 128x4 block-scale interleaving to ``[E, rows, cols]`` uint8 scales."""
    import flashinfer

    if scales_u8.ndim != 3 or scales_u8.dtype != torch.uint8:
        raise ValueError(f"expected 3D uint8 scale tensor [E, rows, cols], got {scales_u8.shape} {scales_u8.dtype}")
    e, rows, cols = scales_u8.shape
    return flashinfer.block_scale_interleave(scales_u8.contiguous()).view(torch.uint8).view(e, rows, cols).contiguous()


def view_scales_as_mma_layout(
    scales_interleaved: torch.Tensor,
    *,
    sf_vec_size: int,
) -> torch.Tensor:
    """Return a zero-copy 6D Blackwell MMA scale-factor view over contiguous interleaved ``[E, M, K//vec]``."""
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

    if scales_interleaved.ndim != 3 or not scales_interleaved.is_contiguous():
        raise ValueError("scales_interleaved must be contiguous 3D [E, M, K//vec]")
    e, m, sf_k = scales_interleaved.shape
    k = sf_k * int(sf_vec_size)
    mma = convert_sf_to_mma_layout(
        scales_interleaved.reshape(e * m, sf_k),
        m=m,
        k=k,
        num_groups=e,
        sf_vec_size=int(sf_vec_size),
    )
    if mma.data_ptr() != scales_interleaved.data_ptr():
        raise RuntimeError("convert_sf_to_mma_layout copied scale storage instead of returning a zero-copy view")
    return mma


def _quant_geometry(quant_format: str, hidden_size: int, intermediate_size: int):
    if quant_format in ("nvfp4", "nvfp4_static"):
        return (
            torch.uint8,
            (2 * intermediate_size, hidden_size // 2),
            (hidden_size, intermediate_size // 2),
            16,
            4,
            "float4_e2m1fn",
            "float8_e4m3fn",
        )
    if quant_format == "mxfp8":
        return (
            torch.float8_e4m3fn,
            (2 * intermediate_size, hidden_size),
            (hidden_size, intermediate_size),
            32,
            1,
            "float8_e4m3fn",
            "float8_e8m0fnu",
        )
    raise ValueError(f"unsupported quant_format={quant_format!r}; expected one of {SUPPORTED_QUANT_FORMATS}")


@weight_container(("device_views",))
class CuteDslDynamicHostTier:
    """Mapped Grace HOST_NUMA 3-plane weight+CSF tier + Dekker epoch-RCU state for SM103ExpertMoverRuntime.

    Uses the 4-plane mover ABI with plane 2 unused (0 bytes) so ``SM103ExpertMoverRuntime``
    copies an expert's weights and compressed ``csf_tma_v2`` scales in one 1D-TMA pass:
      plane 0: w13  [E_host, 2*I, H//pack]  uint8 (NVFP4) or float8_e4m3fn (MXFP8)
      plane 1: w2   [E_host, H, I//pack]    uint8 (NVFP4) or float8_e4m3fn (MXFP8)
      plane 2: None (0 bytes)
      plane 3: csf  [E_host, csf_row_bytes] uint8 (4-bit NVFP4 or 1-bit MXFP8 csf_tma_v2)
    """

    def __init__(
        self,
        *,
        quant_format: str,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        hbm_slots: int,
        csf_row_bytes: int,
        initial_hbm_experts: tuple[int, ...],
        storage,
        name: str,
        num_host_experts: int | None = None,
        shared_slot_owner: torch.Tensor | None = None,
        initial_slot_assignments: Sequence[tuple[int, int]] | None = None,
        mover_layer_idx: int = -1,
    ):
        w_dtype, w13_tail, w2_tail, sf_vec, csf_bits, _, _ = _quant_geometry(
            quant_format, int(hidden_size), int(intermediate_size)
        )
        device = torch.device("cuda", storage.device)
        initial_hbm_experts = tuple(int(e) for e in initial_hbm_experts)
        host_experts = int(num_experts) if num_host_experts is None else int(num_host_experts)
        csf_row_bytes = int(csf_row_bytes)
        is_global = shared_slot_owner is not None
        if csf_row_bytes <= 0 or csf_row_bytes % 256 != 0:
            raise ValueError(f"csf_row_bytes must be a positive multiple of 256, got {csf_row_bytes}")
        if not 1 <= host_experts <= num_experts:
            raise ValueError(f"num_host_experts={host_experts} must be in [1, {num_experts}]")
        if is_global:
            if hbm_slots < 2:
                raise ValueError(f"global-pool dynamic tier requires hbm_slots >= 2, got {hbm_slots}")
            if shared_slot_owner.shape != (int(hbm_slots),) or shared_slot_owner.dtype != torch.int32:
                raise ValueError(
                    f"shared_slot_owner must be int32[{hbm_slots}], got {shared_slot_owner.dtype}{tuple(shared_slot_owner.shape)}"
                )
            if mover_layer_idx < 0:
                raise ValueError(f"global-pool dynamic tier requires mover_layer_idx >= 0, got {mover_layer_idx}")
            if initial_slot_assignments is None:
                raise ValueError("global-pool dynamic tier requires initial_slot_assignments")
        else:
            if not 2 <= hbm_slots <= num_experts:
                raise ValueError(f"dynamic tier requires hbm_slots in [2, {num_experts}], got {hbm_slots}")
            if (
                not initial_hbm_experts
                or len(initial_hbm_experts) >= hbm_slots
                or len(set(initial_hbm_experts)) != len(initial_hbm_experts)
                or any(not 0 <= e < num_experts for e in initial_hbm_experts)
            ):
                raise ValueError("dynamic tier requires unique initial_hbm_experts leaving >= 1 spare slot")

        self.quant_format = quant_format
        self.sf_vec_size = sf_vec
        self.csf_bits = csf_bits
        self.csf_row_bytes = csf_row_bytes
        self.experts = int(num_experts)
        self.rows = host_experts
        self.hbm_slots = int(hbm_slots)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.is_global_pool = is_global
        self.predictor_binding = None
        self._name = name

        self.regions = []
        self.host_views: list[torch.Tensor | None] = []
        self.device_views: list[torch.Tensor | None] = []
        self.plane_row_bytes: list[int] = []

        for label, shape, dtype in (
            ("w13", (host_experts, *w13_tail), w_dtype),
            ("w2", (host_experts, *w2_tail), w_dtype),
        ):
            region = storage.host_allocate(f"{name}.{label}", (math.prod(shape),), dtype)
            hv = region.host_view.view(shape)
            dv = region.device_view.view(shape)
            row_bytes = dv.stride(0) * dv.element_size()
            if row_bytes % 16 != 0:
                raise ValueError(f"plane {label} row size {row_bytes} must be 16-byte aligned for 1D TMA")
            self.regions.append(region)
            self.host_views.append(hv)
            self.device_views.append(dv)
            self.plane_row_bytes.append(row_bytes)
            record_numeric_tensor(dv)

        # Plane 2: unused (0 bytes) so plane 3 carries compressed csf_tma_v2 rows.
        self.host_views.append(None)
        self.device_views.append(None)
        self.plane_row_bytes.append(0)

        csf_shape = (host_experts, csf_row_bytes)
        csf_region = storage.host_allocate(f"{name}.csf", (math.prod(csf_shape),), torch.uint8)
        csf_hv = csf_region.host_view.view(csf_shape)
        csf_dv = csf_region.device_view.view(csf_shape)
        self.regions.append(csf_region)
        self.host_views.append(csf_hv)
        self.device_views.append(csf_dv)
        self.plane_row_bytes.append(csf_row_bytes)
        record_numeric_tensor(csf_dv)

        slot_map = [-1] * self.experts
        if is_global:
            from hyperflare_recipes.components.sm103_expert_mover import pack_global_slot_owner

            assert shared_slot_owner is not None and initial_slot_assignments is not None
            updates: list[tuple[int, int]] = []
            seen_slots: set[int] = set()
            for expert, g_slot in initial_slot_assignments:
                e_i, s_i = int(expert), int(g_slot)
                if not 0 <= e_i < self.experts or not 0 <= s_i < self.hbm_slots:
                    raise ValueError(f"global slot assignment ({e_i}, {s_i}) out of bounds")
                if slot_map[e_i] != -1:
                    raise ValueError(f"duplicate expert {e_i} in global slot assignments")
                if s_i in seen_slots:
                    raise ValueError(f"duplicate shared slot {s_i} in global slot assignments")
                seen_slots.add(s_i)
                slot_map[e_i] = s_i
                updates.append((s_i, pack_global_slot_owner(mover_layer_idx, e_i)))
            if updates:
                idx_t = torch.tensor([s for s, _ in updates], dtype=torch.long, device=device)
                existing = shared_slot_owner.index_select(0, idx_t)
                if bool((existing >= 0).any().item()):
                    raise ValueError("shared_slot_owner contains already-occupied slot(s) in initial_slot_assignments")
                val_t = torch.tensor([v for _, v in updates], dtype=torch.int32, device=device)
                shared_slot_owner.index_put_((idx_t,), val_t)
            self.live_slot_map = persistent_copy(torch.tensor(slot_map, dtype=torch.int32, device=device))
            self.slot_owner = shared_slot_owner
            self.layer_epoch = persistent_zeros((1,), dtype=torch.int32, device=device)
            for t in (self.live_slot_map, self.layer_epoch):
                record_numeric_tensor(t)
        else:
            slot_owner = [-1] * self.hbm_slots
            for slot, expert in enumerate(initial_hbm_experts):
                slot_map[expert] = slot
                slot_owner[slot] = expert
            self.live_slot_map = persistent_copy(torch.tensor(slot_map, dtype=torch.int32, device=device))
            self.slot_owner = persistent_copy(torch.tensor(slot_owner, dtype=torch.int32, device=device))
            self.layer_epoch = persistent_zeros((1,), dtype=torch.int32, device=device)
            for t in (self.live_slot_map, self.slot_owner, self.layer_epoch):
                record_numeric_tensor(t)

    @property
    def w13_host(self) -> torch.Tensor:
        t = self.host_views[0]
        assert t is not None
        return t

    @property
    def w2_host(self) -> torch.Tensor:
        t = self.host_views[1]
        assert t is not None
        return t

    @property
    def csf_host(self) -> torch.Tensor:
        t = self.host_views[3]
        assert t is not None
        return t

    @property
    def w13_device(self) -> torch.Tensor:
        t = self.device_views[0]
        assert t is not None
        return t

    @property
    def w2_device(self) -> torch.Tensor:
        t = self.device_views[1]
        assert t is not None
        return t

    @property
    def csf_device(self) -> torch.Tensor:
        t = self.device_views[3]
        assert t is not None
        return t


@weight_container(
    (
        "w13_hbm",
        "w2_hbm",
        "csf_hbm",
        "w13_alpha_all",
        "w13_norm_const_all",
        "w2_alpha_all",
        "gscale_inv",
        "host_tier",
        "tier_slot_map",
    ),
    tuned=("w13_hbm", "w2_hbm", "csf_hbm"),
)
@dataclass(frozen=True, eq=False)
class CuteDslLayerWeights:
    """One SM103 TMA-native inline-CSF CuteDSL swap-AB MoE layer (NVFP4 4o6, NVFP4 static, or MXFP8)."""

    layer_idx: int
    quant_format: str
    num_experts: int
    hbm_slots: int
    hidden_size: int
    intermediate_size: int
    w13_hbm: torch.Tensor
    w2_hbm: torch.Tensor
    csf_hbm: torch.Tensor
    csf_row_bytes: int
    csf_layout: CsfTmaV2RowLayout
    w13_alpha_all: torch.Tensor
    w2_alpha_all: torch.Tensor
    gscale_inv: torch.Tensor | None
    host_tier: CuteDslDynamicHostTier | None
    tier_slot_map: torch.Tensor | None = None
    mover_layer_idx: int = -1
    situ_beta: float | None = 4.0
    situ_linear_beta: float | None = 25.0
    w13_norm_const_all: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.quant_format not in SUPPORTED_QUANT_FORMATS:
            raise ValueError(f"unsupported quant_format={self.quant_format!r}")
        if self.quant_format in ("nvfp4", "nvfp4_static") and self.gscale_inv is None:
            raise ValueError(f"{self.quant_format} CuteDslLayerWeights requires gscale_inv")
        if self.quant_format == "nvfp4_static" and self.w13_norm_const_all is None:
            raise ValueError("nvfp4_static CuteDslLayerWeights requires per-expert w13_norm_const_all (1 / a2)")
        if self.csf_row_bytes <= 0 or self.csf_row_bytes % 256 != 0:
            raise ValueError(f"csf_row_bytes must be a positive multiple of 256, got {self.csf_row_bytes}")
        if self.host_tier is None and self.hbm_slots < self.num_experts:
            raise ValueError(
                f"full-HBM CuteDslLayerWeights (host_tier=None) requires hbm_slots ({self.hbm_slots}) >= "
                f"num_experts ({self.num_experts})"
            )

    @property
    def sf_vec_size(self) -> int:
        return 16 if self.quant_format in ("nvfp4", "nvfp4_static") else 32

    @property
    def csf_bits(self) -> int:
        return 4 if self.quant_format in ("nvfp4", "nvfp4_static") else 1

    @property
    def is_full_hbm(self) -> bool:
        return self.host_tier is None and self.hbm_slots >= self.num_experts

    @property
    def is_global_pool(self) -> bool:
        return bool(self.host_tier is not None and getattr(self.host_tier, "is_global_pool", False))

    @property
    def effective_mover_layer_idx(self) -> int:
        return self.mover_layer_idx if self.mover_layer_idx >= 0 else self.layer_idx

    @property
    def num_host_experts(self) -> int:
        return 0 if self.host_tier is None else self.host_tier.rows

    @property
    def hbm_mover_planes(self) -> tuple[torch.Tensor, torch.Tensor, None, torch.Tensor]:
        return (self.w13_hbm, self.w2_hbm, None, self.csf_hbm)

    @property
    def plane_row_bytes(self) -> tuple[int, int, int, int]:
        return (
            int(self.w13_hbm.stride(0) * self.w13_hbm.element_size()),
            int(self.w2_hbm.stride(0) * self.w2_hbm.element_size()),
            0,
            int(self.csf_row_bytes),
        )

    @property
    def device(self) -> torch.device:
        return self.w13_hbm.device


@triton.jit
def _build_balanced_cold_slices_kernel(
    LiveSlotMapPtr,
    SliceExpertsPtr,
    SliceCountsPtr,
    SliceSlotMapPtr,
    NUM_HOST_EXPERTS: tl.constexpr,
    MAP_STRIDE: tl.constexpr,
    SLICE_CAP: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Partition all currently-cold host experts (``live_slot_map[e] < 0``) into 3 balanced TMA slices."""
    offs = tl.arange(0, BLOCK_E)
    mask = offs < NUM_HOST_EXPERTS
    slot_val = tl.load(LiveSlotMapPtr + offs, mask=mask, other=0)
    is_cold = mask & (slot_val < 0)
    cold_i32 = is_cold.to(tl.int32)
    rank = tl.cumsum(cold_i32, axis=0) - 1
    cold_count = tl.sum(cold_i32, axis=0)

    n0 = tl.minimum((cold_count + 2) // 3, SLICE_CAP)
    rem1 = tl.maximum(cold_count - n0, 0)
    n1 = tl.minimum((rem1 + 1) // 2, SLICE_CAP)
    n2 = tl.minimum(tl.maximum(rem1 - n1, 0), SLICE_CAP)

    tl.store(SliceCountsPtr + 0, n0)
    tl.store(SliceCountsPtr + 1, n1)
    tl.store(SliceCountsPtr + 2, n2)

    in0 = is_cold & (rank < n0)
    tl.store(SliceSlotMapPtr + 0 * MAP_STRIDE + offs, tl.where(in0, rank, -1), mask=mask)
    tl.store(SliceExpertsPtr + 0 * SLICE_CAP + rank, offs.to(tl.int32), mask=in0)

    r1 = rank - n0
    in1 = is_cold & (rank >= n0) & (r1 < n1)
    tl.store(SliceSlotMapPtr + 1 * MAP_STRIDE + offs, tl.where(in1, r1, -1), mask=mask)
    tl.store(SliceExpertsPtr + 1 * SLICE_CAP + r1, offs.to(tl.int32), mask=in1)

    r2 = rank - (n0 + n1)
    in2 = is_cold & (rank >= n0 + n1) & (r2 < n2)
    tl.store(SliceSlotMapPtr + 2 * MAP_STRIDE + offs, tl.where(in2, r2, -1), mask=mask)
    tl.store(SliceExpertsPtr + 2 * SLICE_CAP + r2, offs.to(tl.int32), mask=in2)


@triton.jit
def _split_hbm_from_slices_kernel(
    IdsPtr,
    WeightsPtr,
    ColdIdsOutPtr,
    ColdWeightsOutPtr,
    SliceSlotMapPtr,
    TOTAL_ELEMS,
    NUM_EXPERTS: tl.constexpr,
    NUM_HOST_EXPERTS: tl.constexpr,
    MAP_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Partition routed ``(Ids, Weights)`` into non-sliced HBM/fallback routes (in-place) and sliced cold routes."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL_ELEMS
    eid = tl.load(IdsPtr + offs, mask=mask, other=-1)
    w = tl.load(WeightsPtr + offs, mask=mask, other=0.0)
    valid = mask & (eid >= 0) & (eid < NUM_EXPERTS)
    in_host = mask & (eid >= 0) & (eid < NUM_HOST_EXPERTS)
    safe_e = tl.where(in_host, eid, 0)
    s0 = tl.load(SliceSlotMapPtr + 0 * MAP_STRIDE + safe_e, mask=in_host, other=-1)
    s1 = tl.load(SliceSlotMapPtr + 1 * MAP_STRIDE + safe_e, mask=in_host, other=-1)
    s2 = tl.load(SliceSlotMapPtr + 2 * MAP_STRIDE + safe_e, mask=in_host, other=-1)
    in_any_slice = in_host & ((s0 >= 0) | (s1 >= 0) | (s2 >= 0))
    keep_hbm = valid & (~in_any_slice)
    tl.store(IdsPtr + offs, tl.where(keep_hbm, eid, -1), mask=mask)
    tl.store(WeightsPtr + offs, tl.where(keep_hbm, w, 0.0), mask=mask)
    tl.store(ColdIdsOutPtr + offs, tl.where(in_any_slice, eid, -1), mask=mask)
    tl.store(ColdWeightsOutPtr + offs, tl.where(in_any_slice, w, 0.0), mask=mask)


@triton.jit
def _filter_staged_slice_routes_kernel(
    ColdIdsPtr,
    ColdWeightsPtr,
    OutIdsPtr,
    OutWeightsPtr,
    SliceMapRowPtr,
    TOTAL_ELEMS,
    NUM_HOST_EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Remap global expert IDs belonging to one staged slice into local ``[0, SLICE_CAP)`` indices."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL_ELEMS
    eid = tl.load(ColdIdsPtr + offs, mask=mask, other=-1)
    w = tl.load(ColdWeightsPtr + offs, mask=mask, other=0.0)
    valid = mask & (eid >= 0) & (eid < NUM_HOST_EXPERTS)
    safe_e = tl.where(valid, eid, 0)
    local_slot = tl.load(SliceMapRowPtr + safe_e, mask=valid, other=-1)
    hit = valid & (local_slot >= 0)
    tl.store(OutIdsPtr + offs, tl.where(hit, local_slot, -1), mask=mask)
    tl.store(OutWeightsPtr + offs, tl.where(hit, w, 0.0), mask=mask)


@triton.jit
def _staged_mask_to_slot_map_kernel(
    StagedMaskPtr,
    ActiveSlotMapPtr,
    NUM_HOST_EXPERTS: tl.constexpr,
    MAX_STAGED_ROWS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Convert 1-indexed ``staged_mask`` into 0-indexed dual-tier ``active_slot_map`` (``-1`` = host fallback)."""
    offs = tl.arange(0, BLOCK_E)
    mask = offs < NUM_HOST_EXPERTS
    sm = tl.load(StagedMaskPtr + offs, mask=mask, other=0)
    valid = (sm > 0) & (sm <= MAX_STAGED_ROWS)
    tl.store(ActiveSlotMapPtr + offs, tl.where(valid, sm - 1, -1), mask=mask)


@triton.jit
def _gather_slice_alphas_kernel(
    SliceExpertsRowPtr,
    SliceCountPtr,
    SrcA1Ptr,
    SrcNcPtr,
    SrcA2Ptr,
    DstA1Ptr,
    DstNcPtr,
    DstA2Ptr,
    SLICE_CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_NC: tl.constexpr,
):
    """Gather per-expert FC1/FC2 scale scalars for the ``<= SLICE_CAP`` experts in one staged slice."""
    offs = tl.arange(0, BLOCK)
    cnt = tl.load(SliceCountPtr)
    mask = offs < SLICE_CAP
    active = mask & (offs < cnt)
    eid = tl.load(SliceExpertsRowPtr + offs, mask=active, other=0)
    a1 = tl.load(SrcA1Ptr + eid, mask=active, other=1.0)
    a2 = tl.load(SrcA2Ptr + eid, mask=active, other=1.0)
    tl.store(DstA1Ptr + offs, tl.where(active, a1, 1.0), mask=mask)
    tl.store(DstA2Ptr + offs, tl.where(active, a2, 1.0), mask=mask)
    if HAS_NC:
        nc = tl.load(SrcNcPtr + eid, mask=active, other=1.0)
        tl.store(DstNcPtr + offs, tl.where(active, nc, 1.0), mask=mask)


class CuteDslPrefillStager:
    """Compact 3-plane HBM staging buffer ``(w13, w2, csf)`` for async 8-SM TMA selective prefill staging."""

    def __init__(
        self,
        *,
        quant_format: str = "nvfp4",
        num_host_experts: int,
        max_staged_rows: int,
        hidden_size: int,
        intermediate_size: int,
        max_csf_row_bytes: int,
        kernel_cache: Path,
        device: torch.device,
        num_buffers: int = 1,
    ):
        from hyperflare_recipes.components.sm103_mover_kernel import prepare as prepare_mover

        if num_buffers not in (1, 2):
            raise ValueError(f"CuteDslPrefillStager num_buffers must be 1 or 2, got {num_buffers}")
        if not 1 <= max_staged_rows <= num_host_experts:
            raise ValueError(f"max_staged_rows={max_staged_rows} must be in [1, {num_host_experts}]")
        max_csf_row_bytes = int(max_csf_row_bytes)
        if max_csf_row_bytes <= 0 or max_csf_row_bytes % 256 != 0:
            raise ValueError(f"max_csf_row_bytes must be a positive multiple of 256, got {max_csf_row_bytes}")

        w_dtype, w13_tail, w2_tail, sf_vec, csf_bits, _, _ = _quant_geometry(
            quant_format, int(hidden_size), int(intermediate_size)
        )
        self.quant_format = quant_format
        self.sf_vec_size = sf_vec
        self.csf_bits = csf_bits
        self.num_host_experts = int(num_host_experts)
        self.max_staged_rows = int(max_staged_rows)
        self.max_csf_row_bytes = max_csf_row_bytes
        self.num_buffers = int(num_buffers)
        self.device = device
        self.mover_ext = prepare_mover(kernel_cache)
        self.csf_ext = prepare_csf_kernels(kernel_cache)

        self.w13 = tuple(
            torch.empty((self.max_staged_rows, *w13_tail), dtype=w_dtype, device=device)
            for _ in range(self.num_buffers)
        )
        self.w2 = tuple(
            torch.empty((self.max_staged_rows, *w2_tail), dtype=w_dtype, device=device)
            for _ in range(self.num_buffers)
        )
        # Unused plane-2 placeholder (mover skips plane 2 when L.plane_row_bytes[2] == 0).
        self._dummy_plane2 = tuple(
            torch.zeros((self.max_staged_rows, 16), dtype=torch.uint8, device=device)
            for _ in range(self.num_buffers)
        )
        self.csf = tuple(
            torch.empty((self.max_staged_rows, self.max_csf_row_bytes), dtype=torch.uint8, device=device)
            for _ in range(self.num_buffers)
        )
        self.w13_row_bytes = int(self.w13[0].stride(0) * self.w13[0].element_size())
        self.w2_row_bytes = int(self.w2[0].stride(0) * self.w2[0].element_size())
        self.staged_mask = tuple(
            torch.zeros((self.num_host_experts,), dtype=torch.int32, device=device)
            for _ in range(self.num_buffers)
        )
        self.req_seq = tuple(
            torch.zeros((1,), dtype=torch.int32, device=device)
            for _ in range(self.num_buffers)
        )
        self.pred_req_seq = tuple(
            torch.zeros((1,), dtype=torch.int32, device=device)
            for _ in range(self.num_buffers)
        )
        # Double-buffered 3-way balanced slice descriptors for streaming 2-buffer FIFO prefill.
        self.stream_slice_experts = tuple(
            torch.zeros((3, self.max_staged_rows), dtype=torch.int32, device=device)
            for _ in range(2)
        )
        self.stream_slice_counts = tuple(
            torch.zeros((3,), dtype=torch.int32, device=device)
            for _ in range(2)
        )
        self.stream_slice_slot_map = tuple(
            torch.full((3, self.num_host_experts), -1, dtype=torch.int32, device=device)
            for _ in range(2)
        )
        self.stream_req_seq = tuple(
            tuple(torch.zeros((1,), dtype=torch.int32, device=device) for _ in range(3))
            for _ in range(2)
        )

    def supports_layer(self, layer: CuteDslLayerWeights) -> bool:
        """Return whether ``layer``'s 3-plane ``(w13, w2, csf)`` geometry fits this staging pool."""
        if layer.is_full_hbm or layer.host_tier is None:
            return False
        if layer.quant_format != self.quant_format:
            return False
        if not 1 <= layer.num_host_experts <= self.num_host_experts:
            return False
        rb = layer.host_tier.plane_row_bytes
        return (
            int(rb[0]) == self.w13_row_bytes
            and int(rb[1]) == self.w2_row_bytes
            and int(rb[2]) == 0
            and 0 < int(rb[3]) <= self.max_csf_row_bytes
        )

    def start(
        self,
        queue_header: torch.Tensor,
        moe_layer_idx: int,
        *,
        buf_idx: int = 0,
        min_cold: int = 8,
    ) -> None:
        b = buf_idx % self.num_buffers
        self.mover_ext.launch_stage_request(
            queue_header,
            int(moe_layer_idx),
            self.w13[b],
            self.w2[b],
            self._dummy_plane2[b],
            self.csf[b],
            self.staged_mask[b],
            self.req_seq[b],
            self.num_host_experts,
            int(min_cold),
            self.max_staged_rows,
        )

    def start_selective(
        self,
        queue_header: torch.Tensor,
        moe_layer_idx: int,
        cold_src_experts: torch.Tensor,
        cold_active_count: torch.Tensor,
        *,
        csf_row_bytes: int,
        buf_idx: int = 0,
        dst_offset: torch.Tensor | None = None,
        req_seq_out: torch.Tensor | None = None,
    ) -> None:
        b = buf_idx % self.num_buffers
        self.mover_ext.launch_selective_stage_request(
            queue_header,
            int(moe_layer_idx),
            self.w13[b],
            self.w2[b],
            self._dummy_plane2[b],
            self.csf[b],
            cold_src_experts,
            cold_active_count,
            self.req_seq[b] if req_seq_out is None else req_seq_out,
            self.max_staged_rows,
            dst_offset,
            int(csf_row_bytes),
        )

    def wait(
        self,
        queue_header: torch.Tensor,
        *,
        buf_idx: int = 0,
        req_seq: torch.Tensor | None = None,
    ) -> None:
        b = buf_idx % self.num_buffers
        self.csf_ext.launch_wait_stage_complete(
            queue_header,
            self.req_seq[b] if req_seq is None else req_seq,
        )

    def prepare_balanced_slices(self, layer: CuteDslLayerWeights, *, slot: int) -> None:
        """Partition all currently-cold host experts of ``layer`` into 3 balanced slices in ``slot``."""
        if not self.supports_layer(layer) or layer.host_tier is None:
            raise ValueError(
                f"layer {layer.layer_idx} (num_host_experts={layer.num_host_experts}, "
                f"quant_format={layer.quant_format!r}) is incompatible with this CuteDslPrefillStager"
            )
        s = int(slot) & 1
        n_exp = int(layer.num_host_experts)
        block_e = triton.next_power_of_2(n_exp)
        _build_balanced_cold_slices_kernel[(1,)](
            layer.host_tier.live_slot_map,
            self.stream_slice_experts[s],
            self.stream_slice_counts[s],
            self.stream_slice_slot_map[s],
            NUM_HOST_EXPERTS=n_exp,
            MAP_STRIDE=self.num_host_experts,
            SLICE_CAP=self.max_staged_rows,
            BLOCK_E=block_e,
            num_warps=4,
        )

    def start_balanced_slice(
        self,
        queue_header: torch.Tensor,
        layer: CuteDslLayerWeights,
        *,
        slot: int,
        slice_idx: int,
        buf_idx: int,
    ) -> None:
        """Enqueue one balanced cold-expert slice into the 8-SM persistent TMA mover's 4-slot FIFO."""
        s = int(slot) & 1
        si = int(slice_idx)
        self.start_selective(
            queue_header,
            layer.effective_mover_layer_idx,
            self.stream_slice_experts[s][si],
            self.stream_slice_counts[s][si : si + 1],
            csf_row_bytes=layer.csf_row_bytes,
            buf_idx=buf_idx,
            req_seq_out=self.stream_req_seq[s][si],
        )

    def wait_balanced_slice(
        self,
        queue_header: torch.Tensor,
        *,
        slot: int,
        slice_idx: int,
        buf_idx: int,
    ) -> None:
        """Wait for one balanced cold-expert slice staged into ``buf_idx`` to complete."""
        s = int(slot) & 1
        si = int(slice_idx)
        self.wait(queue_header, buf_idx=buf_idx, req_seq=self.stream_req_seq[s][si])

    def reset_state(self) -> None:
        for b in range(self.num_buffers):
            self.staged_mask[b].zero_()
            self.req_seq[b].zero_()
            self.pred_req_seq[b].zero_()
        for s in range(2):
            self.stream_slice_experts[s].zero_()
            self.stream_slice_counts[s].zero_()
            self.stream_slice_slot_map[s].fill_(-1)
            for si in range(3):
                self.stream_req_seq[s][si].zero_()


def _quantize_nvfp4_per_token_into(
    inp: torch.Tensor,
    gscale_inv: torch.Tensor,
    out_fp4: torch.Tensor,
    out_sf_flat: torch.Tensor,
    out_pts: torch.Tensor,
    *,
    sf_layout: int,
    enable_pdl: bool = True,
    valid_rows: torch.Tensor | None = None,
    row_limits: torch.Tensor | None = None,
    rows_per_group: int | None = None,
    sf_rows_per_group: int | None = None,
) -> torch.Tensor:
    """Invoke FlashInfer's compiled CuTe-DSL per-token NVFP4 4o6 quantizer into caller-owned buffers."""
    from flashinfer.quantization.kernels.nvfp4_quantize import (
        NVFP4_SF_VEC_SIZE,
        ROW_TILE_SIZE,
        SF_LAYOUT_8x4,
        SF_LAYOUT_LINEAR,
        _MAX_THREADS_PER_BLOCK,
        _get_compiled_kernel_nvfp4_per_token,
        _per_token_cta_threads,
        _round_up,
        get_device_sm_count,
    )

    m, k = int(inp.shape[0]), int(inp.shape[1])
    group_rows = 0 if rows_per_group is None else int(rows_per_group)
    scale_group_rows = 0 if sf_rows_per_group is None else int(sf_rows_per_group)
    num_sf_blocks_per_row = k // NVFP4_SF_VEC_SIZE
    if sf_layout == SF_LAYOUT_LINEAR:
        padded_m = m
        padded_sf_cols = num_sf_blocks_per_row
    elif sf_layout == SF_LAYOUT_8x4:
        padded_m = _round_up(m, 8)
        padded_sf_cols = ((num_sf_blocks_per_row + 3) // 4) * 4
    else:
        padded_m = _round_up(m, ROW_TILE_SIZE)
        padded_sf_cols = ((num_sf_blocks_per_row + 3) // 4) * 4
    scale_rows = padded_m
    if scale_group_rows:
        padded_m = _round_up(m, group_rows)
        scale_rows = (padded_m // group_rows) * scale_group_rows

    sf_bytes = scale_rows * padded_sf_cols
    if out_fp4.shape != (m, k // 2) or out_fp4.dtype != torch.uint8:
        raise ValueError(f"out_fp4 shape/dtype mismatch: {out_fp4.shape} {out_fp4.dtype}")
    if out_sf_flat.numel() < sf_bytes or out_sf_flat.dtype != torch.uint8:
        raise ValueError(f"out_sf_flat too small ({out_sf_flat.numel()} < {sf_bytes})")
    if out_pts.shape != (m,) or out_pts.dtype != torch.float32:
        raise ValueError(f"out_pts shape/dtype mismatch: {out_pts.shape} {out_pts.dtype}")

    dtype_key = "bfloat16" if inp.dtype == torch.bfloat16 else "float16"
    threads = _per_token_cta_threads(k, m)
    num_blocks = min(
        padded_m,
        get_device_sm_count(inp.device) * (_MAX_THREADS_PER_BLOCK // threads),
    )
    kernel_fn = _get_compiled_kernel_nvfp4_per_token(
        dtype_key,
        k,
        sf_layout,
        enable_pdl,
        False,
        _nvfp4_4o6_config(),
        False,
        threads,
        valid_rows is not None,
        group_rows,
        scale_group_rows,
    )
    sf_slice = out_sf_flat[:sf_bytes]
    kernel_fn(
        inp,
        out_fp4,
        sf_slice,
        out_pts,
        m,
        padded_m,
        gscale_inv,
        gscale_inv,
        num_blocks,
        valid_rows,
        row_limits,
    )
    return sf_slice.view(scale_rows, padded_sf_cols)


def _quantize_mxfp8_linear_into(
    inp: torch.Tensor,
    out_fp8_u8: torch.Tensor,
    out_sf_flat: torch.Tensor,
    *,
    enable_pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke FlashInfer's compiled CuTe-DSL linear MXFP8 quantizer into caller-owned buffers."""
    from flashinfer.cute_dsl.utils import get_num_sm
    from flashinfer.quantization.kernels.mxfp8_quantize import (
        MXFP8_2T_SF_THRESHOLD,
        SF_VEC_SIZE,
        _BLOCKS_PER_SM,
        _TORCH_DTYPE_KEY,
        _get_compiled_kernel_mxfp8_linear,
    )

    m, k = int(inp.shape[0]), int(inp.shape[1])
    if k % SF_VEC_SIZE != 0:
        raise ValueError(f"K={k} must be divisible by {SF_VEC_SIZE}")
    num_sf_blocks_per_row = k // SF_VEC_SIZE
    total_sf_blocks = m * num_sf_blocks_per_row
    use_2t = total_sf_blocks >= MXFP8_2T_SF_THRESHOLD
    dtype_key = _TORCH_DTYPE_KEY[inp.dtype]
    kernel_fn, sf_blocks_per_tb = _get_compiled_kernel_mxfp8_linear(
        dtype_key, k, enable_pdl, use_2t
    )
    target_grid = get_num_sm(inp.device) * _BLOCKS_PER_SM
    num_blocks = min((total_sf_blocks + sf_blocks_per_tb - 1) // sf_blocks_per_tb, target_grid)
    if out_fp8_u8.shape != (m, k) or out_fp8_u8.dtype != torch.uint8:
        raise ValueError(f"out_fp8_u8 shape/dtype mismatch: {out_fp8_u8.shape} {out_fp8_u8.dtype}")
    if out_sf_flat.numel() < total_sf_blocks or out_sf_flat.dtype != torch.uint8:
        raise ValueError(f"out_sf_flat too small ({out_sf_flat.numel()} < {total_sf_blocks})")
    sf_slice = out_sf_flat[:total_sf_blocks]
    kernel_fn(inp, out_fp8_u8, sf_slice, total_sf_blocks, num_blocks)
    return out_fp8_u8.view(torch.float8_e4m3fn), sf_slice.view(m, num_sf_blocks_per_row)


def default_swap_ab_tactic(num_tokens: int, quant_format: str = "nvfp4") -> tuple:
    """Return a proven SM103 5-tuple swap-AB tactic ``(tile, g1, g2, k_steps, use_clc)``."""
    del quant_format
    if num_tokens <= 8:
        tile = 16
        g1 = ((128, 16), (1, 1), False)
        g2 = ((128, 16), (1, 1), False)
        return (tile, g1, g2, (None, None), False)
    if num_tokens <= 64:
        tile = 32
        g1 = ((256, 32), (2, 1), False)
        g2 = ((256, 32), (2, 1), False)
        return (tile, g1, g2, (None, None), False)
    if num_tokens <= 512:
        tile = 64
        g1 = ((256, 64), (2, 1), False)
        g2 = ((256, 64), (2, 1), False)
        return (tile, g1, g2, (None, None), False)
    tile = 128
    g1 = ((256, 128), (2, 1), False)
    g2 = ((256, 128), (2, 1), False)
    return (tile, g1, g2, (None, None), False)


def _candidate_swap_ab_tactics(
    num_tokens: int,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    quant_format: str,
) -> list[tuple]:
    """Build a focused SM103 fused-CSF swap-AB candidate set for autotuning one ``(M, quant_format)``."""
    import cutlass
    from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_permuted_tokens

    if num_tokens <= 8:
        tiles = (16,)
        shapes = (
            ((128, 16), (1, 1), False),
            ((256, 16), (2, 1), False),
            ((512, 16), (2, 1), False),
        )
    elif num_tokens <= 64:
        tiles = (16, 32)
        shapes = None
    elif num_tokens <= 512:
        tiles = (32, 64)
        shapes = None
    else:
        tiles = (64, 128)
        shapes = None

    is_mxfp8 = quant_format == "mxfp8"
    is_nvfp4_static = quant_format == "nvfp4_static"
    act_dt = cutlass.Float8E4M3FN if is_mxfp8 else cutlass.Float4E2M1FN
    w_dt = act_dt
    sf_dt = cutlass.Float8E8M0FNU if is_mxfp8 else cutlass.Float8E4M3FN
    sf_vec = 32 if is_mxfp8 else 16
    g1_out_dt = (
        cutlass.Float8E4M3FN
        if is_mxfp8
        else (cutlass.Float4E2M1FN if is_nvfp4_static else cutlass.BFloat16)
    )
    g2_out_dt = cutlass.BFloat16

    out: list[tuple] = []
    for tile in tiles:
        if shapes is not None:
            gemm_cfgs = shapes
        elif num_tokens >= 16:
            gemm_cfgs = (
                ((128, tile), (1, 1), False),
                ((256, tile), (2, 1), False),
                ((512, tile), (2, 1), False),
            )
        else:
            gemm_cfgs = (
                ((128, tile), (1, 1), False),
                ((256, tile), (2, 1), False),
            )
        route_slots = get_max_num_permuted_tokens(num_tokens, top_k, num_local_experts, tile)
        for g1 in gemm_cfgs:
            for g2 in gemm_cfgs:
                for k_pair in ((None, None), (4, 4), (8, 8)):
                    ok = True
                    for m_ch, k_red, o_dt, g_cfg, k_st in (
                        (2 * intermediate_size, hidden_size, g1_out_dt, g1, k_pair[0]),
                        (hidden_size, intermediate_size, g2_out_dt, g2, k_pair[1]),
                    ):
                        if not Sm103FusedCsfGroupedGemmKernel.can_implement(
                            m=m_ch,
                            n=route_slots,
                            k=k_red,
                            output_dtype=o_dt,
                            activation_dtype=act_dt,
                            weight_dtype=w_dt,
                            sf_dtype=sf_dt,
                            sf_vec_size=sf_vec,
                            mma_tiler_mn=g_cfg[0],
                            cluster_shape_mn=g_cfg[1],
                            k_steps=k_st,
                        ):
                            ok = False
                            break
                    if ok:
                        out.append((tile, g1, g2, k_pair, False))
    return out


def allocate_cutedsl_moe_scratch(
    *,
    max_tokens: int,
    num_experts: int,
    max_hbm_slots: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    device: torch.device,
    quant_format: str | None = None,
    allocate_cold: bool = True,
    allocate_shared_out: bool = True,
) -> dict[str, torch.Tensor]:
    """Allocate shared scratch buffers reused across all SM103 CuteDSL MoE layers and capacities."""
    from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_permuted_tokens, get_max_num_tiles

    m = int(max_tokens)
    e = int(num_experts)
    # Unified dual-tier mode sorts across all E experts using the primary ("hbm") workspace.
    h_slots = max(int(max_hbm_slots), e)
    h = int(hidden_size)
    inter = int(intermediate_size)
    k = int(top_k)

    hbm_tiles = (16, 32, 64, 128, 256) if m >= 1024 else (16, 32, 64, 128)
    max_mp_hbm = max(get_max_num_permuted_tokens(m, k, h_slots, t) for t in hbm_tiles)
    max_mp_cold = max(get_max_num_permuted_tokens(m, k, e, t) for t in (16, 32, 64, 128))
    max_tiles_hbm = max(get_max_num_tiles(m, k, h_slots, t) for t in hbm_tiles)
    max_tiles_cold = max(get_max_num_tiles(m, k, e, t) for t in (16, 32, 64, 128))

    sf_cols_inter = ((inter // 16 + 3) // 4) * 4

    def _max_sf_rows(n_loc: int, tile_choices: tuple[int, ...]) -> int:
        best = 0
        for t in tile_choices:
            if m > 512 and t < 64:
                continue
            if m > 64 and t < 32:
                continue
            n_tiles = get_max_num_tiles(m, k, n_loc, t)
            best = max(best, n_tiles * ((t + 127) // 128) * 128)
        return max(best, 128)

    sf_bytes_hbm = _max_sf_rows(h_slots, hbm_tiles) * sf_cols_inter
    sf_bytes_cold = _max_sf_rows(e, (16, 32, 64, 128)) * sf_cols_inter

    x_q_bytes = m * (h // 2) if quant_format == "nvfp4_static" else m * h
    x_q_raw = torch.empty((x_q_bytes,), dtype=torch.uint8, device=device)
    x_sf_raw = torch.empty((m * (h // 16),), dtype=torch.uint8, device=device)
    x_pts = torch.empty((m,), dtype=torch.float32, device=device)
    need_gemm1_raw = quant_format != "nvfp4_static"
    max_active_hbm = min(m * k, h_slots)
    max_active_cold = min(m * k, e)
    router_part_elems = 12 * min(m, 32) * max(e, 384)

    scratch = {
        "moe_router_part_buf": torch.empty((router_part_elems,), dtype=torch.float32, device=device),
        "moe_route_scratch": torch.zeros((1060,), dtype=torch.int32, device=device),
        "moe_hbm_ids": torch.empty((m, k), dtype=torch.int32, device=device),
        "moe_hbm_weights": torch.empty((m, k), dtype=torch.float32, device=device),
        "moe_cold_ids": torch.empty((m, k), dtype=torch.int32, device=device),
        "moe_cold_weights": torch.empty((m, k), dtype=torch.float32, device=device),
        "moe_hbm_active_count": torch.zeros((1,), dtype=torch.int32, device=device),
        "moe_hbm_src_experts": torch.empty((max_active_hbm,), dtype=torch.int32, device=device),
        "moe_hbm_dst_slots": torch.empty((max_active_hbm,), dtype=torch.int32, device=device),
        "moe_cold_active_count": torch.zeros((1,), dtype=torch.int32, device=device),
        "moe_cold_src_experts": torch.empty((max_active_cold,), dtype=torch.int32, device=device),
        "moe_cold_dst_slots": torch.empty((max_active_cold,), dtype=torch.int32, device=device),
        "moe_hbm_o1": torch.empty((h_slots,), dtype=torch.float32, device=device),
        "moe_hbm_o1g": torch.empty((h_slots,), dtype=torch.float32, device=device),
        "moe_hbm_o2": torch.empty((h_slots,), dtype=torch.float32, device=device),
        "moe_cold_o1": torch.empty((e,), dtype=torch.float32, device=device),
        "moe_cold_o1g": torch.empty((e,), dtype=torch.float32, device=device),
        "moe_cold_o2": torch.empty((e,), dtype=torch.float32, device=device),
        "moe_pred_count": torch.zeros((1,), dtype=torch.int32, device=device),
        "moe_pred_src_experts": torch.empty((max_active_cold,), dtype=torch.int32, device=device),
        "moe_pred_slot_map": torch.full((e,), -1, dtype=torch.int32, device=device),
        "moe_delta_count": torch.zeros((1,), dtype=torch.int32, device=device),
        "moe_delta_src_experts": torch.empty((max_active_cold,), dtype=torch.int32, device=device),
        "moe_pred_scratch": torch.zeros((32,), dtype=torch.int32, device=device),
        "cdsl_active_slot_map": torch.empty((e,), dtype=torch.int32, device=device),
        "cdsl_x_q_raw": x_q_raw,
        "cdsl_x_sf_raw": x_sf_raw,
        "cdsl_x_pts": x_pts,
        "cdsl_hbm_tile_expert": torch.empty((max_tiles_hbm,), dtype=torch.int32, device=device),
        "cdsl_hbm_tile_mn_limit": torch.empty((max_tiles_hbm,), dtype=torch.int32, device=device),
        "cdsl_hbm_exp_to_perm": torch.empty((m * k,), dtype=torch.int32, device=device),
        "cdsl_hbm_perm_to_exp": torch.empty((max_mp_hbm,), dtype=torch.int32, device=device),
        "cdsl_hbm_total_padded": torch.empty((1,), dtype=torch.int32, device=device),
        "cdsl_hbm_num_tiles": torch.empty((1,), dtype=torch.int32, device=device),
        "cdsl_hbm_inter_fp4": torch.empty((max_mp_hbm * (inter // 2),), dtype=torch.uint8, device=device),
        "cdsl_hbm_inter_sf": torch.empty((sf_bytes_hbm,), dtype=torch.uint8, device=device),
        "cdsl_hbm_inter_pts": torch.empty((max_mp_hbm,), dtype=torch.float32, device=device),
    }
    if allocate_shared_out:
        scratch["moe_shared_out"] = torch.empty((m, h), dtype=torch.bfloat16, device=device)
    if allocate_cold:
        scratch["moe_cold_out"] = torch.empty((m, h), dtype=torch.bfloat16, device=device)
        scratch["cdsl_cold_tile_expert"] = torch.empty((max_tiles_cold,), dtype=torch.int32, device=device)
        scratch["cdsl_cold_tile_mn_limit"] = torch.empty((max_tiles_cold,), dtype=torch.int32, device=device)
        scratch["cdsl_cold_exp_to_perm"] = torch.empty((m * k,), dtype=torch.int32, device=device)
        scratch["cdsl_cold_perm_to_exp"] = torch.empty((max_mp_cold,), dtype=torch.int32, device=device)
        scratch["cdsl_cold_total_padded"] = torch.empty((1,), dtype=torch.int32, device=device)
        scratch["cdsl_cold_num_tiles"] = torch.empty((1,), dtype=torch.int32, device=device)
        scratch["cdsl_cold_inter_fp4"] = torch.empty((max_mp_cold * (inter // 2),), dtype=torch.uint8, device=device)
        scratch["cdsl_cold_inter_sf"] = torch.empty((sf_bytes_cold,), dtype=torch.uint8, device=device)
        scratch["cdsl_cold_inter_pts"] = torch.empty((max_mp_cold,), dtype=torch.float32, device=device)
    if need_gemm1_raw:
        scratch["cdsl_hbm_gemm1_raw"] = torch.empty((max_mp_hbm * inter * 2,), dtype=torch.uint8, device=device)
        if allocate_cold:
            scratch["cdsl_cold_gemm1_raw"] = torch.empty((max_mp_cold * inter * 2,), dtype=torch.uint8, device=device)
    return scratch


def _slice_sort_buffers(
    scratch: dict[str, torch.Tensor] | None,
    prefix: str,
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    num_local_experts: int,
    tile_size: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int, int]:
    from flashinfer.fused_moe.cute_dsl.moe_utils import (
        allocate_moe_sort_buffers,
        get_max_num_permuted_tokens,
        get_max_num_tiles,
    )

    max_tiles = get_max_num_tiles(num_tokens, top_k, num_local_experts, tile_size)
    max_pm = get_max_num_permuted_tokens(num_tokens, top_k, num_local_experts, tile_size)
    if scratch is not None and f"{prefix}_tile_expert" in scratch:
        if (
            scratch[f"{prefix}_tile_expert"].numel() >= max_tiles
            and scratch[f"{prefix}_perm_to_exp"].numel() >= max_pm
            and scratch[f"{prefix}_exp_to_perm"].numel() >= num_tokens * top_k
        ):
            return (
                {
                    "out_tile_idx_to_expert_idx": scratch[f"{prefix}_tile_expert"][:max_tiles],
                    "out_tile_idx_to_mn_limit": scratch[f"{prefix}_tile_mn_limit"][:max_tiles],
                    "out_expanded_idx_to_permuted_idx": scratch[f"{prefix}_exp_to_perm"][
                        : num_tokens * top_k
                    ].view(num_tokens, top_k),
                    "out_permuted_idx_to_expanded_idx": scratch[f"{prefix}_perm_to_exp"][:max_pm],
                    "out_total_num_padded_tokens": scratch[f"{prefix}_total_padded"],
                    "out_num_non_exiting_tiles": scratch[f"{prefix}_num_tiles"],
                },
                max_tiles,
                max_pm,
            )
    bufs = allocate_moe_sort_buffers(
        num_tokens,
        num_experts,
        top_k,
        num_local_experts=num_local_experts,
        tile_tokens_dim=tile_size,
        device=str(device),
    )
    return bufs, max_tiles, max_pm


class PreparedSm103CuteDslMoE:
    """Dual-tier SM103 Parallax MoE engine built on TMA-native fused inline-CSF CuteDSL swap-AB.

    Supports both ``quant_format="nvfp4"`` (per-token 4o6, 4-bit inline CSF, SiTU) and
    ``quant_format="mxfp8"`` (fused FC1 output quantization, 1-bit inline CSF, SiTU) with
    zero dynamic allocations during graph capture.
    """

    def __init__(
        self,
        *,
        num_tokens: int,
        num_experts: int,
        hbm_slots: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        scaling_factor: float,
        quant_format: str,
        kernel_cache: Path,
        device: torch.device,
        hbm_tactic: tuple | None = None,
        unified_tactic: tuple | None = None,
        cold_tactic: tuple | None = None,
        queue_header: torch.Tensor | None = None,
        num_host_experts: int | None = None,
        cold_local_experts: int | None = None,
        full_hbm_only: bool = False,
        global_pool: bool = False,
        shared_scratch: dict[str, torch.Tensor] | None = None,
        cold_stream: torch.cuda.Stream | None = None,
        shared_stream: torch.cuda.Stream | None = None,
        compute_sms: int | None = None,
        cold_sm_count: int | None = None,
        situ_beta: float | None = 4.0,
        situ_linear_beta: float | None = 25.0,
    ):
        if quant_format not in SUPPORTED_QUANT_FORMATS:
            raise ValueError(f"unsupported quant_format={quant_format!r}")
        if num_tokens < 1 or hidden_size <= 0 or hidden_size % 128 != 0 or intermediate_size % 128 != 0:
            raise ValueError("CuteDSL swap-AB MoE requires M >= 1 and hidden/intermediate divisible by 128")

        host_experts = int(num_experts) if num_host_experts is None else int(num_host_experts)
        cold_local = host_experts if cold_local_experts is None else int(cold_local_experts)

        self.num_tokens = int(num_tokens)
        self.num_experts = int(num_experts)
        self.num_host_experts = host_experts
        self.cold_local_experts = cold_local
        self.hbm_slots = int(hbm_slots)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.top_k = int(top_k)
        self.scaling_factor = float(scaling_factor)
        self.quant_format = quant_format
        self.is_nvfp4_4o6 = quant_format == "nvfp4"
        self.is_nvfp4_static = quant_format == "nvfp4_static"
        self.is_nvfp4 = quant_format in ("nvfp4", "nvfp4_static")
        self.sf_vec_size = 16 if self.is_nvfp4 else 32
        self.a_dtype = "float4_e2m1fn" if self.is_nvfp4 else "float8_e4m3fn"
        self.b_dtype = self.a_dtype
        self.sf_dtype = "float8_e4m3fn" if self.is_nvfp4 else "float8_e8m0fnu"
        self.situ_beta = None if situ_beta is None else float(situ_beta)
        self.situ_linear_beta = None if situ_linear_beta is None else float(situ_linear_beta)
        self.device = device
        self.queue_header = queue_header
        self.global_pool = bool(global_pool)
        self.full_hbm_only = bool(full_hbm_only)
        self.compute_sms = None if compute_sms is None else int(compute_sms)
        default_cold_sms = 48 if self.compute_sms is None else min(48, self.compute_sms)
        self.cold_sm_count = default_cold_sms if cold_sm_count is None else int(cold_sm_count)
        self.ext = prepare_csf_kernels(kernel_cache)
        self._fp4_static_quant = _sm103_fp4_quantizer().fp4_quantize if self.is_nvfp4_static else None

        self.hbm_tactic = (
            hbm_tactic
            if hbm_tactic is not None
            else default_swap_ab_tactic(self.num_tokens, self.quant_format)
        )
        self.unified_tactic = (
            unified_tactic
            if unified_tactic is not None
            else self.hbm_tactic
        )
        self.cold_tactic = (
            cold_tactic
            if cold_tactic is not None
            else default_swap_ab_tactic(self.num_tokens, self.quant_format)
        )

        self.cold_stream = torch.cuda.Stream(device=device, priority=-1) if cold_stream is None else cold_stream
        self.shared_stream = torch.cuda.Stream(device=device) if shared_stream is None else shared_stream
        self._ev_in = torch.cuda.Event()
        self._ev_quant = torch.cuda.Event()
        self._ev_route = torch.cuda.Event()
        self._ev_cold = torch.cuda.Event()
        self._ev_shared = torch.cuda.Event()

        if (
            self.num_tokens <= 32
            and self.num_experts == 384
            and self.hidden_size == 4608
            and self.top_k == 8
        ):
            self._fused_router_kind = "e384_h4608_k8"
            part_elems = 9 * self.num_tokens * self.num_experts
        elif (
            self.num_tokens <= 32
            and self.num_experts == 256
            and self.hidden_size == 6144
            and self.top_k == 8
        ):
            self._fused_router_kind = "e256_h6144_k8"
            part_elems = 12 * self.num_tokens * self.num_experts
        else:
            self._fused_router_kind = None
            part_elems = 0
        self._fused_router_supported = self._fused_router_kind is not None
        self.router_part_buf = None
        if self._fused_router_supported:
            if (
                shared_scratch is not None
                and "moe_router_part_buf" in shared_scratch
                and shared_scratch["moe_router_part_buf"].numel() >= part_elems
            ):
                self.router_part_buf = shared_scratch["moe_router_part_buf"][:part_elems]
            else:
                self.router_part_buf = torch.empty((part_elems,), dtype=torch.float32, device=device)
            if device.type == "cuda":
                if self._fused_router_kind == "e384_h4608_k8":
                    self.ext.configure_inkling2_fused_router()
                else:
                    self.ext.configure_bf16_router_256x6144()

        if shared_scratch is not None and "cdsl_active_slot_map" in shared_scratch:
            self.active_slot_map = shared_scratch["cdsl_active_slot_map"][: self.num_experts]
        else:
            self.active_slot_map = torch.empty((self.num_experts,), dtype=torch.int32, device=device)

        id_map = torch.arange(self.num_experts, dtype=torch.int32, device=device)
        self._full_hbm_identity_slot_map = (
            persistent_copy(id_map) if device.type == "cuda" else id_map
        )
        self.delta_dst_offset = torch.zeros((1,), dtype=torch.int32, device=device)

        max_hbm_cap = self.num_experts if self.global_pool else max(self.num_experts, self.hbm_slots)
        self.max_active_hbm = min(self.num_tokens * self.top_k, max_hbm_cap)
        self.max_active_cold = min(self.num_tokens * self.top_k, self.cold_local_experts)
        if shared_scratch is not None and "moe_route_scratch" in shared_scratch:
            self.route_scratch = shared_scratch["moe_route_scratch"]
            self.hbm_ids = shared_scratch["moe_hbm_ids"][: self.num_tokens]
            self.hbm_weights = shared_scratch["moe_hbm_weights"][: self.num_tokens]
            self.cold_ids = shared_scratch["moe_cold_ids"][: self.num_tokens]
            self.cold_weights = shared_scratch["moe_cold_weights"][: self.num_tokens]
            self.hbm_active_count = shared_scratch["moe_hbm_active_count"]
            hbm_cap_s = min(self.max_active_hbm, int(shared_scratch["moe_hbm_src_experts"].numel()))
            self.hbm_src_experts = shared_scratch["moe_hbm_src_experts"][:hbm_cap_s]
            self.hbm_dst_slots = shared_scratch["moe_hbm_dst_slots"][:hbm_cap_s]
            self.cold_active_count = shared_scratch["moe_cold_active_count"]
            self.cold_src_experts = shared_scratch["moe_cold_src_experts"][: self.max_active_cold]
            self.cold_dst_slots = shared_scratch["moe_cold_dst_slots"][: self.max_active_cold]
            self.cold_out = (
                shared_scratch["moe_cold_out"][: self.num_tokens]
                if "moe_cold_out" in shared_scratch
                else (
                    None
                    if self.global_pool
                    else torch.empty((self.num_tokens, self.hidden_size), dtype=torch.bfloat16, device=device)
                )
            )
            self.shared_out = (
                shared_scratch["moe_shared_out"][: self.num_tokens]
                if "moe_shared_out" in shared_scratch
                else None
            )
            alpha_cap_s = min(max_hbm_cap, int(shared_scratch["moe_hbm_o1"].numel()))
            self.hbm_alpha1 = shared_scratch["moe_hbm_o1"][:alpha_cap_s]
            self.hbm_norm_const = shared_scratch["moe_hbm_o1g"][:alpha_cap_s]
            self.hbm_alpha2 = shared_scratch["moe_hbm_o2"][:alpha_cap_s]
            self.cold_alpha1 = shared_scratch["moe_cold_o1"][: self.cold_local_experts]
            self.cold_alpha1_dup = shared_scratch["moe_cold_o1g"][: self.cold_local_experts]
            self.cold_alpha2 = shared_scratch["moe_cold_o2"][: self.cold_local_experts]
            self.pred_count = shared_scratch["moe_pred_count"]
            self.pred_src_experts = shared_scratch["moe_pred_src_experts"][: self.max_active_cold]
            self.pred_slot_map = shared_scratch["moe_pred_slot_map"][: self.num_host_experts]
            self.delta_count = shared_scratch["moe_delta_count"]
            self.delta_src_experts = shared_scratch["moe_delta_src_experts"][: self.max_active_cold]
            self.pred_scratch = shared_scratch["moe_pred_scratch"]
        else:
            self.route_scratch = torch.zeros((1060,), dtype=torch.int32, device=device)
            self.hbm_ids = torch.empty((self.num_tokens, self.top_k), dtype=torch.int32, device=device)
            self.hbm_weights = torch.empty((self.num_tokens, self.top_k), dtype=torch.float32, device=device)
            self.cold_ids = torch.empty((self.num_tokens, self.top_k), dtype=torch.int32, device=device)
            self.cold_weights = torch.empty((self.num_tokens, self.top_k), dtype=torch.float32, device=device)
            self.hbm_active_count = torch.zeros((1,), dtype=torch.int32, device=device)
            self.hbm_src_experts = torch.empty((self.max_active_hbm,), dtype=torch.int32, device=device)
            self.hbm_dst_slots = torch.empty((self.max_active_hbm,), dtype=torch.int32, device=device)
            self.cold_active_count = torch.zeros((1,), dtype=torch.int32, device=device)
            self.cold_src_experts = torch.empty((self.max_active_cold,), dtype=torch.int32, device=device)
            self.cold_dst_slots = torch.empty((self.max_active_cold,), dtype=torch.int32, device=device)
            self.cold_out = torch.empty((self.num_tokens, self.hidden_size), dtype=torch.bfloat16, device=device)
            self.shared_out = torch.empty((self.num_tokens, self.hidden_size), dtype=torch.bfloat16, device=device)
            self.hbm_alpha1 = torch.empty((max_hbm_cap,), dtype=torch.float32, device=device)
            self.hbm_norm_const = torch.empty((max_hbm_cap,), dtype=torch.float32, device=device)
            self.hbm_alpha2 = torch.empty((max_hbm_cap,), dtype=torch.float32, device=device)
            self.cold_alpha1 = torch.empty((self.cold_local_experts,), dtype=torch.float32, device=device)
            self.cold_alpha1_dup = torch.empty((self.cold_local_experts,), dtype=torch.float32, device=device)
            self.cold_alpha2 = torch.empty((self.cold_local_experts,), dtype=torch.float32, device=device)
            self.pred_count = torch.zeros((1,), dtype=torch.int32, device=device)
            self.pred_src_experts = torch.empty((self.max_active_cold,), dtype=torch.int32, device=device)
            self.pred_slot_map = torch.full((self.num_host_experts,), -1, dtype=torch.int32, device=device)
            self.delta_count = torch.zeros((1,), dtype=torch.int32, device=device)
            self.delta_src_experts = torch.empty((self.max_active_cold,), dtype=torch.int32, device=device)
            self.pred_scratch = torch.zeros((32,), dtype=torch.int32, device=device)

        x_q_bytes = self.num_tokens * (self.hidden_size // (2 if self.is_nvfp4 else 1))
        x_sf_bytes = self.num_tokens * (self.hidden_size // self.sf_vec_size)
        if shared_scratch is not None and "cdsl_x_q_raw" in shared_scratch:
            self.x_q_u8 = shared_scratch["cdsl_x_q_raw"][:x_q_bytes].view(
                self.num_tokens, self.hidden_size // (2 if self.is_nvfp4 else 1)
            )
            self.x_sf_flat = shared_scratch["cdsl_x_sf_raw"][:x_sf_bytes]
            self.x_pts = shared_scratch["cdsl_x_pts"][: self.num_tokens]
        else:
            self.x_q_u8 = torch.empty(
                (self.num_tokens, self.hidden_size // (2 if self.is_nvfp4 else 1)),
                dtype=torch.uint8,
                device=device,
            )
            self.x_sf_flat = torch.empty((x_sf_bytes,), dtype=torch.uint8, device=device)
            self.x_pts = torch.empty((self.num_tokens,), dtype=torch.float32, device=device)

        # HBM (hbm_slots), unified dual-tier (num_experts, aliasing HBM scratch), and Cold (staged) workspaces.
        self._init_tier_workspaces(
            shared_scratch, tier_name="hbm", scratch_prefix="cdsl_hbm", n_local=self.hbm_slots, tactic=self.hbm_tactic
        )
        if not self.full_hbm_only:
            self._init_tier_workspaces(
                shared_scratch,
                tier_name="unified",
                scratch_prefix="cdsl_hbm",
                n_local=self.num_experts,
                tactic=self.unified_tactic,
            )
            if not self.global_pool:
                self._init_tier_workspaces(
                    shared_scratch,
                    tier_name="cold",
                    scratch_prefix="cdsl_cold",
                    n_local=max(self.cold_local_experts, self.num_host_experts),
                    tactic=self.cold_tactic,
                )

    def _init_tier_workspaces(
        self,
        shared_scratch: dict[str, torch.Tensor] | None,
        *,
        tier_name: str,
        scratch_prefix: str,
        n_local: int,
        tactic: tuple,
    ) -> None:
        tile = int(tactic[0])
        sort_bufs, _, max_pm = _slice_sort_buffers(
            shared_scratch,
            scratch_prefix,
            num_tokens=self.num_tokens,
            num_experts=self.num_experts,
            top_k=self.top_k,
            num_local_experts=n_local,
            tile_size=tile,
            device=self.device,
        )
        if self.is_nvfp4_static:
            g1_bytes = max_pm * (self.intermediate_size // 2)
            if (
                shared_scratch is not None
                and f"{scratch_prefix}_inter_fp4" in shared_scratch
                and shared_scratch[f"{scratch_prefix}_inter_fp4"].numel() >= g1_bytes
            ):
                gemm1_out = shared_scratch[f"{scratch_prefix}_inter_fp4"][:g1_bytes].view(
                    max_pm, self.intermediate_size // 2
                )
            else:
                gemm1_out = torch.empty((max_pm, self.intermediate_size // 2), dtype=torch.uint8, device=self.device)
            from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

            sf_group_rows = ((tile + 127) // 128) * 128
            scale_rows = (max_pm // tile) * sf_group_rows
            padded_sf_cols = ((self.intermediate_size // 16 + 3) // 4) * 4
            sf_bytes = scale_rows * padded_sf_cols
            if (
                shared_scratch is not None
                and f"{scratch_prefix}_inter_sf" in shared_scratch
                and shared_scratch[f"{scratch_prefix}_inter_sf"].numel() >= sf_bytes
            ):
                g1_sf_2d = shared_scratch[f"{scratch_prefix}_inter_sf"][:sf_bytes].view(scale_rows, padded_sf_cols)
            else:
                g1_sf_2d = torch.empty((scale_rows, padded_sf_cols), dtype=torch.uint8, device=self.device)
            gemm1_out_scale = convert_sf_to_mma_layout(
                g1_sf_2d, m=scale_rows, k=self.intermediate_size, num_groups=1, sf_vec_size=16
            )
            inter_fp4 = inter_sf_flat = inter_pts = None
        else:
            g1_dtype = torch.bfloat16 if self.is_nvfp4_4o6 else torch.float8_e4m3fn
            g1_elem_bytes = 2 if self.is_nvfp4_4o6 else 1
            g1_bytes = max_pm * self.intermediate_size * g1_elem_bytes
            if (
                shared_scratch is not None
                and f"{scratch_prefix}_gemm1_raw" in shared_scratch
                and shared_scratch[f"{scratch_prefix}_gemm1_raw"].numel() >= g1_bytes
            ):
                gemm1_out = (
                    shared_scratch[f"{scratch_prefix}_gemm1_raw"][:g1_bytes]
                    .view(g1_dtype)
                    .view(max_pm, self.intermediate_size)
                )
            else:
                gemm1_out = torch.empty((max_pm, self.intermediate_size), dtype=g1_dtype, device=self.device)

            if self.is_nvfp4_4o6:
                sf_group_rows = ((tile + 127) // 128) * 128
                scale_rows = (max_pm // tile) * sf_group_rows
                padded_sf_cols = ((self.intermediate_size // 16 + 3) // 4) * 4
                sf_bytes = scale_rows * padded_sf_cols
                inter_fp4_bytes = max_pm * (self.intermediate_size // 2)
                if (
                    shared_scratch is not None
                    and f"{scratch_prefix}_inter_fp4" in shared_scratch
                    and shared_scratch[f"{scratch_prefix}_inter_fp4"].numel() >= inter_fp4_bytes
                    and shared_scratch[f"{scratch_prefix}_inter_sf"].numel() >= sf_bytes
                    and shared_scratch[f"{scratch_prefix}_inter_pts"].numel() >= max_pm
                ):
                    inter_fp4 = shared_scratch[f"{scratch_prefix}_inter_fp4"][:inter_fp4_bytes].view(
                        max_pm, self.intermediate_size // 2
                    )
                    inter_sf_flat = shared_scratch[f"{scratch_prefix}_inter_sf"][:sf_bytes]
                    inter_pts = shared_scratch[f"{scratch_prefix}_inter_pts"][:max_pm]
                else:
                    inter_fp4 = torch.empty((max_pm, self.intermediate_size // 2), dtype=torch.uint8, device=self.device)
                    inter_sf_flat = torch.empty((sf_bytes,), dtype=torch.uint8, device=self.device)
                    inter_pts = torch.empty((max_pm,), dtype=torch.float32, device=self.device)
                gemm1_out_scale = None
            else:
                scale_rest_n = (self.intermediate_size + 127) // 128
                scale_rest_m = ((max_pm + tile - 1) // tile) * ((tile + 127) // 128)
                sf_bytes = 512 * scale_rest_m * scale_rest_n
                if (
                    shared_scratch is not None
                    and f"{scratch_prefix}_inter_sf" in shared_scratch
                    and shared_scratch[f"{scratch_prefix}_inter_sf"].numel() >= sf_bytes
                ):
                    gemm1_out_scale = shared_scratch[f"{scratch_prefix}_inter_sf"][:sf_bytes].view(
                        32, 4, scale_rest_m, 4, scale_rest_n, 1
                    )
                else:
                    gemm1_out_scale = torch.empty(
                        (32, 4, scale_rest_m, 4, scale_rest_n, 1), dtype=torch.uint8, device=self.device
                    )
                inter_fp4 = inter_sf_flat = inter_pts = None

        setattr(self, f"_{tier_name}_sort_bufs", sort_bufs)
        setattr(self, f"_{tier_name}_gemm1_out", gemm1_out)
        setattr(self, f"_{tier_name}_gemm1_out_scale", gemm1_out_scale)
        setattr(self, f"_{tier_name}_inter_fp4", inter_fp4)
        setattr(self, f"_{tier_name}_inter_sf_flat", inter_sf_flat)
        setattr(self, f"_{tier_name}_inter_pts", inter_pts)

    def supports_fused_bf16_router(self, router_weight: torch.Tensor | None = None) -> bool:
        if not self._fused_router_supported or self.router_part_buf is None:
            return False
        if router_weight is None:
            return True
        return (
            router_weight.dtype == torch.bfloat16
            and router_weight.shape == (self.num_experts, self.hidden_size)
            and router_weight.is_contiguous()
        )

    def prefetch_pre_attn(
        self,
        router_logits: torch.Tensor,
        correction_bias: torch.Tensor,
        layer: CuteDslLayerWeights,
        *,
        positions: torch.Tensor | None = None,
        max_prefetch: int = 2,
    ) -> None:
        if self.queue_header is None or max_prefetch <= 0 or layer.is_full_hbm or layer.host_tier is None:
            return
        layer_host_e = int(layer.num_host_experts)
        if layer_host_e <= 0 or layer_host_e > self.num_host_experts:
            raise ValueError(
                f"layer.num_host_experts ({layer_host_e}) exceeds runner num_host_experts ({self.num_host_experts})"
            )
        self.ext.launch_pre_attn_urgent_prefetch(
            router_logits,
            correction_bias,
            layer.host_tier.live_slot_map,
            self.queue_header,
            layer.effective_mover_layer_idx,
            layer_host_e,
            self.top_k,
            int(max_prefetch),
            positions,
        )

    def prefetch_prefill_selective(
        self,
        router_logits: torch.Tensor,
        correction_bias: torch.Tensor,
        layer: CuteDslLayerWeights,
        prefill_stager: CuteDslPrefillStager,
        *,
        stage_buf_idx: int = 0,
        positions: torch.Tensor | None = None,
        row_stride: int = 1,
    ) -> None:
        if (
            self.queue_header is None
            or not prefill_stager.supports_layer(layer)
            or layer.host_tier is None
        ):
            return
        layer_host_e = int(layer.num_host_experts)
        if layer_host_e <= 0 or layer_host_e > self.num_host_experts:
            raise ValueError(
                f"layer.num_host_experts ({layer_host_e}) exceeds runner num_host_experts ({self.num_host_experts})"
            )
        s_buf = stage_buf_idx % prefill_stager.num_buffers
        max_pred = min(self.max_active_cold, prefill_stager.max_staged_rows)
        self.ext.launch_prefill_predict_cold_set(
            router_logits,
            correction_bias,
            layer.host_tier.live_slot_map,
            self.pred_count,
            self.pred_src_experts,
            self.pred_slot_map,
            layer_host_e,
            self.top_k,
            max_pred,
            positions,
            int(row_stride),
            self.pred_scratch,
        )
        prefill_stager.start_selective(
            self.queue_header,
            layer.effective_mover_layer_idx,
            self.pred_src_experts,
            self.pred_count,
            csf_row_bytes=layer.csf_row_bytes,
            buf_idx=s_buf,
            req_seq_out=prefill_stager.pred_req_seq[s_buf],
        )

    def _quantize_input(self, x_bf16: torch.Tensor, gscale_inv: torch.Tensor | None):
        if self.is_nvfp4_static:
            assert gscale_inv is not None and self._fp4_static_quant is not None
            x_sf_2d = self.x_sf_flat.view(self.num_tokens, self.hidden_size // 16)
            self._fp4_static_quant(
                x_bf16,
                gscale_inv,
                self.x_q_u8,
                x_sf_2d,
                16,
                False,
                False,
                False,
                False,
                True,
                0,
            )
            return self.x_q_u8, x_sf_2d, None
        if self.is_nvfp4_4o6:
            from flashinfer.quantization.kernels.nvfp4_quantize import SF_LAYOUT_LINEAR

            assert gscale_inv is not None
            x_sf = _quantize_nvfp4_per_token_into(
                x_bf16,
                gscale_inv,
                self.x_q_u8,
                self.x_sf_flat,
                self.x_pts,
                sf_layout=SF_LAYOUT_LINEAR,
                enable_pdl=True,
            )
            return self.x_q_u8, x_sf, self.x_pts
        x_fp8, x_sf = _quantize_mxfp8_linear_into(
            x_bf16,
            self.x_q_u8,
            self.x_sf_flat,
            enable_pdl=True,
        )
        return x_fp8, x_sf, None

    def _run_fused_csf_tier(
        self,
        *,
        tier_name: str,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        x_pts: torch.Tensor | None,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        csf_hbm: torch.Tensor,
        csf_row_stride: int,
        csf_layout: CsfTmaV2RowLayout,
        w1_alpha: torch.Tensor,
        w2_alpha: torch.Tensor,
        gscale_inv: torch.Tensor | None,
        num_local_experts: int,
        tactic: tuple,
        out: torch.Tensor,
        sm_count: int | None,
        w1_norm_const: torch.Tensor | None = None,
        w1_host: torch.Tensor | None = None,
        w2_host: torch.Tensor | None = None,
        csf_host: torch.Tensor | None = None,
        active_slot_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
        from flashinfer.fused_moe.cute_dsl.moe_utils import moe_output_memset_inplace, moe_sort
        from flashinfer.quantization.kernels.nvfp4_quantize import SF_LAYOUT_128x4
        from flashinfer.tllm_enums import ActivationType

        tile, g1_cfg, g2_cfg, k_steps_pair, _ = tactic
        sort_bufs = getattr(self, f"_{tier_name}_sort_bufs")
        gemm1_out = getattr(self, f"_{tier_name}_gemm1_out")
        gemm1_out_scale = getattr(self, f"_{tier_name}_gemm1_out_scale")

        (
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            _,
            permuted_idx_to_expanded_idx,
            total_num_padded_tokens,
            num_non_exiting_tiles,
        ) = moe_sort(
            topk_ids,
            topk_weights,
            num_experts=self.num_experts,
            top_k=self.top_k,
            local_expert_offset=0,
            num_local_experts=num_local_experts,
            tile_tokens_dim=tile,
            enable_pdl=True,
            **sort_bufs,
        )

        g1_out, g1_sf = launch_fused_csf_gather_gemm(
            a=x_q,
            b=w1,
            b_host=w1_host,
            a_scale=x_sf,
            csf_hbm=csf_hbm,
            csf_host=csf_host,
            csf_row_stride=csf_row_stride,
            csf_layout=csf_layout,
            active_slot_map=active_slot_map,
            alpha=w1_alpha,
            norm_const=w1_norm_const if self.is_nvfp4_static else None,
            per_expert_norm_const=self.is_nvfp4_static,
            tile_idx_to_expert_idx=tile_idx_to_expert_idx,
            tile_idx_to_mn_limit=tile_idx_to_mn_limit,
            token_id_mapping=permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=num_non_exiting_tiles,
            out=gemm1_out,
            out_scale=None if self.is_nvfp4_4o6 else gemm1_out_scale,
            a_per_token_scale=x_pts,
            topk=self.top_k,
            a_dtype=self.a_dtype,
            b_dtype=self.b_dtype,
            sf_dtype=self.sf_dtype,
            sf_vec_size=self.sf_vec_size,
            mma_tiler_mn=g1_cfg[0],
            cluster_shape_mn=g1_cfg[1],
            sm_count=sm_count,
            enable_pdl=True,
            activation_type=ActivationType.Swiglu.value,
            situ_beta=self.situ_beta,
            situ_linear_beta=self.situ_linear_beta,
            k_steps=k_steps_pair[0],
        )

        if self.is_nvfp4_4o6:
            assert gscale_inv is not None
            inter_fp4 = getattr(self, f"_{tier_name}_inter_fp4")
            inter_sf_flat = getattr(self, f"_{tier_name}_inter_sf_flat")
            inter_pts = getattr(self, f"_{tier_name}_inter_pts")
            inter_sf_2d = _quantize_nvfp4_per_token_into(
                g1_out,
                gscale_inv,
                inter_fp4,
                inter_sf_flat,
                inter_pts,
                sf_layout=SF_LAYOUT_128x4,
                enable_pdl=True,
                valid_rows=total_num_padded_tokens,
                row_limits=tile_idx_to_mn_limit,
                rows_per_group=tile,
                sf_rows_per_group=((tile + 127) // 128) * 128,
            )
            inter_sf_mma = convert_sf_to_mma_layout(
                inter_sf_2d,
                m=inter_sf_2d.shape[0],
                k=self.intermediate_size,
                num_groups=1,
                sf_vec_size=16,
            )
            fc2_in, fc2_sf, fc2_pts = inter_fp4, inter_sf_mma, inter_pts
        else:
            fc2_in, fc2_sf, fc2_pts = g1_out, g1_sf, None

        moe_output_memset_inplace(out)
        launch_fused_csf_finalize_gemm(
            a=fc2_in,
            b=w2,
            b_host=w2_host,
            a_scale=fc2_sf,
            csf_hbm=csf_hbm,
            csf_host=csf_host,
            csf_row_stride=csf_row_stride,
            csf_layout=csf_layout,
            active_slot_map=active_slot_map,
            alpha=w2_alpha,
            tile_idx_to_expert_idx=tile_idx_to_expert_idx,
            num_non_exiting_tiles=num_non_exiting_tiles,
            tile_idx_to_mn_limit=tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
            token_final_scales=topk_weights,
            out=out,
            a_per_token_scale=fc2_pts,
            a_dtype=self.a_dtype,
            b_dtype=self.b_dtype,
            sf_dtype=self.sf_dtype,
            sf_vec_size=self.sf_vec_size,
            mma_tiler_mn=g2_cfg[0],
            cluster_shape_mn=g2_cfg[1],
            sm_count=sm_count,
            enable_pdl=True,
            k_steps=k_steps_pair[1],
        )
        return out

    def forward_layer(
        self,
        x_bf16: torch.Tensor,
        router_logits: torch.Tensor | None,
        correction_bias: torch.Tensor,
        layer: CuteDslLayerWeights,
        shared_fn,
        out: torch.Tensor,
        *,
        use_dekker: bool = True,
        prefill_stager: CuteDslPrefillStager | None = None,
        stage_buf_idx: int = 0,
        wait_stage: bool = True,
        selective_stage: bool = False,
        pre_attn_predicted: bool = False,
        positions: torch.Tensor | None = None,
        router_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute one SM103 TMA-native inline-CSF CuteDSL MoE layer."""
        if layer.quant_format != self.quant_format:
            raise ValueError(
                f"layer quant_format={layer.quant_format!r} does not match runner {self.quant_format!r}"
            )
        for name, tensor in (("x_bf16", x_bf16), ("out", out)):
            if (
                tensor.device != self.device
                or tensor.dtype != torch.bfloat16
                or tensor.shape != (self.num_tokens, self.hidden_size)
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"{name} must be contiguous BF16 [M, hidden_size] on prepared device")
            if tensor.data_ptr() % 16 or (tensor.stride(0) * tensor.element_size()) % 16:
                raise ValueError(f"{name} requires 16-byte-aligned storage and row stride")

        main_stream = torch.cuda.current_stream(self.device)
        tier = layer.host_tier

        def _launch_shared_async() -> torch.Tensor | None:
            if shared_fn is None:
                return None
            self.shared_stream.wait_event(self._ev_in)
            with torch.cuda.stream(self.shared_stream):
                shared_out = shared_fn(x_bf16)
                if shared_out is None:
                    shared_out = self.shared_out
                self._ev_shared.record(self.shared_stream)
            return shared_out

        # Path 1: 100% HBM-resident full-E layers (single-tier inline-CSF, zero Dekker overhead).
        if layer.is_full_hbm:
            slot_map = (
                layer.tier_slot_map
                if layer.tier_slot_map is not None
                else self._full_hbm_identity_slot_map
            )
            self._ev_in.record(main_stream)
            shared_out = _launch_shared_async()
            self.cold_stream.wait_event(self._ev_in)
            with torch.cuda.stream(self.cold_stream):
                x_q, x_sf, x_pts = self._quantize_input(x_bf16, layer.gscale_inv)
                self._ev_quant.record(self.cold_stream)
            self._launch_router_split(
                x_bf16=x_bf16,
                router_logits=router_logits,
                router_weight=router_weight,
                correction_bias=correction_bias,
                slot_map=slot_map,
                layer_epoch=None,
                queue_header=None,
                mover_lidx=layer.layer_idx,
                hbm_slots=layer.hbm_slots,
                positions=positions,
                staged_mask=None,
                use_selective=False,
                active_slot_map_out=None,
            )
            main_stream.wait_event(self._ev_quant)
            self._run_fused_csf_tier(
                tier_name="hbm",
                x_q=x_q,
                x_sf=x_sf,
                x_pts=x_pts,
                topk_ids=self.hbm_ids,
                topk_weights=self.hbm_weights,
                w1=layer.w13_hbm,
                w2=layer.w2_hbm,
                csf_hbm=layer.csf_hbm,
                csf_row_stride=layer.csf_row_bytes,
                csf_layout=layer.csf_layout,
                w1_alpha=layer.w13_alpha_all,
                w1_norm_const=layer.w13_norm_const_all,
                w2_alpha=layer.w2_alpha_all,
                gscale_inv=layer.gscale_inv,
                num_local_experts=layer.hbm_slots,
                tactic=self.hbm_tactic,
                out=out,
                sm_count=self.compute_sms,
            )
            if shared_out is not None:
                main_stream.wait_event(self._ev_shared)
                self.ext.launch_add2_bf16(out, shared_out, out)
            return out

        if tier is None or self.full_hbm_only:
            raise ValueError(
                "dynamic forward_layer requires a non-full-HBM layer with host_tier and a runner prepared with full_hbm_only=False"
            )
        mover_lidx = layer.effective_mover_layer_idx
        can_stage = (
            prefill_stager is not None
            and self.queue_header is not None
            and not layer.is_global_pool
            and prefill_stager.supports_layer(layer)
        )
        use_staged = bool(can_stage)

        # Path 2a: Unified single-stream dual-tier inline-CSF GEMMs (M == 1 decode OR global-pool layers).
        # Routes each expert tile via active_slot_map[e] -> global HBM slot [0, GLOBAL_SLOTS) or Grace C2C
        # while keeping sort/alpha workspaces compact at num_local_experts == num_experts.
        if not use_staged and (self.num_tokens == 1 or layer.is_global_pool):
            self._ev_in.record(main_stream)
            shared_out = _launch_shared_async()
            self.cold_stream.wait_event(self._ev_in)
            with torch.cuda.stream(self.cold_stream):
                x_q, x_sf, x_pts = self._quantize_input(x_bf16, layer.gscale_inv)
                self._ev_quant.record(self.cold_stream)
            self._launch_router_split(
                x_bf16=x_bf16,
                router_logits=router_logits,
                router_weight=router_weight,
                correction_bias=correction_bias,
                slot_map=tier.live_slot_map,
                layer_epoch=tier.layer_epoch if use_dekker else None,
                queue_header=self.queue_header,
                mover_lidx=mover_lidx,
                hbm_slots=layer.hbm_slots,
                positions=positions,
                staged_mask=None,
                use_selective=False,
                active_slot_map_out=self.active_slot_map,
                num_host_experts=layer.num_host_experts,
                cold_skip_sentinel=layer.num_host_experts,
            )
            main_stream.wait_event(self._ev_quant)
            self._run_fused_csf_tier(
                tier_name="unified",
                x_q=x_q,
                x_sf=x_sf,
                x_pts=x_pts,
                topk_ids=self.hbm_ids,
                topk_weights=self.hbm_weights,
                w1=layer.w13_hbm,
                w1_host=tier.w13_device,
                w2=layer.w2_hbm,
                w2_host=tier.w2_device,
                csf_hbm=layer.csf_hbm,
                csf_host=tier.csf_device,
                csf_row_stride=layer.csf_row_bytes,
                csf_layout=layer.csf_layout,
                active_slot_map=self.active_slot_map,
                w1_alpha=layer.w13_alpha_all,
                w1_norm_const=layer.w13_norm_const_all,
                w2_alpha=layer.w2_alpha_all,
                gscale_inv=layer.gscale_inv,
                num_local_experts=self.num_experts,
                tactic=self.unified_tactic,
                out=out,
                sm_count=self.compute_sms,
            )
            if use_dekker:
                self.ext.launch_layer_exit(tier.layer_epoch)
            if shared_out is not None:
                main_stream.wait_event(self._ev_shared)
                self.ext.launch_add2_bf16(out, shared_out, out)
            return out

        # Path 2b: Multi-token non-staged dynamic layer (M >= 2 decode/verify & MXFP8 prefill).
        # Overlap HBM inline-CSF on main_stream (compute_sms) with direct Grace-C2C inline-CSF
        # on cold_stream (cold_sm_count, default 48 SMs) so HBM FC2 never blocks behind cold FC1.
        if not use_staged:
            layer_host_e = int(layer.num_host_experts)
            if layer_host_e <= 0 or layer_host_e > self.num_host_experts:
                raise ValueError(
                    f"layer.num_host_experts ({layer_host_e}) exceeds runner num_host_experts ({self.num_host_experts})"
                )
            self._ev_in.record(main_stream)
            shared_out = _launch_shared_async()
            self.cold_stream.wait_event(self._ev_in)
            with torch.cuda.stream(self.cold_stream):
                x_q, x_sf, x_pts = self._quantize_input(x_bf16, layer.gscale_inv)
                self._ev_quant.record(self.cold_stream)
            self._launch_router_split(
                x_bf16=x_bf16,
                router_logits=router_logits,
                router_weight=router_weight,
                correction_bias=correction_bias,
                slot_map=tier.live_slot_map,
                layer_epoch=tier.layer_epoch if use_dekker else None,
                queue_header=self.queue_header,
                mover_lidx=mover_lidx,
                hbm_slots=layer.hbm_slots,
                positions=positions,
                staged_mask=None,
                use_selective=False,
                active_slot_map_out=None,
                num_host_experts=layer_host_e,
                cold_skip_sentinel=layer_host_e,
            )
            if self.is_nvfp4:
                self.ext.launch_scatter_active_alphas(
                    self.hbm_active_count,
                    self.hbm_src_experts,
                    self.hbm_dst_slots,
                    layer.w13_alpha_all,
                    layer.w2_alpha_all,
                    self.hbm_alpha1,
                    self.hbm_alpha2,
                    self.num_experts,
                    layer.hbm_slots,
                    self.max_active_hbm,
                    layer.w13_norm_const_all if self.is_nvfp4_static else None,
                    self.hbm_norm_const if self.is_nvfp4_static else None,
                )
                hbm_w1_alpha = self.hbm_alpha1
                hbm_w1_nc = self.hbm_norm_const if self.is_nvfp4_static else None
                hbm_w2_alpha = self.hbm_alpha2
            else:
                hbm_w1_alpha = layer.w13_alpha_all[: layer.hbm_slots]
                hbm_w1_nc = None
                hbm_w2_alpha = layer.w2_alpha_all[: layer.hbm_slots]

            self._ev_route.record(main_stream)
            self.cold_stream.wait_event(self._ev_route)
            main_stream.wait_event(self._ev_quant)

            with torch.cuda.stream(self.cold_stream):
                self._run_fused_csf_tier(
                    tier_name="cold",
                    x_q=x_q,
                    x_sf=x_sf,
                    x_pts=x_pts,
                    topk_ids=self.cold_ids,
                    topk_weights=self.cold_weights,
                    w1=tier.w13_device,
                    w2=tier.w2_device,
                    csf_hbm=tier.csf_device,
                    csf_row_stride=layer.csf_row_bytes,
                    csf_layout=layer.csf_layout,
                    w1_alpha=layer.w13_alpha_all[:layer_host_e],
                    w1_norm_const=layer.w13_norm_const_all[:layer_host_e] if self.is_nvfp4_static else None,
                    w2_alpha=layer.w2_alpha_all[:layer_host_e],
                    gscale_inv=layer.gscale_inv,
                    num_local_experts=layer_host_e,
                    tactic=self.cold_tactic,
                    out=self.cold_out,
                    sm_count=self.cold_sm_count,
                )
                self._ev_cold.record(self.cold_stream)

            self._run_fused_csf_tier(
                tier_name="hbm",
                x_q=x_q,
                x_sf=x_sf,
                x_pts=x_pts,
                topk_ids=self.hbm_ids,
                topk_weights=self.hbm_weights,
                w1=layer.w13_hbm,
                w2=layer.w2_hbm,
                csf_hbm=layer.csf_hbm,
                csf_row_stride=layer.csf_row_bytes,
                csf_layout=layer.csf_layout,
                w1_alpha=hbm_w1_alpha,
                w1_norm_const=hbm_w1_nc,
                w2_alpha=hbm_w2_alpha,
                gscale_inv=layer.gscale_inv,
                num_local_experts=layer.hbm_slots,
                tactic=self.hbm_tactic,
                out=out,
                sm_count=self.compute_sms,
            )

            # Release Dekker epoch-RCU immediately after HBM MoE retires (cold_stream reads
            # Grace HOST_NUMA only, never hot HBM slots), avoiding mover RCU spin-waits.
            if use_dekker:
                self.ext.launch_layer_exit(tier.layer_epoch)
            main_stream.wait_event(self._ev_cold)
            self.ext.launch_accum_cold_bf16(out, self.cold_out, self.cold_active_count)
            if shared_out is not None:
                main_stream.wait_event(self._ev_shared)
                self.ext.launch_add2_bf16(out, shared_out, out)
            return out

        # Path 3: Dynamic NVFP4 prefill with 3-plane selective/ping-pong HBM TMA staging.
        assert prefill_stager is not None
        use_selective = bool(selective_stage)
        use_pingpong_staged = not use_selective
        layer_host_e = int(layer.num_host_experts)
        if layer_host_e <= 0 or layer_host_e > self.num_host_experts:
            raise ValueError(
                f"layer.num_host_experts ({layer_host_e}) exceeds runner num_host_experts ({self.num_host_experts})"
            )
        if prefill_stager.max_staged_rows < self.cold_local_experts:
            raise ValueError(
                f"prefill_stager.max_staged_rows ({prefill_stager.max_staged_rows}) < "
                f"cold_local_experts ({self.cold_local_experts})"
            )
        s_buf = stage_buf_idx % prefill_stager.num_buffers
        if use_pingpong_staged and wait_stage:
            prefill_stager.wait(self.queue_header, buf_idx=s_buf)

        self._ev_in.record(main_stream)
        shared_out = _launch_shared_async()
        self.cold_stream.wait_event(self._ev_in)
        with torch.cuda.stream(self.cold_stream):
            x_q, x_sf, x_pts = self._quantize_input(x_bf16, layer.gscale_inv)
            self._ev_quant.record(self.cold_stream)

        self._launch_router_split(
            x_bf16=x_bf16,
            router_logits=router_logits,
            router_weight=router_weight,
            correction_bias=correction_bias,
            slot_map=tier.live_slot_map,
            layer_epoch=tier.layer_epoch if use_dekker else None,
            queue_header=None if use_pingpong_staged else self.queue_header,
            mover_lidx=mover_lidx,
            hbm_slots=layer.hbm_slots,
            positions=positions,
            staged_mask=None,
            use_selective=use_selective,
            active_slot_map_out=None,
            num_host_experts=layer_host_e,
            cold_skip_sentinel=layer_host_e,
        )

        if self.is_nvfp4:
            self.ext.launch_scatter_active_alphas(
                self.hbm_active_count,
                self.hbm_src_experts,
                self.hbm_dst_slots,
                layer.w13_alpha_all,
                layer.w2_alpha_all,
                self.hbm_alpha1,
                self.hbm_alpha2,
                self.num_experts,
                layer.hbm_slots,
                self.max_active_hbm,
                layer.w13_norm_const_all if self.is_nvfp4_static else None,
                self.hbm_norm_const if self.is_nvfp4_static else None,
            )
            hbm_w1_alpha = self.hbm_alpha1
            hbm_w1_nc = self.hbm_norm_const if self.is_nvfp4_static else None
            hbm_w2_alpha = self.hbm_alpha2
        else:
            hbm_w1_alpha = layer.w13_alpha_all[: layer.hbm_slots]
            hbm_w1_nc = None
            hbm_w2_alpha = layer.w2_alpha_all[: layer.hbm_slots]

        cold_slot_map = self.active_slot_map[:layer_host_e]
        if use_selective:
            if pre_attn_predicted:
                self.ext.launch_prefill_delta_cold_prepare(
                    self.pred_count,
                    self.pred_slot_map,
                    self.cold_active_count,
                    self.cold_src_experts,
                    self.cold_dst_slots,
                    self.delta_count,
                    self.delta_src_experts,
                    self.cold_ids,
                    self.cold_weights,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    layer_host_e,
                    self.cold_local_experts,
                    self.max_active_cold,
                    self.delta_dst_offset,
                    cold_slot_map,
                )
                prefill_stager.start_selective(
                    self.queue_header,
                    mover_lidx,
                    self.delta_src_experts,
                    self.delta_count,
                    csf_row_bytes=layer.csf_row_bytes,
                    buf_idx=s_buf,
                    dst_offset=self.delta_dst_offset,
                    req_seq_out=prefill_stager.req_seq[s_buf],
                )
            else:
                prefill_stager.start_selective(
                    self.queue_header,
                    mover_lidx,
                    self.cold_src_experts,
                    self.cold_active_count,
                    csf_row_bytes=layer.csf_row_bytes,
                    buf_idx=s_buf,
                )
                self.ext.launch_selective_cold_prepare(
                    self.cold_active_count,
                    self.cold_src_experts,
                    self.cold_dst_slots,
                    self.cold_ids,
                    self.cold_weights,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    layer_host_e,
                    self.cold_local_experts,
                    self.max_active_cold,
                    cold_slot_map,
                )
        else:
            # Map staged experts into HBM staging rows and preserve unstaged cold routes
            # (below min_cold, capacity overflow, or stopped worker) via mapped host fallback.
            _staged_mask_to_slot_map_kernel[(1,)](
                prefill_stager.staged_mask[s_buf],
                cold_slot_map,
                NUM_HOST_EXPERTS=layer_host_e,
                MAX_STAGED_ROWS=prefill_stager.max_staged_rows,
                BLOCK_E=triton.next_power_of_2(layer_host_e),
                num_warps=4,
            )

        self._ev_route.record(main_stream)
        self.cold_stream.wait_event(self._ev_route)
        main_stream.wait_event(self._ev_quant)

        cold_w1 = prefill_stager.w13[s_buf]
        cold_w2 = prefill_stager.w2[s_buf]
        cold_csf = prefill_stager.csf[s_buf]
        cold_w1_alpha = layer.w13_alpha_all[:layer_host_e]
        cold_w1_nc = layer.w13_norm_const_all[:layer_host_e] if self.is_nvfp4_static else None
        cold_w2_alpha = layer.w2_alpha_all[:layer_host_e]

        with torch.cuda.stream(self.cold_stream):
            if use_selective:
                # Always record device-conditioned fallback copy (guards on *req_seq_ptr == 0)
                # so captured CUDA graphs remain mathematically valid if the mover stops or restarts.
                if pre_attn_predicted:
                    prefill_stager.wait(self.queue_header, buf_idx=s_buf, req_seq=prefill_stager.pred_req_seq[s_buf])
                    self.ext.launch_selective_cold_fallback_copy(
                        prefill_stager.pred_req_seq[s_buf],
                        self.pred_count,
                        self.pred_src_experts,
                        tier.w13_device,
                        tier.w2_device,
                        tier.csf_device,
                        cold_w1,
                        cold_w2,
                        cold_csf,
                        layer.csf_row_bytes,
                        layer_host_e,
                        self.max_active_cold,
                        None,
                        prefill_stager.max_staged_rows,
                    )
                    prefill_stager.wait(self.queue_header, buf_idx=s_buf, req_seq=prefill_stager.req_seq[s_buf])
                    self.ext.launch_selective_cold_fallback_copy(
                        prefill_stager.req_seq[s_buf],
                        self.delta_count,
                        self.delta_src_experts,
                        tier.w13_device,
                        tier.w2_device,
                        tier.csf_device,
                        cold_w1,
                        cold_w2,
                        cold_csf,
                        layer.csf_row_bytes,
                        layer_host_e,
                        self.max_active_cold,
                        self.delta_dst_offset,
                        prefill_stager.max_staged_rows,
                    )
                else:
                    prefill_stager.wait(self.queue_header, buf_idx=s_buf)
                    self.ext.launch_selective_cold_fallback_copy(
                        prefill_stager.req_seq[s_buf],
                        self.cold_active_count,
                        self.cold_src_experts,
                        tier.w13_device,
                        tier.w2_device,
                        tier.csf_device,
                        cold_w1,
                        cold_w2,
                        cold_csf,
                        layer.csf_row_bytes,
                        layer_host_e,
                        self.max_active_cold,
                        None,
                        prefill_stager.max_staged_rows,
                    )
            self._run_fused_csf_tier(
                tier_name="cold",
                x_q=x_q,
                x_sf=x_sf,
                x_pts=x_pts,
                topk_ids=self.cold_ids,
                topk_weights=self.cold_weights,
                w1=cold_w1,
                w1_host=tier.w13_device,
                w2=cold_w2,
                w2_host=tier.w2_device,
                csf_hbm=cold_csf,
                csf_host=tier.csf_device,
                csf_row_stride=layer.csf_row_bytes,
                csf_layout=layer.csf_layout,
                active_slot_map=cold_slot_map,
                w1_alpha=cold_w1_alpha,
                w1_norm_const=cold_w1_nc,
                w2_alpha=cold_w2_alpha,
                gscale_inv=layer.gscale_inv,
                num_local_experts=layer_host_e,
                tactic=self.cold_tactic,
                out=self.cold_out,
                sm_count=self.compute_sms,
            )
            self._ev_cold.record(self.cold_stream)

        self._run_fused_csf_tier(
            tier_name="hbm",
            x_q=x_q,
            x_sf=x_sf,
            x_pts=x_pts,
            topk_ids=self.hbm_ids,
            topk_weights=self.hbm_weights,
            w1=layer.w13_hbm,
            w2=layer.w2_hbm,
            csf_hbm=layer.csf_hbm,
            csf_row_stride=layer.csf_row_bytes,
            csf_layout=layer.csf_layout,
            w1_alpha=hbm_w1_alpha,
            w1_norm_const=hbm_w1_nc,
            w2_alpha=hbm_w2_alpha,
            gscale_inv=layer.gscale_inv,
            num_local_experts=layer.hbm_slots,
            tactic=self.hbm_tactic,
            out=out,
            sm_count=self.compute_sms,
        )

        # Release Dekker epoch-RCU immediately after HBM MoE retires (cold_stream reads
        # StageBuffer only, never hot HBM slots), avoiding mover RCU spin-waits.
        if use_dekker:
            self.ext.launch_layer_exit(tier.layer_epoch)
        main_stream.wait_event(self._ev_cold)
        self.ext.launch_accum_cold_bf16(out, self.cold_out, self.cold_active_count)
        if shared_out is not None:
            main_stream.wait_event(self._ev_shared)
            self.ext.launch_add2_bf16(out, shared_out, out)
        return out

    def forward_layer_streaming_3way(
        self,
        x_bf16: torch.Tensor,
        router_logits: torch.Tensor | None,
        correction_bias: torch.Tensor,
        layer: CuteDslLayerWeights,
        shared_fn,
        out: torch.Tensor,
        *,
        prefill_stager: CuteDslPrefillStager,
        slot: int,
        buf0: int,
        cold_out: torch.Tensor,
        next_layer: CuteDslLayerWeights | None = None,
        use_dekker: bool = True,
        positions: torch.Tensor | None = None,
        router_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute one dynamic global-pool MoE layer using 3-way balanced 2-buffer FIFO TMA staging.

        Assumes the caller already built balanced slices into ``slot`` and enqueued Slice 0 into
        ``buf0`` (and Slice 1 into ``buf1 = buf0 ^ 1`` before MLA) so 8-SM Grace-C2C TMA runs
        concurrently with MLA and HBM/staged-slice GEMMs with zero idle C2C gaps. Dekker RCU is
        released immediately after the HBM tier completes—never held across ``stager.wait``—and
        any expert absent from the three slices automatically falls through to the unified HBM/C2C
        tier so all ``num_experts`` remain mathematically partitioned even across concurrent swaps.
        """
        assert layer.host_tier is not None and not layer.is_full_hbm
        assert self.queue_header is not None and prefill_stager.num_buffers == 2
        if not prefill_stager.supports_layer(layer):
            raise ValueError(
                f"layer {layer.layer_idx} is incompatible with prefill_stager "
                f"(num_host_experts={layer.num_host_experts}, stager={prefill_stager.num_host_experts})"
            )
        if cold_out.shape != out.shape or cold_out.dtype != torch.bfloat16 or not cold_out.is_contiguous():
            raise ValueError(f"cold_out must be contiguous BF16 {tuple(out.shape)}, got {cold_out.dtype}{tuple(cold_out.shape)}")

        cap = int(prefill_stager.max_staged_rows)
        if (
            cap > self.cold_local_experts
            or cap > int(self.cold_alpha1.numel())
            or cap > int(self.cold_alpha2.numel())
            or (self.is_nvfp4_static and cap > int(self.cold_alpha1_dup.numel()))
            or cap > self.hbm_slots
        ):
            raise ValueError(
                f"prefill_stager.max_staged_rows ({cap}) exceeds prepared cold scale/HBM workspace "
                f"(cold_local_experts={self.cold_local_experts}, cold_alpha={int(self.cold_alpha1.numel())}, "
                f"hbm_slots={self.hbm_slots})"
            )

        main_stream = torch.cuda.current_stream(self.device)
        tier = layer.host_tier
        mover_lidx = layer.effective_mover_layer_idx
        s = int(slot) & 1
        b0 = int(buf0) & 1
        b1 = b0 ^ 1
        total_route_elems = self.num_tokens * self.top_k
        route_block = 256
        route_grid = (triton.cdiv(total_route_elems, route_block),)
        alpha_block = triton.next_power_of_2(cap)

        self._ev_in.record(main_stream)
        shared_out = None
        if shared_fn is not None:
            self.shared_stream.wait_event(self._ev_in)
            with torch.cuda.stream(self.shared_stream):
                shared_out = shared_fn(x_bf16)
                if shared_out is None:
                    shared_out = self.shared_out
                self._ev_shared.record(self.shared_stream)

        self.cold_stream.wait_event(self._ev_in)
        with torch.cuda.stream(self.cold_stream):
            x_q, x_sf, x_pts = self._quantize_input(x_bf16, layer.gscale_inv)
            self._ev_quant.record(self.cold_stream)

        # Route tokens + Dekker layer_enter + snapshot live_slot_map -> active_slot_map.
        self._launch_router_split(
            x_bf16=x_bf16,
            router_logits=router_logits,
            router_weight=router_weight,
            correction_bias=correction_bias,
            slot_map=tier.live_slot_map,
            layer_epoch=tier.layer_epoch if use_dekker else None,
            queue_header=self.queue_header,
            mover_lidx=mover_lidx,
            hbm_slots=layer.hbm_slots,
            positions=positions,
            staged_mask=None,
            use_selective=False,
            active_slot_map_out=self.active_slot_map,
            num_host_experts=layer.num_host_experts,
            cold_skip_sentinel=layer.num_host_experts,
        )

        # Partition routes into HBM/fallback (in self.hbm_ids) and staged-slice routes (in self.cold_ids).
        _split_hbm_from_slices_kernel[route_grid](
            self.hbm_ids,
            self.hbm_weights,
            self.cold_ids,
            self.cold_weights,
            prefill_stager.stream_slice_slot_map[s],
            total_route_elems,
            NUM_EXPERTS=self.num_experts,
            NUM_HOST_EXPERTS=layer.num_host_experts,
            MAP_STRIDE=prefill_stager.num_host_experts,
            BLOCK=route_block,
            num_warps=4,
        )
        main_stream.wait_event(self._ev_quant)

        # 1. HBM residents (plus any rare non-sliced fallback expert) via unified tier; release Dekker immediately.
        self._run_fused_csf_tier(
            tier_name="unified",
            x_q=x_q,
            x_sf=x_sf,
            x_pts=x_pts,
            topk_ids=self.hbm_ids,
            topk_weights=self.hbm_weights,
            w1=layer.w13_hbm,
            w1_host=tier.w13_device,
            w2=layer.w2_hbm,
            w2_host=tier.w2_device,
            csf_hbm=layer.csf_hbm,
            csf_host=tier.csf_device,
            csf_row_stride=layer.csf_row_bytes,
            csf_layout=layer.csf_layout,
            active_slot_map=self.active_slot_map,
            w1_alpha=layer.w13_alpha_all,
            w1_norm_const=layer.w13_norm_const_all,
            w2_alpha=layer.w2_alpha_all,
            gscale_inv=layer.gscale_inv,
            num_local_experts=self.num_experts,
            tactic=self.unified_tactic,
            out=out,
            sm_count=self.compute_sms,
        )
        if use_dekker:
            self.ext.launch_layer_exit(tier.layer_epoch)

        slice_a1 = self.cold_alpha1[:cap]
        slice_nc = self.cold_alpha1_dup[:cap] if self.is_nvfp4_static else None
        slice_a2 = self.cold_alpha2[:cap]
        nc_src = layer.w13_norm_const_all if self.is_nvfp4_static else layer.w13_alpha_all

        def _run_staged_slice(slice_idx: int, buf: int) -> None:
            prefill_stager.wait_balanced_slice(self.queue_header, slot=s, slice_idx=slice_idx, buf_idx=buf)
            cnt_slice = prefill_stager.stream_slice_counts[s][slice_idx : slice_idx + 1]
            exp_slice = prefill_stager.stream_slice_experts[s][slice_idx]
            # Always record device-conditioned fallback copy (guards on *req_seq_ptr == 0)
            # so captured CUDA graphs stay valid if the persistent mover stops or restarts.
            self.ext.launch_selective_cold_fallback_copy(
                prefill_stager.stream_req_seq[s][slice_idx],
                cnt_slice,
                exp_slice,
                tier.w13_device,
                tier.w2_device,
                tier.csf_device,
                prefill_stager.w13[buf][:cap],
                prefill_stager.w2[buf][:cap],
                prefill_stager.csf[buf],
                layer.csf_row_bytes,
                layer.num_host_experts,
                cap,
                None,
                cap,
            )
            _filter_staged_slice_routes_kernel[route_grid](
                self.cold_ids,
                self.cold_weights,
                self.hbm_ids,
                self.hbm_weights,
                prefill_stager.stream_slice_slot_map[s][slice_idx],
                total_route_elems,
                NUM_HOST_EXPERTS=layer.num_host_experts,
                BLOCK=route_block,
                num_warps=4,
            )
            _gather_slice_alphas_kernel[(1,)](
                exp_slice,
                cnt_slice,
                layer.w13_alpha_all,
                nc_src,
                layer.w2_alpha_all,
                slice_a1,
                self.cold_alpha1_dup[:cap],
                slice_a2,
                SLICE_CAP=cap,
                BLOCK=alpha_block,
                HAS_NC=self.is_nvfp4_static,
                num_warps=2,
            )
            self._run_fused_csf_tier(
                tier_name="hbm",
                x_q=x_q,
                x_sf=x_sf,
                x_pts=x_pts,
                topk_ids=self.hbm_ids,
                topk_weights=self.hbm_weights,
                w1=prefill_stager.w13[buf][:cap],
                w2=prefill_stager.w2[buf][:cap],
                csf_hbm=prefill_stager.csf[buf],
                csf_row_stride=layer.csf_row_bytes,
                csf_layout=layer.csf_layout,
                w1_alpha=slice_a1,
                w1_norm_const=slice_nc,
                w2_alpha=slice_a2,
                gscale_inv=layer.gscale_inv,
                num_local_experts=cap,
                tactic=self.hbm_tactic,
                out=cold_out,
                sm_count=self.compute_sms,
            )
            self.ext.launch_accum_cold_bf16(out, cold_out, cnt_slice)

        # 2. Slice 0 (buf b0) -> buf b0 freed -> immediately enqueue Slice 2 into buf b0.
        _run_staged_slice(0, b0)
        prefill_stager.start_balanced_slice(self.queue_header, layer, slot=s, slice_idx=2, buf_idx=b0)

        # 3. Slice 1 (buf b1) -> buf b1 freed -> immediately prepare & enqueue next_layer Slice 0 into buf b1.
        _run_staged_slice(1, b1)
        if next_layer is not None:
            next_slot = s ^ 1
            prefill_stager.prepare_balanced_slices(next_layer, slot=next_slot)
            prefill_stager.start_balanced_slice(
                self.queue_header, next_layer, slot=next_slot, slice_idx=0, buf_idx=b1
            )

        # 4. Slice 2 (buf b0) -> buf b0 freed for next_layer Slice 1 before next_layer MLA.
        _run_staged_slice(2, b0)

        if shared_out is not None:
            main_stream.wait_event(self._ev_shared)
            self.ext.launch_add2_bf16(out, shared_out, out)
        return out

    def _launch_router_split(
        self,
        *,
        x_bf16: torch.Tensor,
        router_logits: torch.Tensor | None,
        router_weight: torch.Tensor | None,
        correction_bias: torch.Tensor,
        slot_map: torch.Tensor,
        layer_epoch: torch.Tensor | None,
        queue_header: torch.Tensor | None,
        mover_lidx: int,
        hbm_slots: int,
        positions: torch.Tensor | None,
        staged_mask: torch.Tensor | None,
        use_selective: bool,
        active_slot_map_out: torch.Tensor | None,
        num_host_experts: int | None = None,
        cold_skip_sentinel: int | None = None,
    ) -> None:
        host_e = self.num_host_experts if num_host_experts is None else int(num_host_experts)
        if host_e <= 0 or host_e > self.num_host_experts:
            raise ValueError(
                f"layer.num_host_experts ({host_e}) must be in [1, {self.num_host_experts}]"
            )
        sentinel = -1 if cold_skip_sentinel is None else int(cold_skip_sentinel)
        if router_weight is not None and self.supports_fused_bf16_router(router_weight):
            fused_fn = (
                self.ext.launch_inkling2_bf16_router_split
                if self._fused_router_kind == "e384_h4608_k8"
                else self.ext.launch_bf16_router_256x6144_split
            )
            fused_fn(
                x_bf16,
                router_weight,
                correction_bias,
                slot_map,
                None,
                None,
                None,
                None,
                layer_epoch,
                self.hbm_ids,
                self.hbm_weights,
                self.cold_ids,
                self.cold_weights,
                self.hbm_active_count,
                self.hbm_src_experts,
                self.hbm_dst_slots,
                self.cold_active_count,
                self.cold_src_experts,
                self.cold_dst_slots,
                queue_header,
                self.router_part_buf,
                self.route_scratch,
                mover_lidx,
                hbm_slots,
                self.top_k,
                self.scaling_factor,
                positions,
                host_e,
                staged_mask,
                None,
                None,
                None,
                None,
                self.cold_local_experts,
                use_selective,
                active_slot_map_out,
                sentinel,
            )
            return
        if router_logits is None:
            raise ValueError("router_logits is required when fused BF16 router is not used")
        self.ext.launch_glm_route_split(
            router_logits,
            correction_bias,
            slot_map,
            None,
            None,
            None,
            None,
            layer_epoch,
            self.hbm_ids,
            self.hbm_weights,
            self.cold_ids,
            self.cold_weights,
            self.hbm_active_count,
            self.hbm_src_experts,
            self.hbm_dst_slots,
            self.cold_active_count,
            self.cold_src_experts,
            self.cold_dst_slots,
            queue_header,
            mover_lidx,
            hbm_slots,
            self.top_k,
            self.scaling_factor,
            positions,
            self.route_scratch,
            host_e,
            staged_mask,
            None,
            None,
            None,
            None,
            self.cold_local_experts,
            use_selective,
            active_slot_map_out,
            sentinel,
        )

    @classmethod
    def autotune_tier_tactic(
        cls,
        *,
        num_tokens: int,
        num_experts: int,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        quant_format: str,
        w1: torch.Tensor,
        w2: torch.Tensor,
        csf_hbm: torch.Tensor,
        csf_row_stride: int,
        csf_layout: CsfTmaV2RowLayout,
        w1_alpha: torch.Tensor,
        w2_alpha: torch.Tensor,
        gscale_inv: torch.Tensor | None,
        kernel_cache: Path,
        device: torch.device,
        w1_norm_const: torch.Tensor | None = None,
        w1_host: torch.Tensor | None = None,
        w2_host: torch.Tensor | None = None,
        csf_host: torch.Tensor | None = None,
        active_slot_map: torch.Tensor | None = None,
        sm_count: int | None = None,
        active_experts: int | None = None,
        l2_flush_buf: torch.Tensor | None = None,
        tactic_cache: Path | None = None,
        cache_tag: str = "hbm",
        warmup: int = 3,
        iters: int = 8,
    ) -> tuple[tuple, float]:
        """Autotune the best 5-tuple TMA-native fused-CSF swap-AB tactic for one ``(M, tier, quant_format)``."""
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab_tuner import canonicalize_swap_ab_tactic

        dual_tier = w1_host is not None
        cache_key = (
            f"csf_tma_v2|{cache_tag}|dual={int(dual_tier)}|{quant_format}|M={num_tokens}|E={num_experts}|"
            f"L={num_local_experts}|H={hidden_size}|I={intermediate_size}|K={top_k}|sm={sm_count}|act={active_experts}"
        )
        cache_data: dict[str, Any] = {}
        if tactic_cache is not None and tactic_cache.is_file():
            try:
                cache_data = json.loads(tactic_cache.read_text())
                if cache_key in cache_data:
                    entry = cache_data[cache_key]
                    return canonicalize_swap_ab_tactic(entry["tactic"]), float(entry["us"])
            except Exception:
                cache_data = {}

        candidates = _candidate_swap_ab_tactics(
            num_tokens, num_local_experts, hidden_size, intermediate_size, top_k, quant_format
        )
        if not candidates:
            return default_swap_ab_tactic(num_tokens, quant_format), 0.0

        x_bf16 = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device) * 0.5
        if active_experts is not None and active_experts > 0:
            ids = torch.full((num_tokens, top_k), num_local_experts, dtype=torch.int32, device=device)
            wts = torch.zeros((num_tokens, top_k), dtype=torch.float32, device=device)
            for idx_c in range(min(active_experts, num_tokens * top_k)):
                ids[idx_c % num_tokens, (idx_c // num_tokens) % top_k] = idx_c % num_local_experts
                wts[idx_c % num_tokens, (idx_c // num_tokens) % top_k] = 1.0 / top_k
        elif dual_tier and active_slot_map is not None:
            # Sample realistic high-residency routes matching the HBM-resident set in active_slot_map.
            hot = torch.nonzero(active_slot_map >= 0, as_tuple=False).view(-1)
            pool = hot if hot.numel() >= top_k else torch.arange(num_local_experts, device=device)
            gen = torch.Generator(device="cpu").manual_seed(0)
            n_pool = int(pool.numel())
            lp = -1.1 * torch.arange(1, n_pool + 1, dtype=torch.float64).log()
            u = torch.rand((num_tokens, n_pool), dtype=torch.float64, generator=gen)
            g = -(-u.clamp_min(torch.finfo(torch.float64).tiny).log()).log()
            picked = (lp + g).topk(min(top_k, n_pool), dim=1).indices.to(device=device)
            ids = pool[picked].to(dtype=torch.int32).contiguous()
            wts = torch.full((num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
        else:
            gen = torch.Generator(device="cpu").manual_seed(0)
            lp = -1.1 * torch.arange(1, num_local_experts + 1, dtype=torch.float64).log()
            u = torch.rand((num_tokens, num_local_experts), dtype=torch.float64, generator=gen)
            g = -(-u.clamp_min(torch.finfo(torch.float64).tiny).log()).log()
            ids = (lp + g).topk(min(top_k, num_local_experts), dim=1).indices.to(device=device, dtype=torch.int32)
            wts = torch.full((num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
        out = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)

        best_tactic: tuple | None = None
        best_us = float("inf")
        first_error: Exception | None = None
        for cand in candidates:
            runner = None
            graph = None
            try:
                runner = cls(
                    num_tokens=num_tokens,
                    num_experts=num_experts,
                    hbm_slots=num_local_experts,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    top_k=top_k,
                    scaling_factor=1.0,
                    quant_format=quant_format,
                    kernel_cache=kernel_cache,
                    device=device,
                    hbm_tactic=cand,
                    full_hbm_only=True,
                    compute_sms=sm_count,
                    situ_beta=None if quant_format == "nvfp4_static" else 4.0,
                    situ_linear_beta=None if quant_format == "nvfp4_static" else 25.0,
                )
                x_q, x_sf, x_pts = runner._quantize_input(x_bf16, gscale_inv)
                call_kw = dict(
                    tier_name="hbm",
                    x_q=x_q,
                    x_sf=x_sf,
                    x_pts=x_pts,
                    topk_ids=ids,
                    topk_weights=wts,
                    w1=w1,
                    w1_host=w1_host,
                    w2=w2,
                    w2_host=w2_host,
                    csf_hbm=csf_hbm,
                    csf_host=csf_host,
                    csf_row_stride=csf_row_stride,
                    csf_layout=csf_layout,
                    active_slot_map=active_slot_map,
                    w1_alpha=w1_alpha,
                    w1_norm_const=w1_norm_const,
                    w2_alpha=w2_alpha,
                    gscale_inv=gscale_inv,
                    num_local_experts=num_local_experts,
                    tactic=cand,
                    out=out,
                    sm_count=sm_count,
                )
                for _ in range(2):
                    runner._run_fused_csf_tier(**call_kw)
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    runner._run_fused_csf_tier(**call_kw)
                times = []
                for it in range(warmup + iters):
                    if l2_flush_buf is not None:
                        l2_flush_buf.zero_()
                    ev_s.record()
                    graph.replay()
                    ev_e.record()
                    ev_e.synchronize()
                    if it >= warmup:
                        times.append(ev_s.elapsed_time(ev_e) * 1000.0)
                times.sort()
                med_us = times[len(times) // 2]
                if med_us < best_us:
                    best_us = med_us
                    best_tactic = cand
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                continue
            finally:
                if graph is not None:
                    graph.reset()
                del runner

        if best_tactic is None or not math.isfinite(best_us):
            raise RuntimeError(
                f"autotune_tier_tactic failed for all {len(candidates)} candidates ({cache_key}): {first_error}"
            ) from first_error

        if tactic_cache is not None:
            try:
                tactic_cache.parent.mkdir(parents=True, exist_ok=True)
                cache_data[cache_key] = {"tactic": best_tactic, "us": best_us}
                tactic_cache.write_text(json.dumps(cache_data, indent=2))
            except Exception:
                pass
        return best_tactic, best_us
