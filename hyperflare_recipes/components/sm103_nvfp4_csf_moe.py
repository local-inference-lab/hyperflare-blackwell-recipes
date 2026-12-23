# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 NVFP4-CSF dual-tier Parallax MoE with trtllm-gen and 8-SM persistent expert mover.

All 256 experts' lossless NVFP4-CSF scale planes stay permanently resident in HBM
(in trtllm-gen's pre-permuted F8_128x4 group order). Routed weight payloads (w13, w2)
and per-expert FP32 dequantization scalars live in mapped Grace HOST_NUMA memory
(canonical rows 0..E-1), while a hot HBM pool holds ``hbm_slots`` (active + spare)
slots maintained asynchronously by ``SM103ExpertMoverRuntime`` under Dekker epoch-RCU.

Decode/verify batches overlap three CUDA streams per layer:
  1. Main stream: compact active HBM CSF scale expansion + ``trtllm_fp4_block_scale_moe``
  2. Cold stream: compact active Grace CSF scale expansion + ``trtllm_fp4_block_scale_moe``
     (exits immediately with zero C2C reads when all routed experts are HBM-resident)
  3. Shared stream: BF16 shared expert MLP (``cute-dsl`` GEMMs + SiLU-mul)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import json
import math
from pathlib import Path
from statistics import median
import struct

import numpy as np
from safetensors import safe_open
import torch

from hyperflare_recipes.components.sm103_nvfp4_csf_kernel import prepare as prepare_csf_kernels
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor


@cache
def _trtllm():
    from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module

    return get_trtllm_moe_sm100_module().moe_op


@cache
def _trtllm_extra_moe_args(device: torch.device) -> tuple:
    """Resolve the native MoE argument suffix once per device with a one-token probe."""
    from flashinfer.tllm_enums import ActivationType, RoutingInputMode, RoutingMethodType

    with torch.cuda.device(device):
        tactics = PreparedTrtllmTierRunner.valid_tactics(
            num_tokens=1, num_local_experts=1, hidden_size=256,
            intermediate_size=256, top_k=1,
        )
        if not tactics:
            raise RuntimeError("no valid trtllm-gen FP4 MoE tactic for the one-token ABI probe")
        ids = torch.zeros((1, 1), dtype=torch.int32, device=device)
        weights = torch.zeros((1, 1), dtype=torch.float32, device=device)
        x_fp4 = torch.zeros((1, 128), dtype=torch.uint8, device=device)
        x_sf = torch.zeros((1, 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        w13 = torch.zeros((1, 512, 128), dtype=torch.uint8, device=device)
        s13 = torch.zeros((1, 512, 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        w2 = torch.zeros((1, 256, 128), dtype=torch.uint8, device=device)
        s2 = torch.zeros((1, 256, 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        sc = torch.zeros((1,), dtype=torch.float32, device=device)
        out = torch.zeros((1, 256), dtype=torch.bfloat16, device=device)
        args = (
            int(RoutingInputMode.UnpackedPrecomputed), None, ids, weights, None, x_fp4, x_sf,
            w13, s13, None, None, sc, None, None,
            w2, s2, None, sc, sc, sc,
            None, 2, 1, 0, None, None, 256, 0,
            1, None, int(RoutingMethodType.Renormalize), True, True,
            int(ActivationType.Swiglu), out, list(tactics[0]),
            True, None, [], [], False, None, None,
        )
        try:
            _trtllm().trtllm_fp4_block_scale_moe(*args, None, False, 0)
            return (None, False, 0)
        except TypeError:
            _trtllm().trtllm_fp4_block_scale_moe(*args)
            return ()


@cache
def _fp4_quantizer():
    from flashinfer.jit.fp4_quantization import gen_fp4_quantization_sm103_module

    return gen_fp4_quantization_sm103_module().build_and_load()


@dataclass(frozen=True)
class CsfPlaneStorage:
    """One HBM-resident compact 3-byte-record NVFP4-CSF scale plane in F8_128x4 group order."""

    storage: torch.Tensor
    rows: int
    columns: int
    num_experts: int
    values_byte_offset: int


@weight_container(("device_views",))
class Nvfp4CsfDynamicHostTier:
    """Mapped Grace HOST_NUMA weight+CSF tier + Dekker epoch-RCU tables for SM103ExpertMoverRuntime.

    Uses four 16-byte-aligned planes so SM103ExpertMoverRuntime's 1D-TMA mover swaps
    an expert's weights, scalar pack, and lossless CSF scale row in one atomic pass:
      plane 0: w13     [E_host, 2*I, H//2]      uint8
      plane 1: w2      [E_host, H, I//2]        uint8
      plane 2: scalars [E_host, 4]              float32 (output1_scale, output1_gate_scale, output2_scale, 1.0)
      plane 3: csf     [E_host, csf_row_bytes]  uint8   (optional self-contained per-expert w13+w2 CSF row)
    """

    def __init__(
        self,
        *,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        hbm_slots: int,
        initial_hbm_experts: tuple[int, ...],
        storage,
        name: str,
        num_host_experts: int | None = None,
        csf_row_bytes: int = 0,
        static_kuiper: bool = False,
    ):
        device = torch.device("cuda", storage.device)
        initial_hbm_experts = tuple(initial_hbm_experts)
        host_experts = num_experts if num_host_experts is None else int(num_host_experts)
        if not 1 <= host_experts <= num_experts:
            raise ValueError(f"num_host_experts={host_experts} must be in [1, {num_experts}]")
        if static_kuiper:
            if not 1 <= hbm_slots <= num_experts:
                raise ValueError("static Kuiper tier requires hbm_slots in [1, num_experts]")
        else:
            if not 2 <= hbm_slots <= num_experts:
                raise ValueError("NVFP4 dynamic tier requires hbm_slots in [2, num_experts]")
            if (not initial_hbm_experts or len(initial_hbm_experts) >= hbm_slots
                    or len(set(initial_hbm_experts)) != len(initial_hbm_experts)
                    or any(not 0 <= e < num_experts for e in initial_hbm_experts)):
                raise ValueError("NVFP4 dynamic tier requires unique initial_hbm_experts leaving >= 1 spare slot")
            if any(e not in initial_hbm_experts for e in range(host_experts, num_experts)):
                raise ValueError("all pinned experts [num_host_experts, num_experts) must be in initial_hbm_experts")

        self.experts = num_experts
        self.rows = host_experts
        self.hbm_slots = hbm_slots
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.predictor_binding = None
        self._name = name
        self.static_kuiper = static_kuiper

        specs = (
            ("w13", (host_experts, 2 * intermediate_size, hidden_size // 2), torch.uint8),
            ("w2", (host_experts, hidden_size, intermediate_size // 2), torch.uint8),
            ("scalars", (host_experts, 4), torch.float32),
        )
        self.regions = []
        self.host_views = []
        self.device_views = []
        self.plane_row_bytes = []
        for label, shape, dtype in specs:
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

        # Plane 3: per-expert CSF scale row (attached immediately or via attach_csf_plane).
        self.host_views.append(None)
        self.device_views.append(None)
        self.plane_row_bytes.append(0)
        # Optional pre-expanded F8_128x4 scales in mapped Grace HOST_NUMA (used by M <= 64 GraceCold
        # to eliminate per-layer sm103_expand_nvfp4_csf_rows_kernel launches over C2C).
        self.w13_scale_host: torch.Tensor | None = None
        self.w13_scale_device: torch.Tensor | None = None
        self.w2_scale_host: torch.Tensor | None = None
        self.w2_scale_device: torch.Tensor | None = None
        if csf_row_bytes > 0:
            self.attach_csf_plane(csf_row_bytes, storage)

        if static_kuiper:
            self.live_slot_map = None
            self.slot_owner = None
            self.layer_epoch = None
        else:
            slot_map = [-1] * num_experts
            slot_owner = [-1] * hbm_slots
            for slot, expert in enumerate(initial_hbm_experts):
                slot_map[expert] = slot
                slot_owner[slot] = expert
            self.live_slot_map = persistent_copy(torch.tensor(slot_map, dtype=torch.int32, device=device))
            self.slot_owner = persistent_copy(torch.tensor(slot_owner, dtype=torch.int32, device=device))
            self.layer_epoch = persistent_zeros((1,), dtype=torch.int32, device=device)
            for t in (self.live_slot_map, self.slot_owner, self.layer_epoch):
                record_numeric_tensor(t)

    def attach_csf_plane(self, csf_row_bytes: int, storage) -> None:
        """Allocate plane 3 (per-expert CSF rows) in mapped Grace HOST_NUMA storage."""
        if csf_row_bytes <= 0 or csf_row_bytes % 16 != 0:
            raise ValueError(f"csf_row_bytes={csf_row_bytes} must be positive and 16-byte aligned for 1D TMA")
        if self.device_views[3] is not None:
            raise RuntimeError("CSF plane already attached to this dynamic host tier")
        shape = (self.rows, int(csf_row_bytes))
        region = storage.host_allocate(f"{self._name}.csf", (math.prod(shape),), torch.uint8)
        hv = region.host_view.view(shape)
        dv = region.device_view.view(shape)
        self.regions.append(region)
        self.host_views[3] = hv
        self.device_views[3] = dv
        self.plane_row_bytes[3] = int(csf_row_bytes)
        record_numeric_tensor(dv)

    def attach_expanded_scale_planes(self, storage) -> None:
        """Allocate pre-expanded F8_128x4 scale tensors in mapped Grace HOST_NUMA storage (0 B HBM)."""
        if self.w13_scale_device is not None or self.w2_scale_device is not None:
            raise RuntimeError("expanded scale planes already attached to this dynamic host tier")
        s13_shape = (self.rows, 2 * self.intermediate_size, self.hidden_size // 16)
        s2_shape = (self.rows, self.hidden_size, self.intermediate_size // 16)
        r13 = storage.host_allocate(f"{self._name}.w13_scale", (math.prod(s13_shape),), torch.uint8)
        r2 = storage.host_allocate(f"{self._name}.w2_scale", (math.prod(s2_shape),), torch.uint8)
        self.regions.extend((r13, r2))
        self.w13_scale_host = r13.host_view.view(torch.float8_e4m3fn).view(s13_shape)
        self.w13_scale_device = r13.device_view.view(torch.float8_e4m3fn).view(s13_shape)
        self.w2_scale_host = r2.host_view.view(torch.float8_e4m3fn).view(s2_shape)
        self.w2_scale_device = r2.device_view.view(torch.float8_e4m3fn).view(s2_shape)
        record_numeric_tensor(self.w13_scale_device)
        record_numeric_tensor(self.w2_scale_device)

    @property
    def w13_host(self) -> torch.Tensor:
        return self.host_views[0]

    @property
    def w2_host(self) -> torch.Tensor:
        return self.host_views[1]

    @property
    def scalars_host(self) -> torch.Tensor:
        return self.host_views[2]

    @property
    def csf_host(self) -> torch.Tensor | None:
        return self.host_views[3]

    @property
    def w13_device(self) -> torch.Tensor:
        return self.device_views[0]

    @property
    def w2_device(self) -> torch.Tensor:
        return self.device_views[1]

    @property
    def scalars_device(self) -> torch.Tensor:
        return self.device_views[2]

    @property
    def csf_device(self) -> torch.Tensor | None:
        return self.device_views[3]


@weight_container(
    (
        "w13_hbm",
        "w2_hbm",
        "scalars_hbm",
        "cold_o1",
        "cold_o1g",
        "cold_o2",
        "gate_alpha_hbm",
        "gate_alpha_cold",
        "input_global_scale",
        "csf_hbm",
        "w13_scale_hbm",
        "w2_scale_hbm",
        "host_tier",
        "tier_slot_map",
        "hbm_o1",
        "hbm_o1g",
        "hbm_o2",
        "gate_beta_hbm",
        "gate_beta_cold",
    ),
    tuned=("w13_hbm", "w2_hbm", "scalars_hbm", "csf_hbm", "w13_scale_hbm", "w2_scale_hbm"),
)
@dataclass(frozen=True, eq=False)
class Nvfp4CsfLayerWeights:
    """One MoE layer's HBM hot pool, Grace mapped-host cold pool, and tier-split CSF or pre-expanded HBM scales."""

    layer_idx: int
    num_experts: int
    hbm_slots: int
    hidden_size: int
    intermediate_size: int
    # HBM hot pool [hbm_slots, ...]
    w13_hbm: torch.Tensor
    w2_hbm: torch.Tensor
    scalars_hbm: torch.Tensor  # [hbm_slots, 4] float32: (o1, o1_gate, o2, 1.0)
    # Immutable contiguous HBM cold scalars [num_host_experts] float32 (zero C2C copy!)
    cold_o1: torch.Tensor
    cold_o1g: torch.Tensor
    cold_o2: torch.Tensor
    # Contiguous per-scalar views for trtllm-gen
    gate_alpha_hbm: torch.Tensor
    gate_alpha_cold: torch.Tensor
    # Shared FC1 activation global scale [1] float32
    input_global_scale: torch.Tensor
    # Tier-split lossless CSF scales: HBM hot pool [hbm_slots, csf_row_bytes] uint8 (None when pre-expanded in HBM)
    csf_hbm: torch.Tensor | None
    csf_row_bytes: int
    # Mapped Grace host tier (None when layer is 100% resident in HBM)
    host_tier: Nvfp4CsfDynamicHostTier | None
    # Optional static Kuiper 3-tier slot map [num_experts] int32 + pre-split HBM scalars [hbm_slots] float32
    tier_slot_map: torch.Tensor | None = None
    hbm_o1: torch.Tensor | None = None
    hbm_o1g: torch.Tensor | None = None
    hbm_o2: torch.Tensor | None = None
    gate_beta_hbm: torch.Tensor | None = None
    gate_beta_cold: torch.Tensor | None = None
    # Optional pre-expanded F8_128x4 HBM scale pools maintained on swap by SM103ExpertMoverRuntime
    w13_scale_hbm: torch.Tensor | None = None
    w2_scale_hbm: torch.Tensor | None = None
    # Dynamic mover layer table index (-1 defaults to layer_idx for dynamic layers)
    mover_layer_idx: int = -1

    @property
    def is_full_hbm(self) -> bool:
        return self.hbm_slots >= self.num_experts

    @property
    def effective_mover_layer_idx(self) -> int:
        return self.mover_layer_idx if self.mover_layer_idx >= 0 else self.layer_idx

    @property
    def num_host_experts(self) -> int:
        return 0 if self.host_tier is None else self.host_tier.rows

    @property
    def hbm_mover_planes(self) -> tuple[torch.Tensor | None, ...]:
        if self.w13_scale_hbm is not None and self.w2_scale_hbm is not None:
            return (
                self.w13_hbm,
                self.w2_hbm,
                self.scalars_hbm,
                self.csf_hbm,
                self.w13_scale_hbm,
                self.w2_scale_hbm,
            )
        return (self.w13_hbm, self.w2_hbm, self.scalars_hbm, self.csf_hbm)

    @property
    def device(self) -> torch.device:
        return self.w13_hbm.device


def _align16(v: int) -> int:
    return (v + 15) & ~15


def _align256(v: int) -> int:
    return (v + 255) & ~255


def _encode_single_expert_native_csf(raw_u8: np.ndarray, row_perm: np.ndarray):
    """Encode one expert's permuted scale plane into native F8_128x4 codes + 3-byte group records."""
    from b12x.loader._csf_blocks import block_order, codes_in_native_order, group_block_offsets

    perm_mat = np.ascontiguousarray(raw_u8[row_perm])
    plane = _encode_nvfp4_csf_plane(perm_mat)
    rows, cols = plane.rows, plane.columns
    col_blocks = (cols + 1) // 2
    col_groups = (cols + 3) // 4
    blocks = (rows // 32) * col_blocks
    groups = ((rows + 127) // 128) * col_groups

    order = block_order(rows, cols)
    g_off = group_block_offsets(rows, cols)
    group_of_block = np.repeat(np.arange(groups), np.diff(g_off))
    block_prefix = np.arange(blocks) + group_of_block // 32
    counts = plane.offsets[block_prefix + 1].astype(np.int64) - plane.offsets[block_prefix]
    record_blocks = np.repeat(order, counts)
    local = plane.exceptions & 255
    rec_pos = (
        (record_blocks // col_blocks % 4 * 32 + local // 2) * 4
        + record_blocks % col_blocks % 2 * 2
        + local % 2
    ).astype("<u2")
    rec_val = (plane.exceptions >> 8).astype(np.uint8)
    prefixes = np.concatenate(([0], np.cumsum(counts)))[g_off]
    page_bases = prefixes[:-1:32].astype("<u4")
    offsets = np.concatenate(
        [
            prefixes[start : min(start + 32, groups) + 1] - prefixes[start]
            for start in range(0, groups, 32)
        ]
    ).astype("<u2")
    bases = np.concatenate(
        [plane.bases[start : start + 128].reshape(-1, 32).T.reshape(-1) for start in range(0, rows, 128)]
    ).astype(np.uint8)
    codes = np.ascontiguousarray(codes_in_native_order(plane, 0)).view(np.uint8)
    return (
        bases.view(np.uint8),
        codes.view(np.uint8),
        page_bases.view(np.uint8),
        offsets.view(np.uint8),
        rec_pos.view(np.uint8),
        rec_val.view(np.uint8),
    )


def pack_expert_csf_pair_rows(
    s13_raw_list: list[np.ndarray] | tuple[np.ndarray, ...],
    s13_perm: np.ndarray,
    s2_raw_list: list[np.ndarray] | tuple[np.ndarray, ...],
    s2_perm: np.ndarray,
    *,
    workers: int = 16,
) -> tuple[np.ndarray, int]:
    """Pack per-expert (w13, w2) lossless CSF scales into fixed-stride 256B-aligned rows.

    Each row begins with a 64-byte header of 16 little-endian uint32 values:
      [0..6):  w13 offsets (bases, codes, page_bases, offsets, rec_pos, rec_val)
      [6..12): w2  offsets (bases, codes, page_bases, offsets, rec_pos, rec_val)
      [12..16): 0
    """
    from concurrent.futures import ThreadPoolExecutor

    num_experts = len(s13_raw_list)
    if len(s2_raw_list) != num_experts or num_experts == 0:
        raise ValueError("s13_raw_list and s2_raw_list must be nonempty with equal expert counts")

    def encode_pair(idx: int):
        p13 = _encode_single_expert_native_csf(s13_raw_list[idx], s13_perm)
        p2 = _encode_single_expert_native_csf(s2_raw_list[idx], s2_perm)
        parts = (*p13, *p2)
        cursor = 64
        offs = []
        for arr in parts:
            offs.append(cursor)
            cursor = _align16(cursor + arr.nbytes)
        return offs, parts, cursor

    if workers > 1 and num_experts > 1:
        with ThreadPoolExecutor(max_workers=min(workers, num_experts)) as pool:
            encoded = list(pool.map(encode_pair, range(num_experts)))
    else:
        encoded = [encode_pair(i) for i in range(num_experts)]

    row_bytes = _align256(max(total for _, _, total in encoded))
    rows_out = np.zeros((num_experts, row_bytes), dtype=np.uint8)
    for idx, (offs, parts, _) in enumerate(encoded):
        row = rows_out[idx]
        struct.pack_into("<16I", row, 0, *offs, 0, 0, 0, 0)
        for off, arr in zip(offs, parts, strict=True):
            if arr.nbytes:
                row[off : off + arr.nbytes] = arr
    return rows_out, row_bytes


def pack_trtllm_csf_plane(
    raw_scales_u8: list[np.ndarray] | tuple[np.ndarray, ...],
    row_perm: np.ndarray,
    device: torch.device,
    *,
    workers: int = 16,
) -> CsfPlaneStorage:
    """Permute raw row-major E4M3 scales into trtllm-gen row order and upload compact native CSF."""
    from concurrent.futures import ThreadPoolExecutor
    from b12x._lib.quant.csf_blocks import upload_csf_block_payload

    rows, cols = raw_scales_u8[0].shape

    def encode_one(mat: np.ndarray):
        perm_mat = np.ascontiguousarray(mat[row_perm])
        return _encode_nvfp4_csf_plane(perm_mat)

    if workers > 1 and len(raw_scales_u8) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(raw_scales_u8))) as pool:
            planes = list(pool.map(encode_one, raw_scales_u8))
    else:
        planes = [encode_one(mat) for mat in raw_scales_u8]

    payload = upload_csf_block_payload(
        tuple(planes),
        device,
        native_codes=True,
        group_record_bytes=3,
        destination=0,
    )
    storage = persistent_copy(payload.storage)
    record_numeric_tensor(storage)
    values_off = int(struct.unpack("<Q", bytes(storage[:8].cpu().tolist()))[0])
    return CsfPlaneStorage(
        storage=storage,
        rows=rows,
        columns=cols,
        num_experts=len(planes),
        values_byte_offset=values_off,
    )


@cache
def _csf_geometry_cache(rows: int, cols: int):
    from b12x.loader._csf_blocks import block_order, group_block_offsets

    order_blocks = block_order(rows, cols)
    col_blocks = (cols + 1) // 2
    first = (order_blocks // col_blocks) * 32 * cols + (order_blocks % col_blocks) * 2
    width = np.minimum(2, cols - first % cols)
    local = np.arange(64)
    positions = first[:, None] + (local // 2) * cols + (local % 2)
    order = positions[local % 2 < width[:, None]]
    starts = np.concatenate(([0], np.cumsum(32 * width)))
    g_off = group_block_offsets(rows, cols)
    pages = np.concatenate((g_off[:-1:32], g_off[-1:]))
    row_shift = np.arange(rows, dtype=np.int64)[:, None] << 8
    return order, starts, pages, row_shift


def _encode_nvfp4_csf_plane(source: np.ndarray):
    """Losslessly encode a 2-D uint8 scale matrix into CsfBlockPlane (nvfp4, 32x2 blocks)."""
    from b12x.loader._csf_blocks import CsfBlockPlane

    rows, cols = source.shape
    order, starts, pages, row_shift = _csf_geometry_cache(rows, cols)

    indexed = row_shift + source
    histogram = np.bincount(indexed.ravel(), minlength=rows * 256).reshape(rows, 256)
    cumulative = np.pad(np.cumsum(histogram, axis=1), ((0, 0), (1, 0)))
    bases = np.argmax(cumulative[:, 16:] - cumulative[:, :-16], axis=1).astype(np.uint8)
    delta = source.astype(np.int16) - bases[:, None]
    outside = (delta < 0) | (delta >= 16)
    delta[outside] = 0
    fields = delta.ravel()[order].astype(np.uint8)
    codes = (fields[::2] | (fields[1::2] << 4)).astype(np.uint8)
    exceptional = outside.ravel()[order]
    exc_pos = order[exceptional]
    records = (
        ((exc_pos // cols % 32) * 2 + (exc_pos % cols % 2)).astype(np.uint16)
        | (source.ravel()[exc_pos].astype(np.uint16) << 8)
    ).astype("<u2")
    counts = np.add.reduceat(exceptional, starts[:-1], dtype=np.int64)
    prefix = np.concatenate(([0], np.cumsum(counts)))
    page_bases = (2 * prefix[pages[:-1]]).astype("<u4")
    offsets = np.concatenate(
        [prefix[a : b + 1] - prefix[a] for a, b in zip(pages[:-1], pages[1:], strict=True)]
    ).astype("<u2")
    return CsfBlockPlane(rows, cols, "nvfp4", bases, codes, page_bases, offsets, records)


@cache
def _decode_csf32_geometry_cache(rows: int, cols: int):
    from b12x.loader._csf_blocks import block_order, group_block_offsets

    blocks = block_order(rows, cols)
    col_blocks = (cols + 1) // 2
    first = (blocks // col_blocks) * 32 * cols + (blocks % col_blocks) * 2
    width = np.minimum(2, cols - first % cols)
    local = np.arange(64)
    positions = first[:, None] + (local // 2) * cols + (local % 2)
    order = positions[local % 2 < width[:, None]]
    g_off = group_block_offsets(rows, cols)
    pages = np.concatenate((g_off[:-1:32], g_off[-1:]))
    order_row = order // cols
    return first, order, order_row, pages


def decode_csf32_numpy(parts: dict[str, np.ndarray], rows: int, cols: int) -> np.ndarray:
    """Decode one ``csf_32x2_v1`` NVFP4 scale matrix to uint8 ``[rows, cols]``."""
    first, order, order_row, pages = _decode_csf32_geometry_cache(rows, cols)
    codes = parts["codes"]
    fields = np.empty(codes.size * 2, dtype=np.uint8)
    fields[0::2] = codes & 15
    fields[1::2] = codes >> 4
    out = np.empty(rows * cols, dtype=np.uint8)
    out[order] = parts["bases"][order_row] + fields
    for page, (a, b) in enumerate(zip(pages[:-1], pages[1:], strict=True)):
        offsets = parts["offsets"][a + page : b + page + 1].astype(np.int64)
        begin = int(parts["page_bases"][page]) // 2
        records = parts["exceptions"][begin : begin + offsets[-1]]
        rblocks = np.repeat(first[a:b], np.diff(offsets))
        loc = (records & 255).astype(np.int64)
        out[rblocks + (loc // 2) * cols + (loc % 2)] = records >> 8
    return out.reshape(rows, cols)


class IndexedShardReader:
    """LRU-cached safetensors shard reader for indexed checkpoint directories."""

    def __init__(self, snapshot: Path):
        self.snapshot = Path(snapshot)
        index = json.loads((self.snapshot / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = index["weight_map"]
        self._handles: dict[str, object] = {}

    def _open(self, shard: str):
        h = self._handles.get(shard)
        if h is None:
            if len(self._handles) >= 8:
                oldest = next(iter(self._handles))
                self._handles.pop(oldest).__exit__(None, None, None)
            ctx = safe_open(str(self.snapshot / shard), framework="pt", device="cpu")
            h = ctx.__enter__()
            self._handles[shard] = h
        return h

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def tensor(self, name: str) -> torch.Tensor:
        return self._open(self.weight_map[name]).get_tensor(name)

    def numpy(self, name: str) -> np.ndarray:
        t = self.tensor(name)
        if t.dtype == torch.float8_e4m3fn:
            return t.view(torch.uint8).numpy()
        return t.numpy()

    def close(self) -> None:
        for h in self._handles.values():
            h.__exit__(None, None, None)
        self._handles.clear()


def trtllm_permute_indices(hidden_size: int, intermediate_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return CPU permutation indices (w13_rows, s13_rows, w2_rows, s2_rows) for trtllm-gen SwiGLU."""
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    cache = {}
    dummy_w13 = torch.empty((2 * intermediate_size, hidden_size // 2), dtype=torch.uint8)
    dummy_s13 = torch.empty((2 * intermediate_size, hidden_size // 16), dtype=torch.uint8)
    dummy_w2 = torch.empty((hidden_size, intermediate_size // 2), dtype=torch.uint8)
    dummy_s2 = torch.empty((hidden_size, intermediate_size // 16), dtype=torch.uint8)
    w13_rows = _maybe_get_cached_w3_w1_permute_indices(cache, dummy_w13, 128, is_gated_act_gemm=True)
    s13_rows = _maybe_get_cached_w3_w1_permute_indices(
        cache, dummy_s13, 128, num_elts_per_sf=16, is_gated_act_gemm=True
    )
    w2_rows = get_w2_permute_indices_with_cache(cache, dummy_w2, 128, is_gated_act_gemm=True)
    s2_rows = get_w2_permute_indices_with_cache(
        cache, dummy_s2, 128, num_elts_per_sf=16, is_gated_act_gemm=True
    )
    return w13_rows, s13_rows, w2_rows, s2_rows


@dataclass
class Nvfp4CsfSharedScaleScratch:
    """Shared across all MoE layers (serialized execution): expanded F8_128x4 scale scratch."""

    hbm_w13_scale: torch.Tensor | None  # [hbm_slots, 2*I, H//16] float8_e4m3fn (None when pre-expanded per layer)
    hbm_w2_scale: torch.Tensor | None   # [hbm_slots, H, I//16] float8_e4m3fn (None when pre-expanded per layer)
    cold_w13_scale: torch.Tensor        # [num_experts, 2*I, H//16] float8_e4m3fn
    cold_w2_scale: torch.Tensor         # [num_experts, H, I//16] float8_e4m3fn

    @classmethod
    def allocate(
        cls,
        num_experts: int,
        hbm_slots: int,
        hidden_size: int,
        intermediate_size: int,
        device: torch.device,
        *,
        num_host_experts: int | None = None,
        pre_expanded_hbm: bool = False,
    ):
        cold_rows = num_experts if num_host_experts is None else int(num_host_experts)
        hbm_s13 = (
            None
            if pre_expanded_hbm
            else persistent_empty((hbm_slots, 2 * intermediate_size, hidden_size // 16), dtype=torch.float8_e4m3fn, device=device)
        )
        hbm_s2 = (
            None
            if pre_expanded_hbm
            else persistent_empty((hbm_slots, hidden_size, intermediate_size // 16), dtype=torch.float8_e4m3fn, device=device)
        )
        return cls(
            hbm_w13_scale=hbm_s13,
            hbm_w2_scale=hbm_s2,
            cold_w13_scale=persistent_empty((cold_rows, 2 * intermediate_size, hidden_size // 16), dtype=torch.float8_e4m3fn, device=device),
            cold_w2_scale=persistent_empty((cold_rows, hidden_size, intermediate_size // 16), dtype=torch.float8_e4m3fn, device=device),
        )


class PreparedTrtllmTierRunner:
    """One CUDA-graph-safe trtllm-gen W4A4 tier runner with non-local sentinel masking.

    Routes using ID ``num_local_experts`` contribute zero local tokens. Capacities
    within FlashInfer's DA limit reuse prepared metadata and body buffers across
    serialized layers; larger capacities use native routing captured with the body.
    """

    def __init__(
        self,
        *,
        num_tokens: int,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        device: torch.device,
        tactic: tuple[int, int] | None = None,
        template_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        body_arena: torch.Tensor | None = None,
        activation: str = "swiglu",
    ):
        from flashinfer.fused_moe.core import trtllm_moe_allocate_routing_metadata
        from flashinfer.tllm_enums import ActivationType, RoutingInputMode, RoutingMethodType

        self.num_tokens = int(num_tokens)
        self.num_local_experts = int(num_local_experts)
        self.num_global_experts = self.num_local_experts + 1  # extra sentinel expert for masked routes
        self.sentinel_id = self.num_local_experts
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.top_k = int(top_k)
        self.device = torch.device(device)
        self.moe = _trtllm().trtllm_fp4_block_scale_moe
        self.populate = _trtllm().trtllm_moe_populate_routing_metadata_multi_tile
        self.routing_mode = int(RoutingInputMode.UnpackedPrecomputed)
        self.routing_method = int(RoutingMethodType.Renormalize)
        self.activation_name = str(activation).lower()
        if self.activation_name == "situ":
            self.activation = int(ActivationType.Situ)
        elif self.activation_name == "swiglu":
            self.activation = int(ActivationType.Swiglu)
        else:
            raise ValueError(f"unsupported activation={activation!r}; expected 'swiglu' or 'situ'")

        if tactic is None:
            configs = self.valid_tactics(
                num_tokens=num_tokens,
                num_local_experts=num_local_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                top_k=top_k,
                activation=self.activation_name,
            )
            if not configs:
                raise RuntimeError("no valid trtllm-gen FP4 MoE configs for tier shape")
            tactic = configs[0]
        self.tactic = [int(tactic[0]), int(tactic[1])]

        from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module

        max_da_query = (
            getattr(_trtllm(), "trtllm_moe_max_da_multi_tile_tokens", None)
            or getattr(get_trtllm_moe_sm100_module(), "trtllm_moe_max_da_multi_tile_tokens", None)
        )
        # Without a capacity query, use the native routing path rather than guess a DA limit.
        max_da_tokens = int(max_da_query(self.num_global_experts)) if max_da_query is not None else 0
        self._use_da = self.num_tokens <= max_da_tokens
        self.metadata_buffers: list[torch.Tensor] | None = None
        self.body_buffers: list[torch.Tensor] | None = None
        self._owns_body_buffers = False
        probe_device = torch.device(device)
        if probe_device.index is None:
            probe_device = torch.device("cuda", torch.cuda.current_device())
        self._extra_moe_args = _trtllm_extra_moe_args(probe_device)
        if not self._use_da:
            return

        ids = torch.zeros((num_tokens, top_k), dtype=torch.int32, device=device)
        weights = torch.ones((num_tokens, top_k), dtype=torch.float32, device=device)
        meta = trtllm_moe_allocate_routing_metadata(
            ids,
            num_experts=self.num_global_experts,
            top_k=top_k,
            local_expert_offset=0,
            num_local_experts=num_local_experts,
            tile_n=self.tactic[0],
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
            topk_weights=weights,
        )
        self.metadata_buffers = list(meta.tensors())
        # DA preparation returns workspace layouts without executing the weights.
        # Reuse already-resident weights when supplied to avoid multi-GiB transient dummy allocations.
        x_fp4 = torch.empty((num_tokens, hidden_size // 2), dtype=torch.uint8, device=device)
        x_sf = torch.empty((num_tokens, hidden_size // 16), dtype=torch.float8_e4m3fn, device=device)
        if template_weights is not None:
            w13, s13, w2, s2, sc = template_weights
        else:
            w13 = torch.empty((num_local_experts, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8, device=device)
            s13 = torch.empty((num_local_experts, 2 * intermediate_size, hidden_size // 16), dtype=torch.float8_e4m3fn, device=device)
            w2 = torch.empty((num_local_experts, hidden_size, intermediate_size // 2), dtype=torch.uint8, device=device)
            s2 = torch.empty((num_local_experts, hidden_size, intermediate_size // 16), dtype=torch.float8_e4m3fn, device=device)
            sc = torch.ones((num_local_experts,), dtype=torch.float32, device=device)
        beta_tpl = sc if self.activation_name == "situ" else None
        out = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
        moe_args = (
            self.routing_mode, None, ids, weights, None, x_fp4, x_sf,
            w13, s13, None, None, sc, beta_tpl, None,
            w2, s2, None, sc, sc, sc,
            None, self.num_global_experts, top_k, 0, None, None, intermediate_size, 0,
            num_local_experts, None, self.routing_method, True, True, self.activation, out, self.tactic,
            True, None, self.metadata_buffers, [], True, None, None,
        )
        body = self.moe(*moe_args, *self._extra_moe_args)
        body_specs = [
            (tuple(t.shape), t.dtype, t.numel() * t.element_size())
            for t in (item if isinstance(item, torch.Tensor) else torch.from_dlpack(item) for item in body)
        ]
        if body_arena is not None:
            needed = sum(((nb + 255) // 256) * 256 for _, _, nb in body_specs if nb > 0)
            if needed <= body_arena.nbytes:
                bufs = []
                off = 0
                for shape, dtype, nb in body_specs:
                    if nb == 0:
                        bufs.append(torch.empty(shape, dtype=dtype, device=device))
                    else:
                        bufs.append(body_arena[off : off + nb].view(dtype).view(shape))
                        off += ((nb + 255) // 256) * 256
                self.body_buffers = bufs
                self._owns_body_buffers = False
                return
        self.body_buffers = [
            torch.empty(shape, dtype=dtype, device=device) for shape, dtype, _ in body_specs
        ]
        self._owns_body_buffers = True

    def export_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        ranges: list[tuple[int, int]] = []
        if self.metadata_buffers:
            for t in self.metadata_buffers:
                if isinstance(t, torch.Tensor) and t.device.type == "cuda" and t.numel() > 0:
                    ranges.append((int(t.data_ptr()), int(t.numel() * t.element_size())))
        if self._owns_body_buffers and self.body_buffers:
            for t in self.body_buffers:
                if isinstance(t, torch.Tensor) and t.device.type == "cuda" and t.numel() > 0:
                    ranges.append((int(t.data_ptr()), int(t.numel() * t.element_size())))
        return tuple(ranges)

    @staticmethod
    def valid_tactics(
        *,
        num_tokens: int,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        activation: str = "swiglu",
    ) -> list[tuple[int, int]]:
        from flashinfer.fused_moe.core import ActivationType, DtypeTrtllmGen, Fp8QuantizationType

        act_id = int(ActivationType.Situ) if str(activation).lower() == "situ" else int(ActivationType.Swiglu)
        num_global_experts = num_local_experts + 1
        args_base = (
            int(DtypeTrtllmGen.E2m1),
            int(DtypeTrtllmGen.E2m1),
            int(Fp8QuantizationType.NoneFp8),
            top_k,
            hidden_size,
            hidden_size,
            intermediate_size,
        )
        args_tail = (
            act_id,
            True,
            0,  # WeightLayout.MajorK
            False,
            num_tokens,
            False,
        )
        try:
            configs = _trtllm().trtllm_get_valid_moe_configs(
                *args_base, num_local_experts, num_global_experts, *args_tail
            )
        except TypeError:
            configs = _trtllm().trtllm_get_valid_moe_configs(
                *args_base, num_local_experts, *args_tail
            )
        return [(int(c[0]), int(c[1])) for c in configs]

    @classmethod
    def autotune_tactic(
        cls,
        *,
        num_tokens: int,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        output1_scale: torch.Tensor,
        output1_gate_scale: torch.Tensor,
        output2_scale: torch.Tensor,
        gate_alpha: torch.Tensor,
        device: torch.device,
        gate_beta: torch.Tensor | None = None,
        activation: str = "swiglu",
        warmup: int = 3,
        iters: int = 10,
        finalists: int = 8,
        zipf_alpha: float = 1.1,
        l2_flush_buf: torch.Tensor | None = None,
        tactic_cache: dict | str | Path | None = None,
        stage1_warmup: int = 0,
        stage1_iters: int = 1,
        active_cold_experts: int | None = None,
        sparse_token_frac: float | None = None,
        concurrent_hbm_runner: "PreparedTrtllmTierRunner | None" = None,
        concurrent_hbm_args: tuple | None = None,
        top_k_out: list[tuple[float, tuple[int, int]]] | None = None,
    ) -> tuple[tuple[int, int], float]:
        """Screen tactics with Zipf routes, then return the fastest cold-L2 graph median in us.

        Routes sample distinct experts per token with seed zero. Cache entries include
        geometry, routing distribution, GPU, library versions, and timing settings.
        Use separate caches for weights with different memory placement (HBM or Grace).
        """
        from importlib.metadata import version

        if (num_tokens < 1 or not 1 <= top_k <= min(16, num_local_experts)
                or finalists < 1 or iters < 1 or stage1_iters < 1
                or warmup < 0 or stage1_warmup < 0):
            raise ValueError("tuning requires positive capacities, iterations and finalists, valid top_k, and nonnegative warmups")
        if not math.isfinite(zipf_alpha) or zipf_alpha < 0:
            raise ValueError("zipf_alpha must be finite and nonnegative")
        candidates = cls.valid_tactics(
            num_tokens=num_tokens,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            activation=activation,
        )
        if not candidates:
            raise RuntimeError("no valid trtllm-gen FP4 MoE configs for tier shape")
        cache_path = Path(tactic_cache) if isinstance(tactic_cache, (str, Path)) else None
        if cache_path is not None:
            cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        else:
            cached = tactic_cache if tactic_cache is not None else {}
        if not isinstance(cached, dict):
            raise ValueError("tactic_cache must contain a JSON object or be a dictionary")
        flush_bytes = 256 * 1024 * 1024 if l2_flush_buf is None else l2_flush_buf.numel() * l2_flush_buf.element_size()
        if concurrent_hbm_runner is not None and concurrent_hbm_args is not None:
            ht = getattr(concurrent_hbm_runner, "tactic", None)
            conc_tag = f"-conc-p1-h{ht[0]}_{ht[1]}" if ht is not None else "-conc-p1"
        else:
            conc_tag = ""
        if active_cold_experts is not None:
            route_tag = f"sparse-cold-{int(active_cold_experts)}{conc_tag}-seed0-cold-l2-v3"
        elif sparse_token_frac is not None:
            route_tag = f"sparse-frac-{float(sparse_token_frac):.3f}{conc_tag}-seed0-cold-l2-v3"
        else:
            route_tag = f"zipf-without-replacement{conc_tag}-seed0-cold-l2-v3"
        key = json.dumps((
            num_tokens, num_local_experts, hidden_size, intermediate_size, top_k,
            str(activation).lower(), route_tag, zipf_alpha,
            torch.cuda.get_device_name(device), torch.__version__, version("flashinfer-python"),
            flush_bytes, finalists, stage1_warmup, stage1_iters, warmup, iters,
        ))
        if key in cached:
            entry = cached[key]
            tactic = tuple(entry["tactic"])
            latency = float(entry["median_us"])
            cached_top = entry.get("top_k")
            if tactic in candidates and math.isfinite(latency) and latency > 0:
                if top_k_out is not None and isinstance(cached_top, list) and cached_top:
                    top_k_out.extend((float(u), tuple(t)) for u, t in cached_top if tuple(t) in candidates)
                    if top_k_out:
                        return tactic, latency
                elif top_k_out is None:
                    return tactic, latency

        l2_flush_buf = _tuning_l2_flush_buffer(device, l2_flush_buf)
        generator = torch.Generator(device="cpu").manual_seed(0)
        if active_cold_experts is not None:
            nc = max(1, min(int(active_cold_experts), num_local_experts, num_tokens * top_k))
            ids_cpu = torch.full((num_tokens, top_k), num_local_experts, dtype=torch.int32)
            wts_cpu = torch.zeros((num_tokens, top_k), dtype=torch.float32)
            for idx_c in range(nc):
                t_idx = idx_c % num_tokens
                k_idx = idx_c // num_tokens
                ids_cpu[t_idx, k_idx] = idx_c
                wts_cpu[t_idx, k_idx] = 1.0 / top_k
            ids = ids_cpu.to(device=device)
            weights = wts_cpu.to(device=device)
        else:
            # Gumbel top-k samples a Plackett-Luce ranking without replacement.
            log_probs = -zipf_alpha * torch.arange(1, num_local_experts + 1, dtype=torch.float64).log()
            uniform = torch.rand((num_tokens, num_local_experts), dtype=torch.float64, generator=generator)
            gumbel = -(-uniform.clamp_min(torch.finfo(torch.float64).tiny).log()).log()
            ids_cpu = (log_probs + gumbel).topk(top_k, dim=1).indices.to(dtype=torch.int32)
            wts_cpu = torch.full((num_tokens, top_k), 1.0 / top_k, dtype=torch.float32)
            if sparse_token_frac is not None:
                frac = max(0.01, min(1.0, float(sparse_token_frac)))
                keep = torch.rand((num_tokens, top_k), generator=generator) < frac
                if not bool(keep.any()):
                    keep[0, 0] = True
                ids_cpu = torch.where(keep, ids_cpu, torch.full_like(ids_cpu, num_local_experts))
                wts_cpu = torch.where(keep, wts_cpu, torch.zeros_like(wts_cpu))
            ids = ids_cpu.to(device=device)
            weights = wts_cpu.to(device=device)
        x_fp4 = torch.zeros((num_tokens, hidden_size // 2), dtype=torch.uint8, device=device)
        x_sf = torch.full((num_tokens, hidden_size // 16), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        out = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)

        def make_runner(tactic):
            return cls(
                num_tokens=num_tokens, num_local_experts=num_local_experts,
                hidden_size=hidden_size, intermediate_size=intermediate_size,
                top_k=top_k, device=device, tactic=tactic,
                template_weights=(w13, w13_scale, w2, w2_scale, gate_alpha),
                activation=activation,
            )

        def run(runner):
            runner.run(
                x_fp4, x_sf, ids, weights, w13, w13_scale, w2, w2_scale,
                output1_scale, output1_gate_scale, output2_scale, gate_alpha, out,
                gate_beta=gate_beta,
            )

        screened = []
        last_error = None
        with torch.cuda.device(device):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            stage1_runners = {}
            stage1_warmed = False

            def screen(runner):
                nonlocal stage1_warmed
                if not stage1_warmed:
                    run(runner)
                    torch.cuda.synchronize(device)
                    stage1_warmed = True
                for _ in range(stage1_warmup):
                    run(runner)
                times = []
                for _ in range(stage1_iters):
                    start.record()
                    run(runner)
                    end.record()
                    end.synchronize()
                    times.append(start.elapsed_time(end) * 1000.0)
                return median(times)

            for tactic in candidates:
                runner = None
                try:
                    tile_m = int(tactic[0])
                    runner = stage1_runners.get(tile_m)
                    reused = runner is not None
                    if not reused:
                        runner = make_runner(tactic)
                        stage1_runners[tile_m] = runner
                    runner.tactic = [int(tactic[0]), int(tactic[1])]
                    try:
                        median_us = screen(runner)
                    except RuntimeError:
                        if not reused:
                            raise
                        # Some tactics require body buffers sized for their own workspace.
                        runner = make_runner(tactic)
                        median_us = screen(runner)
                    screened.append((median_us, tactic))
                except RuntimeError as exc:
                    last_error = exc
                finally:
                    del runner
            stage1_runners.clear()
            if not screened:
                raise RuntimeError("all trtllm-gen FP4 MoE tactics failed the warm screen") from last_error
            # Exception tracebacks can retain failed candidates' preparation buffers.
            last_error = None

            best_tactic = None
            best_us = float("inf")
            finalist_results: list[tuple[float, tuple[int, int]]] = []
            use_concurrent = concurrent_hbm_runner is not None and concurrent_hbm_args is not None
            conc_stream = torch.cuda.Stream(device=device, priority=-1) if use_concurrent else None
            for _, tactic in sorted(screened)[:finalists]:
                runner = None
                graph = None
                try:
                    runner = make_runner(tactic)
                    if use_concurrent:
                        h_args, h_kw = concurrent_hbm_args
                        concurrent_hbm_runner.run(*h_args, **h_kw)
                    run(runner)
                    torch.cuda.synchronize(device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        if use_concurrent:
                            main_s = torch.cuda.current_stream(device)
                            assert conc_stream is not None
                            conc_stream.wait_stream(main_s)
                            with torch.cuda.stream(conc_stream):
                                run(runner)
                            h_args, h_kw = concurrent_hbm_args
                            concurrent_hbm_runner.run(*h_args, **h_kw)
                            main_s.wait_stream(conc_stream)
                        else:
                            run(runner)
                    times = []
                    for iteration in range(warmup + iters):
                        # The flush precedes the timed interval on the replay stream.
                        l2_flush_buf.zero_()
                        start.record()
                        graph.replay()
                        end.record()
                        end.synchronize()
                        if iteration >= warmup:
                            times.append(start.elapsed_time(end) * 1000.0)
                    median_us = median(times)
                    finalist_results.append((median_us, tactic))
                    if median_us < best_us:
                        best_tactic, best_us = tactic, median_us
                except RuntimeError as exc:
                    last_error = exc
                finally:
                    if graph is not None:
                        graph.reset()
                    del runner
            if best_tactic is None:
                raise RuntimeError("all trtllm-gen FP4 MoE finalists failed CUDA graph replay") from last_error
            finalist_results.sort(key=lambda item: item[0])
            if top_k_out is not None:
                top_k_out.extend(finalist_results)
        if tactic_cache is not None:
            cached[key] = {
                "tactic": list(best_tactic),
                "median_us": best_us,
                "top_k": [[u, list(t)] for u, t in finalist_results[:6]],
            }
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cached, indent=2) + "\n")
        return best_tactic, best_us

    def run(
        self,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        output1_scale: torch.Tensor,
        output1_gate_scale: torch.Tensor,
        output2_scale: torch.Tensor,
        gate_alpha: torch.Tensor,
        output: torch.Tensor,
        *,
        gate_beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._use_da:
            assert self.metadata_buffers is not None and self.body_buffers is not None
            metadata = list(self.metadata_buffers)
            metadata[3] = topk_weights
            self.populate(
                topk_ids,
                self.num_global_experts,
                self.top_k,
                0,
                self.num_local_experts,
                [self.tactic[0]],
                metadata,
                self.routing_mode,
                topk_weights,
            )
        else:
            metadata = []
        self.moe(
            self.routing_mode, None, topk_ids, topk_weights, None, x_fp4, x_sf,
            w13, w13_scale, None, None, gate_alpha, gate_beta, None,
            w2, w2_scale, None, output1_scale, output1_gate_scale, output2_scale,
            None, self.num_global_experts, self.top_k, 0, None, None, self.intermediate_size, 0,
            self.num_local_experts, None, self.routing_method, True, True, self.activation, output, self.tactic,
            True, None, metadata,
            self.body_buffers if self._use_da else [], False, None, None,
            *self._extra_moe_args,
        )
        return output


def _tuning_l2_flush_buffer(device: torch.device, buffer: torch.Tensor | None) -> torch.Tensor:
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("MoE tactic tuning requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if buffer is None:
        buffer = torch.empty((256 * 1024 * 1024,), dtype=torch.uint8, device=device)
    if (buffer.device != device or not buffer.is_contiguous()
            or buffer.numel() * buffer.element_size() <= torch.cuda.get_device_properties(device).L2_cache_size):
        raise ValueError("l2_flush_buf must be contiguous CUDA storage on the tuning device and larger than its L2 cache")
    return buffer


def autotune_tier_tactics(
    *,
    num_tokens: int,
    hbm_slots: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    hbm_inputs: dict[str, torch.Tensor],
    cold_inputs: dict[str, torch.Tensor],
    device: torch.device,
    num_host_experts: int | None = None,
    activation: str = "swiglu",
    warmup: int = 3,
    iters: int = 10,
    finalists: int = 8,
    zipf_alpha: float = 1.1,
    l2_flush_buf: torch.Tensor | None = None,
    tactic_cache: dict | str | Path | None = None,
    stage1_warmup: int = 0,
    stage1_iters: int = 1,
) -> dict[str, tuple[tuple[int, int], float]]:
    """Tune HBM and cold tiers with one L2 flush allocation; return tactic and us by tier.

    Each input mapping supplies ``w13``, ``w13_scale``, ``w2``, ``w2_scale``,
    ``output1_scale``, ``output1_gate_scale``, ``output2_scale``, and ``gate_alpha``
    to ``autotune_tactic``. Weights must already have the serving layout and memory
    placement, with expanded F8_128x4 scales for every local expert.
    """
    l2_flush_buf = _tuning_l2_flush_buffer(device, l2_flush_buf)
    cold_count = num_experts if num_host_experts is None else int(num_host_experts)
    results = {}
    for tier, count, inputs in (("hbm", hbm_slots, hbm_inputs), ("cold", cold_count, cold_inputs)):
        results[tier] = PreparedTrtllmTierRunner.autotune_tactic(
            num_tokens=num_tokens, num_local_experts=count,
            hidden_size=hidden_size, intermediate_size=intermediate_size, top_k=top_k,
            device=device, activation=activation, warmup=warmup, iters=iters, finalists=finalists,
            zipf_alpha=zipf_alpha, l2_flush_buf=l2_flush_buf, tactic_cache=tactic_cache,
            stage1_warmup=stage1_warmup, stage1_iters=stage1_iters, **inputs,
        )
    return results


class Nvfp4CsfPrefillStager:
    """Ping-pong compact HBM staging buffers for async 8-SM TMA cold-expert staging during prefill (M >= 128)."""

    def __init__(
        self,
        *,
        num_host_experts: int,
        max_staged_rows: int,
        hidden_size: int,
        intermediate_size: int,
        max_csf_row_bytes: int,
        kernel_cache: Path,
        device: torch.device,
        num_buffers: int = 2,
        gate_alpha_val: float = 1.0,
        gate_beta_val: float | None = None,
    ):
        from hyperflare_recipes.components.sm103_mover_kernel import prepare as prepare_mover

        if num_buffers not in (1, 2):
            raise ValueError(f"Nvfp4CsfPrefillStager num_buffers must be 1 or 2, got {num_buffers}")
        if not 1 <= max_staged_rows <= num_host_experts:
            raise ValueError(f"max_staged_rows={max_staged_rows} must be in [1, {num_host_experts}]")
        if max_csf_row_bytes <= 0 or max_csf_row_bytes % 16 != 0:
            raise ValueError(f"max_csf_row_bytes={max_csf_row_bytes} must be positive and 16-byte aligned")

        self.num_host_experts = int(num_host_experts)
        self.max_staged_rows = int(max_staged_rows)
        self.max_csf_row_bytes = int(max_csf_row_bytes)
        self.num_buffers = int(num_buffers)
        self.device = device
        self.mover_ext = prepare_mover(kernel_cache)
        self.csf_ext = prepare_csf_kernels(kernel_cache)
        self.w13 = tuple(
            torch.empty((self.max_staged_rows, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8, device=device)
            for _ in range(self.num_buffers)
        )
        self.w2 = tuple(
            torch.empty((self.max_staged_rows, hidden_size, intermediate_size // 2), dtype=torch.uint8, device=device)
            for _ in range(self.num_buffers)
        )
        self.scalars = tuple(
            torch.empty((self.max_staged_rows, 4), dtype=torch.float32, device=device)
            for _ in range(self.num_buffers)
        )
        self.csf = tuple(
            torch.empty((self.max_staged_rows, self.max_csf_row_bytes), dtype=torch.uint8, device=device)
            for _ in range(self.num_buffers)
        )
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
        self.gate_alpha_cold = persistent_empty((self.max_staged_rows,), dtype=torch.float32, device=device).fill_(float(gate_alpha_val))
        record_numeric_tensor(self.gate_alpha_cold)
        self.gate_beta_cold = None
        if gate_beta_val is not None:
            self.gate_beta_cold = persistent_empty((self.max_staged_rows,), dtype=torch.float32, device=device).fill_(float(gate_beta_val))
            record_numeric_tensor(self.gate_beta_cold)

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
            self.scalars[b],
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
        buf_idx: int = 0,
        dst_offset: torch.Tensor | None = None,
        req_seq_out: torch.Tensor | None = None,
        csf_row_bytes: int = -1,
    ) -> None:
        """Enqueue selective TMA staging for only the batch's routed cold experts."""
        b = buf_idx % self.num_buffers
        self.mover_ext.launch_selective_stage_request(
            queue_header,
            int(moe_layer_idx),
            self.w13[b],
            self.w2[b],
            self.scalars[b],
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

    def reset_state(self) -> None:
        for b in range(self.num_buffers):
            self.staged_mask[b].zero_()
            self.req_seq[b].zero_()
            self.pred_req_seq[b].zero_()


def grace_cold_tma_ctas(num_tokens: int) -> int:
    """Return optimal CTA count for concurrent GraceCold-TMA alongside HBM MoE."""
    return 36 if num_tokens <= 1 else 72


class PreparedSm103Nvfp4CsfMoE:
    """Dual-tier Parallax NVFP4-CSF MoE execution engine for one token capacity ``M``."""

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
        scale_scratch: Nvfp4CsfSharedScaleScratch,
        kernel_cache: Path,
        device: torch.device,
        hbm_tactic: tuple[int, int] | None = None,
        cold_tactic: tuple[int, int] | None = None,
        queue_header: torch.Tensor | None = None,
        rank0_experts: int | None = None,
        num_host_experts: int | None = None,
        cold_local_experts: int | None = None,
        sample_layer: Nvfp4CsfLayerWeights | None = None,
        shared_scratch: dict[str, torch.Tensor] | None = None,
        cold_stream: torch.cuda.Stream | None = None,
        shared_stream: torch.cuda.Stream | None = None,
        activation: str = "swiglu",
    ):
        if num_tokens < 1 or hidden_size <= 0 or hidden_size % 256 != 0:
            raise ValueError("NVFP4 MoE requires M >= 1 and a positive hidden_size divisible by 256 for aligned scale rows")
        r0_experts = num_experts if rank0_experts is None else int(rank0_experts)
        if not 1 <= r0_experts <= num_experts:
            raise ValueError(f"rank0_experts={r0_experts} must be in [1, {num_experts}]")
        host_experts = r0_experts if num_host_experts is None else int(num_host_experts)
        if not 1 <= host_experts <= r0_experts:
            raise ValueError(f"num_host_experts={host_experts} must be in [1, {r0_experts}]")
        cold_local = host_experts if cold_local_experts is None else int(cold_local_experts)
        if not 1 <= cold_local <= host_experts:
            raise ValueError(f"cold_local_experts={cold_local} must be in [1, {host_experts}]")
        self.num_tokens = num_tokens
        self.num_experts = num_experts
        self.rank0_experts = r0_experts
        self.num_host_experts = host_experts
        self.cold_local_experts = cold_local
        self.hbm_slots = hbm_slots
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.top_k = top_k
        self.scaling_factor = float(scaling_factor)
        self.scale_scratch = scale_scratch
        self.device = device
        self.queue_header = queue_header
        self.ext = prepare_csf_kernels(kernel_cache)
        self.quantize_fp4 = _fp4_quantizer().fp4_quantize

        hbm_s13_tpl = (
            sample_layer.w13_scale_hbm
            if (sample_layer is not None and sample_layer.w13_scale_hbm is not None)
            else scale_scratch.hbm_w13_scale
        )
        hbm_s2_tpl = (
            sample_layer.w2_scale_hbm
            if (sample_layer is not None and sample_layer.w2_scale_hbm is not None)
            else scale_scratch.hbm_w2_scale
        )
        hbm_tpl = (
            (sample_layer.w13_hbm, hbm_s13_tpl, sample_layer.w2_hbm, hbm_s2_tpl, sample_layer.gate_alpha_hbm)
            if (sample_layer is not None and hbm_s13_tpl is not None and hbm_s2_tpl is not None)
            else None
        )
        self.full_hbm_only = (hbm_slots >= num_experts)
        if not self.full_hbm_only and sample_layer is not None and sample_layer.host_tier is not None:
            host_s13 = getattr(sample_layer.host_tier, "w13_scale_device", None)
            host_s2 = getattr(sample_layer.host_tier, "w2_scale_device", None)
            use_host_scale_tpl = (
                host_s13 is not None
                and host_s2 is not None
                and int(host_s13.shape[0]) >= cold_local
                and int(host_s2.shape[0]) >= cold_local
            )
            cold_tpl_s13 = host_s13[:cold_local] if use_host_scale_tpl else scale_scratch.cold_w13_scale[:cold_local]
            cold_tpl_s2 = host_s2[:cold_local] if use_host_scale_tpl else scale_scratch.cold_w2_scale[:cold_local]
            cold_tpl = (
                sample_layer.host_tier.w13_device[:cold_local],
                cold_tpl_s13,
                sample_layer.host_tier.w2_device[:cold_local],
                cold_tpl_s2,
                sample_layer.gate_alpha_cold[:cold_local],
            )
        else:
            cold_tpl = None

        self.hbm_runner = PreparedTrtllmTierRunner(
            num_tokens=num_tokens,
            num_local_experts=hbm_slots,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            device=device,
            tactic=hbm_tactic,
            template_weights=hbm_tpl,
            body_arena=shared_scratch.get("moe_hbm_body_arena") if shared_scratch is not None else None,
            activation=activation,
        )
        self.cold_runner = (
            None
            if self.full_hbm_only
            else PreparedTrtllmTierRunner(
                num_tokens=num_tokens,
                num_local_experts=self.cold_local_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                top_k=top_k,
                device=device,
                tactic=cold_tactic,
                template_weights=cold_tpl,
                body_arena=shared_scratch.get("moe_cold_body_arena") if shared_scratch is not None else None,
                activation=activation,
            )
        )

        # High priority (-1) allows compact non-cluster Grace C2C cold_runner and prefill CSF expansion
        # to overlap ahead of 144-SM HBM MoE waves instead of serializing behind them.
        self.cold_stream = torch.cuda.Stream(device=device, priority=-1) if cold_stream is None else cold_stream
        self.shared_stream = torch.cuda.Stream(device=device, priority=0) if shared_stream is None else shared_stream
        self._fused_router_supported = (
            num_tokens <= 32 and num_experts == 384 and hidden_size == 4608 and top_k == 8
        )
        self.router_part_buf = None
        if self._fused_router_supported:
            if shared_scratch is not None and "moe_router_part_buf" in shared_scratch:
                self.router_part_buf = shared_scratch["moe_router_part_buf"][: 9 * num_tokens * num_experts]
            else:
                self.router_part_buf = torch.empty((9 * num_tokens * num_experts,), dtype=torch.float32, device=device)
            if device.type == "cuda":
                self.ext.configure_inkling2_fused_router()

        self._fused_grace_cold_supported = (
            (not self.full_hbm_only)
            and num_tokens <= 128
            and hidden_size == 4608
            and intermediate_size == 2304
            and top_k == 8
            and str(activation).lower() == "situ"
            and hasattr(self.ext, "launch_grace_cold_situ_tma")
        )
        self.grace_cold_mid = None
        self.grace_cold_rt_idx = None
        self.grace_cold_rt_wt = None
        self.grace_cold_rt_off = None
        if self._fused_grace_cold_supported:
            if shared_scratch is not None and "moe_grace_cold_mid" in shared_scratch:
                self.grace_cold_mid = shared_scratch["moe_grace_cold_mid"]
                self.grace_cold_rt_idx = shared_scratch["moe_grace_cold_rt_idx"]
                self.grace_cold_rt_wt = shared_scratch["moe_grace_cold_rt_wt"]
                self.grace_cold_rt_off = shared_scratch["moe_grace_cold_rt_off"]
            else:
                max_pairs = max(1024, num_tokens * top_k)
                self.grace_cold_mid = torch.empty((max_pairs, intermediate_size), dtype=torch.bfloat16, device=device)
                self.grace_cold_rt_idx = torch.empty((max_pairs,), dtype=torch.int32, device=device)
                self.grace_cold_rt_wt = torch.empty((max_pairs,), dtype=torch.float32, device=device)
                self.grace_cold_rt_off = torch.zeros((num_experts + 1,), dtype=torch.int32, device=device)
            if device.type == "cuda":
                self.ext.configure_grace_cold_situ_tma()

        # Preallocated graph-safe intermediate buffers (reused across serialized capacities when shared_scratch is given)
        self.max_active_hbm = min(num_tokens * top_k, hbm_slots)
        self.max_active_cold = min(num_tokens * top_k, self.cold_local_experts)
        sf_rows = (num_tokens + 15) // 16 * 16
        if shared_scratch is not None:
            self.x_fp4 = shared_scratch["moe_x_fp4"][:num_tokens]
            self.x_sf_raw = shared_scratch["moe_x_sf_raw"][:sf_rows]
            self.route_scratch = shared_scratch["moe_route_scratch"]
            self.hbm_ids = shared_scratch["moe_hbm_ids"][:num_tokens]
            self.hbm_weights = shared_scratch["moe_hbm_weights"][:num_tokens]
            self.cold_ids = shared_scratch["moe_cold_ids"][:num_tokens]
            self.cold_weights = shared_scratch["moe_cold_weights"][:num_tokens]
            self.hbm_active_count = shared_scratch["moe_hbm_active_count"]
            self.hbm_src_experts = shared_scratch["moe_hbm_src_experts"][: self.max_active_hbm]
            self.hbm_dst_slots = shared_scratch["moe_hbm_dst_slots"][: self.max_active_hbm]
            self.cold_active_count = shared_scratch["moe_cold_active_count"]
            self.cold_src_experts = shared_scratch["moe_cold_src_experts"][: self.max_active_cold]
            self.cold_dst_slots = shared_scratch["moe_cold_dst_slots"][: self.max_active_cold]
            self.hbm_out = (
                shared_scratch["moe_hbm_out"][:num_tokens]
                if "moe_hbm_out" in shared_scratch
                else None
            )
            self.cold_out = shared_scratch["moe_cold_out"][:num_tokens]
            self.hbm_o1 = shared_scratch["moe_hbm_o1"][:hbm_slots]
            self.hbm_o1g = shared_scratch["moe_hbm_o1g"][:hbm_slots]
            self.hbm_o2 = shared_scratch["moe_hbm_o2"][:hbm_slots]
            self.cold_o1 = shared_scratch["moe_cold_o1"][: self.cold_local_experts]
            self.cold_o1g = shared_scratch["moe_cold_o1g"][: self.cold_local_experts]
            self.cold_o2 = shared_scratch["moe_cold_o2"][: self.cold_local_experts]
            self.peer_token_idx = (
                shared_scratch["moe_peer_token_idx"][:num_tokens]
                if "moe_peer_token_idx" in shared_scratch
                else torch.empty((num_tokens,), dtype=torch.int32, device=device)
            )
            self.peer_row_count = (
                shared_scratch["moe_peer_row_count"]
                if "moe_peer_row_count" in shared_scratch
                else torch.zeros((1,), dtype=torch.int32, device=device)
            )
            self.pred_count = shared_scratch.setdefault("moe_pred_count", torch.zeros((1,), dtype=torch.int32, device=device))
            self.pred_src_experts = shared_scratch.setdefault(
                "moe_pred_src_experts", torch.empty((self.num_host_experts,), dtype=torch.int32, device=device)
            )[: self.max_active_cold]
            self.pred_slot_map = shared_scratch.setdefault(
                "moe_pred_slot_map", torch.full((self.num_host_experts,), -1, dtype=torch.int32, device=device)
            )[: self.num_host_experts]
            self.delta_count = shared_scratch.setdefault("moe_delta_count", torch.zeros((1,), dtype=torch.int32, device=device))
            self.delta_src_experts = shared_scratch.setdefault(
                "moe_delta_src_experts", torch.empty((self.num_host_experts,), dtype=torch.int32, device=device)
            )[: self.max_active_cold]
            self.pred_scratch = shared_scratch.setdefault(
                "moe_pred_scratch", torch.zeros((32,), dtype=torch.int32, device=device)
            )
        else:
            self.x_fp4 = torch.empty((num_tokens, hidden_size // 2), dtype=torch.uint8, device=device)
            self.x_sf_raw = torch.empty((sf_rows, hidden_size // 16), dtype=torch.uint8, device=device)
            self.route_scratch = torch.zeros((1060,), dtype=torch.int32, device=device)
            self.hbm_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
            self.hbm_weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
            self.cold_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
            self.cold_weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
            self.hbm_active_count = torch.zeros((1,), dtype=torch.int32, device=device)
            self.hbm_src_experts = torch.empty((self.max_active_hbm,), dtype=torch.int32, device=device)
            self.hbm_dst_slots = torch.empty((self.max_active_hbm,), dtype=torch.int32, device=device)
            self.cold_active_count = torch.zeros((1,), dtype=torch.int32, device=device)
            self.cold_src_experts = torch.empty((self.max_active_cold,), dtype=torch.int32, device=device)
            self.cold_dst_slots = torch.empty((self.max_active_cold,), dtype=torch.int32, device=device)
            self.hbm_out = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
            self.cold_out = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
            self.hbm_o1 = torch.empty((hbm_slots,), dtype=torch.float32, device=device)
            self.hbm_o1g = torch.empty((hbm_slots,), dtype=torch.float32, device=device)
            self.hbm_o2 = torch.empty((hbm_slots,), dtype=torch.float32, device=device)
            self.cold_o1 = torch.empty((self.cold_local_experts,), dtype=torch.float32, device=device)
            self.cold_o1g = torch.empty((self.cold_local_experts,), dtype=torch.float32, device=device)
            self.cold_o2 = torch.empty((self.cold_local_experts,), dtype=torch.float32, device=device)
            self.peer_token_idx = torch.empty((num_tokens,), dtype=torch.int32, device=device)
            self.peer_row_count = torch.zeros((1,), dtype=torch.int32, device=device)
            self.pred_count = torch.zeros((1,), dtype=torch.int32, device=device)
            self.pred_src_experts = torch.empty((self.max_active_cold,), dtype=torch.int32, device=device)
            self.pred_slot_map = torch.full((self.num_host_experts,), -1, dtype=torch.int32, device=device)
            self.delta_count = torch.zeros((1,), dtype=torch.int32, device=device)
            self.delta_src_experts = torch.empty((self.max_active_cold,), dtype=torch.int32, device=device)
            self.pred_scratch = torch.zeros((32,), dtype=torch.int32, device=device)
        for name, tensor in (("x_fp4", self.x_fp4), ("x_sf_raw", self.x_sf_raw)):
            if tensor.data_ptr() % 16 or (tensor.stride(0) * tensor.element_size()) % 16:
                raise ValueError(f"{name} requires 16-byte-aligned storage and row stride")

    def prefetch_pre_attn(
        self,
        router_logits: torch.Tensor,
        correction_bias: torch.Tensor,
        layer: Nvfp4CsfLayerWeights,
        *,
        positions: torch.Tensor | None = None,
        max_prefetch: int = 2,
    ) -> None:
        """Issue non-blocking urgent cold-expert prefetch before MLA so TMA overlaps attention."""
        if self.queue_header is None or max_prefetch <= 0 or layer.is_full_hbm or layer.host_tier is None:
            return
        self.ext.launch_pre_attn_urgent_prefetch(
            router_logits,
            correction_bias,
            layer.host_tier.live_slot_map,
            self.queue_header,
            layer.effective_mover_layer_idx,
            self.num_host_experts,
            self.top_k,
            int(max_prefetch),
            positions,
        )

    def prefetch_prefill_selective(
        self,
        router_logits: torch.Tensor,
        correction_bias: torch.Tensor,
        layer: Nvfp4CsfLayerWeights,
        prefill_stager: Nvfp4CsfPrefillStager,
        *,
        stage_buf_idx: int = 0,
        positions: torch.Tensor | None = None,
        row_stride: int = 1,
    ) -> None:
        """Predict cold experts from pre-attention activations and start 8-SM TMA staging into slots 0..n_pred-1."""
        if self.queue_header is None or layer.is_full_hbm or layer.host_tier is None:
            return
        s_buf = stage_buf_idx % prefill_stager.num_buffers
        max_pred = min(self.max_active_cold, prefill_stager.max_staged_rows)
        self.ext.launch_prefill_predict_cold_set(
            router_logits,
            correction_bias,
            layer.host_tier.live_slot_map,
            self.pred_count,
            self.pred_src_experts,
            self.pred_slot_map,
            self.num_host_experts,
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
            buf_idx=s_buf,
            req_seq_out=prefill_stager.pred_req_seq[s_buf],
            csf_row_bytes=layer.csf_row_bytes,
        )

    def supports_fused_bf16_router(self, router_weight: torch.Tensor | None = None) -> bool:
        """Return whether the fused SM103 PDL BF16 Split-K router kernel supports this layer."""
        if not self._fused_router_supported or self.router_part_buf is None:
            return False
        if router_weight is None:
            return True
        return (
            router_weight.dtype == torch.bfloat16
            and router_weight.shape == (self.num_experts, self.hidden_size)
            and router_weight.is_contiguous()
        )

    def _is_persistent_mover_active(self, override: bool | None) -> bool:
        if override is not None:
            return bool(override)
        if self.queue_header is None:
            return False
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return True
        return int(self.queue_header.narrow(0, 80, 4).view(torch.int32).item()) != 0

    def forward_layer(
        self,
        x_bf16: torch.Tensor,
        router_logits: torch.Tensor | None,
        correction_bias: torch.Tensor,
        layer: Nvfp4CsfLayerWeights,
        shared_fn,
        out: torch.Tensor,
        *,
        use_dekker: bool = True,
        prefill_stager: Nvfp4CsfPrefillStager | None = None,
        stage_buf_idx: int = 0,
        wait_stage: bool = True,
        selective_stage: bool = False,
        pre_attn_predicted: bool = False,
        positions: torch.Tensor | None = None,
        router_weight: torch.Tensor | None = None,
        persistent_mover_active: bool | None = None,
    ) -> torch.Tensor:
        """Execute one MoE layer; negative positions suppress routed experts and predictor updates."""
        for name, tensor in (("x_bf16", x_bf16), ("out", out)):
            if (tensor.device != self.x_fp4.device or tensor.dtype != torch.bfloat16
                    or tensor.shape != (self.num_tokens, self.hidden_size) or not tensor.is_contiguous()):
                raise ValueError(f"{name} must be contiguous BF16 [M, hidden_size] on the prepared MoE device")
            if tensor.data_ptr() % 16 or (tensor.stride(0) * tensor.element_size()) % 16:
                raise ValueError(f"{name} requires 16-byte-aligned storage and row stride")
        main_stream = torch.cuda.current_stream(self.device)
        tier = layer.host_tier

        # Fast path for 100% HBM-resident (full E/E) zero-miss layers:
        # skips cold_stream, CSF expansion, cold_runner, Dekker epoch-RCU, prefill staging, and accum_cold.
        if layer.is_full_hbm:
            slot_map = layer.tier_slot_map if layer.tier_slot_map is not None else tier.live_slot_map
            assert slot_map is not None
            self.quantize_fp4(
                x_bf16,
                layer.input_global_scale,
                self.x_fp4,
                self.x_sf_raw,
                16,
                False,
                False,
                False,
                False,
                True,
                0,
            )
            x_sf = self.x_sf_raw[: self.num_tokens].view(torch.float8_e4m3fn)
            if router_weight is not None and self.supports_fused_bf16_router(router_weight):
                self.ext.launch_inkling2_bf16_router_split(
                    x_bf16,
                    router_weight,
                    correction_bias,
                    slot_map,
                    layer.scalars_hbm,
                    self.hbm_o1,
                    self.hbm_o1g,
                    self.hbm_o2,
                    None,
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
                    None,
                    self.router_part_buf,
                    self.route_scratch,
                    layer.layer_idx,
                    layer.hbm_slots,
                    self.top_k,
                    self.scaling_factor,
                    positions,
                    self.num_host_experts,
                    None,
                    None,
                    None,
                    None,
                    None,
                    self.cold_local_experts,
                    False,
                )
            else:
                if router_logits is None:
                    raise ValueError("router_logits is required when fused BF16 router is not used")
                self.ext.launch_glm_route_split(
                    router_logits,
                    correction_bias,
                    slot_map,
                    layer.scalars_hbm,
                    self.hbm_o1,
                    self.hbm_o1g,
                    self.hbm_o2,
                    None,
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
                    None,
                    layer.layer_idx,
                    layer.hbm_slots,
                    self.top_k,
                    self.scaling_factor,
                    positions,
                    self.route_scratch,
                    self.num_host_experts,
                    None,
                    None,
                    None,
                    None,
                    None,
                    self.cold_local_experts,
                    False,
                )
            assert layer.w13_scale_hbm is not None and layer.w2_scale_hbm is not None
            if shared_fn is not None and self.hbm_out is None:
                self.hbm_out = torch.empty((self.num_tokens, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            hbm_dst = out if shared_fn is None else self.hbm_out
            self.hbm_runner.run(
                self.x_fp4,
                x_sf,
                self.hbm_ids,
                self.hbm_weights,
                layer.w13_hbm,
                layer.w13_scale_hbm,
                layer.w2_hbm,
                layer.w2_scale_hbm,
                layer.cold_o1,
                layer.cold_o1g,
                layer.cold_o2,
                layer.gate_alpha_hbm,
                hbm_dst,
                gate_beta=layer.gate_beta_hbm,
            )
            if shared_fn is not None:
                shared_out = shared_fn(x_bf16)
                out.copy_(self.hbm_out)
                out.add_(shared_out)
            return out

        assert tier is not None and self.cold_runner is not None
        mover_lidx = layer.effective_mover_layer_idx

        # 0. Wait for async HBM prefill staging in ping-pong mode unless selective_stage overlaps staging on cold_stream.
        use_staged = prefill_stager is not None and self.queue_header is not None
        use_selective = use_staged and bool(selective_stage)
        use_pingpong_staged = use_staged and not use_selective
        if use_staged and prefill_stager.max_staged_rows < self.cold_local_experts:
            raise ValueError(
                f"prefill_stager.max_staged_rows ({prefill_stager.max_staged_rows}) must be >= "
                f"cold_local_experts ({self.cold_local_experts})"
            )
        if use_staged and prefill_stager.max_csf_row_bytes < layer.csf_row_bytes:
            raise ValueError(
                f"prefill_stager.max_csf_row_bytes ({prefill_stager.max_csf_row_bytes}) must be >= "
                f"layer.csf_row_bytes ({layer.csf_row_bytes})"
            )
        s_buf = stage_buf_idx % prefill_stager.num_buffers if use_staged else 0
        if use_pingpong_staged and wait_stage:
            prefill_stager.wait(self.queue_header, buf_idx=s_buf)

        use_pre_expanded_cold = (
            (not use_staged)
            and getattr(tier, "w13_scale_device", None) is not None
            and getattr(tier, "w2_scale_device", None) is not None
        )
        use_fused_grace_cold = (
            use_pre_expanded_cold
            and shared_fn is None
            and self._fused_grace_cold_supported
        )

        # 1. Quantize shared FP4 activations once for both HBM and Cold tiers.
        # When fused BF16-input GraceCold-TMA runs on cold_stream, defer quantize_fp4 until
        # after cold_stream forks so FP4 quantization overlaps with C2C cold-expert TMA.
        if not use_fused_grace_cold:
            self.quantize_fp4(
                x_bf16,
                layer.input_global_scale,
                self.x_fp4,
                self.x_sf_raw,
                16,
                False,
                False,
                False,
                False,
                True,
                0,
            )
            x_sf = self.x_sf_raw[: self.num_tokens].view(torch.float8_e4m3fn)
        else:
            x_sf = None

        # 2. Fused GLM sigmoid-bias router + Dekker enter + HBM/staged scalar unpack + dual-tier split + compaction.
        if router_weight is not None and self.supports_fused_bf16_router(router_weight):
            self.ext.launch_inkling2_bf16_router_split(
                x_bf16,
                router_weight,
                correction_bias,
                tier.live_slot_map,
                layer.scalars_hbm,
                self.hbm_o1,
                self.hbm_o1g,
                self.hbm_o2,
                tier.layer_epoch if use_dekker else None,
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
                None if use_pingpong_staged else self.queue_header,
                self.router_part_buf,
                self.route_scratch,
                mover_lidx,
                layer.hbm_slots,
                self.top_k,
                self.scaling_factor,
                positions,
                self.num_host_experts,
                prefill_stager.staged_mask[s_buf] if use_pingpong_staged else None,
                prefill_stager.scalars[s_buf] if use_pingpong_staged else None,
                self.cold_o1 if use_pingpong_staged else None,
                self.cold_o1g if use_pingpong_staged else None,
                self.cold_o2 if use_pingpong_staged else None,
                self.cold_local_experts,
                use_selective,
            )
        else:
            if router_logits is None:
                raise ValueError("router_logits is required when fused BF16 router is not used")
            self.ext.launch_glm_route_split(
                router_logits,
                correction_bias,
                tier.live_slot_map,
                layer.scalars_hbm,
                self.hbm_o1,
                self.hbm_o1g,
                self.hbm_o2,
                tier.layer_epoch if use_dekker else None,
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
                None if use_pingpong_staged else self.queue_header,
                mover_lidx,
                layer.hbm_slots,
                self.top_k,
                self.scaling_factor,
                positions,
                self.route_scratch,
                self.num_host_experts,
                prefill_stager.staged_mask[s_buf] if use_pingpong_staged else None,
                prefill_stager.scalars[s_buf] if use_pingpong_staged else None,
                self.cold_o1 if use_pingpong_staged else None,
                self.cold_o1g if use_pingpong_staged else None,
                self.cold_o2 if use_pingpong_staged else None,
                self.cold_local_experts,
                use_selective,
            )

        # Enqueue selective TMA staging on main_stream BEFORE forking cold_stream / launching 144-SM
        # HBM MoE so the 8-SM persistent mover receives the request immediately without stream starvation.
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
                    layer.cold_o1,
                    layer.cold_o1g,
                    layer.cold_o2,
                    self.cold_o1,
                    self.cold_o1g,
                    self.cold_o2,
                    self.num_host_experts,
                    self.cold_local_experts,
                    self.max_active_cold,
                )
                prefill_stager.start_selective(
                    self.queue_header,
                    mover_lidx,
                    self.delta_src_experts,
                    self.delta_count,
                    buf_idx=s_buf,
                    dst_offset=self.pred_count,
                    req_seq_out=prefill_stager.req_seq[s_buf],
                    csf_row_bytes=layer.csf_row_bytes,
                )
            else:
                prefill_stager.start_selective(
                    self.queue_header,
                    mover_lidx,
                    self.cold_src_experts,
                    self.cold_active_count,
                    buf_idx=s_buf,
                    csf_row_bytes=layer.csf_row_bytes,
                )
                self.ext.launch_selective_cold_prepare(
                    self.cold_active_count,
                    self.cold_src_experts,
                    self.cold_dst_slots,
                    self.cold_ids,
                    self.cold_weights,
                    layer.cold_o1,
                    layer.cold_o1g,
                    layer.cold_o2,
                    self.cold_o1,
                    self.cold_o1g,
                    self.cold_o2,
                    self.num_host_experts,
                    self.cold_local_experts,
                    self.max_active_cold,
                )

        # Fork Cold (and optional Shared) streams after route/quantize/Dekker-enter (+ selective TMA enqueue)
        self.cold_stream.wait_stream(main_stream)
        shared_out = None
        if shared_fn is not None:
            self.shared_stream.wait_stream(main_stream)
            with torch.cuda.stream(self.shared_stream):
                shared_out = shared_fn(x_bf16)

        rows13 = 2 * self.intermediate_size
        cols13 = self.hidden_size // 16
        rows2 = self.hidden_size
        cols2 = self.intermediate_size // 16

        # 3b. Cold tier on cold_stream (compact staged HBM weights+CSF during prefill; Grace HOST_NUMA during decode)
        cold_w13 = prefill_stager.w13[s_buf][: self.cold_local_experts] if use_staged else tier.w13_device
        cold_w2 = prefill_stager.w2[s_buf][: self.cold_local_experts] if use_staged else tier.w2_device
        cold_csf = prefill_stager.csf[s_buf] if use_staged else tier.csf_device
        if use_pre_expanded_cold:
            cold_w13_scale = tier.w13_scale_device
            cold_w2_scale = tier.w2_scale_device
        else:
            assert cold_csf is not None
            cold_w13_scale = self.scale_scratch.cold_w13_scale[: self.cold_local_experts]
            cold_w2_scale = self.scale_scratch.cold_w2_scale[: self.cold_local_experts]
        cold_o1 = self.cold_o1 if use_staged else layer.cold_o1
        cold_o1g = self.cold_o1g if use_staged else layer.cold_o1g
        cold_o2 = self.cold_o2 if use_staged else layer.cold_o2
        cold_gate_alpha = (
            prefill_stager.gate_alpha_cold[: self.cold_local_experts] if use_staged else layer.gate_alpha_cold
        )
        cold_gate_beta = (
            (None if prefill_stager.gate_beta_cold is None else prefill_stager.gate_beta_cold[: self.cold_local_experts])
            if use_staged
            else layer.gate_beta_cold
        )
        # When non-DA staged prefill runs at M >= 4096, HBM MoE (~2.3ms) finishes well before
        # selective TMA staging (~7.4ms); running cold_runner on main_stream after joining cold_stream
        # preserves full TMA/CSF-expand overlap while sharing the ~1.8 GB trtllm workspace with HBM.
        cold_on_main = bool(use_staged and (not getattr(self.cold_runner, "_use_da", True)) and self.num_tokens >= 4096)

        with torch.cuda.stream(self.cold_stream):
            if use_selective and pre_attn_predicted:
                mover_active = self._is_persistent_mover_active(persistent_mover_active)
                prefill_stager.wait(self.queue_header, buf_idx=s_buf, req_seq=prefill_stager.pred_req_seq[s_buf])
                if tier.csf_device is not None and not mover_active:
                    self.ext.launch_selective_cold_fallback_copy(
                        prefill_stager.pred_req_seq[s_buf],
                        self.pred_count,
                        self.pred_src_experts,
                        tier.w13_device,
                        tier.w2_device,
                        tier.csf_device,
                        cold_w13,
                        cold_w2,
                        cold_csf,
                        layer.csf_row_bytes,
                        self.num_host_experts,
                        self.max_active_cold,
                        None,
                    )
                # Expand pre-staged predicted CSF rows immediately (slots 0..pred_count-1)
                # so CSF expansion overlaps both delta TMA transfer and 144-SM HBM MoE.
                self.ext.launch_expand_nvfp4_csf_rows(
                    cold_csf,
                    layer.csf_row_bytes,
                    cold_w13_scale,
                    rows13,
                    cols13,
                    cold_w2_scale,
                    rows2,
                    cols2,
                    self.pred_count,
                    None,
                    None,
                    self.max_active_cold,
                    False,
                    None,
                )
                prefill_stager.wait(self.queue_header, buf_idx=s_buf, req_seq=prefill_stager.req_seq[s_buf])
                if tier.csf_device is not None and not mover_active:
                    self.ext.launch_selective_cold_fallback_copy(
                        prefill_stager.req_seq[s_buf],
                        self.delta_count,
                        self.delta_src_experts,
                        tier.w13_device,
                        tier.w2_device,
                        tier.csf_device,
                        cold_w13,
                        cold_w2,
                        cold_csf,
                        layer.csf_row_bytes,
                        self.num_host_experts,
                        self.max_active_cold,
                        self.pred_count,
                    )
                self.ext.launch_expand_nvfp4_csf_rows(
                    cold_csf,
                    layer.csf_row_bytes,
                    cold_w13_scale,
                    rows13,
                    cols13,
                    cold_w2_scale,
                    rows2,
                    cols2,
                    self.delta_count,
                    None,
                    None,
                    self.max_active_cold,
                    False,
                    self.pred_count,
                )
            else:
                if use_selective:
                    prefill_stager.wait(self.queue_header, buf_idx=s_buf)
                    if tier.csf_device is not None and not self._is_persistent_mover_active(persistent_mover_active):
                        self.ext.launch_selective_cold_fallback_copy(
                            prefill_stager.req_seq[s_buf],
                            self.cold_active_count,
                            self.cold_src_experts,
                            tier.w13_device,
                            tier.w2_device,
                            tier.csf_device,
                            cold_w13,
                            cold_w2,
                            cold_csf,
                            layer.csf_row_bytes,
                            self.num_host_experts,
                            self.max_active_cold,
                        )
                if not use_pre_expanded_cold:
                    self.ext.launch_expand_nvfp4_csf_rows(
                        cold_csf,
                        layer.csf_row_bytes,
                        cold_w13_scale,
                        rows13,
                        cols13,
                        cold_w2_scale,
                        rows2,
                        cols2,
                        self.cold_active_count,
                        self.cold_dst_slots,
                        self.cold_dst_slots,
                        self.max_active_cold,
                        False,
                    )
            if not cold_on_main:
                if use_fused_grace_cold:
                    self.ext.launch_grace_cold_situ_tma(
                        x_bf16,
                        self.cold_ids,
                        self.cold_weights,
                        self.cold_active_count,
                        self.cold_src_experts,
                        cold_w13,
                        cold_w13_scale,
                        cold_w2,
                        cold_w2_scale,
                        cold_o1,
                        cold_o1g,
                        cold_o2,
                        layer.input_global_scale,
                        self.grace_cold_mid,
                        self.grace_cold_rt_idx,
                        self.grace_cold_rt_wt,
                        self.grace_cold_rt_off,
                        self.cold_out,
                        grace_cold_tma_ctas(self.num_tokens),
                    )
                else:
                    self.cold_runner.run(
                        self.x_fp4,
                        x_sf,
                        self.cold_ids,
                        self.cold_weights,
                        cold_w13,
                        cold_w13_scale,
                        cold_w2,
                        cold_w2_scale,
                        cold_o1,
                        cold_o1g,
                        cold_o2,
                        cold_gate_alpha,
                        self.cold_out,
                        gate_beta=cold_gate_beta,
                    )

        # 3c. Hot HBM tier on main stream (zero-cost pre-expanded HBM scales or Tier-Split CSF expand + trtllm_w4a4)
        if use_fused_grace_cold:
            self.quantize_fp4(
                x_bf16,
                layer.input_global_scale,
                self.x_fp4,
                self.x_sf_raw,
                16,
                False,
                False,
                False,
                False,
                True,
                0,
            )
            x_sf = self.x_sf_raw[: self.num_tokens].view(torch.float8_e4m3fn)
        if layer.w13_scale_hbm is not None and layer.w2_scale_hbm is not None:
            hbm_w13_scale = layer.w13_scale_hbm
            hbm_w2_scale = layer.w2_scale_hbm
        else:
            assert layer.csf_hbm is not None and self.scale_scratch.hbm_w13_scale is not None and self.scale_scratch.hbm_w2_scale is not None
            self.ext.launch_expand_nvfp4_csf_rows(
                layer.csf_hbm,
                layer.csf_row_bytes,
                self.scale_scratch.hbm_w13_scale,
                rows13,
                cols13,
                self.scale_scratch.hbm_w2_scale,
                rows2,
                cols2,
                self.hbm_active_count,
                self.hbm_dst_slots,
                self.hbm_dst_slots,
                self.max_active_hbm,
                False,
            )
            hbm_w13_scale = self.scale_scratch.hbm_w13_scale
            hbm_w2_scale = self.scale_scratch.hbm_w2_scale
        if shared_fn is not None and self.hbm_out is None:
            self.hbm_out = torch.empty((self.num_tokens, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        hbm_dst = out if shared_fn is None else self.hbm_out
        self.hbm_runner.run(
            self.x_fp4,
            x_sf,
            self.hbm_ids,
            self.hbm_weights,
            layer.w13_hbm,
            hbm_w13_scale,
            layer.w2_hbm,
            hbm_w2_scale,
            self.hbm_o1,
            self.hbm_o1g,
            self.hbm_o2,
            layer.gate_alpha_hbm,
            hbm_dst,
            gate_beta=layer.gate_beta_hbm,
        )

        # 4. Release Dekker epoch-RCU immediately after HBM MoE retires (cold_runner reads HOST_NUMA
        #    or StageBuffer, never hot HBM slots), then join Cold (and optional Shared) streams.
        if use_dekker:
            self.ext.launch_layer_exit(tier.layer_epoch)
        main_stream.wait_stream(self.cold_stream)
        if cold_on_main:
            self.cold_runner.run(
                self.x_fp4,
                x_sf,
                self.cold_ids,
                self.cold_weights,
                cold_w13,
                cold_w13_scale,
                cold_w2,
                cold_w2_scale,
                cold_o1,
                cold_o1g,
                cold_o2,
                cold_gate_alpha,
                self.cold_out,
                gate_beta=cold_gate_beta,
            )
        if shared_out is not None:
            main_stream.wait_stream(self.shared_stream)
            self.ext.launch_add3_bf16(self.hbm_out, self.cold_out, shared_out, out)
        else:
            self.ext.launch_accum_cold_bf16(out, self.cold_out, self.cold_active_count)
        return out

    def forward_layer_kuiper(
        self,
        x_bf16: torch.Tensor,
        router_logits: torch.Tensor,
        correction_bias: torch.Tensor,
        layer: Nvfp4CsfLayerWeights,
        shared_fn,
        out: torch.Tensor,
        *,
        exchange,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        kuiper_stager=None,
        stage_buf_idx: int = 0,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute one static 3-tier Kuiper MoE layer (GB300 HBM + RTX 6000 Peer + Grace Host)."""
        assert layer.tier_slot_map is not None
        assert layer.hbm_o1 is not None and layer.hbm_o1g is not None and layer.hbm_o2 is not None
        main_stream = torch.cuda.current_stream(self.device)
        tier = layer.host_tier
        v = exchange.views

        # 1. Route + 3-tier split + compact peer BF16 tokens to MappedHost + st.release.sys (wake Rank 1 ASAP!).
        self.ext.launch_glm_route_split_kuiper(
            x_bf16,
            router_logits,
            correction_bias,
            layer.tier_slot_map,
            frame,
            sequence,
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
            v.headers,
            v.x_bf16,
            v.peer_ids,
            v.peer_weights,
            self.peer_token_idx,
            self.peer_row_count,
            self.route_scratch,
            layer.layer_idx,
            layer.hbm_slots,
            self.num_host_experts,
            self.top_k,
            self.scaling_factor,
            positions,
        )

        # 2. Quantize shared FP4 activations once for Tier 1 (HBM) and Tier 3 (Grace Host / Staged HBM).
        self.quantize_fp4(
            x_bf16,
            layer.input_global_scale,
            self.x_fp4,
            self.x_sf_raw,
            16,
            False,
            False,
            False,
            False,
            True,
            0,
        )
        x_sf = self.x_sf_raw[: self.num_tokens].view(torch.float8_e4m3fn)

        # Fork Cold (Tier 3) and Shared streams while Rank 1 executes Tier 2 concurrently.
        self.cold_stream.wait_stream(main_stream)
        self.shared_stream.wait_stream(main_stream)

        # 3a. Shared expert on auxiliary stream
        with torch.cuda.stream(self.shared_stream):
            shared_out = shared_fn(x_bf16)

        rows13 = 2 * self.intermediate_size
        cols13 = self.hidden_size // 16
        rows2 = self.hidden_size
        cols2 = self.intermediate_size // 16

        # 3b. Tier 3 (Grace host or DMA-staged HBM) on cold_stream
        use_staged = kuiper_stager is not None
        s_buf = stage_buf_idx % kuiper_stager.num_buffers if use_staged else 0
        cold_w13 = kuiper_stager.w13[s_buf] if use_staged else tier.w13_device
        cold_w2 = kuiper_stager.w2[s_buf] if use_staged else tier.w2_device
        cold_csf = kuiper_stager.csf[s_buf] if use_staged else tier.csf_device
        assert cold_csf is not None
        cold_csf_stride = int(cold_csf.stride(0))
        cold_w13_scale = self.scale_scratch.cold_w13_scale[: self.cold_local_experts]
        cold_w2_scale = self.scale_scratch.cold_w2_scale[: self.cold_local_experts]
        with torch.cuda.stream(self.cold_stream):
            if use_staged:
                kuiper_stager.wait_ready(s_buf, stream=self.cold_stream)
            self.ext.launch_expand_nvfp4_csf_rows(
                cold_csf,
                cold_csf_stride,
                cold_w13_scale,
                rows13,
                cols13,
                cold_w2_scale,
                rows2,
                cols2,
                self.cold_active_count,
                self.cold_dst_slots,
                self.cold_dst_slots,
                self.max_active_cold,
                False,
            )
            self.cold_runner.run(
                self.x_fp4,
                x_sf,
                self.cold_ids,
                self.cold_weights,
                cold_w13,
                cold_w13_scale,
                cold_w2,
                cold_w2_scale,
                layer.cold_o1,
                layer.cold_o1g,
                layer.cold_o2,
                layer.gate_alpha_cold,
                self.cold_out,
            )
            if use_staged:
                kuiper_stager.mark_consumed(s_buf, stream=self.cold_stream)

        # 3c. Tier 1 (GB300 HBM) on main stream
        self.ext.launch_expand_nvfp4_csf_rows(
            layer.csf_hbm,
            layer.csf_row_bytes,
            self.scale_scratch.hbm_w13_scale,
            rows13,
            cols13,
            self.scale_scratch.hbm_w2_scale,
            rows2,
            cols2,
            self.hbm_active_count,
            self.hbm_dst_slots,
            self.hbm_dst_slots,
            self.max_active_hbm,
            False,
        )
        self.hbm_runner.run(
            self.x_fp4,
            x_sf,
            self.hbm_ids,
            self.hbm_weights,
            layer.w13_hbm,
            self.scale_scratch.hbm_w13_scale,
            layer.w2_hbm,
            self.scale_scratch.hbm_w2_scale,
            layer.hbm_o1,
            layer.hbm_o1g,
            layer.hbm_o2,
            layer.gate_alpha_hbm,
            self.hbm_out,
        )

        # 4. Join Tier 3 + Shared, sum Tier 1 + Tier 3 + Shared, then wait & scatter-add Tier 2 (Rank 1).
        main_stream.wait_stream(self.cold_stream)
        main_stream.wait_stream(self.shared_stream)
        self.ext.launch_add3_bf16(self.hbm_out, self.cold_out, shared_out, out)
        self.ext.launch_kuiper_wait_and_add(
            frame,
            sequence,
            self.peer_row_count,
            self.peer_token_idx,
            v.headers,
            v.out_bf16,
            out,
            layer.layer_idx,
        )
        return out

    def forward_layer_kuiper_hybrid(
        self,
        x_bf16: torch.Tensor,
        router_logits: torch.Tensor,
        correction_bias: torch.Tensor,
        layer: Nvfp4CsfLayerWeights,
        shared_fn,
        out: torch.Tensor,
        *,
        exchange,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        use_dekker: bool = True,
        prefill_stager: Nvfp4CsfPrefillStager | None = None,
        stage_buf_idx: int = 0,
        wait_stage: bool = True,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute one hybrid 3-tier Kuiper + Parallax MoE layer (dynamic GB300 HBM + static RTX 6000 + Grace Host)."""
        main_stream = torch.cuda.current_stream(self.device)
        tier = layer.host_tier
        v = exchange.views

        # 0. Wait for async 8-SM TMA prefill staging if caller has not already waited in ping-pong order.
        use_staged = prefill_stager is not None and self.queue_header is not None
        use_compressed = self.num_tokens >= 256
        s_buf = stage_buf_idx % prefill_stager.num_buffers if use_staged else 0
        if use_staged and wait_stage:
            prefill_stager.wait(self.queue_header, buf_idx=s_buf)

        # For prefill (M >= 256), quantize NVFP4 FIRST so the router ships compact x_fp4 + x_sf (3.56x smaller!)
        # over PCIe to Rank 1. For decode/verify (M < 256), route + BF16-ship FIRST to wake Rank 1 before quant.
        if use_compressed:
            self.quantize_fp4(
                x_bf16,
                layer.input_global_scale,
                self.x_fp4,
                self.x_sf_raw,
                16,
                False,
                False,
                False,
                False,
                True,
                0,
            )

        # 1. Fused GLM router + Dekker enter + HBM/staged scalar unpack + 3-tier split +
        #    Tier-2 compaction (BF16 for M < 256; NVFP4+SF for M >= 256) & st.release.sys.
        self.ext.launch_glm_route_split_hybrid(
            x_bf16,
            router_logits,
            correction_bias,
            tier.live_slot_map,
            layer.scalars_hbm,
            self.hbm_o1,
            self.hbm_o1g,
            self.hbm_o2,
            tier.layer_epoch if use_dekker else None,
            frame,
            sequence,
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
            v.headers,
            v.x_bf16,
            v.peer_ids,
            v.peer_weights,
            self.peer_token_idx,
            self.peer_row_count,
            None if use_staged else self.queue_header,
            layer.layer_idx,
            self.rank0_experts,
            layer.hbm_slots,
            self.num_host_experts,
            self.top_k,
            self.scaling_factor,
            positions,
            self.route_scratch,
            prefill_stager.staged_mask[s_buf] if use_staged else None,
            prefill_stager.scalars[s_buf] if use_staged else None,
            self.cold_o1 if use_staged else None,
            self.cold_o1g if use_staged else None,
            self.cold_o2 if use_staged else None,
            self.cold_local_experts,
            self.x_fp4 if use_compressed else None,
            self.x_sf_raw if use_compressed else None,
            layer.input_global_scale if use_compressed else None,
            use_compressed,
        )

        # 2. Quantize shared FP4 activations for Tier 1 (HBM) and Tier 3 (Grace / TMA-Staged HBM) when M < 256.
        if not use_compressed:
            self.quantize_fp4(
                x_bf16,
                layer.input_global_scale,
                self.x_fp4,
                self.x_sf_raw,
                16,
                False,
                False,
                False,
                False,
                True,
                0,
            )
        x_sf = self.x_sf_raw[: self.num_tokens].view(torch.float8_e4m3fn)

        # Fork Cold (Tier 3) and Shared streams while Rank 1 executes Tier 2 concurrently.
        self.cold_stream.wait_stream(main_stream)
        self.shared_stream.wait_stream(main_stream)

        # 3a. Shared expert on auxiliary stream
        with torch.cuda.stream(self.shared_stream):
            shared_out = shared_fn(x_bf16)

        rows13 = 2 * self.intermediate_size
        cols13 = self.hidden_size // 16
        rows2 = self.hidden_size
        cols2 = self.intermediate_size // 16

        # 3b. Tier 3 (TMA-staged HBM during prefill; Grace HOST_NUMA during decode) on cold_stream
        cold_w13 = prefill_stager.w13[s_buf] if use_staged else tier.w13_device
        cold_w2 = prefill_stager.w2[s_buf] if use_staged else tier.w2_device
        cold_csf = prefill_stager.csf[s_buf] if use_staged else tier.csf_device
        assert cold_csf is not None
        cold_w13_scale = self.scale_scratch.cold_w13_scale[: self.cold_local_experts]
        cold_w2_scale = self.scale_scratch.cold_w2_scale[: self.cold_local_experts]
        cold_o1 = self.cold_o1 if use_staged else layer.cold_o1
        cold_o1g = self.cold_o1g if use_staged else layer.cold_o1g
        cold_o2 = self.cold_o2 if use_staged else layer.cold_o2
        cold_gate_alpha = prefill_stager.gate_alpha_cold if use_staged else layer.gate_alpha_cold
        with torch.cuda.stream(self.cold_stream):
            self.ext.launch_expand_nvfp4_csf_rows(
                cold_csf,
                layer.csf_row_bytes,
                cold_w13_scale,
                rows13,
                cols13,
                cold_w2_scale,
                rows2,
                cols2,
                self.cold_active_count,
                self.cold_dst_slots,
                self.cold_dst_slots,
                self.max_active_cold,
                False,
            )
            self.cold_runner.run(
                self.x_fp4,
                x_sf,
                self.cold_ids,
                self.cold_weights,
                cold_w13,
                cold_w13_scale,
                cold_w2,
                cold_w2_scale,
                cold_o1,
                cold_o1g,
                cold_o2,
                cold_gate_alpha,
                self.cold_out,
            )

        # 3c. Tier 1 (dynamic GB300 HBM) on main stream
        self.ext.launch_expand_nvfp4_csf_rows(
            layer.csf_hbm,
            layer.csf_row_bytes,
            self.scale_scratch.hbm_w13_scale,
            rows13,
            cols13,
            self.scale_scratch.hbm_w2_scale,
            rows2,
            cols2,
            self.hbm_active_count,
            self.hbm_dst_slots,
            self.hbm_dst_slots,
            self.max_active_hbm,
            False,
        )
        self.hbm_runner.run(
            self.x_fp4,
            x_sf,
            self.hbm_ids,
            self.hbm_weights,
            layer.w13_hbm,
            self.scale_scratch.hbm_w13_scale,
            layer.w2_hbm,
            self.scale_scratch.hbm_w2_scale,
            self.hbm_o1,
            self.hbm_o1g,
            self.hbm_o2,
            layer.gate_alpha_hbm,
            self.hbm_out,
        )

        # 4. Join Tier 3, release Dekker epoch BEFORE waiting for Rank 1 (minimizes mover RCU wait!),
        #    join Shared, sum Tier 1 + Tier 3 + Shared, then wait & scatter-add Tier 2 (Rank 1).
        main_stream.wait_stream(self.cold_stream)
        if use_dekker:
            self.ext.launch_layer_exit(tier.layer_epoch)
        main_stream.wait_stream(self.shared_stream)
        self.ext.launch_add3_bf16(self.hbm_out, self.cold_out, shared_out, out)
        self.ext.launch_kuiper_wait_and_add(
            frame,
            sequence,
            self.peer_row_count,
            self.peer_token_idx,
            v.headers,
            v.out_bf16,
            out,
            layer.layer_idx,
            use_compressed,
        )
        return out
