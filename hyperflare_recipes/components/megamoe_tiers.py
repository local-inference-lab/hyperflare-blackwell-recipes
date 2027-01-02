# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mapped host weight storage and per-layer control for the MegaMoE Grace tier."""

import math
from dataclasses import dataclass

import torch
from b12x.preparation import get_active_sm_count

from hyperflare_recipes.components.megamoe_weights import (
    MegaMoeCsfScales, MegaMoeWeights, allocate_mxfp4_weights, load_mxfp4_weights_into,
    load_shared_fp8_planes, mxfp4_weight_layouts, mxfp4_weight_layouts_csf, pack_shared_fp8_planes,
)
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor


@weight_container(("w_hbm", "w_host", "down_slot_map", "s_base", "s_delta", "post_norm_bf16"))
@dataclass(frozen=True)
class SplitTierDownWeights:
    """Neuron-major MXFP4 down_proj split across HBM (hot T1) and Grace (T2/T3) with 4-bit delta scales."""

    w_hbm: torch.Tensor
    w_host: torch.Tensor
    down_slot_map: torch.Tensor
    s_base: torch.Tensor
    s_delta: torch.Tensor
    post_norm_bf16: torch.Tensor
    host_region: object | None = None


class CsfLayerHandle:
    """Non-dataclass owner for pointer-bearing CSF descriptor/control tensors (excluded from weight declarations)."""

    def __init__(self, desc: torch.Tensor, control: torch.Tensor | None = None):
        self.desc = desc
        self.control = control


@dataclass(frozen=True)
class MegaMoeLayerWeights:
    """Fused expert operands, canonical row mapping and retained protocol owners."""

    routed: MegaMoeWeights
    shared: MegaMoeWeights | None
    workspace: object
    host_tier: object | None
    expert_map: torch.Tensor
    host_experts: tuple[int, ...] = ()
    hbm_experts: tuple[int, ...] = ()
    csf_scales: MegaMoeCsfScales | None = None
    csf_handle: CsfLayerHandle | None = None
    split_down: SplitTierDownWeights | None = None


@dataclass(frozen=True)
class MegaMoeZeroTrimmedLayerWeights:
    """Weight declaration view omitting cache-only HBM routed slots warm-filled from host_tier at boot."""

    shared: MegaMoeWeights | None
    host_tier: object | None
    csf_scales: MegaMoeCsfScales | None = None
    split_down: SplitTierDownWeights | None = None


def make_hbm_csf_control(experts: int, csf_desc: torch.Tensor, *, device) -> torch.Tensor:
    """Create a MegaMoE control block for all-HBM experts using inline 1-bit CSF scales."""
    header = torch.zeros(16 + experts, dtype=torch.int32)
    header[0] = 0x48435244  # "DRCH" (all-HBM + inline 1-bit CSF scales)
    header[:16].view(torch.int64)[2] = int(csf_desc.data_ptr())
    # Omit record_numeric_tensor: stores 64-bit csf_desc pointer that export_core must scan.
    return persistent_copy(header.to(device))


@dataclass(frozen=True)
class MegaMoeLayerLayout:
    """Explicit physical rows for one layer; repeated cross-tier IDs are copies.

    HBM rows override host rows in the initial canonical mapping. The caller
    owns placement selection and any later publication after readers drain.
    Workspaces may be shared only across serialized calls of equal geometry.
    """

    workspace: object
    host_experts: tuple[int, ...]
    hbm_experts: tuple[int, ...]
    storage: object
    host_lane_clusters: int = 4

    def load(self, loader, prefixes, *, shared_prefix, block_size,
             projection_names=("w1", "w3", "w2"), scale_name="scale", name,
             tiled_weights=False):
        prefixes = tuple(prefixes)
        g = self.workspace.geometry
        physical = self.host_experts + self.hbm_experts
        if (not prefixes or len(prefixes) != len(set(prefixes))
                or not self.hbm_experts or len(physical) != g.experts
                or any(type(i) is not int or not 0 <= i < len(prefixes) for i in physical)
                or any(len(set(rows)) != len(rows) for rows in (self.host_experts, self.hbm_experts))
                or set(physical) != set(range(len(prefixes)))
                or (shared_prefix is not None) != bool(g.shared_experts)
                or loader.device != self.workspace.buffer.device):
            raise ValueError("MegaMoE placement must cover canonical experts with unique rows per tier and matching workspace")
        if not g.gated:
            raise ValueError("MegaMoeLayerLayout.load only supports gated SwiGLU MegaMoE geometries")
        routed = allocate_mxfp4_weights(
            len(self.hbm_experts), g.hidden, g.intermediate, device=loader.device, gated=True
        )
        tier = (MegaMoeHostTier(g, rows=len(self.host_experts), storage=self.storage,
                               name=name, host_lane_clusters=self.host_lane_clusters)
                if self.host_experts else None)
        destinations = [(self.hbm_experts, routed)]
        if tier is not None:
            destinations.append((self.host_experts, tier.cpu_weights))
        for ids, target in destinations:
            load_mxfp4_weights_into(loader, [prefixes[i] for i in ids], target,
                hidden_size=g.hidden, intermediate_size=g.intermediate,
                projection_names=projection_names, scale_name=scale_name,
                tiled_weights=tiled_weights)
        shared = (pack_shared_fp8_planes(load_shared_fp8_planes(loader, shared_prefix,
            hidden_size=g.hidden, intermediate_size=g.intermediate * g.shared_experts, block_size=block_size,
            projection_names=projection_names, scale_name=scale_name)) if shared_prefix is not None else None)
        mapping = [0] * len(prefixes)
        for row, canonical in enumerate(physical):
            mapping[canonical] = row
        expert_map = persistent_copy(torch.tensor(mapping, dtype=torch.int32, device=loader.device))
        record_numeric_tensor(expert_map)
        return MegaMoeLayerWeights(routed, shared, self.workspace, tier, expert_map,
                                   self.host_experts, self.hbm_experts)


class MegaMoeHostTier:
    """Own physical host rows; routing supplies host-first logical row identities.

    Rows below ``rows`` read registered host memory. Subsequent rows address the
    HBM matrices supplied to PreparedMegaMoe. Each layer owns its control block
    and tensor-map clone table, including when layers share protocol workspace.
    This storage does not choose residency or promote experts.
    """

    def __init__(self, geometry, *, rows, storage, name, host_lane_clusters=4):
        device = torch.device("cuda", storage.device)
        if (type(rows) is not int or not 0 < rows < geometry.experts
                or type(host_lane_clusters) is not int or host_lane_clusters < 0):
            raise ValueError("MegaMoE host storage requires nonempty host and HBM tiers and a nonnegative lane size")
        properties = torch.cuda.get_device_properties(device)
        if (properties.major, properties.minor) != (10, 3):
            raise ValueError("the MegaMoE Grace tier requires SM103")
        if host_lane_clusters >= int(get_active_sm_count(device)) // 2:
            raise ValueError("MegaMoE host lane must leave at least one cluster for HBM work")
        self.geometry, self.rows = geometry, rows
        self.host_lane_clusters = host_lane_clusters
        self.regions, self.host_views, self.device_views = [], [], []
        labels = ("gate_up", "gate_up_scales", "down", "down_scales")
        layouts = mxfp4_weight_layouts(rows, geometry.hidden, geometry.intermediate, gated=geometry.gated)
        for label, (shape, dtype, stride) in zip(labels, layouts):
            region = storage.host_allocate(f"{name}.{label}", (math.prod(shape),), dtype)
            self.regions.append(region)
            self.host_views.append(region.host_view.as_strided(shape, stride))
            self.device_views.append(region.device_view.as_strided(shape, stride))
        self.weights = MegaMoeWeights(tuple(self.device_views[:2]), tuple(self.device_views[2:]))
        self.cpu_weights = MegaMoeWeights(tuple(self.host_views[:2]), tuple(self.host_views[2:]))
        for value in self.device_views:
            record_numeric_tensor(value)
        # The pinned kernel's table contains four 128-byte maps per CTA, at most 160 CTAs.
        self.descriptors = persistent_zeros((160 * 4 * 128,), dtype=torch.uint8, device=device)
        header = torch.zeros(16 + geometry.experts, dtype=torch.int32)
        header[0], header[1], header[10] = 0x53505244, rows, host_lane_clusters
        header[:16].view(torch.int64)[1:5] = torch.tensor([t.data_ptr() for t in self.device_views])
        header[:16].view(torch.int64)[7] = self.descriptors.data_ptr()
        self.control = persistent_copy(header.to(device))

    def copy_weights(self, weights, *, start=0):
        """Fill host rows during loading from a bounded batch of transformed experts."""
        source = (*weights.gate_up, *weights.down)
        count = source[0].shape[0]
        if type(start) is not int or count <= 0 or start < 0 or start + count > self.rows:
            raise ValueError("MegaMoE host weight copy exceeds the allocated expert rows")
        for src, dst in zip(source, self.host_views):
            if src.shape != (count, *dst.shape[1:]) or src.dtype != dst.dtype or src.stride() != dst.stride():
                raise ValueError("MegaMoE host weight copy requires the prepared physical layout")
        for src, dst in zip(source, self.host_views):
            dst[start:start + count].copy_(src)


class MegaMoeStaticL1HostTier:
    """Static host-first mapped Grace storage for L1-only up_proj with native UTCCP scales ("DRPS")."""

    MAGIC_STATIC = 0x53505244  # "DRPS"

    def __init__(self, geometry, *, rows, storage, name, host_lane_clusters=6):
        device = torch.device("cuda", storage.device)
        if (type(rows) is not int or not 0 < rows < geometry.experts
                or type(host_lane_clusters) is not int or host_lane_clusters < 0):
            raise ValueError("static L1 MegaMoE host tier requires 0 < rows < experts and nonnegative lane clusters")
        properties = torch.cuda.get_device_properties(device)
        if (properties.major, properties.minor) != (10, 3):
            raise ValueError("static L1 MegaMoE Grace tier requires SM103")
        if host_lane_clusters >= int(get_active_sm_count(device)) // 2:
            raise ValueError("MegaMoE host lane must leave at least one cluster for HBM work")
        self.geometry = geometry
        self.rows = rows
        self.host_lane_clusters = host_lane_clusters
        self.indirection = False
        self.use_csf = False
        self.regions, self.host_views, self.device_views = [], [], []
        layouts = mxfp4_weight_layouts(rows, geometry.hidden, geometry.intermediate, gated=geometry.gated)[:2]
        for label, (shape, dtype, stride) in zip(("gate_up", "gate_up_scales"), layouts):
            region = storage.host_allocate(f"{name}.{label}", (math.prod(shape),), dtype)
            self.regions.append(region)
            self.host_views.append(region.host_view.as_strided(shape, stride))
            self.device_views.append(region.device_view.as_strided(shape, stride))
        empty_l2_cpu = torch.zeros((0,), dtype=torch.int8)
        empty_l2_gpu = persistent_zeros((0,), torch.int8, device)
        empty_i32_cpu = torch.zeros((0,), dtype=torch.int32)
        empty_i32_gpu = persistent_zeros((0,), torch.int32, device)
        self.host_views.extend((empty_l2_cpu, empty_i32_cpu))
        self.device_views.extend((empty_l2_gpu, empty_i32_gpu))
        self.weights = MegaMoeWeights(tuple(self.device_views[:2]), tuple(self.device_views[2:]))
        self.cpu_weights = MegaMoeWeights(tuple(self.host_views[:2]), tuple(self.host_views[2:]))
        for value in self.device_views[:2]:
            record_numeric_tensor(value)
        self.descriptors = persistent_zeros((160 * 4 * 128,), dtype=torch.uint8, device=device)
        record_numeric_tensor(self.descriptors)
        header = torch.zeros(16 + geometry.experts, dtype=torch.int32)
        header[0] = self.MAGIC_STATIC
        header[1] = rows
        header[10] = host_lane_clusters
        header[:16].view(torch.int64)[1] = int(self.device_views[0].data_ptr())
        header[:16].view(torch.int64)[2] = int(self.device_views[1].data_ptr())
        header[:16].view(torch.int64)[3] = 0
        header[:16].view(torch.int64)[4] = 0
        header[:16].view(torch.int64)[7] = int(self.descriptors.data_ptr())
        # Omit self.control: holds 64-bit host/device pointers that export_core relocates.
        self.control = persistent_copy(header.to(device))


class MegaMoeStaticCsfHostTier:
    """Static host-first mapped Grace storage for L1-only up_proj with inline 1-bit CSF scales ("DRSC")."""

    MAGIC_STATIC_CSF = 0x43535244  # "DRSC"

    def __init__(self, geometry, *, rows, storage, name, csf_desc, host_lane_clusters=12):
        device = torch.device("cuda", storage.device)
        if (type(rows) is not int or not 0 < rows < geometry.experts
                or type(host_lane_clusters) is not int or host_lane_clusters < 0):
            raise ValueError("static CSF MegaMoE host tier requires 0 < rows < experts and nonnegative lane clusters")
        properties = torch.cuda.get_device_properties(device)
        if (properties.major, properties.minor) != (10, 3):
            raise ValueError("static CSF MegaMoE Grace tier requires SM103")
        if host_lane_clusters >= int(get_active_sm_count(device)) // 2:
            raise ValueError("MegaMoE host lane must leave at least one cluster for HBM work")
        self.geometry = geometry
        self.rows = rows
        self.host_lane_clusters = host_lane_clusters
        self.indirection = False
        self.use_csf = True
        self.csf_desc = csf_desc
        self.regions, self.host_views, self.device_views = [], [], []
        l1_shape, l1_dtype, l1_stride = mxfp4_weight_layouts_csf(
            rows, geometry.hidden, geometry.intermediate, gated=geometry.gated
        )[0]
        region = storage.host_allocate(f"{name}.gate_up", (math.prod(l1_shape),), l1_dtype)
        self.regions.append(region)
        l1_host = region.host_view.as_strided(l1_shape, l1_stride)
        l1_dev = region.device_view.as_strided(l1_shape, l1_stride)
        empty_i32_cpu = torch.zeros((0,), dtype=torch.int32)
        empty_i32_gpu = persistent_zeros((0,), torch.int32, device)
        empty_l2_cpu = torch.zeros((0,), dtype=torch.int8)
        empty_l2_gpu = persistent_zeros((0,), torch.int8, device)
        self.host_views = [l1_host, empty_i32_cpu, empty_l2_cpu, empty_i32_cpu]
        self.device_views = [l1_dev, empty_i32_gpu, empty_l2_gpu, empty_i32_gpu]
        self.weights = MegaMoeWeights((l1_dev, empty_i32_gpu), (empty_l2_gpu, empty_i32_gpu))
        self.cpu_weights = MegaMoeWeights((l1_host, empty_i32_cpu), (empty_l2_cpu, empty_i32_cpu))
        record_numeric_tensor(l1_dev)
        self.descriptors = persistent_zeros((160 * 4 * 128,), dtype=torch.uint8, device=device)
        record_numeric_tensor(self.descriptors)
        header = torch.zeros(16 + geometry.experts, dtype=torch.int32)
        header[0] = self.MAGIC_STATIC_CSF
        header[1] = rows
        header[10] = host_lane_clusters
        header[:16].view(torch.int64)[1] = int(l1_dev.data_ptr())
        header[:16].view(torch.int64)[2] = int(csf_desc.data_ptr())
        header[:16].view(torch.int64)[3] = 0
        header[:16].view(torch.int64)[4] = 0
        header[:16].view(torch.int64)[7] = int(self.descriptors.data_ptr())
        # Omit self.control: holds 64-bit host/device pointers that export_core relocates.
        self.control = persistent_copy(header.to(device))


class MegaMoeDynamicHostTier:
    """Mapped-host backing for movable experts ``0..host_experts-1`` plus dynamic HBM indirection.

    Movable experts ``0..host_experts-1`` live permanently at rows ``0..host_experts-1`` in
    mapped host memory; experts ``host_experts..E-1`` (when ``host_experts < E``) are pinned
    HBM-only and never evicted. HBM holds ``hbm_slots = active_slots + spare_slots`` (with
    ``spare_slots >= 1``) so a concurrent GPU mover can copy a cold movable expert into an
    unmapped spare slot, publish the swap into ``live_slot_map``, and wait out the
    Dekker/epoch-RCU grace period via ``layer_epoch`` before reclaiming the evicted slot.
    """

    MAGIC_INDIR = 0x49505244      # "DRPI"
    MAGIC_INDIR_CSF = 0x43495244  # "DRIC" (dynamic indirection + inline 1-bit CSF scales)

    def __init__(self, geometry, *, hbm_slots, initial_hbm_experts, storage, name, host_experts=None,
                 host_lane_clusters=0, csf_desc=None):
        device = torch.device("cuda", storage.device)
        initial_hbm_experts = tuple(initial_hbm_experts)
        host_count = geometry.experts if host_experts is None else host_experts
        if type(host_count) is not int or not 1 <= host_count <= geometry.experts:
            raise ValueError("dynamic MegaMoE tier requires host_experts in [1, experts]")
        if type(hbm_slots) is not int or not 2 <= hbm_slots <= geometry.experts:
            raise ValueError("dynamic MegaMoE tier requires hbm_slots in [2, experts]")
        if type(host_lane_clusters) is not int or host_lane_clusters < 0:
            raise ValueError("dynamic MegaMoE tier requires a nonnegative host_lane_clusters")
        if (not initial_hbm_experts or len(initial_hbm_experts) >= hbm_slots
                or len(set(initial_hbm_experts)) != len(initial_hbm_experts)
                or any(type(e) is not int or not 0 <= e < geometry.experts for e in initial_hbm_experts)):
            raise ValueError("dynamic MegaMoE tier requires unique initial HBM experts leaving at least one spare slot")
        initial_set = set(initial_hbm_experts)
        if any(e not in initial_set for e in range(host_count, geometry.experts)):
            raise ValueError("dynamic MegaMoE tier requires all pinned HBM-only experts in initial_hbm_experts")
        properties = torch.cuda.get_device_properties(device)
        if (properties.major, properties.minor) != (10, 3):
            raise ValueError("the dynamic MegaMoE Grace tier requires SM103")
        if host_lane_clusters >= int(get_active_sm_count(device)) // 2:
            raise ValueError("dynamic MegaMoE host lane must leave at least one cluster for HBM work")
        self.geometry = geometry
        self.experts = geometry.experts
        self.rows = host_count
        self.hbm_slots = hbm_slots
        self.host_lane_clusters = host_lane_clusters
        self.indirection = True
        self.csf_desc = csf_desc
        self.use_csf = csf_desc is not None
        self.predictor_binding = None
        self.regions, self.host_views, self.device_views = [], [], []
        self.plane_row_bytes = []
        labels = ("gate_up", "gate_up_scales", "down", "down_scales")
        layouts = (mxfp4_weight_layouts_csf(host_count, geometry.hidden, geometry.intermediate, gated=geometry.gated)
                   if self.use_csf
                   else mxfp4_weight_layouts(host_count, geometry.hidden, geometry.intermediate, gated=geometry.gated))
        for label, (shape, dtype, stride) in zip(labels, layouts):
            if math.prod(shape) == 0:
                empty_cpu = torch.zeros((0,), dtype=dtype)
                empty_gpu = persistent_zeros((0,), dtype, device)
                self.host_views.append(empty_cpu)
                self.device_views.append(empty_gpu)
                self.plane_row_bytes.append(0)
                continue
            region = storage.host_allocate(f"{name}.{label}", (math.prod(shape),), dtype)
            self.regions.append(region)
            self.host_views.append(region.host_view.as_strided(shape, stride))
            self.device_views.append(region.device_view.as_strided(shape, stride))
            row_bytes = stride[0] * dtype.itemsize
            if row_bytes % 16 != 0:
                raise ValueError(f"dynamic MegaMoE plane {label} row size {row_bytes} must be 16-byte aligned for 1D TMA")
            self.plane_row_bytes.append(row_bytes)
        self.weights = MegaMoeWeights(tuple(self.device_views[:2]), tuple(self.device_views[2:]))
        self.cpu_weights = MegaMoeWeights(tuple(self.host_views[:2]), tuple(self.host_views[2:]))
        for value in self.device_views:
            if value.numel() > 0:
                record_numeric_tensor(value)

        slot_map = [-1] * geometry.experts
        slot_owner = [-1] * hbm_slots
        for slot, expert in enumerate(initial_hbm_experts):
            slot_map[expert] = slot
            slot_owner[slot] = expert
        self.live_slot_map = persistent_copy(torch.tensor(slot_map, dtype=torch.int32, device=device))
        self.slot_owner = persistent_copy(torch.tensor(slot_owner, dtype=torch.int32, device=device))
        self.layer_epoch = persistent_zeros((1,), dtype=torch.int32, device=device)
        self.descriptors = persistent_zeros((160 * 4 * 128,), dtype=torch.uint8, device=device)
        header = torch.zeros(16 + geometry.experts, dtype=torch.int32)
        header[0] = self.MAGIC_INDIR_CSF if self.use_csf else self.MAGIC_INDIR
        header[1] = hbm_slots
        header[10] = host_lane_clusters
        if self.use_csf:
            header[:16].view(torch.int64)[1] = int(self.device_views[0].data_ptr())
            header[:16].view(torch.int64)[2] = int(csf_desc.data_ptr())
            header[:16].view(torch.int64)[3] = int(self.device_views[2].data_ptr())
            header[:16].view(torch.int64)[4] = 0
        else:
            header[:16].view(torch.int64)[1:5] = torch.tensor([t.data_ptr() for t in self.device_views], dtype=torch.int64)
        header[:16].view(torch.int64)[6] = self.layer_epoch.data_ptr()
        header[:16].view(torch.int64)[7] = self.descriptors.data_ptr()
        header[16:16 + geometry.experts] = torch.tensor(slot_map, dtype=torch.int32)
        self.control = persistent_copy(header.to(device))
        # Omit self.control: it stores 64-bit device/host pointers that export_core must scan.
        for t in (self.live_slot_map, self.slot_owner, self.layer_epoch, self.descriptors):
            record_numeric_tensor(t)

    def copy_weights(self, weights, *, start=0):
        """Fill canonical host rows during loading from a bounded batch of transformed experts."""
        source = (*weights.gate_up, *weights.down)
        count = source[0].shape[0]
        if type(start) is not int or count <= 0 or start < 0 or start + count > self.rows:
            raise ValueError("MegaMoE host weight copy exceeds the allocated expert rows")
        for src, dst in zip(source, self.host_views):
            if dst.numel() == 0:
                if src.numel() != 0:
                    raise ValueError("MegaMoE CSF host weight copy expects empty scale planes")
                continue
            if src.shape != (count, *dst.shape[1:]) or src.dtype != dst.dtype or src.stride() != dst.stride():
                raise ValueError("MegaMoE host weight copy requires the prepared physical layout")
        for src, dst in zip(source, self.host_views):
            if dst.numel() == 0:
                continue
            dst[start:start + count].copy_(src)
