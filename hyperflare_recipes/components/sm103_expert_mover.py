# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation owner, inline on-GPU predictor state, and persistent graph builder for the SM103 GPU expert mover."""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass, fields
from pathlib import Path
import struct
import time
from typing import TYPE_CHECKING

import torch

from hyperflare_recipes.components.sm103_mover_kernel import prepare as prepare_mover
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.runtime_core import capture_graph, record_export_graph
from ignition.preparation.tensor_metadata import record_numeric_tensor

if TYPE_CHECKING:
    from typing import Any

    from ignition.preparation.execution import PersistentWorker

LAYER_DESC_BYTES = 256
LAYER_DESC_PREDICTOR_OFFSET = 136
LAYER_DESC_WARM_ORDER_OFFSET = 192
LAYER_FLAG_GLOBAL_POOL = 1
QUEUE_HEADER_BYTES = 270784
QUEUE_HEADER_GLOBAL_CURSOR_OFFSET = 108
QUEUE_HEADER_GLOBAL_MODE_OFFSET = 112
QUEUE_HEADER_GLOBAL_SLOTS_OFFSET = 116
QUEUE_REQUEST_BYTES = 16
PREDICTOR_STATE_BYTES = 128
PREDICTOR_STATE_BEST_VIC_OFFSET = 80
PREDICTOR_STATE_CUR_SLOTS_OFFSET = 112
PREDICTOR_STATE_MIN_SLOTS_OFFSET = 116
PREDICTOR_STATE_TAIL_OFFSET = 120


def pack_global_slot_owner(layer_idx: int, expert: int) -> int:
    """Encode ``(layer_idx, expert)`` into a nonnegative int32 global slot owner entry."""
    if type(layer_idx) is not int or not 0 <= layer_idx < 32768:
        raise ValueError(f"global slot owner layer_idx must be in [0, 32767], got {layer_idx}")
    if type(expert) is not int or not 0 <= expert < 65536:
        raise ValueError(f"global slot owner expert must be in [0, 65535], got {expert}")
    return (layer_idx << 16) | expert


def unpack_global_slot_owner(packed: int) -> tuple[int, int]:
    """Decode a nonnegative int32 global slot owner entry into ``(layer_idx, expert)``."""
    if type(packed) is not int or packed < 0:
        raise ValueError(f"packed global slot owner must be a nonnegative int, got {packed}")
    return (packed >> 16) & 0x7FFF, packed & 0xFFFF


def validate_shared_pool_slot_ownership(
    layer_maps: list[tuple[int, torch.Tensor]] | tuple[tuple[int, torch.Tensor], ...],
    slot_owner: torch.Tensor,
) -> None:
    """Validate that every resident expert across layers in a shared pool owns a unique slot matching ``slot_owner``."""
    pool_slots = int(slot_owner.numel())
    owner_list = slot_owner.detach().cpu().to(dtype=torch.int32).tolist()
    claimed_by: dict[int, tuple[int, int]] = {}
    for layer_idx, live_slot_map in layer_maps:
        slots = live_slot_map.detach().cpu().to(dtype=torch.int32).tolist()
        for expert_idx, slot in enumerate(slots):
            if slot < 0:
                continue
            if slot >= pool_slots:
                raise ValueError(
                    f"layer {layer_idx} expert {expert_idx} maps to out-of-range shared slot {slot} (pool_slots={pool_slots})"
                )
            if slot in claimed_by:
                prev_l, prev_e = claimed_by[slot]
                raise ValueError(
                    f"shared pool slot {slot} claimed by both (layer={prev_l}, expert={prev_e}) "
                    f"and (layer={layer_idx}, expert={expert_idx})"
                )
            expected_owner = pack_global_slot_owner(int(layer_idx), int(expert_idx))
            if owner_list[slot] != expected_owner:
                raise ValueError(
                    f"shared pool slot {slot} live_slot_map claims (layer={layer_idx}, expert={expert_idx}) "
                    f"but slot_owner[{slot}]={owner_list[slot]} (expected {expected_owner})"
                )
            claimed_by[slot] = (int(layer_idx), int(expert_idx))
    for slot, raw_owner in enumerate(owner_list):
        if raw_owner >= 0 and slot not in claimed_by:
            own_l, own_e = unpack_global_slot_owner(int(raw_owner))
            raise ValueError(
                f"shared pool slot_owner[{slot}] claims (layer={own_l}, expert={own_e}) "
                f"but no layer live_slot_map maps that expert to slot {slot}"
            )


@dataclass(frozen=True)
class PredictorConfig:
    """Parameters for the inline on-GPU decayed-miss routing predictor.

    ``max_score_multiplier == 0`` selects uncapped TinyLFU (victim bucket ``sc >> 9``),
    which prevents swap thrashing when HBM residency is ~60% (such as Inkling-2-Small).
    ``max_score_multiplier > 0`` selects bounded decayed-LRU (score capped at
    ``max_score_multiplier * promote_threshold`` and residents below ``promote_threshold``
    evicted by pure LRU), which improves stale-expert turnover at high (~85%) HBM residency.
    """

    decay_shift: int = 6
    promote_threshold: int = 256
    min_age_steps: int = 64
    interval_steps: int = 8
    cooldown_steps: int = 16
    max_enqueues: int = 1
    max_predict_rows: int = 128
    max_score_multiplier: int = 16

    def __post_init__(self):
        if any(type(v) is not int for v in vars(self).values()):
            raise ValueError("PredictorConfig fields must be integers")
        if not 0 <= self.decay_shift < 31:
            raise ValueError("decay_shift must be in [0, 30]")
        if self.promote_threshold <= 0:
            raise ValueError("promote_threshold must be positive")
        if not 0 <= self.min_age_steps < (1 << 31):
            raise ValueError("min_age_steps must be in [0, 2**31 - 1]")
        if self.interval_steps < 1:
            raise ValueError("interval_steps must be at least 1")
        if self.cooldown_steps < 1:
            raise ValueError("cooldown_steps must be at least 1")
        if not 0 <= self.max_enqueues <= 4:
            raise ValueError("max_enqueues must be in [0, 4]")
        if self.max_predict_rows < 1:
            raise ValueError("max_predict_rows must be positive")
        if not 0 <= self.max_score_multiplier <= 1024:
            raise ValueError("max_score_multiplier must be in [0, 1024]")


@dataclass(frozen=True)
class PredictorLayerBinding:
    """Per-layer persistent HBM predictor state bound to a MegaMoeDynamicHostTier."""

    layer_idx: int
    state: torch.Tensor
    scores: torch.Tensor
    last_seen: torch.Tensor
    born: torch.Tensor
    cooldown: torch.Tensor
    queue_header: torch.Tensor
    queue_ring: torch.Tensor
    metrics_ptr: int
    metrics_count: int


@dataclass(frozen=True)
class MoverMetrics:
    swaps_completed: int
    bytes_copied: int
    rcu_waits: int
    skipped_already_resident: int
    last_layer: int
    last_expert: int
    predict_hits: int = 0
    predict_misses: int = 0
    predict_enqueues: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.predict_hits + self.predict_misses
        return 0.0 if total == 0 else self.predict_hits / total


def decode_mover_metrics(raw: bytes | bytearray | memoryview) -> MoverMetrics:
    """Decode the 8-counter uint64 mapped-host metrics layout written by the persistent mover."""
    if len(raw) != SM103ExpertMoverRuntime.METRICS_COUNT * 8:
        raise ValueError(
            f"expected {SM103ExpertMoverRuntime.METRICS_COUNT * 8} metric bytes, got {len(raw)}"
        )
    swaps, copied, rcu_waits, skipped, last_packed, p_hits, p_misses, p_enq = struct.unpack("<8Q", raw)
    return MoverMetrics(
        swaps_completed=swaps,
        bytes_copied=copied,
        rcu_waits=rcu_waits,
        skipped_already_resident=skipped,
        last_layer=(last_packed >> 32) & 0xFFFFFFFF,
        last_expert=last_packed & 0xFFFFFFFF,
        predict_hits=p_hits,
        predict_misses=p_misses,
        predict_enqueues=p_enq,
    )


def pack_layer_mover_desc(
    *,
    host_plane_ptrs: tuple[int, int, int, int],
    hbm_plane_ptrs: tuple[int, int, int, int],
    plane_row_bytes: tuple[int, int, int, int],
    live_slot_map_ptr: int,
    slot_owner_ptr: int,
    layer_epoch_ptr: int,
    num_experts: int,
    num_hbm_slots: int,
    num_host_experts: int,
    victim_cursor: int = 0,
    predictor_state_ptr: int = 0,
    hbm_w13_scale_ptr: int = 0,
    hbm_w2_scale_ptr: int = 0,
    scale_rows13: int = 0,
    scale_cols13: int = 0,
    scale_rows2: int = 0,
    scale_cols2: int = 0,
    csf_scratch_mode: int = 0,
    pool_flags: int = 0,
    reserved_spares: int = 0,
    warm_order_ptr: int = 0,
) -> bytes:
    """Pack one 256-byte LayerMoverDesc matching mover_kernels.cu."""
    if type(reserved_spares) is not int or reserved_spares < 0:
        raise ValueError(f"reserved_spares must be a nonnegative int, got {reserved_spares}")
    if type(warm_order_ptr) is not int or warm_order_ptr < 0:
        raise ValueError(f"warm_order_ptr must be a nonnegative int, got {warm_order_ptr}")
    entry = struct.pack(
        "<4Q4Q4Q3Q4IQ2Q4IQ2I8Q",
        *host_plane_ptrs,
        *hbm_plane_ptrs,
        *plane_row_bytes,
        live_slot_map_ptr,
        slot_owner_ptr,
        layer_epoch_ptr,
        num_experts,
        num_hbm_slots,
        victim_cursor,
        num_host_experts,
        predictor_state_ptr,
        hbm_w13_scale_ptr,
        hbm_w2_scale_ptr,
        scale_rows13,
        scale_cols13,
        scale_rows2,
        scale_cols2,
        csf_scratch_mode,
        pool_flags,
        reserved_spares,
        warm_order_ptr,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert len(entry) == LAYER_DESC_BYTES, len(entry)
    return entry


def pack_predictor_layer_state(
    *,
    scores_ptr: int,
    last_seen_ptr: int,
    born_ptr: int,
    cooldown_ptr: int,
    init_clock: int,
    layer_idx: int,
    config: PredictorConfig,
    num_host_experts: int,
    last_enqueue_step: int = 0,
    global_pool: bool = False,
    cur_resident_slots: int = 0,
    min_resident_slots: int = 1,
) -> bytes:
    """Pack one 128-byte PredictorLayerState matching mover_kernels.cu."""
    if type(cur_resident_slots) is not int or cur_resident_slots < 0:
        raise ValueError(f"cur_resident_slots must be a nonnegative int, got {cur_resident_slots}")
    if type(min_resident_slots) is not int or min_resident_slots < 0:
        raise ValueError(f"min_resident_slots must be a nonnegative int, got {min_resident_slots}")
    raw = struct.pack(
        "<4Q12I",
        scores_ptr,
        last_seen_ptr,
        born_ptr,
        cooldown_ptr,
        init_clock,
        last_enqueue_step,
        layer_idx,
        config.decay_shift,
        config.promote_threshold,
        config.min_age_steps,
        config.interval_steps,
        config.cooldown_steps,
        config.max_enqueues,
        config.max_predict_rows,
        num_host_experts,
        config.max_score_multiplier,
    )
    assert len(raw) == 80, len(raw)
    if not global_pool:
        return raw + b"\x00" * (PREDICTOR_STATE_BYTES - len(raw))
    tail = struct.pack(
        "<4Q4I",
        0xFFFFFFFFFFFFFFFF,
        0xFFFFFFFFFFFFFFFF,
        0xFFFFFFFFFFFFFFFF,
        0xFFFFFFFFFFFFFFFF,
        cur_resident_slots,
        min_resident_slots,
        0,
        0,
    )
    out = raw + tail
    assert len(out) == PREDICTOR_STATE_BYTES, len(out)
    return out


def build_persistent_worker(
    *,
    name: str,
    graph,
    worker_sm_count: int,
    control_buffer_name: str,
    metrics_count: int = 8,
    worker_cls=None,
) -> PersistentWorker:
    """Construct a core Ignition PersistentWorker for Execution.persistent_workers export.

    Populates mapped-host counter metadata (``metrics_buffer``, ``metrics_offset``,
    ``metrics_count``) when the installed core ``PersistentWorker`` schema declares them.
    """
    if worker_cls is None:
        from ignition.preparation.execution import PersistentWorker as worker_cls

    kwargs = {
        "name": name,
        "graph": graph,
        "worker_sm_count": worker_sm_count,
        "stop_flag_buffer": control_buffer_name,
        "stop_flag_offset": SM103ExpertMoverRuntime.STOP_FLAG_OFFSET,
    }
    field_names = {f.name for f in fields(worker_cls)}
    if {"metrics_buffer", "metrics_offset", "metrics_count"} <= field_names:
        kwargs.update(
            metrics_buffer=control_buffer_name,
            metrics_offset=SM103ExpertMoverRuntime.METRICS_OFFSET,
            metrics_count=metrics_count,
        )
    return worker_cls(**kwargs)


def attach_worker_metrics_to_export_manifest(
    prepared: Any,
    storage: Any,
    *,
    control_buffer_name: str = "sm103_mover_control",
    metrics_offset: int = 8,
    metrics_count: int = 8,
) -> tuple[str, int] | None:
    """Attach mapped-host mover metrics (``host-{idx}+offset``) to ``prepared.export_manifest()``."""
    if not getattr(prepared, "persistent_workers", ()) or control_buffer_name not in prepared.buffers:
        return None
    ctrl_addr = int(prepared.buffers[control_buffer_name].data_ptr())
    host_alloc_name = None
    host_base_off = None
    for idx, region in enumerate(getattr(storage, "host_regions", ())):
        if not region.closed and region.address <= ctrl_addr < region.address + region.extent:
            host_alloc_name = f"host-{idx}"
            host_base_off = ctrl_addr - region.address
            break
    if host_alloc_name is None or host_base_off is None:
        return None
    host_metrics_off = host_base_off + metrics_offset

    orig_export_manifest = prepared.export_manifest

    def _export_manifest_with_metrics():
        manifest = orig_export_manifest()
        workers = manifest.get("persistent_workers") or []
        if len(workers) == 1 and "metrics" not in workers[0]:
            workers[0]["metrics"] = {
                "allocation": host_alloc_name,
                "offset": host_metrics_off,
            }
            workers[0]["metrics_count"] = metrics_count
        return manifest

    prepared.export_manifest = _export_manifest_with_metrics
    return host_alloc_name, host_metrics_off


def query_green_context_compute_sms(device_ordinal: int, worker_sm_count: int) -> tuple[int, int]:
    """Query CUDA driver SM green-context split so preparation compiles compute kernels for exact compute SMs."""
    if type(worker_sm_count) is not int or worker_sm_count <= 0:
        raise ValueError("worker_sm_count must be a positive integer")
    torch.cuda.init()
    lib = C.CDLL("libcuda.so.1")

    class _DevResource(C.Structure):
        _fields_ = [
            ("type", C.c_int),
            ("_internal_padding", C.c_ubyte * 92),
            ("sm_count", C.c_uint32),
            ("min_sm_partition_size", C.c_uint32),
            ("sm_coscheduled_alignment", C.c_uint32),
            ("flags", C.c_uint32),
            ("_tail", C.c_ubyte * 32),
        ]

    def call(name, *args):
        fn = getattr(lib, name)
        fn.restype = C.c_int
        rc = fn(*args)
        if rc != 0:
            msg = C.c_char_p()
            lib.cuGetErrorString(C.c_int(rc), C.byref(msg))
            raise RuntimeError(f"{name} failed with CUDA {rc}: {msg.value!r}")

    sm_res = _DevResource()
    w_res = _DevResource()
    c_res = _DevResource()
    nb = C.c_uint(1)
    call("cuDeviceGetDevResource", C.c_int(device_ordinal), C.byref(sm_res), C.c_int(1))
    call(
        "cuDevSmResourceSplitByCount",
        C.byref(w_res), C.byref(nb), C.byref(sm_res), C.byref(c_res),
        C.c_uint(0), C.c_uint(worker_sm_count),
    )
    w_sms, c_sms = int(w_res.sm_count), int(c_res.sm_count)
    if w_sms == 0 or c_sms == 0:
        raise ValueError(f"invalid green context SM split for worker_sm_count={worker_sm_count}: ({w_sms}, {c_sms})")
    return w_sms, c_sms


class SM103ExpertMoverRuntime:
    """Own GPU descriptor tables, lock-free prefetch ring, predictor state, and mapped-host controls.

    Prepares the persistent 1D-TMA mover kernel for capture as a dedicated
    ``Execution.persistent_workers`` graph running on a spatially partitioned
    CUDA green context alongside compute graphs.
    """

    METRICS_COUNT = 8
    CONTROL_BYTES = 128
    STOP_FLAG_OFFSET = 0
    METRICS_OFFSET = 8
    MAX_TRACKED_POOLS = 128

    def __init__(
        self,
        layers: list[tuple[Any, Any]] | tuple[tuple[Any, Any], ...],
        *,
        storage,
        kernel_cache: Path,
        worker_sm_count: int = 8,
        queue_capacity: int = 1024,
        control_buffer_name: str = "sm103_mover_control",
        global_pool: bool = False,
        elastic_reserved_spares: int = 0,
        warm_orders: list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None = None,
    ):
        layers = tuple(layers)
        if not layers:
            raise ValueError("SM103ExpertMoverRuntime requires at least one dynamic layer")
        if len(layers) > self.MAX_TRACKED_POOLS:
            raise ValueError(
                f"SM103ExpertMoverRuntime supports at most {self.MAX_TRACKED_POOLS} dynamic layers, got {len(layers)}"
            )
        if type(worker_sm_count) is not int or worker_sm_count <= 0:
            raise ValueError("worker_sm_count must be a positive integer")
        if type(queue_capacity) is not int or queue_capacity < 16 or (queue_capacity & (queue_capacity - 1)) != 0:
            raise ValueError("queue_capacity must be a power of two >= 16")
        if not isinstance(control_buffer_name, str) or not control_buffer_name.strip():
            raise ValueError("control_buffer_name must be a nonempty string")
        if type(global_pool) is not bool:
            raise ValueError("global_pool must be a bool")
        if type(elastic_reserved_spares) is not int or elastic_reserved_spares < 0:
            raise ValueError("elastic_reserved_spares must be a nonnegative integer")
        if warm_orders is not None:
            warm_orders = tuple(warm_orders)
            if len(warm_orders) != len(layers):
                raise ValueError(
                    f"warm_orders length ({len(warm_orders)}) must match dynamic layers ({len(layers)})"
                )
            if any(w is not None for w in warm_orders) and elastic_reserved_spares == 0:
                raise ValueError(
                    "warm_orders requires elastic_reserved_spares >= 1 to enable Priority-4 boot warm-fill"
                )

        self.layers = layers
        self.storage = storage
        self.device = torch.device("cuda", storage.device)
        self.worker_sm_count = worker_sm_count
        self.queue_capacity = queue_capacity
        self.control_buffer_name = control_buffer_name
        self.global_pool = global_pool
        self.elastic_reserved_spares = elastic_reserved_spares
        self.warm_orders = warm_orders
        self.global_total_slots = 0
        self.kernel_cache = Path(kernel_cache)
        self.binding = prepare_mover(kernel_cache)
        with torch.cuda.device(self.device):
            self.binding.configure_persistent_mover()

        desc_bytes = self.binding.layer_desc_bytes()
        hdr_bytes = self.binding.queue_header_bytes()
        req_bytes = self.binding.queue_request_bytes()
        pred_bytes = self.binding.predictor_state_bytes()
        if (
            desc_bytes != LAYER_DESC_BYTES
            or hdr_bytes != QUEUE_HEADER_BYTES
            or req_bytes != QUEUE_REQUEST_BYTES
            or pred_bytes != PREDICTOR_STATE_BYTES
        ):
            raise RuntimeError(
                f"unexpected mover struct sizes: desc={desc_bytes}, hdr={hdr_bytes}, req={req_bytes}, pred={pred_bytes}"
            )

        # MappedHost control block: [0..4) stop_flag (uint32), [8..8+8*8) metrics (uint64[8]).
        self.control_region = storage.host_allocate(control_buffer_name, (self.CONTROL_BYTES,), torch.uint8)
        self.control_region.host_view.zero_()
        self.stop_flag_ptr = int(self.control_region.device_view.data_ptr())
        self.host_control_ptr = int(self.control_region.host_view.data_ptr())
        self.metrics_ptr = self.stop_flag_ptr + self.METRICS_OFFSET

        # Allocate a single shared 1-row CSF swap scratch buffer when any layer expands CSF into HBM scales on swap.
        max_scratch_csf = 0
        for tier, hbm_weights in layers:
            if not hasattr(hbm_weights, "gate_up"):
                seq = tuple(hbm_weights)
                if len(seq) == 6 and seq[3] is None and seq[4] is not None and len(tier.plane_row_bytes) >= 4:
                    max_scratch_csf = max(max_scratch_csf, int(tier.plane_row_bytes[3]))
        self.csf_swap_scratch = (
            persistent_zeros((1, max_scratch_csf), dtype=torch.uint8, device=self.device)
            if max_scratch_csf > 0
            else None
        )
        if self.csf_swap_scratch is not None:
            record_numeric_tensor(self.csf_swap_scratch)

        # Pack immutable per-layer descriptors into persistent HBM storage.
        packed = bytearray()
        owner_groups: dict[int, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int]] = {}
        owner_group_tensors: dict[int, tuple[torch.Tensor, list[tuple[int, torch.Tensor]]]] = {}
        max_pool_slots = 0
        for layer_idx, (tier, hbm_weights) in enumerate(layers):
            if not (hasattr(tier, "live_slot_map") and hasattr(tier, "slot_owner") and hasattr(tier, "layer_epoch")):
                raise TypeError("SM103ExpertMoverRuntime requires dynamic host tier layers")
            w13_scale_hbm = None
            w2_scale_hbm = None
            if hasattr(hbm_weights, "gate_up") and hasattr(hbm_weights, "down"):
                hbm_planes = (*hbm_weights.gate_up, *hbm_weights.down)
            else:
                raw_planes = tuple(hbm_weights)
                if len(raw_planes) == 6:
                    hbm_planes = raw_planes[:4]
                    w13_scale_hbm, w2_scale_hbm = raw_planes[4], raw_planes[5]
                else:
                    hbm_planes = raw_planes
            host_planes = tuple(tier.device_views)
            if len(hbm_planes) != 4 or len(host_planes) != 4 or len(tier.plane_row_bytes) != 4:
                raise ValueError("each dynamic mover layer requires four plane descriptors (unused planes use 0 bytes)")
            host_ptrs = []
            hbm_ptrs = []
            csf_scratch_mode = 0
            for p_idx, (hp, dp, row_b) in enumerate(zip(host_planes, hbm_planes, tier.plane_row_bytes)):
                if row_b == 0:
                    host_ptrs.append(0)
                    hbm_ptrs.append(0)
                    continue
                if p_idx == 3 and dp is None and w13_scale_hbm is not None and self.csf_swap_scratch is not None:
                    if hp is None or hp.shape[0] != tier.rows:
                        raise ValueError("plane 3 host CSF view missing or mismatched with tier rows")
                    host_ptrs.append(int(hp.data_ptr()))
                    hbm_ptrs.append(int(self.csf_swap_scratch.data_ptr()))
                    csf_scratch_mode = 1
                    continue
                if dp is None or hp is None:
                    raise ValueError(f"plane {p_idx} has nonzero row_bytes={row_b} with missing tensor")
                if dp.shape[0] != tier.hbm_slots or hp.shape[0] != tier.rows:
                    raise ValueError(f"plane {p_idx} row counts do not match tier geometry")
                if dp.stride(0) * dp.element_size() != row_b:
                    raise ValueError(f"plane {p_idx} HBM row stride differs from HOST_NUMA row stride")
                host_ptrs.append(int(hp.data_ptr()))
                hbm_ptrs.append(int(dp.data_ptr()))
            s13_ptr = s2_ptr = r13 = c13 = r2 = c2 = 0
            if w13_scale_hbm is not None or w2_scale_hbm is not None:
                if w13_scale_hbm is None or w2_scale_hbm is None:
                    raise ValueError("w13_scale_hbm and w2_scale_hbm must both be provided or both None")
                if (
                    w13_scale_hbm.shape[0] != tier.hbm_slots
                    or w2_scale_hbm.shape[0] != tier.hbm_slots
                    or not w13_scale_hbm.is_contiguous()
                    or not w2_scale_hbm.is_contiguous()
                ):
                    raise ValueError("HBM scale pools must be contiguous with leading dimension num_hbm_slots")
                s13_ptr = int(w13_scale_hbm.data_ptr())
                s2_ptr = int(w2_scale_hbm.data_ptr())
                r13, c13 = int(w13_scale_hbm.shape[1]), int(w13_scale_hbm.shape[2])
                r2, c2 = int(w2_scale_hbm.shape[1]), int(w2_scale_hbm.shape[2])
            if self.global_pool:
                owner_ptr = int(tier.slot_owner.data_ptr())
                hbm_row_bytes_tuple = tuple(
                    0 if (p == 0 or (p_idx == 3 and csf_scratch_mode == 1)) else int(b)
                    for p_idx, (b, p) in enumerate(zip(tier.plane_row_bytes, hbm_ptrs, strict=True))
                )
                hbm_tuple = tuple(hbm_ptrs)
                scale_tuple = (s13_ptr, s2_ptr, r13, c13, r2, c2)
                pool_slots = int(tier.hbm_slots)
                if owner_ptr not in owner_groups:
                    if tier.slot_owner.numel() != pool_slots or pool_slots < 2:
                        raise ValueError("shared pool requires slot_owner with >= 2 slots")
                    if not bool((tier.slot_owner < 0).any().item()):
                        raise ValueError("shared pool requires at least one unmapped spare slot in slot_owner")
                    owner_groups[owner_ptr] = (hbm_tuple, hbm_row_bytes_tuple, scale_tuple, pool_slots)
                    owner_group_tensors[owner_ptr] = (tier.slot_owner, [(layer_idx, tier.live_slot_map)])
                    if pool_slots > max_pool_slots:
                        max_pool_slots = pool_slots
                else:
                    ref_hbm, ref_rb, ref_scale, ref_slots = owner_groups[owner_ptr]
                    if (
                        hbm_tuple != ref_hbm
                        or hbm_row_bytes_tuple != ref_rb
                        or scale_tuple != ref_scale
                        or pool_slots != ref_slots
                    ):
                        raise ValueError(
                            f"shared pool layer {layer_idx} must share identical HBM planes, row bytes, and hbm_slots "
                            f"(hbm={hbm_tuple} vs {ref_hbm}, rb={hbm_row_bytes_tuple} vs {ref_rb}, "
                            f"scale={scale_tuple} vs {ref_scale}, slots={pool_slots} vs {ref_slots})"
                        )
                    owner_group_tensors[owner_ptr][1].append((layer_idx, tier.live_slot_map))
            warm_order_ptr = 0
            if self.warm_orders is not None and self.warm_orders[layer_idx] is not None:
                wo = self.warm_orders[layer_idx]
                assert wo is not None
                if (
                    not isinstance(wo, torch.Tensor)
                    or not wo.is_cuda
                    or wo.dtype != torch.int32
                    or not wo.is_contiguous()
                    or wo.numel() < int(tier.rows)
                ):
                    raise ValueError(
                        f"warm_orders[{layer_idx}] must be a contiguous int32 CUDA tensor with >= {tier.rows} elements"
                    )
                warm_order_ptr = int(wo.data_ptr())
            packed.extend(
                pack_layer_mover_desc(
                    host_plane_ptrs=tuple(host_ptrs),
                    hbm_plane_ptrs=tuple(hbm_ptrs),
                    plane_row_bytes=tuple(int(b) for b in tier.plane_row_bytes),
                    live_slot_map_ptr=int(tier.live_slot_map.data_ptr()),
                    slot_owner_ptr=int(tier.slot_owner.data_ptr()),
                    layer_epoch_ptr=int(tier.layer_epoch.data_ptr()),
                    num_experts=int(tier.experts),
                    num_hbm_slots=int(tier.hbm_slots),
                    num_host_experts=int(tier.rows),
                    hbm_w13_scale_ptr=s13_ptr,
                    hbm_w2_scale_ptr=s2_ptr,
                    scale_rows13=r13,
                    scale_cols13=c13,
                    scale_rows2=r2,
                    scale_cols2=c2,
                    csf_scratch_mode=csf_scratch_mode,
                    pool_flags=LAYER_FLAG_GLOBAL_POOL if self.global_pool else 0,
                    reserved_spares=self.elastic_reserved_spares,
                    warm_order_ptr=warm_order_ptr,
                )
            )

        if self.global_pool:
            for slot_owner_t, layer_maps in owner_group_tensors.values():
                validate_shared_pool_slot_ownership(layer_maps, slot_owner_t)
            self.global_total_slots = max_pool_slots
        self.layer_descs = persistent_copy(torch.tensor(list(packed), dtype=torch.uint8, device=self.device))
        header_init = bytearray(hdr_bytes)
        struct.pack_into("<III", header_init, 0, 0, 0, queue_capacity - 1)
        struct.pack_into(
            "<III",
            header_init,
            QUEUE_HEADER_GLOBAL_CURSOR_OFFSET,
            0,
            1 if self.global_pool else 0,
            self.global_total_slots,
        )
        self.queue_header = persistent_copy(torch.tensor(list(header_init), dtype=torch.uint8, device=self.device))
        self.queue_ring = persistent_zeros((queue_capacity * req_bytes,), dtype=torch.uint8, device=self.device)
        self.predictor_bindings: list[PredictorLayerBinding] = []
        self._initial_scores_cpu: list[torch.Tensor | None] = []
        self._protect_initial_residents: bool = False
        # Omit self.layer_descs: it stores 64-bit host/HBM/table pointers that export_core must scan.
        for tensor in (self.queue_header, self.queue_ring, self.control_region.device_view):
            record_numeric_tensor(tensor)

    def _initial_born_tensor(self, tier: Any, *, birth_step: int = 0) -> torch.Tensor:
        # Bit 31 (0x80000000) marks initially resident movable experts born at birth_step.
        resident = tier.live_slot_map[:tier.rows] >= 0
        born_val = int(struct.unpack("<i", struct.pack("<I", 0x80000000 | (int(birth_step) & 0x7FFFFFFF)))[0])
        return torch.where(
            resident,
            torch.full((tier.rows,), born_val, dtype=torch.int32, device=self.device),
            torch.zeros((tier.rows,), dtype=torch.int32, device=self.device),
        )

    def _initial_last_seen_tensor(self, tier: Any, *, init_clock: int = 0) -> torch.Tensor:
        if init_clock <= 0:
            return torch.zeros((tier.rows,), dtype=torch.int32, device=self.device)
        resident = tier.live_slot_map[:tier.rows] >= 0
        return torch.where(
            resident,
            torch.full((tier.rows,), int(init_clock), dtype=torch.int32, device=self.device),
            torch.zeros((tier.rows,), dtype=torch.int32, device=self.device),
        )

    def attach_predictors(
        self,
        config: PredictorConfig | None = None,
        *,
        min_resident_slots: int = 1,
        initial_scores: list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None = None,
        protect_initial_residents: bool = False,
    ) -> tuple[PredictorLayerBinding, ...]:
        """Allocate per-layer GPU predictor tables and bind them to each MegaMoeDynamicHostTier."""
        if self.predictor_bindings:
            raise RuntimeError("predictors have already been attached to this mover runtime")
        if type(min_resident_slots) is not int or min_resident_slots < 0:
            raise ValueError(f"min_resident_slots must be a nonnegative int, got {min_resident_slots}")
        if initial_scores is not None and len(initial_scores) != len(self.layers):
            raise ValueError(
                f"initial_scores length ({len(initial_scores)}) must match dynamic layers ({len(self.layers)})"
            )
        cfg = PredictorConfig() if config is None else config
        bindings = []
        init_clock = max(1, cfg.cooldown_steps, cfg.min_age_steps, cfg.interval_steps)
        birth_step = init_clock if protect_initial_residents else 0
        last_seen_step = init_clock if protect_initial_residents else 0
        self._protect_initial_residents = bool(protect_initial_residents)
        self._initial_scores_cpu = []
        for layer_idx, (tier, _) in enumerate(self.layers):
            if tier.experts > 1024:
                raise ValueError(f"inline GPU predictor supports up to 1024 experts, got {tier.experts}")
            init_sc = None if initial_scores is None else initial_scores[layer_idx]
            if init_sc is not None:
                sc_cpu = init_sc.detach().cpu().to(dtype=torch.int32).contiguous()[: tier.rows].clone()
                if sc_cpu.numel() != tier.rows:
                    raise ValueError(
                        f"initial_scores[{layer_idx}] requires {tier.rows} elements, got {sc_cpu.numel()}"
                    )
                self._initial_scores_cpu.append(sc_cpu)
                scores = persistent_copy(sc_cpu.to(device=self.device))
            else:
                self._initial_scores_cpu.append(None)
                scores = persistent_zeros((tier.rows,), dtype=torch.int32, device=self.device)
            last_seen = persistent_copy(self._initial_last_seen_tensor(tier, init_clock=last_seen_step))
            born = persistent_copy(self._initial_born_tensor(tier, birth_step=birth_step))
            cooldown = persistent_zeros((tier.rows,), dtype=torch.int32, device=self.device)
            cur_resident = int((tier.live_slot_map[:tier.rows] >= 0).sum().item())
            packed_state = pack_predictor_layer_state(
                scores_ptr=int(scores.data_ptr()),
                last_seen_ptr=int(last_seen.data_ptr()),
                born_ptr=int(born.data_ptr()),
                cooldown_ptr=int(cooldown.data_ptr()),
                init_clock=init_clock,
                layer_idx=layer_idx,
                config=cfg,
                num_host_experts=int(tier.rows),
                global_pool=self.global_pool,
                cur_resident_slots=cur_resident,
                min_resident_slots=min_resident_slots,
            )
            state = persistent_copy(torch.tensor(list(packed_state), dtype=torch.uint8, device=self.device))
            # Bind predictor_state pointer inside LayerMoverDesc[layer_idx] at byte offset 136
            # so the persistent worker can run predictor scoring off the compute stream.
            desc_off = layer_idx * LAYER_DESC_BYTES + LAYER_DESC_PREDICTOR_OFFSET
            self.layer_descs[desc_off:desc_off + 8].copy_(
                torch.tensor(list(struct.pack("<Q", int(state.data_ptr()))), dtype=torch.uint8, device=self.device)
            )
            # Omit state: it stores 64-bit pointers to scores, last_seen, born, and cooldown.
            for tensor in (scores, last_seen, born, cooldown):
                record_numeric_tensor(tensor)
            binding = PredictorLayerBinding(
                layer_idx=layer_idx,
                state=state,
                scores=scores,
                last_seen=last_seen,
                born=born,
                cooldown=cooldown,
                queue_header=self.queue_header,
                queue_ring=self.queue_ring,
                metrics_ptr=self.metrics_ptr,
                metrics_count=self.METRICS_COUNT,
            )
            tier.predictor_binding = binding
            bindings.append(binding)
        self.predictor_bindings = bindings
        return tuple(bindings)

    def enqueue_swap(self, layer_idx: int, expert_in: int, victim_expert: int = -1) -> None:
        self.binding.launch_enqueue_swap(
            self.queue_header, self.queue_ring, int(layer_idx), int(expert_in), int(victim_expert)
        )

    def enqueue_swap_batch(
        self, layers: torch.Tensor, experts_in: torch.Tensor, victims: torch.Tensor
    ) -> None:
        self.binding.launch_enqueue_swap_batch(
            self.queue_header, self.queue_ring, layers, experts_in, victims
        )

    def launch_worker(self, *, stream_handle: int = 0) -> None:
        self.binding.launch_persistent_mover(
            self.layer_descs,
            len(self.layers),
            self.queue_header,
            self.queue_ring,
            self.stop_flag_ptr,
            self.metrics_ptr,
            self.METRICS_COUNT,
            self.worker_sm_count,
            int(stream_handle),
        )

    def capture_worker_graph(
        self,
        *,
        name: str = "sm103_expert_mover",
        retain_graphs: bool = True,
        stream=None,
    ) -> PersistentWorker:
        """Capture the persistent mover kernel into a dedicated CUDA graph without executing it."""
        graph = torch.cuda.CUDAGraph(keep_graph=True) if retain_graphs else capture_graph(retain_graphs=False)
        capture_stream = torch.cuda.Stream(device=self.device) if stream is None else stream
        with torch.cuda.device(self.device), torch.cuda.stream(capture_stream):
            with torch.cuda.graph(graph, pool=self.storage.graph_pool, stream=capture_stream):
                self.launch_worker(stream_handle=int(capture_stream.cuda_stream))
        if retain_graphs:
            record_export_graph(graph, self.storage, owners=(self,))
        return build_persistent_worker(
            name=name,
            graph=graph,
            worker_sm_count=self.worker_sm_count,
            control_buffer_name=self.control_buffer_name,
            metrics_count=self.METRICS_COUNT,
        )

    def read_metrics(self) -> MoverMetrics:
        raw = bytes(self.control_region.host_view[self.METRICS_OFFSET:self.METRICS_OFFSET + self.METRICS_COUNT * 8].tolist())
        return decode_mover_metrics(raw)

    def reset_metrics(self) -> None:
        self.control_region.host_view[self.METRICS_OFFSET:self.METRICS_OFFSET + self.METRICS_COUNT * 8].zero_()

    def reset_runtime_state(self) -> None:
        """Reset mutable queue, epoch, predictor, and metric state after preparation warmup."""
        header_init = bytearray(self.binding.queue_header_bytes())
        struct.pack_into("<III", header_init, 0, 0, 0, self.queue_capacity - 1)
        struct.pack_into(
            "<III",
            header_init,
            QUEUE_HEADER_GLOBAL_CURSOR_OFFSET,
            0,
            1 if self.global_pool else 0,
            self.global_total_slots,
        )
        self.queue_header.copy_(torch.tensor(list(header_init), dtype=torch.uint8, device=self.device))
        self.queue_ring.zero_()
        self.control_region.host_view.zero_()
        for tier, _ in self.layers:
            tier.layer_epoch.zero_()
        if self.predictor_bindings:
            for layer_idx, ((tier, _), binding) in enumerate(zip(self.layers, self.predictor_bindings, strict=True)):
                # Restore step_clock at [32:36] and last_enqueue_step = 0 at [36:40] from
                # (min_age_steps, interval_steps, cooldown_steps) at [52:64].
                min_age_steps, interval_steps, cooldown_steps = struct.unpack_from(
                    "<3I", bytes(binding.state[52:64].cpu().tolist()), 0
                )
                init_clock = max(1, cooldown_steps, min_age_steps, interval_steps)
                birth_step = init_clock if self._protect_initial_residents else 0
                last_seen_step = init_clock if self._protect_initial_residents else 0
                init_sc = (
                    self._initial_scores_cpu[layer_idx]
                    if layer_idx < len(self._initial_scores_cpu)
                    else None
                )
                if init_sc is not None:
                    binding.scores.copy_(init_sc.to(device=self.device))
                else:
                    binding.scores.zero_()
                binding.last_seen.copy_(self._initial_last_seen_tensor(tier, init_clock=last_seen_step))
                binding.born.copy_(self._initial_born_tensor(tier, birth_step=birth_step))
                binding.cooldown.zero_()
                binding.state[32:40].copy_(
                    torch.tensor(list(struct.pack("<2I", init_clock, 0)), dtype=torch.uint8, device=self.device)
                )
                if self.global_pool:
                    # Clear cached victim keys [80:112], refresh cur_resident_slots [112:116], keep min_resident_slots [116:120].
                    cur_resident = int((tier.live_slot_map[:tier.rows] >= 0).sum().item())
                    binding.state[PREDICTOR_STATE_BEST_VIC_OFFSET:PREDICTOR_STATE_CUR_SLOTS_OFFSET].fill_(0xFF)
                    binding.state[PREDICTOR_STATE_CUR_SLOTS_OFFSET:PREDICTOR_STATE_MIN_SLOTS_OFFSET].copy_(
                        torch.tensor(list(struct.pack("<I", cur_resident)), dtype=torch.uint8, device=self.device)
                    )
                    binding.state[PREDICTOR_STATE_TAIL_OFFSET:PREDICTOR_STATE_BYTES].zero_()
        torch.cuda.synchronize(self.device)

    def reset_stop_flag(self) -> None:
        self.binding.store_stop_flag_release(self.stop_flag_ptr, 0)

    def signal_stop(self) -> None:
        self.binding.store_stop_flag_release(self.stop_flag_ptr, 1)

    def close(self) -> None:
        if not self.control_region.closed:
            self.control_region.close()
