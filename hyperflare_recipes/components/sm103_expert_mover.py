# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation owner, inline on-GPU predictor state, and persistent graph builder for the SM103 GPU expert mover."""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass, fields
from pathlib import Path
import struct
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch

from hyperflare_recipes.components.handle_registry import WeakHandleRegistry
from hyperflare_recipes.components.sm103_mover_kernel import prepare as prepare_mover
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.runtime_core import capture_graph, record_export_graph
from ignition.preparation.tensor_metadata import record_numeric_tensor

if TYPE_CHECKING:
    from typing import Any

    from ignition.preparation.execution import PersistentWorker

LAYER_DESC_BYTES = 192
LAYER_DESC_PREDICTOR_OFFSET = 136
QUEUE_HEADER_BYTES = 270784
QUEUE_REQUEST_BYTES = 16
PREDICTOR_STATE_BYTES = 128
SCALAR_SWAP_DESC_BYTES = 48

_MOVER_BINDINGS: WeakHandleRegistry[object] = WeakHandleRegistry("SM103 mover binding")


def register_mover_binding(binding: object) -> int:
    return _MOVER_BINDINGS.register(binding, deduplicate=True)


def release_mover_binding(handle: int) -> None:
    _MOVER_BINDINGS.release(handle)


def resolve_mover_binding(handle: int):
    return _MOVER_BINDINGS.resolve(handle)


_resolve_mover_binding = resolve_mover_binding


@torch.library.custom_op(
    "flare::kuiper_dynamic_dispatch",
    mutates_args=("layer_epoch", "queue_header", "t1_ids", "t1_w", "t3_ids", "t3_w"),
)
def kuiper_dynamic_dispatch(
    ids: torch.Tensor,
    route_w: torch.Tensor,
    global_to_r0_map: torch.Tensor,
    live_slot_map: torch.Tensor,
    layer_epoch: torch.Tensor,
    queue_header: torch.Tensor,
    t1_ids: torch.Tensor,
    t1_w: torch.Tensor,
    t3_ids: torch.Tensor,
    t3_w: torch.Tensor,
    layer_idx: int,
    max_predict_rows: int,
    binding_handle: int,
) -> None:
    _resolve_mover_binding(binding_handle).launch_kuiper_dynamic_dispatch(
        ids,
        route_w,
        global_to_r0_map,
        live_slot_map,
        layer_epoch,
        queue_header,
        t1_ids,
        t1_w,
        t3_ids,
        t3_w,
        int(layer_idx),
        int(max_predict_rows),
    )


@kuiper_dynamic_dispatch.register_fake
def _fake_kuiper_dynamic_dispatch(
    ids,
    route_w,
    global_to_r0_map,
    live_slot_map,
    layer_epoch,
    queue_header,
    t1_ids,
    t1_w,
    t3_ids,
    t3_w,
    layer_idx,
    max_predict_rows,
    binding_handle,
) -> None:
    pass


@torch.library.custom_op("flare::kuiper_epoch_exit", mutates_args=("layer_epoch",))
def kuiper_epoch_exit(
    dependency: torch.Tensor,
    layer_epoch: torch.Tensor,
    binding_handle: int,
) -> None:
    del dependency
    _resolve_mover_binding(binding_handle).launch_kuiper_epoch_exit(layer_epoch)


@kuiper_epoch_exit.register_fake
def _fake_kuiper_epoch_exit(dependency, layer_epoch, binding_handle) -> None:
    pass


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


def pack_scalar_swap_desc(
    *,
    host_scalars_ptr: int,
    hbm_output1_scale_ptr: int,
    hbm_output1_gate_scale_ptr: int,
    hbm_output2_scale_ptr: int,
    hbm_gate_alpha_ptr: int,
) -> bytes:
    """Pack one 48-byte ScalarSwapDesc for per-slot NVFP4 scalar updates during raw 1D TMA swap."""
    return struct.pack(
        "<6Q",
        int(host_scalars_ptr),
        int(hbm_output1_scale_ptr),
        int(hbm_output1_gate_scale_ptr),
        int(hbm_output2_scale_ptr),
        int(hbm_gate_alpha_ptr),
        0,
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
    scalar_swap_desc_ptr: int = 0,
) -> bytes:
    """Pack one 192-byte LayerMoverDesc matching mover_kernels.cu."""
    entry = struct.pack(
        "<4Q4Q4Q3Q4IQ2Q4I2Q",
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
        scalar_swap_desc_ptr,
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
) -> bytes:
    """Pack one 128-byte PredictorLayerState matching mover_kernels.cu."""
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
    return raw + b"\x00" * (PREDICTOR_STATE_BYTES - len(raw))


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

    Populates the mapped-host counter metadata (``metrics_buffer``, ``metrics_offset``,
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
    host_metrics_off = None
    for idx, region in enumerate(getattr(storage, "host_regions", ())):
        if not region.closed and region.address <= ctrl_addr < region.address + region.extent:
            host_alloc_name = f"host-{idx}"
            host_metrics_off = (ctrl_addr - region.address) + metrics_offset
            break
    if host_alloc_name is None or host_metrics_off is None:
        return None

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


@runtime_checkable
class DynamicHostTierProtocol(Protocol):
    """Explicit contract for dynamic host-tier objects passed to ``SM103ExpertMoverRuntime``."""

    live_slot_map: torch.Tensor
    slot_owner: torch.Tensor
    layer_epoch: torch.Tensor
    plane_row_bytes: tuple[int, ...]

    @property
    def device_views(self) -> tuple[torch.Tensor | None, ...]: ...

    @property
    def experts(self) -> int: ...

    @property
    def hbm_slots(self) -> int: ...

    @property
    def rows(self) -> int: ...


@runtime_checkable
class ScalarHostTierProtocol(Protocol):
    """Optional contract for dynamic host tiers carrying per-expert NVFP4 scalar rows."""

    host_scalars: torch.Tensor | None


@runtime_checkable
class MoverBindableTierProtocol(Protocol):
    """Optional contract for dynamic host tiers that record their bound mover runtime handle."""

    def bind_mover(self, dense_layer_idx: int, binding_handle: int, queue_header: torch.Tensor) -> None: ...


@runtime_checkable
class GateUpDownHbmWeightsProtocol(Protocol):
    """HBM weight bundle exposing ``gate_up`` and ``down`` 2-tensor plane tuples."""

    gate_up: tuple[torch.Tensor, torch.Tensor]
    down: tuple[torch.Tensor, torch.Tensor]


@runtime_checkable
class TrtllmNvfp4HbmWeightsProtocol(Protocol):
    """HBM TRT-LLM NVFP4 weight bundle exposing 4 weight/scale planes and 4 per-expert scalar vectors."""

    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    output1_scale: torch.Tensor
    output1_gate_scale: torch.Tensor
    output2_scale: torch.Tensor
    gate_alpha: torch.Tensor


@dataclass(frozen=True)
class MoverHbmPlaneAdapter:
    """Normalized HBM weight plane and optional scalar descriptors for ``SM103ExpertMoverRuntime``."""

    planes: tuple[torch.Tensor | None, ...]
    w13_scale_hbm: torch.Tensor | None = None
    w2_scale_hbm: torch.Tensor | None = None
    scalar_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def adapt_mover_hbm_weights(hbm_weights: Any) -> MoverHbmPlaneAdapter:
    """Adapt an HBM expert weight container or raw plane tuple into a validated ``MoverHbmPlaneAdapter``."""
    if isinstance(hbm_weights, MoverHbmPlaneAdapter):
        return hbm_weights
    if isinstance(hbm_weights, GateUpDownHbmWeightsProtocol):
        return MoverHbmPlaneAdapter(planes=(*hbm_weights.gate_up, *hbm_weights.down))
    if isinstance(hbm_weights, TrtllmNvfp4HbmWeightsProtocol):
        return MoverHbmPlaneAdapter(
            planes=(hbm_weights.w13, hbm_weights.w13_scale, hbm_weights.w2, hbm_weights.w2_scale),
            scalar_tensors=(
                hbm_weights.output1_scale,
                hbm_weights.output1_gate_scale,
                hbm_weights.output2_scale,
                hbm_weights.gate_alpha,
            ),
        )
    if isinstance(hbm_weights, (tuple, list)):
        raw_planes = tuple(hbm_weights)
        if len(raw_planes) == 6:
            return MoverHbmPlaneAdapter(
                planes=raw_planes[:4],
                w13_scale_hbm=raw_planes[4],
                w2_scale_hbm=raw_planes[5],
            )
        if len(raw_planes) == 4:
            return MoverHbmPlaneAdapter(planes=raw_planes)
        raise ValueError(f"raw HBM plane tuple must have length 4 or 6, got {len(raw_planes)}")
    raise TypeError(
        f"unsupported HBM weights type {type(hbm_weights).__name__} for SM103ExpertMoverRuntime; "
        "expected GateUpDownHbmWeightsProtocol, TrtllmNvfp4HbmWeightsProtocol, MoverHbmPlaneAdapter, or 4/6-tuple"
    )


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

    def __init__(
        self,
        layers: list[tuple[Any, Any]] | tuple[tuple[Any, Any], ...],
        *,
        storage,
        kernel_cache: Path,
        worker_sm_count: int = 8,
        queue_capacity: int = 1024,
        control_buffer_name: str = "sm103_mover_control",
    ):
        layers = tuple(layers)
        if not layers:
            raise ValueError("SM103ExpertMoverRuntime requires at least one dynamic layer")
        if type(worker_sm_count) is not int or worker_sm_count <= 0:
            raise ValueError("worker_sm_count must be a positive integer")
        if type(queue_capacity) is not int or queue_capacity < 16 or (queue_capacity & (queue_capacity - 1)) != 0:
            raise ValueError("queue_capacity must be a power of two >= 16")
        if not isinstance(control_buffer_name, str) or not control_buffer_name.strip():
            raise ValueError("control_buffer_name must be a nonempty string")

        self.layers = layers
        self.storage = storage
        self.device = torch.device("cuda", storage.device)
        self.worker_sm_count = worker_sm_count
        self.queue_capacity = queue_capacity
        self.control_buffer_name = control_buffer_name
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
        self.metrics_ptr = self.stop_flag_ptr + self.METRICS_OFFSET

        # Validate dynamic host tiers and adapt HBM plane/scalar descriptors deterministically.
        self.binding_handle: int | None = None
        adapted_layers: list[tuple[DynamicHostTierProtocol, MoverHbmPlaneAdapter]] = []
        max_scratch_csf = 0
        for tier, hbm_weights in layers:
            if not isinstance(tier, DynamicHostTierProtocol):
                raise TypeError(
                    f"SM103ExpertMoverRuntime requires DynamicHostTierProtocol layers, got {type(tier).__name__}"
                )
            adapted = adapt_mover_hbm_weights(hbm_weights)
            adapted_layers.append((tier, adapted))
            if (
                len(adapted.planes) == 4
                and adapted.planes[3] is None
                and adapted.w13_scale_hbm is not None
                and len(tier.plane_row_bytes) >= 4
            ):
                max_scratch_csf = max(max_scratch_csf, int(tier.plane_row_bytes[3]))
        self.csf_swap_scratch = (
            persistent_zeros((1, max_scratch_csf), dtype=torch.uint8, device=self.device)
            if max_scratch_csf > 0
            else None
        )
        if self.csf_swap_scratch is not None:
            record_numeric_tensor(self.csf_swap_scratch)

        # Pack optional per-layer ScalarSwapDesc entries for NVFP4 models with per-expert HBM scalars.
        scalar_descs_bytes = bytearray()
        scalar_layer_indices: dict[int, int] = {}
        for l_idx, (tier, adapted) in enumerate(adapted_layers):
            if isinstance(tier, ScalarHostTierProtocol) and tier.host_scalars is not None:
                if adapted.scalar_tensors is None:
                    raise TypeError(
                        f"layer {l_idx}: tier defines host_scalars but HBM weights do not expose "
                        "TrtllmNvfp4HbmWeightsProtocol scalar tensors"
                    )
                o1, o1g, o2, ga = adapted.scalar_tensors
                scalar_layer_indices[l_idx] = len(scalar_descs_bytes)
                scalar_descs_bytes.extend(
                    pack_scalar_swap_desc(
                        host_scalars_ptr=int(tier.host_scalars.data_ptr()),
                        hbm_output1_scale_ptr=int(o1.data_ptr()),
                        hbm_output1_gate_scale_ptr=int(o1g.data_ptr()),
                        hbm_output2_scale_ptr=int(o2.data_ptr()),
                        hbm_gate_alpha_ptr=int(ga.data_ptr()),
                    )
                )
        self.scalar_swap_descs = (
            persistent_copy(torch.tensor(list(scalar_descs_bytes), dtype=torch.uint8, device=self.device))
            if scalar_descs_bytes
            else None
        )
        scalar_base_ptr = int(self.scalar_swap_descs.data_ptr()) if self.scalar_swap_descs is not None else 0

        # Pack immutable per-layer descriptors into persistent HBM storage.
        packed = bytearray()
        for l_idx, (tier, adapted) in enumerate(adapted_layers):
            hbm_planes = adapted.planes
            w13_scale_hbm = adapted.w13_scale_hbm
            w2_scale_hbm = adapted.w2_scale_hbm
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
                    scalar_swap_desc_ptr=(scalar_base_ptr + scalar_layer_indices[l_idx]) if l_idx in scalar_layer_indices else 0,
                )
            )

        self.layer_descs = persistent_copy(torch.tensor(list(packed), dtype=torch.uint8, device=self.device))
        header_init = bytearray(hdr_bytes)
        struct.pack_into("<III", header_init, 0, 0, 0, queue_capacity - 1)
        self.queue_header = persistent_copy(torch.tensor(list(header_init), dtype=torch.uint8, device=self.device))
        self.queue_ring = persistent_zeros((queue_capacity * req_bytes,), dtype=torch.uint8, device=self.device)
        self.predictor_bindings: list[PredictorLayerBinding] = []
        # Omit self.layer_descs and self.scalar_swap_descs: both store 64-bit host/HBM/table
        # pointers that export_core must scan and relocate.
        self.binding_handle = register_mover_binding(self.binding)
        for l_idx, (tier, _) in enumerate(adapted_layers):
            if isinstance(tier, MoverBindableTierProtocol):
                tier.bind_mover(l_idx, self.binding_handle, self.queue_header)
        for tensor in (self.queue_header, self.queue_ring, self.control_region.device_view):
            record_numeric_tensor(tensor)

    def _initial_born_tensor(self, tier: Any) -> torch.Tensor:
        # Bit 31 (0x80000000 == -2**31 in int32) marks initially resident movable experts born at step 0.
        resident = tier.live_slot_map[:tier.rows] >= 0
        return torch.where(
            resident,
            torch.full((tier.rows,), -(1 << 31), dtype=torch.int32, device=self.device),
            torch.zeros((tier.rows,), dtype=torch.int32, device=self.device),
        )

    def attach_predictors(self, config: PredictorConfig | None = None) -> tuple[PredictorLayerBinding, ...]:
        """Allocate per-layer GPU predictor tables and bind them to each MegaMoeDynamicHostTier."""
        if self.predictor_bindings:
            raise RuntimeError("predictors have already been attached to this mover runtime")
        cfg = PredictorConfig() if config is None else config
        bindings = []
        init_clock = max(1, cfg.cooldown_steps, cfg.min_age_steps, cfg.interval_steps)
        for layer_idx, (tier, _) in enumerate(self.layers):
            if tier.experts > 1024:
                raise ValueError(f"inline GPU predictor supports up to 1024 experts, got {tier.experts}")
            scores = persistent_zeros((tier.rows,), dtype=torch.int32, device=self.device)
            last_seen = persistent_zeros((tier.rows,), dtype=torch.int32, device=self.device)
            born = persistent_copy(self._initial_born_tensor(tier))
            cooldown = persistent_zeros((tier.rows,), dtype=torch.int32, device=self.device)
            packed_state = pack_predictor_layer_state(
                scores_ptr=int(scores.data_ptr()),
                last_seen_ptr=int(last_seen.data_ptr()),
                born_ptr=int(born.data_ptr()),
                cooldown_ptr=int(cooldown.data_ptr()),
                init_clock=init_clock,
                layer_idx=layer_idx,
                config=cfg,
                num_host_experts=int(tier.rows),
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
        self, *, name: str = "sm103_expert_mover", retain_graphs: bool = True, stream=None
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
        self.queue_header.copy_(torch.tensor(list(header_init), dtype=torch.uint8, device=self.device))
        self.queue_ring.zero_()
        self.control_region.host_view.zero_()
        for tier, _ in self.layers:
            tier.layer_epoch.zero_()
        if self.predictor_bindings:
            for (tier, _), binding in zip(self.layers, self.predictor_bindings, strict=True):
                binding.scores.zero_()
                binding.last_seen.zero_()
                binding.born.copy_(self._initial_born_tensor(tier))
                binding.cooldown.zero_()
                # Restore step_clock at [32:36] and last_enqueue_step = 0 at [36:40] from
                # (min_age_steps, interval_steps, cooldown_steps) at [52:64].
                min_age_steps, interval_steps, cooldown_steps = struct.unpack_from(
                    "<3I", bytes(binding.state[52:64].cpu().tolist()), 0
                )
                init_clock = max(1, cooldown_steps, min_age_steps, interval_steps)
                binding.state[32:40].copy_(
                    torch.tensor(list(struct.pack("<2I", init_clock, 0)), dtype=torch.uint8, device=self.device)
                )
        torch.cuda.synchronize(self.device)

    def reset_stop_flag(self) -> None:
        self.binding.store_stop_flag_release(self.stop_flag_ptr, 0)

    def signal_stop(self) -> None:
        self.binding.store_stop_flag_release(self.stop_flag_ptr, 1)

    def close(self) -> None:
        if self.binding_handle is not None:
            release_mover_binding(self.binding_handle)
            self.binding_handle = None
        if not self.control_region.closed:
            self.control_region.close()
