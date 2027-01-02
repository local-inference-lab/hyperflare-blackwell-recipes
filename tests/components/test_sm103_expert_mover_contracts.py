# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract checks for the SM103 GPU expert mover, predictor state, and dynamic tier."""

from dataclasses import dataclass
from pathlib import Path
import struct
import tomllib
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from hyperflare_recipes.components.megamoe import (
    CONTRACT as MEGAMOE_CONTRACT,
    MegaMoeGeometry,
    MegaMoeQuery,
)
from hyperflare_recipes.components.megamoe_staging import (
    CONTRACT as STAGE_CONTRACT,
    StageQuery,
)
from hyperflare_recipes.components.megamoe_tiers import MegaMoeDynamicHostTier
from hyperflare_recipes.components.sm103_expert_mover import (
    LAYER_DESC_BYTES,
    LAYER_DESC_PREDICTOR_OFFSET,
    LAYER_FLAG_GLOBAL_POOL,
    PREDICTOR_STATE_BEST_VIC_OFFSET,
    PREDICTOR_STATE_BYTES,
    PREDICTOR_STATE_CUR_SLOTS_OFFSET,
    PREDICTOR_STATE_MIN_SLOTS_OFFSET,
    QUEUE_HEADER_BYTES,
    QUEUE_REQUEST_BYTES,
    MoverMetrics,
    PredictorConfig,
    SM103ExpertMoverRuntime,
    attach_worker_metrics_to_export_manifest,
    build_persistent_worker,
    decode_mover_metrics,
    pack_global_slot_owner,
    pack_layer_mover_desc,
    pack_predictor_layer_state,
    query_green_context_compute_sms,
    unpack_global_slot_owner,
)
from hyperflare_recipes.components.sm103_shadow_lookahead import (
    ShadowLookaheadConfig,
    fit_residual_ridge_shadow_head,
)


def test_predictor_config_defaults_and_validation():
    default = PredictorConfig()
    assert default == PredictorConfig(
        decay_shift=6,
        promote_threshold=256,
        min_age_steps=64,
        interval_steps=8,
        cooldown_steps=16,
        max_enqueues=1,
        max_predict_rows=128,
    )
    assert PredictorConfig(
        decay_shift=0,
        promote_threshold=1,
        min_age_steps=0,
        interval_steps=1,
        cooldown_steps=1,
        max_enqueues=0,
        max_predict_rows=1,
    ).max_enqueues == 0
    assert PredictorConfig(decay_shift=30, min_age_steps=(1 << 31) - 1, max_enqueues=4).decay_shift == 30

    for kwargs in (
        {"decay_shift": -1},
        {"decay_shift": 31},
        {"decay_shift": True},
        {"promote_threshold": 0},
        {"promote_threshold": -8},
        {"min_age_steps": -1},
        {"min_age_steps": 1 << 31},
        {"interval_steps": 0},
        {"cooldown_steps": 0},
        {"max_enqueues": -1},
        {"max_enqueues": 5},
        {"max_predict_rows": 0},
        {"max_predict_rows": 128.0},
        {"max_score_multiplier": -1},
        {"max_score_multiplier": 1025},
        {"max_score_multiplier": True},
    ):
        with pytest.raises(ValueError):
            PredictorConfig(**kwargs)


def test_mover_metrics_decoding_and_hit_rate():
    empty = decode_mover_metrics(bytes(SM103ExpertMoverRuntime.METRICS_COUNT * 8))
    assert empty == MoverMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0)
    assert empty.hit_rate == 0.0

    last_packed = (17 << 32) | 383
    raw = struct.pack("<8Q", 42, 800_000_000, 3, 9, last_packed, 750, 250, 14)
    decoded = decode_mover_metrics(raw)
    assert decoded == MoverMetrics(
        swaps_completed=42,
        bytes_copied=800_000_000,
        rcu_waits=3,
        skipped_already_resident=9,
        last_layer=17,
        last_expert=383,
        predict_hits=750,
        predict_misses=250,
        predict_enqueues=14,
    )
    assert decoded.hit_rate == pytest.approx(0.75)

    with pytest.raises(ValueError, match="metric bytes"):
        decode_mover_metrics(b"\x00" * 40)


def test_binary_descriptor_and_predictor_state_layouts():
    assert LAYER_DESC_BYTES == 256
    assert LAYER_DESC_PREDICTOR_OFFSET == 136
    assert QUEUE_HEADER_BYTES == 270784
    assert QUEUE_REQUEST_BYTES == 16
    assert PREDICTOR_STATE_BYTES == 128

    desc = pack_layer_mover_desc(
        host_plane_ptrs=(0x1000, 0x2000, 0x3000, 0x4000),
        hbm_plane_ptrs=(0x5000, 0x6000, 0x7000, 0x8000),
        plane_row_bytes=(12582912, 786432, 6291456, 393216),
        live_slot_map_ptr=0x9000,
        slot_owner_ptr=0xA000,
        layer_epoch_ptr=0xB000,
        num_experts=384,
        num_hbm_slots=290,
        num_host_experts=320,
        victim_cursor=5,
        predictor_state_ptr=0xC000,
    )
    assert len(desc) == LAYER_DESC_BYTES
    unpacked = struct.unpack_from("<4Q4Q4Q3Q4IQ", desc, 0)
    assert unpacked[:4] == (0x1000, 0x2000, 0x3000, 0x4000)
    assert unpacked[4:8] == (0x5000, 0x6000, 0x7000, 0x8000)
    assert unpacked[8:12] == (12582912, 786432, 6291456, 393216)
    assert unpacked[12:15] == (0x9000, 0xA000, 0xB000)
    assert unpacked[15:19] == (384, 290, 5, 320)
    assert unpacked[19] == 0xC000
    assert struct.unpack_from("<Q", desc, LAYER_DESC_PREDICTOR_OFFSET) == (0xC000,)
    assert desc[LAYER_DESC_PREDICTOR_OFFSET + 8:] == b"\x00" * (LAYER_DESC_BYTES - LAYER_DESC_PREDICTOR_OFFSET - 8)

    cfg = PredictorConfig(
        decay_shift=5,
        promote_threshold=512,
        min_age_steps=32,
        interval_steps=4,
        cooldown_steps=12,
        max_enqueues=2,
        max_predict_rows=64,
    )
    state = pack_predictor_layer_state(
        scores_ptr=0x1100,
        last_seen_ptr=0x2200,
        born_ptr=0x3300,
        cooldown_ptr=0x4400,
        init_clock=32,
        layer_idx=7,
        config=cfg,
        num_host_experts=320,
    )
    assert len(state) == PREDICTOR_STATE_BYTES
    assert struct.unpack_from("<4Q", state, 0) == (0x1100, 0x2200, 0x3300, 0x4400)
    # Offsets [32:40] and [52:64] are read and restored by reset_runtime_state().
    assert struct.unpack_from("<2I", state, 32) == (32, 0)
    assert struct.unpack_from("<3I", state, 52) == (32, 4, 12)
    assert struct.unpack_from("<12I", state, 32) == (32, 0, 7, 5, 512, 32, 4, 12, 2, 64, 320, 16)
    assert state[80:] == b"\x00" * (PREDICTOR_STATE_BYTES - 80)

    tinylfu_state = pack_predictor_layer_state(
        scores_ptr=0x1100,
        last_seen_ptr=0x2200,
        born_ptr=0x3300,
        cooldown_ptr=0x4400,
        init_clock=32,
        layer_idx=7,
        config=PredictorConfig(max_score_multiplier=0),
        num_host_experts=320,
    )
    assert struct.unpack_from("<I", tinylfu_state, 76) == (0,)
    with pytest.raises(ValueError, match="max_score_multiplier"):
        PredictorConfig(max_score_multiplier=-1)


def test_persistent_worker_descriptor_contracts_and_proto_schema():
    @dataclass(frozen=True)
    class _CoreWorkerFiveFields:
        name: str
        graph: Any
        worker_sm_count: int
        stop_flag_buffer: str
        stop_flag_offset: int = 0

    @dataclass(frozen=True)
    class _CoreWorkerEightFields:
        name: str
        graph: Any
        worker_sm_count: int
        stop_flag_buffer: str
        stop_flag_offset: int = 0
        metrics_buffer: str = ""
        metrics_offset: int = 0
        metrics_count: int = 0

    sentinel_graph = object()
    w5 = build_persistent_worker(
        name="sm103_expert_mover",
        graph=sentinel_graph,
        worker_sm_count=8,
        control_buffer_name="sm103_mover_control",
        worker_cls=_CoreWorkerFiveFields,
    )
    assert w5 == _CoreWorkerFiveFields(
        name="sm103_expert_mover",
        graph=sentinel_graph,
        worker_sm_count=8,
        stop_flag_buffer="sm103_mover_control",
        stop_flag_offset=0,
    )

    w8 = build_persistent_worker(
        name="sm103_expert_mover",
        graph=sentinel_graph,
        worker_sm_count=8,
        control_buffer_name="sm103_mover_control",
        worker_cls=_CoreWorkerEightFields,
    )
    assert w8 == _CoreWorkerEightFields(
        name="sm103_expert_mover",
        graph=sentinel_graph,
        worker_sm_count=8,
        stop_flag_buffer="sm103_mover_control",
        stop_flag_offset=0,
        metrics_buffer="sm103_mover_control",
        metrics_offset=8,
        metrics_count=8,
    )
    # Control layout places stop_flag at [0..4) and metrics u64[8] at [8..72) inside CONTROL_BYTES=128.
    assert w8.stop_flag_offset % 4 == 0
    assert w8.metrics_offset % 8 == 0
    assert w8.stop_flag_offset + 4 <= w8.metrics_offset
    assert w8.metrics_offset + w8.metrics_count * 8 <= SM103ExpertMoverRuntime.CONTROL_BYTES

    from ignition.preparation import execution as core_execution

    core_worker_cls = getattr(core_execution, "PersistentWorker", None)
    if core_worker_cls is not None:
        core_worker = build_persistent_worker(
            name="sm103_expert_mover",
            graph=sentinel_graph,
            worker_sm_count=8,
            control_buffer_name="sm103_mover_control",
        )
        assert isinstance(core_worker, core_worker_cls)
        assert core_worker.name == "sm103_expert_mover"
        assert core_worker.worker_sm_count == 8
        assert core_worker.stop_flag_buffer == "sm103_mover_control"
        assert core_worker.stop_flag_offset == 0

    from ignition.preparation import runtime_core_pb2

    pw_fields = {f.name: f.number for f in runtime_core_pb2.PersistentWorker.DESCRIPTOR.fields}
    assert pw_fields["worker_sm_count"] == 1
    assert pw_fields["graph"] == 2
    assert pw_fields["stop_flag"] == 3
    if "metrics" in pw_fields:
        assert pw_fields["metrics"] == 4
        assert pw_fields["metrics_count"] == 5
        execution = runtime_core_pb2.Execution(
            persistent_workers=[
                runtime_core_pb2.PersistentWorker(
                    worker_sm_count=8,
                    graph="sm103_expert_mover",
                    stop_flag=runtime_core_pb2.Reference(allocation="sm103_mover_control", offset=0),
                    metrics=runtime_core_pb2.Reference(allocation="sm103_mover_control", offset=8),
                    metrics_count=SM103ExpertMoverRuntime.METRICS_COUNT,
                )
            ]
        )
        restored = runtime_core_pb2.Execution()
        restored.ParseFromString(execution.SerializeToString())
        assert len(restored.persistent_workers) == 1
        worker = restored.persistent_workers[0]
        assert worker.graph == "sm103_expert_mover"
        assert worker.stop_flag.offset == 0
        assert worker.metrics.allocation == "sm103_mover_control"
        assert worker.metrics.offset == 8
        assert worker.metrics_count == 8


def test_runtime_and_green_context_argument_validation():
    for bad_sms in (0, -1, True, 8.0):
        with pytest.raises(ValueError, match="positive integer"):
            query_green_context_compute_sms(0, bad_sms)

    storage = SimpleNamespace(device=0)
    with pytest.raises(ValueError, match="at least one dynamic layer"):
        SM103ExpertMoverRuntime([], storage=storage, kernel_cache=Path("/tmp/unused"))
    for bad_sms in (0, -4, True):
        with pytest.raises(ValueError, match="positive integer"):
            SM103ExpertMoverRuntime([(object(), object())], storage=storage, kernel_cache=Path("/tmp/unused"),
                                    worker_sm_count=bad_sms)
    for bad_cap in (0, 8, 24, 1000, True):
        with pytest.raises(ValueError, match="power of two >= 16"):
            SM103ExpertMoverRuntime([(object(), object())], storage=storage, kernel_cache=Path("/tmp/unused"),
                                    queue_capacity=bad_cap)
    for bad_name in ("", "   ", 123):
        with pytest.raises(ValueError, match="nonempty string"):
            SM103ExpertMoverRuntime([(object(), object())], storage=storage, kernel_cache=Path("/tmp/unused"),
                                    control_buffer_name=bad_name)


def test_dynamic_host_tier_and_query_validation():
    geom = MegaMoeGeometry(experts=8, capacity=64, top_k=2, hidden=128, intermediate=128, shared_experts=1)
    storage = SimpleNamespace(device=0)

    for kwargs in (
        {"hbm_slots": 1, "initial_hbm_experts": (0,)},
        {"hbm_slots": 9, "initial_hbm_experts": (0, 1)},
        {"hbm_slots": True, "initial_hbm_experts": (0,)},
        {"hbm_slots": 4, "initial_hbm_experts": (0, 1), "host_experts": 0},
        {"hbm_slots": 4, "initial_hbm_experts": (0, 1), "host_experts": 9},
        {"hbm_slots": 4, "initial_hbm_experts": (0, 1), "host_lane_clusters": -1},
        {"hbm_slots": 4, "initial_hbm_experts": ()},
        {"hbm_slots": 4, "initial_hbm_experts": (0, 1, 2, 3)},  # leaves no spare slot
        {"hbm_slots": 4, "initial_hbm_experts": (0, 0, 1)},  # duplicate expert
        {"hbm_slots": 4, "initial_hbm_experts": (0, 8)},  # out of range
        {"hbm_slots": 4, "initial_hbm_experts": (0, 6), "host_experts": 6},  # missing pinned expert 7
    ):
        with pytest.raises(ValueError):
            MegaMoeDynamicHostTier(geom, storage=storage, name="dyn_check", **kwargs)

    dyn_query = MegaMoeQuery(
        rows=16,
        experts=8,
        capacity=64,
        top_k=2,
        hidden=128,
        intermediate=128,
        shared_experts=1,
        x_sf_stride=(1, 64),
        shared_sf_stride=(1, 64),
        shared_block_m=16,
        clamp=7.0,
        host_rows=6,
        host_lane_clusters=0,
        host_shared_first=True,
        indirection=True,
        hbm_slots=4,
        compute_sm_count=144,
    )
    assert MegaMoeQuery(**dict(MEGAMOE_CONTRACT.encode_query(dyn_query))) == dyn_query

    stage_query = StageQuery(rows=6, words=(1024, 64, 512, 32), min_cold=2, dynamic=True)
    assert StageQuery(**dict(STAGE_CONTRACT.encode_query(stage_query))) == stage_query
    with pytest.raises(ValueError):
        StageQuery(rows=6, words=(1024, 64, 512, 32), min_cold=2, dynamic=1)


def test_pyproject_packages_mover_cuda_source():
    repo_root = Path(__file__).resolve().parents[2]
    data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = data["tool"]["setuptools"]["package-data"]
    assert "mover_kernels.cu" in package_data["hyperflare_recipes.components.sm103_mover_kernel"]
    cuda_source = repo_root / "hyperflare_recipes/components/sm103_mover_kernel/mover_kernels.cu"
    assert cuda_source.is_file()
    source_text = cuda_source.read_text(encoding="utf-8")
    assert f"sizeof(LayerMoverDesc) == {LAYER_DESC_BYTES}" in source_text
    assert f"sizeof(MoverQueueHeader) == {QUEUE_HEADER_BYTES}" in source_text
    assert f"sizeof(MoverRequest) == {QUEUE_REQUEST_BYTES}" in source_text
    assert f"sizeof(PredictorLayerState) == {PREDICTOR_STATE_BYTES}" in source_text


def test_attach_worker_metrics_to_export_manifest():
    class _FakeBuffer:
        def __init__(self, ptr: int):
            self._ptr = ptr

        def data_ptr(self) -> int:
            return self._ptr

    base_manifest = {
        "persistent_workers": [
            {"worker_sm_count": 8, "graph": "sm103_expert_mover", "stop_flag": {"allocation": "host-1", "offset": 64}}
        ]
    }
    prepared = SimpleNamespace(
        persistent_workers=(object(),),
        buffers={"sm103_mover_control": _FakeBuffer(0x2000 + 64)},
        export_manifest=lambda: {
            "persistent_workers": [dict(w) for w in base_manifest["persistent_workers"]]
        },
    )
    storage = SimpleNamespace(
        host_regions=(
            SimpleNamespace(closed=False, address=0x1000, extent=256),
            SimpleNamespace(closed=False, address=0x2000, extent=256),
        )
    )
    attached = attach_worker_metrics_to_export_manifest(prepared, storage)
    assert attached == ("host-1", 72)
    manifest = prepared.export_manifest()
    assert manifest["persistent_workers"][0]["metrics"] == {"allocation": "host-1", "offset": 72}
    assert manifest["persistent_workers"][0]["metrics_count"] == 8


def test_global_pool_descriptor_and_owner_packing_contracts():
    packed = pack_global_slot_owner(39, 383)
    assert packed >= 0
    assert unpack_global_slot_owner(packed) == (39, 383)
    assert unpack_global_slot_owner(pack_global_slot_owner(0, 0)) == (0, 0)
    for bad_l, bad_e in ((-1, 0), (32768, 0), (0, -1), (0, 65536)):
        with pytest.raises(ValueError):
            pack_global_slot_owner(bad_l, bad_e)
    with pytest.raises(ValueError):
        unpack_global_slot_owner(-1)

    desc = pack_layer_mover_desc(
        host_plane_ptrs=(0x1000, 0x2000, 0x3000, 0x4000),
        hbm_plane_ptrs=(0x5000, 0x6000, 0x7000, 0x8000),
        plane_row_bytes=(1024, 64, 512, 32),
        live_slot_map_ptr=0x9000,
        slot_owner_ptr=0xA000,
        layer_epoch_ptr=0xB000,
        num_experts=384,
        num_hbm_slots=11680,
        num_host_experts=384,
        pool_flags=LAYER_FLAG_GLOBAL_POOL,
    )
    assert len(desc) == LAYER_DESC_BYTES
    assert struct.unpack_from("<2I", desc, 184) == (LAYER_FLAG_GLOBAL_POOL, 0)

    desc_elastic = pack_layer_mover_desc(
        host_plane_ptrs=(0x1000, 0x2000, 0x3000, 0x4000),
        hbm_plane_ptrs=(0x5000, 0x6000, 0x7000, 0x8000),
        plane_row_bytes=(1024, 64, 512, 32),
        live_slot_map_ptr=0x9000,
        slot_owner_ptr=0xA000,
        layer_epoch_ptr=0xB000,
        num_experts=384,
        num_hbm_slots=500,
        num_host_experts=384,
        pool_flags=LAYER_FLAG_GLOBAL_POOL,
        reserved_spares=4,
        warm_order_ptr=0xD000,
    )
    assert len(desc_elastic) == LAYER_DESC_BYTES
    assert struct.unpack_from("<2IQ", desc_elastic, 184) == (LAYER_FLAG_GLOBAL_POOL, 4, 0xD000)

    state = pack_predictor_layer_state(
        scores_ptr=0x1100,
        last_seen_ptr=0x2200,
        born_ptr=0x3300,
        cooldown_ptr=0x4400,
        init_clock=64,
        layer_idx=5,
        config=PredictorConfig(),
        num_host_experts=384,
        global_pool=True,
        cur_resident_slots=292,
        min_resident_slots=16,
    )
    assert len(state) == PREDICTOR_STATE_BYTES
    assert struct.unpack_from("<4Q", state, PREDICTOR_STATE_BEST_VIC_OFFSET) == (0xFFFFFFFFFFFFFFFF,) * 4
    assert struct.unpack_from("<I", state, PREDICTOR_STATE_CUR_SLOTS_OFFSET) == (292,)
    assert struct.unpack_from("<I", state, PREDICTOR_STATE_MIN_SLOTS_OFFSET) == (16,)


def test_shadow_lookahead_config_and_residual_ridge_folding():
    cfg = ShadowLookaheadConfig(target_layer_idx=3, num_host_experts=64)
    assert cfg.router_kind_code == 0
    assert ShadowLookaheadConfig(target_layer_idx=1, num_host_experts=64, router_kind="softmax").router_kind_code == 1
    assert ShadowLookaheadConfig(target_layer_idx=2, num_host_experts=64, router_kind="sqrtsoftplus").router_kind_code == 2
    for kwargs in (
        {"target_layer_idx": -1, "num_host_experts": 64},
        {"target_layer_idx": 0, "num_host_experts": 0},
        {"target_layer_idx": 0, "num_host_experts": 64, "top_k": 0},
        {"target_layer_idx": 0, "num_host_experts": 64, "top_k": 33},
        {"target_layer_idx": 0, "num_host_experts": 64, "max_prefetch": 0},
        {"target_layer_idx": 0, "num_host_experts": 64, "max_prefetch": 5},
        {"target_layer_idx": 0, "num_host_experts": 64, "router_kind": "invalid"},
    ):
        with pytest.raises(ValueError):
            ShadowLookaheadConfig(**kwargs)


def test_knapsack_layer_placement_beats_uniform_and_handles_heterogeneous_weights():
    from hyperflare_recipes.components.expert_placement import (
        ExpertPlacement,
        estimate_placement_hit_rate,
        plan_knapsack_layer_placements,
    )

    # Layer 0 has flat high-entropy routing across 16 experts; layer 1 is concentrated in 4 experts.
    counts = {
        "layers.0.ffn": [100] * 16,
        "layers.1.ffn": [300, 300, 300, 300] + [5] * 12,
    }
    # Total physical HBM budget = 24 slots (spare_slots=2).
    # Uniform (10 active + 2 spares each = 24): L0 hits 1000/1600, L1 hits 1230/1260 -> 2230/2860.
    # Knapsack promotes L0 to full-HBM (16 slots, 0 spares, 1600/1600) and gives L1 6 active + 2 spares = 8 slots (1210/1260) -> 2810/2860.
    placements = dict(
        plan_knapsack_layer_placements(
            counts,
            total_hbm_slots=24,
            min_slots_per_layer=4,
            spare_slots=2,
            all_movable=True,
            require_dynamic_layer=True,
        )
    )
    assert placements["layers.0.ffn"] == ExpertPlacement(16, (), tuple(range(16)))
    assert len(placements["layers.1.ffn"].hbm) == 6
    assert placements["layers.1.ffn"].host == tuple(range(16))
    assert set(placements["layers.1.ffn"].hbm[:4]) == {0, 1, 2, 3}

    physical_used = sum(
        p.experts if not p.host else len(p.hbm) + 2
        for p in placements.values()
    )
    assert physical_used == 24

    uniform = {
        "layers.0.ffn": ExpertPlacement(16, tuple(range(16)), tuple(range(10))),
        "layers.1.ffn": ExpertPlacement(16, tuple(range(16)), tuple(range(10))),
    }
    assert estimate_placement_hit_rate(placements, counts) > estimate_placement_hit_rate(uniform, counts)

    # Heterogeneous precision weights (e.g. NVFP4=1 vs MXFP8=2): same raw counts favor cheaper NVFP4 layer.
    het_counts = {
        "layers.0.ffn": [100] * 8,
        "layers.1.ffn": [100] * 8,
    }
    het = dict(
        plan_knapsack_layer_placements(
            het_counts,
            total_hbm_slots=16,
            min_slots_per_layer=2,
            spare_slots=2,
            all_movable=False,
            layer_slot_weights={"layers.0.ffn": 1, "layers.1.ffn": 2},
            require_dynamic_layer=True,
        )
    )
    assert het["layers.0.ffn"].host == ()
    assert len(het["layers.0.ffn"].hbm) == 8
    assert len(het["layers.1.ffn"].hbm) == 2
    assert len(het["layers.1.ffn"].host) == 6

    # Exact weighted knapsack DP beats density-greedy on non-unit costs:
    # A=[10,7,0,0] (cost 2), B=[10,9,0,0] (cost 3), min=1, spare=1, budget=13.
    # Base cost = 4 + 6 = 10, remaining = 3 -> greedy picks A (27 hits), exact DP picks B (29 hits).
    dp_counts = {"A": [10, 7, 0, 0], "B": [10, 9, 0, 0]}
    dp_res = dict(
        plan_knapsack_layer_placements(
            dp_counts,
            total_hbm_slots=13,
            min_slots_per_layer=1,
            spare_slots=1,
            layer_slot_weights={"A": 2, "B": 3},
        )
    )
    assert len(dp_res["A"].hbm) == 1
    assert len(dp_res["B"].hbm) == 2
    assert estimate_placement_hit_rate(dp_res, dp_counts) == pytest.approx(29.0 / 36.0)

    for bad_kwargs in (
        {"layer_route_counts": {}, "total_hbm_slots": 16},
        {"layer_route_counts": counts, "total_hbm_slots": 0},
        {"layer_route_counts": counts, "total_hbm_slots": 8, "min_slots_per_layer": 4, "spare_slots": 2},
        {"layer_route_counts": counts, "total_hbm_slots": 24, "pinned_full_layers": ("layers.99.ffn",)},
        {"layer_route_counts": {"l0": [-1, 2]}, "total_hbm_slots": 2},
        {"layer_route_counts": {"l0": [True, 2]}, "total_hbm_slots": 2},
        {"layer_route_counts": counts, "total_hbm_slots": 32, "pinned_full_layers": ("layers.0.ffn", "layers.1.ffn"), "require_dynamic_layer": True},
    ):
        with pytest.raises(ValueError):
            plan_knapsack_layer_placements(**bad_kwargs)

    # Verify residual ridge exactly recovers an affine cross-layer residual transform in a single folded GEMV.
    gen = torch.Generator().manual_seed(123)
    n_samples, hidden, experts = 128, 32, 16
    x_src = torch.randn((n_samples, hidden), generator=gen)
    w_dst = torch.randn((experts, hidden), generator=gen)
    true_shift = torch.randn((hidden, hidden), generator=gen) * 0.2
    true_bias = torch.randn((hidden,), generator=gen) * 0.1
    x_dst = x_src + x_src @ true_shift + true_bias

    w_eff, b_eff = fit_residual_ridge_shadow_head(x_src, x_dst, w_dst, ridge_lambda=1e-4)
    assert w_eff.shape == (experts, hidden) and w_eff.dtype == torch.bfloat16
    assert b_eff.shape == (experts,) and b_eff.dtype == torch.float32

    x_test = torch.randn((32, hidden), generator=gen)
    y_true = (x_test + x_test @ true_shift + true_bias) @ w_dst.T
    y_direct = x_test @ w_dst.T
    y_pred = torch.nn.functional.linear(x_test.to(torch.bfloat16), w_eff, b_eff.to(torch.bfloat16)).float()
    err_direct = (y_direct - y_true).abs().mean().item()
    err_ridge = (y_pred - y_true).abs().mean().item()
    assert err_direct > 0.0
    assert err_ridge < err_direct * 0.05


def test_control_offsets_and_nvfp4_csf_buddy_full_hbm_contract():
    from hyperflare_recipes.components.sm103_nvfp4_csf_moe import Nvfp4CsfLayerWeights

    assert SM103ExpertMoverRuntime.METRICS_OFFSET + SM103ExpertMoverRuntime.METRICS_COUNT * 8 == 72
    assert SM103ExpertMoverRuntime.METRICS_OFFSET + SM103ExpertMoverRuntime.METRICS_COUNT * 8 <= SM103ExpertMoverRuntime.CONTROL_BYTES

    # Buddy pools have hbm_slots > num_experts (e.g. 466 > 384) yet still use a host tier, so is_full_hbm must be False.
    dummy = torch.empty((1,), dtype=torch.uint8)
    buddy_layer = Nvfp4CsfLayerWeights(
        layer_idx=0,
        num_experts=384,
        hbm_slots=466,
        hidden_size=4608,
        intermediate_size=2304,
        csf_row_bytes=1024,
        w13_hbm=dummy,
        w2_hbm=dummy,
        scalars_hbm=dummy,
        csf_hbm=None,
        cold_o1=dummy,
        cold_o1g=dummy,
        cold_o2=dummy,
        gate_alpha_hbm=dummy,
        gate_alpha_cold=dummy,
        gate_beta_hbm=dummy,
        gate_beta_cold=dummy,
        input_global_scale=dummy,
        host_tier=SimpleNamespace(),
    )
    assert buddy_layer.is_full_hbm is False

    full_layer = Nvfp4CsfLayerWeights(
        layer_idx=0,
        num_experts=384,
        hbm_slots=384,
        hidden_size=4608,
        intermediate_size=2304,
        csf_row_bytes=0,
        w13_hbm=dummy,
        w2_hbm=dummy,
        scalars_hbm=dummy,
        csf_hbm=None,
        cold_o1=dummy,
        cold_o1g=dummy,
        cold_o2=dummy,
        gate_alpha_hbm=dummy,
        gate_alpha_cold=dummy,
        gate_beta_hbm=dummy,
        gate_beta_cold=dummy,
        input_global_scale=dummy,
        host_tier=None,
    )
    assert full_layer.is_full_hbm is True


def test_sm103_prefill_indexer_window_layout_reserves_causal_tail_headroom():
    from hyperflare_recipes.components.sm103_indexer_prefill import Sm103PrefillIndexer, Sm103PrefillSchedule

    # At max_seq_len == 262144, win_cols must strictly exceed win_stride_toks by at least page_size
    # so every lane of a virt_next_n-row virtual group scores all keys without causal tail truncation.
    for avail_floats in (512 * 262144, 512 * (262144 + 64), 128 * 262144):
        win_cols, win_stride_toks, num_windows, chunk_q = Sm103PrefillIndexer._plan_window_layout(
            rows=8192,
            max_seq_len=262144,
            page_size=64,
            avail_floats=avail_floats,
            padded_seq_len_fn=lambda n: ((n + 63) // 64) * 64,
            virt_next_n=32,
        )
        assert win_cols >= win_stride_toks + 64
        assert num_windows >= 1 and chunk_q >= 32

    # Schedule reuse must match virt_next_n: 16-head (virt_next_n=32, 2 groups) cannot be reused by
    # 32-head (virt_next_n=8, 8 groups) even when rows, chunk_q, win_cols, win_stride_toks, and num_windows match.
    sched_16h = Sm103PrefillSchedule(
        rows=64,
        chunk_q=64,
        win_cols=4160,
        win_stride_toks=4096,
        num_windows=1,
        bt_safe=torch.zeros((65,), dtype=torch.int32),
        virt_seq_lens=torch.zeros((1, 2), dtype=torch.int32),
        has_long=torch.zeros((1,), dtype=torch.int32),
        chunk_scheds=[[torch.zeros((1,), dtype=torch.int32)]],
        virt_next_n=32,
    )
    assert Sm103PrefillIndexer.can_reuse_schedule(
        sched_16h, rows=64, chunk_q=64, win_cols=4160, win_stride_toks=4096, num_windows=1, virt_next_n=32
    )
    assert not Sm103PrefillIndexer.can_reuse_schedule(
        sched_16h, rows=64, chunk_q=64, win_cols=4160, win_stride_toks=4096, num_windows=1, virt_next_n=8
    )


def test_sm103_prefill_indexer_mixed_head_schedule_reuse_isolation(monkeypatch):
    """Mixed-head indexers (16 heads -> virt_next_n=32 vs 32 heads -> virt_next_n=8) must not share schedules."""
    import flashinfer
    import flashinfer.attn_scores as attn_scores
    import flashinfer.topk_varlen.kernels.gvr2_topk_host as gvr2_host
    import hyperflare_recipes.components.sm103_indexer_prefill as idx_mod

    recorded_sched_next_n: list[tuple[int, tuple[int, ...]]] = []

    def _fake_compute_sched(sl_slice, *, device, next_n, variant, use_gpu_kernel, out=None):
        del device, variant, use_gpu_kernel
        recorded_sched_next_n.append((int(next_n), tuple(sl_slice.shape)))
        if out is None:
            return torch.zeros((4,), dtype=torch.int32)
        return out

    fake_ext = SimpleNamespace(
        launch_build_prefill_schedule_meta=lambda *a, **kw: None,
        launch_classify_window_rows=lambda *a, **kw: None,
        launch_probe_zero_tie_cliff=lambda *a, **kw: None,
        launch_special_topk_2048=lambda *a, **kw: None,
        launch_gather_window0_vals=lambda *a, **kw: None,
        launch_merge_window_topk_2048=lambda *a, **kw: None,
        launch_copy_tail_qw=lambda *a, **kw: None,
    )
    monkeypatch.setattr(idx_mod, "_load_prefill_indexer_ext", lambda dev, kernel_cache=None: fake_ext)
    monkeypatch.setattr(idx_mod, "warmup_triton", lambda *a, **kw: object())
    triton_launches: list[tuple] = []
    monkeypatch.setattr(idx_mod, "launch_triton", lambda *a, **kw: triton_launches.append((a, kw)))
    monkeypatch.setattr(attn_scores, "compute_paged_mqa_logits_schedule", _fake_compute_sched)
    monkeypatch.setattr(attn_scores, "fp8_paged_mqa_logits", lambda *a, **kw: None)
    monkeypatch.setattr(attn_scores, "padded_seq_len", lambda n: ((int(n) + 63) // 64) * 64)
    monkeypatch.setattr(gvr2_host, "workspace_bytes", lambda: 1024)
    monkeypatch.setattr(flashinfer, "top_k_varlen", lambda *a, **kw: None)

    rows = 64
    kv = torch.full((8, 64 * idx_mod.INDEX_RECORD_BYTES), 0xA5, dtype=torch.uint8)
    slot_map = torch.arange(rows, dtype=torch.int32)
    bt = torch.zeros((1, 8), dtype=torch.int32)
    seq_lens = torch.tensor([rows], dtype=torch.int32)
    out_idx = torch.full((rows, 2048), -7, dtype=torch.int32)
    topk_ws = torch.zeros((1024,), dtype=torch.uint8)

    idx_16 = idx_mod.Sm103PrefillIndexer(
        torch.zeros((rows, 16, 128), dtype=torch.bfloat16),
        torch.zeros((rows, 16), dtype=torch.bfloat16),
        torch.zeros((rows, 128), dtype=torch.bfloat16),
        kv, slot_map, bt, seq_lens, out_idx,
        next_n=rows, max_seq_len=4096, topk_workspace=topk_ws,
    )
    # Construction warmup must never mutate caller kv_fused pages or live output_indices.
    assert triton_launches == []
    assert bool((kv == 0xA5).all())
    assert bool((out_idx == -7).all())
    assert idx_16.output_indices is out_idx
    assert idx_16.virt_next_n == 32
    assert idx_16.schedule.virt_next_n == 32
    assert idx_16.schedule.virt_seq_lens.shape == (1, 2)

    idx_32 = idx_mod.Sm103PrefillIndexer(
        torch.zeros((rows, 32, 128), dtype=torch.bfloat16),
        torch.zeros((rows, 32), dtype=torch.bfloat16),
        torch.zeros((rows, 128), dtype=torch.bfloat16),
        kv, slot_map, bt, seq_lens, out_idx,
        next_n=rows, max_seq_len=4096, topk_workspace=topk_ws,
        shared_schedule=idx_16.schedule,
        compute_shared_schedule=False,
    )
    assert idx_32.virt_next_n == 8
    assert idx_32.schedule is not idx_16.schedule
    assert idx_32.schedule.virt_next_n == 8
    assert idx_32.schedule.virt_seq_lens.shape == (1, 8)
    assert idx_32._compute_shared_schedule is True
    assert (32, (2,)) in recorded_sched_next_n
    assert (8, (8,)) in recorded_sched_next_n


def test_shadow_lookahead_custom_op_threads_positions(monkeypatch):
    """Capture-safe shadow lookahead custom op must forward positions to exclude negative-position inactive rows."""
    import flashinfer.gemm as fi_gemm
    import hyperflare_recipes.components.sm103_shadow_lookahead as sl_mod

    captured_calls: list[tuple] = []
    fake_binding = SimpleNamespace(
        launch_shadow_lookahead_publish=lambda *args: captured_calls.append(args)
    )
    monkeypatch.setattr(sl_mod, "prepare_mover", lambda path: fake_binding)
    monkeypatch.setattr(fi_gemm, "mm_bf16", lambda x, wt, out, **kw: out.zero_())

    pos = torch.tensor([0, 1, -1, -1], dtype=torch.int64)
    sl_mod.run_sm103_shadow_lookahead(
        torch.zeros((4, 16), dtype=torch.bfloat16),
        weight=torch.zeros((8, 16), dtype=torch.bfloat16),
        logit_bias=None,
        correction_bias=None,
        target_live_slot_map=torch.full((8,), -1, dtype=torch.int32),
        queue_header=torch.zeros((QUEUE_HEADER_BYTES,), dtype=torch.uint8),
        positions=pos,
        valid_mask=None,
        out_logits=torch.zeros((4, 8), dtype=torch.bfloat16),
        workspace_buffer=torch.zeros((1024,), dtype=torch.uint8),
        config=ShadowLookaheadConfig(target_layer_idx=2, num_host_experts=8, top_k=2, max_prefetch=2),
        aux_stream=0,
        kernel_cache="/tmp/unused",
    )
    assert len(captured_calls) == 1
    assert captured_calls[0][10] is pos
    assert captured_calls[0][11] is None


def test_shared_slot_ownership_uniqueness_validation():
    """Shared pools must reject duplicate slot claims within a layer or across layers without partial mutation."""
    from hyperflare_recipes.components.sm103_cutedsl_moe import CuteDslDynamicHostTier
    from hyperflare_recipes.components.sm103_expert_mover import validate_shared_pool_slot_ownership

    class _FakeRegion:
        def __init__(self, shape, dtype):
            self.host_view = torch.zeros(shape, dtype=dtype)
            self.device_view = self.host_view

    class _FakeStorage:
        device = 0

        def host_allocate(self, name, shape, dtype):
            del name
            return _FakeRegion(shape, dtype)

    # Validate helper rejects duplicate slot across layers and mismatched slot_owner.
    owner = torch.full((6,), -1, dtype=torch.int32)
    owner[0] = pack_global_slot_owner(0, 1)
    owner[1] = pack_global_slot_owner(1, 2)
    m0 = torch.full((4,), -1, dtype=torch.int32)
    m1 = torch.full((4,), -1, dtype=torch.int32)
    m0[1] = 0
    m1[2] = 1
    validate_shared_pool_slot_ownership([(0, m0), (1, m1)], owner)

    # Duplicate slot claim across layers (layer 1 expert 3 also points to slot 0).
    m1_dup = m1.clone()
    m1_dup[3] = 0
    with pytest.raises(ValueError, match="claimed by both"):
        validate_shared_pool_slot_ownership([(0, m0), (1, m1_dup)], owner)

    # Mismatched slot_owner entry.
    owner_bad = owner.clone()
    owner_bad[0] = pack_global_slot_owner(0, 2)
    with pytest.raises(ValueError, match="slot_owner"):
        validate_shared_pool_slot_ownership([(0, m0), (1, m1)], owner_bad)

    # CuteDslDynamicHostTier rejects duplicate shared slot within a layer and already-occupied shared slots
    # before writing into shared_slot_owner.
    orig_device = torch.device
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch, "device", lambda *a, **kw: orig_device("cpu"))
        mp.setattr("hyperflare_recipes.components.sm103_cutedsl_moe.persistent_copy", lambda t: t.clone())
        mp.setattr("hyperflare_recipes.components.sm103_cutedsl_moe.persistent_zeros", lambda shape, dtype, device: torch.zeros(shape, dtype=dtype))
        mp.setattr("hyperflare_recipes.components.sm103_cutedsl_moe.record_numeric_tensor", lambda t: None)

        shared_owner = torch.full((8,), -1, dtype=torch.int32)
        shared_owner[2] = pack_global_slot_owner(0, 0)
        snapshot = shared_owner.clone()

        with pytest.raises(ValueError, match="duplicate shared slot"):
            CuteDslDynamicHostTier(
                quant_format="nvfp4",
                num_experts=8,
                hidden_size=128,
                intermediate_size=128,
                hbm_slots=8,
                csf_row_bytes=256,
                initial_hbm_experts=(),
                storage=_FakeStorage(),
                name="dup_slot",
                shared_slot_owner=shared_owner,
                initial_slot_assignments=[(0, 3), (1, 3)],
                mover_layer_idx=1,
            )
        assert torch.equal(shared_owner, snapshot)

        with pytest.raises(ValueError, match="already-occupied"):
            CuteDslDynamicHostTier(
                quant_format="nvfp4",
                num_experts=8,
                hidden_size=128,
                intermediate_size=128,
                hbm_slots=8,
                csf_row_bytes=256,
                initial_hbm_experts=(),
                storage=_FakeStorage(),
                name="occupied_slot",
                shared_slot_owner=shared_owner,
                initial_slot_assignments=[(0, 4), (1, 2)],
                mover_layer_idx=1,
            )
        assert torch.equal(shared_owner, snapshot)


def test_cutedsl_contracts_blockers_1_to_8_and_autotune_fail_closed(monkeypatch):
    """Exercise CuteDSL residency, partial host tier 3-way bounds, staging fallback, scales, and autotune fail-closed."""
    from contextlib import contextmanager
    import hyperflare_recipes.components.sm103_cutedsl_moe as cdsl
    from hyperflare_recipes.components.sm103_fused_csf_moe_kernel import CsfTmaV2PlaneOffsets, CsfTmaV2RowLayout

    trace: list[tuple] = []

    class _Stream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, ev):
            del ev

    class _Event:
        def __init__(self, enable_timing: bool = False):
            del enable_timing

        def record(self, stream=None):
            del stream

    @contextmanager
    def _stream_ctx(s):
        del s
        yield

    class _FakeExt:
        def __init__(self, prefix: str):
            self.prefix = prefix

        def __getattr__(self, name: str):
            def _fn(*args, **kwargs):
                trace.append((f"{self.prefix}.{name}", args, kwargs))

            return _fn

    fake_csf_ext = _FakeExt("csf")
    fake_mover_ext = _FakeExt("mover")
    monkeypatch.setattr(cdsl, "prepare_csf_kernels", lambda cache: fake_csf_ext)
    monkeypatch.setattr(cdsl, "_sm103_fp4_quantizer", lambda: SimpleNamespace(fp4_quantize=lambda *a, **kw: None))
    monkeypatch.setattr("hyperflare_recipes.components.sm103_mover_kernel.prepare", lambda cache: fake_mover_ext)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None, priority=0: _Stream("side"))
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _Stream("main"))
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    def _aligned(shape, dtype):
        n = int(torch.tensor(shape).prod().item())
        es = torch.empty((), dtype=dtype).element_size()
        raw = torch.zeros((n * es + 64,), dtype=torch.uint8)
        off = (-raw.data_ptr()) % 64
        return raw[off : off + n * es].view(dtype).view(shape)

    dummy_layout = CsfTmaV2RowLayout(
        w13_rows=256,
        w13_cols=8,
        w2_rows=128,
        w2_cols=8,
        bits=4,
        w13=CsfTmaV2PlaneOffsets(0, 0, 0, 0),
        w2=CsfTmaV2PlaneOffsets(0, 0, 0, 0),
    )
    qhdr = torch.zeros((QUEUE_HEADER_BYTES,), dtype=torch.uint8)
    qhdr[80:84].view(torch.int32).fill_(1)  # worker_running == 1 (simulates active mover during capture)

    def _make_layer(*, quant_format: str, num_experts: int, hbm_slots: int, num_host_experts: int | None, is_global: bool = False):
        w_dtype = torch.uint8 if quant_format in ("nvfp4", "nvfp4_static") else torch.float8_e4m3fn
        pack = 2 if quant_format in ("nvfp4", "nvfp4_static") else 1
        w13_hbm = torch.zeros((hbm_slots, 256, 128 // pack), dtype=w_dtype)
        w2_hbm = torch.zeros((hbm_slots, 128, 128 // pack), dtype=w_dtype)
        csf_hbm = torch.zeros((hbm_slots, 256), dtype=torch.uint8)
        tier = None
        if num_host_experts is not None:
            w13_dev = torch.zeros((num_host_experts, 256, 128 // pack), dtype=w_dtype)
            w2_dev = torch.zeros((num_host_experts, 128, 128 // pack), dtype=w_dtype)
            csf_dev = torch.zeros((num_host_experts, 256), dtype=torch.uint8)
            tier = SimpleNamespace(
                rows=num_host_experts,
                experts=num_experts,
                hbm_slots=hbm_slots,
                is_global_pool=is_global,
                live_slot_map=torch.full((num_experts,), -1, dtype=torch.int32),
                layer_epoch=torch.zeros((1,), dtype=torch.int32),
                w13_device=w13_dev,
                w2_device=w2_dev,
                csf_device=csf_dev,
                plane_row_bytes=[
                    int(w13_dev.stride(0) * w13_dev.element_size()),
                    int(w2_dev.stride(0) * w2_dev.element_size()),
                    0,
                    256,
                ],
            )
        return cdsl.CuteDslLayerWeights(
            layer_idx=0,
            quant_format=quant_format,
            num_experts=num_experts,
            hbm_slots=hbm_slots,
            hidden_size=128,
            intermediate_size=128,
            w13_hbm=w13_hbm,
            w2_hbm=w2_hbm,
            csf_hbm=csf_hbm,
            csf_row_bytes=256,
            csf_layout=dummy_layout,
            w13_alpha_all=torch.arange(1, num_experts + 1, dtype=torch.float32),
            w13_norm_const_all=torch.arange(101, 101 + num_experts, dtype=torch.float32) if quant_format == "nvfp4_static" else None,
            w2_alpha_all=torch.arange(201, 201 + num_experts, dtype=torch.float32),
            gscale_inv=torch.ones((1,), dtype=torch.float32) if quant_format != "mxfp8" else None,
            host_tier=tier,
            tier_slot_map=None,
            mover_layer_idx=0 if tier is not None else -1,
        )

    # Blocker 8: full-HBM layer with default tier_slot_map=None + private 64-slot/64-expert dynamic tier.
    full_layer = _make_layer(quant_format="nvfp4_static", num_experts=64, hbm_slots=64, num_host_experts=None)
    dyn_64_layer = _make_layer(quant_format="nvfp4_static", num_experts=64, hbm_slots=64, num_host_experts=64)
    assert full_layer.is_full_hbm is True and dyn_64_layer.is_full_hbm is False

    tier_calls: list[dict] = []
    monkeypatch.setattr(cdsl.PreparedSm103CuteDslMoE, "_quantize_input", lambda self, x, gs: (x, x, None))
    monkeypatch.setattr(cdsl.PreparedSm103CuteDslMoE, "_run_fused_csf_tier", lambda self, **kw: tier_calls.append(kw) or kw["out"])

    runner_full = cdsl.PreparedSm103CuteDslMoE(
        num_tokens=4, num_experts=64, hbm_slots=64, hidden_size=128, intermediate_size=128,
        top_k=4, scaling_factor=1.0, quant_format="nvfp4_static", kernel_cache=Path("/tmp"),
        device=torch.device("cpu"), full_hbm_only=True,
    )
    x = _aligned((4, 128), torch.bfloat16)
    out = _aligned((4, 128), torch.bfloat16)
    logits = torch.zeros((4, 64), dtype=torch.float32)
    bias = torch.zeros((64,), dtype=torch.float32)
    runner_full.forward_layer(x, logits, bias, full_layer, None, out)
    assert any(n == "csf.launch_glm_route_split" for n, _, _ in trace)

    runner_dyn64 = cdsl.PreparedSm103CuteDslMoE(
        num_tokens=4, num_experts=64, hbm_slots=64, hidden_size=128, intermediate_size=128,
        top_k=4, scaling_factor=1.0, quant_format="nvfp4_static", kernel_cache=Path("/tmp"),
        device=torch.device("cpu"), full_hbm_only=False, queue_header=qhdr,
    )
    assert runner_dyn64.full_hbm_only is False
    runner_dyn64.forward_layer(x, logits, bias, dyn_64_layer, None, out)

    # Blockers 1 & 2: partial host tier (E=64, num_host_experts=32) 3-way streaming bounds + cold scale scratch check.
    partial_layer = _make_layer(quant_format="nvfp4_static", num_experts=64, hbm_slots=64, num_host_experts=32, is_global=True)
    stager_32 = cdsl.CuteDslPrefillStager(
        quant_format="nvfp4_static", num_host_experts=32, max_staged_rows=8,
        hidden_size=128, intermediate_size=128, max_csf_row_bytes=256,
        kernel_cache=Path("/tmp"), device=torch.device("cpu"), num_buffers=2,
    )
    assert stager_32.supports_layer(partial_layer) is True
    assert stager_32.supports_layer(dyn_64_layer) is False  # layer has 64 host experts > stager 32

    # Blocker 2: runner with cold_local_experts=4 must reject 8-row stager BEFORE launching kernels.
    runner_small_cold = cdsl.PreparedSm103CuteDslMoE(
        num_tokens=4, num_experts=64, hbm_slots=64, hidden_size=128, intermediate_size=128,
        top_k=4, scaling_factor=1.0, quant_format="nvfp4_static", kernel_cache=Path("/tmp"),
        device=torch.device("cpu"), full_hbm_only=False, global_pool=True,
        queue_header=qhdr, num_host_experts=32, cold_local_experts=4,
    )
    trace.clear()
    with pytest.raises(ValueError, match="max_staged_rows"):
        runner_small_cold.forward_layer_streaming_3way(
            x, logits, bias, partial_layer, None, out,
            prefill_stager=stager_32, slot=0, buf0=0, cold_out=_aligned((4, 128), torch.bfloat16),
        )
    assert trace == []

    # Blocker 1 & Blocker 6: capture exact Triton kernel kwargs for partial host tier AND verify
    # fallback copy is always recorded even when worker_running=1 during capture.
    triton_calls: list[tuple[str, dict]] = []

    class _FakeKernel:
        def __init__(self, name: str):
            self.name = name

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                triton_calls.append((self.name, kwargs))

            return _launch

    monkeypatch.setattr(cdsl, "_split_hbm_from_slices_kernel", _FakeKernel("split"))
    monkeypatch.setattr(cdsl, "_filter_staged_slice_routes_kernel", _FakeKernel("filter"))
    monkeypatch.setattr(cdsl, "_gather_slice_alphas_kernel", _FakeKernel("gather"))
    monkeypatch.setattr(cdsl, "_staged_mask_to_slot_map_kernel", _FakeKernel("mask2map"))

    runner_stream = cdsl.PreparedSm103CuteDslMoE(
        num_tokens=4, num_experts=64, hbm_slots=64, hidden_size=128, intermediate_size=128,
        top_k=4, scaling_factor=1.0, quant_format="nvfp4_static", kernel_cache=Path("/tmp"),
        device=torch.device("cpu"), full_hbm_only=False, global_pool=True,
        queue_header=qhdr, num_host_experts=32, cold_local_experts=32,
    )
    trace.clear()
    runner_stream.forward_layer_streaming_3way(
        x, logits, bias, partial_layer, None, out,
        prefill_stager=stager_32, slot=0, buf0=0, cold_out=_aligned((4, 128), torch.bfloat16),
    )
    split_kw = [kw for name, kw in triton_calls if name == "split"][0]
    assert split_kw["NUM_EXPERTS"] == 64
    assert split_kw["NUM_HOST_EXPERTS"] == 32
    assert split_kw["MAP_STRIDE"] == 32
    filter_kws = [kw for name, kw in triton_calls if name == "filter"]
    assert len(filter_kws) == 3 and all(kw["NUM_HOST_EXPERTS"] == 32 for kw in filter_kws)
    fb_3way = [args for n, args, _ in trace if n == "csf.launch_selective_cold_fallback_copy"]
    assert len(fb_3way) == 3
    assert all(args[10] == 32 and args[11] == 8 and args[13] == 8 for args in fb_3way)

    # Blockers 3, 4, 5, 6 on Path 3 (nonselective + selective + pre_attn_predicted).
    stager_64 = cdsl.CuteDslPrefillStager(
        quant_format="nvfp4_static", num_host_experts=64, max_staged_rows=8,
        hidden_size=128, intermediate_size=128, max_csf_row_bytes=256,
        kernel_cache=Path("/tmp"), device=torch.device("cpu"), num_buffers=2,
    )
    runner_p3 = cdsl.PreparedSm103CuteDslMoE(
        num_tokens=4, num_experts=64, hbm_slots=32, hidden_size=128, intermediate_size=128,
        top_k=4, scaling_factor=1.0, quant_format="nvfp4_static", kernel_cache=Path("/tmp"),
        device=torch.device("cpu"), full_hbm_only=False, queue_header=qhdr,
        num_host_experts=64, cold_local_experts=8,
    )
    dyn_p3 = _make_layer(quant_format="nvfp4_static", num_experts=64, hbm_slots=32, num_host_experts=64)

    # Nonselective (selective_stage=False): router gets staged_mask=None and cold_skip_sentinel=layer_host_e,
    # cold tier gets dual-tier host fallback + per-expert scales.
    trace.clear()
    tier_calls.clear()
    triton_calls.clear()
    runner_p3.forward_layer(
        x, logits, bias, dyn_p3, None, out,
        prefill_stager=stager_64, selective_stage=False,
    )
    route_args = [args for n, args, _ in trace if n == "csf.launch_glm_route_split"][0]
    assert route_args[25] == 64  # num_host_experts == layer.num_host_experts
    assert route_args[26] is None  # staged_mask is None so declined copies never drop cold routes
    assert route_args[34] == 64  # cold_skip_sentinel == layer.num_host_experts (skips HBM hits & padded rows)
    assert any(name == "mask2map" for name, _ in triton_calls)
    cold_call = [c for c in tier_calls if c["tier_name"] == "cold"][0]
    assert cold_call["w1_host"] is dyn_p3.host_tier.w13_device
    assert cold_call["active_slot_map"] is not None
    assert cold_call["num_local_experts"] == 64
    assert torch.equal(cold_call["w1_alpha"], dyn_p3.w13_alpha_all)
    assert torch.equal(cold_call["w1_norm_const"], dyn_p3.w13_norm_const_all)
    assert torch.equal(cold_call["w2_alpha"], dyn_p3.w2_alpha_all)

    # Selective with pre_attn_predicted=True: delta prepare receives delta_dst_offset + active_slot_map,
    # skips redundant per-slot alpha scatter (all 6 alpha args None), and records BOTH pred and delta
    # fallback copies with separate max_list_rows and max_dst_rows (Blocker 2: M*top_k < max_staged_rows).
    stager_16 = cdsl.CuteDslPrefillStager(
        quant_format="nvfp4_static", num_host_experts=64, max_staged_rows=16,
        hidden_size=128, intermediate_size=128, max_csf_row_bytes=256,
        kernel_cache=Path("/tmp"), device=torch.device("cpu"), num_buffers=2,
    )
    runner_small_m = cdsl.PreparedSm103CuteDslMoE(
        num_tokens=2, num_experts=64, hbm_slots=32, hidden_size=128, intermediate_size=128,
        top_k=4, scaling_factor=1.0, quant_format="nvfp4_static", kernel_cache=Path("/tmp"),
        device=torch.device("cpu"), full_hbm_only=False, queue_header=qhdr,
        num_host_experts=64, cold_local_experts=16,
    )
    assert runner_small_m.max_active_cold == 8 < stager_16.max_staged_rows
    x2 = _aligned((2, 128), torch.bfloat16)
    logits2 = torch.zeros((2, 64), dtype=torch.float32)
    out2 = _aligned((2, 128), torch.bfloat16)
    trace.clear()
    tier_calls.clear()
    runner_small_m.forward_layer(
        x2, logits2, bias, dyn_p3, None, out2,
        prefill_stager=stager_16, selective_stage=True, pre_attn_predicted=True,
    )
    route_args_p3 = [args for n, args, _ in trace if n == "csf.launch_glm_route_split"][0]
    assert route_args_p3[25] == 64
    assert route_args_p3[34] == 64
    delta_args = [args for n, args, _ in trace if n == "csf.launch_prefill_delta_cold_prepare"][0]
    assert delta_args[9:15] == (None, None, None, None, None, None)
    assert delta_args[18] is runner_small_m.delta_dst_offset
    assert delta_args[19].data_ptr() == runner_small_m.active_slot_map.data_ptr()
    fb_pred = [args for n, args, _ in trace if n == "csf.launch_selective_cold_fallback_copy"]
    assert len(fb_pred) == 2
    assert fb_pred[0][11] == 8 and fb_pred[0][12] is None and fb_pred[0][13] == 16
    assert fb_pred[1][11] == 8 and fb_pred[1][12] is runner_small_m.delta_dst_offset and fb_pred[1][13] == 16

    # Path 2b heterogeneous layer_host_e < runner.num_host_experts: sentinel, sliced alphas, and
    # num_local_experts must all use layer.num_host_experts, and layer_host_e > runner must fail closed.
    assert not hasattr(cdsl.PreparedSm103CuteDslMoE, "_is_persistent_mover_active")
    partial_p2b = _make_layer(quant_format="nvfp4_static", num_experts=64, hbm_slots=32, num_host_experts=32)
    trace.clear()
    tier_calls.clear()
    runner_p3.forward_layer(x, logits, bias, partial_p2b, None, out)
    route_p2b = [args for n, args, _ in trace if n == "csf.launch_glm_route_split"][0]
    assert route_p2b[25] == 32  # num_host_experts == layer.num_host_experts
    assert route_p2b[34] == 32  # cold_skip_sentinel == layer.num_host_experts (> cold_local_experts=8)
    cold_p2b = [c for c in tier_calls if c["tier_name"] == "cold"][0]
    assert cold_p2b["num_local_experts"] == 32
    assert cold_p2b["w1_alpha"].shape == (32,)
    assert cold_p2b["w1_norm_const"].shape == (32,)
    assert cold_p2b["w2_alpha"].shape == (32,)

    # Prefetch helpers thread layer.num_host_experts and fail closed when layer exceeds runner capacity.
    trace.clear()
    runner_p3.prefetch_pre_attn(logits, bias, partial_p2b, max_prefetch=2)
    pre_attn_args = [args for n, args, _ in trace if n == "csf.launch_pre_attn_urgent_prefetch"][0]
    assert pre_attn_args[5] == 32
    trace.clear()
    runner_p3.prefetch_prefill_selective(logits, bias, partial_p2b, stager_32, stage_buf_idx=0)
    pred_set_args = [args for n, args, _ in trace if n == "csf.launch_prefill_predict_cold_set"][0]
    assert pred_set_args[6] == 32

    runner_host32 = cdsl.PreparedSm103CuteDslMoE(
        num_tokens=4, num_experts=64, hbm_slots=32, hidden_size=128, intermediate_size=128,
        top_k=4, scaling_factor=1.0, quant_format="nvfp4_static", kernel_cache=Path("/tmp"),
        device=torch.device("cpu"), full_hbm_only=False, queue_header=qhdr,
        num_host_experts=32, cold_local_experts=8,
    )
    trace.clear()
    with pytest.raises(ValueError, match="num_host_experts"):
        runner_host32.forward_layer(x, logits, bias, dyn_p3, None, out)
    with pytest.raises(ValueError, match="num_host_experts"):
        runner_host32.prefetch_pre_attn(logits, bias, dyn_p3, max_prefetch=2)
    with pytest.raises(ValueError, match="num_host_experts"):
        runner_host32.prefetch_prefill_selective(logits, bias, dyn_p3, stager_64, stage_buf_idx=0)
    assert trace == []

    # Geometry-based fused BF16 router dispatch for (E=256, H=6144, K=8).
    runner_256 = cdsl.PreparedSm103CuteDslMoE(
        num_tokens=4, num_experts=256, hbm_slots=32, hidden_size=6144, intermediate_size=128,
        top_k=8, scaling_factor=1.0, quant_format="nvfp4_static", kernel_cache=Path("/tmp"),
        device=torch.device("cpu"), full_hbm_only=False, queue_header=qhdr,
        num_host_experts=256, cold_local_experts=16,
    )
    assert runner_256._fused_router_kind == "e256_h6144_k8"
    layer_256 = _make_layer(quant_format="nvfp4_static", num_experts=256, hbm_slots=32, num_host_experts=128)
    x_6144 = _aligned((4, 6144), torch.bfloat16)
    rw_256 = _aligned((256, 6144), torch.bfloat16)
    bias_256 = torch.zeros((256,), dtype=torch.float32)
    out_6144 = _aligned((4, 6144), torch.bfloat16)
    trace.clear()
    runner_256.forward_layer(x_6144, None, bias_256, layer_256, None, out_6144, router_weight=rw_256)
    fused_calls = [args for n, args, _ in trace if n == "csf.launch_bf16_router_256x6144_split"]
    assert len(fused_calls) == 1
    assert fused_calls[0][27] == 128  # num_host_experts
    assert fused_calls[0][36] == 128  # cold_skip_sentinel

    # Geometry-based fused BF16 router dispatch tag for (E=384, H=4608, K=8).
    runner_384 = cdsl.PreparedSm103CuteDslMoE(
        num_tokens=4, num_experts=384, hbm_slots=32, hidden_size=4608, intermediate_size=128,
        top_k=8, scaling_factor=1.0, quant_format="nvfp4_static", kernel_cache=Path("/tmp"),
        device=torch.device("cpu"), full_hbm_only=False, queue_header=qhdr,
        num_host_experts=384, cold_local_experts=16,
    )
    assert runner_384._fused_router_kind == "e384_h4608_k8"

    # SF7: autotune_tier_tactic must fail closed when all candidates raise instead of returning inf.
    monkeypatch.setattr(cdsl, "_candidate_swap_ab_tactics", lambda *a, **kw: [("tactic_a",), ("tactic_b",)])
    monkeypatch.setattr(
        "flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab_tuner.canonicalize_swap_ab_tactic",
        lambda t: t,
    )

    def _always_fail(*args, **kwargs):
        raise ValueError("synthetic kernel failure")

    monkeypatch.setattr(cdsl.PreparedSm103CuteDslMoE, "__init__", _always_fail)
    with pytest.raises(RuntimeError, match="autotune_tier_tactic failed for all 2 candidates.*synthetic kernel failure"):
        cdsl.PreparedSm103CuteDslMoE.autotune_tier_tactic(
            num_tokens=4, num_experts=16, num_local_experts=16,
            hidden_size=128, intermediate_size=128, top_k=2,
            quant_format="nvfp4",
            w1=torch.empty((16, 256, 64), dtype=torch.uint8),
            w2=torch.empty((16, 128, 64), dtype=torch.uint8),
            csf_hbm=torch.empty((16, 256), dtype=torch.uint8),
            csf_row_stride=256,
            csf_layout=dummy_layout,
            w1_alpha=torch.ones((16,), dtype=torch.float32),
            w2_alpha=torch.ones((16,), dtype=torch.float32),
            gscale_inv=torch.ones((1,), dtype=torch.float32),
            kernel_cache=Path("/tmp"),
            device=torch.device("cpu"),
        )


def test_prefill_indexer_ext_loader_guards_and_abi_cache_key(monkeypatch, tmp_path):
    """_load_prefill_indexer_ext must invoke guard_sm103_extension_load and key builds by Torch/CUDA ABI + kernel_cache."""
    import torch.utils.cpp_extension as cpp_ext
    import hyperflare_recipes.components._cuda_device as cuda_dev
    import hyperflare_recipes.components.sm103_indexer_prefill as idx_mod

    guard_calls: list[tuple] = []
    load_calls: list[dict] = []

    monkeypatch.setattr(cuda_dev, "guard_sm103_extension_load", lambda dev, **kw: guard_calls.append((dev, kw)))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (10, 3))
    monkeypatch.setattr(idx_mod, "_EXT_CACHE", {})

    def _fake_load_inline(**kwargs):
        load_calls.append(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(cpp_ext, "load_inline", _fake_load_inline)
    dev = torch.device("cuda:0")
    ext1 = idx_mod._load_prefill_indexer_ext(dev, kernel_cache=tmp_path)
    assert len(guard_calls) == 1
    assert len(load_calls) == 1
    assert str(tmp_path.resolve()) in load_calls[0]["build_directory"]

    # Changing torch.__version__ must produce a distinct build directory and name.
    monkeypatch.setattr(torch, "__version__", "9.9.9+testabi")
    ext2 = idx_mod._load_prefill_indexer_ext(dev, kernel_cache=tmp_path)
    assert len(guard_calls) == 2
    assert len(load_calls) == 2
    assert ext1.build_directory != ext2.build_directory
    assert ext1.name != ext2.name


def test_mover_runtime_rejects_more_than_128_layers():
    """SM103ExpertMoverRuntime must fail closed above kMaxTrackedPools (128) dynamic layers."""
    from hyperflare_recipes.components.sm103_expert_mover import SM103ExpertMoverRuntime

    too_many = [(object(), object()) for _ in range(SM103ExpertMoverRuntime.MAX_TRACKED_POOLS + 1)]
    with pytest.raises(ValueError, match="at most 128 dynamic layers"):
        SM103ExpertMoverRuntime(too_many, storage=SimpleNamespace(device=0), kernel_cache=Path("/tmp"))


def test_mover_runtime_rejects_warm_orders_without_reserved_spares():
    """SM103ExpertMoverRuntime must fail closed when warm_orders are passed with elastic_reserved_spares=0."""
    from hyperflare_recipes.components.sm103_expert_mover import SM103ExpertMoverRuntime

    with pytest.raises(ValueError, match="elastic_reserved_spares >= 1"):
        SM103ExpertMoverRuntime(
            [(object(), object())],
            storage=SimpleNamespace(device=0),
            kernel_cache=Path("/tmp"),
            elastic_reserved_spares=0,
            warm_orders=[torch.arange(4, dtype=torch.int32)],
        )


def test_prepared_shadow_lookahead_run_workspace_slicing_and_validation(monkeypatch):
    """PreparedShadowLookahead.run() must slice shared workspace buffers to (rows, experts) and reject invalid workspaces."""
    import flashinfer.gemm as fi_gemm
    import hyperflare_recipes.components.sm103_shadow_lookahead as sl_mod

    mm_calls: list[torch.Tensor] = []
    pub_calls: list[tuple] = []

    def _fake_mm(a, b, *, out, out_dtype, backend, workspace_buffer):
        del a, b, out_dtype, backend, workspace_buffer
        mm_calls.append(out)
        out.fill_(2.0)
        return out

    fake_binding = SimpleNamespace(
        launch_shadow_lookahead_publish=lambda *args: pub_calls.append(args)
    )
    monkeypatch.setattr(sl_mod, "prepare_mover", lambda _cache: fake_binding)
    monkeypatch.setattr(fi_gemm, "mm_bf16", _fake_mm)

    cfg = sl_mod.ShadowLookaheadConfig(
        target_layer_idx=1,
        num_host_experts=6,
        top_k=2,
        max_prefetch=2,
    )
    lookahead = object.__new__(sl_mod.PreparedShadowLookahead)
    lookahead.config = cfg
    lookahead.num_experts = 6
    lookahead.hidden_size = 8
    lookahead.device = torch.device("cpu")
    lookahead.binding = fake_binding
    lookahead.weight = torch.ones((6, 8), dtype=torch.bfloat16)
    lookahead.logit_bias = torch.ones((6,), dtype=torch.bfloat16)
    lookahead.correction_bias = torch.zeros((6,), dtype=torch.float32)
    live_map = torch.full((6,), -1, dtype=torch.int32)
    qhdr = torch.zeros((256,), dtype=torch.uint8)
    ws_buf = torch.zeros((1024,), dtype=torch.uint8)

    # Shared workspace larger than (rows=2, experts=6): slice cleanly without touching tail elements.
    out_ws = torch.full((8, 12), 9.0, dtype=torch.bfloat16)
    x = torch.ones((2, 8), dtype=torch.bfloat16)
    logits = lookahead.run(
        x,
        target_live_slot_map=live_map,
        queue_header=qhdr,
        out_logits=out_ws,
        workspace_buffer=ws_buf,
    )
    assert logits.shape == (2, 6)
    assert logits.data_ptr() == out_ws.data_ptr()
    assert len(mm_calls) == 1 and mm_calls[0].shape == (2, 6)
    assert len(pub_calls) == 1 and pub_calls[0][0].shape == (2, 6)
    assert bool((logits == 3.0).all())
    assert bool((out_ws.view(-1)[12:] == 9.0).all())

    # Reject half-configured workspace, non-contiguous buffer, wrong dtype, oversized output, and non-2D input.
    with pytest.raises(ValueError, match="both out_logits and workspace_buffer"):
        lookahead.run(x, target_live_slot_map=live_map, queue_header=qhdr, out_logits=out_ws)
    with pytest.raises(ValueError, match="both out_logits and workspace_buffer"):
        lookahead.run(x, target_live_slot_map=live_map, queue_header=qhdr, workspace_buffer=ws_buf)
    with pytest.raises(ValueError, match="contiguous"):
        lookahead.run(
            x,
            target_live_slot_map=live_map,
            queue_header=qhdr,
            out_logits=torch.zeros((12, 8), dtype=torch.bfloat16).t(),
            workspace_buffer=ws_buf,
        )
    with pytest.raises(ValueError, match="2D bfloat16"):
        lookahead.run(
            x,
            target_live_slot_map=live_map,
            queue_header=qhdr,
            out_logits=torch.zeros((8, 12), dtype=torch.float32),
            workspace_buffer=ws_buf,
        )
    with pytest.raises(ValueError, match="exceeds workspace"):
        lookahead.run(
            x,
            target_live_slot_map=live_map,
            queue_header=qhdr,
            out_logits=torch.zeros((1, 6), dtype=torch.bfloat16),
            workspace_buffer=ws_buf,
        )
    with pytest.raises(ValueError, match="2D"):
        lookahead.run(
            torch.ones((1, 2, 8), dtype=torch.bfloat16),
            target_live_slot_map=live_map,
            queue_header=qhdr,
        )


def test_shadow_lookahead_rejects_non_contiguous_out_logits(monkeypatch):
    """run_sm103_shadow_lookahead must fail closed on non-contiguous out_logits scratch."""
    import hyperflare_recipes.components.sm103_shadow_lookahead as sl_mod

    monkeypatch.setattr(sl_mod, "prepare_mover", lambda _cache: SimpleNamespace())
    non_contig = torch.zeros((4, 16), dtype=torch.bfloat16).t()
    assert not non_contig.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        sl_mod._shadow_lookahead_op(
            torch.zeros((2, 8), dtype=torch.bfloat16),
            torch.zeros((4, 8), dtype=torch.bfloat16),
            None,
            None,
            torch.zeros((4,), dtype=torch.int32),
            torch.zeros((256,), dtype=torch.uint8),
            None,
            None,
            non_contig,
            torch.zeros((64,), dtype=torch.uint8),
            0,
            4,
            2,
            1,
            0,
            False,
            0,
            "/tmp",
        )
