# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for tiered_moe_demand_and_remap ops, kernel cache hashing, and P8 dispatch."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode


def _make_fake_demand_state(E: int, L: int = 1, s_active: int = 64):
    total = L * E
    dir_meta = torch.zeros((16 + 4 * L,), dtype=torch.int64)
    state_reads = [
        torch.zeros((256 + 64 * 64 + 256 * 8,), dtype=torch.uint8),  # control
        torch.zeros((256,), dtype=torch.int64),                      # dev_comp
        torch.full((total,), -1, dtype=torch.int32),                 # vram_slot
        torch.full((total,), -1, dtype=torch.int32),                 # ram_slot
        torch.full((total,), -1, dtype=torch.int32),                 # inflight_slot
        torch.zeros((total,), dtype=torch.int32),                    # inflight_is_bypass
        torch.full((total,), -1, dtype=torch.int32),                 # inflight_comp
        torch.zeros((total,), dtype=torch.int64),                    # inflight_cookie
        torch.full((total,), -1, dtype=torch.int32),                 # ram_inflight_slot
        torch.full((total,), -1, dtype=torch.int32),                 # ram_inflight_comp
        torch.zeros((total,), dtype=torch.int64),                    # ram_inflight_cookie
        torch.zeros((total,), dtype=torch.int32),                    # admit_score
        torch.full((total,), -1, dtype=torch.int32),                 # vram_owner
        torch.zeros((total,), dtype=torch.int64),                    # vram_last_use
        torch.zeros((total,), dtype=torch.int64),                    # vram_pin_step
        torch.full((total,), -1, dtype=torch.int32),                 # vram_slot_comp
        torch.zeros((total,), dtype=torch.int64),                    # vram_slot_cookie
        torch.full((total,), -1, dtype=torch.int32),                 # ram_owner
        torch.zeros((total,), dtype=torch.int64),                    # ram_last_use
        torch.full((total,), -1, dtype=torch.int32),                 # ram_slot_comp
        torch.zeros((total,), dtype=torch.int64),                    # ram_slot_cookie
    ]
    active_count = torch.zeros((1,), dtype=torch.int32)
    active_reads = [
        torch.zeros((s_active,), dtype=torch.int32),
        torch.zeros((s_active,), dtype=torch.int32),
        torch.full((s_active,), -1, dtype=torch.int32),
        torch.zeros((s_active,), dtype=torch.int64),
    ]
    return dir_meta, state_reads, active_count, active_reads


@pytest.mark.parametrize("E", [1, 7, 31, 32, 33, 65, 383, 384, 385, 1024])
@pytest.mark.parametrize("T_cap,direct_p8", [(7, 0), (28, 1)])
def test_op_demand_and_remap_fake_tensor_contract_across_arbitrary_experts(E: int, T_cap: int, direct_p8: int):
    """FakeTensor execution of flare::tiered_moe_demand_and_remap preserves schema across arbitrary E."""
    from hyperflare_recipes.components.tiered_moe.ops import _op_demand_and_remap, _op_demand_and_wait

    top_k = min(10, max(1, E))
    s_active = min(max(E, 8), 256)
    with FakeTensorMode():
        dir_meta, state_reads, active_count, active_reads = _make_fake_demand_state(E, s_active=s_active)
        route_ids = torch.zeros((T_cap, top_k), dtype=torch.int32)
        route_weights = torch.ones((T_cap, top_k), dtype=torch.float32)
        num_valid = torch.tensor([T_cap], dtype=torch.int32)
        out_local_ids = torch.empty_like(route_ids)
        out_weights = torch.empty_like(route_weights)

        _op_demand_and_remap(
            dir_meta, state_reads, active_count, active_reads,
            route_ids, route_weights, num_valid,
            out_local_ids, out_weights,
            0, E, s_active, -1, -1, "/tmp/tiered-moe-fake-cache",
            0, 0, 0, None, None, None, None, 1, direct_p8,
        )
        assert out_local_ids.shape == (T_cap, top_k)
        assert out_weights.shape == (T_cap, top_k)

        if direct_p8 == 0:
            _op_demand_and_wait(
                dir_meta, state_reads, active_count, active_reads,
                route_ids, route_weights, num_valid,
                out_local_ids, out_weights,
                0, E, s_active, -1, -1, "/tmp/tiered-moe-fake-cache",
            )
            assert out_local_ids.shape == (T_cap, top_k)


def test_tiered_moe_kernel_initialize_rejects_cpu_without_creating_cache_dir(tmp_path, monkeypatch):
    """tiered_moe_kernel.initialize rejects CPU-only hosts cleanly without mutating the cache directory."""
    import hyperflare_recipes.components.tiered_moe_kernel as kernel_pkg

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cache_dir = tmp_path / "unused_cache"
    with pytest.raises(RuntimeError, match="require a CUDA device"):
        kernel_pkg.initialize(cache_dir)
    assert not cache_dir.exists()


def test_tiered_moe_kernel_build_hashes_demand_and_wait_source(tmp_path, monkeypatch):
    """tiered_moe_kernel._build includes demand_and_wait.cu in the compiled sources and digest path."""
    import torch.utils.cpp_extension as cpp_ext
    from ignition.components import async_transfer
    import hyperflare_recipes.components.tiered_moe_kernel as kernel_pkg

    recorded: dict[str, object] = {}

    def _fake_load(**kwargs):
        recorded.update(kwargs)
        return SimpleNamespace(name=kwargs["name"])

    monkeypatch.setattr(cpp_ext, "load", _fake_load)
    kernel_pkg._build.cache_clear()
    try:
        mod = kernel_pkg._build(tmp_path, 12, 0)
        assert mod.name == "flare_tiered_moe_offload"
        sources = [Path(s).name for s in recorded["sources"]]
        assert "demand_and_wait.cu" in sources
        assert str(async_transfer.include_dir()) in recorded["extra_include_paths"]
        assert "-gencode=arch=compute_120a,code=sm_120a" in recorded["extra_cuda_cflags"]
        build_dir = Path(recorded["build_directory"])
        assert build_dir.parent == tmp_path / "tiered-moe-offload"
        assert len(build_dir.name) == 64
    finally:
        kernel_pkg._build.cache_clear()


@pytest.mark.parametrize(
    "E,T_cap,top_k,s_active",
    [(384, 7, 10, 256), (384, 25, 10, 256), (385, 28, 8, 256), (384, 28, 10, 256)],
)
def test_trellis_p8_demand_remap_dispatch_forwards_direct_p8_and_bounds(
    tmp_path, monkeypatch, E: int, T_cap: int, top_k: int, s_active: int,
):
    """Demand-only TrellisMX P8 decode dispatches _op_demand_and_remap with direct_p8_mode=1."""
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod
    from hyperflare_recipes.components.tiered_moe.experts import PreparedTieredRoutedExperts
    from hyperflare_recipes.components.tiered_moe.packer import OffloadedTrellisLayer, TieredMoeConfig

    demand_calls: list[tuple] = []
    wait_calls: list[tuple] = []

    class _StubStaged:
        plan = "stub_plan"

        def __call__(self, src, ids, wts, **_kw):
            return torch.zeros_like(src)

    monkeypatch.setattr(experts_mod, "_op_demand_and_remap", lambda *args: demand_calls.append(args))
    monkeypatch.setattr(experts_mod, "_op_wait_and_bind_p8", lambda *args: wait_calls.append(args))
    monkeypatch.setattr(experts_mod, "PreparedRoutedExperts", lambda *a, **kw: _StubStaged())

    H, inter = 64, 32
    p8_rt = SimpleNamespace(
        w13_expert_base_upload=torch.zeros((2 * E,), dtype=torch.int64),
        w2_expert_base=torch.zeros((E,), dtype=torch.int64),
    )
    z = torch.zeros((1,), dtype=torch.uint8)
    lay = OffloadedTrellisLayer(
        w13_sfb=z, w2_sfb=z, scale_component_packed=z,
        ones=torch.ones((1,), dtype=torch.float32),
        expert_rate=torch.zeros((E,), dtype=torch.int32),
        sentinel=z, zero_lut=z, zero_rotation=z,
        num_experts=E, hidden_size=H, intermediate_size=inter,
        global_intermediate_size=inter, top_k=top_k, swiglu_limit=7.0, layer=0,
    )
    lay.bind_p8_runtime(p8_rt, {})
    cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=E,
        hidden_size=H,
        intermediate_size=inter,
        top_k=top_k,
        extents_dir=tmp_path / "extents",
        predictor_mode="none",
        s_active_decode=s_active,
        s_active_prefill=s_active,
        max_decode_tokens=32,
    )
    dir_meta, state_reads, active_count, active_reads = _make_fake_demand_state(E, s_active=s_active)
    rt = SimpleNamespace(
        stream_handle=0,
        is_trellis_p8=True,
        layout=SimpleNamespace(atoms_per_expert=3, atom_bytes=0, sfb_aligned_bytes=0, i_atom=0, n64_repack=False),
        config=cfg,
        layer_scales=(lay,),
        horizons_for_layer=lambda _l: (-1, -1),
        router_weights=(),
        router_biases=(),
        layer_pred_weights={},
        layer_pred_meta={},
        shadow_shared_weights=[],
        layer_inv_h_scale={},
        trellis_layer_experts=(object(),),
        dir_meta=dir_meta,
        _state_reads=state_reads,
        active_count=active_count,
        _active_reads=active_reads,
        vram_slot_byte_off=torch.zeros((E,), dtype=torch.int64),
        ram_slot_byte_off=torch.zeros((E,), dtype=torch.int64),
        expert_rate_all=torch.zeros((E,), dtype=torch.int32),
        rate_bytes=torch.tensor([4096], dtype=torch.int64),
        num_rates=1,
        feat_scratch=torch.zeros((16,), dtype=torch.uint8),
        cache_dir=str(tmp_path / "cache"),
        device_pool=torch.zeros((4096,), dtype=torch.uint8),
        trellis_unpack_scratch=torch.zeros((4096,), dtype=torch.uint8),
        enable_ram_writeback=False,
    )
    src = torch.zeros((T_cap, H), dtype=torch.bfloat16)
    ids = torch.zeros((T_cap, top_k), dtype=torch.int32)
    wts = torch.full((T_cap, top_k), 1.0 / top_k, dtype=torch.float32)
    out = torch.zeros((T_cap, H), dtype=torch.bfloat16)
    op = PreparedTieredRoutedExperts(src, rt, 0, ids, wts, out, session=None, name="l0.experts")
    if T_cap * top_k <= s_active:
        assert op.is_tiled_prefill is False
        op(src, ids, wts)
        assert len(demand_calls) == 1
        assert len(wait_calls) == 1
        call = demand_calls[0]
        assert call[10] == E
        assert call[11] == s_active
        assert call[12] == -1 and call[13] == -1
        assert call[-1] == 1  # direct_p8_mode
    else:
        assert op.is_tiled_prefill is True
