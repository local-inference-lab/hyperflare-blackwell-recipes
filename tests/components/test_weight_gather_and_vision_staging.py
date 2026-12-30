# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and gated CUDA/TP tests for weight_gather, deepseek_vision staging/bounds, vision_staging, side_streams, and ReadinessTimings."""

from __future__ import annotations

from datetime import timedelta
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components import (
    deepseek_vision,
    delivered_fp8_projection,
    side_streams,
    sm103_projection,
)
from hyperflare_recipes.components import weight_gather
from hyperflare_recipes.components.deepseek_vision import (
    PrefillVisionInputs,
    PreparedVisionGeneration,
    VisionInputs,
    VisionScratch,
    VisionState,
    _tensors_alias,
    _validate_staged_examples_disjoint,
    carve_examples,
    staging_example_donors,
)
from hyperflare_recipes.components.delivered_fp8_projection import (
    DeliveredFP8Projection,
    _readiness_max_intervals,
)
from hyperflare_recipes.components.collectives import StreamEventSlot
from hyperflare_recipes.components.vision_staging import stage_copies
from hyperflare_recipes.components.weight_gather import (
    BOUND_CUR_LAYER,
    BOUND_NEXT_LAYER,
    DS41AttentionWeightGatherer,
    PendingDS41AllGather,
    PendingDS41QbWoaGather,
    PendingDS41WoaGather,
    PendingDS41WobGather,
    WeightGatherCapabilities,
    WeightGatherPolicy,
    _WeightGatherOp,
    _exec_gather,
    _extract_ds41_shard_views,
    _precompact_wob_config,
    _prepack_pair_u8,
    _resolve_runtime_capabilities,
    _run_on_aux_scratch_views_dma_only,
    _weight_dma_gather_unpack_qb_views,
    _weight_dma_gather_unpack_woa_views,
    _weight_dma_unpack_wob_views_on_aux,
    full_ds41_attention_template,
    is_gatherable_ds41_attention,
    reconstruct_ds41_attention_asymmetric_packed,
    reconstruct_ds41_attention_from_rank_shards,
    reconstruct_ds41_attention_scratch_views,
)
from ignition.preparation.scratch import ScratchArena


def _full_policy_namespace(**overrides):
    defaults = dict(
        weight_prepack=True,
        phased_wg_l1_19=True,
        asym_wg_dma=True,
        asym_wob_phased=True,
        wg_scratch_views=True,
        wg_segmented_dma=True,
        wg_woa_views3=True,
        wg_decouple_wob=True,
        wob_double_buf=True,
        vec_unpack_views3=True,
        direct_dst_wg=False,
        precompact_wob_mode="off",
        unpack_evict_first=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_weight_gather_policy_typed_mapping_and_validation():
    default = WeightGatherPolicy.from_policy(None)
    assert default == WeightGatherPolicy()
    assert default.direct_dst_wg is False
    assert default.precompact_wob_mode == "off"
    assert default.unpack_evict_first is False
    assert WeightGatherPolicy.from_policy(default) is default

    nested = SimpleNamespace(
        prefill=_full_policy_namespace(
            weight_prepack=False,
            direct_dst_wg=True,
            precompact_wob_mode="l0",
            unpack_evict_first=True,
            vec_unpack_views3=False,
        )
    )
    resolved = WeightGatherPolicy.from_policy(nested)
    assert resolved.weight_prepack is False
    assert resolved.direct_dst_wg is True
    assert resolved.precompact_wob_mode == "l0"
    assert resolved.unpack_evict_first is True
    assert resolved.vec_unpack_views3 is False
    assert resolved.phased_wg_l1_19 is True

    # Missing fields must fail closed instead of silently defaulting.
    incomplete = SimpleNamespace(prefill=SimpleNamespace(weight_prepack=True))
    with pytest.raises(TypeError, match="missing required WeightGatherPolicy fields"):
        WeightGatherPolicy.from_policy(incomplete)

    assert _precompact_wob_config("off", 20) == (frozenset(), False)
    assert _precompact_wob_config("", 20) == (frozenset(), False)
    assert _precompact_wob_config("l0", 20) == (frozenset({0}), True)
    assert _precompact_wob_config("l0", 0) == (frozenset(), True)
    assert _precompact_wob_config("hiprio", 20) == (frozenset(), True)
    assert _precompact_wob_config("all", 3) == (frozenset({0, 1, 2}), False)
    with pytest.raises(ValueError, match="precompact_wob_mode"):
        _precompact_wob_config("bogus", 20)
    with pytest.raises(ValueError, match="precompact_wob_mode"):
        WeightGatherPolicy(precompact_wob_mode="bogus")


def test_runtime_capabilities_explicit_and_fail_closed():
    assert _resolve_runtime_capabilities(None) == WeightGatherCapabilities()
    full_rt = SimpleNamespace(
        all_gather_to_scratch=lambda *a, **kw: (),
        release_all_gather_scratch=lambda *a, **kw: None,
        supports_segmented_all_gather=lambda: True,
        all_gather_segments_to_scratch=lambda *a, **kw: (),
        all_gather_to_dst=lambda *a, **kw: None,
        all_gather_to_dst_targets=lambda *a, **kw: None,
    )
    assert _resolve_runtime_capabilities(full_rt) == WeightGatherCapabilities(
        asym_all_gather=True,
        scratch_views=True,
        segmented_all_gather=True,
        all_gather_to_dst=True,
        direct_dst_targets=True,
    )
    assert (
        _resolve_runtime_capabilities(full_rt, is_roce=True)
        == WeightGatherCapabilities()
    )

    # Probe failures must propagate rather than silently downgrading.
    def _boom():
        raise RuntimeError("driver probe failed")

    broken_rt = SimpleNamespace(
        supports_segmented_all_gather=_boom,
        all_gather_segments_to_scratch=lambda *a, **kw: (),
    )
    with pytest.raises(RuntimeError, match="driver probe failed"):
        _resolve_runtime_capabilities(broken_rt)

    # DS41AttentionWeightGatherer fails closed when requested policy modes are unsupported by runtime.
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
    from b12x.quantization.mxfp8 import MXFP8Rows

    config_text = {
        "num_attention_heads": 2,
        "head_dim": 128,
        "q_lora_rank": 128,
        "o_groups": 2,
        "o_lora_rank": 128,
        "hidden_size": 256,
    }
    qb_w = MXFP8LinearWeight(
        weight=MXFP8Rows(
            values=torch.zeros((128, 128), dtype=torch.uint8).view(torch.float8_e4m3fn),
            scale_rows=None,
            scale_mma=torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
            .view(torch.float8_e8m0fnu)
            .permute(3, 4, 1, 5, 2, 0),
        ),
        in_features=128,
        padded_in_features=128,
        out_features=128,
    )
    wo_a = MXFP8Rows(
        values=torch.zeros((1, 128, 128), dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .permute(1, 2, 0),
        scale_rows=None,
        scale_mma=torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
        .view(torch.float8_e8m0fnu)
        .permute(3, 4, 1, 5, 2, 0),
        values_tiled=None,
    )
    wo_b = MXFP8Rows(
        values=torch.zeros((256, 128), dtype=torch.uint8).view(torch.float8_e4m3fn),
        scale_rows=None,
        scale_mma=torch.zeros((1, 2, 1, 32, 4, 4), dtype=torch.uint8)
        .view(torch.float8_e8m0fnu)
        .permute(3, 4, 1, 5, 2, 0),
        values_tiled=None,
    )
    layer_weights = [
        {
            "q_b": qb_w,
            "output": WOProjectionMXFP8Weights(
                wo_a=wo_a,
                wo_b=wo_b,
                groups=1,
                group_width=128,
                rank=128,
                hidden=256,
                sfb_k_replicated=False,
            ),
        }
    ]
    non_dma_rt = SimpleNamespace(
        world_size=2,
        rank=0,
        pipe_bytes=16 << 20,
        all_gather=lambda *a, **kw: None,
    )
    for bad_policy, pattern in (
        (WeightGatherPolicy(direct_dst_wg=True), "direct_dst_wg=True"),
        (
            WeightGatherPolicy(
                asym_wg_dma=True,
                wg_scratch_views=False,
                wg_segmented_dma=False,
                wg_decouple_wob=False,
            ),
            "asym_wg_dma=True",
        ),
        (
            WeightGatherPolicy(
                asym_wg_dma=False,
                wg_scratch_views=True,
                wg_segmented_dma=False,
                wg_decouple_wob=False,
            ),
            "wg_scratch_views=True",
        ),
        (
            WeightGatherPolicy(
                asym_wg_dma=False,
                wg_scratch_views=False,
                wg_segmented_dma=False,
                wg_decouple_wob=True,
            ),
            "wg_decouple_wob=True",
        ),
    ):
        with pytest.raises(RuntimeError, match=pattern):
            DS41AttentionWeightGatherer(
                layer_weights,
                config_text,
                world_size=2,
                runtime=non_dma_rt,
                coordinator=None,
                session=None,
                name="test",
                device=torch.device("cpu"),
                policy=bad_policy,
            )


def test_weight_gather_register_parallel_enforces_default_reserve_sms(monkeypatch):
    monkeypatch.setattr(weight_gather, "_roce_reserve_sms", lambda rt: rt.pipe_blocks)
    gatherer = DS41AttentionWeightGatherer.__new__(DS41AttentionWeightGatherer)
    gatherer.device = torch.device("cpu")
    gatherer.stream_handle = 0
    gatherer.is_roce = False
    gatherer.runtime = SimpleNamespace(pipe_blocks=6)
    gatherer._gathers = [
        SimpleNamespace(single=False, plan=SimpleNamespace(name="wg_plan"))
    ]

    arena = ScratchArena("cpu")
    undersized = SimpleNamespace(name="moe_plan_0")
    arena.register_cooperative_plan(undersized, reserve_sms=0)
    with pytest.raises(ValueError, match="requires at least 2 reserved SMs"):
        gatherer.register_parallel(arena, (undersized,))

    sized = SimpleNamespace(name="moe_plan_2")
    arena.register_cooperative_plan(sized, reserve_sms=2)
    gatherer.register_parallel(arena, (sized,))
    assert arena.reserve_sms_floor == 2

    # RoCE defaults to _roce_reserve_sms(runtime).
    gatherer.is_roce = True
    roce_arena = ScratchArena("cpu")
    roce_small = SimpleNamespace(name="moe_plan_4")
    roce_arena.register_cooperative_plan(roce_small, reserve_sms=4)
    with pytest.raises(ValueError, match="requires at least 6 reserved SMs"):
        gatherer.register_parallel(roce_arena, (roce_small,))
    roce_ok = SimpleNamespace(name="moe_plan_6")
    roce_arena.register_cooperative_plan(roce_ok, reserve_sms=6)
    gatherer.register_parallel(roce_arena, (roce_ok,))
    assert roce_arena.reserve_sms_floor == 6

    # Invalid reserve_sms fails unconditionally.
    for bad in (-1, True, "2"):
        with pytest.raises(ValueError, match="non-negative integer"):
            gatherer.register_parallel(arena, (sized,), reserve_sms=bad)


def test_deferred_wob_unpack_state_machine_and_fail_closed(monkeypatch):
    captured: list[tuple] = []

    def _fake_unpack(*args):
        captured.append(args)

    monkeypatch.setattr(
        weight_gather, "_weight_dma_unpack_wob_views_on_aux", _fake_unpack
    )

    gatherer = DS41AttentionWeightGatherer.__new__(DS41AttentionWeightGatherer)
    gatherer.use_aux_stream = False
    gatherer.stream_handle = 0
    gatherer.policy = WeightGatherPolicy()
    gatherer.geom = SimpleNamespace(
        world=3,
        hidden_size=4,
        local_o_cols=4,
        full_o_cols=4,
        o_groups=1,
        local_groups=1,
        o_lora_rank=4,
        group_width=4,
        wo_a_m_tiles=1,
        wo_a_k_tiles=1,
        wo_b_m_tiles=1,
        local_wo_b_k_tiles=1,
        full_wo_b_k_tiles=1,
        sfb_k_replicated=False,
    )

    # No-op when deferred_unpack_args is None.
    plain = PendingDS41WobGather(
        layer_index=0, wob_vals_bufs=(), wob_sc_bufs=(), done_ev=None
    )
    assert gatherer.start_wo_b_unpack(plain, []) is plain
    assert captured == []

    # Deferred unpack path invokes the custom op and returns a dataclasses.replace copy clearing deferred args.
    wob_pre = torch.zeros((4,), dtype=torch.uint8)
    wob_vals_out = torch.zeros((4, 4), dtype=torch.float8_e4m3fn)
    wob_sc_out = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    woa_vals_out = torch.zeros((1, 4, 4), dtype=torch.float8_e4m3fn)
    woa_sc_out = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    tok = torch.zeros((1,), dtype=torch.int32)
    dep = torch.zeros((1,), dtype=torch.float32)
    pending = PendingDS41WobGather(
        layer_index=2,
        wob_vals_bufs=(),
        wob_sc_bufs=(),
        done_ev=None,
        wob_vals_out=wob_vals_out,
        wob_sc_out=wob_sc_out,
        woa_vals_out=woa_vals_out,
        woa_sc_out=woa_sc_out,
        wob_packed=True,
        wob_asym=True,
        deferred_unpack_args=(wob_pre, 7, True, tok),
    )

    updated = gatherer.start_wo_b_unpack(pending, [dep])
    assert updated is not pending
    assert updated.deferred_unpack_args is None
    assert updated.layer_index == 2
    assert updated.wob_vals_out is wob_vals_out
    assert pending.deferred_unpack_args is not None
    assert len(captured) == 1
    assert captured[0][5] == 7
    assert captured[0][-1] is True

    # wait_wob, finish_wo, and finish_wo_only all auto-trigger start_wo_b_unpack for deferred PendingDS41WobGather.
    captured.clear()
    gatherer.wait_wob(pending, [dep])
    assert len(captured) == 1

    captured.clear()
    pending_woa = PendingDS41WoaGather(
        layer_index=2,
        woa_vals_bufs=(),
        woa_sc_bufs=(),
        done_ev=None,
        woa_vals_out=woa_vals_out,
        woa_sc_out=woa_sc_out,
    )
    gatherer.finish_wo(pending_woa, pending, [dep])
    assert len(captured) == 1

    captured.clear()
    gatherer.finish_wo_only(pending, [dep])
    assert len(captured) == 1

    # Direct op fails closed when _pending_dma_views is None (no silent fallback to _exec_gather_to_scratch).
    op = _WeightGatherOp(SimpleNamespace(runtime=None, plan=None), (4, 4), (12, 4))
    assert op._pending_dma_views is None
    with pytest.raises(RuntimeError, match="requires pending DMA scratch views"):
        _weight_dma_unpack_wob_views_on_aux(
            wob_pre,
            wob_vals_out,
            wob_sc_out,
            tok,
            [dep],
            op.handle,
            3,
            4,
            4,
            4,
            1,
            1,
            1,
            0,
            -1,
            -1,
            False,
        )

    # Enqueueing dma_only while prior scratch views are still pending fails closed.
    op._pending_dma_views = (torch.zeros((4,), dtype=torch.uint8),)
    with pytest.raises(RuntimeError, match="still pending"):
        _run_on_aux_scratch_views_dma_only(op, wob_pre, None, 0, -1)


def test_vec_unpack_views3_is_per_op_not_process_global():
    assert not hasattr(weight_gather, "_VEC_UNPACK_VIEWS3")
    assert not hasattr(weight_gather, "vec_unpack_views3_enabled")
    assert not hasattr(weight_gather, "_exec_gather_with_compact")

    dummy_gather = SimpleNamespace(runtime=None, plan=None)
    op_vec = _WeightGatherOp(dummy_gather, (4, 4), (12, 4), vec_unpack_views3=True)
    op_narrow = _WeightGatherOp(
        dummy_gather, (4, 4), (12, 4), vec_unpack_views3=False, hiprio_compact=True
    )
    assert op_vec.vec_unpack_views3 is True
    assert op_narrow.vec_unpack_views3 is False
    assert not hasattr(op_vec, "compact_buf")
    assert op_vec._compact_in_ev is None
    assert op_vec._compact_done_ev is None
    assert isinstance(op_narrow._compact_in_ev, StreamEventSlot)
    assert isinstance(op_narrow._compact_done_ev, StreamEventSlot)


def _make_synthetic_ds41_shards(
    *,
    world: int = 3,
    num_heads: int = 5,
    head_dim: int = 128,
    q_lora_rank: int = 128,
    o_groups: int = 5,
    o_lora_rank: int = 128,
    hidden_size: int = 256,
    device: torch.device | str = "cpu",
    seed: int = 17,
):
    """Build synthetic rank-sharded DS41 attention MXFP8 weights and their unsharded ground truth."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
    from b12x.quantization.mxfp8 import MXFP8Rows

    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    config_text = {
        "num_attention_heads": num_heads,
        "head_dim": head_dim,
        "q_lora_rank": q_lora_rank,
        "o_groups": o_groups,
        "o_lora_rank": o_lora_rank,
        "hidden_size": hidden_size,
    }
    full_q_rows = num_heads * head_dim
    group_width = full_q_rows // o_groups
    full_o_cols = o_groups * o_lora_rank
    full_q_m_tiles = full_q_rows // 128
    q_k_tiles = q_lora_rank // 128
    wo_a_m_tiles = o_lora_rank // 128
    wo_a_k_tiles = group_width // 128
    wo_b_m_tiles = hidden_size // 128
    full_wo_b_k_tiles = full_o_cols // 128

    local_q_m_tiles = (full_q_m_tiles + world - 1) // world
    local_q_rows = local_q_m_tiles * 128
    local_groups = (o_groups + world - 1) // world
    local_o_cols = local_groups * o_lora_rank
    local_wo_b_k_tiles = local_o_cols // 128

    def _rand_u8(shape):
        return torch.randint(1, 250, shape, dtype=torch.uint8, generator=gen).to(dev)

    ref_qb_vals = _rand_u8((full_q_rows, q_lora_rank))
    ref_qb_sc = _rand_u8((1, full_q_m_tiles, q_k_tiles, 32, 4, 4))
    ref_woa_vals = _rand_u8((o_groups, o_lora_rank, group_width))
    ref_woa_sc = _rand_u8((o_groups, wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4))
    ref_wob_vals = _rand_u8((hidden_size, full_o_cols))
    ref_wob_sc = _rand_u8((1, wo_b_m_tiles, full_wo_b_k_tiles, 32, 4, 4))

    shards: list[dict[str, object]] = []
    for r in range(world):
        # Poison unused tail padding on the last rank so any padding leakage fails assertions.
        qb_v = torch.full(
            (local_q_rows, q_lora_rank), 0xCC, dtype=torch.uint8, device=dev
        )
        r0 = r * local_q_rows
        r1 = min(r0 + local_q_rows, full_q_rows)
        if r1 > r0:
            qb_v[: r1 - r0].copy_(ref_qb_vals[r0:r1])

        qb_s = torch.full(
            (1, local_q_m_tiles, q_k_tiles, 32, 4, 4),
            0xCD,
            dtype=torch.uint8,
            device=dev,
        )
        t0 = r * local_q_m_tiles
        t1 = min(t0 + local_q_m_tiles, full_q_m_tiles)
        if t1 > t0:
            qb_s[0, : t1 - t0].copy_(ref_qb_sc[0, t0:t1])

        woa_v = torch.full(
            (local_groups, o_lora_rank, group_width),
            0xCE,
            dtype=torch.uint8,
            device=dev,
        )
        woa_s = torch.full(
            (local_groups, wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4),
            0xCF,
            dtype=torch.uint8,
            device=dev,
        )
        g0 = r * local_groups
        g1 = min(g0 + local_groups, o_groups)
        if g1 > g0:
            woa_v[: g1 - g0].copy_(ref_woa_vals[g0:g1])
            woa_s[: g1 - g0].copy_(ref_woa_sc[g0:g1])

        wob_v = torch.full(
            (hidden_size, local_o_cols), 0xD0, dtype=torch.uint8, device=dev
        )
        c0 = r * local_o_cols
        c1 = min(c0 + local_o_cols, full_o_cols)
        if c1 > c0:
            wob_v[:, : c1 - c0].copy_(ref_wob_vals[:, c0:c1])

        wob_s = torch.full(
            (1, wo_b_m_tiles, local_wo_b_k_tiles, 32, 4, 4),
            0xD1,
            dtype=torch.uint8,
            device=dev,
        )
        k0 = r * local_wo_b_k_tiles
        k1 = min(k0 + local_wo_b_k_tiles, full_wo_b_k_tiles)
        if k1 > k0:
            wob_s[0, :, : k1 - k0].copy_(ref_wob_sc[0, :, k0:k1])

        qb_w = MXFP8LinearWeight(
            weight=MXFP8Rows(
                values=qb_v.view(torch.float8_e4m3fn),
                scale_rows=None,
                scale_mma=qb_s.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            ),
            in_features=q_lora_rank,
            padded_in_features=q_lora_rank,
            out_features=local_q_rows,
        )
        woa_vals_view = (
            woa_v[0].view(torch.float8_e4m3fn)
            if local_groups == 1
            else woa_v.view(torch.float8_e4m3fn).permute(1, 2, 0)
        )
        wo_a = MXFP8Rows(
            values=woa_vals_view,
            scale_rows=None,
            scale_mma=woa_s.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            values_tiled=None,
        )
        wo_b = MXFP8Rows(
            values=wob_v.view(torch.float8_e4m3fn),
            scale_rows=None,
            scale_mma=wob_s.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            values_tiled=None,
        )
        shards.append(
            {
                "q_b": qb_w,
                "output": WOProjectionMXFP8Weights(
                    wo_a=wo_a,
                    wo_b=wo_b,
                    groups=local_groups,
                    group_width=group_width,
                    rank=o_lora_rank,
                    hidden=hidden_size,
                    sfb_k_replicated=False,
                ),
            }
        )

    ref = {
        "qb_vals": ref_qb_vals,
        "qb_sc": ref_qb_sc.permute(3, 4, 1, 5, 2, 0),
        "woa_vals": ref_woa_vals.permute(1, 2, 0),
        "woa_sc": ref_woa_sc.permute(3, 4, 1, 5, 2, 0),
        "wob_vals": ref_wob_vals,
        "wob_sc": ref_wob_sc.permute(3, 4, 1, 5, 2, 0),
    }
    return shards, config_text, ref


def _assert_gathered_matches_ref(gathered, ref):
    assert torch.equal(gathered.q_b.weight.values.view(torch.uint8), ref["qb_vals"])
    assert torch.equal(gathered.q_b.weight.scale_mma.view(torch.uint8), ref["qb_sc"])
    assert torch.equal(gathered.output.wo_a.values.view(torch.uint8), ref["woa_vals"])
    assert torch.equal(gathered.output.wo_a.scale_mma.view(torch.uint8), ref["woa_sc"])
    assert torch.equal(gathered.output.wo_b.values.view(torch.uint8), ref["wob_vals"])
    assert torch.equal(gathered.output.wo_b.scale_mma.view(torch.uint8), ref["wob_sc"])


def test_reconstruct_ds41_attention_helpers_cpu_parity():
    shards, cfg, ref = _make_synthetic_ds41_shards(world=3)

    # 1. Pure shard gather reconstruction (single-chunk and forced multi-chunk).
    w_single, counts_single = reconstruct_ds41_attention_from_rank_shards(shards, cfg)
    _assert_gathered_matches_ref(w_single, ref)
    assert all(c == 1 for c in counts_single.values())

    w_chunked, counts_chunked = reconstruct_ds41_attention_from_rank_shards(
        shards, cfg, max_shard_bytes=16384
    )
    _assert_gathered_matches_ref(w_chunked, ref)
    assert any(c > 1 for c in counts_chunked.values())

    # 2. Asymmetric packed reconstruction (both split_woa=True and split_woa=False).
    for split_woa in (True, False):
        w_asym, sb_map = reconstruct_ds41_attention_asymmetric_packed(
            shards, cfg, split_woa=split_woa, poison_byte=0xA5
        )
        _assert_gathered_matches_ref(w_asym, ref)
        assert sb_map["qb"][-1] < sb_map["qb"][0]
        assert sb_map["wob"][-1] < sb_map["wob"][0]

    # 3. Scratch-views reconstruction (asym=True and asym=False).
    for asym in (True, False):
        w_views = reconstruct_ds41_attention_scratch_views(
            shards, cfg, asym=asym, poison_byte=0x5A
        )
        _assert_gathered_matches_ref(w_views, ref)


def _make_stub_dma_runtime(*, world: int = 3, rank: int = 2):
    return SimpleNamespace(
        world_size=world,
        rank=rank,
        pipe_bytes=16 << 20,
        all_gather=lambda *a, **kw: None,
        all_gather_to_dst=lambda *a, **kw: None,
        all_gather_to_scratch=lambda *a, **kw: (),
        release_all_gather_scratch=lambda *a, **kw: None,
        supports_segmented_all_gather=lambda: True,
        all_gather_segments_to_scratch=lambda *a, **kw: (),
    )


class _CpuStubGatherShards:
    def __init__(self, source, output, *, runtime, coordinator, session, name):
        del source, output, coordinator, session, name
        self.runtime = runtime
        self.single = False
        self.pcie = True
        self.dma = True
        self.plan = SimpleNamespace(
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0)
        )

    def functional(self, *, session):
        del session
        return self


def test_bound_layer_weight_gather_copies_policy_and_runs_inherited_paths(monkeypatch):
    monkeypatch.setattr(weight_gather, "PreparedGatherShards", _CpuStubGatherShards)
    shards_l0, cfg, _ = _make_synthetic_ds41_shards(world=3, seed=11)
    shards_l1, _, _ = _make_synthetic_ds41_shards(world=3, seed=22)
    policy = WeightGatherPolicy(vec_unpack_views3=False)
    gatherer = DS41AttentionWeightGatherer(
        [shards_l0[2], shards_l1[2]],
        cfg,
        world_size=3,
        runtime=_make_stub_dma_runtime(world=3, rank=2),
        coordinator=None,
        session=None,
        name="bound_test",
        device=torch.device("cpu"),
        policy=policy,
    )
    bound = gatherer.bind_layer(0, 1)
    assert bound.policy is gatherer.policy
    assert bound.policy.vec_unpack_views3 is False

    # Enable decoupled aux flags on the bound facade to reach the start_wo decouple_wob vec_unpack_views3 site.
    bound.use_aux_stream = True
    bound.stream_handle = 1234
    bound._unpack_stream_handle = 2
    bound._wob_double_buf_static = True

    unpack_woa_calls: list[tuple] = []
    unpack_qb_calls: list[tuple] = []
    unpack_wob_calls: list[tuple] = []
    monkeypatch.setattr(
        weight_gather, "_weight_dma_gather_slice", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        weight_gather, "_weight_dma_gather_unpack_wob_views", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        weight_gather, "_weight_dma_unpack_wo_a", lambda *a: unpack_woa_calls.append(a)
    )
    monkeypatch.setattr(
        weight_gather, "_weight_dma_unpack_qb", lambda *a: unpack_qb_calls.append(a)
    )
    monkeypatch.setattr(
        weight_gather, "_weight_dma_unpack_wob", lambda *a: unpack_wob_calls.append(a)
    )
    monkeypatch.setattr(weight_gather, "_weight_event_wait", lambda *a, **kw: None)

    tok = torch.zeros((1,), dtype=torch.int32)
    dep = torch.zeros((1,), dtype=torch.float32)

    # 1. start_wo (decoupled wo_a path on bound facade)
    pending_wo = bound.start_wo(BOUND_CUR_LAYER, [dep], channel_token=tok)
    assert len(unpack_woa_calls) == 1
    assert unpack_woa_calls[-1][-1] is False
    assert pending_wo.layer_index == BOUND_CUR_LAYER

    # 2. unpack_waited_wo_a
    raw_woa = torch.zeros((3, 16), dtype=torch.bfloat16)
    p_woa = PendingDS41WoaGather(
        layer_index=BOUND_CUR_LAYER,
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        done_ev=bound._cur.ev_woa_done,
        woa_packed=True,
    )
    bound.unpack_waited_wo_a(p_woa)
    assert len(unpack_woa_calls) == 2
    assert unpack_woa_calls[-1][-1] is False

    # 3. finish_wo (packed raw wo_a -> routes through _weight_dma_unpack_wo_a with stream=0, done=-1)
    p_wob_done = PendingDS41WobGather(
        layer_index=BOUND_CUR_LAYER,
        wob_vals_bufs=(),
        wob_sc_bufs=(),
        done_ev=bound._cur.ev_wob_done,
        wob_vals_out=torch.zeros(
            (bound.geom.hidden_size, bound.geom.full_o_cols), dtype=torch.float8_e4m3fn
        ),
        wob_sc_out=torch.zeros(
            (1, bound.geom.wo_b_m_tiles, bound.geom.full_wo_b_k_tiles, 32, 4, 4),
            dtype=torch.uint8,
        ),
    )
    bound.finish_wo(p_woa, p_wob_done, [dep])
    assert len(unpack_woa_calls) == 3
    assert unpack_woa_calls[-1][17] == 0
    assert unpack_woa_calls[-1][18] == -1
    assert unpack_woa_calls[-1][-1] is False

    # 4. assemble_wo_a_from_pending
    bound.assemble_wo_a_from_pending(p_woa)
    assert len(unpack_woa_calls) == 4
    assert unpack_woa_calls[-1][17] == 0
    assert unpack_woa_calls[-1][-1] is False

    # 5. finish_all (packed qb/wo_a/wo_b all route through _weight_dma_unpack_* with stream=0, done=-1)
    p_all = PendingDS41AllGather(
        layer_index=BOUND_CUR_LAYER,
        qb_vals_bufs=(raw_woa,),
        qb_sc_bufs=(),
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        wob_vals_bufs=(raw_woa,),
        wob_sc_bufs=(),
        done_ev=bound._cur.ev_all_done,
        qb_packed=True,
        woa_packed=True,
        wob_packed=True,
    )
    bound.finish_all(p_all, [dep])
    assert len(unpack_qb_calls) == 1
    assert unpack_qb_calls[-1][10] == 0
    assert unpack_qb_calls[-1][11] == -1
    assert len(unpack_woa_calls) == 5
    assert unpack_woa_calls[-1][17] == 0
    assert unpack_woa_calls[-1][-1] is False
    assert len(unpack_wob_calls) == 1
    assert unpack_wob_calls[-1][12] == 0
    assert unpack_wob_calls[-1][13] == -1

    # 6. start_wob + unpack_layer on BOUND_NEXT_LAYER
    p_qb_woa = PendingDS41QbWoaGather(
        layer_index=BOUND_NEXT_LAYER,
        qb_vals_bufs=(),
        qb_sc_bufs=(),
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        done_ev=bound._nxt.ev_qb_woa_done,
        qb_packed=True,
        woa_packed=True,
        qb_vals_out=torch.zeros(
            (bound.geom.full_q_rows, bound.geom.q_lora_rank), dtype=torch.float8_e4m3fn
        ),
        qb_sc_out=torch.zeros(
            (1, bound.geom.full_q_m_tiles, bound.geom.q_k_tiles, 32, 4, 4),
            dtype=torch.uint8,
        ),
    )
    bound.start_wob(BOUND_NEXT_LAYER, [dep], channel_token=tok, pending_qb_woa=p_qb_woa)
    assert len(unpack_woa_calls) == 6
    assert unpack_woa_calls[-1][-1] is False

    p_wob_no_out = PendingDS41WobGather(
        layer_index=BOUND_NEXT_LAYER,
        wob_vals_bufs=(),
        wob_sc_bufs=(),
        done_ev=bound._nxt.ev_wob_done,
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        wob_vals_out=p_wob_done.wob_vals_out,
        wob_sc_out=p_wob_done.wob_sc_out,
        woa_packed=True,
    )
    bound.unpack_layer(p_qb_woa, p_wob_no_out)
    assert len(unpack_woa_calls) == 7
    assert unpack_woa_calls[-1][17] == 0
    assert unpack_woa_calls[-1][-1] is False

    # Preparation-time methods fail closed on _BoundLayerWeightGather with a clear TypeError.
    with pytest.raises(TypeError, match="parent DS41AttentionWeightGatherer"):
        bound.functional(session=None)
    with pytest.raises(TypeError, match="parent DS41AttentionWeightGatherer"):
        bound.register_parallel(None)
    with pytest.raises(TypeError, match="parent DS41AttentionWeightGatherer"):
        bound.bind_layer(0)


def test_segmented_dma_views_last_sc_offset_rank0_and_last_rank_cpu():
    """Verify segmented-DMA last_sc_offset_bytes contract on both peer rank 0 and last rank W-1."""
    shards, cfg, ref = _make_synthetic_ds41_shards(
        world=3, num_heads=5, o_groups=5, seed=53
    )
    g = DS41AttentionWeightGatherer._build_geometry(shards[0], cfg, 3)
    rank_views = [_extract_ds41_shard_views(attn, g) for attn in shards]

    qb_uncompacted = [_prepack_pair_u8(rv[0], rv[1]) for rv in rank_views]
    woa_uncompacted = [_prepack_pair_u8(rv[2], rv[3]) for rv in rank_views]

    last_qb_v = (g.full_q_rows - 2 * g.local_q_rows) * g.q_lora_rank
    full_qb_v = g.local_q_rows * g.q_lora_rank
    last_qb_s = (g.full_q_m_tiles - 2 * g.local_q_m_tiles) * g.q_k_tiles * 512
    qb_spec = ("pair_prefix", last_qb_v, full_qb_v, last_qb_s)

    last_woa_v = (g.o_groups - 2 * g.local_groups) * g.o_lora_rank * g.group_width
    full_woa_v = g.local_groups * g.o_lora_rank * g.group_width
    last_woa_s = (
        (g.o_groups - 2 * g.local_groups) * g.wo_a_m_tiles * g.wo_a_k_tiles * 512
    )
    woa_spec = ("pair_prefix", last_woa_v, full_woa_v, last_woa_s)

    def _poisoned_compacted(
        uncompacted_u8: torch.Tensor, spec: tuple[str, int, int, int]
    ) -> torch.Tensor:
        _, lv, fv, ls = spec
        buf = torch.full_like(uncompacted_u8, 0xA5)
        buf[:lv].copy_(uncompacted_u8[:lv])
        buf[lv : lv + ls].copy_(uncompacted_u8[fv : fv + ls])
        return buf.view(torch.bfloat16)

    qb_compacted_last = _poisoned_compacted(qb_uncompacted[2], qb_spec)
    woa_compacted_last = _poisoned_compacted(woa_uncompacted[2], woa_spec)

    for rank in (0, 2):
        releases = []
        seg_calls = []

        class _StubSegRuntime:
            def __init__(
                self, r: int, peer_views: tuple[torch.Tensor, ...], expected_spec
            ):
                self.rank = r
                self.world_size = 3
                self._peer_views = peer_views
                self._expected_spec = expected_spec

            def all_gather_to_scratch(
                self, src_bf16, *, plan, shard_bytes_per_rank=None
            ):
                assert self.rank == 0
                assert src_bf16.data_ptr() == self._peer_views[0].data_ptr()
                return self._peer_views

            def all_gather_segments_to_scratch(
                self,
                segments,
                *,
                shard_shape,
                dtype,
                plan,
                shard_bytes_per_rank=None,
                local_view=None,
            ):
                assert self.rank == 2
                _, lv, fv, ls = self._expected_spec
                assert len(segments) == 2
                assert segments[0].numel() == lv and segments[1].numel() == ls
                assert local_view is not None
                seg_calls.append((lv, fv, ls))
                # Matches b12x pcie_dma.py: views[rank] is uncompacted local_view=src_bf16.
                return (self._peer_views[0], self._peer_views[1], local_view)

            def release_all_gather_scratch(self, *, plan):
                releases.append(plan)

        # 1. q_b segmented DMA views3
        qb_peer_views = (
            qb_uncompacted[0].view(torch.bfloat16),
            qb_uncompacted[1].view(torch.bfloat16),
            qb_compacted_last,
        )
        qb_rt = _StubSegRuntime(rank, qb_peer_views, qb_spec)
        qb_src = qb_uncompacted[rank].view(torch.bfloat16)
        qb_op = _WeightGatherOp(
            SimpleNamespace(
                runtime=qb_rt, plan="qb_plan", single=False, dma=True, pcie=True
            ),
            tuple(qb_src.shape),
            (3, *qb_src.shape),
            compact_spec=qb_spec if rank == 2 else None,
            use_segmented_dma=True,
        )
        qb_v_out = torch.empty(
            (g.full_q_rows, g.q_lora_rank), dtype=torch.float8_e4m3fn
        )
        qb_s_out = torch.empty(
            (1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4), dtype=torch.uint8
        )
        tok = torch.zeros((1,), dtype=torch.int32)
        _weight_dma_gather_unpack_qb_views(
            qb_src,
            None,
            qb_v_out,
            qb_s_out,
            tok,
            [],
            qb_op.handle,
            3,
            g.full_q_rows,
            g.local_q_rows,
            g.q_lora_rank,
            g.full_q_m_tiles,
            g.local_q_m_tiles,
            g.q_k_tiles,
            0,
            -1,
            -1,
            True,
        )
        assert torch.equal(qb_v_out.view(torch.uint8), ref["qb_vals"])
        assert torch.equal(qb_s_out.permute(3, 4, 1, 5, 2, 0), ref["qb_sc"])

        # 2. wo_a segmented DMA views3
        woa_peer_views = (
            woa_uncompacted[0].view(torch.bfloat16),
            woa_uncompacted[1].view(torch.bfloat16),
            woa_compacted_last,
        )
        woa_rt = _StubSegRuntime(rank, woa_peer_views, woa_spec)
        woa_src = woa_uncompacted[rank].view(torch.bfloat16)
        woa_op = _WeightGatherOp(
            SimpleNamespace(
                runtime=woa_rt, plan="woa_plan", single=False, dma=True, pcie=True
            ),
            tuple(woa_src.shape),
            (3, *woa_src.shape),
            compact_spec=woa_spec if rank == 2 else None,
            use_segmented_dma=True,
        )
        woa_v_out = torch.empty(
            (g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn
        )
        woa_s_out = torch.empty(
            (g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8
        )
        _weight_dma_gather_unpack_woa_views(
            woa_src,
            None,
            woa_v_out,
            woa_s_out,
            tok,
            [],
            woa_op.handle,
            3,
            g.o_groups,
            g.local_groups,
            g.o_lora_rank,
            g.group_width,
            g.wo_a_m_tiles,
            g.wo_a_k_tiles,
            0,
            -1,
            -1,
            True,
        )
        assert torch.equal(
            woa_v_out.permute(1, 2, 0).view(torch.uint8), ref["woa_vals"]
        )
        assert torch.equal(woa_s_out.permute(3, 4, 1, 5, 2, 0), ref["woa_sc"])
        assert releases == ["qb_plan", "woa_plan"]
        assert len(seg_calls) == (2 if rank == 2 else 0)


def test_exec_gather_fails_closed_when_compact_buf_missing():
    src = torch.zeros((16,), dtype=torch.bfloat16)
    dst = torch.zeros((48,), dtype=torch.bfloat16)
    op = _WeightGatherOp(
        SimpleNamespace(runtime=None, plan=None, single=True),
        (16,),
        (48,),
        compact_spec=("pair_prefix", 8, 16, 4),
        use_segmented_dma=False,
    )
    with pytest.raises(RuntimeError, match="requires compact_buf"):
        _exec_gather(op, src, dst, compact_buf=None)


def test_is_gatherable_ds41_attention_and_full_template_cpu():
    shards, cfg, _ = _make_synthetic_ds41_shards(
        world=3, num_heads=5, o_groups=5, seed=61
    )
    assert is_gatherable_ds41_attention([]) is False
    assert is_gatherable_ds41_attention(["not-a-dict"]) is False
    assert is_gatherable_ds41_attention([{"q_b": None, "output": None}]) is False
    assert is_gatherable_ds41_attention([shards[0]]) is True
    assert is_gatherable_ds41_attention([SimpleNamespace(attention=shards[0])]) is True

    # Default allocation (examples=None) and shared examples reuse.
    tpl = full_ds41_attention_template(shards[0], cfg, device=torch.device("cpu"))
    assert tuple(tpl["q_b_full"].weight.values.shape) == (5 * 128, 128)
    assert torch.all(tpl["q_b_full"].weight.scale_mma.view(torch.uint8) == 127)
    out_full = tpl["output_full"]
    assert out_full.groups == 5
    assert out_full.group_width == 128
    assert out_full.rank == 128
    assert out_full.hidden == 256
    assert out_full.sfb_k_replicated is False
    assert tuple(out_full.wo_a.values.shape) == (128, 128, 5)
    assert tuple(out_full.wo_b.values.shape) == (256, 5 * 128)
    assert torch.all(out_full.wo_a.scale_mma.view(torch.uint8) == 127)
    assert torch.all(out_full.wo_b.scale_mma.view(torch.uint8) == 127)

    examples: dict[str, torch.Tensor] = {}
    tpl_a = full_ds41_attention_template(
        shards[0], cfg, device=torch.device("cpu"), examples=examples
    )
    examples_after_a = len(examples)
    assert examples_after_a >= 6
    tpl_b = full_ds41_attention_template(
        shards[0], cfg, device=torch.device("cpu"), examples=examples
    )
    assert len(examples) == examples_after_a
    assert (
        tpl_a["q_b_full"].weight.values.data_ptr()
        == tpl_b["q_b_full"].weight.values.data_ptr()
    )
    assert (
        tpl_a["output_full"].wo_b.values.data_ptr()
        == tpl_b["output_full"].wo_b.values.data_ptr()
    )


def test_start_wob_static_wob_woa_w2_zero_orders_and_unpacks_on_main(monkeypatch):
    monkeypatch.setattr(weight_gather, "PreparedGatherShards", _CpuStubGatherShards)
    # o_groups=2 at world=2 => local_groups=1 => woa_w2_groups == 0.
    shards, cfg, _ = _make_synthetic_ds41_shards(
        world=2, num_heads=2, o_groups=2, seed=31
    )
    static_wob = shards[0]["output"].wo_b
    gatherer = DS41AttentionWeightGatherer(
        [shards[0]],
        cfg,
        world_size=2,
        runtime=_make_stub_dma_runtime(world=2, rank=0),
        coordinator=None,
        session=None,
        name="static_wob_w2_zero",
        device=torch.device("cpu"),
        replicated_wob={0: static_wob},
    )
    assert gatherer.woa_w2_groups == 0
    gatherer.use_aux_stream = True
    gatherer.stream_handle = 4321

    events: list[tuple] = []
    monkeypatch.setattr(
        weight_gather,
        "_weight_order_after",
        lambda targets, deps: events.append(("order_after", len(targets), list(deps))),
    )
    monkeypatch.setattr(
        weight_gather,
        "_weight_dma_unpack_wo_a",
        lambda *a: events.append(("unpack_wo_a", a[17], a[18], a[20])),
    )
    monkeypatch.setattr(
        weight_gather,
        "_weight_event_wait",
        lambda *a, **kw: events.append(("event_wait", a)),
    )

    tok = torch.zeros((1,), dtype=torch.int32)
    dep = torch.zeros((1,), dtype=torch.float32)
    raw_woa = torch.zeros((2, 16), dtype=torch.bfloat16)
    p_qb_woa = PendingDS41QbWoaGather(
        layer_index=0,
        qb_vals_bufs=(),
        qb_sc_bufs=(),
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        done_ev=gatherer._ev_qb_woa_done[0],
        woa_packed=True,
    )
    pending = gatherer.start_wob(0, [dep], channel_token=tok, pending_qb_woa=p_qb_woa)
    assert pending.woa_waited is True
    assert pending.extra_raw_bufs == ()
    assert events == [
        ("order_after", 2, [dep]),
        ("unpack_wo_a", 0, -1, -1),
    ]

    # wait_wob must not issue _weight_event_wait on an unrecorded done_ev; it only orders after deps.
    events.clear()
    dep2 = torch.ones((1,), dtype=torch.float32)
    bufs = gatherer.wait_wob(pending, [dep2])
    assert len(bufs) == 2
    assert events == [("order_after", 2, [dep2])]

    # When static_wob is set and woa_w2_groups > 0, pack_bufs/extra_raw route into woa_pack_bufs
    # so raw_woa_buffers keeps them alive for finish_wo_a_only/finish_wo_only as well as wait_wob.
    shards3, cfg3, _ = _make_synthetic_ds41_shards(
        world=3, num_heads=5, o_groups=5, seed=37
    )
    gatherer3 = DS41AttentionWeightGatherer(
        [shards3[0]],
        cfg3,
        world_size=3,
        runtime=_make_stub_dma_runtime(world=3, rank=0),
        coordinator=None,
        session=None,
        name="static_wob_w2_nonzero",
        device=torch.device("cpu"),
        replicated_wob={0: shards3[0]["output"].wo_b},
    )
    assert gatherer3.woa_w2_groups > 0
    gatherer3.use_aux_stream = True
    gatherer3.stream_handle = 6543
    fake_pack = torch.zeros((4,), dtype=torch.uint8)
    fake_w2 = torch.zeros((3, 8), dtype=torch.bfloat16)
    monkeypatch.setattr(
        gatherer3,
        "_launch_group",
        lambda *a, **kw: ({"woa_vals_w2": (fake_w2,)}, {"woa_w2"}, (fake_pack,)),
    )
    p_qb_woa3 = PendingDS41QbWoaGather(
        layer_index=0,
        qb_vals_bufs=(),
        qb_sc_bufs=(),
        woa_vals_bufs=(raw_woa,),
        woa_sc_bufs=(),
        done_ev=gatherer3._ev_qb_woa_done[0],
        woa_packed=True,
    )
    pending3 = gatherer3.start_wob(
        0, [dep], channel_token=tok, pending_qb_woa=p_qb_woa3
    )
    assert pending3.woa_waited is False
    assert pending3.pack_bufs == ()
    assert pending3.extra_raw_bufs == ()
    assert any(t is fake_pack for t in pending3.woa_pack_bufs)
    assert any(t is raw_woa for t in pending3.woa_pack_bufs)
    assert any(t is fake_pack for t in pending3.raw_woa_buffers)
    assert any(t is raw_woa for t in pending3.raw_woa_buffers)
    assert any(t is fake_w2 for t in pending3.raw_woa_buffers)


@pytest.mark.parametrize(
    ("scratch_views", "decouple_wob", "woa_views3"),
    [
        (True, True, False),
        (True, False, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_start_wo_allocates_wob_buffers_before_step1_handoff(
    monkeypatch, scratch_views: bool, decouple_wob: bool, woa_views3: bool
):
    monkeypatch.setattr(weight_gather, "PreparedGatherShards", _CpuStubGatherShards)
    shards, cfg, _ = _make_synthetic_ds41_shards(world=3, seed=41)
    policy = WeightGatherPolicy(
        weight_prepack=scratch_views,
        wg_scratch_views=scratch_views,
        wg_decouple_wob=decouple_wob,
        wg_woa_views3=woa_views3,
        precompact_wob_mode="off",
    )
    gatherer = DS41AttentionWeightGatherer(
        [shards[2]],
        cfg,
        world_size=3,
        runtime=_make_stub_dma_runtime(world=3, rank=2),
        coordinator=None,
        session=None,
        name="start_wo_order",
        device=torch.device("cpu"),
        policy=policy,
    )
    gatherer.use_aux_stream = True
    gatherer.stream_handle = 5555
    gatherer._unpack_stream_handle = 2
    gatherer._wob_double_buf_static = bool(decouple_wob or woa_views3)
    gatherer._woa_views3_static = bool(woa_views3 and not decouple_wob)
    assert gatherer._wob_compact_bytes(0, gatherer._phased_wob_asym) > 0

    log: list[tuple] = []
    orig_empty = torch.empty

    def _track_empty(*args, **kwargs):
        t = orig_empty(*args, **kwargs)
        log.append(("alloc", id(t), tuple(t.shape), t.dtype))
        return t

    monkeypatch.setattr(torch, "empty", _track_empty)
    monkeypatch.setattr(
        weight_gather,
        "_weight_dma_gather_slice",
        lambda src, cbuf, out, tok, deps, op_h, sh, h_ev, d_ev: log.append(
            ("gather_slice", id(cbuf) if cbuf is not None else None, h_ev)
        ),
    )
    monkeypatch.setattr(
        weight_gather,
        "_weight_dma_gather_packed",
        lambda sv, ss, pbuf, cbuf, out, tok, deps, op_h, sh, h_ev, d_ev: log.append(
            (
                "gather_packed",
                id(pbuf),
                id(cbuf) if cbuf is not None else None,
                h_ev,
            )
        ),
    )
    monkeypatch.setattr(
        weight_gather,
        "_weight_dma_gather_unpack_woa_views",
        lambda src, cbuf, *rest: log.append(
            ("gather_woa_views", id(cbuf) if cbuf is not None else None, rest[13])
        ),
    )
    monkeypatch.setattr(
        weight_gather,
        "_weight_dma_gather_unpack_wob_views",
        lambda src, cbuf, *rest: log.append(
            ("gather_wob_views", id(cbuf) if cbuf is not None else None, rest[13])
        ),
    )
    monkeypatch.setattr(weight_gather, "_weight_dma_unpack_wo_a", lambda *a: None)

    tok = torch.zeros((1,), dtype=torch.int32)
    dep = torch.zeros((1,), dtype=torch.float32)
    pending = gatherer.start_wo(0, [dep], channel_token=tok)

    handoff_h = gatherer._ev_handoff.handle
    op_indices = [
        i
        for i, entry in enumerate(log)
        if entry[0] != "alloc" and entry[-1] == handoff_h
    ]
    assert len(op_indices) == 1
    first_handoff_idx = op_indices[0]
    alloc_pos = {entry[1]: i for i, entry in enumerate(log) if entry[0] == "alloc"}

    # Every buffer in pending.pack_bufs (wob_compact_buf and wob_pack) must be allocated
    # strictly before Step 1's main->aux handoff event.
    assert len(pending.pack_bufs) >= (1 if scratch_views else 2)
    for buf in pending.pack_bufs:
        assert id(buf) in alloc_pos
        assert alloc_pos[id(buf)] < first_handoff_idx

    # Step 2/3 op must follow Step 1 with handoff_ev == -1.
    step3_ops = [entry for entry in log if entry[0] != "alloc"]
    assert len(step3_ops) == 2
    assert step3_ops[0][-1] == handoff_h
    assert step3_ops[1][-1] == -1


@pytest.mark.parametrize("kernel_copy", [False, True])
def test_vision_staging_stage_copies_cpu(kernel_copy: bool):
    token = torch.zeros((1,), dtype=torch.int32)
    src_a = torch.randn((8, 16), dtype=torch.bfloat16)
    src_b = torch.arange(32, dtype=torch.int32).reshape(4, 8)
    sources = {"a": src_a, "b": src_b}

    staged = stage_copies(token, sources, kernel_copy=kernel_copy)
    assert set(staged) == {"a", "b"}
    assert staged["a"].data_ptr() != src_a.data_ptr()
    assert torch.equal(staged["a"], src_a)
    assert torch.equal(staged["b"], src_b)


@pytest.mark.parametrize("shared_slab", [False, True])
def test_vision_carve_examples_disjoint_for_standalone_and_shared_slab(
    shared_slab: bool,
):
    # patches=576 reproduces the exact ~10.9 MiB slab case where wqkv (6.29 MiB) + w2 (5.77 MiB) overflowed one donor.
    scratch = VisionScratch.allocate(
        576, torch.device("cpu"), hidden=5120, shared_slab=shared_slab
    )
    block = {
        "norm1.weight": torch.empty((1024,), dtype=torch.bfloat16),
        "attn.wqkv.weight": torch.empty((3072, 1024), dtype=torch.bfloat16),
        "attn.wqkv.bias": torch.empty((3072,), dtype=torch.bfloat16),
        "attn.wo.weight": torch.empty((1024, 1024), dtype=torch.bfloat16),
        "attn.wo.bias": torch.empty((1024,), dtype=torch.bfloat16),
        "norm2.weight": torch.empty((1024,), dtype=torch.bfloat16),
        "mlp.w1.weight": torch.empty((5632, 1024), dtype=torch.bfloat16),
        "mlp.w2.weight": torch.empty((1024, 2816), dtype=torch.bfloat16),
    }
    resident = {
        "vision.patch_embed.proj.weight": torch.empty(
            (1024, 588), dtype=torch.bfloat16
        ),
        "vision.patch_embed.proj.bias": torch.empty((1024,), dtype=torch.bfloat16),
        "vision.norm.weight": torch.empty((1024,), dtype=torch.bfloat16),
    }
    aligner = {
        "aligner.w1.weight": torch.empty((256, 9216), dtype=torch.bfloat16),
        "aligner.w1.bias": torch.empty((256,), dtype=torch.bfloat16),
        "aligner.w2.weight": torch.empty((256, 256), dtype=torch.bfloat16),
        "aligner.w2.bias": torch.empty((256,), dtype=torch.bfloat16),
    }

    examples: dict[str, torch.Tensor] = {}
    used: dict[tuple, int] = {}
    total_fresh = 0
    for roles, donors in staging_example_donors(scratch, block, resident, aligner):
        if shared_slab:
            assert donors == []
        carved, fresh = carve_examples(roles, donors, used=used)
        examples.update(
            ("vision.staging." + role, value) for role, value in carved.items()
        )
        total_fresh += fresh

    if shared_slab:
        assert total_fresh == sum(
            t.nbytes for d in (block, resident, aligner) for t in d.values()
        )

    # Validation succeeds with zero weight-to-weight or weight-to-activation aliasing.
    _validate_staged_examples_disjoint(
        examples, scratch, block.keys(), resident.keys(), aligner.keys()
    )

    # Passing duplicate views of the same slab to carve_examples must deduplicate by storage identity.
    slab = torch.zeros(1024, dtype=torch.uint8)
    templates = {
        "a": torch.empty((200,), dtype=torch.uint8),
        "b": torch.empty((200,), dtype=torch.uint8),
    }
    carved_dup, fresh_dup = carve_examples(templates, [slab[:512], slab[512:]])
    assert fresh_dup == 0
    assert not _tensors_alias(carved_dup["a"], carved_dup["b"])

    # Validation fails closed when a weight example aliases its scratch or another weight.
    bad_scratch = dict(examples)
    bad_scratch["vision.staging.block.attn.wqkv.bias"] = scratch.qkv[0]
    with pytest.raises(ValueError, match="aliases its projection input/output scratch"):
        _validate_staged_examples_disjoint(
            bad_scratch, scratch, block.keys(), resident.keys(), aligner.keys()
        )

    bad_weight = dict(examples)
    bad_weight["vision.staging.block.norm2.weight"] = examples[
        "vision.staging.block.norm1.weight"
    ]
    with pytest.raises(ValueError, match="alias overlapping storage"):
        _validate_staged_examples_disjoint(
            bad_weight, scratch, block.keys(), resident.keys(), aligner.keys()
        )


def test_prepared_vision_generation_position_limit_and_namespace_exclude(monkeypatch):
    assert PreparedVisionGeneration.compilation_namespace_exclude == (
        "tiered_moe_offload",
        "tiered_moe_weights",
    )

    published: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    class _FakePublish:
        def __init__(self, state, inputs, completion, frame, sequence):
            pass

        def __call__(self, output, num_features, errors):
            published.append((output.clone(), num_features.clone(), errors.clone()))

    monkeypatch.setattr(deepseek_vision, "PreparedFeaturePublication", _FakePublish)

    inputs = VisionInputs.allocate(torch.device("cpu"), patches=18)
    inputs.vision_slot.fill_(0)
    inputs.vision_generation.fill_(1)
    inputs.vision_num_patches.fill_(9)
    inputs.vision_num_features.fill_(1)
    inputs.vision_feature_offset.fill_(0)
    inputs.vision_cu_seqlens.copy_(torch.tensor([0, 9], dtype=torch.int32))
    inputs.vision_merge_indices.fill_(0)

    class _FakeEncoder:
        def __init__(self):
            self.inputs = inputs
            self.capacity = 18
            self.position_limit = 8

        def __call__(self, pixels, positions, cu, merge):
            return torch.zeros((2, 4), dtype=torch.bfloat16)

    state = SimpleNamespace(
        requests=SimpleNamespace(
            capacity=2,
            generation=torch.tensor([1, 0], dtype=torch.int64),
            status=torch.tensor([1, 0], dtype=torch.int32),
        ),
        arena=torch.zeros((1, 8, 4), dtype=torch.bfloat16),
        generation=torch.tensor([1, 0], dtype=torch.int64),
        count=torch.tensor([0, 0], dtype=torch.int32),
        feature_slot=torch.tensor([0], dtype=torch.int32),
    )

    gen = PreparedVisionGeneration(_FakeEncoder(), state, None, None, None)

    # Valid position IDs (< position_limit=8) succeed.
    inputs.vision_position_ids.fill_(7)
    gen()
    assert int(published[-1][2].item()) == 0

    # Position ID == position_limit (8 < capacity=18) must be rejected to protect ReferenceVision RoPE bounds.
    inputs.vision_position_ids[0, 0] = 8
    gen()
    assert int(published[-1][2].item()) != 0


def test_vision_inputs_and_state_persistence_and_inject_validation(monkeypatch):
    calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    orig_pzeros = deepseek_vision.persistent_zeros

    def _track_pzeros(shape, dtype, device):
        assert isinstance(shape, tuple), f"expected tuple shape, got {shape!r}"
        calls.append((shape, dtype))
        return orig_pzeros(shape, dtype, device)

    monkeypatch.setattr(deepseek_vision, "persistent_zeros", _track_pzeros)
    vi = VisionInputs.allocate(torch.device("cpu"), patches=9)
    assert ((9, 588), torch.float32) in calls
    assert ((2,), torch.int32) in calls
    assert vi.vision_pixel_values.shape == (9, 588)

    calls.clear()
    req_inputs = SimpleNamespace(
        token_ids=torch.tensor([7, 101, 100]),
        row_slot_ids=torch.tensor([1]),
        row_generations=torch.tensor([12]),
    )
    weights = {
        name: torch.full((4,), val, dtype=torch.bfloat16)
        for name, val in (("image_start", 11), ("image_newline", 13), ("image_end", 17))
    }
    state = VisionState(
        weights,
        req_inputs,
        PrefillVisionInputs.allocate(3, "cpu"),
        SimpleNamespace(capacity=2),
        features=8,
        token_base=100,
        feature_type=1,
        image_slots=1,
        sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
    )
    assert (tuple(state.arena.shape), torch.bfloat16) in calls
    state.feature_slot.fill_(0)
    state.prefill.vision_token_indices.copy_(
        torch.tensor([-1, 0, -1], dtype=torch.int32)
    )
    state.arena[0, 0].fill_(3)

    # Fallback must handle 2D [N, H], 3D [N, 1, H] (N > 1), and 3D [N, S, H] cleanly.
    expected_2d = torch.tensor([[1] * 4, [3] * 4, [11] * 4], dtype=torch.bfloat16)
    emb_2d = torch.ones((3, 4), dtype=torch.bfloat16)
    state.inject(req_inputs, emb_2d)
    assert torch.equal(emb_2d, expected_2d)

    emb_3d_s1 = torch.ones((3, 1, 4), dtype=torch.bfloat16)
    state.inject(req_inputs, emb_3d_s1)
    assert torch.equal(emb_3d_s1, expected_2d[:, None, :])

    emb_3d_s2 = torch.ones((3, 2, 4), dtype=torch.bfloat16)
    state.inject(req_inputs, emb_3d_s2)
    assert torch.equal(emb_3d_s2, expected_2d[:, None, :].expand(-1, 2, -1))

    emb_rows_3d_s1 = torch.ones((2, 1, 4), dtype=torch.bfloat16)
    state.inject_rows(
        req_inputs, emb_rows_3d_s1, torch.tensor([2, 1], dtype=torch.int64)
    )
    assert torch.equal(
        emb_rows_3d_s1,
        torch.tensor([[[11] * 4], [[3] * 4]], dtype=torch.bfloat16),
    )

    # Fallback matches _vision_inject_kernel on negative/OOB row_indices and empty inputs.
    oob_rows = torch.tensor([-1, 1, 3, 99], dtype=torch.int64)
    emb_oob_2d = torch.full((4, 4), 7, dtype=torch.bfloat16)
    state.inject_rows(req_inputs, emb_oob_2d, oob_rows)
    assert torch.equal(
        emb_oob_2d,
        torch.tensor([[7] * 4, [3] * 4, [7] * 4, [7] * 4], dtype=torch.bfloat16),
    )

    emb_oob_3d = torch.full((4, 2, 4), 7, dtype=torch.bfloat16)
    state.inject_rows(req_inputs, emb_oob_3d, oob_rows)
    assert torch.equal(emb_oob_3d, emb_oob_2d[:, None, :].expand(-1, 2, -1))

    emb_all_oob = torch.full((2, 4), 5, dtype=torch.bfloat16)
    state.inject_rows(req_inputs, emb_all_oob, torch.tensor([-2, 3], dtype=torch.int64))
    assert torch.equal(emb_all_oob, torch.full((2, 4), 5, dtype=torch.bfloat16))

    emb_empty_rows = torch.empty((0, 4), dtype=torch.bfloat16)
    state.inject_rows(req_inputs, emb_empty_rows, torch.empty((0,), dtype=torch.int64))
    empty_inputs = SimpleNamespace(
        token_ids=torch.empty((0,), dtype=torch.int64),
        row_slot_ids=req_inputs.row_slot_ids,
        row_generations=req_inputs.row_generations,
    )
    emb_empty_toks = torch.full((2, 4), 9, dtype=torch.bfloat16)
    state.inject_rows(
        empty_inputs, emb_empty_toks, torch.tensor([0, 1], dtype=torch.int64)
    )
    assert torch.equal(emb_empty_toks, torch.full((2, 4), 9, dtype=torch.bfloat16))

    # _inject_impl validates row_indices and embedding row counts.
    with pytest.raises(ValueError, match="do not match token_ids count"):
        state.inject(req_inputs, torch.zeros((2, 4), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="row_indices must be 1D with 2 entries"):
        state.inject_rows(
            req_inputs,
            torch.zeros((2, 4), dtype=torch.bfloat16),
            torch.tensor([0, 1, 2]),
        )
    with pytest.raises(ValueError, match="row_indices must be 1D with 2 entries"):
        state.inject_rows(
            req_inputs,
            torch.zeros((2, 4), dtype=torch.bfloat16),
            torch.zeros((2, 1), dtype=torch.int64),
        )


def test_side_streams_validation_and_streams_on_cpu():
    with pytest.raises(ValueError, match="low_priority and high_priority"):
        side_streams.side_stream(
            "cuda:0", "unpack", low_priority=True, high_priority=True
        )
    with pytest.raises(ValueError, match="explicit CUDA device index"):
        side_streams.side_stream("cuda", "unpack")
    with pytest.raises(ValueError, match="explicit CUDA device index"):
        side_streams.streams_on("cuda")
    with pytest.raises(ValueError, match="explicit CUDA device index"):
        side_streams.streams_on("cpu")
    assert side_streams.streams_on(torch.device("cuda", 99)) == ()
    assert side_streams.streams_on(torch.device("cuda", 99), purposes=("unpack",)) == ()


def test_readiness_timings_disabled_compat_cpu(monkeypatch):
    monkeypatch.setattr(sm103_projection, "is_sm103", lambda _device: False)
    monkeypatch.setattr(
        delivered_fp8_projection, "record_numeric_tensor", lambda _t: None
    )

    ready_a = SimpleNamespace(cuda_event=101)
    ready_b = SimpleNamespace(cuda_event=102)
    disabled_empty = SimpleNamespace(
        intervals=4, timestamps=torch.empty((0, 0), dtype=torch.int64)
    )
    enabled_exact = SimpleNamespace(
        intervals=4, timestamps=torch.zeros((2, 12), dtype=torch.int64)
    )
    legacy = SimpleNamespace(timestamps=torch.zeros((2, 12), dtype=torch.int64))
    disabled_none = SimpleNamespace(intervals=4, timestamps=None)
    undersized = SimpleNamespace(
        intervals=4, timestamps=torch.zeros((2, 9), dtype=torch.int64)
    )

    assert _readiness_max_intervals(disabled_empty) == 4
    assert _readiness_max_intervals(enabled_exact) == 4
    assert _readiness_max_intervals(legacy) == 4
    with pytest.raises(ValueError, match="tensor timestamps buffer"):
        _readiness_max_intervals(disabled_none)
    with pytest.raises(ValueError, match="too small for the declared intervals"):
        _readiness_max_intervals(undersized)

    with FakeTensorMode():
        weight = (
            torch.empty((16, 128), dtype=torch.float8_e4m3fn, device="cuda:0"),
            torch.empty((16, 1), dtype=torch.int32, device="cuda:0"),
        )
        for timings in (disabled_empty, enabled_exact, legacy):
            proj = DeliveredFP8Projection(
                weight, ready=ready_a, timings=timings, interval=3
            )
            assert proj.interval == 3
            assert proj.intervals == (3,)
            with pytest.raises(ValueError, match="outside readiness storage"):
                DeliveredFP8Projection(
                    weight, ready=ready_a, timings=timings, interval=4
                )

        with pytest.raises(ValueError, match="tensor timestamps buffer"):
            DeliveredFP8Projection(
                weight, ready=ready_a, timings=disabled_none, interval=0
            )
        with pytest.raises(ValueError, match="too small for the declared intervals"):
            DeliveredFP8Projection(
                weight, ready=ready_a, timings=undersized, interval=0
            )

        split = DeliveredFP8Projection(
            weight,
            ready_parts=(ready_a, ready_b),
            timings=disabled_empty,
            intervals=(0, 3),
        )
        assert split.intervals == (0, 3)
        with pytest.raises(
            ValueError, match="distinct intervals within readiness storage"
        ):
            DeliveredFP8Projection(
                weight,
                ready_parts=(ready_a, ready_b),
                timings=disabled_empty,
                intervals=(0, 4),
            )
        with pytest.raises(ValueError, match="tensor timestamps buffer"):
            DeliveredFP8Projection(
                weight,
                ready_parts=(ready_a, ready_b),
                timings=disabled_none,
                intervals=(0, 1),
            )


def _make_fake_multi_rank_dma_runtime(
    all_rank_views, *, world: int, max_shard_bytes: int
):
    """Build a minimal CPU DmaAllReduce stand-in concatenating per-rank shard slices."""
    max_bytes = max_shard_bytes * world

    class _FakeDmaRuntime:
        def __init__(self):
            self.world_size = world
            self.max_bytes = max_bytes
            self.shard_capacity = max_shard_bytes

        def should_reduce_scatter(self, tensor):
            return tensor.numel() * tensor.element_size() <= self.max_bytes

        def should_all_gather(self, tensor):
            return tensor.numel() * tensor.element_size() <= self.shard_capacity

        def all_gather(self, src_bf16, *, out, plan=None, **kwargs):
            del plan, kwargs
            src_u8 = src_bf16.contiguous().view(torch.uint8).reshape(-1)
            src_bytes = src_u8.numel()
            for l_idx, rank_views in enumerate(all_rank_views):
                # 1. Exact single-view slice match.
                for v_idx, v in enumerate(rank_views[0]):
                    flat = v.contiguous().view(torch.uint8).reshape(-1)
                    if src_bytes <= flat.numel():
                        step = (
                            max(1, v.shape[1] * v.element_size()) if v.ndim >= 2 else 1
                        )
                        for off in range(0, flat.numel() - src_bytes + 1, step):
                            if torch.equal(flat[off : off + src_bytes], src_u8):
                                parts = [
                                    all_rank_views[l_idx][r][v_idx]
                                    .contiguous()
                                    .view(torch.uint8)
                                    .reshape(-1)[off : off + src_bytes]
                                    for r in range(world)
                                ]
                                out.copy_(
                                    torch.cat(parts, dim=0)
                                    .view(torch.bfloat16)
                                    .view_as(out)
                                )
                                return
                # 2. Coalesced packed pair match: concat of vals slice + scale slice.
                for v_idx, s_idx in ((0, 1), (2, 3), (4, 5)):
                    vf0 = (
                        rank_views[0][v_idx].contiguous().view(torch.uint8).reshape(-1)
                    )
                    sf0 = (
                        rank_views[0][s_idx].contiguous().view(torch.uint8).reshape(-1)
                    )
                    v_step = max(
                        1,
                        rank_views[0][v_idx].shape[1]
                        * rank_views[0][v_idx].element_size(),
                    )
                    s_step = max(
                        1,
                        rank_views[0][s_idx].shape[1]
                        * rank_views[0][s_idx].element_size(),
                    )
                    for v_off in range(0, vf0.numel(), v_step):
                        for v_len in range(
                            v_step, min(vf0.numel() - v_off, src_bytes) + 1, v_step
                        ):
                            s_len = src_bytes - v_len
                            if s_len <= 0 or s_len > sf0.numel() or s_len % s_step != 0:
                                continue
                            for s_off in range(0, sf0.numel() - s_len + 1, s_step):
                                if torch.equal(
                                    src_u8[:v_len], vf0[v_off : v_off + v_len]
                                ) and torch.equal(
                                    src_u8[v_len:], sf0[s_off : s_off + s_len]
                                ):
                                    parts = []
                                    for r in range(world):
                                        rv = (
                                            all_rank_views[l_idx][r][v_idx]
                                            .contiguous()
                                            .view(torch.uint8)
                                            .reshape(-1)
                                        )
                                        rs = (
                                            all_rank_views[l_idx][r][s_idx]
                                            .contiguous()
                                            .view(torch.uint8)
                                            .reshape(-1)
                                        )
                                        parts.append(
                                            torch.cat(
                                                (
                                                    rv[v_off : v_off + v_len],
                                                    rs[s_off : s_off + s_len],
                                                ),
                                                dim=0,
                                            )
                                        )
                                    out.copy_(
                                        torch.cat(parts, dim=0)
                                        .view(torch.bfloat16)
                                        .view_as(out)
                                    )
                                    return
            raise AssertionError("fake DMA runtime could not match source shard slice")

    return _FakeDmaRuntime()


def _build_cpu_ds41_gatherer(
    monkeypatch,
    *,
    world: int,
    num_heads: int,
    o_groups: int,
    max_shard_bytes: int,
    weight_prepack: bool = False,
    device: torch.device | str = "cpu",
    workspace: ScratchArena | None = None,
):
    from hyperflare_recipes.components import collectives as _collectives

    dev = torch.device(device)
    shards, cfg, ref = _make_synthetic_ds41_shards(
        world=world,
        num_heads=num_heads,
        head_dim=128,
        q_lora_rank=128,
        o_groups=o_groups,
        o_lora_rank=128,
        hidden_size=256,
        device=dev,
        seed=41 + world * 7 + num_heads,
    )
    geom = DS41AttentionWeightGatherer._build_geometry(shards[0], cfg, world)
    rank_views = [[_extract_ds41_shard_views(shards[r], geom) for r in range(world)]]
    rt = _make_fake_multi_rank_dma_runtime(
        rank_views, world=world, max_shard_bytes=max_shard_bytes
    )

    class _FakeGatherShards:
        def __init__(
            self,
            source,
            output,
            *,
            runtime,
            session=None,
            coordinator=None,
            name="",
            concurrent=False,
        ):
            del source, output, session, coordinator, name, concurrent
            self.single = False
            self.dma = True
            self.pcie = True
            self.roce = False
            self.runtime = runtime
            self.plan = None

        def functional(self, *, session=None):
            del session
            return self

    monkeypatch.setattr(_collectives, "_dma", lambda obj: obj is rt)
    monkeypatch.setattr(_collectives, "_roce", lambda obj: False)
    monkeypatch.setattr(weight_gather, "_roce", lambda obj: False)
    monkeypatch.setattr(weight_gather, "PreparedGatherShards", _FakeGatherShards)

    pol = WeightGatherPolicy(
        weight_prepack=weight_prepack,
        asym_wg_dma=False,
        wg_segmented_dma=False,
        wg_scratch_views=False,
        wg_decouple_wob=False,
        wob_double_buf=False,
    )
    gatherer = DS41AttentionWeightGatherer(
        [shards[0]],
        cfg,
        world_size=world,
        runtime=rt,
        coordinator=None,
        session=None,
        name="test_wg",
        workspace=workspace,
        device=dev,
        policy=pol,
    )
    return gatherer, ref


def test_uncoalesced_start_qb_and_woa_honor_caller_output_buffers(monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components.weight_gather import _slice_dst_for_op
    from hyperflare_recipes.recipes.deepseek41.staged import (
        _verify_wg_handoff_destination,
    )

    # Case 1: TP=2 geometry where q_b and wo_a values each fit in one slice, but vals + scales exceed max_shard_bytes.
    # For num_heads=4, head_dim=128, q_lora_rank=128, o_groups=4, o_lora_rank=128, world=2:
    #   qb_v = 256 * 128 = 32768 B, qb_s = 2 * 1 * 512 = 1024 B -> qb total = 33792 B > 32768 B.
    #   woa_v = 2 * 128 * 128 = 32768 B, woa_s = 2 * 1 * 512 = 1024 B -> woa total = 33792 B > 32768 B.
    gatherer, ref = _build_cpu_ds41_gatherer(
        monkeypatch, world=2, num_heads=4, o_groups=4, max_shard_bytes=32768
    )
    assert "qb" not in gatherer._packed_ops
    assert "woa" not in gatherer._packed_ops
    assert len(gatherer._tensor_ops["qb_vals"]) == 1
    assert len(gatherer._tensor_ops["qb_sc"]) == 1
    assert len(gatherer._tensor_ops["woa_vals"]) == 1
    assert len(gatherer._tensor_ops["woa_sc"]) == 1

    tok = torch.zeros((1,), dtype=torch.int32)
    dep = torch.zeros((1,), dtype=torch.float32)
    out_qb = gatherer.allocate_qb_buffers(torch.device("cpu"))
    out_qb[0].view(torch.uint8).fill_(0xFF)
    out_qb[1].fill_(0xFF)
    pending_qb = gatherer.start_qb(0, [dep], channel_token=tok, out_qb=out_qb)
    assert pending_qb.qb_vals_out is out_qb[0]
    assert pending_qb.qb_sc_out is out_qb[1]
    assert pending_qb.qb_vals_bufs == ()
    assert pending_qb.qb_sc_bufs == ()
    qb = gatherer.finish_qb(pending_qb, [dep])
    assert qb.weight.values is out_qb[0]
    assert torch.equal(out_qb[0].view(torch.uint8), ref["qb_vals"])
    assert torch.equal(qb.weight.scale_mma.view(torch.uint8), ref["qb_sc"])

    # Single-slice uncoalesced start_wo_a writes directly into caller out_woa buffers.
    out_woa = gatherer.allocate_woa_buffers(torch.device("cpu"))
    out_woa[0].view(torch.uint8).fill_(0xFF)
    out_woa[1].fill_(0xFF)
    pending_woa = gatherer.start_wo_a(0, [dep], channel_token=tok, out_woa=out_woa)
    assert pending_woa.woa_vals_out is out_woa[0]
    assert pending_woa.woa_sc_out is out_woa[1]
    assert pending_woa.woa_vals_bufs == ()
    assert pending_woa.woa_sc_bufs == ()
    gatherer.wait_wo_a(pending_woa, [dep])
    wo_a = gatherer.assemble_wo_a_from_pending(pending_woa)
    assert torch.equal(wo_a.values.view(torch.uint8), ref["woa_vals"])
    assert torch.equal(wo_a.scale_mma.view(torch.uint8), ref["woa_sc"])

    # Verify start_qb_woa + unpack_layer also honors out_qb directly when uncoalesced.
    out_qb2 = gatherer.allocate_qb_buffers(torch.device("cpu"))
    out_qb2[0].view(torch.uint8).fill_(0xFF)
    out_qb2[1].fill_(0xFF)
    pending_qb_woa = gatherer.start_qb_woa(0, [dep], channel_token=tok, out_qb=out_qb2)
    assert pending_qb_woa.qb_vals_out is out_qb2[0]
    assert pending_qb_woa.qb_sc_out is out_qb2[1]
    gatherer.wait_qb_woa(pending_qb_woa, [dep])
    pending_wob = gatherer.start_wob(
        0, [dep], channel_token=tok, pending_qb_woa=pending_qb_woa
    )
    gatherer.wait_wob(pending_wob, [dep])
    unpacked = gatherer.unpack_layer(pending_qb_woa, pending_wob)
    assert unpacked.q_b.weight.values is out_qb2[0]
    assert torch.equal(out_qb2[0].view(torch.uint8), ref["qb_vals"])
    assert torch.equal(unpacked.q_b.weight.scale_mma.view(torch.uint8), ref["qb_sc"])

    # Case 2: Multi-slice uncoalesced fallback (max_shard_bytes=16384 forces 2 qb_vals & 2 woa_vals slices).
    gatherer_ms, ref_ms = _build_cpu_ds41_gatherer(
        monkeypatch, world=2, num_heads=4, o_groups=4, max_shard_bytes=16384
    )
    assert "qb" not in gatherer_ms._packed_ops
    assert "woa" not in gatherer_ms._packed_ops
    assert len(gatherer_ms._tensor_ops["qb_vals"]) == 2
    assert len(gatherer_ms._tensor_ops["woa_vals"]) == 2

    out_qb_ms = gatherer_ms.allocate_qb_buffers(torch.device("cpu"))
    out_qb_ms[0].view(torch.uint8).fill_(0xFF)
    out_qb_ms[1].fill_(0xFF)
    p_qb_ms = gatherer_ms.start_qb(0, [dep], channel_token=tok, out_qb=out_qb_ms)
    assert p_qb_ms.qb_vals_out is None
    assert p_qb_ms.copy_out_qb == out_qb_ms
    qb_ms = gatherer_ms.finish_qb(p_qb_ms, [dep])
    assert qb_ms.weight.values is out_qb_ms[0]
    assert torch.equal(out_qb_ms[0].view(torch.uint8), ref_ms["qb_vals"])
    assert torch.equal(qb_ms.weight.scale_mma.view(torch.uint8), ref_ms["qb_sc"])

    out_qb_ms2 = gatherer_ms.allocate_qb_buffers(torch.device("cpu"))
    out_qb_ms2[0].view(torch.uint8).fill_(0xFF)
    out_qb_ms2[1].fill_(0xFF)
    p_qb_woa_ms = gatherer_ms.start_qb_woa(
        0, [dep], channel_token=tok, out_qb=out_qb_ms2
    )
    assert p_qb_woa_ms.qb_vals_out is None
    assert p_qb_woa_ms.copy_out_qb == out_qb_ms2
    gatherer_ms.wait_qb_woa(p_qb_woa_ms, [dep])
    p_wob_ms = gatherer_ms.start_wob(
        0, [dep], channel_token=tok, pending_qb_woa=p_qb_woa_ms
    )
    gatherer_ms.wait_wob(p_wob_ms, [dep])
    unpacked_ms = gatherer_ms.unpack_layer(p_qb_woa_ms, p_wob_ms)
    assert unpacked_ms.q_b.weight.values is out_qb_ms2[0]
    assert torch.equal(out_qb_ms2[0].view(torch.uint8), ref_ms["qb_vals"])
    assert torch.equal(
        unpacked_ms.q_b.weight.scale_mma.view(torch.uint8), ref_ms["qb_sc"]
    )

    out_woa_ms = gatherer_ms.allocate_woa_buffers(torch.device("cpu"))
    out_woa_ms[0].view(torch.uint8).fill_(0xFF)
    out_woa_ms[1].fill_(0xFF)
    p_woa_ms = gatherer_ms.start_wo_a(0, [dep], channel_token=tok, out_woa=out_woa_ms)
    assert p_woa_ms.woa_vals_out is out_woa_ms[0]
    assert p_woa_ms.woa_sc_out is out_woa_ms[1]
    gatherer_ms.wait_wo_a(p_woa_ms, [dep])
    wo_a_ms = gatherer_ms.assemble_wo_a_from_pending(p_woa_ms)
    assert torch.equal(wo_a_ms.values.view(torch.uint8), ref_ms["woa_vals"])
    assert torch.equal(wo_a_ms.scale_mma.view(torch.uint8), ref_ms["woa_sc"])

    # Case 3: Asymmetric world=3 padded uncoalesced fallback (world * local_q_rows > full_q_rows).
    gatherer_a3, ref_a3 = _build_cpu_ds41_gatherer(
        monkeypatch, world=3, num_heads=5, o_groups=5, max_shard_bytes=32768
    )
    assert "qb" not in gatherer_a3._packed_ops
    assert "woa" not in gatherer_a3._packed_ops
    out_qb_a3 = gatherer_a3.allocate_qb_buffers(torch.device("cpu"))
    out_qb_a3[0].view(torch.uint8).fill_(0xFF)
    out_qb_a3[1].fill_(0xFF)
    p_qb_a3 = gatherer_a3.start_qb(0, [dep], channel_token=tok, out_qb=out_qb_a3)
    assert p_qb_a3.qb_vals_out is None
    assert p_qb_a3.copy_out_qb == out_qb_a3
    qb_a3 = gatherer_a3.finish_qb(p_qb_a3, [dep])
    assert qb_a3.weight.values is out_qb_a3[0]
    assert torch.equal(out_qb_a3[0].view(torch.uint8), ref_a3["qb_vals"])
    assert torch.equal(qb_a3.weight.scale_mma.view(torch.uint8), ref_a3["qb_sc"])

    out_woa_a3 = gatherer_a3.allocate_woa_buffers(torch.device("cpu"))
    out_woa_a3[0].view(torch.uint8).fill_(0xFF)
    out_woa_a3[1].fill_(0xFF)
    p_woa_a3 = gatherer_a3.start_wo_a(0, [dep], channel_token=tok, out_woa=out_woa_a3)
    assert p_woa_a3.woa_vals_out is out_woa_a3[0]
    assert p_woa_a3.woa_sc_out is out_woa_a3[1]
    gatherer_a3.wait_wo_a(p_woa_a3, [dep])
    wo_a_a3 = gatherer_a3.assemble_wo_a_from_pending(p_woa_a3)
    assert torch.equal(wo_a_a3.values.view(torch.uint8), ref_a3["woa_vals"])
    assert torch.equal(wo_a_a3.scale_mma.view(torch.uint8), ref_a3["woa_sc"])

    # Case 4: Coalesced start_wo_a without scratch views honors caller out_woa buffers.
    gatherer_coal, ref_coal = _build_cpu_ds41_gatherer(
        monkeypatch,
        world=2,
        num_heads=4,
        o_groups=4,
        max_shard_bytes=65536,
        weight_prepack=False,
    )
    assert "woa" in gatherer_coal._packed_ops
    out_woa_coal = gatherer_coal.allocate_woa_buffers(torch.device("cpu"))
    out_woa_coal[0].view(torch.uint8).fill_(0xFF)
    out_woa_coal[1].fill_(0xFF)
    p_woa_coal = gatherer_coal.start_wo_a(
        0, [dep], channel_token=tok, out_woa=out_woa_coal
    )
    assert p_woa_coal.woa_packed is True
    assert p_woa_coal.woa_vals_out is out_woa_coal[0]
    assert p_woa_coal.woa_sc_out is out_woa_coal[1]
    gatherer_coal.wait_wo_a(p_woa_coal, [dep])
    wo_a_coal = gatherer_coal.assemble_wo_a_from_pending(p_woa_coal)
    assert torch.equal(wo_a_coal.values.view(torch.uint8), ref_coal["woa_vals"])
    assert torch.equal(wo_a_coal.scale_mma.view(torch.uint8), ref_coal["woa_sc"])

    # Case 5: Non-contiguous destinations fall back safely; dtype/size/override mismatches fail closed.
    qb_v_backing = torch.full((512, 160), 0xFF, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    qb_v_noncontig = qb_v_backing[:, :128]
    qb_s_backing = torch.full((1, 4, 1, 32, 4, 8), 0xFF, dtype=torch.uint8)
    qb_s_noncontig = qb_s_backing[..., :4]
    assert not qb_v_noncontig.is_contiguous()
    assert not qb_s_noncontig.is_contiguous()
    assert not gatherer._can_direct_gather_qb((qb_v_noncontig, qb_s_noncontig))
    p_qb_nc = gatherer.start_qb(
        0, [dep], channel_token=tok, out_qb=(qb_v_noncontig, qb_s_noncontig)
    )
    assert p_qb_nc.qb_vals_out is None
    assert p_qb_nc.copy_out_qb == (qb_v_noncontig, qb_s_noncontig)
    qb_nc = gatherer.finish_qb(p_qb_nc, [dep])
    assert qb_nc.weight.values is qb_v_noncontig
    assert torch.equal(qb_v_noncontig.contiguous().view(torch.uint8), ref["qb_vals"])
    assert torch.equal(
        qb_nc.weight.scale_mma.contiguous().view(torch.uint8), ref["qb_sc"]
    )

    woa_v_backing = torch.full((4, 128, 160), 0xFF, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    woa_v_noncontig = woa_v_backing[:, :, :128]
    woa_s_backing = torch.full((4, 1, 1, 32, 4, 8), 0xFF, dtype=torch.uint8)
    woa_s_noncontig = woa_s_backing[..., :4]
    assert not woa_v_noncontig.is_contiguous()
    assert not woa_s_noncontig.is_contiguous()
    assert not gatherer._can_direct_gather_woa((woa_v_noncontig, woa_s_noncontig))
    p_woa_nc = gatherer.start_wo_a(
        0, [dep], channel_token=tok, out_woa=(woa_v_noncontig, woa_s_noncontig)
    )
    assert p_woa_nc.woa_vals_out is woa_v_noncontig
    assert p_woa_nc.woa_sc_out is woa_s_noncontig
    gatherer.wait_wo_a(p_woa_nc, [dep])
    wo_a_nc = gatherer.assemble_wo_a_from_pending(p_woa_nc)
    assert torch.equal(wo_a_nc.values.contiguous().view(torch.uint8), ref["woa_vals"])
    assert torch.equal(wo_a_nc.scale_mma.contiguous().view(torch.uint8), ref["woa_sc"])

    bad_qb_dtype = (torch.empty((512, 128), dtype=torch.uint8), out_qb[1].clone())
    assert not gatherer._can_direct_gather_qb(bad_qb_dtype)
    p_qb_bad = gatherer.start_qb(0, [dep], channel_token=tok, out_qb=bad_qb_dtype)
    with pytest.raises(ValueError, match="destination values expected"):
        gatherer.finish_qb(p_qb_bad, [dep])

    bad_woa_dtype = (torch.empty((4, 128, 128), dtype=torch.uint8), out_woa[1].clone())
    assert not gatherer._can_direct_gather_woa(bad_woa_dtype)
    with pytest.raises(ValueError, match="out_woa values expected"):
        gatherer.start_wo_a(0, [dep], channel_token=tok, out_woa=bad_woa_dtype)

    # Wrong-device caller carry buffers fail closed before _launch_group executes.
    launch_calls = 0
    orig_launch_group = gatherer._launch_group

    def _spy_launch_group(*args, **kwargs):
        nonlocal launch_calls
        launch_calls += 1
        return orig_launch_group(*args, **kwargs)

    monkeypatch.setattr(gatherer, "_launch_group", _spy_launch_group)
    bad_woa_val_dev = (
        torch.empty((4, 128, 128), dtype=torch.float8_e4m3fn, device="meta"),
        out_woa[1].clone(),
    )
    bad_woa_sc_dev = (
        out_woa[0].clone(),
        torch.empty((4, 1, 1, 32, 4, 4), dtype=torch.uint8, device="meta"),
    )
    assert not gatherer._can_direct_gather_woa(bad_woa_val_dev)
    assert not gatherer._can_direct_gather_woa(bad_woa_sc_dev)
    with pytest.raises(ValueError, match="out_woa values expected.*device cpu"):
        gatherer.start_wo_a(0, [dep], channel_token=tok, out_woa=bad_woa_val_dev)
    with pytest.raises(ValueError, match="out_woa scales expected.*device cpu"):
        gatherer.start_wo_a(0, [dep], channel_token=tok, out_woa=bad_woa_sc_dev)
    assert launch_calls == 0
    monkeypatch.setattr(gatherer, "_launch_group", orig_launch_group)

    bad_qb_val_dev = (
        torch.empty((512, 128), dtype=torch.float8_e4m3fn, device="meta"),
        out_qb[1].clone(),
    )
    assert not gatherer._can_direct_gather_qb(bad_qb_val_dev)
    p_qb_bad_dev = gatherer.start_qb(0, [dep], channel_token=tok, out_qb=bad_qb_val_dev)
    with pytest.raises(ValueError, match="destination values expected.*device cpu"):
        gatherer.finish_qb(p_qb_bad_dev, [dep])

    qb_v_op = gatherer._tensor_ops["qb_vals"][0][2]
    with pytest.raises(ValueError, match="must be contiguous"):
        _slice_dst_for_op(qb_v_op, qb_v_noncontig)
    with pytest.raises(ValueError, match="smaller than required"):
        _slice_dst_for_op(qb_v_op, torch.empty((16,), dtype=torch.uint8))

    with pytest.raises(ValueError, match="slice count"):
        gatherer._launch_group(
            0,
            (("qb_vals", 0),),
            [dep],
            channel_token=tok,
            done_ev=None,
            dst_overrides={"qb_vals": (out_qb[0], out_qb[0])},
        )
    with pytest.raises(ValueError, match="incompatible with coalesced pair gather"):
        gatherer_coal._launch_group(
            0,
            (("woa_vals", 2), ("woa_sc", 3)),
            [dep],
            channel_token=tok,
            done_ev=None,
            packed_pairs=(("woa", "woa_vals", "woa_sc"),),
            dst_overrides={"woa_vals": (out_woa_coal[0],)},
        )

    # Case 6: Full-graph Dynamo + FakeTensor tracing compatibility for direct and multi-slice fallback paths.
    captured_graphs: list[torch.fx.GraphModule] = []

    def _capture_backend(gm: torch.fx.GraphModule, example_inputs):
        del example_inputs
        captured_graphs.append(gm)
        return gm.forward

    def _trace_direct(dep_t, tok_t, qb_v, qb_s, woa_v, woa_s):
        p_q = gatherer.start_qb(0, [dep_t], channel_token=tok_t, out_qb=(qb_v, qb_s))
        q_w = gatherer.finish_qb(p_q, [dep_t])
        p_w = gatherer.start_wo_a(
            0, [dep_t], channel_token=tok_t, out_woa=(woa_v, woa_s)
        )
        gatherer.wait_wo_a(p_w, [dep_t])
        w_w = gatherer.assemble_wo_a_from_pending(p_w)
        return q_w.weight.values, w_w.values

    def _trace_fallback(dep_t, tok_t, qb_v, qb_s, woa_v, woa_s):
        p_q = gatherer_ms.start_qb(0, [dep_t], channel_token=tok_t, out_qb=(qb_v, qb_s))
        q_w = gatherer_ms.finish_qb(p_q, [dep_t])
        p_w = gatherer_ms.start_wo_a(
            0, [dep_t], channel_token=tok_t, out_woa=(woa_v, woa_s)
        )
        gatherer_ms.wait_wo_a(p_w, [dep_t])
        w_w = gatherer_ms.assemble_wo_a_from_pending(p_w)
        return q_w.weight.values, w_w.values

    torch._dynamo.reset()
    c_direct = torch.compile(_trace_direct, backend=_capture_backend, fullgraph=True)
    out_qb_tr = gatherer.allocate_qb_buffers(torch.device("cpu"))
    out_woa_tr = gatherer.allocate_woa_buffers(torch.device("cpu"))
    q_tr, w_tr = c_direct(
        dep, tok, out_qb_tr[0], out_qb_tr[1], out_woa_tr[0], out_woa_tr[1]
    )
    assert q_tr is out_qb_tr[0]
    assert torch.equal(out_qb_tr[0].view(torch.uint8), ref["qb_vals"])
    assert torch.equal(w_tr.view(torch.uint8), ref["woa_vals"])
    assert any(
        "weight_dma_gather_slice" in str(n.target)
        for n in captured_graphs[-1].graph.nodes
    )

    c_fallback = torch.compile(
        _trace_fallback, backend=_capture_backend, fullgraph=True
    )
    out_qb_ms_tr = gatherer_ms.allocate_qb_buffers(torch.device("cpu"))
    out_woa_ms_tr = gatherer_ms.allocate_woa_buffers(torch.device("cpu"))
    q_ms_tr, w_ms_tr = c_fallback(
        dep, tok, out_qb_ms_tr[0], out_qb_ms_tr[1], out_woa_ms_tr[0], out_woa_ms_tr[1]
    )
    assert q_ms_tr is out_qb_ms_tr[0]
    assert torch.equal(out_qb_ms_tr[0].view(torch.uint8), ref_ms["qb_vals"])
    assert torch.equal(w_ms_tr.view(torch.uint8), ref_ms["woa_vals"])
    assert any(
        "weight_dma_unpack_wo_a" in str(n.target)
        for n in captured_graphs[-1].graph.nodes
    )

    with FakeTensorMode(allow_non_fake_inputs=True):
        gm_fake_direct = make_fx(_trace_direct)(
            dep, tok, out_qb_tr[0], out_qb_tr[1], out_woa_tr[0], out_woa_tr[1]
        )
        gm_fake_fallback = make_fx(_trace_fallback)(
            dep,
            tok,
            out_qb_ms_tr[0],
            out_qb_ms_tr[1],
            out_woa_ms_tr[0],
            out_woa_ms_tr[1],
        )
        assert any(
            "weight_dma_gather_slice" in str(n.target)
            for n in gm_fake_direct.graph.nodes
        )
        assert any(
            "weight_dma_unpack_wo_a" in str(n.target)
            for n in gm_fake_fallback.graph.nodes
        )

    # Case 7: Staged handoff guard fails closed if a weight gather omits or ignores caller carry slots.
    good_handoff = [SimpleNamespace(q_b=qb, pending_wo=None, pending_woa=p_woa_ms)]
    _verify_wg_handoff_destination(good_handoff, out_qb, out_woa_ms)
    _verify_wg_handoff_destination(None, out_qb, out_woa_ms)
    tuple_handoff = [SimpleNamespace(q_b=out_qb, pending_wo=None, pending_woa=None)]
    _verify_wg_handoff_destination(tuple_handoff, out_qb, None)
    wrong_qb = gatherer.allocate_qb_buffers(torch.device("cpu"))
    with pytest.raises(RuntimeError, match="out_next_qb"):
        _verify_wg_handoff_destination(good_handoff, wrong_qb, None)
    with pytest.raises(RuntimeError, match="out_next_qb"):
        _verify_wg_handoff_destination(tuple_handoff, (out_qb[0], wrong_qb[1]), None)
    wrong_woa = gatherer_ms.allocate_woa_buffers(torch.device("cpu"))
    with pytest.raises(RuntimeError, match="out_next_woa"):
        _verify_wg_handoff_destination(good_handoff, out_qb, wrong_woa)
    with pytest.raises(RuntimeError, match="produced no handoff"):
        _verify_wg_handoff_destination([], out_qb, None)

    # Case 8: Odd-byte-aligned destinations fail closed in _slice_dst_for_op and cleanly fall back in direct gather.
    odd_raw = torch.empty(9, dtype=torch.uint8)[1:]
    with pytest.raises(ValueError, match="2-byte aligned"):
        _slice_dst_for_op(SimpleNamespace(dst_shape=(4,)), odd_raw)
    even_raw = torch.empty(10, dtype=torch.uint8)[2:]
    sliced_even = _slice_dst_for_op(SimpleNamespace(dst_shape=(4,)), even_raw)
    assert sliced_even.shape == (4,) and sliced_even.dtype == torch.bfloat16

    qb_v_odd = (
        torch.full((out_qb[0].numel() + 1,), 0xFF, dtype=torch.uint8)[1:]
        .view(torch.float8_e4m3fn)
        .view(out_qb[0].shape)
    )
    qb_s_odd = torch.full((out_qb[1].numel() + 1,), 0xFF, dtype=torch.uint8)[1:].view(
        out_qb[1].shape
    )
    assert not gatherer._can_direct_gather_qb((qb_v_odd, out_qb[1]))
    assert not gatherer._can_direct_gather_qb((out_qb[0], qb_s_odd))
    p_qb_odd = gatherer.start_qb(
        0, [dep], channel_token=tok, out_qb=(qb_v_odd, qb_s_odd)
    )
    assert p_qb_odd.qb_vals_out is None
    assert p_qb_odd.copy_out_qb == (qb_v_odd, qb_s_odd)
    qb_odd = gatherer.finish_qb(p_qb_odd, [dep])
    assert qb_odd.weight.values is qb_v_odd
    assert torch.equal(qb_v_odd.view(torch.uint8), ref["qb_vals"])
    assert torch.equal(qb_odd.weight.scale_mma.view(torch.uint8), ref["qb_sc"])

    woa_v_odd = (
        torch.full((out_woa[0].numel() + 1,), 0xFF, dtype=torch.uint8)[1:]
        .view(torch.float8_e4m3fn)
        .view(out_woa[0].shape)
    )
    woa_s_odd = torch.full((out_woa[1].numel() + 1,), 0xFF, dtype=torch.uint8)[1:].view(
        out_woa[1].shape
    )
    assert not gatherer._can_direct_gather_woa((woa_v_odd, out_woa[1]))
    assert not gatherer._can_direct_gather_woa((out_woa[0], woa_s_odd))
    p_woa_odd = gatherer.start_wo_a(
        0, [dep], channel_token=tok, out_woa=(woa_v_odd, woa_s_odd)
    )
    assert p_woa_odd.woa_vals_bufs != ()
    gatherer.wait_wo_a(p_woa_odd, [dep])
    wo_a_odd = gatherer.assemble_wo_a_from_pending(p_woa_odd)
    assert torch.equal(wo_a_odd.values.view(torch.uint8), ref["woa_vals"])
    assert torch.equal(wo_a_odd.scale_mma.view(torch.uint8), ref["woa_sc"])

    # Compiled fullgraph direct-gather path also handles odd-offset runtime destinations cleanly.
    qb_v_odd_c = (
        torch.full((out_qb[0].numel() + 1,), 0xFF, dtype=torch.uint8)[1:]
        .view(torch.float8_e4m3fn)
        .view(out_qb[0].shape)
    )
    qb_s_odd_c = torch.full((out_qb[1].numel() + 1,), 0xFF, dtype=torch.uint8)[1:].view(
        out_qb[1].shape
    )
    woa_v_odd_c = (
        torch.full((out_woa[0].numel() + 1,), 0xFF, dtype=torch.uint8)[1:]
        .view(torch.float8_e4m3fn)
        .view(out_woa[0].shape)
    )
    woa_s_odd_c = torch.full((out_woa[1].numel() + 1,), 0xFF, dtype=torch.uint8)[1:].view(
        out_woa[1].shape
    )
    q_tr_odd, w_tr_odd = c_direct(
        dep, tok, qb_v_odd_c, qb_s_odd_c, woa_v_odd_c, woa_s_odd_c
    )
    assert q_tr_odd is qb_v_odd_c
    assert torch.equal(qb_v_odd_c.view(torch.uint8), ref["qb_vals"])
    assert torch.equal(qb_s_odd_c.permute(3, 4, 1, 5, 2, 0), ref["qb_sc"])
    assert torch.equal(w_tr_odd.view(torch.uint8), ref["woa_vals"])
    assert torch.equal(woa_s_odd_c.permute(3, 4, 1, 5, 2, 0), ref["woa_sc"])

    # FakeTensor and FunctionalTensor alignment checks avoid data_ptr() and respect storage_offset
    # (including unbacked symbolic sizes on CPU-only PyTorch).
    from torch._subclasses.functional_tensor import (
        FunctionalTensor,
        FunctionalTensorMode,
    )
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        fake_base = torch.empty(10, dtype=torch.uint8, device="cpu")
        assert weight_gather._is_byte_aligned(fake_base[2:], 2)
        assert not weight_gather._is_byte_aligned(fake_base[1:], 2)
        assert not weight_gather._is_byte_aligned(fake_base[2:], 4)
        assert weight_gather._is_byte_aligned(fake_base[4:], 4)
        sym_n = shape_env.create_unbacked_symint()
        fake_sym = torch.empty((sym_n,), dtype=torch.uint8, device="cpu")
        assert weight_gather._is_byte_aligned(fake_sym, 2)
        with FunctionalTensorMode():
            func_even = FunctionalTensor.to_functional(fake_base[2:])
            func_odd = FunctionalTensor.to_functional(fake_base[1:])
            assert weight_gather._is_byte_aligned(func_even, 2)
            assert not weight_gather._is_byte_aligned(func_odd, 2)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)
@torch.no_grad()
def test_uncoalesced_weight_gather_and_woa_unpack_cuda(monkeypatch):
    """Verify CUDA _slice_dst_for_op, auxiliary-stream direct gather, and _copy_unpack_wo_a Triton vs fallback."""
    from hyperflare_recipes.components.weight_gather import (
        _copy_unpack_wo_a,
        _slice_dst_for_op,
    )

    device = torch.device("cuda:0")
    workspace = ScratchArena(device, overlap=True)

    # Single-slice uncoalesced direct gather on CUDA with real auxiliary stream + CUDA events.
    gatherer, ref = _build_cpu_ds41_gatherer(
        monkeypatch,
        world=2,
        num_heads=4,
        o_groups=4,
        max_shard_bytes=32768,
        device=device,
        workspace=workspace,
    )
    assert gatherer.use_aux_stream is True
    assert gatherer.stream_handle != 0
    assert "qb" not in gatherer._packed_ops
    assert "woa" not in gatherer._packed_ops

    tok = torch.zeros((1,), dtype=torch.int32, device=device)
    dep = torch.zeros((1,), dtype=torch.float32, device=device)

    # _slice_dst_for_op zero-copy storage aliasing on contiguous CUDA FP8/uint8 buffers and fail-closed guards.
    out_qb = gatherer.allocate_qb_buffers(device)
    qb_v_op = gatherer._tensor_ops["qb_vals"][0][2]
    qb_s_op = gatherer._tensor_ops["qb_sc"][0][2]
    sliced_v = _slice_dst_for_op(qb_v_op, out_qb[0])
    sliced_s = _slice_dst_for_op(qb_s_op, out_qb[1])
    assert sliced_v.data_ptr() == out_qb[0].data_ptr()
    assert sliced_s.data_ptr() == out_qb[1].data_ptr()
    assert sliced_v.shape == qb_v_op.dst_shape and sliced_v.dtype == torch.bfloat16
    assert sliced_s.shape == qb_s_op.dst_shape and sliced_s.dtype == torch.bfloat16
    strided_cuda = torch.empty((512, 160), dtype=torch.uint8, device=device)[:, :128]
    with pytest.raises(ValueError, match="must be contiguous"):
        _slice_dst_for_op(qb_v_op, strided_cuda)
    with pytest.raises(ValueError, match="smaller than required"):
        _slice_dst_for_op(qb_v_op, torch.empty((16,), dtype=torch.uint8, device=device))

    # Direct uncoalesced start_qb on CUDA aux stream.
    out_qb[0].view(torch.uint8).fill_(0xFF)
    out_qb[1].fill_(0xFF)
    pending_qb = gatherer.start_qb(0, [dep], channel_token=tok, out_qb=out_qb)
    assert pending_qb.qb_vals_out is out_qb[0]
    assert pending_qb.qb_sc_out is out_qb[1]
    assert pending_qb.qb_vals_bufs == ()
    assert pending_qb.qb_sc_bufs == ()
    qb = gatherer.finish_qb(pending_qb, [dep])
    torch.cuda.synchronize(device)
    assert qb.weight.values is out_qb[0]
    assert torch.equal(out_qb[0].view(torch.uint8), ref["qb_vals"])
    assert torch.equal(qb.weight.scale_mma.view(torch.uint8), ref["qb_sc"])

    # Direct uncoalesced start_wo_a on CUDA aux stream.
    out_woa = gatherer.allocate_woa_buffers(device)
    out_woa[0].view(torch.uint8).fill_(0xFF)
    out_woa[1].fill_(0xFF)
    pending_woa = gatherer.start_wo_a(0, [dep], channel_token=tok, out_woa=out_woa)
    assert pending_woa.woa_vals_out is out_woa[0]
    assert pending_woa.woa_sc_out is out_woa[1]
    assert pending_woa.woa_vals_bufs == ()
    assert pending_woa.woa_sc_bufs == ()
    gatherer.wait_wo_a(pending_woa, [dep])
    wo_a = gatherer.assemble_wo_a_from_pending(pending_woa)
    torch.cuda.synchronize(device)
    assert torch.equal(wo_a.values.view(torch.uint8), ref["woa_vals"])
    assert torch.equal(wo_a.scale_mma.view(torch.uint8), ref["woa_sc"])

    # Direct uncoalesced start_qb_woa + start_wob + unpack_layer on CUDA aux stream.
    out_qb2 = gatherer.allocate_qb_buffers(device)
    out_woa2 = gatherer.allocate_woa_buffers(device)
    out_qb2[0].view(torch.uint8).fill_(0xFF)
    out_qb2[1].fill_(0xFF)
    out_woa2[0].view(torch.uint8).fill_(0xFF)
    out_woa2[1].fill_(0xFF)
    pending_qb_woa = gatherer.start_qb_woa(0, [dep], channel_token=tok, out_qb=out_qb2)
    assert pending_qb_woa.qb_vals_out is out_qb2[0]
    assert pending_qb_woa.qb_sc_out is out_qb2[1]
    gatherer.wait_qb_woa(pending_qb_woa, [dep])
    pending_wob = gatherer.start_wob(
        0, [dep], channel_token=tok, pending_qb_woa=pending_qb_woa, out_woa=out_woa2
    )
    gatherer.wait_wob(pending_wob, [dep])
    unpacked = gatherer.unpack_layer(pending_qb_woa, pending_wob)
    torch.cuda.synchronize(device)
    assert unpacked.q_b.weight.values is out_qb2[0]
    assert torch.equal(out_qb2[0].view(torch.uint8), ref["qb_vals"])
    assert torch.equal(unpacked.q_b.weight.scale_mma.view(torch.uint8), ref["qb_sc"])
    assert torch.equal(unpacked.output.wo_a.values.view(torch.uint8), ref["woa_vals"])
    assert torch.equal(unpacked.output.wo_a.scale_mma.view(torch.uint8), ref["woa_sc"])
    assert torch.equal(unpacked.output.wo_b.values.view(torch.uint8), ref["wob_vals"])
    assert torch.equal(unpacked.output.wo_b.scale_mma.view(torch.uint8), ref["wob_sc"])

    # Cross-device carry buffer rejection on CUDA (CPU buffers fail closed).
    cpu_woa = gatherer.allocate_woa_buffers(torch.device("cpu"))
    with pytest.raises(ValueError, match="out_woa values expected.*device cuda:0"):
        gatherer.start_wo_a(0, [dep], channel_token=tok, out_woa=cpu_woa)
    cpu_qb = gatherer.allocate_qb_buffers(torch.device("cpu"))
    p_qb_cpu = gatherer.start_qb(0, [dep], channel_token=tok, out_qb=cpu_qb)
    with pytest.raises(ValueError, match="destination values expected.*device cuda:0"):
        gatherer.finish_qb(p_qb_cpu, [dep])

    # _copy_unpack_wo_a CUDA Triton fast path (contiguous) vs PyTorch fallback (strided) for uncoalesced and packed inputs.
    shards3, cfg3, ref3 = _make_synthetic_ds41_shards(
        world=3,
        num_heads=5,
        head_dim=128,
        q_lora_rank=128,
        o_groups=5,
        o_lora_rank=128,
        hidden_size=256,
        device=device,
        seed=97,
    )
    g3 = DS41AttentionWeightGatherer._build_geometry(shards3[0], cfg3, 3)
    rv3 = [_extract_ds41_shard_views(s, g3) for s in shards3]
    woa_v_cat = torch.cat([rv[2] for rv in rv3], dim=0).contiguous()
    woa_s_cat = torch.cat([rv[3] for rv in rv3], dim=0).contiguous()
    woa_packed_cat = torch.stack(
        [_prepack_pair_u8(rv[2], rv[3]).view(torch.bfloat16) for rv in rv3], dim=0
    ).contiguous()

    triton_launches = 0
    real_kernel = weight_gather._fused_unpack_woa_kernel

    class _KernelLaunchSpy:
        def __getitem__(self, grid):
            nonlocal triton_launches
            triton_launches += 1
            return real_kernel[grid]

    monkeypatch.setattr(weight_gather, "_fused_unpack_woa_kernel", _KernelLaunchSpy())

    for w1_packed, w1_v, w1_s in (
        (False, [woa_v_cat], [woa_s_cat]),
        (True, [woa_packed_cat], []),
    ):
        # Contiguous CUDA destinations dispatch to _fused_unpack_woa_kernel.
        triton_launches = 0
        contig_v = torch.full(
            (g3.o_groups, g3.o_lora_rank, g3.group_width),
            0xFF,
            dtype=torch.uint8,
            device=device,
        ).view(torch.float8_e4m3fn)
        contig_s = torch.full(
            (g3.o_groups, g3.wo_a_m_tiles, g3.wo_a_k_tiles, 32, 4, 4),
            0xFF,
            dtype=torch.uint8,
            device=device,
        )
        _copy_unpack_wo_a(
            w1_v,
            w1_s,
            [],
            [],
            contig_v,
            contig_s,
            world=3,
            o_groups=g3.o_groups,
            local_groups=g3.local_groups,
            w1_groups=g3.local_groups,
            w2_groups=0,
            o_lora_rank=g3.o_lora_rank,
            group_width=g3.group_width,
            wo_a_m_tiles=g3.wo_a_m_tiles,
            wo_a_k_tiles=g3.wo_a_k_tiles,
            w1_packed=w1_packed,
            w2_packed=False,
        )
        torch.cuda.synchronize(device)
        assert triton_launches == 1
        assert torch.equal(
            contig_v.permute(1, 2, 0).view(torch.uint8), ref3["woa_vals"]
        )
        assert torch.equal(contig_s.permute(3, 4, 1, 5, 2, 0), ref3["woa_sc"])

        # Strided CUDA destinations skip the flat-pointer Triton kernel and mutate in place via PyTorch fallback.
        triton_launches = 0
        strided_v_backing = torch.full(
            (g3.o_groups, g3.o_lora_rank, g3.group_width + 32),
            0xFF,
            dtype=torch.uint8,
            device=device,
        ).view(torch.float8_e4m3fn)
        strided_v = strided_v_backing[:, :, : g3.group_width]
        strided_s_backing = torch.full(
            (g3.o_groups, g3.wo_a_m_tiles, g3.wo_a_k_tiles, 32, 4, 8),
            0xFF,
            dtype=torch.uint8,
            device=device,
        )
        strided_s = strided_s_backing[..., :4]
        assert not strided_v.is_contiguous() and not strided_s.is_contiguous()
        _copy_unpack_wo_a(
            w1_v,
            w1_s,
            [],
            [],
            strided_v,
            strided_s,
            world=3,
            o_groups=g3.o_groups,
            local_groups=g3.local_groups,
            w1_groups=g3.local_groups,
            w2_groups=0,
            o_lora_rank=g3.o_lora_rank,
            group_width=g3.group_width,
            wo_a_m_tiles=g3.wo_a_m_tiles,
            wo_a_k_tiles=g3.wo_a_k_tiles,
            w1_packed=w1_packed,
            w2_packed=False,
        )
        torch.cuda.synchronize(device)
        assert triton_launches == 0
        assert torch.equal(
            strided_v.permute(1, 2, 0).contiguous().view(torch.uint8), ref3["woa_vals"]
        )
        assert torch.equal(
            strided_s.permute(3, 4, 1, 5, 2, 0).contiguous(), ref3["woa_sc"]
        )
        assert torch.all(
            strided_v_backing[:, :, g3.group_width :].view(torch.uint8) == 0xFF
        )
        assert torch.all(strided_s_backing[..., 4:] == 0xFF)


def _uncoalesced_weight_gather_dma_rank(rank: int, world_size: int, rendezvous: str):
    """Multi-GPU worker verifying real DmaAllReduce uncoalesced DS41 weight gathers into caller buffers."""
    from b12x.comm.pcie import DmaAllReduce
    from b12x.preparation import PreparationSession
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.compilation import compile_forward

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=2),
    )
    group = dist.group.WORLD
    coordinator = CollectivePreparation(group)
    workspace = ScratchArena(device, overlap=True)

    def _run_geometry(
        *,
        num_heads: int,
        o_groups: int,
        max_shard_bytes: int,
        expect_direct: bool,
        run_cuda_graph: bool,
        seed: int,
    ) -> None:
        shards, cfg, ref = _make_synthetic_ds41_shards(
            world=world_size,
            num_heads=num_heads,
            head_dim=128,
            q_lora_rank=128,
            o_groups=o_groups,
            o_lora_rank=128,
            hidden_size=256,
            device=device,
            seed=seed,
        )
        runtime = DmaAllReduce(
            exchange_group=group,
            device=device,
            max_bytes=max_shard_bytes * world_size,
        )
        graph = torch.cuda.CUDAGraph() if run_cuda_graph else None
        try:
            pol = WeightGatherPolicy(
                weight_prepack=True,
                asym_wg_dma=True,
                wg_segmented_dma=True,
                wg_scratch_views=True,
                wg_decouple_wob=expect_direct,
                wob_double_buf=False,
            )
            with PreparationSession(
                device=device,
                autotune=True,
                compile_workers=0,
                collective_barrier=coordinator.barrier,
            ) as session:
                gatherer = DS41AttentionWeightGatherer(
                    [shards[rank]],
                    cfg,
                    world_size=world_size,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"tp{world_size}_h{num_heads}_cap{max_shard_bytes}",
                    workspace=workspace,
                    device=device,
                    policy=pol,
                )
                gatherer.functional(session=session)
                assert gatherer.use_aux_stream is True
                assert "qb" not in gatherer._packed_ops
                assert "woa" not in gatherer._packed_ops

                tok = torch.zeros((1,), dtype=torch.int32, device=device)
                dep = torch.zeros((1,), dtype=torch.float32, device=device)

                # 1. Eager start_qb -> finish_qb into poisoned carry buffers.
                out_qb = gatherer.allocate_qb_buffers(device)
                out_qb[0].view(torch.uint8).fill_(0xFF)
                out_qb[1].fill_(0xFF)
                dist.barrier(group=group)
                p_qb = gatherer.start_qb(0, [dep], channel_token=tok, out_qb=out_qb)
                if expect_direct:
                    assert p_qb.qb_vals_out is out_qb[0]
                    assert p_qb.qb_sc_out is out_qb[1]
                    assert p_qb.qb_vals_bufs == ()
                    assert p_qb.qb_sc_bufs == ()
                else:
                    assert p_qb.qb_vals_out is None
                    assert p_qb.copy_out_qb == out_qb
                qb = gatherer.finish_qb(p_qb, [dep])
                torch.cuda.synchronize(device)
                assert qb.weight.values is out_qb[0]
                assert torch.equal(out_qb[0].view(torch.uint8), ref["qb_vals"])
                assert torch.equal(qb.weight.scale_mma.view(torch.uint8), ref["qb_sc"])

                # 2. Eager start_wo_a -> wait_wo_a -> assemble_wo_a_from_pending into poisoned carry buffers.
                out_woa = gatherer.allocate_woa_buffers(device)
                out_woa[0].view(torch.uint8).fill_(0xFF)
                out_woa[1].fill_(0xFF)
                dist.barrier(group=group)
                p_woa = gatherer.start_wo_a(
                    0, [dep], channel_token=tok, out_woa=out_woa
                )
                assert p_woa.woa_vals_out is out_woa[0]
                assert p_woa.woa_sc_out is out_woa[1]
                if expect_direct:
                    assert p_woa.woa_vals_bufs == ()
                    assert p_woa.woa_sc_bufs == ()
                gatherer.wait_wo_a(p_woa, [dep])
                wo_a = gatherer.assemble_wo_a_from_pending(p_woa)
                torch.cuda.synchronize(device)
                assert torch.equal(wo_a.values.view(torch.uint8), ref["woa_vals"])
                assert torch.equal(wo_a.scale_mma.view(torch.uint8), ref["woa_sc"])

                # 3. Eager start_qb_woa -> wait_qb_woa -> start_wob -> wait_wob -> unpack_layer.
                out_qb2 = gatherer.allocate_qb_buffers(device)
                out_woa2 = gatherer.allocate_woa_buffers(device)
                out_qb2[0].view(torch.uint8).fill_(0xFF)
                out_qb2[1].fill_(0xFF)
                out_woa2[0].view(torch.uint8).fill_(0xFF)
                out_woa2[1].fill_(0xFF)
                dist.barrier(group=group)
                p_qb_woa = gatherer.start_qb_woa(
                    0, [dep], channel_token=tok, out_qb=out_qb2
                )
                if expect_direct:
                    assert p_qb_woa.qb_vals_out is out_qb2[0]
                    assert p_qb_woa.qb_sc_out is out_qb2[1]
                else:
                    assert p_qb_woa.qb_vals_out is None
                    assert p_qb_woa.copy_out_qb == out_qb2
                gatherer.wait_qb_woa(p_qb_woa, [dep])
                p_wob = gatherer.start_wob(
                    0,
                    [dep],
                    channel_token=tok,
                    pending_qb_woa=p_qb_woa,
                    out_woa=out_woa2,
                )
                gatherer.wait_wob(p_wob, [dep])
                unpacked = gatherer.unpack_layer(p_qb_woa, p_wob)
                torch.cuda.synchronize(device)
                assert unpacked.q_b.weight.values is out_qb2[0]
                assert torch.equal(out_qb2[0].view(torch.uint8), ref["qb_vals"])
                assert torch.equal(
                    unpacked.q_b.weight.scale_mma.view(torch.uint8), ref["qb_sc"]
                )
                assert torch.equal(
                    unpacked.output.wo_a.values.view(torch.uint8), ref["woa_vals"]
                )
                assert torch.equal(
                    unpacked.output.wo_a.scale_mma.view(torch.uint8), ref["woa_sc"]
                )
                assert torch.equal(
                    unpacked.output.wo_b.values.view(torch.uint8), ref["wob_vals"]
                )
                assert torch.equal(
                    unpacked.output.wo_b.scale_mma.view(torch.uint8), ref["wob_sc"]
                )

                # 4. Compiled CUDA graph capture and replay into poisoned caller carry buffers.
                if run_cuda_graph and graph is not None:
                    graph_qb = gatherer.allocate_qb_buffers(device)
                    graph_woa = gatherer.allocate_woa_buffers(device)

                    def _compiled_step():
                        pq = gatherer.start_qb(
                            0, [dep], channel_token=tok, out_qb=graph_qb
                        )
                        q_res = gatherer.finish_qb(pq, [dep])
                        pw = gatherer.start_wo_a(
                            0, [dep], channel_token=tok, out_woa=graph_woa
                        )
                        gatherer.wait_wo_a(pw, [dep])
                        w_res = gatherer.assemble_wo_a_from_pending(pw)
                        return q_res.weight.values, w_res.values

                    dist.barrier(group=group)
                    compiled = compile_forward(_compiled_step)
                    compiled()
                    torch.cuda.synchronize(device)
                    stream = torch.cuda.Stream(device=device)
                    stream.wait_stream(torch.cuda.current_stream(device))
                    dist.barrier(group=group)
                    with (
                        runtime.capture(stream=stream),
                        session.capture(),
                        torch.cuda.graph(graph, stream=stream),
                    ):
                        compiled()
                    torch.cuda.synchronize(device)
                    session.freeze()

                    for _ in range(2):
                        graph_qb[0].view(torch.uint8).fill_(0xFF)
                        graph_qb[1].fill_(0xFF)
                        graph_woa[0].view(torch.uint8).fill_(0xFF)
                        graph_woa[1].fill_(0xFF)
                        torch.cuda.synchronize(device)
                        dist.barrier(group=group)
                        graph.replay()
                        torch.cuda.synchronize(device)
                        assert torch.equal(
                            graph_qb[0].view(torch.uint8), ref["qb_vals"]
                        )
                        assert torch.equal(
                            graph_qb[1].permute(3, 4, 1, 5, 2, 0), ref["qb_sc"]
                        )
                        assert torch.equal(
                            graph_woa[0].permute(1, 2, 0).view(torch.uint8),
                            ref["woa_vals"],
                        )
                        assert torch.equal(
                            graph_woa[1].permute(3, 4, 1, 5, 2, 0), ref["woa_sc"]
                        )
                    dist.barrier(group=group)
                    graph.reset()
        finally:
            if graph is not None:
                graph.reset()
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            if sys.exception() is None:
                runtime.close()

    try:
        # Geometry A: uncoalesced single-slice unpadded direct gather + compiled CUDA graph replay.
        _run_geometry(
            num_heads=2 * world_size,
            o_groups=2 * world_size,
            max_shard_bytes=32768,
            expect_direct=True,
            run_cuda_graph=True,
            seed=101 + world_size,
        )
        # Geometry B: multi-slice fallback (TP=2) or asymmetric padded fallback (TP=3), including compiled CUDA graph replay.
        if world_size == 2:
            _run_geometry(
                num_heads=4,
                o_groups=4,
                max_shard_bytes=16384,
                expect_direct=False,
                run_cuda_graph=True,
                seed=202,
            )
        else:
            _run_geometry(
                num_heads=5,
                o_groups=5,
                max_shard_bytes=32768,
                expect_direct=False,
                run_cuda_graph=True,
                seed=303,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and FLARE_RUN_TP_CUDA_TESTS=1",
)
@pytest.mark.parametrize("world_size", [2, 3])
def test_uncoalesced_weight_gather_real_dma_tp_cuda(world_size: int, tmp_path):
    """Verify real multi-GPU PCIe DMA uncoalesced q_b and wo_a gathers populate caller carry buffers."""
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"requires >= {world_size} CUDA GPUs")
    mp.spawn(
        _uncoalesced_weight_gather_dma_rank,
        args=(world_size, (tmp_path / f"rendezvous_tp{world_size}").as_uri()),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize(
    "kernel_name",
    [
        "_compact_wob_last_rank_kernel",
        "_fused_unpack_wob_kernel",
        "_fused_unpack_woa_kernel",
        "_fused_unpack_qb_kernel",
    ],
)
def test_weight_gather_non_views3_sm120_ptx_evict_first_and_v4(kernel_name: str):
    """Offline SM120 PTX check: non-views3 weight-gather unpackers stream loads with 128-bit evict_first and write-back stores."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")

    import triton.compiler
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if kernel_name == "_compact_wob_last_rank_kernel":
        fn = weight_gather._compact_wob_last_rank_kernel
        signature = {"SRC": "*i32", "DST": "*i32"}
        constexprs = {
            "HIDDEN": 5120,
            "LOCAL_COLS_I32": 768,
            "LAST_COLS_I32": 512,
            "M_TILES": 40,
            "LOCAL_KTILES": 24,
            "LAST_KTILES": 16,
            "FULL_VALS_I32": 3932160,
            "LAST_VALS_I32": 2621440,
            "BLOCK_I32": 512,
        }
    elif kernel_name == "_fused_unpack_wob_kernel":
        fn = weight_gather._fused_unpack_wob_kernel
        signature = {"SRC_VALS": "*i32", "SRC_SC": "*i32", "DST_VALS": "*i32", "DST_SC": "*i32"}
        constexprs = {
            "WORLD": 3,
            "HIDDEN": 5120,
            "LOCAL_COLS_I32": 768,
            "LAST_COLS_I32": 512,
            "FULL_COLS_I32": 2048,
            "M_TILES": 40,
            "LOCAL_KTILES": 24,
            "LAST_KTILES": 16,
            "FULL_KTILES": 64,
            "RANK_VALS_STRIDE_I32": 4055040,
            "RANK_SC_STRIDE_I32": 4055040,
            "SC_LAST_DELTA_I32": -1310720,
            "BLOCK_I32": 256,
        }
    elif kernel_name == "_fused_unpack_woa_kernel":
        fn = weight_gather._fused_unpack_woa_kernel
        signature = {
            "W1_VALS": "*i32",
            "W1_SC": "*i32",
            "W2_VALS": "*i32",
            "W2_SC": "*i32",
            "DST_VALS": "*i32",
            "DST_SC": "*i32",
        }
        constexprs = {
            "WORLD": 3,
            "O_GROUPS": 8,
            "LOCAL_GROUPS": 3,
            "W1_GROUPS": 2,
            "O_RANK": 1024,
            "GROUP_WIDTH_I32": 1024,
            "M_TILES": 8,
            "K_TILES": 32,
            "W1_VALS_STRIDE_I32": 2162688,
            "W1_SC_STRIDE_I32": 2162688,
            "W2_VALS_STRIDE_I32": 1081344,
            "W2_SC_STRIDE_I32": 1081344,
            "W1_SC_LAST_DELTA_I32": 0,
            "W2_SC_LAST_DELTA_I32": 0,
            "ROWS_PER_CTA": 16,
            "BLOCK_I32": 512,
        }
    elif kernel_name == "_fused_unpack_qb_kernel":
        fn = weight_gather._fused_unpack_qb_kernel
        signature = {"SRC_PACKED": "*i32", "DST_VALS": "*i32", "DST_SC": "*i32"}
        constexprs = {
            "WORLD": 3,
            "FULL_Q_ROWS": 32768,
            "LOCAL_Q_ROWS": 11008,
            "Q_K_I32": 320,
            "FULL_Q_MTILES": 256,
            "LOCAL_Q_MTILES": 86,
            "Q_KTILES": 10,
            "VALS_I32_PER_RANK": 3522560,
            "LAST_VALS_I32": 3440640,
            "RANK_STRIDE_I32": 3632640,
            "ROWS_PER_CTA": 32,
            "BLOCK_I32": 512,
        }
    else:
        raise AssertionError(kernel_name)

    compiled = triton.compiler.compile(
        ASTSource(
            fn=fn,
            signature=signature,
            constexprs=constexprs,
            attrs={(i,): [["tt.divisibility", 16]] for i in range(len(signature))},
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    assert compiled.metadata.shared == 0

    ptx = compiled.asm["ptx"]
    assert "L2::evict_first" in ptx

    evict_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" in line]
    normal_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" not in line]
    v4_loads = [line for line in evict_loads if ".v4.b32" in line or ".b128" in line]
    evict_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" in line]
    normal_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" not in line]
    v4_stores = [line for line in normal_stores if ".v4.b32" in line or ".b128" in line]

    assert len(evict_loads) > 0, f"{kernel_name}: expected evict_first ld.global ops"
    assert len(normal_loads) == 0, f"{kernel_name}: expected all source loads to stream with evict_first, got {len(normal_loads)}"
    assert len(evict_stores) == 0, f"{kernel_name}: expected live DST stores to stay write-back, got {len(evict_stores)} evict_first stores"
    if constexprs["BLOCK_I32"] == 512:
        assert len(v4_loads) > 0, f"{kernel_name}: expected 128-bit v4.b32 evict_first loads at BLOCK_I32=512"
        assert len(v4_stores) > 0, f"{kernel_name}: expected 128-bit v4.b32 write-back stores at BLOCK_I32=512"
