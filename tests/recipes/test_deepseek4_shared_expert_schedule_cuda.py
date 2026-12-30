# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-free DeepSeek V4 shared-expert tuning and compiled replay on SM120."""

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.moe import fused_moe
from b12x.quantization import swizzle_block_scale

from hyperflare_recipes.components.expert_overlap import (
    BASE_SHARED_EXPERT_SCHEDULES,
    has_shared_expert_schedule_targets,
    tune_shared_expert_schedules,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import MLPWeights, prepare_experts_weights
from hyperflare_recipes.recipes.deepseek4 import decoder
from hyperflare_recipes.recipes.deepseek4.weights import ExpertWeights, LayerWeights
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0) != (12, 0),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an SM120 device",
)

_EXPERTS = 16


def _weights(device, shard):
    hidden, inter = 4096, 2048 // shard.world_size
    generator = torch.Generator(device=device).manual_seed(137)

    def matrix(rows, columns, dtype=torch.bfloat16):
        return torch.empty((rows, columns), dtype=dtype, device=device).normal_(std=0.04, generator=generator)

    def scales(rows, columns):
        blocks = torch.full((_EXPERTS, rows, columns // 16), 0.0625, device=device)
        return swizzle_block_scale(blocks.to(torch.float8_e4m3fn))

    w13 = torch.randint(256, (_EXPERTS, 2 * inter, hidden // 2), dtype=torch.uint8,
                        device=device, generator=generator)
    # Disjoint output stripes and one active K tile prevent atomic scatter order from changing BF16 sums.
    w2 = torch.zeros((_EXPERTS, hidden, inter // 2), dtype=torch.uint8, device=device)
    width = hidden // _EXPERTS
    for expert in range(_EXPERTS):
        w2[expert, expert * width:(expert + 1) * width, :32].random_(256, generator=generator)
    plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w31"),
        activation=fused_moe.ActivationSpec(
            mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16, outer_scale="token",
        ),
        geometry=fused_moe.MoEGeometry(num_experts=_EXPERTS, hidden_size=hidden, intermediate_size=inter),
    )
    experts = prepare_experts_weights(plan=plan, weights=fused_moe.PackedWeights(
        w13=w13, w2=w2, w13_block_scales=scales(2 * inter, hidden), w2_block_scales=scales(hidden, inter),
        w13_global_scales=torch.full((_EXPERTS,), 0.25, device=device),
        w2_global_scales=torch.full((_EXPERTS,), 0.5, device=device),
    ))
    weights = ExpertWeights(
        router=matrix(_EXPERTS, hidden, torch.float32),
        correction=torch.linspace(-0.01, 0.01, _EXPERTS, device=device),
        vision_correction=torch.zeros(_EXPERTS, device=device),
        token_experts=None,
        experts=experts,
        shared=MLPWeights(matrix(2 * inter, hidden), matrix(hidden, inter)),
    )
    residual = dict.fromkeys(("hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm.weight",
                              "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm.weight"))
    return LayerWeights(attention={}, experts=weights, residual=residual)


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    device, shard = torch.device("cuda:0"), TensorParallelShard(0, 4)
    weights = _weights(device, shard)
    pool = SimpleNamespace(config=SimpleNamespace(text={
        "rms_norm_eps": 1e-6, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20, "swiglu_limit": 10.0,
    }))
    tmp_path = tmp_path_factory.mktemp("deepseek4-schedules")
    arena = ScratchArena(device, overlap=True)
    layers = {}
    with RecordedPreparationSession(
        device=device, checkpoint="deepseek4-synthetic-nvfp4", workload_schema="deepseek4-decode",
        numerical_policy="default", autotune_effort="default", compile_workers=4,
    ) as session:
        session.cache_dir = tmp_path / "b12x"
        session.register_scratch(arena)
        with torch.no_grad(), pytest.MonkeyPatch.context() as patch:
            # Neither attention nor mHC participates in the normalized-input FFN trial.
            patch.setattr(decoder, "PreparedAttention", lambda *args, **kwargs: None)
            patch.setattr(decoder, "PreparedMHC", lambda *args, **kwargs: SimpleNamespace(functional=lambda: None))
            for rows in (4, 16):
                scratch = decoder.Scratch.allocate(rows, 1, shard.world_size, device, blocks=1, experts=_EXPERTS)
                scratch.ffn_hc.normalized.zero_()
                metadata = Metadata.allocate(rows, rows, 1, device)
                metadata.live_counts.fill_(rows)
                # A serial winner releases the overlap owner. The untuned layer retains it for forced schedules.
                layers[rows] = tuple(
                    decoder.PreparedLayer(
                        index, weights, scratch, metadata, pool, None, shard=shard, mode="decode",
                        runtime=None, coordinator=None, session=session, name=f"decode.{rows}.{index}",
                        workspace=arena, carry=False, defer_post=True, tune_overlap=index < 2,
                    )
                    for index in range(3)
                )
        with torch.no_grad():
            session.tune(show_progress=False)
            del scratch, metadata
            assert has_shared_expert_schedule_targets(session)
            report = tune_shared_expert_schedules(session, cache_root=tmp_path)
            assert not has_shared_expert_schedule_targets(session)
            arena.release_preparation()
        yield session, layers, report


def _check_live(actual, expected, live):
    routed, shared = actual
    for branch, reference in zip((routed, shared), expected, strict=True):
        torch.testing.assert_close(branch[:live], reference, rtol=0, atol=0)
    assert (routed[live:] == 0).all()


def _check_graph(session, layer, source, metadata, cases):
    routed_out, shared_out = torch.empty_like(source), torch.empty_like(source)

    def forward():
        routed, shared = layer._run_ffn(source, overlap=layer.concurrent_shared, launch_order=None, metadata=metadata)
        routed_out.copy_(routed)
        shared_out.copy_(shared)

    compiled = compile_forward(forward)
    compiled()
    torch.cuda.synchronize(source.device)
    graph = torch.cuda.CUDAGraph()
    try:
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        for live, inputs, expected in cases:
            source.copy_(inputs)
            metadata.live_counts[:1].fill_(live)
            routed_out.fill_(float("nan"))
            shared_out.fill_(float("nan"))
            before = torch.cuda.memory_stats(source.device)
            graph.replay()
            torch.cuda.synchronize(source.device)
            after = torch.cuda.memory_stats(source.device)
            for key in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
                assert after[key] == before[key], key
            _check_live((routed_out, shared_out), expected, live)
    finally:
        graph.reset()


def _check_binding(layer, schedule):
    assert layer.shared_expert_schedule == schedule
    assert layer.concurrent_shared is layer._overlap_owner
    if schedule == "serial":
        assert layer.concurrent_shared is None
    else:
        assert layer.concurrent_shared.schedule == schedule
        assert layer.concurrent_shared.launch_order == int(schedule == "overlap_deferred")


@pytest.mark.parametrize("rows, default", ((4, "overlap_deferred"), (16, "overlap_immediate")))
@torch.no_grad()
def test_deepseek4_schedule_parity_tuning_and_compiled_replay(catalog, rows, default):
    session, layers, report = catalog
    first, second, control = layers[rows]
    assert len(report) == len(layers)
    record, = (item for item in report if item["geometry"]["rows"] == rows)
    assert record["targets"] == 2
    assert record["benchmarked_candidates"] == len(BASE_SHARED_EXPERT_SCHEDULES)
    winner = record["implementation"]
    assert winner in BASE_SHARED_EXPERT_SCHEDULES
    for layer in (first, second):
        _check_binding(layer, winner)
    _check_binding(control, default)

    source = torch.empty((rows, 4096), dtype=torch.bfloat16, device="cuda:0")
    metadata = Metadata.allocate(rows, rows, 1, source.device)
    live_count = metadata.live_counts[:1]
    generator = torch.Generator(device=source.device).manual_seed(261)
    cases = []
    for live in (rows, rows - 1, 1, rows):
        source.normal_(std=0.25, generator=generator)
        # The reference uses finite inputs and all rows active, independent of the trial's live count.
        metadata.live_counts.fill_(rows)
        routes = control.router(control.router_projection(source), metadata)
        expected = (
            control.experts(source, routes.ids, routes.weights)[:live].clone(),
            control.shared(source)[:live].clone(),
        )
        for branch in expected:
            assert torch.isfinite(branch).all()
            assert branch.abs().max() > 0.05
        source[live:].fill_(float("nan"))
        live_count.fill_(live)
        for schedule in BASE_SHARED_EXPERT_SCHEDULES:
            actual = control._run_schedule(source, schedule=schedule, num_valid_tokens=live_count)
            _check_live(actual, expected, live)
            _check_binding(control, default)
        cases.append((live, source.clone(), expected))

    _check_graph(session, first, source, metadata, cases)
    for schedule in ("overlap_immediate", "overlap_deferred", "serial"):
        control.apply_shared_expert_schedule(schedule)
        _check_binding(control, schedule)
        _check_graph(session, control, source, metadata, cases)
