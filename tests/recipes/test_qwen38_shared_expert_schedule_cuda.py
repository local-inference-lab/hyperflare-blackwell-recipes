# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-free SM120 Qwen MoE schedule races and CUDA graph replay."""

import os
from functools import partial

import pytest
import torch
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.expert_overlap import (
    BASE_SHARED_EXPERT_SCHEDULES,
    SHARED_EXPERT_SCHEDULE_SERIAL,
    has_shared_expert_schedule_targets,
    measure_reference_repeatability,
    schedule_launch_order,
    tune_shared_expert_schedules,
    validate_schedule_output_close,
)
from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe, QwenMoeWeights, SharedExpertWeights
from tests.components.test_shared_expert_schedule_tuning_cuda import _make_b12x_fp4_experts

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)

EXPERTS, HIDDEN, INTERMEDIATE = 512, 2560, 640


def _weights(device, packed):
    experts = _make_b12x_fp4_experts(
        num_experts=EXPERTS, hidden=HIDDEN, inter=INTERMEDIATE, gated=True,
        nonlinearity="silu", device=device, swiglu_limit=10.0,
    )
    gen = torch.Generator(device=device).manual_seed(381)

    def matrix(rows, columns):
        return torch.empty((rows, columns), device=device, dtype=torch.bfloat16).normal_(std=0.06, generator=gen)

    router = matrix(EXPERTS, HIDDEN)
    gate = matrix(1, HIDDEN)
    combined = None
    if packed:
        combined = torch.cat((router, gate, router.new_zeros(15, HIDDEN)))
        router, gate = combined[:EXPERTS], combined[EXPERTS:EXPERTS + 1]
    shared = SharedExpertWeights(matrix(2 * INTERMEDIATE, HIDDEN), matrix(HIDDEN, INTERMEDIATE), gate)
    return QwenMoeWeights(router, experts, shared, router_and_gate=combined)


def _reference(layer, source, live):
    projected = layer.shared.project_mlp_runtime(source)
    logits = layer.router_projection(source)
    if layer._packed_router_gate:
        gate = logits[:, EXPERTS:EXPERTS + 1]
        logits = logits[:, :EXPERTS]
    else:
        gate = layer.shared.gate_projection(source)
    routes = layer.routing(logits, num_valid_tokens=live)
    routed = layer.experts(source, routes.ids, routes.weights, num_valid_tokens=live)
    return routed + projected * torch.sigmoid(gate)


def _check_replay(session, layer, source, live, run, *, compile_bound=False):
    device = source.device
    output = torch.empty_like(source)
    gen = torch.Generator(device=device).manual_seed(382)

    def forward():
        output.copy_(run(source, num_valid_tokens=live))

    source.normal_(std=0.1, generator=gen)
    live.fill_(source.shape[0])
    call = compile_forward(forward) if compile_bound else forward
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with session.capture(), torch.cuda.graph(graph, stream=stream):
            call()
        for count in (source.shape[0], 1, source.shape[0] - 1):
            source.normal_(std=0.1, generator=gen)
            source[count:].zero_()
            live.fill_(count)
            samples = [_reference(layer, source, live) for _ in range(3)]
            assert all(torch.isfinite(sample).all() for sample in samples)
            assert samples[0][:count].count_nonzero() > 0
            stats = measure_reference_repeatability(
                samples, reference_schedule=SHARED_EXPERT_SCHEDULE_SERIAL, rtol=0.02, atol=0.02,
            )
            output.fill_(float("nan"))
            torch.cuda.synchronize(device)
            allocations = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocations
            validate_schedule_output_close(output, stats, rtol=0.02, atol=0.02)
            assert output[count:].count_nonzero() == 0
    finally:
        torch.cuda.synchronize(device)
        graph.reset()


@pytest.mark.parametrize("packed", [False, True], ids=["separate_gate", "packed_gate"])
@torch.no_grad()
def test_qwen_shared_expert_schedule_race_and_replay(packed, tmp_path):
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120")
    with RecordedPreparationSession(
        device=device, checkpoint="synthetic-qwen38-mxfp4", workload_schema="qwen38-shared-expert",
        numerical_policy="bf16", autotune_effort="default", compile_workers=4,
    ) as session:
        session.cache_dir = tmp_path / "b12x_cache"
        arena = ScratchArena(device, overlap=True)
        session.register_scratch(arena)
        weights = _weights(device, packed)
        source = torch.zeros((4, HIDDEN), dtype=torch.bfloat16, device=device)
        live = torch.tensor([source.shape[0]], dtype=torch.int32, device=device)
        layers = [
            PreparedQwenMoe(
                source, weights, session=session, name=f"moe{i}", workspace=arena,
                projection_workspace=arena, num_valid_tokens=live,
            ).functional(session=session)
            for i in range(2)
        ]
        assert not has_shared_expert_schedule_targets(session)
        session.tune(show_progress=False)
        assert has_shared_expert_schedule_targets(session)
        layer = layers[0]
        assert layer._packed_router_gate is packed
        assert (layer.shared.gate_projection is None) is packed
        for schedule in BASE_SHARED_EXPERT_SCHEDULES:
            _check_replay(session, layer, source, live, partial(layer._run_schedule, schedule=schedule))

        [result] = tune_shared_expert_schedules(session, cache_root=tmp_path / "forward_cache")
        assert result["targets"] == 2
        assert result["geometry"]["routed_signature"]["packed_router_gate"] is packed
        assert result["rejected_candidates"] == 0
        winner = result["implementation"]
        assert winner in BASE_SHARED_EXPERT_SCHEDULES
        assert not has_shared_expert_schedule_targets(session)
        for bound in layers:
            assert bound.shared_expert_schedule == winner
            assert bound._schedule_handle is None
            if winner == SHARED_EXPERT_SCHEDULE_SERIAL:
                assert bound.concurrent_shared is bound._overlap_owner is None
            else:
                assert bound.concurrent_shared is bound._overlap_owner
                assert bound.concurrent_shared.launch_order == schedule_launch_order(winner)
        arena.release_preparation()
        _check_replay(session, layer, source, live, layer, compile_bound=True)
        # Exercise serial retirement even when both layers selected overlap.
        layers[1].apply_shared_expert_schedule(SHARED_EXPERT_SCHEDULE_SERIAL)
        assert layers[1].concurrent_shared is layers[1]._overlap_owner is None
        _check_replay(session, layers[1], source, live, layers[1])
