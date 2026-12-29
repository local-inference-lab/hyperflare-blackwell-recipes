# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-free SM120/SM121 parity and compiled replay for Ergo MXFP4 shared-expert schedules."""

import os
from types import SimpleNamespace

import pytest
import torch

from b12x.moe import fused_moe as b12x_moe

from hyperflare_recipes.components.expert_overlap import (
    BASE_SHARED_EXPERT_SCHEDULES,
    has_shared_expert_schedule_targets,
    schedule_launch_order,
    tune_shared_expert_schedules,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import prepare_experts_weights
from hyperflare_recipes.recipes.ergo.moe import PreparedMoE
from hyperflare_recipes.recipes.ergo.weights import MoEFeedForwardWeights
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA",
)


def _make_mxfp4_experts(*, num_experts: int, hidden: int, inter: int, device: torch.device):
    gen = torch.Generator(device="cpu").manual_seed(123)
    w13 = torch.randint(0, 256, (num_experts, inter, hidden // 2), generator=gen, dtype=torch.uint8).to(device)
    w2 = torch.randint(0, 256, (num_experts, hidden, inter // 2), generator=gen, dtype=torch.uint8).to(device)
    s1 = torch.full((num_experts, inter, hidden // 32), 123, dtype=torch.uint8, device=device)
    s2 = torch.full((num_experts, hidden, inter // 32), 123, dtype=torch.uint8, device=device)
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    plan = b12x_moe.plan_weights(
        source=b12x_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=b12x_moe.ActivationSpec(mode="a8", nonlinearity="relu2", io_dtype=torch.bfloat16),
        geometry=b12x_moe.MoEGeometry(num_experts=num_experts, hidden_size=hidden, intermediate_size=inter),
    )
    packed = b12x_moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=s1,
        w2_block_scales=s2,
        w13_global_scales=ones,
        w2_global_scales=ones,
    )
    return prepare_experts_weights(plan=plan, weights=packed)


def _weights(config, device, generator):
    def projection(out_features, in_features):
        return torch.randn(
            (out_features, in_features), generator=generator, device=device, dtype=torch.bfloat16
        ) / 16

    hidden, shared, count = config.hidden, config.shared_intermediate_size, config.num_experts
    return MoEFeedForwardWeights(
        router=projection(count, hidden),
        router_bias=torch.zeros(count, device=device, dtype=torch.float32),
        experts=_make_mxfp4_experts(
            num_experts=count, hidden=hidden, inter=config.moe_intermediate_size, device=device,
        ),
        expert_output_norm=torch.ones(count, hidden, device=device, dtype=torch.float32),
        shared_up=projection(shared, hidden),
        shared_down=projection(hidden, shared),
        shared_output_norm=torch.ones(hidden, device=device, dtype=torch.float32),
    )


def _check_raw_live(pair, live):
    partial_routes, shared_partial = pair
    assert partial_routes.ndim == 3 and shared_partial.ndim == 2
    assert torch.isfinite(partial_routes[:live]).all()
    assert torch.isfinite(shared_partial[:live]).all()
    assert (partial_routes[:live].abs().amax(dim=(1, 2)) > 0.05).all()
    assert (shared_partial[:live].abs().amax(dim=1) > 0.05).all()


def _check_finalized_live(pair, live):
    routed, shared = pair
    for branch in (routed, shared):
        assert torch.isfinite(branch[:live]).all()
        assert (branch[:live].abs().amax(dim=1) > 0.05).all()
    assert (routed[live:] == 0).all()


def _serial_finalized(layer, source, live_counts):
    routes, partial_routes, shared_partial = layer._run_local(
        source, overlap=None, launch_order=None, live=live_counts
    )
    reduced_routes = layer.route_reduce(
        partial_routes.view(layer.tokens, layer.top_k * layer.hidden)
    ).view_as(partial_routes)
    routed = layer.finalize.run(reduced_routes, routes.weights, routes.ids, live_counts)
    shared = layer.shared_reduce(shared_partial)
    return routed, shared


def _check_trials(layer, source, live_counts, cases):
    for live, values in cases:
        source.copy_(values)
        source[live:].fill_(float("nan"))
        live_counts.fill_(live)
        reference = layer._run_schedule(source, schedule="serial", num_valid_tokens=live_counts)
        _check_raw_live(reference, live)
        for schedule in BASE_SHARED_EXPERT_SCHEDULES:
            pair = layer._run_schedule(source, schedule=schedule, num_valid_tokens=live_counts)
            _check_raw_live(pair, live)
            for actual, expected in zip(pair, reference, strict=True):
                torch.testing.assert_close(actual[:live], expected[:live], rtol=0, atol=0)


def _check_replay(session, layer, source, metadata, cases):
    routed_out, shared_out = torch.empty_like(source), torch.empty_like(source)

    def forward():
        routed, shared = layer(source, metadata)
        routed_out.copy_(routed)
        shared_out.copy_(shared)

    compiled = compile_forward(forward)
    compiled()
    torch.cuda.synchronize(source.device)
    graph = torch.cuda.CUDAGraph()
    with session.capture(), torch.cuda.graph(graph):
        compiled()
    try:
        for live, values in cases:
            # Finite padding makes every shared row comparable, including the inactive suffix.
            source.copy_(values)
            metadata.live_counts.fill_(live)
            reference = _serial_finalized(layer, source, metadata.live_counts)
            _check_finalized_live(reference, live)
            routed_out.fill_(float("nan"))
            shared_out.fill_(float("nan"))
            torch.cuda.synchronize(source.device)
            before = torch.cuda.memory_stats(source.device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(source.device)
            assert torch.cuda.memory_stats(source.device)["allocation.all.allocated"] == before
            torch.testing.assert_close(routed_out, reference[0], rtol=0, atol=0)
            torch.testing.assert_close(shared_out, reference[1], rtol=0, atol=0)
    finally:
        graph.reset()


@pytest.mark.parametrize("prefill,rows", [(False, 4), (True, 16)], ids=["decode", "prefill"])
@torch.no_grad()
def test_ergo_schedule_tuning_and_compiled_replay(tmp_path, prefill, rows):
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) not in {(12, 0), (12, 1)}:
        pytest.skip("requires SM120 or SM121")
    config = SimpleNamespace(
        hidden=512, shared_intermediate_size=512, moe_intermediate_size=512,
        num_experts=16, top_k=4, routed_scaling_factor=1.0, eps=1e-6,
    )
    generator = torch.Generator(device=device).manual_seed(42)
    weights = _weights(config, device, generator)
    source = torch.empty((rows, config.hidden), dtype=torch.bfloat16, device=device)
    live_counts = torch.tensor([rows], dtype=torch.int32, device=device)
    metadata = SimpleNamespace(live_counts=live_counts)
    cases = [(live, torch.empty_like(source).normal_(std=0.3, generator=generator)) for live in (rows, rows - 1, 1)]
    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device, checkpoint="ergo-mxfp4-synthetic", workload_schema="unit", numerical_policy="default",
        autotune_effort="default", compile_workers=4,
    ) as session:
        session.cache_dir = tmp_path / "b12x"
        session.register_scratch(arena)
        examples = {}

        def prepare(name, *, tune_overlap=True):
            return PreparedMoE(
                weights, config, TensorParallelShard(0, 1), source, metadata,
                runtime=None, route_runtime=None, coordinator=None, session=session, name=name,
                workspace=arena, examples=examples, prefill=prefill, tune_overlap=tune_overlap,
            )

        first, second = prepare("first"), prepare("second")
        # A serial winner releases its owner, so forced schedules need an independent binding.
        forced = prepare("forced", tune_overlap=False)
        session.tune(show_progress=False)
        _check_trials(first, source, live_counts, cases)
        record, = tune_shared_expert_schedules(session, cache_root=tmp_path)
        assert record["targets"] == 2
        assert record["geometry"]["routed_signature"]["prefill"] is prefill
        assert not has_shared_expert_schedule_targets(session)
        winner = record["implementation"]
        assert winner in BASE_SHARED_EXPERT_SCHEDULES
        for layer in (first, second):
            assert layer.shared_expert_schedule == winner
            assert layer.concurrent_shared is layer._overlap_owner
            if winner == "serial":
                assert layer.concurrent_shared is None
            else:
                assert layer.concurrent_shared.launch_order == schedule_launch_order(winner)
        torch.cuda.synchronize(device)
        arena.release_preparation()
        examples.clear()
        source.copy_(cases[0][1])
        live_counts.fill_(rows)
        _check_replay(session, first, source, metadata, cases)
        for schedule in ("overlap_immediate", "overlap_deferred", "serial"):
            forced.apply_shared_expert_schedule(schedule)
            assert forced.shared_expert_schedule == schedule
            _check_replay(session, forced, source, metadata, cases)
