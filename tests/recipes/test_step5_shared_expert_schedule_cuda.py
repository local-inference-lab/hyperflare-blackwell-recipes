# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-free SM120 coverage of Step-5 NVFP4 routing and shared-expert overlap."""

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.moe import fused_moe
from b12x.quantization import swizzle_block_scale
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.expert_overlap import (
    BASE_SHARED_EXPERT_SCHEDULES,
    has_shared_expert_schedule_targets,
    schedule_launch_order,
    tune_shared_expert_schedules,
)
from hyperflare_recipes.components.mlp import MLPScratch
from hyperflare_recipes.components.moe import RouterScratch
from hyperflare_recipes.components.weights import MLPWeights, prepare_experts_weights
from hyperflare_recipes.recipes.step5.decoder import PreparedFeedForward

pytestmark = pytest.mark.skipif(
    os.getenv("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA device",
)

_HIDDEN, _INTERMEDIATE, _EXPERTS, _TOP_K = 512, 256, 16, 2
_LIMIT = 7.0


def _weights(device, generator):
    def packed(rows, columns):
        return torch.randint(256, (_EXPERTS, rows, columns // 2), generator=generator, device=device, dtype=torch.uint8)

    def scales(rows, columns):
        blocks = torch.ones((_EXPERTS, rows, columns // 16), dtype=torch.float8_e4m3fn, device=device)
        return swizzle_block_scale(blocks)

    def vector(value):
        return torch.full((_EXPERTS,), value, dtype=torch.float32, device=device)

    def bf16(rows, columns):
        return torch.randn((rows, columns), generator=generator, device=device, dtype=torch.bfloat16) * 0.05

    plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16,
            swiglu_limit=_LIMIT, swiglu_clamp_after_silu=True),
        geometry=fused_moe.MoEGeometry(num_experts=_EXPERTS, hidden_size=_HIDDEN, intermediate_size=_INTERMEDIATE),
    )
    weights = fused_moe.PackedWeights(
        w13=packed(2 * _INTERMEDIATE, _HIDDEN), w2=packed(_HIDDEN, _INTERMEDIATE),
        w13_block_scales=scales(2 * _INTERMEDIATE, _HIDDEN), w2_block_scales=scales(_HIDDEN, _INTERMEDIATE),
        w13_global_scales=vector(0.02), w2_global_scales=vector(0.02),
        input_scale=vector(1.0), intermediate_scale=vector(1.0), immutable_input_scales=True,
    )
    return SimpleNamespace(
        experts=prepare_experts_weights(plan=plan, weights=weights),
        router=bf16(_EXPERTS, _HIDDEN), correction=vector(0.0),
        mlp=MLPWeights(bf16(2 * _INTERMEDIATE, _HIDDEN), bf16(_HIDDEN, _INTERMEDIATE)),
    )


def _scratch(rows, device):
    normalized = torch.zeros((rows, _HIDDEN), dtype=torch.bfloat16, device=device)
    return SimpleNamespace(
        normalized=normalized, experts=torch.zeros_like(normalized), partial=torch.zeros_like(normalized, dtype=torch.float32),
        shared=MLPScratch.allocate(rows, _HIDDEN, _INTERMEDIATE, device),
        router_logits=torch.zeros((rows, _EXPERTS), dtype=torch.float32, device=device),
        router=RouterScratch.allocate(rows, device, experts=_EXPERTS, top_k=_TOP_K),
    )


def _serial_reference(layer, source, count):
    routed, shared = layer._run_schedule(source, schedule="serial", num_valid_tokens=count)
    return routed.clone(), shared.clone()


def _check_branches(layer, source):
    rows = source.shape[0]
    for live in dict.fromkeys((rows, rows - 1, 1)):
        count = torch.tensor([live], device=source.device, dtype=torch.int32)
        padded = source.clone()
        padded[live:].fill_(float("nan"))
        ref_routed, ref_shared = _serial_reference(layer, padded, count)
        for schedule in BASE_SHARED_EXPERT_SCHEDULES:
            routed, shared = layer._run_schedule(padded, schedule=schedule, num_valid_tokens=count)
            assert routed.dtype == shared.dtype == torch.bfloat16
            for branch in (routed, shared):
                assert torch.isfinite(branch[:live]).all()
                assert (branch[:live].abs().amax(dim=1) > 0.05).all()
            assert (routed[live:] == 0).all()
            torch.testing.assert_close(routed[:live], ref_routed[:live], rtol=0.02, atol=0.02)
            torch.testing.assert_close(shared[:live], ref_shared[:live], rtol=0, atol=0)


def _check_graph(session, layer, source, bound, cases):
    device = source.device
    output = torch.empty((source.shape[0], _HIDDEN), dtype=torch.float32, device=device)

    def forward():
        output.copy_(layer(source, num_valid_tokens=bound))

    source.copy_(cases[0][0])
    bound.copy_(cases[0][1])
    compiled = compile_forward(forward)
    compiled()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    try:
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        for values, count, expected in cases:
            source.copy_(values)
            bound.copy_(count)
            output.fill_(float("nan"))
            torch.cuda.synchronize(device)
            allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
            assert output.dtype == torch.float32
            torch.testing.assert_close(output, expected, rtol=0.02, atol=0.02)
    finally:
        graph.reset()


@pytest.mark.parametrize("rows,prefill", [(2, False), (16, True)])
@torch.no_grad()
def test_step5_schedule_parity_tuning_and_compiled_replay(rows, prefill, tmp_path):
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120")
    generator = torch.Generator(device=device).manual_seed(5117 + rows)
    weights = _weights(device, generator)
    config = SimpleNamespace(text=dict(moe_num_experts=_EXPERTS, moe_top_k=_TOP_K,
        moe_router_scaling_factor=1.0, swiglu_limits_shared=[_LIMIT]))
    arena = ScratchArena(device, overlap=True)
    scratch = _scratch(rows, device)
    bound = torch.tensor([rows], device=device, dtype=torch.int32)
    source = torch.empty_like(scratch.normalized)
    with RecordedPreparationSession(device=device, checkpoint="step5-nvfp4-synthetic", workload_schema="step5",
            numerical_policy="default", autotune_effort="default", compile_workers=4) as session:
        session.cache_dir = tmp_path / "b12x"
        session.register_scratch(arena)

        def prepare(name, tune_overlap):
            return PreparedFeedForward(0, weights, config, scratch, runtime=None, coordinator=None, session=session,
                name=name, workspace=arena, overlap=True, reduce_output=False, num_valid_tokens=bound,
                prefill=prefill, tune_overlap=tune_overlap)

        first, second = prepare("layer0", True), prepare("layer1", True)
        # A serial winner releases both tuned owners. Forced orders use a separate binding.
        forced = prepare("forced", False)
        session.tune(show_progress=False)
        assert has_shared_expert_schedule_targets(session)
        assert first.experts.binding is None
        initial_schedule = first.shared_expert_schedule
        assert initial_schedule in ("overlap_immediate", "overlap_deferred")
        _check_branches(first, source.normal_(std=0.5, generator=generator))
        report, = tune_shared_expert_schedules(session, cache_root=tmp_path)
        assert report["targets"] == 2
        assert report["geometry"]["routed_signature"]["prefill"] is prefill
        defer = bool(report["geometry"]["routed_signature"]["default_defer"])
        if rows > 2:
            assert not defer
        assert initial_schedule == ("overlap_deferred" if defer else "overlap_immediate")
        assert not has_shared_expert_schedule_targets(session)
        arena.release_preparation()
        winner = report["implementation"]
        assert winner in BASE_SHARED_EXPERT_SCHEDULES
        for layer in (first, second):
            assert layer.shared_expert_schedule == winner and layer._schedule_handle is None
            if winner == "serial":
                assert layer.concurrent is layer.concurrent_shared is layer._overlap_owner is None
            else:
                assert layer.concurrent is layer._overlap_owner
                assert layer.concurrent.launch_order == schedule_launch_order(winner)

        cases = []
        for live in (rows, 1):
            values = torch.empty_like(source).normal_(std=0.5, generator=generator)
            count = torch.tensor([live], device=device, dtype=torch.int32)
            routed, shared = _serial_reference(first, values, count)
            cases.append((values, count, routed.float() + shared.float()))
        _check_graph(session, first, source, bound, cases)
        for schedule in ("overlap_immediate", "overlap_deferred", "serial"):
            forced.apply_shared_expert_schedule(schedule)
            _check_graph(session, forced, source, bound, cases)
        assert forced.concurrent is forced._overlap_owner is None
