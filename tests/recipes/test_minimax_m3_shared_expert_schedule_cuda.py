# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-free MiniMax M3 shared-expert tuning and compiled replay on SM120."""

import os

import pytest
import torch
from b12x.moe import fused_moe
from b12x.quantization import swizzle_block_scale

from hyperflare_recipes.components.collectives import WeightedGroupSource
from hyperflare_recipes.components.expert_overlap import (
    BASE_SHARED_EXPERT_SCHEDULES,
    has_shared_expert_schedule_targets,
    tune_shared_expert_schedules,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import MLPWeights, prepare_experts_weights
from hyperflare_recipes.recipes.minimax_m3.config import ModelConfig
from hyperflare_recipes.recipes.minimax_m3.decoder import PreparedFeedForward, Scratch
from hyperflare_recipes.recipes.minimax_m3.weights import LayerWeights
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from .test_minimax_m3 import configuration

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)

_ROWS = 4
_LAYOUTS = ((True, False), (False, False), (False, True))


def _weights(config, shard, device):
    c = config.text
    count, hidden = c["num_local_experts"], config.hidden
    inter = c["intermediate_size"] // shard.world_size
    shared = c["shared_intermediate_size"] // shard.world_size
    generator = torch.Generator(device=device).manual_seed(137)

    def packed(rows, columns):
        values = torch.randint(256, (count, rows, columns // 2), generator=generator,
                               dtype=torch.uint8, device=device)
        scales = torch.rand((count, rows, columns // 16), generator=generator, device=device)
        return values, swizzle_block_scale((scales * 0.1 + 0.02).to(torch.float8_e4m3fn))

    w13, s13 = packed(2 * inter, hidden)
    w2, s2 = packed(hidden, inter)
    plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w31"),
        activation=fused_moe.ActivationSpec(
            mode="a4", nonlinearity="swigluoai_uninterleave", io_dtype=torch.bfloat16,
            outer_scale="token", swiglu_alpha=c["swiglu_alpha"], swiglu_beta=1.0,
            swiglu_limit=c["swiglu_limit"],
        ),
        geometry=fused_moe.MoEGeometry(num_experts=count, hidden_size=hidden, intermediate_size=inter),
    )
    experts = prepare_experts_weights(plan=plan, weights=fused_moe.PackedWeights(
        w13=w13, w2=w2, w13_block_scales=s13, w2_block_scales=s2,
        w13_global_scales=torch.linspace(0.15, 0.3, count, device=device),
        w2_global_scales=torch.linspace(0.1, 0.2, count, device=device),
    ))

    def matrix(rows, columns, dtype):
        return torch.randn((rows, columns), generator=generator, dtype=dtype, device=device) * 0.04

    return LayerWeights(
        qkv_index=None, output=None, q_norm=None, k_norm=None, index_q_norm=None, index_k_norm=None,
        input_norm=None, post_attention_norm=None,
        mlp=MLPWeights(matrix(2 * shared, hidden, torch.bfloat16), matrix(hidden, shared, torch.bfloat16)),
        router=matrix(count, hidden, torch.float32), correction=torch.linspace(-0.01, 0.01, count, device=device),
        experts=experts,
    )


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120")
    tmp_path = tmp_path_factory.mktemp("minimax-schedules")
    raw = configuration()
    raw["text_config"].update(num_local_experts=16, num_experts_per_tok=4,
                              intermediate_size=1024, shared_intermediate_size=1024)
    config, shard = ModelConfig.from_dict(raw), TensorParallelShard(0, 4)
    weights = _weights(config, shard, device)
    scratch = Scratch.allocate(config, shard, _ROWS, _ROWS, device)
    metadata = Metadata.allocate(_ROWS, _ROWS, 1, device)
    metadata.live_counts.fill_(_ROWS)
    arena = ScratchArena(device, overlap=True)
    layers = {}
    with RecordedPreparationSession(device=device, checkpoint="minimax-m3-synthetic-nvfp4",
            workload_schema="minimax-m3", numerical_policy="default", autotune_effort="default",
            compile_workers=4) as session:
        session.cache_dir = tmp_path / "b12x"
        session.register_scratch(arena)
        with torch.no_grad():
            for combine, grouped in _LAYOUTS:
                if grouped and not fused_moe.supports_route_output(weights.experts):
                    continue
                # Serial binding releases the owner. Keep a separate control for forced overlap.
                layers[combine, grouped] = tuple(
                    PreparedFeedForward(weights, config, scratch.normalized, scratch, metadata,
                        session=session, name=f"ffn.{combine}.{grouped}.{index}", workspace=arena,
                        overlap=True, route_output=scratch.expert_routes if grouped else None,
                        combine_output=combine, tune_overlap=index < 2)
                    for index in range(3)
                )
            session.tune(show_progress=False)
            for group in layers.values():
                for layer in group:
                    layer.scratch = layer.output_source = None
            report = tune_shared_expert_schedules(session, cache_root=tmp_path)
            arena.release_preparation()
        yield session, layers, report, torch.empty_like(scratch.normalized)


def _branches(result):
    if isinstance(result, torch.Tensor):
        return (result,)
    routed, shared = result
    if isinstance(routed, WeightedGroupSource):
        return routed.values, routed.weights, routed.ids, shared
    return routed, shared


def _check_live(actual, expected, live):
    for value, reference in zip(actual, expected, strict=True):
        assert torch.isfinite(value[:live]).all()
        if value.is_floating_point():
            torch.testing.assert_close(value[:live], reference[:live], rtol=1e-2, atol=1e-3)
        else:
            torch.testing.assert_close(value[:live], reference[:live], rtol=0, atol=0)
    if len(actual) == 4:
        _, weights, ids, _ = actual
        assert (ids[live:] == -1).all() and (weights[live:] == 0).all()
    elif len(actual) == 2:
        assert (actual[0][live:] == 0).all()


def _check_graph(session, layer, source, metadata, combine, cases):
    outputs = tuple(torch.empty_like(t) for t in cases[0][2])

    def forward():
        result = layer(source, metadata=metadata, combine_output=combine)
        for destination, value in zip(outputs, _branches(result), strict=True):
            destination.copy_(value)

    compiled = compile_forward(forward)
    compiled()
    torch.cuda.synchronize(source.device)
    graph = torch.cuda.CUDAGraph()
    try:
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        for live, inputs, expected in cases:
            source.copy_(inputs)
            metadata.live_counts.fill_(live)
            for destination in outputs:
                destination.fill_(float("nan") if destination.is_floating_point() else -2)
            allocated = torch.cuda.memory_stats(source.device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(source.device)
            assert torch.cuda.memory_stats(source.device)["allocation.all.allocated"] == allocated
            _check_live(outputs, expected, live)
    finally:
        graph.reset()


@pytest.mark.parametrize("combine, grouped", _LAYOUTS, ids=("combined", "separate", "grouped"))
@torch.no_grad()
def test_minimax_schedule_parity_tuning_and_compiled_replay(catalog, combine, grouped):
    session, layers, report, source = catalog
    if (combine, grouped) not in layers:
        pytest.skip("NVFP4 experts do not support grouped route output")
    first, second, control = layers[combine, grouped]
    assert not has_shared_expert_schedule_targets(session)
    assert len(report) == len(layers)
    record, = (item for item in report
               if item["geometry"]["routed_signature"]["combine_output"] is combine
               and item["geometry"]["routed_signature"]["grouped_output"] is grouped)
    assert record["targets"] == 2
    winner = record["implementation"]
    assert winner in BASE_SHARED_EXPERT_SCHEDULES
    for layer in (first, second):
        assert layer.shared_expert_schedule == winner
        assert layer.concurrent is layer._overlap_owner
        assert (layer.concurrent is None) == (winner == "serial")

    metadata = Metadata.allocate(_ROWS, _ROWS, 1, source.device)
    live_count = metadata.live_counts[:1]
    generator = torch.Generator(device=source.device).manual_seed(261)
    cases = []
    for live in (_ROWS, _ROWS - 1, 1):
        source.normal_(std=0.2, generator=generator)
        metadata.live_counts.fill_(_ROWS)
        expected = tuple(
            t.clone()
            for t in _branches(control._run_schedule(source, schedule="serial", num_valid_tokens=live_count,
                                                     combine_output=combine))
        )
        assert len(expected) == (1 if combine else 4 if grouped else 2)
        assert expected[0][:live].abs().max() > 0.05
        assert expected[-1][:live].abs().max() > 0.05
        source[live:].fill_(float("nan"))
        metadata.live_counts.fill_(live)
        for schedule in BASE_SHARED_EXPERT_SCHEDULES:
            actual = control._run_schedule(source, schedule=schedule, num_valid_tokens=live_count,
                                            combine_output=combine)
            _check_live(_branches(actual), expected, live)
        cases.append((live, source.clone(), expected))

    _check_graph(session, first, source, metadata, combine, cases)
    for schedule in ("overlap_immediate", "overlap_deferred", "serial"):
        control.apply_shared_expert_schedule(schedule)
        _check_graph(session, control, source, metadata, combine, cases)
    assert control.concurrent is control._overlap_owner is None
