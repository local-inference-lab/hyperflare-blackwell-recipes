# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-free DeepSeek V4.1 MoE schedule selection and replay on one SM120 GPU."""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components import expert_overlap as overlap
from hyperflare_recipes.components.mlp import MLPWeights
from hyperflare_recipes.recipes.deepseek41 import decoder
from tests.recipes.test_deepseek41_expert_overlap import _isolate_moe

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0) != (12, 0),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and one SM120 GPU",
)


@pytest.mark.parametrize("split_down", [True, False], ids=["decode-split", "prefill"])
@torch.no_grad()
def test_deepseek41_schedule_parity_selection_and_replay(monkeypatch, tmp_path, split_down):
    from tests.recipes.test_deepseek41_valid_token_routing_cuda import (
        HIDDEN,
        INTERMEDIATE,
        _make_mxfp4_experts,
    )

    _isolate_moe(monkeypatch)
    device = torch.device("cuda:0")
    mode = "decode" if split_down else "prefill"
    rows, num_experts = 8, 32
    gen = torch.Generator(device="cpu").manual_seed(4107)

    def weight(out_features, in_features, dtype=torch.bfloat16):
        return (torch.randn(out_features, in_features, generator=gen) * 0.02).to(device=device, dtype=dtype)

    experts, _ = _make_mxfp4_experts(num_experts, device)
    correction = torch.linspace(-1, 1, num_experts, device=device)
    weights = SimpleNamespace(
        engram=None, attention=None,
        experts=SimpleNamespace(
            router=weight(num_experts, HIDDEN, torch.float32), correction=correction,
            vision_correction=-correction if mode == "prefill" else None, experts=experts,
            shared=MLPWeights(weight(2 * INTERMEDIATE, HIDDEN), weight(HIDDEN, INTERMEDIATE)),
        ),
    )
    text = {
        "rms_norm_eps": 1e-6, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20, "scoring_func": "sqrtsoftplus",
        "norm_topk_prob": True, "routed_scaling_factor": 2.5, "swiglu_limit": 10.,
    }
    metadata = SimpleNamespace(
        token_ids=torch.zeros(rows, dtype=torch.int64, device=device),
        live_counts=torch.tensor([rows, 1], dtype=torch.int32, device=device),
    )
    metadata.token_ids[::2] = 129280
    policy = decoder._default_policy(None, world_size=4, tokens=rows)
    policy = replace(policy, decode=replace(policy.decode, roce_l2_prefetch=split_down),
                     prefill=replace(policy.prefill, prefill_shared_overlap=True))
    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device, checkpoint=f"deepseek41-shared-expert-{mode}", workload_schema="unit",
        numerical_policy="default", autotune_effort="default", compile_workers=4,
    ) as session:
        session.cache_dir = tmp_path / "kernels"
        session.register_scratch(arena)
        scratch = decoder.Scratch.allocate(rows, 1, 4, device, experts=num_experts, top_k=6)
        layer = decoder.PreparedLayer(
            3, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
            shard=SimpleNamespace(world_size=4), mode=mode, runtime=None, coordinator=None,
            session=session, name="layer3", workspace=arena, carry=False, defer_post=True, policy=policy,
        )
        assert overlap.has_shared_expert_schedule_targets(session)
        session.tune(show_progress=False)
        assert layer.scratch is None and layer.shared is not None
        del scratch
        serial_shared = layer.shared
        candidates = overlap.ALL_SHARED_EXPERT_SCHEDULES if split_down else overlap.BASE_SHARED_EXPERT_SCHEDULES

        def reference(source):
            mask = metadata.token_ids >= 129280 if mode == "prefill" else None
            logits = layer.router_projection(source)
            route = layer.router(logits, image_mask=mask, num_valid_tokens=metadata.live_counts[:1])
            routed = layer.experts(source, route.ids, route.weights, router_logits=logits,
                                   selected_logits=route.selected_logits, image_mask=mask)
            return routed + serial_shared(source)

        def statistics(source):
            return overlap.measure_reference_repeatability(
                [reference(source) for _ in range(3)], reference_schedule="serial", rtol=0.02, atol=0.02,
            )

        trial = layer._build_schedule_trial()
        trial.holdout_producers[0]()
        source = trial.build_candidate_forward("serial").source_buf
        metadata.live_counts[0] = rows - 1
        stats = statistics(source)
        for schedule in candidates:
            forward = trial.build_candidate_forward(schedule)
            assert isinstance(forward.moe, decoder._DeepSeekMoEScheduleRunner)
            forward.live_counts.copy_(metadata.live_counts[:1])
            if mode == "prefill":
                assert torch.equal(forward.run_kwargs["image_mask"], metadata.token_ids >= 129280)
            trial.output_tensor.fill_(float("nan"))
            forward()
            overlap.validate_schedule_output_close(trial.output_tensor, stats, rtol=0.02, atol=0.02)
        del forward, trial, stats

        report = overlap.tune_shared_expert_schedules(session, cache_root=tmp_path / "forwards")
        assert len(report) == 1 and report[0]["targets"] == 1
        assert report[0]["geometry"]["split_down"] is split_down
        assert report[0]["benchmarked_candidates"] == len(candidates)
        winner = report[0]["implementation"]
        assert winner in candidates and layer.shared_expert_schedule == winner
        assert layer._schedule_handle is None
        assert layer._split_shared_after_route == (winner == "split_down_post_route")
        assert getattr(layer.concurrent_shared, "launch_order", None) == overlap.schedule_launch_order(winner)
        assert (layer.shared is serial_shared) == (winner == "serial")
        if winner == "serial":
            assert layer._overlap_owner is None
        assert not overlap.has_shared_expert_schedule_targets(session)
        arena.release_preparation()

        pre_mix = torch.zeros((rows, 4), device=device)
        out = torch.empty_like(source)

        def run_layer():
            incoming, *_ = layer((source,), pre_mix, metadata, None, (None, None, None))
            out.copy_(incoming[0])

        for _ in range(3):
            run_layer()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            run_layer()
        try:
            for valid in (rows, 3, 0, rows - 1):
                metadata.live_counts[0] = valid
                source.mul_(-1)
                stats = statistics(source)
                out.fill_(float("nan"))
                allocated = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                overlap.validate_schedule_output_close(out, stats, rtol=0.02, atol=0.02)
        finally:
            graph.reset()
