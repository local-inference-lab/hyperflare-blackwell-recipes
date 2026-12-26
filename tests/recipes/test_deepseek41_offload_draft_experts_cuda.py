# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the two packed DSpark owners after the loading pool retires."""

import os
from pathlib import Path

import pytest
import torch
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.core_storage import CoreStorage

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy
from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not os.environ.get("FLARE_DS41_SNAPSHOT"),
    reason="requires an assigned SM120 and FLARE_DS41_SNAPSHOT",
)


@pytest.mark.parametrize("compression", [None, "csf"])
def test_mapped_draft_experts_values_scales_and_replay(compression):
    # The native allocator can be initialized only once per process.
    torch.multiprocessing.spawn(_check_draft_experts, args=(compression, True), nprocs=1)


def _check_draft_experts(rank, compression, replay=False):
    from b12x.moe import fused_moe

    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    torch.cuda.set_device(rank)
    assert torch.cuda.get_device_capability(0) == (12, 0)
    manifest = inspect_indexed_checkpoint(Path(os.environ["FLARE_DS41_SNAPSHOT"]))
    storage = CoreStorage(device=0)

    def load(layer, count):
        prefix = f"mtp.{layer}.ffn.experts."
        policy = DeepSeek41TP3Policy.resolve(
            world_size=1, trellismx=True, tiered_offload=True, draft_expert_host_layers=count,
        )
        with storage.transient(), DeepSeekWeightLoader(
            manifest, "cuda:0", shard=TensorParallelShard(0, 1), dspark=True,
            prefixes=(prefix,), expert_scale_compression=compression,
            host_allocator=storage.host_allocate, policy=policy,
        ) as loader:
            return loader.load_experts(
                [f"{prefix}{i}" for i in range(128)], (0, 2304), layer=layer, draft=True,
            )

    try:
        with storage:
            start = len(storage.host_regions)
            load(0, 2)
            reference = load(1, 0)
            assert len(storage.host_regions) == start
            mapped = load(1, 2)
            regions = storage.host_regions[start:]
            assert {r.address for r in regions} == {mapped.w1_fp4.data_ptr(), mapped.w2_fp4.data_ptr()}
            assert sum(r.extent for r in regions) == 2160 << 20
            if compression:
                assert fused_moe.expand_scales(reference)
                assert fused_moe.expand_scales(mapped)
            for field in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale"):
                actual = getattr(mapped, field).view(torch.uint8)
                expected = getattr(reference, field).view(torch.uint8)
                assert torch.equal(actual, expected), field
            if replay:
                for rows in (7, 112):
                    _check_replay(mapped, reference, rows)
        if replay:
            # Outside the active CoreStorage context, mapped weights must still carry the tuning discriminator.
            _check_invocation_discriminator(mapped, reference, rows=7)
    finally:
        storage.close()
        for region in storage.host_regions:
            region.close()


def _assert_bf16_parity(actual, expected):
    # Independent tuning and split-K atomic accumulation can vary in BF16 reduction order.
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    a, b = actual.double().flatten(), expected.double().flatten()
    a_norm, b_norm = a.norm().item(), b.norm().item()
    assert a_norm > 0 and b_norm > 0
    diff = a - b
    cosine = a.dot(b).item() / (a_norm * b_norm)
    rel_l2 = diff.norm().item() / b_norm
    norm_ratio = a_norm / b_norm
    max_abs_err = diff.abs().max().item()
    print(f"rows={actual.shape[0]} {cosine=} {rel_l2=} {norm_ratio=} {max_abs_err=}")
    assert cosine >= 0.9995
    assert rel_l2 <= 0.015
    assert 0.99 <= norm_ratio <= 1.01


def _check_invocation_discriminator(mapped, reference, rows):
    from ignition.preparation.persistent import active_core_storage
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.moe import PreparedRoutedExperts

    assert active_core_storage() is None
    device = mapped.w1_fp4.device
    source = torch.empty((rows, 5120), device=device, dtype=torch.bfloat16)
    ids = torch.zeros((rows, 3), device=device, dtype=torch.int32)
    scores = torch.ones((rows, 3), device=device) / 3.0
    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device, checkpoint="ds41-draft-placement", workload_schema="w4a8",
        numerical_policy="checkpoint", compile_workers=1,
    ) as session:
        session.register_scratch(arena)
        mapped_op = PreparedRoutedExperts(
            source, mapped, ids, scores, torch.empty_like(source),
            session=session, name="mapped-outside", workspace=arena,
        )
        resident_op = PreparedRoutedExperts(
            source, reference, ids, scores, torch.empty_like(source),
            session=session, name="resident-outside", workspace=arena,
        )
        assert mapped_op.plan.invocation.get("host_mapped_weights") is True
        assert "host_mapped_weights" not in resident_op.plan.invocation
        arena.release_preparation()


def _check_replay(mapped, reference, rows):
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.moe import PreparedRoutedExperts

    device = mapped.w1_fp4.device
    generator = torch.Generator(device=device).manual_seed(1214)
    source = torch.randn((rows, 5120), device=device, dtype=torch.bfloat16, generator=generator)
    ids = torch.arange(rows * 3, device=device, dtype=torch.int32).view(rows, 3) % 128
    scores = torch.rand((rows, 3), device=device, generator=generator).softmax(-1)
    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device, checkpoint="ds41-draft-placement", workload_schema="w4a8",
        numerical_policy="checkpoint", compile_workers=1,
    ) as session:
        session.register_scratch(arena)
        prepared_ops = [
            PreparedRoutedExperts(
                source, weights, ids, scores, torch.empty_like(source),
                session=session, name=name, workspace=arena,
            )
            for name, weights in (("mapped", mapped), ("resident", reference))
        ]
        assert prepared_ops[0].plan.invocation.get("host_mapped_weights") is True
        assert "host_mapped_weights" not in prepared_ops[1].plan.invocation
        ops = [op.functional(session=session) for op in prepared_ops]
        session.tune(show_progress=False)
        arena.release_preparation()
        actual, expected = (op(source, ids, scores).clone() for op in ops)
        _assert_bf16_parity(actual, expected)
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                result = ops[0](source, ids, scores)
            result.fill_(float("nan"))
            graph.replay()
            first = result.clone()
            _assert_bf16_parity(first, expected)
            result.fill_(float("nan"))
            graph.replay()
            _assert_bf16_parity(result, first)
        finally:
            graph.reset()
