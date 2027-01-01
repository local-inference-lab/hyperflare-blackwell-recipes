# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check a split DSpark layer's stored values and outputs against the same layer kept on the GPU."""

import os
from pathlib import Path

import pytest
import torch
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.persistent import active_core_storage

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.split_experts import SplitExperts, bank_order
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy
from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

# The banks differ in size, so each one also has its own scale expansion buffer.
RESIDENT = tuple(range(0, 128, 3))

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not os.environ.get("FLARE_DS41_SNAPSHOT"),
    reason="requires an assigned SM120 and FLARE_DS41_SNAPSHOT",
)


@pytest.mark.parametrize("compression", [None, "csf"])
def test_split_draft_experts_values_and_replay(compression):
    # The native allocator can be initialized only once per process.
    torch.multiprocessing.spawn(_check_draft_experts, args=(compression,), nprocs=1)


def _check_draft_experts(rank, compression):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    torch.cuda.set_device(rank)
    assert torch.cuda.get_device_capability(0) == (12, 0)
    manifest = inspect_indexed_checkpoint(Path(os.environ["FLARE_DS41_SNAPSHOT"]))
    storage = CoreStorage(device=0)

    def load(placement):
        prefix = "mtp.1.ffn.experts."
        policy = DeepSeek41TP3Policy.resolve(
            world_size=1, trellismx=True, tiered_offload=True, draft_resident_experts=placement,
        )
        with storage.transient(), DeepSeekWeightLoader(
            manifest, "cuda:0", shard=TensorParallelShard(0, 1), dspark=True,
            prefixes=(prefix,), expert_scale_compression=compression,
            host_allocator=storage.host_allocate, policy=policy,
        ) as loader:
            return loader.load_experts(
                [f"{prefix}{i}" for i in range(128)], (0, 2304), layer=1, draft=True,
            )

    order = torch.tensor(bank_order(RESIDENT, 128), device="cuda:0")
    try:
        with storage:
            start = len(storage.host_regions)
            reference = load(None)
            assert len(storage.host_regions) == start
            split = load((RESIDENT,) * 3)
            assert isinstance(split, SplitExperts)
            regions = storage.host_regions[start:]
            assert {r.address for r in regions} == {split.host.w1_fp4.data_ptr(), split.host.w2_fp4.data_ptr()}
            assert sum(r.nbytes for r in regions) == split.host.num_experts * 17_694_720
            for field in ("w1_fp4", "w2_fp4"):
                expected = getattr(reference, field).view(torch.uint8)
                boundary = split.resident.num_experts
                assert torch.equal(getattr(split.resident, field).view(torch.uint8), expected[order[:boundary]]), field
                assert torch.equal(getattr(split.host, field).view(torch.uint8), expected[order[boundary:]]), field
            assert active_core_storage() is storage
            for rows in (7, 112):
                _check_plans(split, reference, order, rows, replay=True)
        # The mappings outlive the allocation context. Declare fresh plans before closing the owner.
        assert active_core_storage() is None
        _check_plans(split, reference, order, rows=7, replay=False)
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


def _check_plans(split, reference, order, rows, *, replay):
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.moe import PreparedRoutedExperts

    device = reference.w1_fp4.device
    generator = torch.Generator(device=device).manual_seed(1214)
    source = torch.randn((rows, 5120), device=device, dtype=torch.bfloat16, generator=generator)
    ids = torch.arange(rows * 3, device=device, dtype=torch.int32).view(rows, 3) % 128
    split_ids = torch.argsort(order).to(torch.int32)[ids.long()]
    scores = torch.rand((rows, 3), device=device, generator=generator).softmax(-1)
    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device, checkpoint="ds41-draft-placement", workload_schema="w4a8",
        numerical_policy="checkpoint", compile_workers=1,
    ) as session:
        session.register_scratch(arena)
        prepared_ops = [
            PreparedRoutedExperts(
                source, weights, routes, scores, torch.empty_like(source),
                session=session, name=name, workspace=arena,
            )
            for name, weights, routes in (("split", split, split_ids), ("whole", reference, ids))
        ]
        resident_bank, host_bank = prepared_ops[0].banks
        assert "host_mapped_weights" not in resident_bank.plan.invocation
        assert host_bank.plan.invocation.get("host_mapped_weights") is True
        assert "host_mapped_weights" not in prepared_ops[1].plan.invocation
        if host_bank.scale_plan is not None:
            assert "host_mapped_weights" not in host_bank.scale_plan.invocation
        if not replay:
            return
        ops = [op.functional(session=session) for op in prepared_ops]
        session.tune(show_progress=False)
        arena.release_preparation()
        actual = ops[0](source, split_ids, scores).clone()
        expected = ops[1](source, ids, scores).clone()
        _assert_bf16_parity(actual, expected)
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                result = ops[0](source, split_ids, scores)
            result.fill_(float("nan"))
            graph.replay()
            first = result.clone()
            _assert_bf16_parity(first, expected)
            result.fill_(float("nan"))
            graph.replay()
            _assert_bf16_parity(result, first)
        finally:
            graph.reset()
