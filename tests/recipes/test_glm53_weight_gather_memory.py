# SPDX-License-Identifier: Apache-2.0

"""Storage held by GLM's PCIe weight gather requests before tuning."""

import pytest
import torch
import torch.distributed as dist
from b12x.comm import pcie
from b12x.preparation import DetectedDevice, PreparationSession
from torch.multiprocessing.reductions import StorageWeakRef

from hyperflare_recipes.recipes.glm53.weight_gather import AttentionWeightGatherer
from ignition.preparation.tuning import RecordedPreparationSession


def _recording():
    # Only the collecting state is needed. No CUDA compiler, IPC mappings or streams.
    session = object.__new__(RecordedPreparationSession)
    PreparationSession.__init__(session, device=DetectedDevice(None, None), compile_workers=0, prime=False)
    session._tune_status = "collecting"
    session._recorded_requests = {}
    session._benchmark_resources = {}
    session._finalizers = []
    return session


def _channel(monkeypatch, world, max_bytes):
    runtime = object.__new__(pcie.DmaAllReduce)
    runtime.group = dist.ProcessGroup(dist.HashStore(), 0, world)
    monkeypatch.setitem(dist.distributed_c10d._world.pg_group_ranks, runtime.group, {r: r for r in range(world)})
    runtime.rank, runtime.world_size = 0, world
    runtime.device, runtime._closed = torch.device("meta"), False
    runtime.max_bytes, runtime.shard_capacity = max_bytes, max_bytes // world
    runtime._fp8, runtime._fp8_stage, runtime._fp8_stage_stride = "", None, 0
    runtime._pieces_override = runtime._a2a_chunks_override = 0
    return runtime


def _declare(session, runtime, name):
    world = runtime.world_size

    def matrix(rows, columns):
        return torch.empty((rows, columns), dtype=torch.bfloat16, device=runtime.device)

    kda = {"input_proj": matrix(24640 // world + 128, 4096), "o_proj": matrix(4096, 8192 // world)}
    mla = {"q_b_proj": matrix(16384 // world, 1536), "kv_b_proj": matrix(32768 // world, 512),
           "o_proj": matrix(4096, 16384 // world)}
    return AttentionWeightGatherer(
        [kda, mla], ["linear_attention", "indexed_attention"], world_size=world,
        runtime=runtime, coordinator=None, session=session, name=name, device=runtime.device,
    ).functional(session=session)


def _output_storage(session):
    outputs = [request.prepare_call(None).output for request in session._recorded_requests.values()]
    return {StorageWeakRef(out.untyped_storage()): out.untyped_storage().nbytes() for out in outputs}


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("capacity", [64 << 20, 128 << 20])
def test_weight_gather_catalog_fits_one_dma_input_and_output(monkeypatch, world, capacity):
    runtime = _channel(monkeypatch, world, capacity)
    session = _recording()
    graphs = [_declare(session, runtime, kind) for kind in ("prefill", "terminal_prefill", "prefill-no-mtp")]
    storage = _output_storage(session)
    assert sum(storage.values()) <= capacity + capacity // world
    # The full BF16 MLA output either fits in one transfer or splits into 64 MiB halves.
    assert max(r.prepare_call(None).output.nbytes for r in session._recorded_requests.values()) == capacity

    for finalize in session._finalizers:
        finalize()
    session._clear_tuning_owners()
    assert graphs and all(owner.expired() for owner in storage)


def test_independent_recordings_and_dma_channels_do_not_alias(monkeypatch):
    first, second = _recording(), _recording()
    channel = _channel(monkeypatch, 4, 64 << 20)
    other = _channel(monkeypatch, 4, 64 << 20)
    _declare(first, channel, "a")
    _declare(first, other, "b")
    _declare(second, channel, "a")
    assert len(_output_storage(first)) == 2
    assert _output_storage(first).keys().isdisjoint(_output_storage(second))
