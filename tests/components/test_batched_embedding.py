# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the decode embedding policy, cached noise row and captured live masks."""

from dataclasses import replace

import pytest
import torch

from hyperflare_recipes.components.host_embedding import HostRowGather
from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters


def test_batch_load_policy():
    base = DeepSeek41Parameters()
    offload = replace(base, tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True))
    enabled = replace(offload, batch_embedding_loads=True)
    before = offload.resolve_policy(world_size=1, trellismx=True)
    after = enabled.resolve_policy(world_size=1, trellismx=True)
    assert before.memory.embed_rows and not before.memory.batch_embedding_loads
    assert after.memory.batch_embedding_loads
    assert build_forward_namespace(None, before) == {}
    assert build_forward_namespace(None, after) == {"batch_embedding_loads": True}
    assert before.target_weight_layout_fingerprint() == after.target_weight_layout_fingerprint()
    assert before.draft_weight_layout_fingerprint() == after.draft_weight_layout_fingerprint()
    assert not enabled.resolve_policy(world_size=2, trellismx=True).memory.batch_embedding_loads
    assert not enabled.resolve_policy(world_size=1, trellismx=False).memory.batch_embedding_loads
    with pytest.raises(TypeError, match="batch_embedding_loads"):
        replace(base, batch_embedding_loads=1)


@pytest.mark.parametrize("width,dtype", [(5120, torch.float32), (5119, torch.bfloat16)])
def test_fallback(width, dtype):
    table = torch.arange(4 * width, dtype=torch.float32).reshape(4, width).to(dtype)
    op = HostRowGather(table, rows=2, batch_loads=True)
    assert not op.batch_loads
    assert torch.equal(op(torch.tensor([3, 0])), table[[3, 0]])
    with pytest.raises(TypeError, match="batch_loads"):
        HostRowGather(table, rows=2, batch_loads=1)


def check_rows(device, ids_dtype, noise, pad, *, mapped=None):
    # Poison the padding, the source of the cached row and the destination
    # independently. A stale row or a five-block stride cannot pass by chance.
    data = torch.randn(7, 5120, generator=torch.Generator().manual_seed(821)).bfloat16()
    if mapped is None:
        table = torch.full((7, 5120 + pad), torch.nan, dtype=data.dtype, device=device)[:, :5120]
        table.copy_(data)
    else:
        mapped.host_view.fill_(torch.nan)
        mapped.host_view[:, :5120].copy_(data)
        table = mapped.device_view[:, :5120]
    ids = torch.tensor([-7, 6, 3, 1, 3, 10**9], device=device, dtype=ids_dtype)
    op = HostRowGather(table, rows=6, batch_loads=True, noise_token=noise)
    assert op.batch_loads
    if noise is not None:
        table[noise].fill_(torch.nan)
    out = torch.empty((6, 5120), dtype=data.dtype, device=device)
    count = torch.tensor([6], device=device, dtype=torch.int32)
    expected = data[[0, 6, 3, 1, 3, 6]]
    assert torch.equal(op(ids).cpu(), expected)
    assert torch.equal(op(ids, count).cpu(), expected)
    op.run_into(ids, count, out)
    graph = None
    if ids.is_cuda:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            op.run_into(ids, count, out)
            wrapped = op(ids, count)
    for live in (3, -2, 7, 0, 5):
        count.fill_(live)
        ids.copy_(ids.roll(1))
        expected = expected.roll(1, 0)
        out.fill_(torch.nan)
        if graph is None:
            op.run_into(ids, count, out)
            wrapped = op(ids, count)
        else:
            wrapped.fill_(torch.nan)
            graph.replay()
        reference = expected.clone()
        reference[max(live, 0):].zero_()
        assert torch.equal(out.cpu(), reference)
        assert torch.equal(wrapped.cpu(), reference)


@pytest.mark.parametrize("noise,pad", [(None, 0), (3, 3)])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_batched_embedding_cpu(ids_dtype, noise, pad):
    check_rows("cpu", ids_dtype, noise, pad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("noise,pad", [(None, 0), (3, 3)])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_batched_embedding_cuda(ids_dtype, noise, pad):
    with torch.cuda.stream(torch.cuda.Stream()):
        check_rows("cuda", ids_dtype, noise, pad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("noise,pad", [(None, 0), (3, 3)])
def test_batched_embedding_mapped_cuda(noise, pad):
    from ignition.preparation.storage_views import MappedHostAllocation

    device = torch.device("cuda", torch.cuda.current_device())
    mapped = MappedHostAllocation((7, 5120 + pad), torch.bfloat16, device)
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            check_rows(device, torch.int32, noise, pad, mapped=mapped)
    finally:
        mapped.close()
