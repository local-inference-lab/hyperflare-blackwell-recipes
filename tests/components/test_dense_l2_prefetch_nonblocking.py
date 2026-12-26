# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU offload selection, storage lifetimes and preload phase boundaries."""

from dataclasses import replace
import os
import pickle
import subprocess
import sys
import threading

import pytest
import torch
from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components.dense_l2_prefetch import DenseL2Prefetch, finish_dense_l2_prefetch
from hyperflare_recipes.components.packed_dense import LAYOUTS, PackedMXFP8, linear_weight
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace
from hyperflare_recipes.recipes.deepseek41.decoder import _dense_l2_ranges
from hyperflare_recipes.recipes.deepseek41.weights import ExpertWeights, LayerWeights


def test_single_gpu_offload_only(tmp_path):
    flag = "--dense-l2-prefetch-nonblocking"
    model = resolve("deepseek-v4.1-flash")
    defaults = model.recipe.parameters
    ctx = ParameterContext(
        recipe=model.recipe, checkpoint=model.checkpoint, world_size=1, root=defaults, defaults=defaults, command="export",
    )
    assert not defaults.dense_l2_prefetch_nonblocking
    assert flag not in defaults.reproduction_args(ctx)
    with pytest.raises(TypeError, match="boolean"):
        replace(defaults, dense_l2_prefetch_nonblocking=1)
    with pytest.raises(UsageError, match=flag):
        replace(defaults, dense_l2_prefetch_nonblocking=True).validate(ctx)
    args = parse_args(["export", model.checkpoint.alias, "--enable-offload", flag], recipes=recipes())
    params = preparation.resolve_parameters(model, args, None)
    ctx = replace(ctx, root=params)
    params.validate(ctx)
    with pytest.raises(UsageError, match=flag):
        params.validate(replace(ctx, world_size=2))
    assert params.reproduction_args(ctx).count(flag) == 1
    key = "dense_l2_prefetch_nonblocking"
    assert (key, ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(ctx)
    assert defaults.from_manifest({key: True}).dense_l2_prefetch_nonblocking
    resident, offload = params.unified_export_entries(ctx, kernel_cache=tmp_path)
    assert not resident.parameters.dense_l2_prefetch_nonblocking and flag in resident.strip_flags
    assert offload.parameters.dense_l2_prefetch_nonblocking and flag not in offload.strip_flags
    for trellis in (False, True):
        policy = params.resolve_policy(world_size=1, trellismx=trellis)
        ns = build_forward_namespace(None, policy)
        assert ns[key] and "dense_l2_prefetch_fused" not in ns
        fused = replace(params, dense_l2_prefetch_fused=True).resolve_policy(world_size=1, trellismx=trellis)
        assert build_forward_namespace(None, fused) == {**ns, "dense_l2_prefetch_fused": True}
        disabled = replace(params, dense_l2_prefetch_nonblocking=False)
        assert key not in build_forward_namespace(None, disabled.resolve_policy(world_size=1, trellismx=trellis))


@pytest.mark.parametrize("packed", [(), (0, 2, 4), (0, 1, 2, 3, 4)])
def test_ranges_alias_persistent_storage(packed):
    storage = {}

    def matrix(kind):
        if kind in packed:
            data = torch.empty(LAYOUTS[kind].size, dtype=torch.uint8)
            storage[kind] = [data]
            return PackedMXFP8(data, kind)
        values = torch.empty((256, 256), dtype=torch.float8_e4m3fn)
        scales = torch.empty(2048, dtype=torch.uint8)
        storage[kind] = [values, scales]
        linear = linear_weight(values, scales)
        return linear.weight if kind in (2, 3) else linear

    output = WOProjectionMXFP8Weights(matrix(2), matrix(3), 1, 256, 256, 256)
    router = torch.empty(128, 256, dtype=torch.bfloat16)
    experts = ExpertWeights(router, None, None, MLPWeights(matrix(4), matrix(5)))
    layer = LayerWeights({"output": replace(output, wo_a=None)}, experts, {}, None)
    following = replace(layer, attention={"qkv_a": matrix(0), "q_b": matrix(1), "output": replace(output, wo_b=None)})
    dense, routed = _dense_l2_ranges(layer, following)

    def addresses(tensors):
        return [(t.data_ptr(), t.nbytes) for t in tensors]

    assert all(t.is_contiguous() for t in (*dense, *routed))
    assert addresses(dense) == addresses([*storage[3], router, *storage[4], *storage[5]])
    assert addresses(routed) == addresses([*storage[0], *storage[1], *storage[2]])
    assert _dense_l2_ranges(layer, None)[1] == ()


def test_graph_ends_with_stop_then_one_join():
    def decode(x, count, wait, src, a, b, c):
        first = DenseL2Prefetch(0, 48, (a,), (b,))
        last = DenseL2Prefetch(1, 48, (c,), ())
        first.dense(x)
        ids = x.argmax(-1)
        first.experts(ids, count, wait, src)
        residual = x + ids[:, None]
        last.dense(residual)
        final_ids = residual.argmax(-1)
        last.experts(final_ids, count)
        logits = residual + final_ids[:, None]
        finish_dense_l2_prefetch(logits)
        return logits

    x = torch.empty(2, 8, device="meta")
    ints = torch.empty(1, dtype=torch.int32, device="meta")
    graph = make_fx(decode)(x, ints, ints.clone(), ints.clone(), x.clone(), x.clone(), x.clone()).graph
    ops = [node for node in graph.nodes if node.op == "call_function"]
    fork = torch.ops.flare.dense_l2_fork.default
    join = torch.ops.flare.dense_l2_join.default
    phases = [node for node in ops if node.target == fork]
    assert [(n.args[3], len(n.args[1]), len(n.args[2])) for n in phases] == [
        (0, 1, 0), (1, 1, 3), (2, 1, 0), (3, 0, 0),
    ]
    assert [n.target for n in ops if n.target in (fork, join)] == [fork] * 4 + [join]
    assert ops[-1].args[0] is ops[-2] and ops[-1].target == join


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned CUDA device")
@pytest.mark.parametrize("held", ["baseline", "dense", "experts"])
def test_main_stream_reaches_logits_with_prefetch_held(held):
    from cuda.bindings import driver
    from ignition.preparation.storage_views import MappedHostAllocation
    from hyperflare_recipes.components.dense_l2_prefetch import _expert_stream, _prepare

    device = torch.device("cuda:0")
    main = torch.cuda.Stream(device=device)
    _, side = _prepare(device)
    data = torch.arange(65536, dtype=torch.int32, device=device)
    ids = data[:64].clone()
    count = torch.ones(1, dtype=torch.int32, device=device)
    wait, src = ids.clone(), ids.clone()
    fused = held != "baseline"
    first = DenseL2Prefetch.prepare(0, (data,), (data,), fused=fused)
    last = DenseL2Prefetch.prepare(1, (data,), (), fused=fused)
    if held == "experts":
        side = _expert_stream(device)
    gate = MappedHostAllocation((1,), torch.int32, device)
    gate.host_view.zero_()
    torch.cuda.synchronize(device)
    # Release even if an unexpected stream dependency prevents progress.
    watchdog = threading.Timer(10, lambda: gate.host_view.fill_(1))
    watchdog.start()
    try:
        status, = driver.cuStreamWaitValue32(
            driver.CUstream(side.cuda_stream), gate.device_view.data_ptr(), 1,
            driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ,
        )
        assert status == driver.CUresult.CUDA_SUCCESS
        with torch.cuda.stream(main):
            first.dense(ids)
            first.experts(ids, count, wait, src)
            wait.fill_(-1)
            last.dense(ids)
            last.experts(ids)
            logits = ids.clone()
            projected = main.record_event()
            finish_dense_l2_prefetch(logits, fused)
            joined = main.record_event()
        projected.synchronize()
        assert gate.host_view.item() == 0 and not joined.query()
    finally:
        watchdog.cancel()
        watchdog.join()
        gate.host_view.fill_(1)
        torch.cuda.synchronize(device)
        gate.close()
    assert joined.query()


def test_worker_unpickles_guard_without_weight_storage():
    plan = DenseL2Prefetch(3, 48, (object(),), ())
    subprocess.run(
        [sys.executable, "-B", "-c", """
import pickle, sys, torch
assert pickle.load(sys.stdin.buffer).layer == 3
assert not torch.cuda.is_initialized()
for name in ('dense_l2_fork', 'dense_l2_join'):
    assert torch._C._dispatch_has_kernel_for_dispatch_key('flare::' + name, 'Meta')
"""],
        input=pickle.dumps(plan), check=True,
    )
