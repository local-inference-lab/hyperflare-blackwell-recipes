# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check deployment, graph ordering and exact output with alternating L2 streams."""

from dataclasses import replace
import os

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components.dense_l2_prefetch import DenseL2Prefetch, finish_dense_l2_prefetch


def test_fused_export(tmp_path):
    from ignition.cli import parse_args, preparation
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, ParameterScope
    from ignition.registry import resolve
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    model = resolve("deepseek-v4.1-flash", recipes=(RECIPE,))
    defaults = RECIPE.parameters
    key = "dense_l2_prefetch_fused"
    option = "--dense-l2-prefetch-fused"
    assert not defaults.dense_l2_prefetch_fused
    with pytest.raises(TypeError, match="boolean"):
        replace(defaults, dense_l2_prefetch_fused=1)
    args = parse_args(["export", model.checkpoint.alias, "--enable-offload",
                       "--dense-l2-prefetch-nonblocking", option], recipes=(RECIPE,))
    params = preparation.resolve_parameters(model, args, None)
    ctx = ParameterContext(
        recipe=RECIPE, checkpoint=model.checkpoint, world_size=1, root=params, defaults=defaults, command="export",
    )
    params.validate(ctx)
    invalid = replace(params, dense_l2_prefetch_nonblocking=False)
    with pytest.raises(UsageError, match=option):
        invalid.validate(replace(ctx, root=invalid))
    assert params.reproduction_args(ctx).count(option) == 1
    assert (key, ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(ctx)
    assert defaults.from_manifest({key: True}).dense_l2_prefetch_fused
    resident, offload = params.unified_export_entries(ctx, kernel_cache=tmp_path)
    assert not resident.parameters.dense_l2_prefetch_fused and option in resident.strip_flags
    assert offload.parameters.dense_l2_prefetch_fused and option not in offload.strip_flags
    for trellis in (False, True):
        assert params.resolve_policy(world_size=1, trellismx=trellis).decode.dense_l2_prefetch_fused


def test_fused_graph_orders_demand_and_join():
    def decode(x, count, wait, src, a, b):
        for layer in range(40):
            plan = DenseL2Prefetch(layer, 48, (a,), (b,) if layer < 39 else (), fused=True)
            plan.dense(x)
            ids = x.argmax(-1)
            plan.experts(ids, count, wait, src)
            x = x + ids[:, None]
        finish_dense_l2_prefetch(x, True)
        return x

    x = torch.empty(2, 8, device="meta")
    ints = torch.empty(1, dtype=torch.int32, device="meta")
    graph = make_fx(decode)(x, ints, ints.clone(), ints.clone(), x.clone(), x.clone()).graph
    ops = [node for node in graph.nodes if node.op == "call_function"]
    fork = torch.ops.flare.dense_l2_fork.default
    join = torch.ops.flare.dense_l2_join.default
    assert [n.target for n in ops if n.target in (fork, join)] == [fork] * 80 + [join]
    assert ops[-1].target == join and ops[-1].args == (ops[-2], True)
    for i, node in enumerate(n for n in ops if n.target == fork):
        anchor, weights, slots, position, _, fused = node.args
        assert position == i and fused
        assert len(weights) == int(i < 79)
        assert len(slots) == (3 if i % 2 and i < 79 else 0)
        if i % 2:
            assert anchor.target == torch.ops.aten.argmax.default


def test_short_ranges():
    from types import SimpleNamespace as NS
    from hyperflare_recipes.recipes.deepseek41.decoder import _l2_following_ranges, _l2_head_ranges, _l2_index_split

    # The scale triplets are shorter than the TMA prefetch minimum.
    residual = {key: torch.empty(3 if key.endswith("_scale") else 128) for key in (
        "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
        "attn_norm.weight", "ffn_norm.weight",
    )}
    planes = [torch.empty(16 * i) for i in range(1, 15)]
    qkv, query, wo_a = (NS(values=a, scale_mma=b) for a, b in
                        (planes[0:2], planes[10:12], planes[12:14]))
    compressor = dict(zip(("values", "norm", "gates"), planes[2:5], strict=True))
    attention = dict(qkv_a=qkv, q_b=query, output=NS(wo_a=wo_a, wo_b=query),
                     compressor=compressor, index_k=planes[5], index_norm=planes[6],
                     index_q=NS(values=planes[7], scale_mma=planes[8]), index_weights=planes[9])
    layer = NS(residual=residual, attention=attention, engram=None)
    assert _l2_following_ranges(layer) == (*residual.values(), *planes)
    dense = tuple(planes[10:14])
    for grid in ((120,) + (0,) * 15, (120, 120, 92, 60, 0, 120, 120, 120) + (0,) * 8):
        for i, expected in enumerate(grid, 1):
            start, tail, blocks = _l2_index_split(layer, dense, i, 188)
            assert start + tail == dense and len(start) == (3 if expected else 2) and blocks == expected
        attention.pop("compressor", None)
    assert _l2_index_split(layer, dense, 4, 120) == (dense[:2], dense[2:], 0)
    layer.engram = {}
    assert _l2_index_split(layer, dense, 4, 188) == ((), dense, 0)

    with torch.device("meta"):
        rows = 129280
        scales = torch.empty((1, rows // 128, 80, 32, 4, 4), dtype=torch.float8_e4m3fn)
        draft = NS(values=torch.empty((rows, 2560), dtype=torch.uint8),
                   scale_mma=scales.permute(3, 4, 1, 5, 2, 0))
        head = NS(residual=torch.empty((rows, 5760), dtype=torch.uint8), draft=draft)
        planes = _l2_head_ranges(head)
        assert [t.shape[0] for t in planes[:2]] == [11648, 11648] and planes[2].shape[1] == 91
        assert all(t.is_contiguous() for t in planes)
        assert sum(t.nbytes for t in planes) == 98280 * 1024
        plain, = _l2_head_ranges(torch.empty((rows, 5120), dtype=torch.bfloat16))
        assert plain.nbytes == 98280 * 1024
        assert not _l2_head_ranges(None)


def test_snapshot_graph():
    from hyperflare_recipes.components.tiered_moe.ops import _op_demand_and_remap

    def decode(x, count, src, wait, flags, weight):
        plan = DenseL2Prefetch(2, 188, (weight,), (weight,), True, 4, flags,
                               after_index=(weight,), dense_sms=60)
        plan.dense(x)
        ids = x.argmax(-1, keepdim=True).int()
        plan.indexed(ids)
        local = torch.empty_like(ids)
        _op_demand_and_remap(
            count.clone(), [x], count, [src, wait], ids, x, None, local, torch.empty_like(x),
            2, 384, 96, -1, -1, "", direct_p8_mode=2, l2_misses=flags,
        )
        plan.experts(local, count, wait, src)
        wait.fill_(-2)
        finish_dense_l2_prefetch(x, True)
        return x

    x = torch.empty(4, 8, device="meta")
    t = torch.empty(2, device="meta", dtype=torch.int32)
    graph = make_fx(decode)(x, t[:1].clone(), t.clone(), t.clone(), t, x.clone()).graph
    ops = [n for n in graph.nodes if n.op == "call_function"]
    early, tail, routed = (n for n in ops if n.target == torch.ops.flare.dense_l2_fork.default)
    demand, = (n for n in ops if n.target == torch.ops.flare.tiered_moe_demand_and_remap.default)
    assert early.args[3:] == (4, 60, True, 4) and tail.args[3:] == (4, 188, True, 4)
    assert ops.index(tail) < ops.index(demand) < ops.index(routed)
    assert routed.args[0] is demand.args[7] and routed.args[2] == []
    assert routed.args[7] is demand.args[-1] and routed.args[7] not in demand.args[3]
    assert ops[-1].target == torch.ops.flare.dense_l2_join.default


def _kernels(graph):
    from cuda.bindings import driver

    raw = driver.CUgraph(graph.raw_cuda_graph())
    ok = driver.CUresult.CUDA_SUCCESS
    status, _, count = driver.cuGraphGetNodes(raw)
    assert status == ok
    status, nodes, _ = driver.cuGraphGetNodes(raw, count)
    assert status == ok
    for node in nodes:
        status, kind = driver.cuGraphNodeGetType(node)
        assert status == ok
        if kind == driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            status, params = driver.cuGraphKernelNodeGetParams(node)
            assert status == ok
            status, name = driver.cuFuncGetName(params.func)
            assert status == ok
            yield name.decode() if isinstance(name, bytes) else str(name)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned CUDA device")
@pytest.mark.parametrize("layers, rows", [(1, 1), (40, 8), (40, 16)])
def test_fused_cuda_replay(layers, rows):
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    rng = torch.Generator(device=device).manual_seed(504)

    def inputs(*shape):
        return torch.randn(*shape, generator=rng, device=device, dtype=torch.bfloat16)

    weights = inputs(layers, 512, 512) / 128
    saved = weights.clone()
    # Include a four-byte tail, non-KiB ranges and all eight descriptor slots.
    tails = tuple(torch.arange(n, device=device, dtype=torch.int32) for n in (1, 8, 9, 255, 256, 257, 4097))
    x = inputs(rows, 512)
    count = torch.tensor([rows], dtype=torch.int32, device=device)
    wait = torch.full((rows,), -1, dtype=torch.int32, device=device)
    src = torch.zeros_like(wait)

    def capture(fused, short=False):
        plans = []
        for i in range(layers):
            head = short and i == layers - 1
            routed = (weights[i + 1],) if i + 1 < layers else ()
            if short:
                routed = (weights[0],) if head else (*routed, *tails, *tails, *tails, *tails[:2])
            plans.append(DenseL2Prefetch.prepare(
                i, (weights[i], *tails), routed, fused=fused, rows=rows if short else 0,
                head=head, after_index=tails if short and i == 1 else (),
            ))
        if short:
            assert len({p.misses.data_ptr() for p in plans[:-1]}) == layers - 1
            assert plans[-1].misses is None

        def forward():
            hidden = x
            for i, plan in enumerate(plans):
                plan.dense(hidden)
                y = hidden @ weights[i]
                ids = y.argmax(-1)
                if plan.after_index:
                    plan.indexed(ids)
                wait.fill_(i % 2 - 1)
                if plan.misses is not None:
                    plan.misses.fill_(i % 2)
                plan.experts(ids, count, wait, src)
                wait.fill_(-2)  # The compute stream can reuse demand storage immediately.
                hidden = hidden + y
            finish_dense_l2_prefetch(hidden, fused)
            return hidden, ids

        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            forward()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            outputs = forward()
        names = list(_kernels(graph))
        marks = 1 if short else 2 if fused else 2 * layers
        reads = 2 * layers - 1 + int(short) + int(short and layers > 1)
        assert sum("mark_position" in name for name in names) == marks
        assert names.count("x_l2pf_fused" if fused else "x_l2pf") == reads
        assert names.count("x_l2pf" if fused else "x_l2pf_fused") == 0
        # Keep the per-layer status allocations live across every replay.
        return graph, outputs, plans

    captures = [capture(False), capture(True), capture(True, short=True)]
    for visit in range(4):
        x.copy_(inputs(rows, 512))
        count.fill_(rows if visit % 2 else 0)
        for graph, _, _ in (captures if visit % 2 else reversed(captures)):
            graph.replay()
        expected = captures[0][1]
        assert torch.isfinite(expected[0]).all()
        for _, actual, _ in captures[1:]:
            assert torch.equal(expected[0].view(torch.int16), actual[0].view(torch.int16))
            assert torch.equal(expected[1], actual[1])
    assert torch.equal(weights.view(torch.int16), saved.view(torch.int16))
