# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native comparisons for single-device packed attention and residual mixing."""

import os
from dataclasses import replace

import pytest
import torch


def test_short_row_export(tmp_path):
    from ignition.cli import parse_args, preparation
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, ParameterScope
    from ignition.registry import resolve

    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    model = resolve("deepseek-v4.1-flash", recipes=(RECIPE,))
    flags = ("--offload-short-attention", "--offload-cluster-mhc")
    args = parse_args(
        ["export", model.checkpoint.alias, "--enable-offload", "--pack-dense-mxfp8", "q-up", *flags],
        recipes=(RECIPE,),
    )
    params = preparation.resolve_parameters(model, args, None)
    ctx = ParameterContext(
        recipe=RECIPE, checkpoint=model.checkpoint, world_size=1, root=params,
        defaults=RECIPE.parameters, command="export",
    )
    params.validate(ctx)
    resident, offload = params.unified_export_entries(ctx, kernel_cache=tmp_path)
    for flag in flags:
        field = flag.removeprefix("--").replace("-", "_")
        assert not getattr(RECIPE.parameters, field)
        assert params.reproduction_args(ctx).count(flag) == 1
        assert (field, ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(ctx)
        assert getattr(RECIPE.parameters.from_manifest({field: True}), field)
        assert not getattr(resident.parameters, field) and flag in resident.strip_flags
        assert getattr(offload.parameters, field) and flag not in offload.strip_flags
    for invalid, flag in (
        (replace(params, pack_dense_weights=None), flags[0]),
        (replace(params, pack_dense_weights="shared-up"), flags[0]),
        (replace(params, stream_overlap=replace(params.stream_overlap, enabled=False)), flags[1]),
    ):
        with pytest.raises(UsageError, match=flag):
            invalid.validate(replace(ctx, root=invalid))


def test_short_row_policy():
    from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, SpeculationParameters

    params = DeepSeek41Parameters(speculation=SpeculationParameters(7))
    offload = replace(params, tiered_moe_offload=replace(params.tiered_moe_offload, enabled=True))
    both = replace(offload, offload_short_attention=True, offload_cluster_mhc=True)

    def resolve(p, *, world=1, trellis=True, **kwargs):
        return p.resolve_policy(world_size=world, trellismx=trellis, **kwargs)

    ordinary, experimental = resolve(offload), resolve(both)
    assert build_forward_namespace(None, experimental) == {
        "offload_short_attention": True,
        "offload_cluster_mhc": True,
    }
    assert ordinary.target_weight_layout_fingerprint() == experimental.target_weight_layout_fingerprint()
    assert ordinary.draft_weight_layout_fingerprint() == experimental.draft_weight_layout_fingerprint()
    for policy in (
        ordinary, resolve(both, world=2), resolve(both, trellis=False), resolve(both, is_sm121=True),
        resolve(replace(params, offload_short_attention=True, offload_cluster_mhc=True)),
    ):
        assert not policy.decode.offload_short_attention
        assert not policy.decode.offload_cluster_mhc
    for p in (
        replace(both, stream_overlap=replace(both.stream_overlap, enabled=False)),
    ):
        assert resolve(p).decode.offload_short_attention
        assert not resolve(p).decode.offload_cluster_mhc
    for name in ("offload_short_attention", "offload_cluster_mhc"):
        with pytest.raises(TypeError, match=name):
            replace(offload, **{name: 1})


cuda = pytest.mark.skipif(os.getenv("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned SM120 GPU")


def _device():
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    return torch.device("cuda", torch.cuda.current_device())


def _compare(errors, name, actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    # Integer views also detect differences between the signs of zero.
    dtype = torch.int32 if actual.dtype == torch.float32 else torch.int16
    bad = (actual.view(dtype) != expected.view(dtype)).count_nonzero().item()
    if bad or not torch.isfinite(actual).all().item():
        delta = (actual.float() - expected.float()).abs().max().item()
        errors.append(f"{name}: {bad}/{actual.numel()} bit mismatches, max abs {delta:.9g}")


@cuda
@pytest.mark.parametrize("kind", range(5), ids=["qkv-down", "q-up", "output-down", "output-up", "shared-up"])
def test_short_attention(kind):
    from hyperflare_recipes.components.packed_dense import LAYOUTS, pack_mxfp8

    device = _device()
    torch.manual_seed(218)
    n, k = LAYOUTS[kind].outputs, LAYOUTS[kind].inputs
    codes = torch.randint(64, 127, (n, k), device=device, dtype=torch.uint8)
    codes[:, ::3] |= 128
    codes[::5, ::233] = 1
    scales = torch.randint(107, 123, (n * k // 32,), device=device, dtype=torch.uint8)
    weight = pack_mxfp8(codes.view(torch.float8_e4m3fn), scales)
    assert weight is not None and weight.kind == kind
    errors = []
    for rows in range(1, 18):
        for rotate in ((False, True) if kind == 1 else (kind == 2,)):
            _attention_case(device, rows, weight, n, k, rotate, errors)
    assert not errors, "\n".join(errors)


def _kernel_launches(graph):
    from cuda.bindings import driver

    raw = driver.CUgraph(graph.raw_cuda_graph())
    status, _, count = driver.cuGraphGetNodes(raw)
    assert status == driver.CUresult.CUDA_SUCCESS
    status, nodes, _ = driver.cuGraphGetNodes(raw, count)
    assert status == driver.CUresult.CUDA_SUCCESS
    for node in nodes:
        status, kind = driver.cuGraphNodeGetType(node)
        assert status == driver.CUresult.CUDA_SUCCESS
        if kind == driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            status, p = driver.cuGraphKernelNodeGetParams(node)
            assert status == driver.CUresult.CUDA_SUCCESS
            status, name = driver.cuFuncGetName(p.func)
            assert status == driver.CUresult.CUDA_SUCCESS
            shape = (p.gridDimX, p.gridDimY, p.gridDimZ, p.blockDimX, p.blockDimY, p.blockDimZ)
            yield (name.decode() if isinstance(name, bytes) else str(name)), shape


def _check_projection(graph, kind, rows, *, expect_clear_counts=False):
    launches = list(_kernel_launches(graph))
    projections = [
        (name, shape) for name, shape in launches
        if "project" in name and "project_rotary" not in name
    ]
    assert len(projections) == 1, projections
    name, shape = projections[0]
    assert ("project_wide" in name) == (rows > 16), (kind, rows, name)
    # Both WO-A schedules use 11 warps. The grid alone cannot identify the register cap.
    assert ("project_grouped_16" in name) == (kind == 2 and 9 <= rows <= 16), (kind, rows, name)
    if rows <= 16:
        grid_x, grid_y, threads = ((187, 1, 96), (187, 1, 352), (187, 1, 352), (46, 4, 224), (42, 4, 224))[kind]
        assert shape == (grid_x, grid_y, 1, threads, 1, 1), (kind, rows, name, shape)
        if kind >= 2:
            clears = [n for n, _ in launches if "clear_counts" in n]
            assert bool(clears) == expect_clear_counts, (kind, rows, clears)


def _attention_case(device, rows, weight, n, k, rotate, errors):
    kind = weight.kind
    x = torch.empty((rows, k * (8 if kind == 2 else 1)), device=device,
                    dtype=torch.uint8 if kind < 2 else torch.bfloat16)
    scales = torch.empty((1, 1, k // 128, 32, 4, 4), device=device, dtype=torch.uint8)
    angles = torch.empty((rows, 64), device=device) if rotate else None
    table = torch.empty((128, 64), device=device) if kind == 2 else None
    pos64 = torch.empty((rows,), device=device, dtype=torch.int64) if kind == 2 else None
    pos32 = torch.empty((rows,), device=device, dtype=torch.int32) if kind == 2 else None
    shape = (5, rows, n) if kind == 0 else (rows, n)
    dtype = torch.float32 if kind == 0 else torch.bfloat16
    ref = torch.empty(shape, device=device, dtype=dtype)
    guard = torch.full((ref.numel() + 32,), 91, device=device, dtype=dtype)
    actual = guard[16:-16].view(shape)
    words = n // 16 * (1 + 128 * (4 if rows <= 8 else 14))
    work = torch.full((words + 32,), 73.0, device=device)
    scratch = work[16:-16]
    baseline = torch.empty_like(scratch)
    counts = torch.zeros((n // 16,), device=device, dtype=torch.int32) if kind >= 2 else None

    def change():
        if kind < 2:
            x.random_(0, 127)
            x[:, ::2] |= 128
            scales.random_(110, 124)
        else:
            x.normal_()
        if rotate:
            theta = torch.randn((rows, 32), device=device)
            angles.copy_(torch.cat((theta.cos(), theta.sin()), 1))
        if kind == 2:
            theta_t = torch.randn((128, 32), device=device)
            table.copy_(torch.cat((theta_t.cos(), theta_t.sin()), 1))
            pos64.random_(0, 128)
            pos32.copy_(pos64.to(torch.int32))

    def run(out, short):
        if kind == 0:
            torch.ops.flare.packed_qkv_out(x.view(torch.float8_e4m3fn), scales, weight.stored, out, short)
        elif kind == 1:
            torch.ops.flare.packed_query_out(x.view(torch.float8_e4m3fn), scales, weight.stored, angles, out, short)
        else:
            torch.ops.flare.packed_bf16_out(
                x, weight.stored, kind, angles, scratch if short else baseline, out, short,
                None, counts if short else None,
            )

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    for turn in range(3):
        change()
        actual.fill_(torch.nan)
        ref.fill_(torch.nan)
        scratch.fill_(torch.nan)
        run(ref, False)
        if turn == 0:
            run(actual, True)
        else:
            graph.replay()
        _compare(errors, f"{kind=} {rows=} {rotate=} {turn=}", actual, ref)
        if counts is not None:
            assert (counts == 0).all().item(), (kind, rows, turn)
        if kind == 2 and turn == 0:
            ref_pos = torch.empty_like(ref)
            indexed = torch.index_select(table, 0, pos64)
            torch.ops.flare.packed_bf16_out(x, weight.stored, kind, indexed, baseline, ref_pos, False)
            for label, pos in (("pos64", pos64), ("pos32", pos32)):
                out_pos = torch.empty_like(ref)
                torch.ops.flare.packed_bf16_out(
                    x, weight.stored, kind, table, scratch, out_pos, True, pos, counts
                )
                _compare(errors, f"{kind=} {rows=} {label}", out_pos, ref_pos)
                assert (counts == 0).all().item(), (kind, rows, label)
        for buf, val in ((guard, 91), (work, 73)):
            assert (buf[:16] == val).all() and (buf[-16:] == val).all()
        if turn == 0:
            with torch.cuda.graph(graph):
                run(actual, True)
            _check_projection(graph, kind, rows, expect_clear_counts=False)


def _check_split_residual(inputs, serial, split):
    """Bound differences from FP32 multiply-add contraction before BF16 rounding."""
    assert serial.dtype == split.dtype == torch.bfloat16 and serial.shape == split.shape
    row, dst, col = torch.where(serial != split)
    if not row.numel():
        return
    x, residual, post, comb = inputs
    branch = post[row, dst].double() * x[row, col]
    streams = comb[row, :, dst].double() * residual[row, :, col]
    total = branch + streams.sum(dim=1)
    # Each term sees at most one multiply and four adds. With u = eps / 2,
    # the FP32 forward error factor 5u / (1 - 5u) is less than 3 eps.
    radius = 3 * torch.finfo(torch.float32).eps * (branch.abs() + streams.abs().sum(dim=1))
    lower = (total - radius).float().bfloat16()
    upper = (total + radius).float().bfloat16()
    for label, result in (("serial", serial), ("split", split)):
        value = result[row, dst, col]
        assert ((lower <= value) & (value <= upper)).all(), f"{label} residual outside FP32 rounding bounds"


def _compare_mixing(errors, turn, inputs, captured, eager, expected, control):
    names = ("residual", "post", "comb", "normalized", "pre")
    for name, replay, result, serial, split in zip(names, captured, eager, expected, control, strict=True):
        _compare(errors, f"{turn=} {name} replay vs eager", replay, result)
        _compare(errors, f"{turn=} {name} eager vs serial", result, serial)
        if name == "residual":
            _check_split_residual(inputs, serial, split)
        elif name == "normalized":
            _compare(errors, f"{turn=} {name} serial vs split", serial, split)
        else:
            # SplitLaggedMHC reduces paired tiles and consumes its own rounded residual.
            # Serial and cluster sum 16 groups of ten tiles in order.
            assert serial.dtype == split.dtype == torch.float32 and serial.shape == split.shape
            delta = (serial - split).abs().max().item()
            if not delta <= 1e-5:
                errors.append(f"{turn=} {name} serial vs split: max abs {delta:.9g}")


@cuda
@pytest.mark.parametrize("rows", range(1, 17))
def test_cluster_mhc(rows):
    from types import SimpleNamespace

    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.quantization import mxfp8
    from ignition.preparation.tuning import declare
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.components.cluster_mhc import ClusterLaggedMHC
    from hyperflare_recipes.components.mhc import MHCScratch, MHCWeights, PreparedMHC
    from hyperflare_recipes.components.mhc_overlap import SplitLaggedMHC, pack_mxfp8_scale_mma

    device = _device()
    torch.manual_seed(519)
    hidden = 5120
    x = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
    residual = torch.randn(rows, 4, hidden, device=device, dtype=torch.bfloat16)
    post = torch.rand(rows, 4, device=device)
    comb = torch.rand(rows, 4, 4, device=device)
    pre = torch.rand_like(post)
    inputs = (x, residual, post, comb)
    weights = MHCWeights(
        torch.randn(24, 4 * hidden, device=device) * 0.02,
        torch.tensor([0.1, 0.07, 0.15], device=device),
        torch.randn(24, device=device) * 0.1,
        (1.0 + torch.randn(hidden, device=device) * 0.2).bfloat16(),
    )
    options = dict(
        session=PreparationSession(compile_workers=0, autotune=False),
        workspace=ScratchArena(device, overlap=True),
        rms_eps=1e-20, norm_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20,
    )
    predicted = torch.empty_like(pre)
    stock = PreparedMHC(
        inputs, weights, MHCScratch.allocate(rows, hidden, device), name="post_pre",
        pre_mix=pre, pre_out=predicted, **options,
    ).functional()
    split = SplitLaggedMHC(inputs, weights, **options)
    cluster = ClusterLaggedMHC(inputs, weights, **options)

    shared = torch.randn_like(x)
    bases = tuple(
        torch.zeros(shape, dtype=dtype, device=device)
        for shape, dtype in zip(mxfp8.dense_rows_storage_shapes(rows, hidden),
                                (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True)
    )
    encoded = mxfp8.dense_rows_from_bases(*bases)
    encoder = mxfp8.plan(mxfp8.query_from_call(
        x, encoded.values, encoded.scale_rows, encoded.scale_mma, min_amax=1e-4
    ))
    declare(options["session"], (encoder.request(
        name="quantize",
        prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(x, encoded.values, encoded.scale_rows, encoded.scale_mma)
        ),
    ),))
    combined = ClusterLaggedMHC(inputs, weights, **options)
    # Standalone preparation finalizes immediately, before the projection is linked.
    combined.dense_projection = SimpleNamespace(
        quantizer_plan=encoder, mxfp8_min_amax=1e-4,
        encoded_layout=tuple((tuple(t.shape), t.dtype) for t in bases),
    )
    combined._finalize()
    assert combined.emit_mxfp8_dense

    def encode():
        res, y, planes, _ = combined.post_y_norm(*inputs, pre_mix=pre, input_addend=shared)
        return res, y, *planes

    def step(op):
        res, y, _, _ = op.post_y_norm(*inputs, pre_mix=pre)
        pending = op.start_sinkhorn(res, y)
        consumed = y.clone()
        out_post, out_comb, out_pre = op.finish_sinkhorn(pending, consumed)
        return res, out_post, out_comb, consumed, out_pre

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        step(cluster)
        encode()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        captured = step(cluster)
        fused = encode()
    launches = list(_kernel_launches(graph))
    shapes = [shape for _, shape in launches]
    assert (5 * rows, 1, 1, 256, 1, 1) in shapes and (80, 1, 1, 192, 1, 1) in shapes, shapes
    assert not any("reset_count" in name for name, _ in launches), launches

    errors = []
    for turn in range(3):
        x.normal_()
        residual.normal_(std=0.5)
        pre.uniform_()
        post.uniform_(0., 2.)
        comb.copy_(torch.softmax(torch.randn_like(comb), dim=2))
        shared.normal_()
        if turn == 2:
            residual[:, :, :32].zero_()
            shared[:, :32].copy_(-x[:, :32])
        predicted.fill_(torch.nan)
        expected = (*stock(*inputs, pre_mix=pre, pre_out=predicted), predicted)
        control = step(split)
        eager = step(cluster)
        summed = x + shared
        mixed, norm, _, _ = cluster.post_y_norm(summed, *inputs[1:], pre_mix=pre)
        mxfp8.quantize_dense_rows(norm, *bases, plan=encoder)
        for tensor in fused:
            tensor.view(torch.uint8).fill_(255)
        for tensor in captured:
            tensor.fill_(torch.nan)
        graph.replay()
        _compare(errors, f"{turn=} fused residual", fused[0], mixed)
        _compare(errors, f"{turn=} fused norm", fused[1], norm)
        expected_mma = pack_mxfp8_scale_mma(bases[1][0], hidden)
        for label, result, ref in zip(("values", "compact", "mma"), fused[2:],
                                      (*bases[:2], expected_mma), strict=True):
            assert torch.equal(result.view(torch.uint8), ref.view(torch.uint8)), (rows, turn, label)
        _compare_mixing(errors, turn, inputs, captured, eager, expected, control)
        assert int(cluster.arrive_counter.item()) == 0
    assert not errors, "\n".join(errors)


@cuda
def test_short_row_concurrent_launches():
    """Verify overlapping streams using per-invocation counters stay race-free and bit-exact."""
    from hyperflare_recipes.components.cluster_mhc import _build as build_mhc
    from hyperflare_recipes.components.packed_dense import LAYOUTS, pack_mxfp8

    device = _device()
    build_mhc()
    torch.manual_seed(901)
    s0, s1 = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    errors = []

    for kind in (2, 3, 4):
        n, k = LAYOUTS[kind].outputs, LAYOUTS[kind].inputs
        codes = torch.randint(64, 127, (n, k), device=device, dtype=torch.uint8)
        codes[:, ::3] |= 128
        scales = torch.randint(107, 123, (n * k // 32,), device=device, dtype=torch.uint8)
        weight = pack_mxfp8(codes.view(torch.float8_e4m3fn), scales)
        assert weight is not None
        for rows in (1, 4, 16):
            cols = k * (8 if kind == 2 else 1)
            words = n // 16 * (1 + 128 * (4 if rows <= 8 else 14))
            xs = [torch.randn((rows, cols), device=device, dtype=torch.bfloat16) for _ in range(2)]
            table = None
            positions = [None, None]
            if kind == 2:
                theta = torch.randn((64, 32), device=device)
                table = torch.cat((theta.cos(), theta.sin()), 1)
                positions = [torch.randint(0, 64, (rows,), device=device, dtype=torch.int64) for _ in range(2)]
            scratches = [torch.empty((words,), device=device, dtype=torch.float32) for _ in range(2)]
            counts = [torch.zeros((n // 16,), device=device, dtype=torch.int32) for _ in range(2)]
            outs = [torch.empty((rows, n), device=device, dtype=torch.bfloat16) for _ in range(2)]
            refs = [torch.empty((rows, n), device=device, dtype=torch.bfloat16) for _ in range(2)]
            for idx in range(2):
                ang = torch.index_select(table, 0, positions[idx]) if kind == 2 else None
                torch.ops.flare.packed_bf16_out(
                    xs[idx], weight.stored, kind, ang, scratches[idx], refs[idx], False
                )
            torch.cuda.synchronize()
            for _ in range(16):
                with torch.cuda.stream(s0):
                    torch.ops.flare.packed_bf16_out(
                        xs[0], weight.stored, kind, table, scratches[0], outs[0], True, positions[0], counts[0]
                    )
                with torch.cuda.stream(s1):
                    torch.ops.flare.packed_bf16_out(
                        xs[1], weight.stored, kind, table, scratches[1], outs[1], True, positions[1], counts[1]
                    )
            s0.synchronize()
            s1.synchronize()
            for idx in range(2):
                _compare(errors, f"concurrent bf16 {kind=} {rows=} stream={idx}", outs[idx], refs[idx])
                assert (counts[idx] == 0).all().item(), (kind, rows, idx)

    fn = torch.randn(24, 20480, device=device) * 0.02
    scale = torch.tensor([0.1, 0.07, 0.15], device=device)
    bias = torch.randn(24, device=device) * 0.1
    for rows in (1, 4, 16):
        rs = [torch.randn(rows, 4, 5120, device=device, dtype=torch.bfloat16) for _ in range(2)]
        parts = [torch.empty((rows, 16, 32), device=device, dtype=torch.float32) for _ in range(2)]
        arrived = [torch.zeros((1,), device=device, dtype=torch.int32) for _ in range(2)]
        pres = [torch.empty((rows, 4), device=device, dtype=torch.float32) for _ in range(2)]
        posts = [torch.empty((rows, 4), device=device, dtype=torch.float32) for _ in range(2)]
        combs = [torch.empty((rows, 4, 4), device=device, dtype=torch.float32) for _ in range(2)]
        ref_pre = [torch.empty_like(pres[i]) for i in range(2)]
        ref_post = [torch.empty_like(posts[i]) for i in range(2)]
        ref_comb = [torch.empty_like(combs[i]) for i in range(2)]
        for idx in range(2):
            torch.ops.flare.cluster_coefficients_out(
                rs[idx], fn, scale, bias, 1e-20, 1e-6, parts[idx], arrived[idx],
                ref_pre[idx], ref_post[idx], ref_comb[idx], True,
            )
        torch.cuda.synchronize()
        for _ in range(16):
            with torch.cuda.stream(s0):
                torch.ops.flare.cluster_coefficients_out(
                    rs[0], fn, scale, bias, 1e-20, 1e-6, parts[0], arrived[0],
                    pres[0], posts[0], combs[0], False,
                )
            with torch.cuda.stream(s1):
                torch.ops.flare.cluster_coefficients_out(
                    rs[1], fn, scale, bias, 1e-20, 1e-6, parts[1], arrived[1],
                    pres[1], posts[1], combs[1], False,
                )
        s0.synchronize()
        s1.synchronize()
        for idx in range(2):
            _compare(errors, f"concurrent mhc pre {rows=} stream={idx}", pres[idx], ref_pre[idx])
            _compare(errors, f"concurrent mhc post {rows=} stream={idx}", posts[idx], ref_post[idx])
            _compare(errors, f"concurrent mhc comb {rows=} stream={idx}", combs[idx], ref_comb[idx])
            assert int(arrived[idx].item()) == 0, (rows, idx)

    assert not errors, "\n".join(errors)
