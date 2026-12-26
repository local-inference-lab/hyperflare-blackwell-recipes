# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare every scaled value to independent FP32 arithmetic, including signs of zeros."""

import os

import pytest
import torch

from hyperflare_recipes.components.packed_dense import LAYOUTS, pack_mxfp8, unpack_mxfp8


pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires an explicitly assigned GPU")


def _reference(values, scales):
    n, k = values.shape
    rows = scales.view(n // 128, k // 128, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(n, k // 32)
    expanded = values.float().view(n, -1, 32) * torch.exp2(rows.float() - 127).unsqueeze(-1)
    return expanded.flatten(1).view(torch.int32)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_packed_mxfp8_replay(layout):
    n, k = layout.outputs, layout.inputs
    generator = torch.Generator(device="cuda").manual_seed(17)
    codes = torch.randint(64, 127, (n, k), generator=generator, device="cuda", dtype=torch.uint8)
    codes[:, 3::13] |= 128
    codes[::2, ::211] = 128
    codes[1::2, ::179] = 1
    codes[7, :32] = torch.arange(32, device="cuda").byte() % 16
    codes[-1, -1] = 0
    scales = torch.randint(107, 123, (n * k // 32,), generator=generator, device="cuda", dtype=torch.uint8)
    scales[7 * 16] = 126
    values = codes.view(torch.float8_e4m3fn)
    expected = _reference(values, scales)
    packed = pack_mxfp8(values, scales)
    assert packed is not None
    assert torch.equal(_reference(*unpack_mxfp8(packed)), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        restored = unpack_mxfp8(packed)
    for fill in (0, 165, 255):
        for tensor in restored:
            tensor.view(torch.uint8).fill_(fill)
        graph.replay()
        assert torch.equal(_reference(*restored), expected)
    # Exercise all three planes. Include a corrupt exception list with a huge
    # prefix sum to check that it cannot toggle a bit in the next warp's block.
    data = packed.stored
    lists = n * k * 7 // 8
    for start, length in ((0, 1), (lists, layout.capacity), (lists + layout.blocks * layout.capacity, 1)):
        saved = data[start:start+length].clone()
        if length == 1:
            data[start] ^= 128
        else:
            data[start:start+length].fill_(254)
        graph.replay()
        assert not torch.equal(_reference(*restored), expected)
        data[start:start+length].copy_(saved)
    graph.replay()
    assert torch.equal(_reference(*restored), expected)


@pytest.mark.parametrize("kind", [0, 1])
def test_exact_capacity_and_reject(kind):
    layout = LAYOUTS[kind]
    n, k = layout.outputs, layout.inputs
    codes = torch.full((n, k), 126, device="cuda", dtype=torch.uint8)
    scales = torch.full((n * k // 32,), 117, device="cuda", dtype=torch.uint8)
    values = codes.view(torch.float8_e4m3fn)
    # First lanes cover row zero and row eight, with 64 codes per lane.
    groups = layout.capacity // 64
    for lane in range(groups):
        for half in (0, 8):
            start = 32 * (lane % 4)
            codes[half + lane // 4, start:start + 32] = 128
    assert pack_mxfp8(values, scales) is not None
    for tensor, index, fault in (
        (codes, (groups // 4, 32 * (groups % 4)), 0),
        (codes, (-1, -1), 255), (scales, -1, 106), (scales, -1, 123),
    ):
        tensor[index] = fault
        original = codes.clone(), scales.clone()
        assert pack_mxfp8(values, scales) is None
        assert torch.equal(codes, original[0]) and torch.equal(scales, original[1])
        tensor[index] = 126 if tensor is codes else 117


def _query_weight():
    # Include every non-exception exponent, both signs and rare small values.
    generator = torch.Generator(device="cuda").manual_seed(71)
    codes = torch.randint(64, 127, (32768, 1280), generator=generator, device="cuda", dtype=torch.uint8)
    codes[:, 2::3] |= 128
    codes[::3, ::171] = 1
    scales = torch.randint(108, 121, (1, 256, 10, 32, 4, 4),
                           generator=generator, device="cuda", dtype=torch.uint8)
    values = codes.view(torch.float8_e4m3fn)
    weight = pack_mxfp8(values, scales)
    assert weight is not None
    return weight, _reference(values, scales).view(torch.float32)


def test_packed_query_basis_and_replay():
    from b12x.quantization import mxfp8

    weight, reference = _query_weight()
    project = torch.ops.flare.packed_query_out
    for rows in (*range(1, 17), 17, 24, 32, 33, 48, 63, 64, 65, 127, 145):
        shape, _, mma = mxfp8.dense_rows_storage_shapes(rows, 1280)
        row = torch.arange(rows, device="cuda")
        col = (row * 229 + 103 * rows) % 1280
        x = torch.zeros(shape, device="cuda", dtype=torch.uint8)
        x[row, col] = 56  # E4M3FN one
        scales = torch.full(mma, 113, device="cuda", dtype=torch.uint8)
        exponents = (row + rows) % 9 - 4
        scales[0, row // 128, col // 128, row % 32, row // 32 % 4, col // 32 % 4] = (127 + exponents).byte()
        values = x.view(torch.float8_e4m3fn)
        guarded = torch.full((rows + 2, 32768), 791, dtype=torch.bfloat16, device="cuda")
        output = guarded[1:-1]
        project(values, scales, weight.stored, None, output)
        expected = (reference.T[col] * torch.exp2(exponents.float())[:, None]).bfloat16()
        assert torch.equal(output, expected)
        angles = torch.zeros((rows, 64), device="cuda")
        angles[:, 32:] = 1
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            project(values, scales, weight.stored, angles, output)
        graph.replay()
        # A quarter turn touches only the final 32 pairs of every 512-wide head.
        tail = expected.view(rows, 64, 512)[:, :, -64:]
        tail[:, :, ::2], tail[:, :, 1::2] = -tail[:, :, 1::2], tail[:, :, ::2].clone()
        assert torch.equal(output, expected)
        x.zero_()
        graph.replay()
        assert torch.count_nonzero(output) == 0
        assert torch.all(guarded[[0, -1]] == 791)
    for args in (
        (values, scales[..., :-1], weight.stored, angles, output),
        (values, scales.flatten(), weight.stored, angles, output),
        (values, scales, weight.stored[1:], angles, output),
        (values, scales, weight.stored, angles[:, :-1], output),
        (values, scales, weight.stored, angles.view(rows, 32, 2), output),
        (values, scales, weight.stored, angles, output[:, :-1]),
        (values[:0], scales, weight.stored, None, output[:0]),
        (values, scales[:, :1], weight.stored, None, output),
    ):
        with pytest.raises(RuntimeError):
            project(*args)


def test_packed_query_dense_reference():
    weight, reference = _query_weight()
    gen = torch.Generator(device="cuda").manual_seed(24)
    for rows in (1, 8, 9, 16, 17, 32, 33, 64):
        values = torch.randn((rows, 1280), device="cuda", generator=gen).to(torch.float8_e4m3fn)
        scales = torch.randint(124, 130, (1, 1, 10, 32, 4, 4), generator=gen, device="cuda", dtype=torch.uint8)
        logical = scales[0, 0].permute(2, 1, 0, 3).reshape(128, 40)[:rows]
        source = values.float() * torch.exp2(logical.float() - 127).repeat_interleave(32, dim=1)
        target = source @ reference.T
        output = torch.empty_like(target, dtype=torch.bfloat16)
        torch.ops.flare.packed_query_out(values, scales, weight.stored, None, output)
        relative = torch.linalg.vector_norm(output.float() - target, dim=1) / torch.linalg.vector_norm(target, dim=1)
        assert torch.all(relative < 0.0025), relative


@pytest.mark.parametrize("kind", [2, 3, 4])
def test_packed_bf16_replay(kind):
    from hyperflare_recipes.components.packed_dense import project_bf16

    layout = LAYOUTS[kind]
    n, k = layout.outputs, layout.inputs
    groups = 8 if kind == 2 else 1
    gen = torch.Generator(device="cuda").manual_seed(51)
    codes = torch.randint(64, 127, (n, k), generator=gen, device="cuda", dtype=torch.uint8)
    codes[:, ::3] |= 128
    codes[::5, ::233] = 1
    scales = torch.randint(107, 123, (n * k // 32,), generator=gen, device="cuda", dtype=torch.uint8)
    values = codes.view(torch.float8_e4m3fn)
    weight = pack_mxfp8(values, scales)
    assert weight is not None
    rhs = _reference(values, scales).view(torch.float32).view(groups, -1, k)
    project = torch.ops.flare.packed_bf16_out
    for rows in (1, 8, 9, 16, 17, 24, 32, 33, 48, 63, 64, 72, 145):
        x = torch.zeros((rows, groups * k), dtype=torch.bfloat16, device="cuda")
        r = torch.arange(rows, device="cuda")
        g = torch.arange(groups, device="cuda")
        # Test the first and last input in every segment. Grouped output
        # uses inverse rotation in the last 32 pairs of each head.
        col = (r[:, None] // 2 + g) % 8 * layout.segment + (1 - r[:, None] % 2) * (layout.segment - 1)
        x[r[:, None], g * k + col] = 1
        angles = None
        if kind == 2:
            angles = torch.zeros((rows, 64), device="cuda")
            angles[:, 32:] = 1
            col -= (col % 512 == 511).long()
        target = rhs.transpose(1, 2)[g, col].flatten(1).bfloat16()
        words = n // 16 * (1 + 128 * (4 if rows <= 8 else 14))
        scratch_guard = torch.full((words + 12,), 71., device="cuda")
        output_guard = torch.full((rows + 2, n), 151, dtype=x.dtype, device="cuda")
        scratch, output = scratch_guard[4:-8], output_guard[1:-1]
        project(x, weight.stored, kind, angles, scratch, output)
        assert torch.equal(output, target)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            project(x, weight.stored, kind, angles, scratch, output)
        for _ in range(2):
            x.normal_(generator=gen)
            actual = x.float()
            if angles is not None:
                theta = torch.randn((rows, 32), device="cuda", generator=gen)
                angles.copy_(torch.cat((theta.cos(), theta.sin()), 1))
                pairs = actual.view(rows, -1, 512)[:, :, -64:]
                co, si = angles[:, None, :32], angles[:, None, 32:]
                a, b = pairs[:, :, ::2].clone(), pairs[:, :, 1::2].clone()
                pairs[:, :, ::2] = torch.addcmul(co * a, si, b)
                pairs[:, :, 1::2] = torch.addcmul(co * b, -si, a)
                actual = actual.bfloat16().float()
            ref = torch.einsum("rgk,gnk->rgn", actual.view(rows, groups, k), rhs).flatten(1)
            scratch.fill_(float("nan"))
            output.fill_(float("nan"))
            graph.replay()
            relative = (output.float() - ref).norm(dim=1) / ref.norm(dim=1)
            assert torch.all(relative < 0.0025), relative
            if kind == 4 and rows <= 16:
                assert (scratch[-(n // 16):].view(torch.int32) == 4).all()
            if rows > 16:
                split = torch.cat([
                    project_bf16(tile, weight, None if angles is None else angles[first:first + len(tile)])
                    for first, tile in zip(range(0, rows, 16), x.split(16), strict=True)
                ])
                assert torch.equal(output, split)
            assert (scratch_guard[:4] == 71).all() and (scratch_guard[-8:] == 71).all()
            assert (output_guard[[0, -1]] == 151).all()
        # A whole segment of zeros in the packed payload must change the projection.
        saved = weight.stored[:layout.segment * 14].clone()
        weight.stored[:saved.numel()].zero_()
        expected = output.clone()
        graph.replay()
        assert not torch.equal(output, expected)
        weight.stored[:saved.numel()].copy_(saved)
    for args in (
        (x, weight.stored, kind, angles, scratch[:-1], output),
        (x, weight.stored, kind, angles, scratch, output[:-1]),
        (x, weight.stored[1:], kind, angles, scratch, output),
        (x, weight.stored, kind, None if kind == 2 else x.float()[:, :64], scratch, output),
        (x.float(), weight.stored, kind, angles, scratch, output),
        (x, weight.stored, kind, angles, scratch, x.view(-1)[:n * rows].view(rows, n)),
    ):
        with pytest.raises(RuntimeError):
            project(*args)


def test_persist_or_retain_original_query():
    from b12x.gemm.blockscaled import pack_weight
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components import packed_dense as dense

    codes = torch.full((32768, 1280), 84, dtype=torch.uint8, device="cuda")
    codes[1::2, 1::3] = 240
    scales = torch.full((32768, 40), 116, dtype=torch.uint8, device="cuda")
    scales[::3, 2::5] = 119
    linear = pack_weight(codes.view(torch.float8_e4m3fn), scales, recipe="mxfp8", retain_scale_rows=False)
    packed = dense.persist_query(linear)
    assert isinstance(packed, dense.PackedMXFP8)
    examples = {}
    reference = _reference(linear.weight.values, mxfp8.dense_scale_storage(linear.weight.scale_mma))
    for decoded in (dense.query_example(packed, examples), dense.expanded_query(packed)):
        rhs = decoded.weight
        assert torch.equal(_reference(rhs.values, mxfp8.dense_scale_storage(rhs.scale_mma)), reference)

    # More than 384 exceptions in the first block must reject the entire matrix.
    rhs = linear.weight
    rhs.values[:16].zero_()
    kept = dense.persist_query(linear).weight
    for name in ("values", "scale_mma"):
        stored, original = getattr(kept, name), getattr(rhs, name)
        assert stored.data_ptr() != original.data_ptr()
        assert stored.stride() == original.stride()
        assert torch.equal(stored.view(torch.uint8), original.view(torch.uint8))


@pytest.fixture(scope="module", params=[(0, 1), (0, 2), (1, 2)])
def checkpoint_query(request):
    from pathlib import Path

    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    from hyperflare_recipes.components import packed_dense as dense
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    snapshot = os.environ.get("FLARE_TEST_DS41_CHECKPOINT")
    if snapshot is None:
        pytest.skip("requires DeepSeek V4.1 MXFP8 checkpoint")
    prefix = "layers.38.attn.wq_b"
    shard = TensorParallelShard(*request.param)
    with DeepSeekWeightLoader(inspect_indexed_checkpoint(Path(snapshot)), torch.device("cuda:0"),
                              shard=shard, prefixes=(prefix,)) as loader:
        original = loader.load_linear_group((prefix,), row_ranges=(shard.partition(32768),), pad=True, temporary=True)
        packed = dense.persist_query(original)
        assert isinstance(packed, dense.PackedMXFP8)
    return original, packed


def test_checkpoint_query_loader(checkpoint_query):
    from b12x.quantization import mxfp8

    original, packed = checkpoint_query
    reference = _reference(original.weight.values, mxfp8.dense_scale_storage(original.weight.scale_mma))
    assert torch.equal(_reference(*unpack_mxfp8(packed)), reference)


@pytest.mark.parametrize("rows", [1, 8, 16, 17, 32, 33, 64])
@torch.no_grad()
def test_checkpoint_query_replay(checkpoint_query, rows):
    """Compare split rotation, stream joins and prefill expansion to the ordinary b12x call."""
    from types import SimpleNamespace

    from b12x.quantization import mxfp8
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components import packed_dense
    from hyperflare_recipes.components.dense_epilogues import register_dense_gemm_rope
    from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
    from hyperflare_recipes.components.projection_overlap import ConcurrentAttentionAux
    from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
    from hyperflare_recipes.components.rotary import PreparedRotaryAngles
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention

    original, packed = checkpoint_query
    device = packed.stored.device
    arena = ScratchArena(device, overlap=True)
    generator = torch.Generator(device=device).manual_seed(37)
    x = torch.randn((rows, 1280), device=device, dtype=torch.bfloat16, generator=generator)
    output = torch.empty((rows, original.out_features), device=device, dtype=torch.bfloat16)
    _, rs, ms = mxfp8.dense_rows_storage_shapes(rows, 1280)
    bases = (x.to(torch.float8_e4m3fn), torch.full(rs, 127, device=device, dtype=torch.uint8),
             torch.full(ms, 127, device=device, dtype=torch.uint8))
    angles = PreparedRotaryAngles(torch.arange(rows, device=device), None, split=True)
    phi = torch.randn((rows, 32), device=device, generator=generator)
    rotation = torch.cat([phi.cos(), phi.sin()], dim=1)
    with RecordedPreparationSession(device=device, checkpoint="packed-query", workload_schema="encoded",
                                    numerical_policy="floor1e-4", compile_workers=2) as session:
        session.register_scratch(arena)
        q = QuantizedProjection(
            x, packed_dense.query_example(packed, {}), output, session=session, name="q", workspace=arena,
            activation_mode="auto", encoded=mxfp8.dense_rows_from_bases(*bases), rhs_prefetch_ready=True,
        )
        q.weight = None
        q.parts = packed.stored, None, None
        attention = SimpleNamespace(
            projections={"q_b": q}, packed_query=packed, mla_fused_q_rope=False, angles=angles,
            query_shape=(rows, original.out_features // 512, 512), q_b_fused_rope=False, q_b_dense_rope=False,
        )
        overlap = rows in (8, 16)
        indexed = rows == 8
        if overlap:
            norm = PreparedRMSNorm(x, torch.ones(1280, dtype=x.dtype, device=device), torch.empty_like(x),
                                   eps=1e-6, session=session, name="independent_norm")
            iq = iw = None
            if indexed:
                from b12x.gemm.blockscaled import pack_weight

                scales = torch.full((4096, 40), 116, device=device, dtype=torch.uint8)
                iq_weight = pack_weight(original.weight.values[:4096], scales, recipe="mxfp8")
                iq = QuantizedProjection(
                    x, iq_weight, x.new_empty((rows, 4096)), session=session, name="index_query",
                    workspace=arena, activation_mode="auto",
                )
                iw = UnquantizedProjection(
                    x, x.new_ones((32, 1280)), x.new_empty((rows, 32)), session=session, name="index_weight",
                )
            aux = ConcurrentAttentionAux(q, parallel_plans=(norm.plan,), session=session, workspace=arena,
                                         index_query=iq, index_weight=iw)
            aux.functional(session=session)
            norm.functional()
        else:
            q.functional(session=session)
        session.tune()
        if rows > 16:
            attention.q_b_dense_rope = register_dense_gemm_rope(q.plan, head_dim=512)

        def forward():
            if overlap:
                pending = aux.start(x, x if indexed else None, rotation, encoded_bases=bases,
                                    index_angles=rotation if indexed else None)
                dependency = norm(x)
                if indexed:
                    dependency, _, _ = aux.finish_indexer(pending, dependency)
                result = aux.finish(pending, dependency)
            else:
                result = PreparedAttention._project_q_b_with_rope(attention, x, rotation, encoded_bases=bases)
            output.copy_(result.view_as(output))

        run = compile_forward(forward)
        run()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            run()
        session.freeze()
        for scale in (127, 124, 129):
            bases[0].copy_(torch.randn(x.shape, device=device, dtype=x.dtype, generator=generator))
            bases[1].fill_(scale)
            bases[2].fill_(scale)
            reference = q(x, encoded_bases=bases, weight=original)
            angles.apply(reference.view(attention.query_shape), rotation)
            output.fill_(float("nan"))
            graph.replay()
            relative = (output.float() - reference.float()).norm(dim=1) / reference.float().norm(dim=1)
            assert torch.all(relative < 0.003), relative
        graph.reset()


@pytest.fixture(scope="module", params=[(0, 1), (0, 2), (1, 2)])
def checkpoint_output(request):
    from pathlib import Path

    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    from hyperflare_recipes.components import packed_dense, packed_output
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    snapshot = os.environ.get("FLARE_TEST_DS41_CHECKPOINT")
    if snapshot is None:
        pytest.skip("requires DeepSeek V4.1 MXFP8 checkpoint")
    prefix = "layers.38.attn"
    shard = TensorParallelShard(*request.param)
    interval = shard.partition(8192)
    with DeepSeekWeightLoader(inspect_indexed_checkpoint(Path(snapshot)), torch.device("cuda:0"),
                              shard=shard, prefixes=(prefix + ".wo_a", prefix + ".wo_b")) as loader:
        original = loader.load_attention_output(prefix, interval, pad=True, retain_scale_rows=False)
        packed = loader.load_attention_output(prefix, interval, pad=True, retain_scale_rows=False,
                                              pack_output={2, 3})
    assert isinstance(packed.wo_a, packed_dense.PackedMXFP8)
    assert isinstance(packed.wo_b, packed_dense.PackedMXFP8)
    restored = packed_output.restore(packed)
    for key in ("wo_a", "wo_b"):
        old, new = getattr(original, key), getattr(restored, key)
        assert old.values.stride() == new.values.stride()
        assert old.scale_mma.stride() == new.scale_mma.stride()

        def reference(rhs):
            v = rhs.values
            if v.ndim == 3:
                v = v.permute(2, 0, 1).flatten(0, 1)
            return _reference(v, rhs.scale_mma.view(torch.uint8).permute(5, 2, 4, 0, 1, 3))

        assert torch.equal(reference(old), reference(new))
    return original, packed


@pytest.mark.parametrize("rows", [1, 8, 16, 17, 32, 33, 64])
@torch.no_grad()
def test_checkpoint_output_replay(checkpoint_output, rows, monkeypatch):
    """Check both mixed scratch contracts, paired execution and expansion against b12x."""
    from dataclasses import replace

    from b12x.gemm import wo_projection
    from b12x.gemm.wo_projection._tuning import WoProjectionConfig
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components import packed_output
    from hyperflare_recipes.components.attention_output import PreparedGroupedOutputProjection

    original, packed = checkpoint_output
    device = packed.wo_a.stored.device
    gen = torch.Generator(device=device).manual_seed(801)
    source = torch.randn((rows, original.groups * 8, 512), device=device, dtype=torch.bfloat16, generator=gen)
    positions = torch.arange(rows, device=device).flip(0)
    angles = torch.randn((rows, 64), device=device, dtype=torch.float32, generator=gen)
    override = WoProjectionConfig(backend="a16_tc_gemv", decode_tile_n=16, wo_a_split_k=2,
                                  wo_b_split_k=2, wo_a_warps=8, wo_b_warps=8)
    plan = wo_projection.plan
    monkeypatch.setattr(wo_projection, "plan", lambda caps, *, invocation: plan(
        caps, invocation=invocation, override=override))
    with RecordedPreparationSession(device=device, checkpoint="packed-output", workload_schema="split",
                                    numerical_policy="mxfp8", compile_workers=2) as session:
        examples = {}
        ops, outputs = [], []
        for name, weights in (("ref", original), ("a", replace(packed, wo_b=original.wo_b)),
                              ("b", replace(packed, wo_a=original.wo_a)), ("ab", packed)):
            operands = packed_output.restore(weights, tuning=True, examples=examples)
            out = source.new_empty((rows, 5120))
            op = PreparedGroupedOutputProjection(
                source, operands, out, session=session, name=name, workspace=None, inv_rope=True,
                heads_per_group=8, positions=positions, cos_sin_cache=angles,
            )
            if weights is not original:
                packed_output.bind(op, weights, split_angles=True)
            ops.append(op.functional(session=session))
            outputs.append(out)
        session.tune()
        assert all(op.packed_bf16 for op in ops[1:])

        def forward():
            for op, out in zip(ops, outputs, strict=True):
                out.copy_(op(source, positions=positions, cos_sin_cache=angles))

        run = compile_forward(forward)
        run()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            run()
        session.freeze()
        for _ in range(3):
            source.normal_(generator=gen)
            theta = torch.randn((rows, 32), device=device, generator=gen)
            angles.copy_(torch.cat([theta.cos(), theta.sin()], 1))
            for out in outputs:
                out.fill_(float("nan"))
            graph.replay()
            ref = outputs[0].float()
            for out in outputs[1:]:
                relative = (out.float() - ref).norm(dim=1) / ref.norm(dim=1)
                assert torch.all(relative < 0.003), relative
        graph.reset()


@pytest.fixture(scope="module", params=[(0, 1), (0, 2), (1, 2)])
def checkpoint_shared(request):
    from pathlib import Path

    from b12x.quantization import mxfp8
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    from hyperflare_recipes.components import packed_dense
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    snapshot = os.environ.get("FLARE_TEST_DS41_CHECKPOINT")
    if snapshot is None:
        pytest.skip("requires DeepSeek V4.1 MXFP8 checkpoint")
    names = tuple("layers.38.ffn.shared_experts.w" + suffix for suffix in ("1", "3", "2"))
    shard = TensorParallelShard(*request.param)
    interval = shard.partition(2304, alignment=32)
    with DeepSeekWeightLoader(inspect_indexed_checkpoint(Path(snapshot)), torch.device("cuda:0"),
                              shard=shard, prefixes=names) as loader:
        up = loader.load_linear_group(names[:2], row_ranges=(interval,) * 2)
        down = loader.load_linear_group(names[2:], column_range=interval, k_alignment=64)
        packed = packed_dense.persist_linear(up, 4 if shard.world_size == 1 else 8)
    assert isinstance(packed, packed_dense.PackedMXFP8)
    assert torch.equal(_reference(up.weight.values, mxfp8.dense_scale_storage(up.weight.scale_mma)),
                       _reference(*unpack_mxfp8(packed)))
    return MLPWeights(up, down), MLPWeights(packed, down)


@pytest.mark.parametrize("rows,mode", [(1, "a16"), (8, "a16"), (16, "a16"), (8, "quantized"),
                                       (32, "a16"), (64, "a16")])
@torch.no_grad()
def test_checkpoint_shared_replay(checkpoint_shared, rows, mode, monkeypatch):
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components import packed_shared
    from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
    from hyperflare_recipes.components.mlp import PreparedMLP

    weights, packed = checkpoint_shared
    device = packed.gate_up.stored.device
    columns = weights.gate_up.out_features
    gen = torch.Generator(device=device).manual_seed(490)
    source = torch.randn((rows, 5120), device=device, dtype=torch.bfloat16, generator=gen)
    if mode == "a16":
        cfg = BlockscaledConfig(mode=mode, a16_backend="tc_gemv", tile_n=16, tile_k=64,
                                split_k=4, mma_warps=4, tc_gemv_dsmem=False)
        plan = blockscaled.plan
        monkeypatch.setattr(blockscaled, "plan", lambda query, **kw: plan(query, **{**kw, "override": cfg}))
    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint="shared-up", workload_schema="overlap",
                                    numerical_policy="mxfp8", compile_workers=2) as session:
        session.register_scratch(arena)

        def prepare(w, name):
            mlp = PreparedMLP(
                source, packed_shared.example(w, {}), source.new_empty(rows, columns),
                source.new_empty(rows, columns // 2), torch.empty_like(source), session=session,
                name=name, workspace=arena, activation_mode=mode, swiglu_limit=10.0, round_silu=False,
            )
            if w is packed:
                mlp.up_projection.packed_shared = packed.gate_up
            return mlp

        ref = prepare(weights, "ref").functional(session=session)
        mlp = prepare(packed, "packed")
        branch = ConcurrentSharedExpert(mlp, parallel_plans=(ref.up_projection.plan, ref.down_projection.plan),
                                        session=session, workspace=arena, defer_launch=rows <= 4)
        branch.functional(session=session)
        session.tune()
        direct = mode == "a16" and rows <= 16
        assert branch.scale_kinds[0] == (packed_shared.DIRECT if direct else packed_shared.EXPAND)
        assert branch.weights[0] is packed.gate_up.stored and branch.scales[0] is None
        assert mlp.up_projection.parts is None and mlp.up_projection.weight is packed.gate_up
        up, control = [source.new_empty((rows, columns)) for _ in range(2)]
        base, concurrent, serial = [torch.empty_like(source) for _ in range(3)]
        split, routed = torch.empty_like(source), torch.empty_like(source)
        route = torch.arange(rows - 1, -1, -1, device=device)

        def forward():
            control.copy_(ref.up_projection(source))
            up.copy_(mlp.up_projection(source))
            base.copy_(ref(source))
            serial.copy_(mlp(source))
            pending = branch.start(source)
            concurrent.copy_(branch.finish(pending, source))
            # Route to one ordinary MLP on the main stream while the shared
            # gate/up runs on the auxiliary stream. Preserve both results.
            pending = branch.start(source, launch_order=2)
            grouped = ref(source.index_select(0, route))
            routed.copy_(grouped.index_select(0, route))
            split.copy_(branch.finish(pending, routed, launch_order=2))

        run = compile_forward(forward)
        run()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            run()
        session.freeze()
        for _ in range(3):
            source.normal_(generator=gen)
            for out in (up, control, base, concurrent, serial, split, routed):
                out.fill_(float("nan"))
            graph.replay()
            for out, expected, bound in (
                (up, control, 0.003), (serial, base, 0.006), (concurrent, serial, 0.003),
                (split, serial, 0.003), (routed, base, 0.003),
            ):
                delta = out.float() - expected.float()
                assert torch.all(delta.norm(dim=1) < bound * expected.float().norm(dim=1)), delta.norm(dim=1)
        graph.reset()


@pytest.fixture(scope="module")
def checkpoint_qkv():
    from pathlib import Path

    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    from hyperflare_recipes.components import packed_dense
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    snapshot = os.environ.get("FLARE_TEST_DS41_CHECKPOINT")
    if snapshot is None:
        pytest.skip("requires DeepSeek V4.1 MXFP8 checkpoint")
    names = ("layers.38.attn.wq_a", "layers.38.attn.wkv")
    with DeepSeekWeightLoader(inspect_indexed_checkpoint(Path(snapshot)), torch.device("cuda:0"),
                              shard=TensorParallelShard(0, 1), prefixes=names) as loader:
        original = loader.load_linear_group(names, temporary=True)
        packed = packed_dense.persist_linear(original, 0)
        assert isinstance(packed, packed_dense.PackedMXFP8)
    return original, packed


@torch.no_grad()
def test_checkpoint_qkv_partials(checkpoint_qkv):
    """Probe every activation row, K slice and output column before RMSNorm."""
    from b12x.quantization import mxfp8

    original, packed = checkpoint_qkv
    device = packed.stored.device
    rhs = original.weight
    weight = _reference(rhs.values, mxfp8.dense_scale_storage(rhs.scale_mma)).view(torch.float32)
    assert torch.equal(weight.view(torch.int32), _reference(*unpack_mxfp8(packed)))
    for rows in (*range(1, 17), 17, 24, 32, 33, 48, 63, 64, 65, 127, 145):
        values = torch.zeros(rows, 5120, device=device)
        sm = torch.full((1, (rows + 127) // 128, 40, 32, 4, 4), 127, dtype=torch.uint8, device=device)
        control = torch.empty((5, rows, 1792), device=device)
        for s in range(5):
            for r in range(rows):
                col = 1024 * s + ((127 * r + 53 * rows + 89 * s) % 1024)
                exp = (s + r) % 7 - 3
                sm[0, r // 128, col // 128, r % 32, r // 32 % 4, col // 32 % 4] = 127 + exp
                values[r, col] = -1 if r % 2 else 1
                control[s, r] = weight[:, col] * (2.0 ** exp) * values[r, col]
        guarded = torch.full((5 * rows * 1792 + 64,), float("nan"), device=device)
        output = guarded[32:-32].view_as(control)
        torch.ops.flare.packed_qkv_out(values.to(torch.float8_e4m3fn), sm, packed.stored, output)
        assert torch.equal(output, control)
        assert guarded[:32].isnan().all() and guarded[-32:].isnan().all()
        assert not torch.equal(output.roll(1, 0), control)
    with pytest.raises(RuntimeError, match="invalid Q/KV partials"):
        torch.ops.flare.packed_qkv_out(values.to(torch.float8_e4m3fn), sm, packed.stored, output[:4])


@pytest.mark.parametrize("rows,swa", [(1, False), (8, True), (16, False), (16, True), (32, True)])
@torch.no_grad()
def test_checkpoint_qkv_replay(checkpoint_qkv, rows, swa):
    """Compare the five-way b12x projection through fused norm, rotation and cache update."""
    from b12x.quantization import mxfp8
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components import packed_dense
    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.components.mla_norm_quant import PreparedMLANormQuant
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DecodeFusionPolicy

    original, packed = checkpoint_qkv
    device = packed.stored.device
    arena = ScratchArena(device, overlap=True)
    gen = torch.Generator(device=device).manual_seed(572)
    source = torch.randn((rows, 5120), device=device, dtype=torch.bfloat16, generator=gen)
    affine = tuple(torch.randn(w, device=device, dtype=source.dtype, generator=gen) for w in (1280, 512))
    phi = torch.randn((rows, 32), device=device, generator=gen)
    angles = torch.cat((phi.cos(), phi.sin()), dim=1)
    _, rs, ms = mxfp8.dense_rows_storage_shapes(rows, 5120)
    bases = (source.to(torch.float8_e4m3fn), torch.full(rs, 127, device=device, dtype=torch.uint8),
             torch.full(ms, 127, device=device, dtype=torch.uint8))
    encoded = mxfp8.dense_rows_from_bases(*bases)
    slots = torch.arange(rows, device=device, dtype=torch.int64)
    caches = [torch.full((2, 128 * 528 + 64), 173, device=device, dtype=torch.uint8) for _ in range(2)]
    pins = (DecodeFusionPolicy().pin_small_qproj_plans() if rows <= 8
            else DecodeFusionPolicy().pin_mid_qkv_norm_plans(rows))
    with RecordedPreparationSession(device=device, checkpoint="qkv-down", workload_schema="encoded",
                                    numerical_policy="floor1e-4", compile_workers=2) as session:
        session.register_scratch(arena)
        projected = source.new_empty(rows, 1792)
        query = source.new_empty(rows, 1280)
        kv = source.new_empty(rows, 512)
        norm = PreparedMLANormQuant(
            projected, affine, query, kv, eps=1e-20, session=session, name="norm",
            release_dependents=True, plan_override=pins["norm"], fuse_kv_rope=True,
            split_angles=True, write_qbf=not swa, write_scale_rows=False,
        ).functional(session=session)

        def prepare(name, weight):
            return QuantizedProjection(
                source, weight, projected, session=session, name=name, workspace=arena,
                activation_mode="auto", encoded=encoded, rhs_prefetch_ready=True,
                allow_bf16_atomic_reduction=False, plan_override=pins["qkv_a"],
            ).functional(session=session)

        ref = prepare("ref", original)
        qkv = prepare("packed", packed_dense.linear_weight(*packed_dense._example(packed, {})))
        qkv.weight, qkv.parts, qkv.packed_qkv = None, (packed.stored, None, None), packed
        session.tune()
        for proj in (ref, qkv):
            assert norm.prepare_split_k_projection(
                proj, write_projected=not swa, write_qbf=not swa, fuse_kv_rope=True, split_angles=True,
                fuse_swa_write=swa, write_kv=not swa,
            )
        assert qkv.packed_qkv_direct
        outputs = [
            (torch.empty_like(projected), torch.empty_like(query), torch.empty_like(kv),
             *(torch.empty(shape, dtype=dtype, device=device) for shape, dtype in norm.layouts[2::2]))
            for _ in range(2)
        ]

        def forward():
            for index, proj in enumerate((ref, qkv)):
                raw, low, key, encoded_q = norm.project_and_normalize(
                    proj, source, bases, prequantized=True, angles=angles,
                    write_projected=not swa, write_qbf=not swa, write_kv=not swa,
                    swa_cache=caches[index] if swa else None, swa_slots=slots if swa else None,
                )
                out = outputs[index]
                if not swa:
                    out[0].copy_(raw)
                    out[1].copy_(low)
                    out[2].copy_(key)
                out[3].copy_(encoded_q[0])
                out[4].copy_(encoded_q[2])

        run = compile_forward(forward)
        run()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            run()
        session.freeze()
        for i in range(3):
            source.normal_(generator=gen)
            bases[0].copy_(source)
            bases[2].random_(124, 130, generator=gen)
            phi.normal_(generator=gen)
            angles.copy_(torch.cat((phi.cos(), phi.sin()), dim=1))
            slots.copy_(torch.arange(rows, device=device).flip(0) + i * rows)
            for j, out in enumerate(outputs):
                caches[j].fill_(173)
                for buf in out:
                    buf.view(torch.uint8).fill_(60 + j)
            graph.replay()
            for ref_buf, got in zip(outputs[0][3 if swa else 0:], outputs[1][3 if swa else 0:], strict=True):
                assert torch.equal(ref_buf.view(torch.uint8), got.view(torch.uint8))
            assert torch.equal(*caches)
            assert (caches[0][0] != 173).any().item() == swa
            assert (caches[0][1] == 173).all()
        graph.reset()


class PackedForward:
    def __init__(self, source, packed, output):
        self.source, self.packed, self.output = source, packed, output

    def __call__(self):
        from hyperflare_recipes.components.packed_dense import project_bf16

        values, _ = unpack_mxfp8(self.packed)
        project_bf16(self.source, self.packed, out=self.output[:-1])
        self.output[-1].copy_(values[:, 0].bfloat16())
        return self.output


@torch.no_grad()
def test_packed_projection_compiles_in_worker(tmp_path):
    """An export compiles its forwards in processes that never packed a matrix."""
    from ignition.preparation.compile_pool import CompilePool

    layout = LAYOUTS[3]
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(29)
    codes = torch.randint(64, 127, (layout.outputs, layout.inputs), generator=generator, device=device,
                          dtype=torch.uint8)
    scales = torch.full((codes.numel() // 32,), 117, device=device, dtype=torch.uint8)
    packed = pack_mxfp8(codes.view(torch.float8_e4m3fn), scales)
    source = torch.randn((4, layout.inputs), generator=generator, device=device, dtype=torch.bfloat16)
    forward = PackedForward(source, packed, torch.empty((5, layout.outputs), device=device, dtype=torch.bfloat16))
    expected = forward().clone()
    path = tmp_path / "packed.bin"
    with CompilePool(device, compile_workers=1) as pool:
        pool.submit(forward, path).result()
    with path.open("rb") as file:
        compiled = torch.compiler.load_compiled_function(file)
    forward.output.fill_(float("nan"))
    compiled(forward)
    assert torch.equal(forward.output, expected)


class SharedForward:
    def __init__(self, projection, source, output):
        self.projection, self.source, self.output = projection, source, output

    def __call__(self):
        self.output.copy_(self.projection(self.source))
        return self.output


@pytest.mark.parametrize("rows", [8, 32])
@torch.no_grad()
def test_shared_projection_compiles_in_worker(rows, tmp_path, monkeypatch):
    """Workers trace plan handles as symbols, for the direct kernel and for the expanded weights."""
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig
    from ignition.preparation.compile_pool import CompilePool
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components import packed_shared
    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.components.packed_dense import linear_weight

    layout = LAYOUTS[4]
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(31)
    codes = torch.randint(64, 127, (layout.outputs, layout.inputs), generator=generator, device=device,
                          dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.full((codes.numel() // 32,), 117, device=device, dtype=torch.uint8)
    packed = pack_mxfp8(codes, scales)
    source = torch.randn((rows, layout.inputs), generator=generator, device=device, dtype=torch.bfloat16)
    cfg = BlockscaledConfig(mode="a16", a16_backend="tc_gemv", tile_n=16, tile_k=64,
                            split_k=4, mma_warps=4, tc_gemv_dsmem=False)
    plan = blockscaled.plan
    monkeypatch.setattr(blockscaled, "plan", lambda query, **kw: plan(query, **{**kw, "override": cfg}))
    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint="shared-worker", workload_schema="projection",
                                    numerical_policy="mxfp8", compile_workers=2) as session:
        session.register_scratch(arena)

        def prepare(name):
            return QuantizedProjection(source, linear_weight(codes, scales), source.new_empty(rows, layout.outputs),
                                       session=session, name=name, workspace=arena, activation_mode="a16")

        control, projection = prepare("control"), prepare("packed")
        projection.packed_shared = packed
        control.functional(session=session)
        projection.functional(session=session)
        session.tune()
        session.freeze()
        assert projection.shared_kind == (packed_shared.DIRECT if rows <= 16 else packed_shared.EXPAND)
        forward = SharedForward(projection, source, source.new_empty(rows, layout.outputs))
        path = tmp_path / "shared.bin"
        with CompilePool(device, compile_workers=1) as pool:
            pool.submit(forward, path).result()
        with path.open("rb") as file:
            compiled = torch.compiler.load_compiled_function(file)
        forward.output.fill_(float("nan"))
        compiled(forward)
        expected = control(source).float()
        delta = forward.output.float() - expected
        assert torch.all(delta.norm(dim=1) < 0.003 * expected.norm(dim=1)), delta.norm(dim=1)
