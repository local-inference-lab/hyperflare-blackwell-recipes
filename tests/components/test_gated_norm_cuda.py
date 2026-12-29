# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused sigmoid-gated RMSNorm against the canonical FP32 computation."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="requires an explicitly assigned CUDA device")


@pytest.mark.parametrize("heads", [16, 32])
def test_gated_norm_matches_canonical_math_and_zeroes_inactive_rows(heads):
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm

    generator = torch.Generator(device="cuda").manual_seed(heads)
    rows, dim = 300, 128
    hidden, gate = (torch.randn((rows, heads, dim), generator=generator, device="cuda").bfloat16() for _ in range(2))
    weight = torch.randn(dim, generator=generator, device="cuda").bfloat16()
    hidden[260:] = float("nan")
    output = torch.full_like(hidden, float("nan"))
    PreparedGatedRMSNorm(hidden, gate, weight, output, torch.tensor([250], dtype=torch.int32, device="cuda"),
                         eps=1e-6)()
    x = hidden[:250].float()
    expected = weight.float() * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)) * torch.sigmoid(gate[:250].float())
    # One BF16 ulp of rounding difference is allowed at any magnitude.
    torch.testing.assert_close(output[:250], expected.bfloat16(), rtol=2**-7, atol=4e-3)
    assert (output[:250] == expected.bfloat16()).float().mean() > 0.999
    assert not output[250:].any()


@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_rounded_gated_norm_matches_a_bf16_module_with_a_strided_gate(activation, weight_dtype):
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm

    generator = torch.Generator(device="cuda").manual_seed(48)
    rows, heads, dim = 300, 48, 128
    hidden = torch.randn((rows, heads, dim), generator=generator, device="cuda").bfloat16()
    packed = torch.randn((rows, 16384), generator=generator, device="cuda").bfloat16()
    gate = packed[:, 10240:].view(rows, heads, dim)
    weight = (1 + 0.3 * torch.randn(dim, generator=generator, device="cuda")).to(weight_dtype)
    output = torch.full_like(hidden, float("nan"))
    PreparedGatedRMSNorm(hidden, gate, weight, output, torch.tensor([250], dtype=torch.int32, device="cuda"),
                         eps=1e-6, round_normalized=True, activation=activation)()
    # Qwen's RMSNormGated: normalize in FP32, round to the BF16 input dtype, weight, then gate in FP32.
    x = hidden[:250].float()
    weighted = weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)).bfloat16()
    g = gate[:250].float()
    expected = (weighted * (g * torch.sigmoid(g) if activation == "silu" else torch.sigmoid(g))).bfloat16()
    # The rounded intermediate can carry one ulp into the weighted product: allow two.
    torch.testing.assert_close(output[:250], expected, rtol=2**-6, atol=4e-3)
    assert (output[:250] == expected).float().mean() > 0.9999
    assert not output[250:].any()


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_prepared_gate_before_grouped_norm_graph(weight_dtype):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm

    torch.manual_seed(38)
    rows, groups, dim = 33, 8, 1024
    hidden = torch.randn((rows, groups, dim), device="cuda", dtype=torch.bfloat16)
    packed = torch.randn((rows, 18560), device="cuda", dtype=torch.bfloat16)
    gate = packed[:, :groups * dim].view(rows, groups, dim)
    weight = torch.randn((groups, dim), device="cuda", dtype=weight_dtype)
    output = torch.empty_like(hidden)
    live = torch.tensor([31], device="cuda", dtype=torch.int32)
    with PreparationSession(device="cuda:0", autotune=True) as session:
        norm = PreparedGatedRMSNorm(hidden, gate, weight, output, live, eps=1e-5,
            activation="silu", norm_before_gate=False, session=session, name="mamba.norm")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            norm()
        allocated = torch.cuda.memory_allocated()
        for count in (31, 1, 0, 33):
            hidden.normal_()
            live.fill_(count)
            graph.replay()
            x = hidden[:count].float() * torch.nn.functional.silu(gate[:count].float())
            expected = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * weight.float()).bfloat16()
            torch.testing.assert_close(output[:count], expected, rtol=2**-7, atol=.004)
            assert not output[count:].any()
            del x, expected
            assert torch.cuda.memory_allocated() == allocated


@pytest.mark.parametrize("encoded_only", [False, True])
def test_gated_norm_mxfp8_prefill_graph_live_rows_and_storage(encoded_only):
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm

    torch.manual_seed(0)
    rows, heads, dim = 4096, 48, 128
    hidden = torch.randn((rows, heads, dim), device="cuda", dtype=torch.bfloat16)
    packed = torch.randn((rows, 16384), device="cuda", dtype=torch.bfloat16)
    gate = packed[:, 10240:].view(rows, heads, dim)
    weight = torch.ones(dim, device="cuda", dtype=torch.float32)
    output = torch.empty_like(hidden)
    live = torch.tensor([rows], device="cuda", dtype=torch.int32)
    bases = tuple(torch.zeros(shape, dtype=dtype, device="cuda") for shape, dtype in zip(
        mxfp8.dense_rows_storage_shapes(rows, heads * dim),
        (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True))
    encoded = mxfp8.dense_rows_from_bases(*bases)
    output.fill_(17)
    norm = PreparedGatedRMSNorm(hidden, gate, weight, None if encoded_only else output, live, eps=1e-6,
        round_normalized=True, activation="silu", encoded=encoded)
    norm()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        norm()
    graph.replay()
    torch.cuda.synchronize()
    prior = encoded.values.clone()
    hidden.normal_()
    graph.replay()
    torch.cuda.synchronize()
    assert not torch.equal(prior.view(torch.uint8), encoded.values.view(torch.uint8))
    assert torch.isfinite(encoded.values.float()).all()
    del prior
    allocated = torch.cuda.memory_allocated()
    for count in (rows // 2, 0, rows):
        live.fill_(count)
        graph.replay()
        torch.cuda.synchronize()
        if encoded_only:
            assert (output == 17).all()
        else:
            assert not output[count:].any()
        assert not encoded.values.view(torch.uint8)[count:].any()
        assert (encoded.scale_rows.view(torch.uint8).reshape(rows, -1)[count:] == 127).all()
        assert torch.cuda.memory_allocated() == allocated


def test_gdn_mxfp8_encodings_reuse_storage_across_captured_prefill_shapes():
    from hyperflare_recipes.components.gated_delta import GDNScratch
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
    from b12x.quantization import mxfp8

    scratch = GDNScratch.allocate(4096, torch.device("cuda:0"))
    shared_bases = tuple(torch.zeros(shape, dtype=dtype, device="cuda:0")
                         for shape, dtype in zip(mxfp8.dense_rows_storage_shapes(4096, 48 * 128),
                             (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True))
    shared_bases[1].fill_(127)
    shared_bases[2].fill_(127)
    weight = torch.ones(128, dtype=torch.float32, device="cuda:0")
    live = torch.zeros(1, dtype=torch.int32, device="cuda:0")
    graphs, outputs = [], []
    for rows in (4096, 129, 1):
        view = scratch.rows(rows)
        hidden, gate = view.recurrence.view(rows, 48, 128), view.z.view(rows, 48, 128)
        independent = view.mxfp8_output
        shapes = mxfp8.dense_rows_storage_shapes(rows, 48 * 128)
        shared = mxfp8.dense_rows_from_bases(*(base.reshape(-1)[:torch.Size(shape).numel()].view(shape)
            for base, shape in zip(shared_bases, shapes, strict=True)))
        norms = [PreparedGatedRMSNorm(hidden, gate, weight, None, live, eps=1e-6,
            round_normalized=True, activation="silu", encoded=encoded)
            for encoded in (independent, shared)]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for norm in norms:
                norm()
        graphs.append(graph)
        outputs.append((independent, shared))
    assert len({shared.values.data_ptr() for _, shared in outputs}) == 1
    for index in (0, 2, 1, 0, 1, 2):
        for tensor in shared_bases:
            tensor.fill_(255 if tensor.dtype == torch.uint8 else 0)
        rows = outputs[index][0].values.shape[0]
        live.fill_(max(0, rows - 1))
        scratch.recurrence.normal_()
        scratch.projected_qkvz.normal_()
        allocated = torch.cuda.memory_allocated()
        graphs[index].replay()
        torch.cuda.synchronize()
        independent, shared = outputs[index]
        assert torch.equal(shared.values.view(torch.uint8), independent.values.view(torch.uint8))
        assert torch.equal(shared.scale_rows, independent.scale_rows)
        def mma_rows(encoded):
            return encoded.scale_mma.permute(2, 1, 0, 4, 3, 5).reshape(-1, 192)[:rows]
        assert torch.equal(mma_rows(shared), mma_rows(independent))
        assert torch.cuda.memory_allocated() == allocated


def test_functional_gated_norm_replay_uses_runtime_live_count():
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
    from ignition.preparation.compilation import compile_forward

    rows, heads, dim = 4, 4, 128
    hidden = torch.randn((rows, heads, dim), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(hidden)
    weight = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
    template_live = torch.zeros(1, dtype=torch.int32, device="cuda")
    runtime_live = torch.zeros_like(template_live)
    expected = torch.empty_like(hidden)
    actual = torch.empty_like(hidden)
    reference = PreparedGatedRMSNorm(hidden, gate, weight, expected, runtime_live,
                                      eps=1e-6, round_normalized=True, activation="silu")
    norm = PreparedGatedRMSNorm(hidden, gate, weight, torch.empty_like(hidden), template_live,
                               eps=1e-6, round_normalized=True, activation="silu").functional(dynamic_live=True)
    assert norm.live is None
    forward = compile_forward(lambda: actual.copy_(norm(hidden, gate, live=runtime_live)))
    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for count in (4, 1, 0, 3):
        runtime_live.fill_(count)
        graph.replay()
        reference()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not actual[count:].any()


def test_gated_norm_ignores_nan_in_inactive_rows():
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
    from b12x.quantization import mxfp8

    rows, heads, dim = 128, 4, 128
    hidden = torch.randn((rows, heads, dim), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(hidden)
    weight = torch.randn(dim, device="cuda", dtype=torch.float32)
    live = torch.tensor([64], dtype=torch.int32, device="cuda")
    hidden[64:] = float("nan")
    gate[64:] = float("inf")

    out = torch.empty_like(hidden)
    norm = PreparedGatedRMSNorm(hidden, gate, weight, out, live, eps=1e-6, round_normalized=True, activation="silu")
    norm()
    assert torch.isfinite(out).all()
    assert not out[64:].any()

    shapes = mxfp8.dense_rows_storage_shapes(rows, heads * dim)
    bases = (
        torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device="cuda"),
        torch.full(shapes[1], 255, dtype=torch.uint8, device="cuda"),
        torch.full(shapes[2], 255, dtype=torch.uint8, device="cuda"),
    )
    encoded = mxfp8.dense_rows_from_bases(*bases)
    norm_enc = PreparedGatedRMSNorm(
        hidden, gate, weight, None, live, eps=1e-6, round_normalized=True, activation="silu", encoded=encoded
    )
    norm_enc()
    assert torch.isfinite(encoded.values.float()).all()
    assert not encoded.values.view(torch.uint8)[64:].any()
    assert (encoded.scale_rows.view(torch.uint8).reshape(rows, -1)[64:] == 127).all()
    assert (bases[2] != 255).all()


@pytest.mark.parametrize(("rows", "heads"), [(1, 6), (1, 10), (1, 12), (8, 20), (32, 24), (256, 6), (256, 10), (256, 40)])
def test_gated_norm_dim64_adaptive_tiling_and_mxfp8_exact_boundaries(rows, heads):
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm

    torch.manual_seed(rows * 100 + heads)
    dim = 64
    hidden = torch.randn((rows, heads, dim), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(hidden)
    weight = torch.ones((heads, dim), device="cuda", dtype=torch.bfloat16)
    live = torch.tensor([rows], dtype=torch.int32, device="cuda")

    # Force a zero block and exact power-of-two amax (448 * 2^k) on row 0 via weight scaling.
    hidden[0, 0, :32] = 0.0
    hidden[0, 0, 32:] = 1.0
    gate[0, 0, 32:] = 10.0
    weight[0, 32:] = 448.0 / (2.0**0.5)

    out_bf16 = torch.empty_like(hidden)
    shapes = mxfp8.dense_rows_storage_shapes(rows, heads * dim)
    bases = tuple(
        torch.zeros(shape, dtype=dtype, device="cuda")
        for shape, dtype in zip(shapes, (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True)
    )
    encoded = mxfp8.dense_rows_from_bases(*bases)

    norm = PreparedGatedRMSNorm(
        hidden, gate, weight, out_bf16, live,
        eps=1e-5, round_normalized=False, activation="silu", norm_before_gate=False, encoded=encoded,
    )
    norm()
    torch.cuda.synchronize()

    ref_bases = tuple(
        torch.zeros(shape, dtype=dtype, device="cuda")
        for shape, dtype in zip(shapes, (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True)
    )
    ref_encoded = mxfp8.dense_rows_from_bases(*ref_bases)
    plan = mxfp8.plan(
        mxfp8.query_from_call(
            out_bf16.view(rows, heads * dim),
            ref_encoded.values,
            ref_encoded.scale_rows,
            ref_encoded.scale_mma,
        )
    )
    mxfp8.quantize_dense_rows(out_bf16.view(rows, heads * dim), *ref_bases, plan=plan)
    torch.cuda.synchronize()

    assert torch.equal(encoded.values.view(torch.uint8), ref_encoded.values.view(torch.uint8))
    assert torch.equal(encoded.scale_rows.view(torch.uint8), ref_encoded.scale_rows.view(torch.uint8))
    groups = heads * dim // 32
    got_mma = encoded.scale_mma.view(torch.uint8).permute(2, 1, 0, 4, 3, 5).reshape(-1, groups)[:rows]
    ref_mma = ref_encoded.scale_mma.view(torch.uint8).permute(2, 1, 0, 4, 3, 5).reshape(-1, groups)[:rows]
    assert torch.equal(got_mma, ref_mma)


def test_gated_norm_mxfp8_propagates_live_row_nans():
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm

    rows, heads, dim = 16, 4, 64
    torch.manual_seed(7)
    hidden = torch.randn((rows, heads, dim), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(hidden)
    weight = torch.ones((heads, dim), device="cuda", dtype=torch.bfloat16)
    live = torch.tensor([8], dtype=torch.int32, device="cuda")

    # Inject a single NaN in a live gate lane (row 0, head 0, lane 5) and a live hidden NaN (row 1, head 1).
    gate[0, 0, 5] = float("nan")
    hidden[1, 1, 0] = float("nan")
    # Inactive row NaNs must remain zeroed.
    hidden[8:] = float("nan")
    gate[8:] = float("nan")

    shapes = mxfp8.dense_rows_storage_shapes(rows, heads * dim)
    bases = tuple(
        torch.zeros(shape, dtype=dtype, device="cuda")
        for shape, dtype in zip(shapes, (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True)
    )
    encoded = mxfp8.dense_rows_from_bases(*bases)
    norm = PreparedGatedRMSNorm(
        hidden, gate, weight, None, live,
        eps=1e-5, round_normalized=False, activation="silu", norm_before_gate=True, encoded=encoded,
    )
    norm()
    torch.cuda.synchronize()

    vals_u8 = encoded.values.view(torch.uint8).view(rows, heads, dim)
    # E4M3 NaN encoding is 0x7F (or 0xFF with sign bit); check via float conversion.
    vals_f32 = encoded.values.float().view(rows, heads, dim)
    assert torch.isnan(vals_f32[0, 0, 5])
    assert torch.isfinite(vals_f32[0, 0, :5]).all()
    assert torch.isfinite(vals_f32[0, 0, 6:]).all()
    assert torch.isnan(vals_f32[1, 1]).all()
    assert torch.isfinite(vals_f32[2:8]).all()
    assert not vals_u8[8:].any()
