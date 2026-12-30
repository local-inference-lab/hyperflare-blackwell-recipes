# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FP8 key pages and query scaling agree with independent arithmetic under replay."""

import os

import pytest
import torch
from b12x.attention.dsa_indexer.reference import unpack_index_k_cache_reference

from hyperflare_recipes.components.fp8_indexer import PreparedFP8Indexer
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                              reason="requires an assigned CUDA device")


@pytest.mark.parametrize("mode,rows", [("decode", 4), ("prefill", 513), ("prefill", 4096)])
@torch.no_grad()
def test_rotated_fp8_selection_preserves_cache_and_replay_storage(mode, rows):
    device = torch.device("cuda", 0)
    torch.manual_seed(2513 + rows)
    heads, records = 64, 1024
    query = torch.randn((rows, heads, 128), device=device, dtype=torch.bfloat16)
    weights = torch.randn((rows, heads), device=device, dtype=torch.bfloat16)
    keys = torch.randn((records, 128), device=device, dtype=torch.bfloat16)
    slots = torch.arange(records, device=device, dtype=torch.int64)
    cache = torch.zeros((records // 64, 64 * 132), device=device, dtype=torch.uint8)
    table = torch.arange(records // 64 - 1, -1, -1, device=device, dtype=torch.int32)[None].expand(rows, -1)
    lengths = torch.full((rows,), records, device=device, dtype=torch.int32)
    lengths[0] = 0
    width = torch.tensor([records], device=device, dtype=torch.int32)
    output = torch.empty((rows, 512), device=device, dtype=torch.int32)
    arena, examples = ScratchArena(device), {}
    def rotated_quantized(value):
        rotated = value.float()
        stride = 1
        while stride < 128:
            pairs = rotated.reshape(*rotated.shape[:-1], -1, 2, stride)
            rotated = torch.stack((pairs[..., 0, :] + pairs[..., 1, :],
                                   pairs[..., 0, :] - pairs[..., 1, :]), dim=-2).reshape_as(rotated)
            stride *= 2
        rotated = (rotated * 128**-0.5).bfloat16().float()
        scale = torch.exp2(torch.ceil(torch.log2(rotated.abs().amax(-1).clamp_min(1e-4) / 448)))
        quantized = (rotated / scale[..., None]).to(torch.float8_e4m3fn)
        return quantized.float(), scale

    with RecordedPreparationSession(device=device, checkpoint="fp8-index-component",
            workload_schema="fp8-rotated-index-v1", numerical_policy="power-of-two") as session:
        session.register_scratch(arena)
        indexer = PreparedFP8Indexer(query, weights, cache, table, lengths, width, output,
            mode=mode, session=session, name="index", workspace=arena,
            examples=examples, example_role="attention.indexer", prefill_records_per_call=131072)
        repeated = PreparedFP8Indexer(query, weights, cache, table, lengths, width, output,
            mode=mode, session=session, name="repeated", workspace=arena,
            examples=examples, example_role="attention.indexer", prefill_records_per_call=131072)
        for name in ("quantized", "scales", "scaled_weights", "packed_pages"):
            assert getattr(indexer, name) is getattr(repeated, name)
        assert indexer.scales is not indexer.scaled_weights
        quantized = torch.empty_like(indexer.quantized)
        scaled_weights = torch.empty_like(indexer.scaled_weights)
        indexer.functional(session=session)
        repeated.functional(session=session)
        session.tune()
        examples.clear()
        arena.release_preparation()

        def forward():
            indexer.write_keys(keys, slots)
            selected, local_quantized, local_scaled = indexer._run(query, weights, table, lengths, width)
            output.copy_(selected)
            quantized.copy_(local_quantized)
            scaled_weights.copy_(local_scaled)

        compiled = compile_forward(forward)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        for key in ("allocation.all.allocated", "allocation.all.freed",
                    "segment.all.allocated", "segment.all.freed"):
            assert before[key] == after[key]
        expected_k, key_scale = rotated_quantized(keys)
        actual_k = unpack_index_k_cache_reference(cache, num_tokens=records)
        torch.testing.assert_close(actual_k.float(), expected_k * key_scale[:, None], rtol=0, atol=0)
        expected_q, query_scale = rotated_quantized(query)
        torch.testing.assert_close(quantized.float(), expected_q, rtol=0, atol=0)
        torch.testing.assert_close(scaled_weights,
            weights.float() * query_scale * (128 * heads)**-0.5, rtol=2e-6, atol=1e-7)
        permuted = actual_k.view(-1, 64, 128).flip(0).flatten(0, 1).float()
        scores = torch.einsum("rhd,kd->rhk", expected_q[1:4], permuted).relu()
        scores = (scores * scaled_weights[1:4, :, None]).sum(1)
        selected = scores.gather(1, output[1:4].long())
        cutoff = scores.topk(512, dim=1).values[:, -1]
        assert (selected.amin(1) >= cutoff - 0.001).all()
        assert (output[0] == -1).all()
        saved = cache.clone()
        slots.fill_(-1)
        keys.normal_()
        graph.replay()
        torch.testing.assert_close(cache, saved, rtol=0, atol=0)
        graph.reset()


@pytest.mark.parametrize("hadamard", [False, True])
@pytest.mark.parametrize("power_of_two", [False, True])
@pytest.mark.parametrize("write_out", [False, True])
@torch.no_grad()
def test_norm_and_write_fp8_index_keys_compiled_and_cudagraph_parity_cuda(
    hadamard, power_of_two, write_out
):
    from hyperflare_recipes.components.fp8_indexer import (
        norm_and_write_fp8_index_keys,
        write_fp8_index_keys,
    )

    device = torch.device("cuda", 0)
    torch.manual_seed(4201 + int(hadamard) * 10 + int(power_of_two) * 2 + int(write_out))
    rows = 32
    raw_keys = torch.randn((rows, 128), device=device, dtype=torch.bfloat16)
    raw_keys_saved = raw_keys.clone()
    weight = torch.randn((128,), device=device, dtype=torch.bfloat16)
    bias = torch.randn((128,), device=device, dtype=torch.bfloat16)
    slots = torch.arange(rows, device=device, dtype=torch.int64)
    slots[3] = -1
    slots[19] = -1

    cache_eager = torch.full((2, 64 * 132), 0x5A, device=device, dtype=torch.uint8)
    cache_compiled = cache_eager.clone()
    cache_graph = cache_eager.clone()
    out_eager = torch.full_like(raw_keys, float("nan")) if write_out else None
    out_compiled = torch.full_like(raw_keys, float("nan")) if write_out else None
    out_graph = torch.full_like(raw_keys, float("nan")) if write_out else None

    norm_and_write_fp8_index_keys(
        raw_keys, weight, bias, 1e-6, slots, cache_eager,
        hadamard=hadamard, power_of_two=power_of_two, out=out_eager,
    )
    torch.testing.assert_close(raw_keys, raw_keys_saved, rtol=0, atol=0)

    def _run_compiled(rk, w, b, sl, c, o):
        norm_and_write_fp8_index_keys(
            rk, w, b, 1e-6, sl, c, hadamard=hadamard, power_of_two=power_of_two, out=o
        )
        return c

    compiled_fn = torch.compile(_run_compiled, fullgraph=True)
    compiled_fn(raw_keys, weight, bias, slots, cache_compiled, out_compiled)
    torch.testing.assert_close(raw_keys, raw_keys_saved, rtol=0, atol=0)

    # Inactive slots (-1) and unused pages must remain bitwise untouched.
    for inactive in (3, 19):
        k_off = inactive * 128
        s_off = 64 * 128 + inactive * 4
        assert (cache_compiled[0, k_off : k_off + 128] == 0x5A).all()
        assert (cache_compiled[0, s_off : s_off + 4] == 0x5A).all()
    assert (cache_compiled[1] == 0x5A).all()

    live_mask = slots >= 0
    unpacked_eager = unpack_index_k_cache_reference(cache_eager, num_tokens=rows)[live_mask].float()
    unpacked_compiled = unpack_index_k_cache_reference(cache_compiled, num_tokens=rows)[live_mask].float()
    scales_eager = cache_eager[0, 64 * 128 : 64 * 128 + rows * 4].view(torch.float32)[live_mask]
    scales_compiled = cache_compiled[0, 64 * 128 : 64 * 128 + rows * 4].view(torch.float32)[live_mask]
    torch.testing.assert_close(scales_compiled, scales_eager, rtol=1e-4, atol=1e-5)
    # Allow at most 1 FP8 E4M3 rounding step when TorchInductor's Triton compilation differs
    # from eager on a BF16 LayerNorm rounding boundary before FWHT.
    torch.testing.assert_close(unpacked_compiled, unpacked_eager, rtol=1e-1, atol=2e-2)
    if write_out:
        torch.testing.assert_close(out_compiled, out_eager, rtol=0, atol=0)

    def _graph_fwd():
        norm_and_write_fp8_index_keys(
            raw_keys, weight, bias, 1e-6, slots, cache_graph,
            hadamard=hadamard, power_of_two=power_of_two, out=out_graph,
        )

    fwd_compiled = compile_forward(_graph_fwd)
    fwd_compiled()
    cache_fwd_ref = cache_graph.clone()
    torch.testing.assert_close(cache_fwd_ref, cache_eager, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            fwd_compiled()
        cache_graph.fill_(0x5A)
        if out_graph is not None:
            out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(cache_graph, cache_fwd_ref, rtol=0, atol=0)
        if write_out:
            torch.testing.assert_close(out_graph, out_eager, rtol=0, atol=0)
    finally:
        graph.reset()

    # Verify write_fp8_index_keys under fullgraph torch.compile matches eager bitwise.
    cache_w_eager = torch.full((2, 64 * 132), 0x3C, device=device, dtype=torch.uint8)
    cache_w_compiled = cache_w_eager.clone()
    write_fp8_index_keys(raw_keys, slots, cache_w_eager, hadamard=hadamard, power_of_two=power_of_two)

    compiled_write = torch.compile(
        lambda k, sl, c: write_fp8_index_keys(k, sl, c, hadamard=hadamard, power_of_two=power_of_two),
        fullgraph=True,
    )
    compiled_write(raw_keys, slots, cache_w_compiled)
    torch.testing.assert_close(cache_w_compiled, cache_w_eager, rtol=0, atol=0)


@pytest.mark.parametrize("write_qbf", [False, True])
@pytest.mark.parametrize("with_angles", [False, True])
@torch.no_grad()
def test_mla_norm_quantize_swa_mxfp8_compiled_and_cudagraph_parity_cuda(write_qbf, with_angles):
    from hyperflare_recipes.recipes.deepseek41.attention import mla_norm_quantize_swa_mxfp8

    device = torch.device("cuda", 0)
    torch.manual_seed(5301 + int(write_qbf) * 4 + int(with_angles))
    rows = 16
    projected = torch.randn((rows, 1280 + 512), device=device, dtype=torch.bfloat16)
    projected_saved = projected.clone()
    qw = torch.randn((1280,), device=device, dtype=torch.bfloat16)
    kw = torch.randn((512,), device=device, dtype=torch.bfloat16)
    angles = torch.randn((rows, 64), device=device, dtype=torch.float32) if with_angles else None

    q_eager, swa_eager, bases_eager = mla_norm_quantize_swa_mxfp8(
        projected, qw, kw, angles, eps=1e-6, write_qbf=write_qbf, write_scale_rows=False
    )
    torch.testing.assert_close(projected, projected_saved, rtol=0, atol=0)

    compiled_fn = torch.compile(
        lambda p, q_w, k_w, ang: mla_norm_quantize_swa_mxfp8(
            p, q_w, k_w, ang, eps=1e-6, write_qbf=write_qbf, write_scale_rows=False
        ),
        fullgraph=True,
    )
    q_comp, swa_comp, bases_comp = compiled_fn(projected, qw, kw, angles)
    torch.testing.assert_close(projected, projected_saved, rtol=0, atol=0)
    torch.testing.assert_close(swa_comp, swa_eager, rtol=0, atol=0)
    torch.testing.assert_close(bases_comp[0].view(torch.uint8), bases_eager[0].view(torch.uint8), rtol=0, atol=0)
    # scale_mma_base is padded to 128 rows via torch.empty; compare the live rows 0..rows-1.
    torch.testing.assert_close(
        bases_comp[2][:, :, :, :rows, 0, :],
        bases_eager[2][:, :, :, :rows, 0, :],
        rtol=0,
        atol=0,
    )
    if write_qbf:
        torch.testing.assert_close(q_comp, q_eager, rtol=0, atol=0)

    swa_out = torch.zeros_like(swa_eager)
    vals_out = torch.zeros_like(bases_eager[0].view(torch.uint8))
    smma_out = torch.zeros_like(bases_eager[2])
    q_out = torch.full_like(q_eager, float("nan")) if write_qbf else None

    def _graph_fwd():
        q_res, swa_res, bases_res = mla_norm_quantize_swa_mxfp8(
            projected, qw, kw, angles, eps=1e-6, write_qbf=write_qbf, write_scale_rows=False
        )
        swa_out.copy_(swa_res)
        vals_out.copy_(bases_res[0].view(torch.uint8))
        smma_out.copy_(bases_res[2])
        if q_out is not None:
            q_out.copy_(q_res)

    fwd_compiled = compile_forward(_graph_fwd)
    fwd_compiled()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            fwd_compiled()
        swa_out.fill_(0xFF)
        vals_out.fill_(0xFF)
        smma_out.fill_(0xFF)
        if q_out is not None:
            q_out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(projected, projected_saved, rtol=0, atol=0)
        torch.testing.assert_close(swa_out, swa_eager, rtol=0, atol=0)
        torch.testing.assert_close(vals_out, bases_eager[0].view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(
            smma_out[:, :, :, :rows, 0, :],
            bases_eager[2][:, :, :, :rows, 0, :],
            rtol=0,
            atol=0,
        )
        if q_out is not None:
            torch.testing.assert_close(q_out, q_eager, rtol=0, atol=0)
    finally:
        graph.reset()
