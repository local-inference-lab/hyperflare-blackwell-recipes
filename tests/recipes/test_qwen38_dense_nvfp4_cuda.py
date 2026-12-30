# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 dense Qwen attention parity across a shared NVFP4 page history."""

from functools import partial
import os

import pytest
import torch

from hyperflare_recipes.components.mixed_batch import mixed_token_capacity
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig, PAGE_TOKENS
from hyperflare_recipes.recipes.qwen38_dense.decoder import FullAttention, rotary_embeddings
from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool
from hyperflare_recipes.recipes.qwen38_dense.weights import ModelWeights
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from tests.components.test_paged_nvfp4_cuda import _dequantize_nvfp4_4o6k, _sdpa_reference

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned SM120/SM121 GPU")


def _weights(device, packing):
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

    config = Qwen3_5TextConfig(hidden_size=512, num_hidden_layers=1, layer_types=["full_attention"],
                              num_attention_heads=24, num_key_value_heads=4, head_dim=256)
    module = Qwen3_5Attention(config, layer_idx=0).to(device=device, dtype=torch.bfloat16).eval()
    module.requires_grad_(False)
    module.q_norm.weight.normal_(-0.75, 0.05)
    module.k_norm.weight.normal_(0, 0.2)
    weights = {name: getattr(module, name).weight for name in ("q_proj", "k_proj", "v_proj", "o_proj")}
    if packing != "separate":
        rows = [weights.pop("k_proj"), weights.pop("v_proj")]
        if packing == "qgkv":
            query, gate = weights.pop("q_proj").view(24, 2, 256, config.hidden_size).unbind(1)
            rows = [query.flatten(0, 1), gate.flatten(0, 1), *rows]
        weights[packing + "_proj"] = quantize_bf16_linear_as_mxfp8(torch.cat(rows))
    return ModelWeights(ModelConfig(config.to_dict(), {}, kv_cache_dtype="nvfp4"), module,
                        {"layers.0.self_attn." + k: v for k, v in weights.items()}, None, 0)


def _forward(layer, source, metadata, angles, output):
    result, _ = layer(source, angles, metadata=metadata)
    output.copy_(result)


def _check_reference(layer, source, angles, output, planes, before, table, starts, counts):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    # Compare identical projection arithmetic, but normalize, rotate, read the
    # quantized history, apply the causal mask and gate independently.
    projected = {name: layer.projections[name](source) for name in layer.input_projections}
    if layer.packed:
        query, gate, key, value = projected["qgkv_proj"].split((6144, 6144, 1024, 1024), dim=1)
        query, gate = query.view(-1, 24, 256), gate.view(-1, 24, 256)
    else:
        query, gate = projected["q_proj"].view(-1, 24, 512).chunk(2, dim=2)
        if "kv_proj" in projected:
            key, value = projected["kv_proj"].chunk(2, dim=1)
        else:
            key, value = projected["k_proj"], projected["v_proj"]
    query, key = apply_rotary_pos_emb(layer.canonical.q_norm(query), layer.canonical.k_norm(key.view(-1, 4, 256)), *angles)
    value = value.view(-1, 4, 256)
    keys = _dequantize_nvfp4_4o6k(*planes[:2])
    values = _dequantize_nvfp4_4o6k(*planes[2:])
    changed = torch.zeros(keys.shape[:2], device=source.device, dtype=torch.bool)
    offset = 0
    for pages, start, count in zip(table, starts, counts, strict=True):
        if not count:
            continue
        live = slice(offset, offset + count)
        positions = torch.arange(start, start + count, device=source.device)
        changed[pages[positions // PAGE_TOKENS], positions % PAGE_TOKENS] = True
        k = keys[pages].flatten(0, 1)[:start + count]
        v = values[pages].flatten(0, 1)[:start + count]
        for actual, expected in ((k[start:], key[live]), (v[start:], value[live])):
            cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.float().flatten(), dim=0)
            assert cosine > 0.990, cosine
        attended = _sdpa_reference(query[live], k, v, start=start).bfloat16()
        expected = layer.canonical.o_proj((attended * gate[live].sigmoid()).flatten(1)).float()
        error = (output[live].float() - expected).norm() / expected.norm().clamp_min(1e-6)
        assert error < (0.005 if layer.attention.decode else 0.04), error
        offset += count
    for actual, initial in zip(planes, before, strict=True):
        assert torch.equal(actual[~changed], initial[~changed])


def _poison_graph(pool, stream, device):
    # Reacquire disposable allocations through the graph pool, never through
    # raw addresses. Persistent inputs, outputs and KV live outside this pool.
    blocks = {b["address"]: b["size"] for segment in torch.cuda.memory_snapshot(pool, include_traces=False)
              for b in segment["blocks"] if b["state"] == "inactive" and b["size"] > 1 << 20}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool, stream=stream):
        scratch = [torch.empty(n, dtype=torch.uint8, device=device).fill_(0xA5)
                   for n in sorted(blocks.values(), reverse=True)]
    assert any(t.data_ptr() in blocks for t in scratch), "no compiled graph scratch reused"
    return graph


@pytest.mark.parametrize("packing", ["separate", "kv", "qgkv"])
@torch.no_grad()
def test_dense_nvfp4_compiled_attention_transitions(packing):
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("Qwen dense NVFP4 target KV requires SM120 or SM121")
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(375)
        weights = _weights(device, packing)
    rng = torch.Generator(device=device).manual_seed(256)
    table = torch.arange(16, dtype=torch.int32, device=device).view(4, 4).T.contiguous()
    cache = ContinuationPool.for_model(weights.config, 5, 16, device)
    planes = cache.attention(0, weights.config)
    inv = 1.0 / (1e7 ** (torch.arange(0, 64, 2, device=device).float() / 64))
    shapes = {"prefill": (256, 128), "extend": (mixed_token_capacity(4, 1, 128), 128),
              "verify": (9, 8), "decode": (4, 1)}
    stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()
    with RecordedPreparationSession(device=device, checkpoint=f"qwen-dense-{packing}",
            workload_schema="nvfp4-gqa-24-4-256", numerical_policy="auto", autotune_effort="off") as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        cases = {}
        for mode, (capacity, width) in shapes.items():
            metadata = Metadata.allocate(capacity, 4, 4, device, max_query_tokens=width)
            source = torch.zeros((capacity, weights.config.hidden), dtype=torch.bfloat16, device=device)
            layer = FullAttention(weights.tree, weights, source, metadata, cache, 0, mode=mode,
                                  session=session, workspace=arena, name=mode, buffers={})
            assert layer.query_dtype == torch.bfloat16 and layer.output_gate is not None
            cases[mode] = (layer, source, metadata, rotary_embeddings(metadata.positions, inv), torch.empty_like(source))
        session.tune()
        compiled = {mode: compile_forward(partial(_forward, *args)) for mode, args in cases.items()}
        session.freeze()
        graphs = {}
        try:
            for mode, run in compiled.items():
                graph = graphs[mode] = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(graph, pool=pool, stream=stream):
                    run()
            torch.cuda.synchronize(device)
            poison = graphs["poison"] = _poison_graph(pool, stream, device)
            cache.clear_for_preparation()
            starts = [0] * 4
            # Padded packed prompts, a page-crossing verification, width-one
            # decoding, and a mixed prompt between two decode requests.
            for mode, counts in (("prefill", [127, 0, 113, 1]), ("verify", [8, 0, 1, 0]),
                                 ("decode", [1, 0, 1, 1]), ("extend", [1, 0, 97, 1]),
                                 ("verify", [0, 0, 0, 0]), ("decode", [1, 0, 0, 1])):
                layer, source, metadata, angles, output = cases[mode]
                source.normal_(generator=rng)
                metadata.set(torch.tensor(starts, device=device), torch.tensor(counts, dtype=torch.int32, device=device),
                             torch.arange(1, 5, device=device), table,
                             torch.zeros((4, metadata.max_query_tokens), dtype=torch.int64, device=device),
                             torch.tensor([4], dtype=torch.int32, device=device))
                for angle, updated in zip(angles, rotary_embeddings(metadata.positions, inv), strict=True):
                    angle.copy_(updated)
                before = [p.clone() for p in planes]
                eager, _ = layer(source, angles, metadata=metadata)
                expected = [p.clone() for p in planes]
                for plane, saved in zip(planes, before, strict=True):
                    plane.copy_(saved)
                output.fill_(float("nan"))
                stream.wait_stream(torch.cuda.current_stream(device))
                allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                with torch.cuda.stream(stream):
                    poison.replay()
                    graphs[mode].replay()
                stream.synchronize()
                assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
                for plane, saved in zip(planes, expected, strict=True):
                    assert torch.equal(plane, saved), mode
                assert torch.equal(output[:sum(counts)], eager[:sum(counts)]), mode
                _check_reference(layer, source, angles, output, planes, before, table, starts, counts)
                starts = [s + n for s, n in zip(starts, counts, strict=True)]
        finally:
            torch.cuda.synchronize(device)
            for graph in graphs.values():
                graph.reset()
