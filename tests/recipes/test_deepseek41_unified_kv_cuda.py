# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU CUDA graph replay and CoreStorage accounting for DeepSeek V4.1 KV recovery."""

import json
import math
import os
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires explicitly assigned CUDA devices and FLARE_RUN_TP_CUDA_TESTS=1",
)


def _full_encoder_attention(groups: int, seed: int = 91) -> dict:
    from b12x.gemm import blockscaled, wo_projection
    from b12x.quantization import mxfp8

    from hyperflare_recipes.recipes.deepseek41.config import TEXT_GEOMETRY

    heads_dim = TEXT_GEOMETRY["num_attention_heads"] * TEXT_GEOMETRY["head_dim"]
    group_rows = heads_dim // TEXT_GEOMETRY["o_groups"]
    q_rank = TEXT_GEOMETRY["q_lora_rank"]
    o_rank = TEXT_GEOMETRY["o_lora_rank"]
    hidden = TEXT_GEOMETRY["hidden_size"]
    heads_per_group = TEXT_GEOMETRY["num_attention_heads"] // TEXT_GEOMETRY["o_groups"]

    generator = torch.Generator().manual_seed(seed)

    def data(*shape, dtype):
        return torch.randint(
            0, 256, shape, dtype=torch.uint8, generator=generator
        ).view(dtype)

    def operand(m, k, count=1):
        values = data(count, m, k, dtype=torch.float8_e4m3fn)
        compact = data(count, m, k // 32, dtype=torch.float8_e8m0fnu)
        mma = data(count, m // 128, k // 128, 32, 4, 4, dtype=torch.float8_e8m0fnu)
        return mxfp8.MXFP8Rows(
            values[0] if count == 1 else values.permute(1, 2, 0),
            compact,
            mma.permute(3, 4, 1, 5, 2, 0),
        )

    q = blockscaled.MXFP8LinearWeight(
        operand(groups * group_rows, q_rank), q_rank, q_rank, groups * group_rows
    )
    out = wo_projection.Weights(
        operand(o_rank, group_rows, groups),
        operand(hidden, groups * o_rank),
        groups,
        group_rows,
        o_rank,
        hidden,
    )
    sink = torch.arange(groups * heads_per_group, dtype=torch.float32) * 0.0625
    return {"q_b": q, "output": out, "sink": sink}


def _to_device_attention(attn: dict, device: torch.device) -> dict:
    from b12x.quantization import mxfp8

    def copy_plane(plane):
        # Rebase same-device rank slices so shared compiled forwards see identical storage offsets.
        return plane.to(device=device, copy=True, memory_format=torch.contiguous_format)

    def move_rows(rows: mxfp8.MXFP8Rows) -> mxfp8.MXFP8Rows:
        values = rows.values
        return replace(
            rows,
            values=(copy_plane(values.permute(2, 0, 1)).permute(1, 2, 0)
                    if values.ndim == 3 else copy_plane(values)),
            values_tiled=None,
            scale_rows=copy_plane(rows.scale_rows),
            scale_mma=copy_plane(rows.scale_mma.permute(5, 2, 4, 0, 1, 3)).permute(3, 4, 1, 5, 2, 0),
        )

    q = replace(attn["q_b"], weight=move_rows(attn["q_b"].weight))
    out = replace(
        attn["output"],
        wo_a=move_rows(attn["output"].wo_a),
        wo_b=move_rows(attn["output"].wo_b),
    )
    return {"q_b": q, "output": out, "sink": copy_plane(attn["sink"])}


def _shard_encoder_attention(reference: dict, world: int, rank: int) -> dict:
    from hyperflare_recipes.recipes.deepseek41.config import TEXT_GEOMETRY

    heads_dim = TEXT_GEOMETRY["num_attention_heads"] * TEXT_GEOMETRY["head_dim"]
    group_rows = heads_dim // TEXT_GEOMETRY["o_groups"]
    o_rank = TEXT_GEOMETRY["o_lora_rank"]
    heads_per_group = TEXT_GEOMETRY["num_attention_heads"] // TEXT_GEOMETRY["o_groups"]
    local = math.ceil(TEXT_GEOMETRY["o_groups"] / world)

    q, out = reference["q_b"], reference["output"]
    group = slice(rank * local, (rank + 1) * local)
    q_slice = slice(group.start * group_rows, group.stop * group_rows)
    k_slice = slice(group.start * o_rank, group.stop * o_rank)
    query = replace(
        q.weight,
        values=q.weight.values[q_slice].contiguous(),
        scale_rows=q.weight.scale_rows[:, q_slice].contiguous(),
        scale_mma=q.weight.scale_mma[
            :, :, group.start * (group_rows // 128) : group.stop * (group_rows // 128)
        ],
    )
    a = replace(
        out.wo_a,
        values=out.wo_a.values[:, :, group],
        scale_rows=out.wo_a.scale_rows[group].contiguous(),
        scale_mma=out.wo_a.scale_mma[..., group],
    )
    b = replace(
        out.wo_b,
        values=out.wo_b.values[:, k_slice].contiguous(),
        scale_rows=out.wo_b.scale_rows[
            :, :, group.start * (o_rank // 32) : group.stop * (o_rank // 32)
        ].contiguous(),
        scale_mma=out.wo_b.scale_mma[
            :, :, :, :, group.start * (o_rank // 128) : group.stop * (o_rank // 128)
        ],
    )
    return {
        "q_b": replace(q, weight=query, out_features=local * group_rows),
        "output": replace(out, groups=local, wo_a=a, wo_b=b),
        "sink": reference["sink"][
            group.start * heads_per_group : group.stop * heads_per_group
        ].contiguous(),
    }


def _embedding_rank(rank: int, world: int, rendezvous: str, receipt_path: str):
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.collectives import create_all_reduce_runtime
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import decoder
    from hyperflare_recipes.recipes.deepseek41.config import (
        TEXT_GEOMETRY,
        ModelConfig,
        token_embedding_rows,
    )
    from hyperflare_recipes.recipes.deepseek41.weights import ModelWeights

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=2),
    )
    try:
        vocab = TEXT_GEOMETRY["vocab_size"]
        hidden = TEXT_GEOMETRY["hidden_size"]
        rows = token_embedding_rows(vocab, world, 12)
        gen = torch.Generator().manual_seed(1214)
        full_table = torch.randn((vocab, hidden), generator=gen, dtype=torch.bfloat16)
        local_cpu = full_table.new_zeros((rows, hidden))
        src_slice = full_table[rank * rows : min(vocab, (rank + 1) * rows)]
        local_cpu[: len(src_slice)].copy_(src_slice)

        with CoreStorage(rank=rank, world=world, device=rank) as storage:
            group = dist.group.WORLD
            coordinator = CollectivePreparation(group)
            runtime = create_all_reduce_runtime(
                group,
                device,
                max_tokens=1024,
                hidden_size=hidden,
                ipc=storage.peer_storage,
            )
            local_gpu = local_cpu.to(device=device)
            config = ModelConfig(dict(TEXT_GEOMETRY), {})
            weights = ModelWeights(
                config,
                TensorParallelShard(rank, world),
                local_gpu,
                torch.ones(hidden, dtype=torch.bfloat16, device=device),
                torch.ones((16, hidden), dtype=torch.bfloat16, device=device),
                (),
                None,
                0,
                shard_embed_tokens=True,
            )
            with RecordedPreparationSession(
                device=device,
                checkpoint=f"ds41-embed-tp{world}",
                workload_schema="sharded-embed-v1",
                numerical_policy="default",
                coordinator=coordinator,
                benchmark_storage=storage,
            ) as session:
                prepared_cases = []
                for tokens, live in ((16, 13), (1024, 1020)):
                    ids_cpu = (
                        torch.linspace(0, vocab - 1, steps=tokens, dtype=torch.float64)
                        .long()
                        .to(torch.int32)
                    )
                    ids_cpu[live:] = -1
                    ids = ids_cpu.to(device=device)
                    num_rows = torch.tensor([live], dtype=torch.int32, device=device)
                    out = torch.zeros(
                        (tokens, hidden), dtype=torch.bfloat16, device=device
                    )
                    op = decoder.prepare_token_embedding(
                        weights,
                        ids,
                        out,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=f"embed_{tokens}",
                        num_rows=num_rows,
                    )
                    prepared_cases.append(
                        (tokens, live, ids_cpu, ids, num_rows, out, op)
                    )
                session.tune(show_progress=False)
                timings_us = {}
                for tokens, live, ids_cpu, ids, num_rows, out, op in prepared_cases:
                    captured_out = torch.empty_like(out)
                    graph = torch.cuda.CUDAGraph()
                    stream = torch.cuda.Stream(device=device)
                    with torch.cuda.stream(stream):
                        captured_out.copy_(op(token_ids=ids, num_rows=num_rows))
                    torch.cuda.synchronize(device)
                    dist.barrier(group)
                    with torch.cuda.graph(
                        graph, stream=stream, pool=storage.graph_pool.id
                    ):
                        captured_out.copy_(op(token_ids=ids, num_rows=num_rows))
                    for _ in range(5):
                        graph.replay()
                    torch.cuda.synchronize(device)
                    start_ev = torch.cuda.Event(enable_timing=True)
                    end_ev = torch.cuda.Event(enable_timing=True)
                    iters = 50
                    start_ev.record()
                    for _ in range(iters):
                        graph.replay()
                    end_ev.record()
                    torch.cuda.synchronize(device)
                    timings_us[str(tokens)] = round(
                        start_ev.elapsed_time(end_ev) * 1000.0 / iters, 2
                    )
                    expected = full_table.new_zeros((tokens, hidden))
                    expected[:live] = full_table[ids_cpu[:live].long()]
                    assert torch.equal(captured_out.cpu(), expected)
                    graph.reset()

                if rank == 0 and receipt_path:
                    replicated_bytes = vocab * hidden * 2
                    sharded_bytes = rows * hidden * 2
                    Path(receipt_path).write_text(
                        json.dumps(
                            {
                                "world": world,
                                "vocab_size": vocab,
                                "rows_per_rank": rows,
                                "replicated_bytes_per_rank": replicated_bytes,
                                "sharded_bytes_per_rank": sharded_bytes,
                                "saved_bytes_per_rank": replicated_bytes
                                - sharded_bytes,
                                "graph_replay_us": timings_us,
                            },
                            indent=2,
                        )
                    )
            runtime.close()
    finally:
        dist.destroy_process_group()


def _check_compiled_overlap(gathers, reduce, source, reference, rank, session, stream, pool,
                            prefill_runtime, weight_runtime):
    from ignition.preparation.compilation import compile_forward

    from hyperflare_recipes.recipes.deepseek41.attention_gather import _physical_planes

    def forward():
        first = gathers[0]()
        # Use bounded integers from reconstructed WO-B so the BF16 sum is exact on every rank.
        rows, width = source.shape
        values = first["output_full"].wo_b.values[:rows, :width].view(torch.uint8)
        partial = source + (values & 7).bfloat16()
        anchor = torch.empty(1, dtype=torch.int32, device=source.device)
        pending = reduce.start(partial, dependencies=(first["sink_full"],), clone=False, anchors=(anchor,))
        second = gathers[1](dependencies=(anchor,))
        reduced = reduce.finish(pending, second["sink_full"])
        planes = _physical_planes({"q_b": second["q_b_full"], "output": second["output_full"],
                                  "sink": second["sink_full"]})
        return reduced, tuple(planes)

    compiled = compile_forward(forward)
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with (session.capture(), prefill_runtime.capture(stream=stream), weight_runtime.capture(stream=stream),
          torch.cuda.graph(graph, stream=stream, pool=pool)):
        result, planes = compiled()
    world = gathers[0].world
    expected = reference["output"].wo_b.values.narrow(0, rank * len(result), len(result))
    expected = expected[:, :source.shape[1]].view(torch.uint8) & 7
    for offset in (1, 3):
        source.fill_(rank + offset)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(result.cpu(), (expected * world + sum(range(world)) + world * offset).bfloat16())
    second_reference = dict(reference, sink=reference["sink"] + 1)
    for got, original in zip(planes, _physical_planes(second_reference), strict=True):
        original = original[tuple(slice(0, size) for size in got.shape)]
        assert torch.equal(got.cpu().view(torch.uint8), original.view(torch.uint8))
    graph.reset()


def _gather_config(world):
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    params = replace(RECIPE.parameters, row_shard_prefill=True, row_shard_attention=True,
                     shard_embed_tokens=True, zero_rep_attention=True)
    return PreparationConfig(parameters=params, devices=tuple(range(world)))


def _gather_rank(rank: int, world: int, rendezvous: str, receipt_path: str):
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.collectives import (
        ConcurrentReduceScatter, PreparedReduceScatter, create_dma_all_reduce_runtime,
    )
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _weight_gather_runtime
    from hyperflare_recipes.recipes.deepseek41.attention_gather import (
        PreparedAttentionGather,
        _physical_planes,
    )
    from hyperflare_recipes.recipes.deepseek41.config import (
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
        ModelConfig,
        replicated_attention_bytes,
    )

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=2),
    )
    try:
        local_groups = math.ceil(TEXT_GEOMETRY["o_groups"] / world)
        ref_cpu = _full_encoder_attention(world * local_groups, seed=91)
        shard_cpu = _shard_encoder_attention(ref_cpu, world, rank)

        with CoreStorage(rank=rank, world=world, device=rank) as storage:
            group = dist.group.WORLD
            coordinator = CollectivePreparation(group)
            shard_gpu = _to_device_attention(shard_cpu, device)
            config = ModelConfig(dict(QUALIFIED_ENCODER_SCHEDULE), {})
            layers = [SimpleNamespace(attention=shard_gpu) for _ in range(config.decoder_start)]
            layers[1].attention = dict(shard_gpu, sink=shard_gpu["sink"] + 1)
            hidden = TEXT_GEOMETRY["hidden_size"]
            prefill_runtime = create_dma_all_reduce_runtime(
                group, device, max_tokens=world * 128, hidden_size=hidden, ipc=storage.peer_storage)
            mem_before_runtime = torch.cuda.memory_allocated(device)
            weight_runtime = _weight_gather_runtime(
                _gather_config(world), SimpleNamespace(config=config, layers=layers), group, device, coordinator=coordinator,
                prefill_collective=prefill_runtime, ipc=storage.peer_storage)
            runtime_bytes = torch.cuda.memory_allocated(device) - mem_before_runtime

            with RecordedPreparationSession(
                device=device,
                checkpoint=f"ds41-attn-gather-tp{world}",
                workload_schema="zero-rep-attn-v1",
                numerical_policy="default",
                coordinator=coordinator,
                benchmark_storage=storage,
            ) as session:
                examples = {}
                mem_before_decl = torch.cuda.memory_allocated(device)
                gathers = [
                    PreparedAttentionGather(
                        layers[layer].attention,
                        TEXT_GEOMETRY["o_groups"],
                        runtime=weight_runtime,
                        session=session,
                        coordinator=coordinator,
                        name=f"layer{layer}.attention.gather",
                        examples=examples,
                    )
                    for layer in range(len(layers))
                ]
                template = gathers[0].template(examples)
                for g in gathers[1:]:
                    assert g.template(examples) is template
                decl_and_template_bytes = (
                    torch.cuda.memory_allocated(device) - mem_before_decl
                )

                workspace = ScratchArena(device)
                session.register_scratch(workspace)
                source = torch.zeros((world * 128, hidden), dtype=torch.bfloat16, device=device)
                reduce = ConcurrentReduceScatter(
                    PreparedReduceScatter(source, torch.empty_like(source[:128]), runtime=prefill_runtime,
                                          session=session, coordinator=coordinator, name="prefill.mlp_b"),
                    workspace=workspace, session=session, parallel_plans=gathers[1].plans(),
                ).functional(session=session)
                session.tune(show_progress=False)
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    assembled = gathers[0]()
                torch.cuda.synchronize(device)
                dist.barrier(group)

                rebuilt = {
                    "q_b": assembled["q_b_full"],
                    "output": assembled["output_full"],
                    "sink": assembled["sink_full"],
                }
                for idx, (got, orig) in enumerate(
                    zip(
                        _physical_planes(rebuilt),
                        _physical_planes(ref_cpu),
                        strict=True,
                    )
                ):
                    assert got.is_contiguous()
                    expected = orig[tuple(slice(0, size) for size in got.shape)]
                    assert torch.equal(
                        got.cpu().view(torch.uint8), expected.view(torch.uint8)
                    ), idx

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream, pool=storage.graph_pool.id):
                    dependencies = ()
                    for gather in gathers:
                        last = gather(dependencies=dependencies)
                        dependencies = (last["sink_full"],)
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize(device)
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                iters = 10
                start_ev.record()
                for _ in range(iters):
                    graph.replay()
                end_ev.record()
                torch.cuda.synchronize(device)
                gather_20layer_ms = round(start_ev.elapsed_time(end_ev) / iters, 3)

                rebuilt_after = {
                    "q_b": last["q_b_full"],
                    "output": last["output_full"],
                    "sink": last["sink_full"],
                }
                for idx, (got, orig) in enumerate(
                    zip(
                        _physical_planes(rebuilt_after),
                        _physical_planes(ref_cpu),
                        strict=True,
                    )
                ):
                    expected = orig[tuple(slice(0, size) for size in got.shape)]
                    assert torch.equal(
                        got.cpu().view(torch.uint8), expected.view(torch.uint8)
                    ), idx
                graph.reset()
                _check_compiled_overlap(gathers, reduce, source, ref_cpu, rank, session, stream,
                                        storage.graph_pool.id, prefill_runtime, weight_runtime)

                if rank == 0 and receipt_path:
                    removed = replicated_attention_bytes(world)
                    # CoreStorage owns the peer slab outside the Torch allocator.
                    ipc_bytes = weight_runtime.slab_bytes
                    net_saved = (
                        removed - decl_and_template_bytes - ipc_bytes - runtime_bytes
                    )
                    Path(receipt_path).write_text(
                        json.dumps(
                            {
                                "world": world,
                                "encoder_layers": 20,
                                "baseline_comparison": "vs_fully_replicated_encoder_attention",
                                "tp3_auto_gather_note": (
                                    "Standalone TP3 automatically gathers MXFP8 projections under tp3_policy.py "
                                    "while retaining replicated sinks; figures below compare against fully "
                                    "replicated encoder attention."
                                ),
                                "removed_replicated_attention_bytes_per_rank": removed,
                                "dma_weight_runtime_allocated_bytes_per_rank": runtime_bytes,
                                "dma_weight_runtime_ipc_slab_bytes_per_rank": ipc_bytes,
                                "shared_gather_decl_and_template_bytes_per_rank": decl_and_template_bytes,
                                "net_attention_bytes_saved_per_rank": net_saved,
                                "replay_20_layers_ms": gather_20layer_ms,
                                "replay_per_layer_ms": round(
                                    gather_20layer_ms / 20.0, 4
                                ),
                            },
                            indent=2,
                        )
                    )
            weight_runtime.close()
            prefill_runtime.close()
    finally:
        dist.destroy_process_group()


def _encoder_weights(shard, device, params):
    from hyperflare_recipes.components.weights import MLPWeights, quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.recipes.deepseek41.config import token_embedding_rows
    from hyperflare_recipes.recipes.deepseek41.weights import ExpertWeights, LayerWeights, ModelWeights
    from tests.recipes.test_deepseek41_fused_mxfp8_wo_cuda import _pack_wo_weights, _qualified_model_config
    from tests.recipes.test_deepseek41_valid_token_routing_cuda import _make_mxfp4_experts

    # Two encoder layers (window and ratio-two source), then only the global KV boundary.
    config = _qualified_model_config()
    config.text.update(num_hidden_layers=3, compress_ratios=[0, 2, 1], kv_source_layer_ids=[1, 2],
                       index_source_layer_ids=[1, 2], candidate_source_layer_id=2, engram_layer_ids=[],
                       n_routed_experts=32, norm_topk_prob=True, routed_scaling_factor=2.5,
                       swiglu_limit=10.0, vocab_size=1536)
    generator = torch.Generator(device=device).manual_seed(450)

    def matrix(m, k):
        return (torch.randn((m, k), generator=generator, device=device) * 0.01).bfloat16()

    def linear(m, k):
        return quantize_bf16_linear_as_mxfp8(matrix(m, k))

    world = shard.world_size
    groups = math.ceil(8 / world) * world
    table = matrix(config.text["vocab_size"], 5120)
    rows = token_embedding_rows(len(table), world, 12)
    embedding = table.narrow(0, shard.rank * rows, rows).clone() if params.shard_embed_tokens else table
    norm = torch.ones(5120, dtype=torch.bfloat16, device=device)
    width = 2304 // world
    experts = ExpertWeights(matrix(32, 5120).float(), torch.linspace(-1, 1, 32, device=device),
                            _make_mxfp4_experts(32, device)[0], MLPWeights(linear(2 * width, 5120), linear(5120, width)))
    residual = {}
    for kind in ("attn", "ffn"):
        residual[f"hc_{kind}_fn"] = matrix(24, 4 * 5120).float()
        residual[f"hc_{kind}_scale"] = torch.full((3,), 0.1, device=device)
        residual[f"hc_{kind}_base"] = torch.zeros(24, device=device)
        residual[f"{kind}_norm.weight"] = torch.ones(5120, dtype=torch.bfloat16, device=device)

    layers, replicas = [], {}
    for layer in range(3):
        attention = {}
        if layer < config.decoder_start:
            # Pack finite data once per layer. TP3's ninth group must not reach the eight-group reference.
            full = dict(q_b=linear(groups * 4096, 1280),
                        output=_pack_wo_weights(groups=groups, group_width=4096, rank=1024, hidden=5120,
                                                device=device, seed=810 + layer),
                        sink=torch.linspace(-1.5, 1.5, groups * 8, device=device) + layer)
            attention = _to_device_attention(_shard_encoder_attention(full, world, shard.rank), device)
            attention.update(qkv_a=linear(1792, 5120),
                             q_norm=torch.ones(1280, dtype=torch.bfloat16, device=device),
                             kv_norm=torch.ones(512, dtype=torch.bfloat16, device=device))
            replica = _to_device_attention(_shard_encoder_attention(full, 1, 0), device)
            replicas[layer] = {key + "_full": value for key, value in replica.items()}
        if layer in config.text["kv_source_layer_ids"]:
            compressor = dict(values=matrix(512, 5120), norm=torch.ones(512, dtype=torch.float32, device=device))
            if layer == 1:
                compressor["gates"] = matrix(512, 5120)
                attention.update(index_q=linear(4096, 1280), index_weights=matrix(32, 5120))
            attention.update(compressor=compressor, index_k=matrix(128, 512),
                             index_norm=torch.ones(128, dtype=torch.bfloat16, device=device))
        layers.append(LayerWeights(attention, experts, residual, None))
    weights = ModelWeights(config, shard, embedding, norm, table, tuple(layers), None, 0,
                           shard_embed_tokens=params.shard_embed_tokens)
    return weights, replace(weights, embedding=table, shard_embed_tokens=False, replicated_attention=replicas)


def _check_attention_parity(dynamic, replicated, metadata, source):
    from hyperflare_recipes.components.attention_output import PreparedGroupedOutputProjection
    from hyperflare_recipes.components.compressed_mla import PreparedCompressedMLA
    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention, ShardAttentionInputs
    from hyperflare_recipes.recipes.deepseek41.attention_gather import PreparedAttentionGather

    layer = dynamic.layers[0]
    assert isinstance(layer.attention_plane_gather, PreparedAttentionGather)
    attn = layer.attention
    assert isinstance(attn, PreparedAttention) and attn.dynamic_weights
    assert isinstance(attn.projections["q_b"], QuantizedProjection)
    assert isinstance(attn.attention, PreparedCompressedMLA) and attn.attention.sink is None
    assert isinstance(attn.output_projection, PreparedGroupedOutputProjection)
    if attn.mla_fuses_mxfp8_wo:
        assert attn.attention.uses_mxfp8_inv_rope_out() and attn.output_projection.supports_prequantized()
    else:
        assert attn.fused_mxfp8_wo and attn.output_projection.prequantized
    assert not replicated.layers[0].attention.dynamic_weights
    weights = layer.attention_plane_gather(dependencies=(source,))
    out = weights["output_full"]
    assert all(rows.values_tiled is None for rows in (weights["q_b_full"].weight, out.wo_a, out.wo_b))

    def run(model, overrides):
        layer = model.layers[0]
        attention = layer.attention
        indices = model.window_metadata(metadata)
        rows = (model.shard_rows_a, model.shard_rows_b)
        inputs = ShardAttentionInputs(tuple(indices.window_indices[r] for r in rows),
                                      tuple(indices.window_lengths[r] for r in rows), {}, weights=overrides)
        window = attention.init_window_cache(metadata, source.device)
        outputs = []
        for half, (r, gather) in enumerate(zip(rows, (layer.kv_gather_0, layer.kv_gather_1), strict=True)):
            q, kv, angles = attention.run_shard_qkv_q(
                source[r], indices=indices, shard_rows=r, half_idx=half, shard_inputs=inputs,
                q_b_weight=None if overrides is None else overrides["q_b_full"])
            outputs.append(attention.run_shard_mla_wo(
                q, gather(kv), metadata, (None, None, None), indices=indices, window_cache=window,
                half_idx=half, shard_rows=r, layer_angles=angles, shard_inputs=inputs,
                output_weight=None if overrides is None else overrides["output_full"]))
        return torch.cat(outputs)

    expected = run(replicated, None)
    actual = run(dynamic, weights)
    assert expected.isfinite().all() and expected.count_nonzero() > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class _EncoderForward:
    def __init__(self, decoder, metadata):
        self.decoder, self.metadata = decoder, metadata

    def __call__(self):
        # Encoder-only prefill commits both windows and the boundary KV pages in place.
        self.decoder(self.metadata)


def _check_encoder_replay(dynamic, replicated, metadata, session, coordinator, runtime, storage, cache):
    from b12x.attention._shared.mla.compressed_reference import unpack_deepseek_v41_cache_reference
    from ignition.preparation.capture import capture_forwards, reset_captured_graphs
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.execution import GraphSignature

    device = metadata.token_ids.device
    tokens = metadata.token_ids.numel()
    forward = _EncoderForward(dynamic, metadata)
    reference = _EncoderForward(replicated, metadata)
    compiled = compile_forward(forward)
    stream = torch.cuda.Stream(device=device)
    graphs, _ = capture_forwards(
        {"encoder": compiled}, {"encoder": GraphSignature("prefill", 1, tokens)},
        session=session, device=device, stream=stream, pool=storage.graph_pool.id,
        collective=runtime, coordinator=coordinator, compile_decoder=False,
        cache_root=cache, warmup_storage=storage)

    def run(call, pool):
        pool.clear_for_preparation()
        torch.cuda.synchronize(device)
        coordinator.barrier("encoder replay", coordinator.ranks)
        call()
        torch.cuda.synchronize(device)
        # The last window spans every vocabulary owner. The boundary consumes both layers' outputs.
        window = pool.window(0)[1].clone()
        boundary = unpack_deepseek_v41_cache_reference(
            pool.pages["layer2.latent_page"][1:1 + tokens // 128], page_size=128, cache_kind="indexed")
        assert window.any() and boundary.isfinite().all() and boundary.count_nonzero() > 0
        return window, boundary

    try:
        previous = None
        for offset in (0, 7):
            metadata.token_ids.add_(offset).remainder_(len(replicated.weights.embedding))
            expected, baseline = run(reference, replicated.pool)
            if previous is not None:
                assert not torch.equal(previous, expected)
            previous = expected
            # Routed experts accumulate atomically. Measure variation after KV quantization.
            noise = torch.stack([(baseline - run(reference, replicated.pool)[1]).norm() for _ in range(3)]).max()
            for call in (compiled, graphs["encoder"].replay):
                window, boundary = run(call, dynamic.pool)
                assert torch.equal(window, expected)
                assert (boundary - baseline).norm() <= 2 * noise
    finally:
        reset_captured_graphs(graphs, drain_device=device)


def _encoder_rank(rank, world, rendezvous, cache):
    from ignition import runtime_patches

    runtime_patches.apply()
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.collectives import create_dma_all_reduce_runtime
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _weight_gather_runtime
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder, Scratch
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(minutes=15))
    try:
        with CoreStorage(rank=rank, world=world, device=rank) as storage, ExitStack() as resources:
            group = dist.group.WORLD
            coordinator = CollectivePreparation(group)
            config = _gather_config(world)
            weights, replica = _encoder_weights(TensorParallelShard(rank, world), device, config.parameters)
            tokens = 1536 if world == 3 else 1024
            runtime = create_dma_all_reduce_runtime(group, device, max_tokens=tokens, hidden_size=5120,
                                                     ipc=storage.peer_storage)
            resources.callback(runtime.close)
            weight_runtime = _weight_gather_runtime(config, weights, group, device, coordinator=coordinator,
                                                     prefill_collective=runtime, ipc=storage.peer_storage)
            resources.callback(weight_runtime.close)
            meta = Metadata.allocate(tokens, 1, 64, device)
            offsets = torch.arange(tokens, device=device)
            ids = offsets % world * len(weights.embedding) + offsets // world
            meta.set(torch.zeros(1, dtype=torch.int64, device=device),
                     torch.tensor([tokens], dtype=torch.int32, device=device),
                     torch.ones(1, dtype=torch.int64, device=device),
                     torch.arange(1, 65, dtype=torch.int32, device=device).view(1, -1),
                     ids.view(1, -1), torch.ones(1, dtype=torch.int32, device=device))
            tables = SimpleNamespace(
                inputs={}, staged_heads=24, token_map=range(len(replica.embedding)),
                device_token_map=torch.arange(len(replica.embedding), device=device),
                sequence=torch.zeros(1, dtype=torch.int64, device=device), device_hash_geometry=((), (), ()),
            )
            arena = ScratchArena(device, overlap=True)
            session = resources.enter_context(RecordedPreparationSession(
                device=device, checkpoint=f"ds41-encoder-tp{world}", workload_schema="two-layer-prefill",
                numerical_policy="checkpoint", coordinator=coordinator, benchmark_storage=storage,
                compile_workers=world, autotune_effort="off"))
            session.register_scratch(arena)
            scratch = Scratch.allocate(tokens, 1, world, device, experts=32)
            examples = {}

            def prepare(model, ring, name, scratch):
                pool = ContinuationPool.allocate(model.config, 2, 65, device)
                pool.clear_for_preparation()
                return PreparedDecoder(
                    model, tables, scratch, meta, pool, mode="prefill", runtime=runtime,
                    vocabulary_runtime=None, coordinator=coordinator, session=session, name=name,
                    workspace=arena, mla_compute_mode="bf16", examples=examples, encoder_only=True,
                    row_shard_prefill=config.row_shard_prefill, row_shard_attention=config.row_shard_attention,
                    weight_runtime=ring)

            dynamic = prepare(weights, weight_runtime, "sharded", scratch)
            replicated = prepare(replica, None, "replicated", scratch)
            assert len(dynamic.layers) == 2 and dynamic.layers[1].pipelined_attn_hc
            for layer in dynamic.layers:
                assert layer.attention.dynamic_weights and not layer.p2p_kv_gather
                # Charge one scratch unit to each plan. Overlapping transfers must budget both units.
                for kv in (layer.kv_gather_0, layer.kv_gather_1):
                    for weight in layer.attention_plane_gather.plans():
                        assert arena.parallel_nbytes(lambda p: 256 if p is kv.plan or p is weight else 0) == 512
            assert dynamic.embedding.first.item() == rank * len(weights.embedding)
            session.tune(show_progress=False)
            torch.cuda.synchronize(device)
            examples.clear()
            del scratch
            arena.release_preparation()
            _check_attention_parity(dynamic, replicated, meta, replica.embedding[ids])
            _check_encoder_replay(dynamic, replicated, meta, session, coordinator, runtime, storage, cache)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [3, 4])
def test_gathered_attention_and_two_layer_encoder_replay_sm120(world, tmp_path):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    if torch.cuda.device_count() < world or any(torch.cuda.get_device_capability(i) != (12, 0) for i in range(world)):
        pytest.skip(f"requires {world} assigned SM120 GPUs")
    mp.spawn(_encoder_rank, args=(world, (tmp_path / "encoder").as_uri(), tmp_path / "forward-cache"),
             nprocs=world, join=True)


@pytest.mark.parametrize("world", [3, 4])
def test_sharded_token_embedding_cuda_graph_replay(world, tmp_path):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} assigned GPUs")
    receipt = os.environ.get("FLARE_UNIFIED_KV_EMBED_RECEIPT", "")
    out_file = (
        f"{receipt}.tp{world}.json"
        if receipt
        else str(tmp_path / f"embed_tp{world}.json")
    )
    mp.spawn(
        _embedding_rank,
        args=(world, (tmp_path / f"embed_rv_{world}").as_uri(), out_file),
        nprocs=world,
        join=True,
    )


@pytest.mark.parametrize("world", [3, 4])
def test_zero_rep_attention_20layer_cuda_graph_replay(world, tmp_path):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} assigned GPUs")
    receipt = os.environ.get("FLARE_UNIFIED_KV_ATTN_RECEIPT", "")
    out_file = (
        f"{receipt}.tp{world}.json"
        if receipt
        else str(tmp_path / f"attn_tp{world}.json")
    )
    mp.spawn(
        _gather_rank,
        args=(world, (tmp_path / f"attn_rv_{world}").as_uri(), out_file),
        nprocs=world,
        join=True,
    )
