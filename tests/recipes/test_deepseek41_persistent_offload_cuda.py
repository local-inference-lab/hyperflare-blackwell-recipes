# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP1 SM120 graph replay with checkpoint weights and live TrellisMX transfers."""

from dataclasses import replace
import json
import os
from pathlib import Path
import struct

import pytest
import torch

from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import allocated_tensor_bytes
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.persistent_decode import EPILOGUE_FUSED_NEXT_PRE_ATTN, EPILOGUE_POST_ONLY
from hyperflare_recipes.components.tiered_moe.packer import TieredExpertExtentPacker, TieredMoeConfig
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime
from hyperflare_recipes.recipes.deepseek41 import attention
from hyperflare_recipes.recipes.deepseek41.decoder import DraftScratch, PreparedLayer, Scratch, initial_mix
from hyperflare_recipes.recipes.deepseek41.dspark import PreparedDraft
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy
from hyperflare_recipes.recipes.deepseek41.weights import DSparkWeights, DeepSeekWeightLoader, ModelWeights

from tests.recipes.test_deepseek41_persistent_decode_cuda import _make_decode_metadata


def _policy(enabled):
    return DeepSeek41TP3Policy.resolve(
        world_size=1, trellismx=True, tiered_offload=True, offload_persistent_decode=enabled
    )


def _disk_extents(rt):
    segments = [torch.from_file(str(p), size=p.stat().st_size, dtype=torch.uint8) for p in rt.seg_paths]
    entries = struct.iter_unpack("<IIQQ", rt.dir_path.read_bytes())
    extents = [segments[seg].narrow(0, offset, size) for seg, _, offset, size in entries]
    assert len(extents) == rt.config.num_experts
    assert sum(t.nbytes for t in extents) == rt.layout.total_model_bytes
    return extents


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory, request):
    if os.getenv("FLARE_RUN_CUDA_TESTS") != "1" or not os.getenv("FLARE_DEEPSEEK41_SNAPSHOT"):
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and FLARE_DEEPSEEK41_SNAPSHOT")
    device = torch.device("cuda:0")
    assert torch.cuda.get_device_capability(device) == (12, 0)
    from torch.utils.cpp_extension import load

    from ignition.components import async_transfer

    native = load(
        name="flare_checkpoint_worker",
        sources=[str(Path(__file__).with_name("persistent_offload_worker.cpp"))],
        extra_include_paths=[str(async_transfer.include_dir())],
        extra_cflags=["-std=c++20"],
        with_cuda=True,
    )

    compact = getattr(request, "param", False)
    slots = 64 if compact else 128
    path = tmp_path_factory.mktemp("persistent-offload")
    manifest = inspect_indexed_checkpoint(Path(os.environ["FLARE_DEEPSEEK41_SNAPSHOT"]))
    shard = TensorParallelShard(0, 1)
    cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=2304,
        top_k=6,
        extents_dir=path / "extents",
        s_active_decode=slots,
        s_active_prefill=slots,
        window_eviction=compact,
        router_score_mode="sqrtsoftplus",
    )
    packer = TieredExpertExtentPacker(cfg)
    before = allocated_tensor_bytes(device)
    with DeepSeekWeightLoader(
        manifest,
        device,
        shard=shard,
        dspark=True,
        tiered_packer=packer,
        expert_scale_compression=None if compact else "csf",
        draft_expert_ids=(tuple(range(48)),) * 3 if compact else None,
        policy=_policy(False),
    ) as loader:
        assert loader.trellismx_source is not None
        target = loader.load_layer(0)
        draft = DSparkWeights.load(loader)
        embedding, norm = loader.load_tensors(("embed.weight", "norm.weight"))
        head = loader.load_tensor("head.weight")
        config = loader.config
        if compact:
            config = replace(config, draft_override=replace(config.draft, experts=48))
        weights = ModelWeights(
            config,
            shard,
            embedding,
            norm,
            head,
            (target,),
            draft,
            allocated_tensor_bytes(device) - before,
        )
    rt = TieredMoeRuntime(
        cfg,
        packer,
        router_weights=(target.experts.router,),
        router_biases=(target.experts.correction,),
        device=device,
        kernel_cache=path / "kernels",
        core_storage=None,
    )
    try:
        extents = [t.pin_memory() for t in _disk_extents(rt)]
        signal = torch.empty(1, dtype=torch.int64, pin_memory=True)
        worker = native.CheckpointWorker(
            rt.control_region.host_view.data_ptr(),
            device.index,
            cfg.ring_capacity,
            cfg.completion_slots,
            rt.device_pool.data_ptr(),
            rt.device_pool.nbytes,
            rt.device_completions.data_ptr(),
            signal.data_ptr(),
            [(t.data_ptr(), t.nbytes) for t in extents],
        )
        try:
            torch.cuda.synchronize(device)
            stream = torch.cuda.Stream(device=device)
            rt.build_startup_tuning_graph(
                stream=stream,
                graph_pool=None,
                core_storage=None,
                serving_graph_names=(),
            )
            assert rt.init_status.item() == 0 and rt.dir_meta[0].item() != 0
            assert rt.device_pool.nbytes < rt.layout.total_model_bytes
            with torch.cuda.stream(stream):
                yield weights, rt, worker
        finally:
            worker.stop()
    finally:
        rt.close()


def _compare(label, actual, reference, *, min_cos, max_rel):
    a, b = actual.double(), reference.double()
    assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    err = (a - b).abs()
    worst = torch.unravel_index(err.argmax(), err.shape)
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    relative = torch.linalg.vector_norm(err) / torch.linalg.vector_norm(b)
    metrics = dict(
        label=label,
        max_abs_err=err.max().item(),
        rel_err=relative.item(),
        cosine=cosine.min().item(),
        worst_index=[i.item() for i in worst],
        actual=a[worst].item(),
        reference=b[worst].item(),
    )
    metrics["kl"] = torch.nn.functional.kl_div(
        a.log_softmax(-1), b.log_softmax(-1), reduction="batchmean", log_target=True
    ).item()
    print(json.dumps(metrics, sort_keys=True))
    assert metrics["cosine"] >= min_cos and metrics["rel_err"] <= max_rel, metrics


def _prepare(weights, rt, rows, enabled, session, arena):
    device = rt.device
    batch = 4 if rows % 4 == 0 else 1
    md = _make_decode_metadata(rows, batch=batch, device=device, samples=rows, seed=101 + rows)
    pool = ContinuationPool.allocate(weights.config, batch + 1, batch * 2 + 1, device, dspark=True)
    pool.clear_for_preparation()
    policy = _policy(enabled)
    window = attention.AttentionIndices(md, mode="decode", tokens=rows, page_size=128, width=128)
    target = PreparedLayer(
        0,
        weights.layers[0],
        None,
        Scratch.allocate(rows, rows, 1, device),
        md,
        pool,
        attention.Rotary(weights.config, device),
        shard=weights.shard,
        mode="decode",
        runtime=None,
        coordinator=None,
        session=session,
        name="target",
        workspace=arena,
        carry=False,
        defer_post=False,
        window_metadata=window,
        policy=policy,
    )
    window.functional()
    draft = PreparedDraft(
        weights,
        DraftScratch.allocate(rows, rows, 1, device, experts=weights.config.draft.experts, top_k=3),
        md,
        pool,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=session,
        name="draft",
        workspace=arena,
        policy=policy,
    )
    if enabled:
        pd = target.persistent_decode
        assert pd.backend == "trellismx_p8" and pd._tiered_experts.runtime is rt
        assert pd._tiered_experts.is_tiled_prefill == (rows * 6 > rt.config.s_active_decode)
        assert pd.p8_input_mode == ("rp2" if rows <= 16 else "1plane")
        assert [layer.persistent_decode.epilogue_mode for layer in draft.layers] == [
            EPILOGUE_FUSED_NEXT_PRE_ATTN,
            EPILOGUE_FUSED_NEXT_PRE_ATTN,
            EPILOGUE_POST_ONLY,
        ]
    else:
        assert target.persistent_decode is None
        assert all(layer.persistent_decode is None for layer in draft.layers)
    session.tune(show_progress=False)
    arena.release_preparation()
    if enabled:
        assert pd.p8_scratch is None
        print(json.dumps(dict(rows=rows, scratch=pd.scratch.nbytes, p8_scratch=pd.p8_scratch_nbytes)))

    def step():
        hidden = weights.embedding.index_select(0, md.token_ids.flatten())
        residual = hidden[:, None, :].expand(-1, 4, -1).contiguous()
        out, mix, _, _ = target(
            (residual,),
            initial_mix(rows, device),
            md,
            window(md),
            (None, None, None),
        )
        logits, _, features = draft(md)
        return out[0], mix, features["head_hidden"].view(rows, -1), logits

    return md, step


def _run(weights, rt, worker, rows, enabled):
    arena = ScratchArena(rt.device, overlap=True)
    with RecordedPreparationSession(
        device=rt.device,
        checkpoint=f"checkpoint-offload-{rows}-{int(enabled)}",
        workload_schema="decode-tp1",
        numerical_policy="checkpoint",
        autotune_effort="off",
        compile_workers=4,
    ) as session:
        session.register_scratch(arena)
        md, step = _prepare(weights, rt, rows, enabled, session, arena)
        stream = torch.cuda.current_stream(rt.device)
        # Load kernels without a live GPU wait. Never compare this preparation pass.
        layers = rt.dir_meta[0].item()
        assert layers == rt.config.num_layers
        rt.dir_meta[0].zero_()
        try:
            step()
            stream.synchronize()
        finally:
            rt.dir_meta[0].fill_(layers)
        step()
        stream.synchronize()
        worker.counters()
        graph = torch.cuda.CUDAGraph()
        results = {}
        try:
            with session.capture(), torch.cuda.graph(graph, stream=stream):
                outputs = step()
            for valid in (rows, max(1, rows - 1), rows):
                md.live_counts[0] = valid
                live = step()
                stream.synchronize()
                eager = tuple(t[:valid].clone() for t in live)
                for t in outputs:
                    t.fill_(float("nan"))
                before, start_bytes = worker.counters()
                graph.replay()
                stream.synchronize()
                after, end_bytes = worker.counters()
                print(json.dumps(dict(rows=rows, valid=valid, persistent=enabled,
                                      replay_commands=after - before, replay_bytes=end_bytes - start_bytes)))
                assert after > before and end_bytes > start_bytes
                replay = tuple(t[:valid].clone() for t in outputs)
                stream.synchronize()
                assert rt.dir_meta[12].item() == 0
                for i, (actual, ref) in enumerate(zip(replay, eager, strict=True)):
                    _compare(f"replay/{enabled}/{rows}/{valid}/{i}", actual, ref, min_cos=0.9999, max_rel=0.01)
                results[valid] = replay
        finally:
            graph.reset()
        return results


@pytest.mark.parametrize("rows", [1, 4, 8, 16, 17, 21, 22, 32, 33, 64])
@torch.no_grad()
def test_persistent_offload_graph_replay(checkpoint, rows):
    _check_replay(checkpoint, rows)


@pytest.mark.parametrize("checkpoint", [True], indirect=True, ids=["resident48"])
@pytest.mark.parametrize("rows", [1, 10, 11, 16, 32, 33, 64])
@torch.no_grad()
def test_compact_persistent_offload_graph_replay(checkpoint, rows):
    _check_replay(checkpoint, rows)


def _check_replay(checkpoint, rows):
    weights, rt, worker = checkpoint
    ref = _run(weights, rt, worker, rows, False)
    actual = _run(weights, rt, worker, rows, True)
    limits = (
        ("residual", 0.994, 0.10),
        ("pre_mix", 0.999, 0.08),
        ("draft_hidden", 0.990, 0.14),
        ("draft_logits", 0.990, 0.14),
    )
    for valid, baseline in ref.items():
        for (name, cos, rel), a, b in zip(limits, actual[valid], baseline, strict=True):
            _compare(f"{rows}/{valid}/{name}", a, b, min_cos=cos, max_rel=rel)
