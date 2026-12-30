# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA tests for Inkling 2 mixed NVFP4 + MXFP8 routed-expert layers."""

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

pytestmark = pytest.mark.skipif(
    os.getenv("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def _require_sm12x_capability() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) not in ((12, 0), (12, 1)):
        pytest.skip("Inkling 2 mixed NVFP4/MXFP8 routed experts require SM120/SM121")


def _expected_nvfp4_quant_mode(*, mode: str, tokens: int, device: torch.device) -> str:
    """Return the b12x quant_mode expected for Inkling 2 NVFP4 experts on ``device``."""
    from hyperflare_recipes.recipes.inkling2.decoder import expert_activation_mode
    from hyperflare_recipes.recipes.inkling2.experts import default_prefill_a16_max_tokens

    activation_mode = expert_activation_mode(
        mode=mode,
        tokens=tokens,
        prefill_a16_max_tokens=default_prefill_a16_max_tokens(device),
    )
    return {"a16": "w4a16", "a4": "nvfp4"}[activation_mode]


def _write_indexed_checkpoint(directory: Path, tensors: dict[str, torch.Tensor], config: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(directory / shard_name))
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": {k: shard_name for k in tensors}})
    )
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def _make_mxfp8_layer_tensors(layer_index: int, *, experts: int, hidden: int, intermediate: int, gen):
    tensors = {}
    prefix_root = f"model.language_model.layers.{layer_index}.mlp.experts"
    for e in range(experts):
        for proj, shape in (
            ("up_proj", (intermediate, hidden)),
            ("gate_proj", (intermediate, hidden)),
            ("down_proj", (hidden, intermediate)),
        ):
            w = (torch.randn(shape, generator=gen) * 0.25).to(torch.float8_e4m3fn)
            s = torch.randint(123, 128, (shape[0], shape[1] // 32), dtype=torch.uint8, generator=gen)
            tensors[f"{prefix_root}.{e}.{proj}.weight"] = w
            tensors[f"{prefix_root}.{e}.{proj}.weight_scale"] = s
    return tensors


def _make_nvfp4_layer_tensors(layer_index: int, *, experts: int, hidden: int, intermediate: int, gen):
    tensors = {}
    prefix_root = f"model.language_model.layers.{layer_index}.mlp.experts"
    for e in range(experts):
        for proj, rows, cols in (
            ("up_proj", intermediate, hidden),
            ("gate_proj", intermediate, hidden),
            ("down_proj", hidden, intermediate),
        ):
            w = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=gen)
            s = (torch.rand((rows, cols // 16), generator=gen) * 0.5 + 0.25).to(torch.float8_e4m3fn)
            tensors[f"{prefix_root}.{e}.{proj}.weight"] = w
            tensors[f"{prefix_root}.{e}.{proj}.weight_scale"] = s
            tensors[f"{prefix_root}.{e}.{proj}.weight_scale_2"] = torch.tensor(0.01, dtype=torch.float32)
            tensors[f"{prefix_root}.{e}.{proj}.input_scale"] = torch.tensor(0.25, dtype=torch.float32)
    return tensors


@torch.no_grad()
def test_mixed_checkpoint_model_config_and_load_experts_parity_and_replay_cuda(tmp_path):
    """End-to-end ModelConfig -> load_experts -> PreparedLayer._build_experts across decode, verify, and prefill."""
    _require_sm12x_capability()
    from b12x.moe._shared.kernels.reference import moe_reference_w8a8_mx
    from ignition import runtime_patches
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.inkling2.config import ModelConfig
    from hyperflare_recipes.recipes.inkling2.decoder import PreparedLayer
    from hyperflare_recipes.recipes.inkling2.experts import default_prefill_a16_max_tokens, load_experts

    runtime_patches.apply()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    gen = torch.Generator().manual_seed(2040)
    hidden, intermediate, experts = 512, 2304, 8
    shard = TensorParallelShard(0, 4)
    first, last = shard.partition(intermediate, alignment=64)
    local = last - first
    assert (first, last) == (0, 576)

    small_cfg = json.loads((Path(__file__).parent / "fixtures/inkling2_small_nvfp4_config.json").read_text())
    small_cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {
            "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
            "model.language_model.layers.1.mlp.experts": {"quant_algo": "MXFP8"},
        },
    }
    tensors = {}
    tensors.update(_make_nvfp4_layer_tensors(0, experts=experts, hidden=hidden, intermediate=intermediate, gen=gen))
    tensors.update(_make_mxfp8_layer_tensors(1, experts=experts, hidden=hidden, intermediate=intermediate, gen=gen))
    ckpt = _write_indexed_checkpoint(tmp_path / "hybrid-mixed-precision", tensors, small_cfg)

    model_cfg = ModelConfig.load(ckpt)
    assert model_cfg.quantization["quant_algo"] == "MIXED_PRECISION"
    manifest = inspect_indexed_checkpoint(ckpt)

    with DirectWeightLoader(manifest, device) as loader:
        nvfp4_l0 = load_experts(
            loader, 0, shard=shard,
            num_experts=experts, hidden_size=hidden, intermediate_size=intermediate,
        )
        mxfp8_l1 = load_experts(
            loader, 1, shard=shard,
            num_experts=experts, hidden_size=hidden, intermediate_size=intermediate,
        )

    assert nvfp4_l0.plan.activation.mode == "a4"
    assert nvfp4_l0.plan.activation.a16_max_tokens == default_prefill_a16_max_tokens(device)
    assert mxfp8_l1.plan.activation.mode == "a8"

    # Build reference MXFP8 weight stacks for layer 1 from the exact checkpoint shard slice.
    w13_ref = torch.empty((experts, 2 * local, hidden), dtype=torch.float8_e4m3fn, device=device)
    s13_ref = torch.empty((experts, 2 * local, hidden // 32), dtype=torch.uint8, device=device)
    w2_ref = torch.empty((experts, hidden, local), dtype=torch.float8_e4m3fn, device=device)
    s2_ref = torch.empty((experts, hidden, local // 32), dtype=torch.uint8, device=device)
    for e in range(experts):
        p = f"model.language_model.layers.1.mlp.experts.{e}"
        w13_ref[e, :local].copy_(tensors[f"{p}.up_proj.weight"][first:last])
        w13_ref[e, local:].copy_(tensors[f"{p}.gate_proj.weight"][first:last])
        s13_ref[e, :local].copy_(tensors[f"{p}.up_proj.weight_scale"][first:last])
        s13_ref[e, local:].copy_(tensors[f"{p}.gate_proj.weight_scale"][first:last])
        w2_ref[e].copy_(tensors[f"{p}.down_proj.weight"][:, first:last])
        s2_ref[e].copy_(tensors[f"{p}.down_proj.weight_scale"][:, first // 32 : last // 32])

    layer0 = object.__new__(PreparedLayer)
    layer1 = object.__new__(PreparedLayer)
    w0 = SimpleNamespace(experts=nvfp4_l0)
    w1 = SimpleNamespace(experts=mxfp8_l1)
    cases = (("decode", 1), ("verify", 64), ("prefill", 128), ("prefill", 2048), ("prefill", 4096))

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device,
        checkpoint="inkling2-hybrid-unit",
        workload_schema="inkling2-hybrid-unit",
        numerical_policy="default",
        autotune_effort="off",
        compile_workers=1,
    ) as session:
        session.register_scratch(arena)
        built = {}
        for mode, tokens in cases:
            x = (torch.randn((tokens, hidden), generator=gen) * 0.25).bfloat16().to(device)
            ids = torch.stack([torch.randperm(experts, generator=gen)[:2] for _ in range(tokens)]).int().to(device)
            wts = torch.softmax(torch.randn((tokens, 2), generator=gen), dim=-1).float().to(device)
            routes = SimpleNamespace(ids=ids, weights=wts)
            ex0 = layer0._build_experts(
                x, w0, routes, tokens=tokens, mode=mode, session=session, workspace=arena,
                name=f"l0_{mode}_{tokens}",
                example=lambda _r, s: torch.empty(s, dtype=torch.bfloat16, device=device),
            )
            ex1 = layer1._build_experts(
                x, w1, routes, tokens=tokens, mode=mode, session=session, workspace=arena,
                name=f"l1_{mode}_{tokens}",
                example=lambda _r, s: torch.empty(s, dtype=torch.bfloat16, device=device),
            )
            assert ex0.plan.query.quant_mode == _expected_nvfp4_quant_mode(
                mode=mode, tokens=tokens, device=device
            )
            assert ex1.plan.query.quant_mode == "w8a8_mx"
            built[(mode, tokens)] = (ex0, ex1, x, ids, wts)

        session.tune()
        arena.release_preparation()

        ones = torch.ones(experts, dtype=torch.float32, device=device)
        for (mode, tokens), (ex0, ex1, x, ids, wts) in built.items():
            # Check MXFP8 SiTU layer 1 numerical parity (both relative L2 and cosine) against reference.
            actual_l1 = ex1(x, ids, wts)
            ref_l1 = moe_reference_w8a8_mx(
                x.float(), w13_ref, s13_ref, ones, w2_ref, s2_ref, ones,
                ids, wts, experts, hidden, local,
                a1_gscale=ones, a2_gscale=ones, activation="situ",
            )
            rel_l2 = (
                torch.linalg.vector_norm((actual_l1 - ref_l1).float())
                / torch.linalg.vector_norm(ref_l1.float())
            ).item()
            cos = torch.nn.functional.cosine_similarity(
                actual_l1.float(), ref_l1.float(), dim=-1
            ).mean().item()
            print(f"mxfp8_situ mode={mode} M={tokens} rel_l2={rel_l2:.6f} cos={cos:.6f}")
            assert torch.isfinite(actual_l1).all()
            assert rel_l2 < 0.035, f"{mode} M={tokens} rel_l2={rel_l2}"
            assert cos >= 0.9975, f"{mode} M={tokens} cos={cos}"

            # Check chained NVFP4 (layer 0) -> MXFP8 (layer 1) compiled CUDA graph capture + zero-alloc replay.
            compiled = compile_forward(lambda f0=ex0, f1=ex1, a=x, i=ids, w=wts: f1(f0(a, i, w), i, w))
            eager_chain = compiled().clone()
            g_out = torch.empty_like(eager_chain)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out.copy_(compiled())
            g_out.fill_(float("nan"))
            alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before
            assert torch.isfinite(g_out).all()
            chain_rel = (
                torch.linalg.vector_norm((g_out - eager_chain).float())
                / torch.linalg.vector_norm(eager_chain.float())
            ).item()
            assert chain_rel < (0.06 if mode == "prefill" else 0.02), (
                f"chained replay drift mode={mode} M={tokens}: {chain_rel}"
            )


@torch.no_grad()
def test_six_layer_hybrid_prepared_decoder_capture_and_replay_cuda():
    """6-layer real-checkpoint PreparedDecoder with layer 5 in MXFP8 captures and replays decode/verify/prefill."""
    _require_sm12x_capability()
    from b12x.moe import fused_moe as moe
    from ignition import runtime_patches
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.persistent import persistent_copy
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.inkling2.decoder import PreparedDecoder, Scratch
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, PAGE_TOKENS, RankGeometry
    from hyperflare_recipes.recipes.inkling2.weights import ModelWeights

    snapshot = os.getenv("FLARE_INKLING2_SNAPSHOT")
    if snapshot is None:
        pytest.skip("requires FLARE_INKLING2_SNAPSHOT")
    runtime_patches.apply()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    shard = TensorParallelShard(0, 4)
    manifest = inspect_indexed_checkpoint(Path(snapshot))
    weights = ModelWeights.load(
        manifest, device, shard=shard, layers=6, drafting=False, vision=False,
        online_mxfp8=True, online_mxfp8_scope="with-vocabulary-head",
    )
    gen = torch.Generator(device=device).manual_seed(2047)
    w13 = (torch.randn((384, 1152, 4608), device=device, generator=gen) * 0.02).to(torch.float8_e4m3fn)
    w2 = (torch.randn((384, 4608, 576), device=device, generator=gen) * 0.02).to(torch.float8_e4m3fn)
    s13 = torch.full((384, 1152, 144), 127, dtype=torch.uint8, device=device)
    s2 = torch.full((384, 4608, 18), 127, dtype=torch.uint8, device=device)
    ones = persistent_copy(torch.ones(384, dtype=torch.float32, device=device))
    plan_mx = moe.plan_weights(
        source=moe.PackedSource(format="mxfp8_e8m0_k32", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a8", nonlinearity="situ", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=384, hidden_size=4608, intermediate_size=576),
    )
    mxfp8_l5 = moe.prepare_weights(
        plan=plan_mx,
        weights=moe.PackedWeights(
            w13=w13, w2=w2, w13_block_scales=s13, w2_block_scales=s2,
            w13_global_scales=ones, w2_global_scales=ones,
        ),
    )
    layers = list(weights.layers)
    layers[5] = replace(layers[5], experts=mxfp8_l5)
    weights = replace(weights, layers=tuple(layers))

    text = weights.config.text.prefix(6).cache_config
    geometry = RankGeometry.of(text, 4)
    pool = ContinuationPool.allocate(text, geometry, 3, 24, device, storage=None, draft=None)
    arena = ScratchArena(device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="inkling2-hybrid-6l-decoder",
        workload_schema="inkling2-hybrid-6l-decoder",
        numerical_policy="default",
        autotune_effort="off",
        compile_workers=1,
    ) as session:
        session.register_scratch(arena)
        decoders = {}
        for mode, tokens, sample in (
            ("decode", 1, True),
            ("verify", 8, True),
            ("prefill", 128, False),
            ("prefill", 128, True),
            ("prefill", 2048, True),
        ):
            m = Metadata.allocate(tokens, 1, 2048 // PAGE_TOKENS, device, max_query_tokens=min(tokens, 8) if mode == "verify" else tokens)
            scratch = Scratch.allocate(weights.config, shard, tokens, 1, device)
            dec = PreparedDecoder(
                weights, None, scratch, m, pool, mode=mode, session=session,
                name=f"hybrid-{mode}-{tokens}-{'t' if sample else 'nt'}", workspace=arena,
                runtime=None, vocabulary_runtime=None, coordinator=None,
                vocabulary_parallel=True, row_shard_prefill=False, sample=sample,
            )
            assert dec.layers[0].experts.plan.query.quant_mode == _expected_nvfp4_quant_mode(
                mode=mode, tokens=tokens, device=device
            )
            assert dec.layers[5].experts.plan.query.quant_mode == "w8a8_mx"
            decoders[(mode, tokens, sample)] = (dec, m)

        session.tune()
        arena.release_preparation()

        page_ids = torch.arange(2048 // PAGE_TOKENS, dtype=torch.int32, device=device).unsqueeze(0)
        for (mode, tokens, sample), (dec, m) in decoders.items():
            pool.clear_for_preparation()
            tok = torch.ones((1, tokens), dtype=torch.int64, device=device)
            live = min(tokens, 32) if mode == "prefill" else tokens
            m.set(
                torch.tensor([0], device=device),
                torch.tensor([live], dtype=torch.int32, device=device),
                torch.tensor([1], device=device),
                page_ids, tok, torch.tensor([1], device=device),
            )
            compiled = compile_forward(lambda d=dec, md=m: d(md)[:2])
            eager_out = compiled()
            if sample:
                assert eager_out[0] is not None and torch.isfinite(eager_out[0]).all()
                assert eager_out[1] is not None and torch.isfinite(eager_out[1]).all()
                eager_logits = eager_out[1].clone()
                pool.clear_for_preparation()
                eager_repeat = compiled()[1].clone()
                repeat_rel = (
                    torch.linalg.vector_norm((eager_repeat - eager_logits).float())
                    / torch.linalg.vector_norm(eager_logits.float())
                ).item()
            else:
                assert eager_out[0] is None and eager_out[1] is None
            pool.clear_for_preparation()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out = compiled()
            pool.clear_for_preparation()
            if sample:
                g_out[1].fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            if sample:
                assert torch.isfinite(g_out[1]).all()
                rel = (
                    torch.linalg.vector_norm((g_out[1] - eager_logits).float())
                    / torch.linalg.vector_norm(eager_logits.float())
                ).item()
                cos = torch.nn.functional.cosine_similarity(
                    g_out[1].float(), eager_logits.float(), dim=-1
                ).mean().item()
                print(f"decoder mode={mode} M={tokens} repeat_rel={repeat_rel:.6f} replay_rel={rel:.6f} cos={cos:.6f}")
                assert rel <= max(0.02, 2.5 * repeat_rel), (mode, tokens, repeat_rel, rel)
                assert cos >= 0.97, (mode, tokens, cos)
