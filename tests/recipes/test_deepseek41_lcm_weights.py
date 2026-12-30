# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for DeepSeek V4.1 TP1 admission, PCIe offload collectives, LCM partitions, and W4A8 repack."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta
import os
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ignition import planning
from ignition.errors import CapacityError
from ignition.parameters import ParameterContext
from ignition.preparation import core_snapshot
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.execution import TunedBinding, TuningGraph
from ignition.preparation.rebuild_manifest import (
    declare_weights,
    weight_payload_declaration,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.tiered_moe.packer import OffloadedLayerScales
from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _capture_w4a8_resident_repack,
    _collective_runtimes,
)
from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
from hyperflare_recipes.recipes.deepseek41.recipe import (
    DeepSeek41Parameters,
    RECIPE,
    prepare as prepare_deepseek41,
)
from hyperflare_recipes.recipes.deepseek41.weights import (
    DSparkWeights,
    ExpertWeights,
    LayerWeights,
    ModelWeights,
    annotate_deepseek41_weights,
)


def _sm120_gpus(count: int) -> tuple[planning.Gpu, ...]:
    return tuple(
        planning.Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0))
        for i in range(count)
    )


def _raw_view_bytes(tensor: torch.Tensor) -> bytes:
    """Return physical byte span covered by a contiguous or permuted-contiguous view."""
    storage = tensor.untyped_storage()
    offset = tensor.storage_offset() * tensor.element_size()
    nbytes = tensor.numel() * tensor.element_size()
    raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(storage, offset, (nbytes,))
    return raw.cpu().numpy().tobytes()


def _extract_part_bytes(raw: bytes, part: dict) -> bytes:
    """Extract dense atom bytes matching Heliopause StridedAtomStream geometry."""
    outer_rows = part["outer_rows"]
    outer_stride = part["outer_stride_bytes"]
    inner_count = part["inner_count"]
    inner_stride = part["inner_stride_bytes"]
    atom_row = part["atom_row_bytes"]
    base = part["byte_offset"]
    chunks = []
    for o in range(outer_rows):
        o_base = base + o * outer_stride
        for i in range(inner_count):
            start = o_base + i * inner_stride
            end = start + atom_row
            assert 0 <= start < end <= len(raw)
            chunks.append(raw[start:end])
    return b"".join(chunks)


def test_recipe_world_size_admission_and_tp1_offload_planning():
    expected_worlds = {1, 2, 3, 4, 6}
    assert set(RECIPE.ranks) == expected_worlds
    assert set(RECIPE.plain_ranks) == expected_worlds
    for method in RECIPE.speculative_methods.values():
        assert set(method.ranks) == expected_worlds

    sm120_ctx = ParameterContext(gpus=_sm120_gpus(6))
    resident_params = RECIPE.parameters
    assert resident_params.filter_world_sizes((1, 2, 3, 4, 6), sm120_ctx) == (3, 4, 6)

    offload_params = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    assert offload_params.filter_world_sizes((1, 2, 3, 4, 6), sm120_ctx) == (1, 2, 3, 4, 6)

    one_gpu = _sm120_gpus(1)
    with pytest.raises(CapacityError):
        planning.plan(RECIPE, RECIPE.checkpoints[0], one_gpu, parameters=resident_params)

    plan = planning.plan(
        RECIPE,
        RECIPE.checkpoints[0],
        one_gpu,
        parameters=replace(offload_params, max_concurrency=1, prefill_chunk=512, reserve_bytes=0),
    )
    assert plan.world_size == 1
    assert tuple(g.index for g in plan.gpus) == (0,)


def test_preparation_config_tp1_offload_and_lcm_shards_validation():
    offload = DeepSeek41Parameters(tiered_moe_offload=TieredMoeOffloadParameters(enabled=True))
    cfg = PreparationConfig(parameters=offload, devices=(0,), lcm_shards=4)
    assert cfg.devices == (0,)
    assert cfg.lcm_shards == 4

    with pytest.raises(ValueError, match="distinct GPUs"):
        PreparationConfig(parameters=DeepSeek41Parameters(), devices=(0,))

    for bad in (0, -4, True, "4", 16, 5):
        with pytest.raises(ValueError, match="lcm_shards"):
            PreparationConfig(parameters=offload, devices=(0,), lcm_shards=bad)
    for bad in (3, 16, 10):
        with pytest.raises(ValueError, match="lcm_shards"):
            PreparationConfig(parameters=offload, devices=(0, 1), lcm_shards=bad)


def test_prepare_rank_rejects_incompatible_export_lcm_shards_before_opening_extents(monkeypatch, tmp_path):
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    from hyperflare_recipes.recipes.deepseek41.bootstrap import prepare_rank

    offload = DeepSeek41Parameters(
        tiered_moe_offload=TieredMoeOffloadParameters(
            enabled=True, predictor_mode="none", extents_dir=str(tmp_path / "ext"),
        ),
    )
    cfg = PreparationConfig(parameters=offload, devices=(0,), lcm_shards=None)

    def _forbid_configure(*args, **kwargs):
        raise AssertionError("TieredMoeAttachment.configure must not run with invalid lcm_shards")

    monkeypatch.setattr(TieredMoeAttachment, "configure", classmethod(_forbid_configure))
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.deepseek41.bootstrap.inspect_indexed_checkpoint",
        lambda _snap: SimpleNamespace(shards=(), metadata_path=tmp_path),
    )
    with core_snapshot.export_options(tmp_path / "cache", lcm_shards=16):
        with pytest.raises(ValueError, match="lcm_shards"):
            prepare_rank(tmp_path, cfg, rank=0, group=None, core_storage=SimpleNamespace())


def test_recipe_prepare_forwards_lcm_shards_and_dispatches_tp1(monkeypatch, tmp_path):
    captured = {}

    def fake_prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
        captured["snapshot"] = snapshot
        captured["config"] = config
        captured["rank"] = rank
        captured["group"] = group
        return "prepared-tp1"

    monkeypatch.setattr(
        "hyperflare_recipes.recipes.deepseek41.bootstrap.prepare_rank",
        fake_prepare_rank,
    )
    offload_params = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(
            RECIPE.parameters.tiered_moe_offload, enabled=True, predictor_mode="none",
        ),
        max_concurrency=1,
        prefill_chunk=512,
        reserve_bytes=0,
    )
    plan = planning.plan(RECIPE, RECIPE.checkpoints[0], _sm120_gpus(1), parameters=offload_params)
    with core_snapshot.export_options(tmp_path / "cache", lcm_shards=4):
        result = prepare_deepseek41(
            tmp_path, plan, compile_forwards=False, kernel_cache=tmp_path, progress=None,
        )
    assert result == "prepared-tp1"
    assert captured["rank"] == 0
    assert captured["group"] is None
    assert captured["config"].devices == (0,)
    assert captured["config"].lcm_shards == 4


def test_pcie_offload_skips_dma_all_reduce_and_sizes_collective(monkeypatch):
    calls = []

    def fake_all_reduce(group, device, *, max_tokens, hidden_size, ipc):
        calls.append(("all_reduce", max_tokens, hidden_size))
        return ("all_reduce_rt", max_tokens)

    def fake_dma_all_reduce(group, device, *, max_tokens, hidden_size, ipc):
        calls.append(("dma_all_reduce", max_tokens, hidden_size))
        return ("dma_rt", max_tokens)

    def fake_all_gather(group, device, *, max_rows, columns, ipc):
        calls.append(("all_gather", max_rows, columns))
        return ("all_gather_rt", max_rows, columns)

    def fake_result_broadcast(group, device, *, layouts, ipc):
        calls.append(("result_broadcast", len(layouts)))
        return "result_rt"

    monkeypatch.setattr(
        "hyperflare_recipes.recipes.deepseek41.bootstrap.create_all_reduce_runtime",
        fake_all_reduce,
    )
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.deepseek41.bootstrap.create_dma_all_reduce_runtime",
        fake_dma_all_reduce,
    )
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.deepseek41.bootstrap.create_all_gather_runtime",
        fake_all_gather,
    )
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.deepseek41.bootstrap.create_result_broadcast_runtime",
        fake_result_broadcast,
    )

    coord = SimpleNamespace(spans_hosts=False)
    storage = SimpleNamespace(peer_storage="peer")

    offload_cfg = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            prefill_chunk=4096,
            tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True),
        ),
        devices=(0, 1),
    )
    collective, prefill, vocab, result, draft_vocab = _collective_runtimes(
        offload_cfg, None, torch.device("cpu"),
        coordinator=coord, core_storage=storage, verification_samples=64,
    )
    assert prefill is None
    assert collective == ("all_reduce_rt", max(offload_cfg.pcie_all_reduce_tokens, offload_cfg.prefill_chunk_size))
    assert not any(kind == "dma_all_reduce" for kind, *_ in calls)
    assert vocab is not None and result is not None and draft_vocab is not None

    calls.clear()
    resident_cfg = PreparationConfig(
        parameters=replace(RECIPE.parameters, prefill_chunk=4096),
        devices=(0, 1, 2, 3),
    )
    collective, prefill, _, _, _ = _collective_runtimes(
        resident_cfg, None, torch.device("cpu"),
        coordinator=coord, core_storage=storage, verification_samples=64,
    )
    # TP=4 resident enables persistent_decode at max_tokens=128 (two-shot RS+AG,
    # 2 regions/bank), raising the oneshot buffer from pcie_all_reduce_tokens (640)
    # to the 3-bank Lamport floor (3 * 2 * 128 = 768 tokens).
    assert resident_cfg.pcie_all_reduce_tokens == 640
    assert resident_cfg.policy is not None and resident_cfg.policy.decode.persistent_decode is True
    assert collective == ("all_reduce_rt", 768)
    assert prefill is not None
    assert any(kind == "dma_all_reduce" for kind, *_ in calls)

    calls.clear()
    resident_no_pd_cfg = PreparationConfig(
        parameters=replace(RECIPE.parameters, prefill_chunk=4096),
        devices=(0, 1, 2, 3),
        policy=replace(
            resident_cfg.policy,
            decode=replace(resident_cfg.policy.decode, persistent_decode=False),
        ),
    )
    collective_no_pd, prefill_no_pd, _, _, _ = _collective_runtimes(
        resident_no_pd_cfg, None, torch.device("cpu"),
        coordinator=coord, core_storage=storage, verification_samples=64,
    )
    assert collective_no_pd == ("all_reduce_rt", resident_no_pd_cfg.pcie_all_reduce_tokens)
    assert collective_no_pd == ("all_reduce_rt", 640)
    assert prefill_no_pd is not None
    assert any(kind == "dma_all_reduce" for kind, *_ in calls)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for b12x MXFP8/WO/W4A8 packing")
def test_direct_loader_mxfp4_logical_experts_slices_checkpoint(tmp_path):
    from safetensors.torch import save_file

    hidden, inter, experts = 256, 128, 4
    torch.manual_seed(7)
    tensors = {}
    ref = []
    for e in range(experts):
        w3 = torch.randint(0, 256, (inter, hidden // 2), dtype=torch.uint8)
        w1 = torch.randint(0, 256, (inter, hidden // 2), dtype=torch.uint8)
        w2 = torch.randint(0, 256, (hidden, inter // 2), dtype=torch.uint8)
        tensors[f"layers.0.ffn.experts.{e}.w3.weight"] = w3
        tensors[f"layers.0.ffn.experts.{e}.w1.weight"] = w1
        tensors[f"layers.0.ffn.experts.{e}.w2.weight"] = w2
        ref.append((w3, w1, w2))

    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard_name))
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": {k: shard_name for k in tensors}})
    )
    manifest = inspect_indexed_checkpoint(tmp_path)
    prefixes = [f"layers.0.ffn.experts.{e}" for e in range(experts)]
    device = torch.device("cuda", 0)

    with DirectWeightLoader(manifest, device) as loader:
        full_w3, full_w1, full_w2 = loader.load_mxfp4_logical_experts(
            prefixes, hidden_size=hidden, intermediate_size=inter,
            projection_names=("w3", "w1", "w2"),
        )
        r0_w3, r0_w1, r0_w2 = loader.load_mxfp4_logical_experts(
            prefixes, hidden_size=hidden, intermediate_size=inter,
            intermediate_range=(0, 64), projection_names=("w3", "w1", "w2"),
        )
        r1_w3, r1_w1, r1_w2 = loader.load_mxfp4_logical_experts(
            prefixes, hidden_size=hidden, intermediate_size=inter,
            intermediate_range=(64, 128), projection_names=("w3", "w1", "w2"),
        )

    assert tuple(full_w3.shape) == (experts, inter, hidden // 2)
    assert tuple(full_w1.shape) == (experts, inter, hidden // 2)
    assert tuple(full_w2.shape) == (experts, hidden, inter // 2)
    assert full_w3.dtype == full_w1.dtype == full_w2.dtype == torch.uint8

    expected_w3 = torch.stack([item[0] for item in ref], dim=0)
    expected_w1 = torch.stack([item[1] for item in ref], dim=0)
    expected_w2 = torch.stack([item[2] for item in ref], dim=0)
    assert torch.equal(full_w3.cpu(), expected_w3)
    assert torch.equal(full_w1.cpu(), expected_w1)
    assert torch.equal(full_w2.cpu(), expected_w2)
    assert torch.equal(torch.cat([r0_w3, r1_w3], dim=1).cpu(), expected_w3)
    assert torch.equal(torch.cat([r0_w1, r1_w1], dim=1).cpu(), expected_w1)
    assert torch.equal(torch.cat([r0_w2, r1_w2], dim=2).cpu(), expected_w2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for b12x MXFP8/WO/NVFP4 packing")
def test_annotate_deepseek41_weights_bit_exact_across_tp1_tp2_tp4():
    from b12x.gemm import wo_projection
    from b12x.gemm.blockscaled import pack_weight
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

    device = torch.device("cuda", 0)
    torch.manual_seed(123)

    # Use real DeepSeek V4.1 attention/MLP/hidden widths and a compact vocab (1280 = 5 * 256)
    # whose TP4 slice (320) mirrors 129280 / 4 = 32320 (64 mod 128).
    vocab = 1280
    hidden = 5120
    inter = 2304
    o_groups = 8
    o_lora_rank = 1024
    num_heads = 64
    head_dim = 512
    q_lora_rank = 1536
    q_out = num_heads * head_dim

    def rand_fp8(shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)

    def rand_e8m0(shape):
        return torch.randint(110, 136, shape, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)

    def rand_bf16(shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device)

    src = {
        "embedding": rand_bf16((vocab, hidden)),
        "norm": rand_bf16((hidden,)),
        "head": rand_bf16((vocab, hidden)),
        "qkv_a_w": rand_fp8((2112, hidden)),
        "qkv_a_s": rand_e8m0((2112, hidden // 32)),
        "q_b_w": rand_fp8((q_out, q_lora_rank)),
        "q_b_s": rand_e8m0((q_out, q_lora_rank // 32)),
        "wo_a_w": rand_fp8((o_groups * o_lora_rank, 4096)),
        "wo_a_s": rand_e8m0((o_groups * o_lora_rank // 32, 4096 // 32)),
        "wo_b_w": rand_fp8((hidden, o_groups * o_lora_rank)),
        "wo_b_s": rand_e8m0((hidden // 32, o_groups * o_lora_rank // 32)),
        "q_norm": rand_bf16((q_lora_rank,)),
        "kv_norm": rand_bf16((512,)),
        "sink": rand_bf16((num_heads,)),
        "comp_v": rand_bf16((512, 512)),
        "comp_n": torch.randn((512,), dtype=torch.float32, device=device),
        "index_k": rand_bf16((128, hidden)),
        "index_norm": rand_bf16((128,)),
        "index_q_w": rand_fp8((256, q_lora_rank)),
        "index_q_s": rand_e8m0((256, q_lora_rank // 32)),
        "index_weights": rand_bf16((16, hidden)),
        "router": rand_bf16((384, hidden)),
        "correction": rand_bf16((384,)),
        "vision_correction": rand_bf16((384,)),
        "w1_w": rand_fp8((inter, hidden)),
        "w1_s": rand_e8m0((inter, hidden // 32)),
        "w3_w": rand_fp8((inter, hidden)),
        "w3_s": rand_e8m0((inter, hidden // 32)),
        "w2_w": rand_fp8((hidden, inter)),
        "w2_s": rand_e8m0((hidden, inter // 32)),
        "res": rand_bf16((hidden,)),
        "engram_w": torch.randn((hidden,), dtype=torch.float32, device=device),
        "engram_p_w": rand_fp8((hidden, 6144)),
        "engram_p_s": rand_e8m0((hidden, 6144 // 32)),
        "main_proj_w": rand_fp8((hidden, 2 * hidden)),
        "main_proj_s": rand_e8m0((hidden, 2 * hidden // 32)),
        "context_kv_w": rand_fp8((512, hidden)),
        "context_kv_s": rand_e8m0((512, hidden // 32)),
        "main_norm": rand_bf16((hidden,)),
        "draft_norm": rand_bf16((hidden,)),
        "markov_emb": rand_bf16((vocab, 64)),
        "markov_head": rand_bf16((vocab, 64)),
        "confidence_head": rand_bf16((2, hidden)),
        "vision_patch": rand_bf16((16, 16)),
    }

    cfg = ModelConfig(
        text={
            "vocab_size": vocab,
            "hidden_size": hidden,
            "o_groups": o_groups,
            "o_lora_rank": o_lora_rank,
            "num_attention_heads": num_heads,
            "head_dim": head_dim,
            "moe_intermediate_size": inter,
            "n_routed_experts": 384,
            "num_hidden_layers": 1,
            "engram_layer_ids": [0],
            "kv_source_layer_ids": [0],
            "index_source_layer_ids": [0],
        },
        quantization={"weight_block_size": [32, 32]},
        vision={"hidden_size": 16},
    )

    def build_model(world: int, rank: int, *, markov_fp8: bool = False, draft_head_mode: str = "mxfp8") -> ModelWeights:
        shard = TensorParallelShard(rank, world)
        v0, v1 = shard.padded_partition(vocab, alignment=64)
        g0, g1 = shard.padded_partition(o_groups)
        i0, i1 = shard.partition(inter, alignment=32)
        h0, h1 = shard.partition(hidden, alignment=64)
        local_g = g1 - g0
        local_i = i1 - i0

        def make_layer(*, draft: bool) -> LayerWeights:
            qkv_a = pack_weight(src["qkv_a_w"].clone(), src["qkv_a_s"].clone(), recipe="mxfp8")
            q_b = pack_weight(
                src["q_b_w"][g0 * 4096 : g1 * 4096].contiguous(),
                src["q_b_s"][g0 * 4096 : g1 * 4096].contiguous(),
                recipe="mxfp8",
            )
            output = wo_projection.pack_weights(
                src["wo_a_w"][g0 * o_lora_rank : g1 * o_lora_rank].contiguous(),
                src["wo_a_s"][g0 * (o_lora_rank // 32) : g1 * (o_lora_rank // 32)].contiguous(),
                src["wo_b_w"][:, g0 * o_lora_rank : g1 * o_lora_rank].contiguous(),
                src["wo_b_s"][:, g0 * (o_lora_rank // 32) : g1 * (o_lora_rank // 32)].contiguous(),
                groups=local_g,
                group_width=4096,
                rank=o_lora_rank,
                hidden=hidden,
                block_size=(32, 32),
            )
            attn = {
                "qkv_a": qkv_a,
                "q_b": q_b,
                "output": output,
                "q_norm": src["q_norm"].clone(),
                "kv_norm": src["kv_norm"].clone(),
                "sink": src["sink"][g0 * 8 : g1 * 8].contiguous(),
            }
            if not draft:
                attn["compressor"] = {"values": src["comp_v"].clone(), "norm": src["comp_n"].clone()}
                attn["index_k"] = src["index_k"].clone()
                attn["index_norm"] = src["index_norm"].clone()
                attn["index_q"] = pack_weight(src["index_q_w"].clone(), src["index_q_s"].clone(), recipe="mxfp8")
                attn["index_weights"] = src["index_weights"].clone()

            gate_up = pack_weight(
                torch.cat([src["w1_w"][i0:i1], src["w3_w"][i0:i1]], dim=0).contiguous(),
                torch.cat([src["w1_s"][i0:i1], src["w3_s"][i0:i1]], dim=0).contiguous(),
                recipe="mxfp8",
            )
            ka = 64 if local_i % 128 else 128
            down = pack_weight(
                src["w2_w"][:, i0:i1].contiguous(),
                src["w2_s"][:, i0 // 32 : i1 // 32].contiguous(),
                recipe="mxfp8",
                k_alignment=ka,
            )
            if draft:
                routed_experts = {"w13": rand_bf16((4, local_i, 16)), "w2": rand_bf16((4, 16, local_i))}
            else:
                routed_experts = OffloadedLayerScales(
                    layer=0,
                    num_experts=384,
                    hidden_size=hidden,
                    intermediate_size=local_i,
                    a1_gscale=torch.ones(384, dtype=torch.float32, device=device),
                    w1_alphas=torch.ones(384, dtype=torch.float32, device=device),
                    a2_gscale=torch.ones(384, dtype=torch.float32, device=device),
                    w2_alphas=torch.ones(384, dtype=torch.float32, device=device),
                )
            exp = ExpertWeights(
                router=src["router"].clone(),
                correction=src["correction"].clone(),
                experts=routed_experts,
                shared=MLPWeights(gate_up, down),
                vision_correction=src["vision_correction"].clone(),
            )
            residual = {"attn_norm.weight": src["res"].clone()}
            engram = None
            if not draft:
                engram = {
                    "weight": src["engram_w"].clone(),
                    "projection": pack_weight(
                        src["engram_p_w"][:, : 6144 // world].contiguous(),
                        src["engram_p_s"][:, : (6144 // world) // 32].contiguous(),
                        recipe="mxfp8",
                    ),
                }
                if world > 1:
                    engram["projection_full"] = pack_weight(
                        src["engram_p_w"].clone(), src["engram_p_s"].clone(), recipe="mxfp8",
                    )
            return LayerWeights(attn, exp, residual, engram)

        head_slice = src["head"][v0:v1].contiguous()
        markov_slice = src["markov_head"][v0:v1].contiguous()
        markov_head = fp8_markov_head(markov_slice) if markov_fp8 else markov_slice
        draft_head = (
            mxfp8_draft_head(head_slice)
            if draft_head_mode == "mxfp8"
            else (nvfp4_draft_head(head_slice) if draft_head_mode == "nvfp4" else None)
        )
        draft = DSparkWeights(
            layers=(make_layer(draft=True),),
            main_projection=pack_weight(
                src["main_proj_w"][h0:h1].contiguous(),
                src["main_proj_s"][h0:h1].contiguous(),
                recipe="mxfp8",
            ),
            context_kv=pack_weight(src["context_kv_w"].clone(), src["context_kv_s"].clone(), recipe="mxfp8"),
            main_norm=src["main_norm"].clone(),
            norm=src["draft_norm"].clone(),
            markov_embedding=src["markov_emb"].clone(),
            markov_head=markov_head,
            confidence_head=src["confidence_head"].clone(),
            draft_head=draft_head,
        )
        model = ModelWeights(
            config=cfg,
            shard=shard,
            embedding=src["embedding"].clone(),
            norm=src["norm"].clone(),
            head=head_slice,
            layers=(make_layer(draft=False),),
            draft=draft,
            allocated_bytes=0,
            vision={"patch": src["vision_patch"].clone()},
        )
        annotate_deepseek41_weights(model, lcm_shards=4, vocabulary_parallel_sampling=True)
        return model

    def collect_atoms(world: int, *, markov_fp8: bool = False, draft_head_mode: str = "mxfp8"):
        from ignition.preparation.rebuild_manifest import declared_views

        replicated_bytes: dict[str, bytes] = {}
        shard_bytes: dict[tuple[str, int], bytes] = {}
        opaque_names: set[str] = set()
        for rank in range(world):
            model = build_model(world, rank, markov_fp8=markov_fp8, draft_head_mode=draft_head_mode)
            decl = declare_weights(model, components=("embedding", "norm", "head", "vision", "draft"))
            payload = weight_payload_declaration(decl)
            tensors_by_name = {
                name: tensor for name, _owner, tensor, _group, _storage in declared_views(decl)
            }
            for view in payload["views"]:
                name = view["name"]
                assert "partition" in view, f"missing partition annotation on declared view {name}"
                spec = view["partition"]
                raw = _raw_view_bytes(tensors_by_name[name])
                kind = spec["kind"]
                if kind == "replicated":
                    if name in replicated_bytes:
                        assert replicated_bytes[name] == raw, f"replicated view {name} diverged across ranks at TP{world}"
                    else:
                        replicated_bytes[name] = raw
                elif kind == "partitioned":
                    assert spec["lcm_shards"] == 4
                    covered = 0
                    for part in spec["parts"]:
                        data = _extract_part_bytes(raw, part)
                        covered += len(data)
                        key = (name, part["shard_index"])
                        assert key not in shard_bytes, f"duplicate shard {key} at TP{world}"
                        shard_bytes[key] = data
                    assert covered == len(raw), f"partition parts on {name} covered {covered} != {len(raw)} bytes"
                elif kind == "opaque":
                    opaque_names.add(name)
                else:
                    raise AssertionError(f"unexpected partition kind {kind!r} on {name}")
        return replicated_bytes, shard_bytes, opaque_names

    rep1, sh1, opq1 = collect_atoms(1)
    rep2, sh2, opq2 = collect_atoms(2)
    rep4, sh4, opq4 = collect_atoms(4)

    # Every Replicated view must be bit-exact across TP1, TP2, and TP4.
    assert set(rep1) == set(rep2) == set(rep4)
    for name in rep1:
        assert rep1[name] == rep2[name] == rep4[name], f"replicated mismatch for {name}"

    # Views partitioned across all three world sizes must match bit-for-bit on shards 0..3.
    common_partitioned = {name for name, _ in sh1} & {name for name, _ in sh2} & {name for name, _ in sh4}
    assert any("head" in name for name in common_partitioned)
    assert any("q_b" in name and "scale_mma" in name for name in common_partitioned)
    assert any("wo_a.values" in name for name in common_partitioned)
    assert any("wo_a.scale_mma" in name for name in common_partitioned)
    assert any("wo_b.values" in name for name in common_partitioned)
    assert any("wo_b.scale_mma" in name for name in common_partitioned)
    assert any("shared.gate_up.weight.values" in name for name in common_partitioned)
    assert any("shared.gate_up.weight.scale_rows" in name for name in common_partitioned)
    assert any("shared.down.weight.values" in name for name in common_partitioned)
    assert any("shared.down.weight.scale_rows" in name for name in common_partitioned)
    assert any("main_projection.weight.scale_mma" in name for name in common_partitioned)
    assert any("markov_head" in name for name in common_partitioned)
    for name in common_partitioned:
        for s in range(4):
            assert sh1[(name, s)] == sh2[(name, s)] == sh4[(name, s)], f"shard {s} mismatch for {name}"

    # shared.gate_up.scale_mma and shared.down.scale_mma cannot align 128-element MMA tiles across
    # LCM=4 on N=2304 (2304 / 4 = 576, 576 % 128 != 0), so all TP ranks uniformly mark them Opaque
    # (preventing schema divergence under --fail-on-divergence while still partitioning at LCM=2/6).
    tp12_only = ({name for name, _ in sh1} & {name for name, _ in sh2}) - {name for name, _ in sh4}
    assert not tp12_only
    for suffix in ("shared.gate_up.weight.scale_mma", "shared.down.weight.scale_mma"):
        assert any(suffix in name for name in opq1), f"expected {suffix} Opaque at TP1 (lcm=4)"
        assert any(suffix in name for name in opq2), f"expected {suffix} Opaque at TP2 (lcm=4)"
        assert any(suffix in name for name in opq4), f"expected {suffix} Opaque at TP4 (lcm=4)"

    # Expected Opaque views: TP2 values_tiled, engram projections, draft experts, shared scale_mma (lcm=4).
    assert any("wo_a.values_tiled" in name for name in opq2)
    assert any("engram['projection']" in name for name in opq1)
    assert any("engram['projection_full']" in name for name in opq2)
    assert any("draft.layers[0].experts.experts" in name for name in opq1)

    # RowScaledFP8 markov_head shares shards across TP1/TP4, while NVFP4 draft_head stays Opaque.
    _, sh1_fp8, opq1_nvfp4 = collect_atoms(1, markov_fp8=True, draft_head_mode="nvfp4")
    _, sh4_fp8, opq4_nvfp4 = collect_atoms(4, markov_fp8=True, draft_head_mode="nvfp4")
    markov_views = {name for name, _ in sh1_fp8 if "markov_head" in name}
    assert any(name.endswith(".values") for name in markov_views)
    assert any(name.endswith(".scale") for name in markov_views)
    for name in markov_views:
        for s in range(4):
            assert sh1_fp8[(name, s)] == sh4_fp8[(name, s)], f"FP8 markov_head shard {s} mismatch for {name}"
    assert any("draft_head" in name for name in opq1_nvfp4)
    assert any("draft_head" in name for name in opq4_nvfp4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for b12x MXFP8 packing")
def test_annotate_mxfp8_dim1_padded_shared_down_falls_back_to_opaque():
    from b12x.gemm.blockscaled import pack_weight

    @dataclass
    class _DownBox:
        down: object

    device = torch.device("cuda", 0)
    torch.manual_seed(77)
    hidden = 5120
    inter = 2304
    local_i = inter // 4  # 576 (TP4)
    w2 = torch.randint(0, 256, (hidden, local_i), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    s2 = torch.randint(110, 136, (hidden, local_i // 32), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)

    # Simulate SM103 / k_alignment=128 where 576 is padded to 640 -> must annotate as Opaque, never Partitioned.
    down_padded = pack_weight(w2, s2, recipe="mxfp8", k_alignment=128)
    assert down_padded.in_features == 576 and down_padded.padded_in_features == 640
    assert int(down_padded.weight.values.shape[1]) == 640

    # Contrast with k_alignment=64 (SM120) where values & scale_rows remain unpadded and Partitioned.
    down_unpadded = pack_weight(w2, s2, recipe="mxfp8", k_alignment=64)
    assert down_unpadded.in_features == 576 and down_unpadded.padded_in_features == 576

    from hyperflare_recipes.recipes.deepseek41.weights import _annotate_mxfp8_dim1

    _annotate_mxfp8_dim1(down_padded, 4, (0,), unpadded=True, expected_k=local_i)
    decl_pad = declare_weights(_DownBox(down=down_padded), components=("down",))
    payload_pad = weight_payload_declaration(decl_pad)
    kinds_pad = {v["name"]: v["partition"]["kind"] for v in payload_pad["views"]}
    assert kinds_pad, "expected declared weight views for padded shared.down"
    assert all(kind == "opaque" for kind in kinds_pad.values()), f"expected all Opaque, got {kinds_pad}"
    assert any(n.endswith(".values") for n in kinds_pad)
    assert any(n.endswith(".scale_rows") for n in kinds_pad)
    assert any(n.endswith(".scale_mma") for n in kinds_pad)

    _annotate_mxfp8_dim1(down_unpadded, 4, (0,), unpadded=True, expected_k=local_i)
    decl_unpad = declare_weights(_DownBox(down=down_unpadded), components=("down",))
    payload_unpad = weight_payload_declaration(decl_unpad)
    kinds_unpad = {v["name"]: v["partition"]["kind"] for v in payload_unpad["views"]}
    assert any(n.endswith(".values") and k == "partitioned" for n, k in kinds_unpad.items())
    assert any(n.endswith(".scale_rows") and k == "partitioned" for n, k in kinds_unpad.items())
    assert any(n.endswith(".scale_mma") and k == "opaque" for n, k in kinds_unpad.items())

    # Raw MXFP8Rows without in_features/padded_in_features still falls back to Opaque when k_local != expected_k.
    _annotate_mxfp8_dim1(down_padded.weight, 4, (0,), unpadded=True, expected_k=local_i)
    decl_raw = declare_weights(_DownBox(down=down_padded.weight), components=("down",))
    kinds_raw = {v["name"]: v["partition"]["kind"] for v in weight_payload_declaration(decl_raw)["views"]}
    assert all(kind == "opaque" for kind in kinds_raw.values()), f"expected all Opaque for raw rows, got {kinds_raw}"


def _apply_strided_initializers_to_gpu(
    specs: tuple,
    gpu_buffers: dict[int, tuple[torch.Tensor, int]],
) -> None:
    """Apply 2D and 3D StridedInitializerSpec transfers directly into live GPU buffers."""
    for spec in specs:
        seg_bytes = Path(spec.source_path).read_bytes()
        for field in spec.fields:
            matched = None
            for base_addr, (buf, buf_nbytes) in gpu_buffers.items():
                if base_addr <= field.address < base_addr + buf_nbytes:
                    matched = (base_addr, buf)
                    break
            assert matched is not None, f"field address {field.address:#x} not found in GPU buffers"
            base_addr, buf = matched
            flat_cpu = buf.detach().cpu().view(torch.uint8).reshape(-1)
            rel_dst_base = field.address - base_addr
            inner_count = int(getattr(field, "inner_count", 1))
            inner_src_stride = int(getattr(field, "inner_source_stride", 0))
            inner_dst_stride = int(getattr(field, "inner_destination_stride", 0))
            for r in range(spec.record_count):
                rec_src = spec.source_offset + r * spec.record_stride + field.source_offset
                rec_dst = rel_dst_base + r * field.destination_stride
                for i in range(inner_count):
                    src_off = rec_src + i * inner_src_stride
                    dst_off = rec_dst + i * inner_dst_stride
                    chunk = seg_bytes[src_off : src_off + field.nbytes]
                    assert len(chunk) == field.nbytes
                    flat_cpu[dst_off : dst_off + field.nbytes] = torch.frombuffer(
                        bytearray(chunk), dtype=torch.uint8,
                    )
            buf.view(torch.uint8).reshape(-1).copy_(flat_cpu.to(buf.device))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for W4A8 resident repack TuningGraph")
@pytest.mark.parametrize(
    ("world_size", "intermediate_size", "expect_n64"),
    [
        (4, 576, True),   # TP4 exact N64/K64 boundary repack (C=1, 2D strided)
        (2, 1152, False), # TP2 standard 256x128 tile repack (C=2, 3D strided)
        (1, 2304, False), # TP1 standard 256x128 tile repack (C=4, 3D strided)
    ],
)
def test_capture_w4a8_resident_repack_matches_b12x_reference(
    tmp_path: Path, world_size: int, intermediate_size: int, expect_n64: bool,
):
    from b12x.moe import fused_moe as moe
    from hyperflare_recipes.components.tiered_moe.packer import TieredExpertExtentPacker, TieredMoeConfig

    device = torch.device("cuda", 0)
    torch.manual_seed(42 + world_size)
    hidden = 5120
    experts = 10  # Exercises a full 8-expert chunk and a 2-expert tail chunk.

    w1_logical = torch.randint(0, 256, (experts, 2 * intermediate_size, hidden // 2), dtype=torch.uint8, device=device)
    w2_logical = torch.randint(0, 256, (experts, hidden, intermediate_size // 2), dtype=torch.uint8, device=device)
    w1_scales = torch.randint(110, 136, (experts, 2 * intermediate_size, hidden // 32), dtype=torch.uint8, device=device)
    w2_scales = torch.randint(110, 136, (experts, hidden, intermediate_size // 32), dtype=torch.uint8, device=device)
    ones = torch.ones(experts, dtype=torch.float32, device=device)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=experts, hidden_size=hidden, intermediate_size=intermediate_size),
        constraints=moe.WeightPlanConstraints(scale_compression=None),
    )
    packed = moe.PackedWeights(
        w13=w1_logical.clone(),
        w2=w2_logical.clone(),
        w13_block_scales=w1_scales.clone(),
        w2_block_scales=w2_scales.clone(),
        w13_global_scales=ones.clone(),
        w2_global_scales=ones.clone(),
    )
    prepared = moe.prepare_weights(plan=plan, weights=packed)
    impl = prepared._impl
    assert bool(impl.representation.value.n64_repack) is expect_n64

    ref_w1 = impl.w1_fp4.clone()
    ref_w2 = impl.w2_fp4.clone()
    ref_w1s = impl.w1_blockscale.clone()
    ref_w2s = impl.w2_blockscale.clone()

    # Attach resident layer into canonical packer so StridedInitializerSpec emits real atom + SFB + flag specs.
    cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate_size,
        top_k=6,
        extents_dir=tmp_path / f"tp{world_size}_r0",
        predictor_mode="none",
        rank=0,
        world_size=world_size,
        lcm_shards=4,
        shared_base_dir=tmp_path / "shared",
        model_tag="deepseek41",
    )
    packer = TieredExpertExtentPacker(cfg)
    packer.attach_resident_layer(0, prepared)
    assert packer.uses_canonical_atoms is True

    layer = SimpleNamespace(experts=SimpleNamespace(experts=prepared))
    stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()

    # Queue delayed producer work on the caller's default stream right before capture on the
    # separate stream, without synchronizing first: _capture_w4a8_resident_repack must order its
    # warm-up and flag initialization after the caller's stream.
    torch.cuda._sleep(15_000_000)
    impl.w1_fp4.copy_(ref_w1)
    impl.w2_fp4.copy_(ref_w2)
    tuning_graphs, tuned_bindings, buffers, scratch = _capture_w4a8_resident_repack(
        (layer,),
        hidden_size=hidden,
        intermediate_size=intermediate_size,
        device=device,
        stream=stream,
        graph_pool=pool,
        core_storage=None,
        serving_graph_names=("decode1", "prefill512"),
        chunk_experts=8,
        kernel_cache=tmp_path / "kernels",
    )

    try:
        # Warmup and stream capture must not mutate live prepared GPU weights; flag starts at 0.
        assert torch.equal(impl.w1_fp4, ref_w1)
        assert torch.equal(impl.w2_fp4, ref_w2)
        assert int(buffers["w4a8_repack_needed"].item()) == 0
        assert int(buffers["w4a8_repack_ready"].item()) == 0
        assert int(buffers["w4a8_repack_status"].item()) == 0
        assert set(tuning_graphs) == {"w4a8_resident_repack"}
        tuner = tuning_graphs["w4a8_resident_repack"]
        assert isinstance(tuner, TuningGraph)
        assert tuner.outputs == ("w4a8_repack_ready",)
        assert tuner.status_buffer == "w4a8_repack_status"
        expected_binding = (TunedBinding(buffer="w4a8_repack_ready", tuning_graph="w4a8_resident_repack"),)
        assert tuned_bindings == {"decode1": expected_binding, "prefill512": expected_binding}
        assert scratch is None

        # 1. debug-serve safety: replaying while w4a8_repack_needed == 0 must NOT corrupt live b12x weights!
        with torch.cuda.stream(stream):
            tuner.graph.replay()
        stream.synchronize()
        assert torch.equal(impl.w1_fp4, ref_w1)
        assert torch.equal(impl.w2_fp4, ref_w2)
        assert int(buffers["w4a8_repack_needed"].item()) == 0
        assert int(buffers["w4a8_repack_ready"].item()) == 1
        assert int(buffers["w4a8_repack_status"].item()) == 0

        # 2. Exported core load simulation: zero GPU tensors and run all StridedInitializerSpecs (including flag=1).
        specs = packer.build_strided_initializers(repack_flag=buffers["w4a8_repack_needed"])
        assert any(s.payload_name == "shared/w4a8-repack-flag" for s in specs)
        impl.w1_fp4.zero_()
        impl.w2_fp4.zero_()
        impl.w1_blockscale.zero_()
        impl.w2_blockscale.zero_()
        buffers["w4a8_repack_needed"].zero_()
        buffers["w4a8_repack_ready"].zero_()
        buffers["w4a8_repack_status"].fill_(-1)

        gpu_targets = {
            int(t.data_ptr()): (t, t.numel() * t.element_size())
            for t in (impl.w1_fp4, impl.w2_fp4, impl.w1_blockscale, impl.w2_blockscale, buffers["w4a8_repack_needed"])
        }
        _apply_strided_initializers_to_gpu(specs, gpu_targets)
        assert int(buffers["w4a8_repack_needed"].item()) == 1
        assert not torch.equal(impl.w1_fp4, ref_w1)
        assert not torch.equal(impl.w2_fp4, ref_w2)
        assert torch.equal(impl.w1_blockscale, ref_w1s)
        assert torch.equal(impl.w2_blockscale, ref_w2s)

        with torch.cuda.stream(stream):
            tuner.graph.replay()
        stream.synchronize()
        assert torch.equal(impl.w1_fp4, ref_w1)
        assert torch.equal(impl.w2_fp4, ref_w2)
        assert int(buffers["w4a8_repack_needed"].item()) == 0
        assert int(buffers["w4a8_repack_ready"].item()) == 1
        assert int(buffers["w4a8_repack_status"].item()) == 0

        # 3. Strict idempotency: replaying a second time after repack_needed cleared to 0 leaves weights untouched.
        with torch.cuda.stream(stream):
            tuner.graph.replay()
        stream.synchronize()
        assert torch.equal(impl.w1_fp4, ref_w1)
        assert torch.equal(impl.w2_fp4, ref_w2)
        assert int(buffers["w4a8_repack_needed"].item()) == 0
        assert int(buffers["w4a8_repack_ready"].item()) == 1
        assert int(buffers["w4a8_repack_status"].item()) == 0

        # 4. w13_layout != "w13" must be rejected by _capture_w4a8_resident_repack.
        bad_impl = SimpleNamespace(
            representation=impl.representation,
            plan=SimpleNamespace(w13_layout="w31"),
            w1_fp4=impl.w1_fp4,
            w2_fp4=impl.w2_fp4,
        )
        bad_layer = SimpleNamespace(experts=SimpleNamespace(experts=SimpleNamespace(_impl=bad_impl)))
        with pytest.raises(ValueError, match="w13_layout == 'w13'"):
            _capture_w4a8_resident_repack(
                (bad_layer,),
                hidden_size=hidden,
                intermediate_size=intermediate_size,
                device=device,
                stream=stream,
                graph_pool=pool,
                core_storage=None,
                serving_graph_names=("decode1",),
                chunk_experts=8,
                kernel_cache=tmp_path / "kernels",
            )
    finally:
        tuning_graphs["w4a8_resident_repack"].graph.reset()
        packer.close()


def _pcie_offload_tp2_rank(rank: int, rendezvous: str) -> None:
    from cuda.bindings import driver as cuda_driver
    from hyperflare_recipes.components.collectives import PreparedAllReduce, PreparedChunkedAllReduce
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(minutes=5),
    )
    try:
        with CoreStorage(rank=rank, world=2, device=rank) as storage:
            coordinator = CollectivePreparation(dist.group.WORLD)
            offload_cfg = PreparationConfig(
                parameters=replace(
                    RECIPE.parameters,
                    prefill_chunk=4096,
                    tiered_moe_offload=replace(
                        RECIPE.parameters.tiered_moe_offload, enabled=True, predictor_mode="none",
                    ),
                ),
                devices=(0, 1),
            )
            collective, prefill, vocab, result, draft_vocab = _collective_runtimes(
                offload_cfg, dist.group.WORLD, device,
                coordinator=coordinator, core_storage=storage, verification_samples=64,
            )
            assert prefill is None
            assert collective is not None
            try:
                with RecordedPreparationSession(
                    device=device,
                    checkpoint="deepseek41-tp2-pcie-offload-collective",
                    workload_schema="bf16-offload-reductions",
                    numerical_policy="default",
                    coordinator=coordinator,
                    compile_workers=2,
                ) as session:
                    cases = [
                        (1, False),
                        (8, False),
                        (64, False),
                        (512, False),
                        (4096, False),
                        (4096, True),
                    ]
                    operations = []
                    for rows, chunked in cases:
                        gen = torch.Generator().manual_seed(9001 + rank * 37 + rows + int(chunked))
                        host = (torch.randint(-1024, 1025, (rows, 5120), generator=gen).float() / 1024).to(
                            torch.bfloat16
                        )
                        peers = [torch.empty_like(host) for _ in range(2)]
                        dist.all_gather(peers, host)
                        source = host.to(device)
                        output = torch.empty_like(source)
                        cls = PreparedChunkedAllReduce if chunked else PreparedAllReduce
                        op = cls(
                            source, output, runtime=collective, session=session,
                            coordinator=coordinator, name=f"offload_ar.{rows}.{'chunked' if chunked else 'direct'}",
                        )
                        expected = torch.stack(peers).float().sum(0).to(torch.bfloat16).to(device)
                        operations.append((rows, chunked, source, output, expected, op))

                    session.tune(show_progress=False)
                    stream = torch.cuda.Stream(device=device)
                    graphs = []
                    for rows, chunked, source, output, expected, op in operations:
                        op(source)
                        torch.cuda.synchronize(device)
                        stream.wait_stream(torch.cuda.current_stream(device))
                        graph = torch.cuda.CUDAGraph(keep_graph=True)
                        with collective.capture(stream=stream), session.capture(), torch.cuda.graph(graph, stream=stream):
                            op(source)
                        torch.cuda.synchronize(device)

                        # Inspect captured CUDA graph nodes: zero memcpy/peer-copy nodes allowed!
                        raw_graph = cuda_driver.CUgraph(graph.raw_cuda_graph())
                        st, _, count = cuda_driver.cuGraphGetNodes(raw_graph)
                        assert st == cuda_driver.CUresult.CUDA_SUCCESS and count > 0
                        st, nodes, _ = cuda_driver.cuGraphGetNodes(raw_graph, count)
                        assert st == cuda_driver.CUresult.CUDA_SUCCESS and len(nodes) == count
                        node_types = []
                        for node in nodes:
                            st2, ntype = cuda_driver.cuGraphNodeGetType(node)
                            assert st2 == cuda_driver.CUresult.CUDA_SUCCESS
                            node_types.append(ntype)
                        assert cuda_driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY not in node_types, (
                            f"unexpected memcpy node in PCIe offload all-reduce graph (rows={rows}, chunked={chunked}): "
                            f"{node_types}"
                        )
                        assert cuda_driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL in node_types
                        graphs.append((rows, chunked, source, output, expected, graph))

                    session.freeze()
                    for step in range(4):
                        for _, _, source, output, expected, _ in graphs:
                            source.neg_()
                            expected.neg_()
                            output.fill_(float("nan"))
                        torch.cuda.synchronize(device)
                        for rows, chunked, _source, output, expected, graph in graphs:
                            graph.replay()
                            torch.cuda.synchronize(device)
                            torch.testing.assert_close(output, expected, atol=0, rtol=0)
                        dist.barrier()
                    for _, _, _, _, _, graph in graphs:
                        graph.reset()
            finally:
                for rt in (result, draft_vocab, vocab, collective):
                    if rt is not None:
                        rt.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or torch.cuda.device_count() < 2,
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and >= 2 GPUs",
)
def test_pcie_offload_tp2_collective_bit_exact_and_zero_memcpy_nodes(tmp_path: Path):
    mp.spawn(_pcie_offload_tp2_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)


def test_deepseek41_engram_lcm_export_metadata_and_numerical_equivalence_across_tp1_tp2_tp4(tmp_path: Path):
    from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.engram import Tables
    from ignition.preparation.runtime_core import FileSource

    sizes = [17 + head * 3 for head in range(24)]
    offsets = []
    total_rows = 0
    for size in sizes:
        offsets.append(total_rows)
        total_rows += size

    geometry = SimpleNamespace(
        layer_ids=(1,),
        num_embeddings=(total_rows,),
        offsets=(tuple(offsets),),
        primes=(tuple(sizes),),
        multipliers=((1, 3, 5, 7),),
        compressed_vocab_size=64,
    )
    w_path = tmp_path / "engram_w.safetensors"
    s_path = tmp_path / "engram_s.safetensors"
    w_path.write_bytes(b"\x00" * (112 + total_rows * 256))
    s_path.write_bytes(b"\x00" * (224 + total_rows * 8))
    sources = {
        1: (
            FileSource(w_path, 112, total_rows * 256),
            FileSource(s_path, 224, total_rows * 8),
        )
    }

    def make_tables(world: int, lcm_shards: int | None) -> Tables:
        return Tables(
            geometry=geometry,
            token_map=tuple(range(64)),
            sources=sources,
            inputs={},
            mailboxes={},
            sequence=torch.zeros(1, dtype=torch.int64),
            shard=TensorParallelShard(0, world),
            row_mapping={},
            columns=torch.zeros(0, dtype=torch.int64),
            lcm_shards=lcm_shards,
        )

    # Legacy TP1 without lcm_shards keeps unpartitioned shared planes without shards.
    legacy_tp1 = make_tables(1, None).export_metadata()["tables"][0]
    assert "shards" not in legacy_tp1
    assert "weights" in legacy_tp1 and "scales" in legacy_tp1

    # Unified LCM (M=4): TP1, TP2, TP4 emit identical canonical shards and identical hash.offsets.
    metas = {
        world: make_tables(world, 4).export_metadata()["tables"][0]
        for world in (1, 2, 4)
    }
    expected_ranks = {
        1: [0, 0, 0, 0],
        2: [0, 0, 1, 1],
        4: [0, 1, 2, 3],
    }
    for world, table in metas.items():
        assert "weights" not in table and "scales" not in table
        shards = table["shards"]
        assert [s["rank"] for s in shards] == expected_ranks[world]
        assert table["hash"]["offsets"] == metas[4]["hash"]["offsets"]
        for pos, (shard, ref_shard) in enumerate(zip(shards, metas[4]["shards"], strict=True)):
            assert shard["first_row"] == ref_shard["first_row"], f"TP{world} shard {pos}"
            assert shard["rows"] == ref_shard["rows"], f"TP{world} shard {pos}"
            assert shard["weights"] == ref_shard["weights"], f"TP{world} shard {pos}"
            assert shard["scales"] == ref_shard["scales"], f"TP{world} shard {pos}"

    # End-to-end numerical equivalence across TP1, TP2, TP4 (both sharded and AllGather paths)
    # on a synthetic 24-head table with width=8 (scaled down from 256 for fast CPU validation).
    torch.manual_seed(123)
    head_dim = 8
    out_dim = 32
    tokens = 6
    table_values = torch.randn(total_rows, head_dim, dtype=torch.float32)
    wkv = torch.randn(out_dim, 24 * head_dim, dtype=torch.float32)
    # Synthesize valid raw canonical hashes in [offsets[h], offsets[h] + sizes[h]) for each token and head.
    raw_hashes = torch.stack(
        [torch.randint(offsets[h], offsets[h] + sizes[h], (tokens,), dtype=torch.int64) for h in range(24)],
        dim=1,
    )
    ref_gathered = table_values[raw_hashes].reshape(tokens, 24 * head_dim)
    ref_out = ref_gathered @ wkv.T

    # Build the 4 canonical shard buffers (identical across TP1/TP2/TP4).
    buckets = EmbeddingHeadPartition.lcm_buckets(offsets, total_rows, 4)
    canonical_shards = [
        torch.cat([table_values[start:end] for start, end in b.source_rows], dim=0)
        for b in buckets
    ]

    for world in (1, 2, 4):
        buckets_per_rank = 4 // world
        sharded_partial_sum = torch.zeros(tokens, out_dim, dtype=torch.float32)
        gathered_locals = []
        for rank in range(world):
            # Rank's multi-segment plane concatenates its assigned canonical shards.
            rank_plane = torch.cat(
                canonical_shards[rank * buckets_per_rank : (rank + 1) * buckets_per_rank], dim=0
            )
            part = EmbeddingHeadPartition.for_rank(offsets, total_rows, rank, world, lcm_shards=4)
            mapping = torch.tensor(part.row_mapping, dtype=torch.int64)

            if world == 1:
                # TP1: PreparedEngramRequests has head_indices=None -> stages natural order 0..23
                # remapped through row_mapping into the 4-segment [B_0|B_1|B_2|B_3] plane.
                starts, ends, dests = mapping.unbind(1)
                valid = (dests >= 0) & (raw_hashes >= starts) & (raw_hashes < ends)
                assert bool(valid.all())
                local_ids = raw_hashes - starts + dests
                local_emb = rank_plane[local_ids].reshape(tokens, 24 * head_dim)
                proj_heads = tuple(range(24))
            else:
                # TP2 / TP4: PreparedEngramRequests compacts heads using part.heads order.
                head_idx = torch.tensor(part.heads, dtype=torch.int64)
                sel_hashes = torch.index_select(raw_hashes, 1, head_idx)
                sel_map = torch.index_select(mapping, 0, head_idx)
                starts, ends, dests = sel_map.unbind(1)
                valid = (dests >= 0) & (sel_hashes >= starts) & (sel_hashes < ends)
                assert bool(valid.all())
                local_ids = sel_hashes - starts + dests
                local_emb = rank_plane[local_ids].reshape(tokens, len(part.heads) * head_dim)
                proj_heads = part.heads

            proj_cols = torch.tensor(
                [h * head_dim + c for h in proj_heads for c in range(head_dim)], dtype=torch.int64
            )
            proj_w = torch.index_select(wkv, 1, proj_cols)
            sharded_partial_sum += local_emb @ proj_w.T
            gathered_locals.append(local_emb)

        torch.testing.assert_close(sharded_partial_sum, ref_out, atol=1e-4, rtol=1e-4)

        if world > 1:
            # Verify AllGather + projection_full path matches exact reference too.
            full_emb = torch.cat(gathered_locals, dim=1)
            full_cols = torch.tensor(
                [
                    h * head_dim + c
                    for r in range(world)
                    for h in EmbeddingHeadPartition.rank_heads(24, r, world, lcm_shards=4)
                    for c in range(head_dim)
                ],
                dtype=torch.int64,
            )
            proj_full_w = torch.index_select(wkv, 1, full_cols)
            torch.testing.assert_close(full_emb @ proj_full_w.T, ref_out, atol=1e-4, rtol=1e-4)


def test_draft_main_projection_lcm_schema_consistent_across_tp123_and_tp1234():
    """When hidden_size=5120 is not divisible by lcm_shards*64 (LCM=6 or LCM=12),
    TP1, TP2, TP3, TP4 must agree on draft.main_projection partition schema."""
    from dataclasses import dataclass
    from types import SimpleNamespace
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.weights import (
        DSparkWeights,
        ModelWeights,
        annotate_deepseek41_weights,
        main_projection_partition,
    )
    from ignition.preparation.rebuild_manifest import lookup_partition

    @dataclass
    class _FakeMxfp8Weight:
        values: torch.Tensor
        scale_rows: torch.Tensor
        scale_mma: torch.Tensor

    @dataclass
    class _FakeLinear:
        weight: _FakeMxfp8Weight

    def make_weights(world: int, lcm: int):
        shard = TensorParallelShard(0, world)
        part = main_projection_partition(5120, shard, block_size=32)
        rows = (part[1] - part[0]) if part is not None else 5120
        main_proj = _FakeLinear(
            weight=_FakeMxfp8Weight(
                values=torch.zeros((rows, 5120), dtype=torch.uint8),
                scale_rows=torch.zeros((rows, 160), dtype=torch.uint8),
                scale_mma=torch.zeros((32, 4, rows // 128, 4, 40, 1), dtype=torch.uint8),
            )
        )
        draft = DSparkWeights(
            layers=(),
            main_projection=main_proj,
            context_kv=torch.zeros((4, 4)),
            main_norm=torch.zeros((4,)),
            norm=torch.zeros((4,)),
            markov_embedding=torch.zeros((4,)),
            markov_head=torch.zeros((4, 4)),
        )
        cfg = SimpleNamespace(
            text={"hidden_size": 5120, "vocab_size": 129280, "o_groups": 32, "moe_intermediate_size": 2304},
            quantization={"weight_block_size": [32, 32]},
        )
        w = ModelWeights(
            config=cfg,
            embedding=torch.zeros((4, 4)),
            layers=(),
            norm=torch.zeros((4,)),
            head=torch.zeros((4, 4)),
            draft=draft,
            vision=None,
            shard=shard,
            allocated_bytes=0,
            replicated_attention=None,
        )
        annotate_deepseek41_weights(w, lcm_shards=lcm)
        return type(lookup_partition(main_proj.weight.values)).__name__

    # LCM=6 (TP1,2,3) and LCM=12 (TP1,2,3,4): all worlds must agree on Opaque.
    assert {make_weights(w, 6) for w in (1, 2, 3)} == {"Opaque"}
    assert {make_weights(w, 12) for w in (1, 2, 3, 4)} == {"Opaque"}
    # Pure TP1,3 (LCM=3): no world shards main_projection, so all worlds share Replicated.
    assert {make_weights(w, 3) for w in (1, 3)} == {"Replicated"}
    # Pure TP1,2,4 (LCM=4): 5120 % 256 == 0, so all worlds share Partitioned.
    assert {make_weights(w, 4) for w in (1, 2, 4)} == {"Partitioned"}


def test_vocabulary_parallel_world_sizes_and_tp1_dfly2_rejection(monkeypatch):
    from ignition.errors import UsageError
    from ignition.parameters import SpeculationParameters

    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_dcp_supports_tp3", staticmethod(lambda: False))

    sm120 = _sm120_gpus(4)
    sm121 = tuple(
        planning.Gpu(i, "NVIDIA GB10", f"GB10-{i}", 121 << 30, 110 << 30, (12, 1), integrated=True)
        for i in range(4)
    )

    resident_vp = replace(RECIPE.parameters, vocabulary_parallel_sampling=True)
    ctx_res_sm120 = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=sm120)
    assert resident_vp._allowed_vocabulary_parallel_world_sizes(ctx_res_sm120) == (2, 4, 6)
    resident_vp.validate(replace(ctx_res_sm120, world_size=2, gpus=sm120[:2]))
    with pytest.raises(UsageError, match="has no TP1 gather"):
        resident_vp.validate(replace(ctx_res_sm120, world_size=1, gpus=sm120[:1]))

    offload_vp = replace(
        resident_vp,
        tiered_moe_offload=replace(resident_vp.tiered_moe_offload, enabled=True),
    )
    assert offload_vp._allowed_vocabulary_parallel_world_sizes(ctx_res_sm120) == (1, 2, 4, 6)
    assert offload_vp.filter_world_sizes((1, 2, 3, 4, 6), ctx_res_sm120) == (1, 2, 4, 6)
    offload_vp.validate(replace(ctx_res_sm120, world_size=1, gpus=sm120[:1]))
    offload_vp.validate(replace(ctx_res_sm120, world_size=2, gpus=sm120[:2]))
    assert PreparationConfig(parameters=offload_vp, devices=(0,)).devices == (0,)

    ctx_sm121 = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=sm121)
    assert resident_vp._allowed_vocabulary_parallel_world_sizes(ctx_sm121) == (2, 3, 4, 6)
    assert offload_vp._allowed_vocabulary_parallel_world_sizes(ctx_sm121) == (1, 2, 3, 4, 6)

    dfly2_offload_vp = replace(
        offload_vp,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=5,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
            method="dfly2",
        ),
    )
    assert dfly2_offload_vp._allowed_vocabulary_parallel_world_sizes(ctx_res_sm120) == (2, 4, 6)
    with pytest.raises(UsageError, match="has no TP1 gather"):
        dfly2_offload_vp.validate(replace(ctx_res_sm120, world_size=1, gpus=sm120[:1]))
    with pytest.raises(ValueError, match="DFly2 requires tensor parallelism"):
        PreparationConfig(parameters=dfly2_offload_vp, devices=(0,), draft_checkpoint="/tmp/dfly2")
    assert PreparationConfig(
        parameters=dfly2_offload_vp, devices=(0, 1), draft_checkpoint="/tmp/dfly2",
    ).devices == (0, 1)


def test_tp4_shared_extents_adjust_headroom_bytes_guards_chunk_sm121_and_large_vram(tmp_path):
    base = planning.HEADROOM_BYTES
    chunk_excess = 512 << 20
    sm120_96g = _sm120_gpus(4)
    sm120_141g = tuple(
        planning.Gpu(i, "RTX PRO 141G", f"BIG-{i}", 141 << 30, 140 << 30, (12, 0))
        for i in range(4)
    )
    sm121_spark = tuple(
        planning.Gpu(i, "NVIDIA GB10", f"GB10-{i}", 121 << 30, 110 << 30, (12, 1), integrated=True)
        for i in range(4)
    )

    shared_params = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(
            RECIPE.parameters.tiered_moe_offload, enabled=False, extents_dir=str(tmp_path / "ext"),
        ),
    )
    offload_params = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(
            RECIPE.parameters.tiered_moe_offload, enabled=True, extents_dir=str(tmp_path / "ext"),
        ),
    )
    resident_params = RECIPE.parameters

    def _ctx(gpus, world_size=4):
        return ParameterContext(
            recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=gpus, world_size=world_size, command="export",
        )

    # TP=4 shared-extents on 96 GiB discrete SM120 subtracts base headroom while keeping chunk excess.
    assert shared_params.adjust_headroom_bytes(base, _ctx(sm120_96g)) == 0
    assert shared_params.adjust_headroom_bytes(base + chunk_excess, _ctx(sm120_96g)) == chunk_excess

    # End-to-end planning verifies default prefill_chunk=4096 vs prefill_chunk=8192 (+512 MiB).
    plan_4k = planning.plan(
        RECIPE, RECIPE.checkpoints[0], sm120_96g,
        parameters=replace(shared_params, prefill_chunk=4096, reserve_bytes=0),
    )
    plan_8k = planning.plan(
        RECIPE, RECIPE.checkpoints[0], sm120_96g,
        parameters=replace(shared_params, prefill_chunk=8192, reserve_bytes=0),
    )
    assert plan_4k.headroom_bytes == 0
    assert plan_8k.headroom_bytes == chunk_excess

    # Plain resident, offload-enabled, SM121 unified-memory, >100 GiB GPUs, and empty GPUs stay unchanged.
    assert resident_params.adjust_headroom_bytes(base, _ctx(sm120_96g)) == base
    assert offload_params.adjust_headroom_bytes(base, _ctx(sm120_96g)) == base
    assert shared_params.adjust_headroom_bytes(base, _ctx(sm121_spark)) == base
    assert shared_params.adjust_headroom_bytes(base, _ctx(sm120_141g)) == base
    assert shared_params.adjust_headroom_bytes(base, _ctx(())) == base
    assert shared_params.adjust_headroom_bytes(base, _ctx(sm120_96g[:3], world_size=3)) == base


def test_shared_mlp_scale_mma_lcm_annotations_across_lcm2_4_6_12():
    """For moe_intermediate_size=2304, shared.{gate_up,down}.weight.scale_mma stays Partitioned
    at LCM=2/6 (1152/384 % 128 == 0) and uniformly falls back to Opaque at LCM=4/12 (576/192 % 128 != 0)."""
    from ignition.preparation.rebuild_manifest import lookup_partition

    @dataclass
    class _FakeMxfp8Weight:
        values: torch.Tensor
        scale_rows: torch.Tensor
        scale_mma: torch.Tensor

    @dataclass
    class _FakeLinear:
        weight: _FakeMxfp8Weight

    hidden = 256
    inter = 2304
    o_groups = 8
    o_lora_rank = 128

    def annotate_kinds(world: int, lcm: int) -> dict[str, str]:
        shard = TensorParallelShard(0, world)
        local_i = inter // world
        local_g = max(1, (o_groups + world - 1) // world)
        q_b = _FakeLinear(
            weight=_FakeMxfp8Weight(
                values=torch.zeros((local_g * 128, 128), dtype=torch.uint8),
                scale_rows=torch.zeros((local_g * 128, 4), dtype=torch.uint8),
                scale_mma=torch.zeros((32, 4, local_g, 4, 1, 1), dtype=torch.uint8),
            )
        )
        wo_a = _FakeMxfp8Weight(
            values=torch.zeros((local_g * o_lora_rank, 128), dtype=torch.uint8),
            scale_rows=torch.zeros((local_g * o_lora_rank, 4), dtype=torch.uint8),
            scale_mma=torch.zeros((32, 4, local_g, 4, 1, 1), dtype=torch.uint8),
        )
        wo_b = _FakeLinear(
            weight=_FakeMxfp8Weight(
                values=torch.zeros((hidden, local_g * o_lora_rank), dtype=torch.uint8),
                scale_rows=torch.zeros((hidden, local_g * o_lora_rank // 32), dtype=torch.uint8),
                scale_mma=torch.zeros((32, 4, hidden // 128, 4, local_g, 1), dtype=torch.uint8),
            )
        )
        gate_up = _FakeLinear(
            weight=_FakeMxfp8Weight(
                values=torch.zeros((2 * local_i, hidden), dtype=torch.uint8),
                scale_rows=torch.zeros((2 * local_i, hidden // 32), dtype=torch.uint8),
                scale_mma=torch.zeros((32, 4, (2 * local_i + 127) // 128, 4, hidden // 128, 1), dtype=torch.uint8),
            )
        )
        down = _FakeLinear(
            weight=_FakeMxfp8Weight(
                values=torch.zeros((hidden, local_i), dtype=torch.uint8),
                scale_rows=torch.zeros((hidden, local_i // 32), dtype=torch.uint8),
                scale_mma=torch.zeros((32, 4, hidden // 128, 4, (local_i + 127) // 128, 1), dtype=torch.uint8),
            )
        )
        layer = LayerWeights(
            attention={
                "qkv_a": torch.zeros((4, 4)),
                "q_b": q_b,
                "output": SimpleNamespace(wo_a=wo_a, wo_b=wo_b, groups=local_g),
                "q_norm": torch.zeros((4,)),
                "kv_norm": torch.zeros((4,)),
                "sink": torch.zeros((local_g * 8,)),
            },
            experts=ExpertWeights(
                router=torch.zeros((4, 4)),
                correction=torch.zeros((4,)),
                vision_correction=None,
                shared=SimpleNamespace(gate_up=gate_up, down=down),
                experts=torch.zeros((4,)),
            ),
            residual=torch.zeros((4,)),
            engram=None,
        )
        cfg = SimpleNamespace(
            text={
                "hidden_size": hidden,
                "vocab_size": 1280,
                "o_groups": o_groups,
                "o_lora_rank": o_lora_rank,
                "moe_intermediate_size": inter,
                "n_routed_experts": 384,
            },
            quantization={"weight_block_size": [32, 32]},
        )
        weights = ModelWeights(
            config=cfg,
            embedding=torch.zeros((4, 4)),
            layers=(layer,),
            norm=torch.zeros((4,)),
            head=torch.zeros((1280 // world, 4)),
            draft=None,
            vision=None,
            shard=shard,
            allocated_bytes=0,
            replicated_attention=None,
        )
        annotate_deepseek41_weights(weights, lcm_shards=lcm)
        return {
            "gate_up.values": type(lookup_partition(gate_up.weight.values)).__name__,
            "gate_up.scale_rows": type(lookup_partition(gate_up.weight.scale_rows)).__name__,
            "gate_up.scale_mma": type(lookup_partition(gate_up.weight.scale_mma)).__name__,
            "down.values": type(lookup_partition(down.weight.values)).__name__,
            "down.scale_rows": type(lookup_partition(down.weight.scale_rows)).__name__,
            "down.scale_mma": type(lookup_partition(down.weight.scale_mma)).__name__,
        }

    for lcm, worlds, expected_scale_mma in (
        (2, (1, 2), "Partitioned"),
        (6, (1, 2, 3, 6), "Partitioned"),
        (4, (1, 2, 4), "Opaque"),
        (12, (1, 2, 3, 4, 6), "Opaque"),
    ):
        for w in worlds:
            kinds = annotate_kinds(w, lcm)
            assert kinds == {
                "gate_up.values": "Partitioned",
                "gate_up.scale_rows": "Partitioned",
                "gate_up.scale_mma": expected_scale_mma,
                "down.values": "Partitioned",
                "down.scale_rows": "Partitioned",
                "down.scale_mma": expected_scale_mma,
            }, f"unexpected shared MLP partition schema for lcm={lcm}, world={w}: {kinds}"
