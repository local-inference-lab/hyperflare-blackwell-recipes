# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for DeepSeek V4.1 prepared-weight rebuild and CSF catalog registration."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from b12x._lib.quant.csf_blocks import BlockStorageLayout, CsfBlockPayload, Nvfp4CompactBlockPlane
from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
from b12x.gemm.blockscaled._linear import MXFP8LinearWeight, MXFP8Rows
from b12x.moe.fused_moe._impl import B12XFP4ExpertWeights
from b12x.moe.fused_moe.weights import PreparedExperts
from b12x.sequence import engram as b12x_engram

from hyperflare_recipes.components import weights as _component_weights  # noqa: F401 - registers CONTAINER_FIELDS
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import prepared_weights as pw
from hyperflare_recipes.recipes.deepseek41 import recipe as ds41_recipe
from hyperflare_recipes.recipes.deepseek41.engram import EmbeddingHeadPartition, Tables
from hyperflare_recipes.recipes.deepseek41.prepared_weights import (
    _infer_w4a8_weight_pack,
    _load_steering_from_views,
    load_prepared_model_weights,
    reconstruct_model_config,
)
from hyperflare_recipes.recipes.deepseek41.steering import LayerSteering
from ignition.preparation import provenance
from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS, declare_weights, declared_views


def _make_engram_manifest(*, world_size: int = 4, lcm_shards: int | None = None) -> dict:
    geom = b12x_engram.build_geometry(
        layer_ids=(1, 14),
        base_table_size=16000000,
        compressed_vocab_size=99092,
    )
    buckets = EmbeddingHeadPartition.resolve_lcm_shards(24, world_size, lcm_shards)
    buckets_per_rank = buckets // world_size
    tables = []
    for idx, layer in enumerate(geom.layer_ids):
        rows = geom.num_embeddings[idx]
        offsets = [0] * 24
        shards = []
        first = 0
        for bucket, part in enumerate(EmbeddingHeadPartition.lcm_buckets(geom.offsets[idx], rows, buckets)):
            for head in part.heads:
                offsets[head] = first + part.row_mapping[head][2]
            if buckets > 1:
                shards.append(
                    {
                        "rank": bucket // buckets_per_rank,
                        "first_row": first,
                        "rows": part.rows,
                        "weights": [{"path": f"/tmp/engram-l{layer}.safetensors", "offset": first * 256, "nbytes": part.rows * 256}],
                        "scales": [{"path": f"/tmp/engram-l{layer}.safetensors", "offset": first * 8, "nbytes": part.rows * 8}],
                    }
                )
            first += part.rows
        entry = {
            "layer": layer,
            "rows": rows,
            "embedding_width": 256,
            "scale_block": 32,
            "encoding": "FP8_E4M3_E8M0",
            "hash": {
                "method": "XOR_MODULO",
                "orders": [o for o in (2, 3, 4) for _ in range(8)],
                "multipliers": list(geom.multipliers[idx]),
                "primes": list(geom.primes[idx]),
                "offsets": offsets,
            },
        }
        if shards:
            entry["shards"] = shards
        else:
            entry["weights"] = [{"path": f"/tmp/engram-l{layer}.safetensors", "offset": 0, "nbytes": rows * 256}]
            entry["scales"] = [{"path": f"/tmp/engram-l{layer}.safetensors", "offset": 0, "nbytes": rows * 8}]
        tables.append(entry)
    return {
        "token_map": [0, 1, 2, 3],
        "pad_token_id": 2,
        "compressed_vocabulary": 99092,
        "tables": tables,
    }


def _add_mxfp8_rows(views: dict[str, torch.Tensor], prefix: str, out_f: int, in_f: int) -> None:
    views[f"{prefix}.values"] = torch.zeros((out_f, in_f), dtype=torch.uint8)
    views[f"{prefix}.scale_mma"] = torch.zeros((out_f, max(1, in_f // 32)), dtype=torch.uint8)


def _add_mxfp8_linear(views: dict[str, torch.Tensor], prefix: str, out_f: int, in_f: int) -> None:
    _add_mxfp8_rows(views, f"{prefix}.weight", out_f, in_f)


def _add_wo(views: dict[str, torch.Tensor], prefix: str, *, groups: int = 2, group_width: int = 8, rank: int = 4, hidden: int = 16) -> None:
    views[f"{prefix}.wo_a.values"] = torch.zeros((rank, group_width, groups), dtype=torch.uint8)
    views[f"{prefix}.wo_a.scale_mma"] = torch.zeros((rank, 1, groups), dtype=torch.uint8)
    views[f"{prefix}.wo_b.values"] = torch.zeros((hidden, rank), dtype=torch.uint8)
    views[f"{prefix}.wo_b.scale_mma"] = torch.zeros((hidden, 1), dtype=torch.uint8)


def _add_nvfp4_linear(views: dict[str, torch.Tensor], prefix: str, out_f: int, in_f: int) -> None:
    views[f"{prefix}.values"] = torch.zeros((out_f, in_f // 2), dtype=torch.uint8)
    views[f"{prefix}.scale_mma"] = torch.zeros((out_f, max(1, in_f // 16)), dtype=torch.uint8)
    views[f"{prefix}.global_scale"] = torch.ones((1,), dtype=torch.float32)


def _add_layer_views(
    views: dict[str, torch.Tensor],
    prefix: str,
    layer: int,
    *,
    config,
    local_intermediate: int,
    draft: bool = False,
    with_engram_full: bool = True,
    with_dense_scales: bool = True,
) -> None:
    text = config.text
    attn = f"{prefix}.attention"
    _add_mxfp8_linear(views, f"{attn}['qkv_a']", 16, text["hidden_size"])
    _add_mxfp8_linear(views, f"{attn}['q_b']", 16, text["q_lora_rank"])
    _add_wo(views, f"{attn}['output']", hidden=text["hidden_size"])
    views[f"{attn}['q_norm']"] = torch.ones((8,), dtype=torch.bfloat16)
    views[f"{attn}['kv_norm']"] = torch.ones((8,), dtype=torch.bfloat16)
    views[f"{attn}['sink']"] = torch.zeros((8,), dtype=torch.bfloat16)
    if not draft and layer in text["kv_source_layer_ids"]:
        views[f"{attn}['compressor']['values']"] = torch.zeros((4, 4), dtype=torch.bfloat16)
        views[f"{attn}['compressor']['norm']"] = torch.ones((4,), dtype=torch.bfloat16)
        if text["compress_ratios"][layer] == 2:
            views[f"{attn}['compressor']['gates']"] = torch.ones((4,), dtype=torch.bfloat16)
        views[f"{attn}['index_k']"] = torch.zeros((4, 4), dtype=torch.bfloat16)
        views[f"{attn}['index_norm']"] = torch.ones((4,), dtype=torch.bfloat16)
    if not draft and layer in text["index_source_layer_ids"]:
        _add_mxfp8_linear(views, f"{attn}['index_q']", 8, text["q_lora_rank"])
        views[f"{attn}['index_weights']"] = torch.zeros((8,), dtype=torch.bfloat16)

    exp = f"{prefix}.experts"
    impl = f"{exp}.experts._impl"
    num_experts = config.draft.experts if draft else text["n_routed_experts"]
    views[f"{impl}.a1_gscale"] = torch.ones((num_experts,), dtype=torch.float32)
    views[f"{impl}.a2_gscale"] = torch.ones((num_experts,), dtype=torch.float32)
    views[f"{impl}.w1_fp4"] = torch.zeros((num_experts, 2 * local_intermediate, text["hidden_size"] // 8), dtype=torch.int32)
    views[f"{impl}.w2_fp4"] = torch.zeros((num_experts, text["hidden_size"], local_intermediate // 8), dtype=torch.int32)
    views[f"{impl}.w1_alphas"] = torch.ones((num_experts,), dtype=torch.float32)
    views[f"{impl}.w2_alphas"] = torch.ones((num_experts,), dtype=torch.float32)
    if with_dense_scales:
        views[f"{impl}.w1_blockscale"] = torch.zeros((num_experts, 4), dtype=torch.uint8)
        views[f"{impl}.w2_blockscale"] = torch.zeros((num_experts, 4), dtype=torch.uint8)
    _add_mxfp8_linear(views, f"{exp}.shared.gate_up", 2 * local_intermediate, text["hidden_size"])
    _add_mxfp8_linear(views, f"{exp}.shared.down", text["hidden_size"], local_intermediate)
    views[f"{exp}.router"] = torch.zeros((num_experts, text["hidden_size"]), dtype=torch.bfloat16)
    views[f"{exp}.correction"] = torch.zeros((num_experts,), dtype=torch.float32)

    res = f"{prefix}.residual"
    for name in (
        "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
        "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
        "attn_norm.weight", "ffn_norm.weight",
    ):
        views[f"{res}[{name!r}]"] = torch.ones((4,), dtype=torch.bfloat16)

    if not draft and layer in text["engram_layer_ids"]:
        eng = f"{prefix}.engram"
        _add_mxfp8_linear(views, f"{eng}['projection']", 16, 16)
        views[f"{eng}['weight']"] = torch.ones((16,), dtype=torch.bfloat16)
        if with_engram_full:
            _add_mxfp8_linear(views, f"{eng}['projection_full']", 16, 16)


def _make_mini_config(*, layers: int = 2, engram_layers: tuple[int, ...] = (1,), with_draft: bool = True):
    text = {
        "num_hidden_layers": layers,
        "hidden_size": 256,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "num_attention_heads": 64,
        "moe_intermediate_size": 256,
        "n_routed_experts": 4,
        "swiglu_limit": 10.0,
        "kv_source_layer_ids": [0],
        "index_source_layer_ids": [0],
        "compress_ratios": [2] + [0] * (layers - 1),
        "engram_layer_ids": list(engram_layers),
        "engram_vocab_size": 16000000,
        "engram_compressed_vocab_size": 99092,
        "engram_num_embeddings": [384006168, 384016682][: len(engram_layers)],
    }
    draft = SimpleNamespace(layers=1, experts=4) if with_draft else None
    return SimpleNamespace(
        layers=layers,
        text=text,
        draft=draft,
        vision=None,
        require_planned_attention_schedule=lambda: None,
    )


def _make_fake_importer(views: dict[str, torch.Tensor], *, specs: dict | None = None, tuning_graphs=()):
    view_specs = {}
    for name in views:
        if specs and name in specs:
            view_specs[name] = specs[name]
        else:
            view_specs[name] = SimpleNamespace(memory="device", packing=None, sources=())
    catalog = SimpleNamespace(views=view_specs, external_extents=(), tuning_graphs=frozenset(tuning_graphs))
    return SimpleNamespace(
        rank_catalog=lambda r=0: catalog,
        load_views=lambda **kw: dict(views),
    )


def test_csf_containers_registered_and_enumerated_by_declare_weights():
    assert "nvfp4_csf" in CONTAINER_FIELDS["b12x.moe.fused_moe._impl.B12XFP4ExpertWeights"]
    assert "first" in CONTAINER_FIELDS["b12x._lib.quant.nvfp4_csf.Nvfp4CsfDecoder"]
    assert "scales" in CONTAINER_FIELDS["b12x._lib.quant.csf_blocks.Nvfp4CompactBlockPlane"]
    assert "storage" in CONTAINER_FIELDS["b12x._lib.quant.csf_blocks.CsfBlockPayload"]

    s1 = torch.zeros(64, dtype=torch.uint8)
    s2 = torch.zeros(64, dtype=torch.uint8)
    p1 = Nvfp4CompactBlockPlane(CsfBlockPayload(s1, 576, 160, 768, "mxfp4", True, 3, 3, 2), layout=0)
    p2 = Nvfp4CompactBlockPlane(CsfBlockPayload(s2, 5120, 18, 384, "mxfp4", True, 3, 3, 1), layout=0)
    decoder = Nvfp4CsfDecoder(
        first=p1,
        second=p2,
        programs=(),
        routing_programs=(),
        active=torch.zeros(1, dtype=torch.int32),
    )
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._impl import (
        PreparedWeightLayout,
        _PreparedW4A8Weights,
        _PreparedWeightRepresentation,
    )

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=4, hidden_size=5120, intermediate_size=576),
        constraints=moe.WeightPlanConstraints(scale_compression="csf"),
    )
    w1_fp4 = torch.zeros(4, 8, dtype=torch.int32)
    w2_fp4 = torch.zeros(4, 4, dtype=torch.int32)
    w1_bs = torch.empty(0, device="meta")
    w2_bs = torch.empty(0, device="meta")
    rep = _PreparedWeightRepresentation(
        quant_mode="w4a8_mx",
        layout=PreparedWeightLayout.QMMA_REPACKED,
        value=_PreparedW4A8Weights(
            w13_rp=w1_fp4,
            w13_sfb=w1_bs,
            w2_rp=w2_fp4,
            w2_sfb=w2_bs,
            num_experts=4,
            hidden_size=5120,
            intermediate_size=576,
            params_dtype=torch.bfloat16,
            n64_repack=True,
        ),
    )
    impl = B12XFP4ExpertWeights(
        plan=plan._impl,
        a1_gscale=torch.ones(4),
        w1_fp4=w1_fp4,
        w1_blockscale=w1_bs,
        w1_alphas=torch.ones(4),
        a2_gscale=torch.ones(4),
        w2_fp4=w2_fp4,
        w2_blockscale=w2_bs,
        w2_alphas=torch.ones(4),
        representation=rep,
        nvfp4_csf=decoder,
    )
    experts = PreparedExperts(plan=plan, _impl=impl)
    decl = declare_weights({"experts": experts}, components=("experts",))
    view_names = {name for name, *_ in declared_views(decl)}
    assert "experts._impl.nvfp4_csf.first.scales.storage" in view_names
    assert "experts._impl.nvfp4_csf.second.scales.storage" in view_names
    assert "experts._impl.w1_fp4" in view_names


def test_deepseek41_recipe_declares_rebuild_and_reconstructs_config():
    assert ds41_recipe.RECIPE.rebuild is ds41_recipe.rebuild

    fake_engram = _make_engram_manifest(world_size=4)
    fake_cat = SimpleNamespace(
        views={
            "weights.vision['vision.patch']": None,
            "weights.draft.main_projection.weight.values": None,
        },
        external_extents=(),
    )
    fake_importer = SimpleNamespace(
        rank_catalog=lambda r=0: fake_cat,
        engram_manifest=lambda: fake_engram,
        serving_contract={"max_sequence_tokens": 1048576},
    )
    cfg = reconstruct_model_config(fake_importer, rank=0)
    assert cfg.layers == 40
    assert cfg.vision is not None
    assert cfg.draft.layers == 3
    assert cfg.draft.block_size == 5
    assert cfg.draft.noise_token == 128799
    assert cfg.draft.target_layers == (37, 38, 39)
    assert cfg.text["rms_norm_eps"] == 1e-20
    assert cfg.text["rope_theta"] == 10000
    assert cfg.text["compress_rope_theta"] == 160000
    assert cfg.text["rope_scaling"]["rope_type"] == "yarn"
    assert cfg.text["swiglu_limit"] == 10.0
    assert cfg.text["routed_scaling_factor"] == 1.5
    assert cfg.text["hc_sinkhorn_iters"] == 20
    assert cfg.text["hc_eps"] == 1e-6
    assert cfg.text["engram_layer_ids"] == [1, 14]
    assert cfg.text["engram_vocab_size"] == 16000000
    assert cfg.text["engram_compressed_vocab_size"] == 99092

    geom = b12x_engram.build_geometry(
        layer_ids=tuple(cfg.text["engram_layer_ids"]),
        base_table_size=cfg.text["engram_vocab_size"],
        compressed_vocab_size=cfg.text["engram_compressed_vocab_size"],
    )
    assert geom.num_embeddings == (384006168, 384016682)

    # Unsupported source cores fail closed up front.
    for bad_cat, match in (
        (SimpleNamespace(views={"weights.layers[0].experts.experts._impl.gate_suh": None}, external_extents=()), "EXL3"),
        (SimpleNamespace(views={"weights.embedding": None}, external_extents=({"id": 1},)), "TrellisMX"),
        (SimpleNamespace(views={"weights.draft.dfly2_norm": None}, external_extents=()), "DFly2"),
    ):
        bad_importer = SimpleNamespace(
            rank_catalog=lambda r=0, c=bad_cat: c,
            engram_manifest=lambda: fake_engram,
            serving_contract={"max_sequence_tokens": 1048576},
        )
        with pytest.raises(ValueError, match=match):
            reconstruct_model_config(bad_importer, rank=0)


def test_infer_w4a8_weight_pack_prefers_packing_parameters_and_falls_back():
    # Main-exported canonical_presplit TP4 core records weight_pack on packing.parameters with no piece_encoding.
    spec_main = SimpleNamespace(
        packing=SimpleNamespace(format="w4a8_qmma", parameters={"weight_pack": "canonical_presplit"}),
        sources=(SimpleNamespace(piece_encoding=""),),
    )
    assert _infer_w4a8_weight_pack(spec_main) == "canonical_presplit"

    spec_std = SimpleNamespace(
        packing=SimpleNamespace(format="w4a8_qmma", parameters={"weight_pack": "standard"}),
        sources=(),
    )
    assert _infer_w4a8_weight_pack(spec_std) == "standard"

    spec_legacy_piece = SimpleNamespace(
        packing=SimpleNamespace(format="w4a8_qmma", parameters={}),
        sources=(SimpleNamespace(piece_encoding="w4a8_qmma_canonical_presplit_n256_k128_v1"),),
    )
    assert _infer_w4a8_weight_pack(spec_legacy_piece) == "canonical_presplit"

    spec_format = SimpleNamespace(
        packing=SimpleNamespace(format="w4a8_qmma_canonical_presplit", parameters={}),
        sources=(),
    )
    assert _infer_w4a8_weight_pack(spec_format) == "canonical_presplit"

    spec_param_format = SimpleNamespace(
        packing=SimpleNamespace(format="w4a8_qmma", parameters={"format": "w4a8_qmma_canonical_presplit"}),
        sources=(),
    )
    assert _infer_w4a8_weight_pack(spec_param_format) == "canonical_presplit"


def test_deepseek41_rebuild_rejects_offload_extents_dir():
    from hyperflare_recipes.recipes.deepseek41 import recipe as ds41_recipe
    from ignition.errors import UsageError

    plan = SimpleNamespace(
        parameters=SimpleNamespace(
            tiered_moe_offload=SimpleNamespace(enabled=False, uses_shared_extents=True),
        ),
        speculation=None,
    )
    with pytest.raises(UsageError, match="--offload-extents-dir"):
        ds41_recipe.rebuild(None, plan, compile_forwards=False, kernel_cache=None, progress=None)


def test_load_steering_from_views_matches_layer_steering_fields():
    alpha = torch.tensor([0.5], dtype=torch.float32)
    direction = torch.ones((16,), dtype=torch.float32)
    gain_delta = torch.zeros((16,), dtype=torch.float32)
    sidecar = _load_steering_from_views(
        {
            "weights.steering.layers[7].alpha_tensor": alpha,
            "weights.steering.layers[7].direction": direction,
            "weights.steering.layers[7].attention_gain_delta": gain_delta,
        }
    )
    assert sidecar is not None
    assert list(sidecar.layers.keys()) == [7]
    entry = sidecar.layers[7]
    assert isinstance(entry, LayerSteering)
    assert entry.alpha_tensor is alpha
    assert entry.direction is direction
    assert entry.attention_gain_delta is gain_delta
    assert len(sidecar.sha256) == 32

    with pytest.raises(ValueError, match="attention_gain_delta"):
        _load_steering_from_views(
            {
                "weights.steering.layers[7].alpha_tensor": alpha,
                "weights.steering.layers[7].direction": direction,
            }
        )


def test_load_prepared_model_weights_replicated_attention_engram_host_provenance_and_repack(monkeypatch):
    monkeypatch.setattr(pw, "annotate_deepseek41_weights", lambda *a, **kw: None)
    cfg = _make_mini_config(layers=2, engram_layers=(1,), with_draft=True)
    shard = TensorParallelShard(0, 4)
    interval = shard.partition(cfg.text["moe_intermediate_size"], alignment=32)
    local_inter = interval[1] - interval[0]

    views: dict[str, torch.Tensor] = {
        "weights.embedding": torch.arange(32, dtype=torch.bfloat16).reshape(4, 8),
        "weights.norm": torch.ones((256,), dtype=torch.bfloat16),
        "weights.head": torch.zeros((16, 256), dtype=torch.bfloat16),
    }
    provenance.record(views["weights.embedding"], tensor_name="model.embed_tokens.weight")
    for i in range(cfg.layers):
        _add_layer_views(views, f"weights.layers[{i}]", i, config=cfg, local_intermediate=local_inter, with_engram_full=False)
    _add_layer_views(views, "weights.draft.layers[0]", 0, config=cfg, local_intermediate=local_inter, draft=True)
    _add_mxfp8_linear(views, "weights.draft.main_projection", 256, 256)
    _add_mxfp8_linear(views, "weights.draft.context_kv", 32, 256)
    views["weights.draft.main_norm"] = torch.ones((256,), dtype=torch.bfloat16)
    views["weights.draft.norm"] = torch.ones((256,), dtype=torch.bfloat16)
    views["weights.draft.markov_embedding"] = torch.zeros((16, 256), dtype=torch.bfloat16)
    views["weights.draft.confidence_head"] = torch.zeros((2, 256), dtype=torch.bfloat16)
    views["weights.draft.markov_head.values"] = torch.zeros((16, 256), dtype=torch.float8_e4m3fn)
    views["weights.draft.markov_head.scale"] = torch.ones((16,), dtype=torch.float32)
    _add_nvfp4_linear(views, "weights.draft.draft_head", 16, 256)
    # Replicated attention with sink_full + wo_b_full (bare MXFP8Rows) + q_b_full/output_full.
    views["weights.replicated_attention[0]['sink_full']"] = torch.zeros((256,), dtype=torch.bfloat16)
    _add_mxfp8_linear(views, "weights.replicated_attention[0]['q_b_full']", 16, 32)
    _add_wo(views, "weights.replicated_attention[0]['output_full']", hidden=256)
    _add_mxfp8_rows(views, "weights.replicated_attention[0]['wo_b_full']", 256, 8)

    # Mark layer 0 w1_fp4 with packing.format="w4a8_qmma" AND tuning_graphs={"w4a8_resident_repack"} to verify
    # Blocker #1: canonical repack still runs and records updated weight_pack provenance for chained rebuilds.
    w1_key = "weights.layers[0].experts.experts._impl.w1_fp4"
    provenance.record(views[w1_key], tensor_name="layers.0.mlp.experts.w13", packing="w4a8_qmma")
    specs = {
        w1_key: SimpleNamespace(
            memory="device",
            packing=SimpleNamespace(format="w4a8_qmma", parameters={}),
            sources=(),
        )
    }
    repack_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        pw,
        "_repack_canonical_w4a8_inplace",
        lambda w1, w2, **kw: repack_calls.append(
            {
                "num_experts": int(w1.shape[0]),
                "canonical_presplit": bool(kw["canonical_presplit"]),
                "world_size": kw["world_size"],
                "synchronize": kw["synchronize"],
                "scratch_id": id(kw["repack_scratch"]),
            }
        ),
    )
    monkeypatch.setattr(pw, "supports_w4a8_canonical_presplit", lambda: True)

    allocated_host: dict[str, torch.Tensor] = {}

    def host_allocator(name, shape, dtype):
        buf = torch.empty(shape, dtype=dtype)
        allocated_host[name] = buf
        return SimpleNamespace(host_view=buf, device_view=buf)

    policy = SimpleNamespace(
        memory=SimpleNamespace(
            embed_host=True,
            vision_host=False,
            markov_embed_host=False,
            engram_projection_gather=False,
            engram_full_projection=False,
            rep_wob=True,
        )
    )
    importer = _make_fake_importer(views, specs=specs, tuning_graphs=("w4a8_resident_repack",))
    loaded = load_prepared_model_weights(
        importer,
        cfg,
        torch.device("cpu"),
        shard=shard,
        dspark=True,
        confidence=True,
        expert_scale_compression=None,
        draft_head_quantization="nvfp4",
        markov_head_quantization="fp8",
        row_shard_attention=True,
        zero_rep_attention=True,
        engram_full_projection=False,
        host_allocator=host_allocator,
        policy=policy,
    )
    # Backbone layers repacked with shared repack_scratch and deferred sync; draft not repacked; provenance updated.
    assert len(repack_calls) == cfg.layers
    assert all(c["synchronize"] is False for c in repack_calls)
    assert len({c["scratch_id"] for c in repack_calls}) == 1
    w1_prov = provenance.lookup(loaded.layers[0].experts.experts._impl.w1_fp4)
    assert (
        w1_prov is not None
        and w1_prov["packing"] == "w4a8_qmma_canonical_presplit"
        and w1_prov["packing_parameters"]["format"] == "w4a8_qmma_canonical_presplit"
    )
    # zero_rep_attention=True retains sink_full and bare MXFP8Rows wo_b_full (when rep_wob=True) without q_b_full/output_full.
    assert loaded.replicated_attention is not None
    assert set(loaded.replicated_attention[0].keys()) == {"sink_full", "wo_b_full"}
    assert isinstance(loaded.replicated_attention[0]["wo_b_full"], MXFP8Rows)
    # engram_full_projection=False keeps neither projection_full nor projection_gather.
    assert "projection_full" not in loaded.layers[1].engram
    assert "projection_gather" not in loaded.layers[1].engram
    # Host-parked embedding keeps restored provenance on the re-homed device_view.
    assert "weights.embedding" in allocated_host
    assert loaded.embedding is allocated_host["weights.embedding"]
    emb_prov = provenance.lookup(loaded.embedding)
    assert emb_prov is not None and emb_prov["sources"][0]["tensor"] == "model.embed_tokens.weight"

    # engram_full_projection=True with projection_full missing and engram_projection_gather=False must fail closed.
    with pytest.raises(ValueError, match="projection_full"):
        load_prepared_model_weights(
            importer, cfg, torch.device("cpu"), shard=shard, dspark=True,
            markov_head_quantization="fp8", draft_head_quantization="nvfp4",
            engram_full_projection=True, policy=policy,
        )

    # engram_full_projection=True with engram_projection_gather=True sets projection_gather=True.
    gather_policy = SimpleNamespace(
        memory=SimpleNamespace(
            embed_host=False,
            vision_host=False,
            markov_embed_host=False,
            engram_projection_gather=True,
            engram_full_projection=True,
            rep_wob=False,
        )
    )
    loaded_gather = load_prepared_model_weights(
        importer, cfg, torch.device("cpu"), shard=shard, dspark=True,
        markov_head_quantization="fp8", draft_head_quantization="nvfp4",
        engram_full_projection=True, policy=gather_policy,
    )
    assert loaded_gather.layers[1].engram["projection_gather"] is True
    assert "projection_full" not in loaded_gather.layers[1].engram

    # engram_full_projection=False drops projection_full AND disables projection_gather even if present in views/policy.
    views_with_full = dict(views)
    _add_mxfp8_linear(views_with_full, "weights.layers[1].engram['projection_full']", 16, 16)
    importer_with_full = _make_fake_importer(views_with_full, specs=specs)
    loaded_no_full = load_prepared_model_weights(
        importer_with_full, cfg, torch.device("cpu"), shard=shard, dspark=True,
        markov_head_quantization="fp8", draft_head_quantization="nvfp4",
        engram_full_projection=False, policy=gather_policy,
    )
    assert "projection_full" not in loaded_no_full.layers[1].engram
    assert "projection_gather" not in loaded_no_full.layers[1].engram

    # engram_full_projection=True with projection_full present and gather=False loads MXFP8LinearWeight projection_full.
    loaded_with_full = load_prepared_model_weights(
        importer_with_full, cfg, torch.device("cpu"), shard=shard, dspark=True,
        markov_head_quantization="fp8", draft_head_quantization="nvfp4",
        engram_full_projection=True, policy=policy,
    )
    assert isinstance(loaded_with_full.layers[1].engram["projection_full"], MXFP8LinearWeight)
    assert "projection_gather" not in loaded_with_full.layers[1].engram

    # Fail-closed validation on mismatched flags and expert geometry.
    with pytest.raises(ValueError, match="markov-head-quantization"):
        load_prepared_model_weights(
            importer, cfg, torch.device("cpu"), shard=shard, dspark=True,
            markov_head_quantization=None, draft_head_quantization="nvfp4",
            engram_full_projection=False,
        )
    with pytest.raises(ValueError, match="draft-head-quantization"):
        load_prepared_model_weights(
            importer, cfg, torch.device("cpu"), shard=shard, dspark=True,
            markov_head_quantization="fp8", draft_head_quantization=None,
            engram_full_projection=False,
        )
    views_no_conf = {k: v for k, v in views.items() if k != "weights.draft.confidence_head"}
    with pytest.raises(ValueError, match="confidence_head"):
        load_prepared_model_weights(
            _make_fake_importer(views_no_conf), cfg, torch.device("cpu"), shard=shard,
            dspark=True, confidence=True, markov_head_quantization="fp8", draft_head_quantization="nvfp4",
            engram_full_projection=False,
        )

    # Expert view geometry, contiguity, and scale shape mismatches fail closed up front.
    views_bad_w1 = dict(views)
    views_bad_w1[w1_key] = torch.zeros((4, 8), dtype=torch.int32)
    with pytest.raises(ValueError, match="byte counts"):
        load_prepared_model_weights(
            _make_fake_importer(views_bad_w1), cfg, torch.device("cpu"), shard=shard, dspark=False,
            engram_full_projection=False,
        )
    views_noncontig = dict(views)
    views_noncontig[w1_key] = views[w1_key].transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous"):
        load_prepared_model_weights(
            _make_fake_importer(views_noncontig), cfg, torch.device("cpu"), shard=shard, dspark=False,
            engram_full_projection=False,
        )
    views_bad_alpha = dict(views)
    views_bad_alpha["weights.layers[0].experts.experts._impl.w1_alphas"] = torch.ones((2,), dtype=torch.float32)
    with pytest.raises(ValueError, match="w1_alphas"):
        load_prepared_model_weights(
            _make_fake_importer(views_bad_alpha), cfg, torch.device("cpu"), shard=shard, dspark=False,
            engram_full_projection=False,
        )


def test_tables_prepare_from_core_validates_sharding_and_roundtrips_metadata(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import engram as engram_mod

    monkeypatch.setattr(engram_mod, "_supports_advisory_prefetch", lambda: True)
    monkeypatch.setattr(engram_mod, "persistent_zeros", lambda shape, dtype, device: torch.zeros(shape, dtype=dtype))
    monkeypatch.setattr(engram_mod, "persistent_copy", lambda tensor: tensor.clone())
    monkeypatch.setattr(
        engram_mod.ReadinessTimings,
        "allocate",
        staticmethod(lambda frame, count: SimpleNamespace(buffers=lambda: {})),
    )

    manifest_tp4 = _make_engram_manifest(world_size=4, lcm_shards=None)
    cfg = SimpleNamespace(
        text={
            "engram_layer_ids": [1, 14],
            "engram_vocab_size": 16000000,
            "engram_compressed_vocab_size": 99092,
            "engram_num_embeddings": [384006168, 384016682],
        }
    )
    importer = SimpleNamespace(engram_manifest=lambda: manifest_tp4)

    def host_allocator(name, shape, dtype):
        buf = torch.zeros(shape, dtype=dtype)
        return SimpleNamespace(host_view=buf, device_view=buf)

    tables = Tables.prepare_from_core(
        importer,
        cfg,
        tokens=8,
        device=torch.device("cpu"),
        sequence=torch.zeros(1, dtype=torch.int64),
        frame=torch.zeros(1, dtype=torch.int32),
        host_allocator=host_allocator,
        shard=TensorParallelShard(0, 4),
        lcm_shards=None,
        engram_staging_host=True,
    )
    assert tables.resident_catalog() is None
    exported = tables.export_metadata()
    assert exported["compressed_vocabulary"] == 99092
    assert len(exported["tables"]) == 2
    assert exported["tables"][0]["prefetch_buffer"] == "engram_1_prefetch"
    assert len(exported["tables"][0]["shards"]) == 4

    # Mismatched target lcm_shards (e.g., 12 vs 4-bucket manifest) must fail closed.
    with pytest.raises(ValueError, match="do not match target sharding"):
        Tables.prepare_from_core(
            importer,
            cfg,
            tokens=8,
            device=torch.device("cpu"),
            sequence=torch.zeros(1, dtype=torch.int64),
            frame=torch.zeros(1, dtype=torch.int32),
            host_allocator=host_allocator,
            shard=TensorParallelShard(0, 4),
            lcm_shards=12,
            engram_staging_host=True,
        )

    # Single-TP rebuild from a unified 12-bucket source core (lcm_shards=None) must preserve
    # the source core's 12-bucket head ordering and row offsets across all ranks (including rank > 0),
    # while an explicit mismatched lcm_shards=4 still fails closed.
    manifest_lcm12 = _make_engram_manifest(world_size=4, lcm_shards=12)
    importer_lcm12 = SimpleNamespace(engram_manifest=lambda: manifest_lcm12)
    tables_r1 = Tables.prepare_from_core(
        importer_lcm12,
        cfg,
        tokens=8,
        device=torch.device("cpu"),
        sequence=torch.zeros(1, dtype=torch.int64),
        frame=torch.zeros(1, dtype=torch.int32),
        host_allocator=host_allocator,
        shard=TensorParallelShard(1, 4),
        lcm_shards=None,
        engram_staging_host=True,
    )
    assert tables_r1.lcm_shards == 12
    assert (tables_r1.columns[::256] // 256).tolist() == [3, 15, 4, 16, 5, 17]
    exported_lcm12 = tables_r1.export_metadata()
    assert len(exported_lcm12["tables"][0]["shards"]) == 12
    expected_part_l1 = EmbeddingHeadPartition.for_rank(
        tables_r1.geometry.offsets[0],
        tables_r1.geometry.num_embeddings[0],
        1,
        4,
        lcm_shards=12,
    )
    assert tables_r1.row_mapping[1].tolist() == [list(row) for row in expected_part_l1.row_mapping]

    # Explicit mismatched lcm_shards=4 against a 12-bucket source manifest still fails closed.
    with pytest.raises(ValueError, match="do not match target sharding"):
        Tables.prepare_from_core(
            importer_lcm12,
            cfg,
            tokens=8,
            device=torch.device("cpu"),
            sequence=torch.zeros(1, dtype=torch.int64),
            frame=torch.zeros(1, dtype=torch.int32),
            host_allocator=host_allocator,
            shard=TensorParallelShard(1, 4),
            lcm_shards=4,
            engram_staging_host=True,
        )

    # Disagreement across layers on shard counts fails closed.
    bad_manifest = {
        **manifest_lcm12,
        "tables": [manifest_lcm12["tables"][0], manifest_tp4["tables"][1]],
    }
    with pytest.raises(ValueError, match="disagree on shard counts"):
        engram_mod.infer_source_lcm_shards(bad_manifest, world_size=4)


def _make_zero_exception_csf_storage(rows: int, columns: int, num_experts: int, device: torch.device) -> torch.Tensor:
    layout = BlockStorageLayout(rows, columns, num_experts, "mxfp4", True)
    size = (layout.source_records + 15) & ~15
    buf = np.zeros(size, dtype=np.uint8)
    buf[:8] = np.array([layout.source_records], dtype="<u8").view(np.uint8)
    return torch.from_numpy(buf).to(device)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_cuda_repack_canonical_w4a8_and_csf_decoder_prepare():
    """Exercise GPU-only _repack_canonical_w4a8_inplace and Nvfp4CsfDecoder.prepare on CUDA."""
    device = torch.device("cuda", 0)
    num_experts = 4
    hidden_size = 256
    local_intermediate = 64  # n64_repack=True, destination=3

    w1_raw = torch.randint(0, 1 << 30, (num_experts, 2 * local_intermediate, hidden_size // 8), dtype=torch.int32, device=device)
    w2_raw = torch.randint(0, 1 << 30, (num_experts, hidden_size, local_intermediate // 8), dtype=torch.int32, device=device)
    w1_before = w1_raw.clone()
    w2_before = w2_raw.clone()

    prefix = "weights.layers[0].experts.experts"
    impl = f"{prefix}._impl"
    views = {
        f"{impl}.a1_gscale": torch.ones((num_experts,), dtype=torch.float32, device=device),
        f"{impl}.a2_gscale": torch.ones((num_experts,), dtype=torch.float32, device=device),
        f"{impl}.w1_fp4": w1_raw,
        f"{impl}.w2_fp4": w2_raw,
        f"{impl}.w1_alphas": torch.ones((num_experts,), dtype=torch.float32, device=device),
        f"{impl}.w2_alphas": torch.ones((num_experts,), dtype=torch.float32, device=device),
        f"{impl}.nvfp4_csf.first.scales.storage": _make_zero_exception_csf_storage(
            local_intermediate, hidden_size // 32, num_experts * 2, device,
        ),
        f"{impl}.nvfp4_csf.second.scales.storage": _make_zero_exception_csf_storage(
            hidden_size, local_intermediate // 32, num_experts, device,
        ),
    }
    scale_scratch: dict = {}
    repack_scratch: dict = {}
    prepared = pw._build_prepared_experts(
        views,
        prefix,
        num_experts=num_experts,
        hidden_size=hidden_size,
        local_intermediate=local_intermediate,
        swiglu_limit=10.0,
        scale_compression="csf",
        scale_scratch=scale_scratch,
        device=device,
        world_size=3,
        canonical_repack_available=True,
        repack_scratch=repack_scratch,
    )
    torch.cuda.current_stream(device).synchronize()
    assert prepared._impl.nvfp4_csf is not None
    assert isinstance(prepared._impl.nvfp4_csf, Nvfp4CsfDecoder)
    assert len(prepared._impl.nvfp4_csf.programs) == 2
    # TP3 caps repack scratch to 2 experts.
    scratch_entries = [v for k, v in repack_scratch.items() if k[0] == "scratch"]
    assert len(scratch_entries) == 1
    expected_max_words = max(2 * local_intermediate * (hidden_size // 8), hidden_size * (local_intermediate // 8))
    assert scratch_entries[0].numel() == 2 * expected_max_words
    # Repack mutated raw logical words in place and updated provenance.
    assert not torch.equal(w1_raw, w1_before)
    assert not torch.equal(w2_raw, w2_before)
    w1_prov = provenance.lookup(w1_raw)
    assert (
        w1_prov is not None
        and w1_prov["packing"] == "w4a8_qmma_canonical_presplit"
        and w1_prov["packing_parameters"]["format"] == "w4a8_qmma_canonical_presplit"
    )


@pytest.mark.parametrize("drain_fails", [False, True])
def test_rebuild_rank_outer_handler_drains_before_closing_dcp(monkeypatch, drain_fails):
    import gc
    import weakref

    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds41_bootstrap

    events: list[object] = []
    device = torch.device("cuda:1")
    refs = []

    class _Owner:
        def __init__(self, name: str):
            self.name = name

        def close(self) -> None:
            events.append(self.name)

    def fail_outside_capture(snapshot, config, *, _dcp_cleanup, **kwargs):
        subgroup = _Owner("subgroup")
        gather = _Owner("gather")
        refs.extend((weakref.ref(subgroup), weakref.ref(gather)))
        _dcp_cleanup.extend((ds41_bootstrap._ProcessGroupCloser([subgroup]), gather))
        raise RuntimeError("outer rebuild failure")

    def fake_sync(dev=None):
        if drain_fails:
            events.append(("failed drain", dev))
            raise RuntimeError("drain failed")
        events.append(("sync", dev))

    monkeypatch.setattr(ds41_bootstrap, "_prepare_rank_impl", fail_outside_capture)
    monkeypatch.setattr(torch.cuda, "synchronize", fake_sync)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda pg: events.append("destroy"))

    with pytest.raises(RuntimeError, match="drain failed" if drain_fails else "outer rebuild failure"):
        ds41_bootstrap.rebuild_rank(
            object(),
            SimpleNamespace(autotune_effort="off", devices=(1,)),
            rank=0,
            group=object(),
        )
    if drain_fails:
        gc.collect()
        assert all(ref() is not None for ref in refs)
        assert events == [("failed drain", device)]
    else:
        assert events == [("sync", device), "gather", "destroy"]


@pytest.mark.parametrize(
    ("packing_format", "piece_encoding", "presplit_supported", "expected_pack"),
    [
        ("w4a8_qmma", "", True, "canonical_presplit"),
        ("w4a8_qmma", "", False, "standard"),
        ("w4a8_qmma", "w4a8_qmma_n256_k128_v1", True, "standard"),
        ("w4a8_qmma", "w4a8_qmma_canonical_presplit_n256_k128_v1", True, "canonical_presplit"),
        ("mxfp4_native", "", True, "standard"),
    ],
)
def test_build_prepared_experts_infers_canonical_presplit_for_bare_w4a8_qmma(
    monkeypatch,
    packing_format: str,
    piece_encoding: str,
    presplit_supported: bool,
    expected_pack: str,
):
    from ignition.preparation.prepared_weights import PackingSpec
    from hyperflare_recipes.recipes.deepseek41 import prepared_weights as ds41_pw

    monkeypatch.setattr(
        ds41_pw,
        "supports_w4a8_canonical_presplit",
        lambda: presplit_supported,
    )
    prefix = "layers.0.moe.experts"
    impl_prefix = f"{prefix}._impl"
    num_experts, hidden_size, local_intermediate = 2, 256, 576
    views = {
        f"{impl_prefix}.a1_gscale": torch.ones(num_experts, dtype=torch.float32),
        f"{impl_prefix}.a2_gscale": torch.ones(num_experts, dtype=torch.float32),
        f"{impl_prefix}.w1_fp4": torch.zeros(
            (num_experts, 2 * local_intermediate, hidden_size // 2), dtype=torch.uint8
        ),
        f"{impl_prefix}.w2_fp4": torch.zeros(
            (num_experts, hidden_size, local_intermediate // 2), dtype=torch.uint8
        ),
        f"{impl_prefix}.w1_blockscale": torch.zeros(
            (num_experts, 2 * local_intermediate, hidden_size // 32), dtype=torch.uint8
        ),
        f"{impl_prefix}.w2_blockscale": torch.zeros(
            (num_experts, hidden_size, local_intermediate // 32), dtype=torch.uint8
        ),
        f"{impl_prefix}.w1_alphas": torch.ones(num_experts, dtype=torch.float32),
        f"{impl_prefix}.w2_alphas": torch.ones(num_experts, dtype=torch.float32),
    }
    sources = (
        (SimpleNamespace(tensor="model.layers.0.mlp.experts.0.gate_proj.weight", piece_encoding=piece_encoding),)
        if piece_encoding
        else ()
    )
    w1_spec = SimpleNamespace(
        packing=PackingSpec(format=packing_format, group_size=32),
        sources=sources,
    )
    catalog = SimpleNamespace(views={f"{impl_prefix}.w1_fp4": w1_spec})

    experts = ds41_pw._build_prepared_experts(
        views,
        prefix,
        num_experts=num_experts,
        hidden_size=hidden_size,
        local_intermediate=local_intermediate,
        swiglu_limit=None,
        scale_compression=None,
        scale_scratch=None,
        canonical_repack_available=False,
        catalog=catalog,
        device=torch.device("cpu"),
        world_size=4,
    )
    assert experts._impl.representation.value.weight_pack == expected_pack


def test_rebuild_rejects_nvfp4_engram_source_core_and_flags():
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.deepseek41 import engram as ds41_engram
    from hyperflare_recipes.recipes.deepseek41 import prepared_weights as ds41_pw
    from hyperflare_recipes.recipes.deepseek41 import recipe as ds41_recipe

    nvfp4_manifest = {
        "token_map": [0, 1, 2, 3],
        "pad_token_id": 2,
        "compressed_vocabulary": 4,
        "tables": [
            {
                "layer": 1,
                "rows": 4096,
                "embedding_width": 128,
                "scale_block": 16,
                "encoding": ds41_engram.ENGRAM_NVFP4_ENCODING,
                "hash": {"offsets": [0] * 24},
            }
        ],
    }
    importer = SimpleNamespace(
        rank_catalog=lambda rank: SimpleNamespace(external_extents=(), views={}),
        engram_manifest=lambda: nvfp4_manifest,
        serving_contract={"max_sequence_tokens": 1048576},
    )
    with pytest.raises(ValueError, match="FP8_E4M3_E8M0"):
        ds41_pw.reconstruct_model_config(importer, rank=0)

    fake_plan = SimpleNamespace(
        parameters=SimpleNamespace(
            tiered_moe_offload=SimpleNamespace(uses_shared_extents=False),
            engram_quantization="nvfp4",
            engram_presharded=None,
            trellismx_duo_layout=None,
        ),
        speculation=None,
    )
    with pytest.raises(UsageError, match="--engram-quantization nvfp4"):
        ds41_recipe.rebuild(importer, fake_plan, compile_forwards=False, kernel_cache=None, progress=None)


