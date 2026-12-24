# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and roundtrip parity tests for flagship `Recipe.rebuild` and shared weight reconstruction."""

from __future__ import annotations

import hashlib
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest
import torch

from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight
from b12x.gemm.blockscaled._iq2_xs import BlockQuantLinearWeight
from b12x.gemm.blockscaled._linear import MXFP4LinearWeight, MXFP8LinearWeight, MXFP8Rows
from b12x.moe import fused_moe
from b12x.moe.fused_moe._impl import (
    B12XFP4ExpertWeights,
    PreparedWeightLayout,
    _PreparedW4A8Weights,
    _PreparedWeightRepresentation,
)

from hyperflare_recipes.components.dflash2_weights import DraftLayerWeights, DraftWeights
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prepared_weights import (
    PreparedViewStore,
    materialize_rebuild_frontend_and_assets,
    rebuild_identity,
    reconstruct_dflash2_weights,
    reconstruct_linear_weight,
    reconstruct_mlp_weights,
    reconstruct_module_weights,
    reconstruct_steering_sidecar,
    reconstruct_tether_weights,
)
from hyperflare_recipes.components.steering import LayerSteeringV2, SteeringSidecarV2
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
from hyperflare_recipes.components.tether_weights import TetherLayerWeights, TetherWeights
from hyperflare_recipes.components.weights import GroupedLinearWeights, MLPWeights
from hyperflare_recipes.recipes import recipes as all_official_recipes
from ignition.cli.config import Configuration
from ignition.cli.rebuild import resolve_rebuild_model, resolve_rebuild_parameters
from ignition.preparation.prepared_weights import (
    PreparedCoreSource,
    PreparedWeightImporter,
    RankWeightCatalog,
)
from ignition.preparation.rebuild_manifest import (
    WeightDeclaration,
    declare_weights,
    declared_views,
    rebuild_weights_metadata,
    weight_views,
)
from ignition.preparation.tuning_replicas import _resolve_recipe

_WIRED_FLAGSHIP_RECIPES = (
    "qwen38_dense",
    "qwen35_dense",
    "qwen35_08b",
    "inkling2",
    "inkling2_mini",
    "nemotron_h",
    "glm53",
    "glm54",
    "gemma4",
    "mistral5",
)


def _tensor_bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-exact tensor equality supporting FP8 tensors on CPU."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _store_from_declared(
    declared,
    *,
    rank: int = 0,
    memory_by_name: dict[str, str] | None = None,
    external_extents: tuple[dict[str, Any], ...] = (),
) -> PreparedViewStore:
    """Build a `PreparedViewStore` from `declare_weights(...)` or a dict, preserving aliases."""
    metadata = rebuild_weights_metadata(declared)
    if isinstance(declared, WeightDeclaration):
        tensor_map = {
            name: tensor
            for name, _owner, tensor, _group, _storage in declared_views(declared)
            if tensor.device.type != "meta" and tensor.numel() > 0
        }
    else:
        tensor_map = {
            name: tensor
            for name, _owner, tensor in weight_views(declared)
            if tensor.device.type != "meta" and tensor.numel() > 0
        }

    alloc_ids: dict[int, int] = {}
    views_raw: list[dict[str, Any]] = []
    tensors: dict[str, torch.Tensor] = {}
    for entry in metadata["tensors"]:
        name = entry["name"]
        tensor = tensor_map[name]
        base_ptr = tensor.untyped_storage().data_ptr()
        alloc_idx = alloc_ids.setdefault(base_ptr, len(alloc_ids))
        offset = int(entry["address"]) - base_ptr
        views_raw.append(
            {
                "name": name,
                "group": entry.get("group", ""),
                "dtype": entry["dtype"],
                "element_bytes": entry["element_bytes"],
                "shape": list(entry["shape"]),
                "stride": list(entry["stride"]),
                "layout_type": entry.get("layout_type", ""),
                "allocation": alloc_idx,
                "allocation_name": f"alloc-{alloc_idx}",
                "memory": (memory_by_name or {}).get(name, "device"),
                "offset": offset,
                "nbytes": int(entry["extent"]),
                "storage_class": "weights",
                "packing": entry.get("packing"),
                "sources": entry.get("sources", []),
                "padding": entry.get("padding", []),
                "statistics_domain": entry.get("statistics_domain", ""),
            }
        )
        tensors[name] = tensor

    catalog = RankWeightCatalog.from_dict(
        {
            "rank": rank,
            "version": 1,
            "views": views_raw,
            "unavailable": list(metadata.get("unavailable", ())),
            "external_extents": list(external_extents),
        }
    )
    return PreparedViewStore(catalog, tensors)


def _fake_importer(
    *,
    recipe_name: str = "qwen38_dense",
    model_identity: str = "org/model",
    core_id: str = "deadbeef" * 8,
    tensor_parallel: int = 1,
    parameters: dict[str, Any] | None = None,
    frontend: dict[str, Any] | None = None,
    assets: dict[str, bytes] | None = None,
    served_names: list[str] | None = None,
    max_sequence_tokens: int = 8192,
) -> PreparedWeightImporter:
    asset_blobs = assets if assets is not None else {"tokenizer": b"{}", "chat_template": b"{{ messages }}"}
    asset_entries = [
        {"name": name, "sha256": hashlib.sha256(blob).hexdigest(), "nbytes": len(blob)}
        for name, blob in sorted(asset_blobs.items())
    ]

    class _FakeNative:
        def read_asset(self, name: str) -> bytes:
            return asset_blobs[name]

        def close(self) -> None:
            pass

    source_spec = PreparedCoreSource(
        source="/tmp/fake-core",
        profiles=({"publisher": "test", "public_key": "00" * 32},),
        deployment="sm120-tp1",
        tensor_parallel=tensor_parallel,
    )
    metadata: dict[str, Any] = {
        "source_path": "/tmp/fake-core",
        "core_id": core_id,
        "model_identity": model_identity,
        "hardware_identity": "sm120",
        "deployment_id": "sm120-tp1",
        "tensor_parallel": tensor_parallel,
        "architecture": [12, 0],
        "preparation": {
            "recipe": recipe_name,
            "checkpoint_repository": model_identity,
            "checkpoint_revision": "rev-1",
            "local_checkpoint": False,
            "parameters": [
                {"key": k, "scope": "target_weight", "value": v}
                for k, v in (parameters or {}).items()
            ],
        },
        "serving_contract": {
            "max_sequence_tokens": max_sequence_tokens,
            "served_names": served_names or [model_identity],
            "decode_weight_bytes": 1024,
        },
        "frontend": frontend
        if frontend is not None
        else {
            "eos_token_ids": [2],
            "image": {"profile": "test", "patch_size": 14},
            "video": {"fps": 2},
        },
        "assets": asset_entries,
        "ranks": [],
    }
    return PreparedWeightImporter(_FakeNative(), source_spec, metadata)


def _make_mxfp8_linear(out_features: int, in_features: int, seed: int = 0) -> MXFP8LinearWeight:
    g = torch.Generator().manual_seed(seed)
    vals = torch.randn((out_features, in_features), generator=g, dtype=torch.float32).to(torch.float8_e4m3fn)
    scale_rows = torch.randint(120, 134, (out_features, in_features // 32), generator=g, dtype=torch.uint8)
    scale_mma = torch.randint(120, 134, (out_features, in_features // 32), generator=g, dtype=torch.uint8)
    return MXFP8LinearWeight(
        weight=MXFP8Rows(values=vals, scale_rows=scale_rows, scale_mma=scale_mma),
        in_features=in_features,
        padded_in_features=in_features,
        out_features=out_features,
    )


def _make_nvfp4_linear(
    out_features: int,
    in_features: int,
    *,
    kind: str = "multiplier",
    with_act: bool = False,
) -> NVFP4LinearWeight:
    vals = torch.randint(0, 255, (out_features, in_features // 2), dtype=torch.uint8)
    scale_mma = torch.ones((out_features, in_features // 16), dtype=torch.float8_e4m3fn)
    gscale = torch.tensor([0.5], dtype=torch.float32)
    act = torch.tensor([0.25], dtype=torch.float32) if with_act else None
    return NVFP4LinearWeight(
        values=vals,
        scale_mma=scale_mma,
        global_scale=gscale,
        global_scale_kind=kind,
        in_features=in_features,
        out_features=out_features,
        activation_global_scale=act,
    )


def _make_prepared_w4a8_experts(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    nonlinearity: str = "silu",
    relu2_clamp_scale: float | None = None,
    w13_layout: str = "w13",
) -> fused_moe.PreparedExperts:
    is_gated = nonlinearity in ("silu", "swiglu", "geglu")
    w13_rows = (2 * intermediate_size) if is_gated else intermediate_size
    activation_kwargs: dict[str, Any] = {
        "mode": "a8",
        "nonlinearity": nonlinearity,
        "io_dtype": torch.bfloat16,
    }
    if relu2_clamp_scale is not None:
        activation_kwargs["relu2_clamp_scale"] = relu2_clamp_scale
    plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout=w13_layout),
        activation=fused_moe.ActivationSpec(**activation_kwargs),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    w1_fp4 = torch.randint(0, 255, (num_experts, w13_rows, hidden_size // 2), dtype=torch.uint8)
    w1_sfb = torch.randint(120, 134, (num_experts, w13_rows, hidden_size // 32), dtype=torch.uint8)
    w2_fp4 = torch.randint(0, 255, (num_experts, hidden_size, intermediate_size // 2), dtype=torch.uint8)
    w2_sfb = torch.randint(120, 134, (num_experts, hidden_size, intermediate_size // 32), dtype=torch.uint8)
    ones = torch.ones((num_experts,), dtype=torch.float32)
    value = _PreparedW4A8Weights(
        w13_rp=w1_fp4,
        w13_sfb=w1_sfb,
        w2_rp=w2_fp4,
        w2_sfb=w2_sfb,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32",
        w13_layout=w13_layout,
    )
    rep = _PreparedWeightRepresentation(
        quant_mode="w4a8_mx",
        layout=PreparedWeightLayout.QMMA_REPACKED,
        value=value,
    )
    impl = B12XFP4ExpertWeights(
        plan=plan._impl,
        a1_gscale=ones,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_sfb,
        w1_alphas=ones,
        a2_gscale=ones,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_sfb,
        w2_alphas=ones,
        representation=rep,
    )
    return fused_moe.PreparedExperts(plan=plan, _impl=impl)


# ---------------------------------------------------------------------------
# 1. Registry, tuning_replicas resolution, and CLI rebuild hydration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipe_name", _WIRED_FLAGSHIP_RECIPES)
def test_flagship_recipe_exposes_picklable_resolvable_rebuild(recipe_name: str):
    by_name = {recipe.name: recipe for recipe in all_official_recipes()}
    assert recipe_name in by_name
    recipe = by_name[recipe_name]
    assert recipe.rebuild is not None
    assert _resolve_recipe(recipe.rebuild, recipe.name) is recipe
    assert pickle.loads(pickle.dumps(recipe.rebuild, protocol=5)) is recipe.rebuild

    importer = _fake_importer(recipe_name=recipe_name, model_identity=recipe.checkpoints[0].repository)
    resolved = resolve_rebuild_model(importer, recipes=all_official_recipes())
    assert resolved.recipe is recipe

    cfg = Configuration.load(None)
    args = SimpleNamespace()
    params, explicit = resolve_rebuild_parameters(resolved, importer, args, cfg)
    assert params is not None
    assert isinstance(explicit, frozenset)


# ---------------------------------------------------------------------------
# 2. Shared prepared_weights.py helpers
# ---------------------------------------------------------------------------


def test_shared_linear_mlp_and_module_reconstructors():
    bf16 = torch.randn((32, 64), dtype=torch.bfloat16)
    mx8 = _make_mxfp8_linear(32, 64, seed=1)
    mx4 = MXFP4LinearWeight(
        values=torch.randint(0, 255, (32, 32), dtype=torch.uint8),
        scale_mma=torch.randint(120, 134, (32, 2), dtype=torch.uint8),
        in_features=64,
        out_features=32,
    )
    nv4_mul = _make_nvfp4_linear(32, 64, kind="multiplier", with_act=True)
    tfp8 = TensorFP8Weight(packed=mx8, input_scale=torch.tensor([0.5], dtype=torch.float32))
    bq = BlockQuantLinearWeight(
        values=torch.randint(0, 255, (2, 1, 16, 32), dtype=torch.uint8),
        metadata=torch.randint(0, 255, (2, 1, 2), dtype=torch.uint8),
        in_features=32,
        out_features=32,
        codec="q8_0",
    )
    grouped = GroupedLinearWeights(parts=(bf16, mx8), widths=(32, 32))
    mlp = MLPWeights(gate_up=mx8, down=bf16)

    @dataclass
    class _BF12Stub:
        packed_dense: torch.Tensor

    mod = torch.nn.Linear(64, 32, bias=False).to(torch.bfloat16)
    store = _store_from_declared(
        {
            "bf16": bf16,
            "mx8": mx8,
            "mx4": mx4,
            "nv4": nv4_mul,
            "tfp8": tfp8,
            "bq": bq,
            "grouped": grouped,
            "mlp": mlp,
            "bf12": _BF12Stub(packed_dense=torch.zeros(16, dtype=torch.uint8)),
            "mod": mod,
        }
    )

    assert torch.equal(reconstruct_linear_weight(store, "bf16"), bf16)
    r_mx8 = reconstruct_linear_weight(store, "mx8")
    assert isinstance(r_mx8, MXFP8LinearWeight)
    assert _tensor_bytes_equal(r_mx8.weight.values, mx8.weight.values)
    assert torch.equal(r_mx8.weight.scale_mma, mx8.weight.scale_mma)

    r_mx4 = reconstruct_linear_weight(store, "mx4")
    assert isinstance(r_mx4, MXFP4LinearWeight)
    assert torch.equal(r_mx4.values, mx4.values)

    r_nv4 = reconstruct_linear_weight(store, "nv4")
    assert isinstance(r_nv4, NVFP4LinearWeight)
    assert r_nv4.global_scale_kind == "multiplier"
    assert torch.equal(r_nv4.activation_global_scale, nv4_mul.activation_global_scale)

    r_tfp8 = reconstruct_linear_weight(store, "tfp8")
    assert isinstance(r_tfp8, TensorFP8Weight)
    assert torch.equal(r_tfp8.input_scale, tfp8.input_scale)

    r_bq = reconstruct_linear_weight(store, "bq")
    assert isinstance(r_bq, BlockQuantLinearWeight)
    assert r_bq.codec == "q8_0"

    r_grouped = reconstruct_linear_weight(store, "grouped")
    assert isinstance(r_grouped, GroupedLinearWeights)
    assert r_grouped.widths == (32, 32)

    r_mlp = reconstruct_mlp_weights(store, "mlp", hidden_size=32, intermediate_size=16)
    assert isinstance(r_mlp, MLPWeights)

    with pytest.raises(ValueError, match="BF12\\+CSR"):
        reconstruct_linear_weight(store, "bf12")

    with torch.device("meta"):
        rebuilt_mod = torch.nn.Linear(64, 32, bias=False)
    reconstruct_module_weights(store, "mod", rebuilt_mod)
    assert torch.equal(rebuilt_mod.weight, mod.weight)


def test_shared_dflash2_tether_steering_and_frontend_assets():
    df_layer = DraftLayerWeights(
        qkv=torch.randn((128, 64), dtype=torch.bfloat16),
        output=torch.randn((64, 64), dtype=torch.bfloat16),
        query_norm=torch.ones(16, dtype=torch.bfloat16),
        key_norm=torch.ones(16, dtype=torch.bfloat16),
        input_norm=torch.ones(64, dtype=torch.bfloat16),
        post_attention_norm=torch.ones(64, dtype=torch.bfloat16),
        mlp=MLPWeights(
            gate_up=torch.randn((256, 64), dtype=torch.bfloat16),
            down=torch.randn((64, 128), dtype=torch.bfloat16),
        ),
        attention_conv={"weight": torch.randn((32, 64), dtype=torch.bfloat16)},
        mlp_conv={"weight": torch.randn((32, 64), dtype=torch.bfloat16)},
    )
    dflash = DraftWeights(
        projection=torch.randn((64, 128), dtype=torch.bfloat16),
        hidden_norm=torch.ones(64, dtype=torch.bfloat16),
        context_kv=torch.randn((64, 64), dtype=torch.bfloat16),
        norm=torch.ones(64, dtype=torch.bfloat16),
        layers=(df_layer,),
        selector={"proj": torch.randn((16, 64), dtype=torch.bfloat16)},
    )
    t_layer = TetherLayerWeights(
        ctx_pre_norm=torch.ones(64, dtype=torch.bfloat16),
        ctx_q_proj=torch.randn((64, 64), dtype=torch.bfloat16),
        ctx_q_norm=torch.ones(16, dtype=torch.bfloat16),
        ctx_o_proj=torch.randn((64, 64), dtype=torch.bfloat16),
        ctx_tanh_gate=torch.zeros(1, dtype=torch.float32),
        gdn_pre_norm=torch.ones(64, dtype=torch.bfloat16),
        gdn_q_proj=torch.randn((64, 64), dtype=torch.bfloat16),
        gdn_z_proj=torch.randn((64, 64), dtype=torch.bfloat16),
        gdn_z_bias=torch.zeros(64, dtype=torch.bfloat16),
        gdn_head_norm=torch.ones(16, dtype=torch.bfloat16),
        gdn_o_proj=torch.randn((64, 64), dtype=torch.bfloat16),
        gdn_tanh_gate=torch.zeros(1, dtype=torch.float32),
        blk_pre_norm=torch.ones(64, dtype=torch.bfloat16),
        blk_qkv_proj=torch.randn((192, 64), dtype=torch.bfloat16),
        blk_o_proj=torch.randn((64, 64), dtype=torch.bfloat16),
        blk_adj_proj=torch.randn((64, 64), dtype=torch.bfloat16),
        blk_tanh_adj_gate=torch.zeros(1, dtype=torch.float32),
        mlp_pre_norm=torch.ones(64, dtype=torch.bfloat16),
        mlp=MLPWeights(
            gate_up=torch.randn((256, 64), dtype=torch.bfloat16),
            down=torch.randn((64, 128), dtype=torch.bfloat16),
        ),
        attention_conv={"weight": torch.randn((32, 64), dtype=torch.bfloat16)},
        mlp_conv={"weight": torch.randn((32, 64), dtype=torch.bfloat16)},
    )
    tether = TetherWeights(
        enorm=torch.ones(64, dtype=torch.bfloat16),
        hc_norm=torch.ones(64, dtype=torch.bfloat16),
        hc_proj=torch.randn((64, 64), dtype=torch.bfloat16),
        tok_in_proj=torch.randn((64, 64), dtype=torch.bfloat16),
        slot_hc_gate=torch.zeros(4, dtype=torch.float32),
        slot_ctx_bias=torch.zeros(4, dtype=torch.float32),
        slot_ctx_scale=torch.ones(4, dtype=torch.float32),
        slot_bonus_gate=torch.zeros(4, dtype=torch.float32),
        slot_embeddings=torch.randn((4, 64), dtype=torch.bfloat16),
        ple_in_norm=None,
        ple_in_proj=None,
        slot_ple_gate=None,
        final_norm=torch.ones(64, dtype=torch.bfloat16),
        out_proj=torch.randn((64, 64), dtype=torch.bfloat16),
        pre_head_norm=torch.ones(64, dtype=torch.bfloat16),
        layers=(t_layer,),
        selector={"proj": torch.randn((16, 64), dtype=torch.bfloat16)},
    )
    sidecar = SteeringSidecarV2(
        layers=MappingProxyType(
            {
                0: LayerSteeringV2(
                    basis=torch.randn((2, 64), dtype=torch.bfloat16),
                    strength=torch.tensor([0.5, 0.25], dtype=torch.float32),
                    read_basis=torch.randn((2, 64), dtype=torch.bfloat16),
                )
            }
        ),
        sha256=bytes.fromhex("ab" * 32),
    )
    store = _store_from_declared({"dflash": dflash, "tether": tether, "steering": sidecar})

    r_df = reconstruct_dflash2_weights(store, "dflash")
    assert torch.equal(r_df.projection, dflash.projection)
    assert len(r_df.layers) == 1
    assert torch.equal(r_df.layers[0].qkv, df_layer.qkv)
    assert torch.equal(r_df.selector["proj"], dflash.selector["proj"])

    r_t = reconstruct_tether_weights(store, "tether")
    assert torch.equal(r_t.hc_proj, tether.hc_proj)
    assert len(r_t.layers) == 1
    assert torch.equal(r_t.layers[0].blk_qkv_proj, t_layer.blk_qkv_proj)

    r_steer = reconstruct_steering_sidecar(store, "steering", expected_sha256="ab" * 32)
    assert r_steer is not None
    assert r_steer.sha256 == sidecar.sha256
    assert torch.equal(r_steer.layers[0].basis, sidecar.layers[0].basis)
    assert torch.equal(r_steer.layers[0].read_basis, sidecar.layers[0].read_basis)

    importer = _fake_importer()
    assets_vis, frontend_vis, _samp, staging_vis = materialize_rebuild_frontend_and_assets(importer, vision_enabled=True)
    try:
        assert "image" in frontend_vis and "video" in frontend_vis
        assert Path(assets_vis["tokenizer"]["path"]).is_file()
        assert Path(assets_vis["chat_template"]["path"]).is_file()
    finally:
        staging_vis.close()
    assert not Path(assets_vis["tokenizer"]["path"]).exists()

    _, frontend_lm, _, staging_lm = materialize_rebuild_frontend_and_assets(importer, vision_enabled=False)
    try:
        assert "image" not in frontend_lm and "video" not in frontend_lm
    finally:
        staging_lm.close()

    id1 = rebuild_identity(importer, "qwen38_dense", extra={"x": 1})
    id2 = rebuild_identity(importer, "qwen38_dense", extra={"x": 2})
    assert id1 != id2


def test_store_rejects_external_extents_and_rehomes_mapped_host():
    t_dev = torch.ones((4, 4), dtype=torch.bfloat16)
    t_host = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)

    ext_store = _store_from_declared({"dev": t_dev, "host": t_host}, external_extents=({"name": "slab-0"},))
    with pytest.raises(ValueError, match="external weight extents"):
        ext_store.reject_external_extents("mistral5")

    host_store = _store_from_declared({"dev": t_dev, "host": t_host}, memory_by_name={"host": "mapped_host"})
    allocated_names: list[str] = []

    class _FakeRegion:
        def __init__(self, shape, dtype):
            self.host_view = torch.empty(shape, dtype=dtype)
            self.device_view = self.host_view
            self.nbytes = self.host_view.nbytes

    class _FakeStorage:
        def host_allocate(self, name, shape, dtype):
            allocated_names.append(name)
            return _FakeRegion(shape, dtype)

    rehomed, region = host_store.rehome_mapped_host("host", _FakeStorage())
    assert allocated_names == ["host"]
    assert region is not None and region.nbytes == t_host.nbytes
    assert torch.equal(rehomed, t_host)


# ---------------------------------------------------------------------------
# 3. Per-recipe roundtrip parity tests across all 7 wired flagship packages
# ---------------------------------------------------------------------------


def test_qwen38_dense_prepared_weights_roundtrip():
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
    from hyperflare_recipes.recipes.qwen38_dense.prepared_weights import load_prepared_model_weights

    hidden, inter, vocab = 256, 512, 512
    text_cfg = Qwen3_5TextConfig.from_dict(
        {
            "model_type": "qwen3_5_text",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "vocab_size": vocab,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "attention_bias": False,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 262144,
            "layer_types": ["linear_attention", "full_attention"],
            "tie_word_embeddings": True,
            "eos_token_id": 248046,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        }
    )
    tree = Qwen3_5TextModel(text_cfg).to(torch.bfloat16)
    head = tree.embed_tokens.weight
    projections = {
        "layers.1.self_attn.o_proj": _make_mxfp8_linear(hidden, 512),
        "layers.1.self_attn.k_proj": _make_mxfp8_linear(256, hidden),
        "layers.0.mlp.down_proj": _make_mxfp8_linear(hidden, inter),
    }
    roots = {
        "embedding": tree.embed_tokens,
        "norm": tree.norm,
        "head": head,
        "layer-000": (tree.layers[0], {"layers.0.mlp.down_proj": projections["layers.0.mlp.down_proj"]}),
        "layer-001": (
            tree.layers[1],
            {
                "layers.1.self_attn.o_proj": projections["layers.1.self_attn.o_proj"],
                "layers.1.self_attn.k_proj": projections["layers.1.self_attn.k_proj"],
            },
        ),
    }
    store = _store_from_declared(roots)
    importer = _fake_importer(recipe_name="qwen38_dense")

    rebuilt = load_prepared_model_weights(
        importer,
        torch.device("cpu"),
        context=8192,
        mtp=False,
        vision=False,
        store=store,
    )
    assert rebuilt.config.text["layer_types"] == ["linear_attention", "full_attention"]
    assert rebuilt.config.text["hidden_size"] == hidden
    assert rebuilt.config.text["tie_word_embeddings"] is True
    assert rebuilt.head.data_ptr() == rebuilt.tree.embed_tokens.weight.data_ptr()
    assert _tensor_bytes_equal(
        rebuilt.projections["layers.1.self_attn.o_proj"].weight.values,
        projections["layers.1.self_attn.o_proj"].weight.values,
    )
    with pytest.raises(ValueError, match="vision"):
        load_prepared_model_weights(
            importer, torch.device("cpu"), context=8192, mtp=False, vision=True, store=store,
        )


def test_inkling2_prepared_weights_roundtrip():
    from hyperflare_recipes.recipes.inkling2.prepared_weights import (
        _MINI_CONFIG,
        load_prepared_model_weights,
        reconstruct_model_config,
    )
    from hyperflare_recipes.recipes.inkling2.attention import AttentionWeights
    from hyperflare_recipes.recipes.inkling2.loop import GateWeights, LayerControllers
    from hyperflare_recipes.recipes.inkling2.mini_experts import MiniExperts
    from hyperflare_recipes.recipes.inkling2.weights import LayerWeights, ModelConfig, ModelWeights

    # Verify full Mini config reconstruction and layer weight roundtrip without allocating 201k-vocab matrices.
    cfg = ModelConfig.from_dict(_MINI_CONFIG)
    hidden = cfg.text.hidden  # 2304
    layers_stub = []
    dummy_vec = torch.ones(16, dtype=torch.bfloat16)
    dummy_mat = torch.ones((16, 16), dtype=torch.bfloat16)
    mini_exp = MiniExperts(
        w13=torch.zeros((2, 16, 8), dtype=torch.uint8),
        s13=torch.ones((2, 16, 1), dtype=torch.uint8),
        g13=torch.ones((2,), dtype=torch.float32),
        w2=torch.zeros((2, 16, 8), dtype=torch.uint8),
        s2=torch.ones((2, 16, 1), dtype=torch.uint8),
        g2=torch.ones((2,), dtype=torch.float32),
        nvfp4=True,
    )
    for i in range(cfg.text.layers):
        attn = AttentionWeights(
            projections=(dummy_mat, dummy_mat),
            query_clip_scale=dummy_vec,
            relative_clip_scale=dummy_vec,
            relative_projection=dummy_mat,
            relative_rows=dummy_mat,
            key_convolution=dummy_mat,
            value_convolution=dummy_mat,
            output=dummy_mat,
        )
        ctrl = None
        if 6 <= i < 18:
            g = GateWeights(down=dummy_mat, forget_gain=dummy_vec, forget_t=dummy_mat, gain_t=dummy_mat)
            ctrl = LayerControllers(q=g, k=g, v=g, mlp=g)
        layers_stub.append(
            LayerWeights(
                attention=attn,
                experts=mini_exp,
                router=dummy_mat,
                correction=dummy_vec,
                attention_convolution=dummy_mat,
                mlp_convolution=dummy_mat,
                input_norms=(dummy_vec, dummy_vec),
                mlp_norm=dummy_vec,
                attention_query=dummy_vec,
                mlp_query=dummy_vec,
                controllers=ctrl,
                message_queries=dummy_vec,
            )
        )
    weights = ModelWeights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        layers=tuple(layers_stub),
        embedding=torch.zeros((8, hidden), dtype=torch.bfloat16),
        embedding_norm=dummy_vec,
        final_norm=dummy_vec,
        output_query=dummy_vec,
        unembedding=dummy_mat,
        allocated_bytes=0,
    )
    store = _store_from_declared({"weights": weights})
    r_cfg = reconstruct_model_config(store, drafting=False)
    assert r_cfg.text.hidden == 2304
    assert r_cfg.text.layers == 24
    assert r_cfg.text.loop is not None

    importer = _fake_importer(recipe_name="inkling2_mini")
    rebuilt = load_prepared_model_weights(
        importer,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        drafting=False,
        vision=False,
        store=store,
    )
    assert len(rebuilt.layers) == 24
    assert isinstance(rebuilt.layers[0].experts, MiniExperts)
    assert rebuilt.layers[6].controllers is not None
    assert torch.equal(rebuilt.layers[0].router, dummy_mat)

    with pytest.raises(ValueError, match="vision"):
        load_prepared_model_weights(
            importer,
            torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            drafting=False,
            vision=True,
            store=store,
        )


def test_nemotron_h_prepared_weights_roundtrip():
    from hyperflare_recipes.recipes.nemotron_h.prepared_weights import load_prepared_model_weights

    hidden, vocab = 256, 512
    mamba_heads, mamba_head_dim, n_groups, ssm_state, conv_k = 4, 64, 2, 128, 4
    mamba_width = mamba_heads * mamba_head_dim
    conv_channels = mamba_width + 2 * n_groups * ssm_state
    num_experts, latent, moe_inter, shared_inter = 16, 256, 128, 128

    mamba_layer = {
        "norm": torch.ones(hidden, dtype=torch.bfloat16),
        "input": torch.randn((mamba_width + conv_channels + mamba_heads, hidden), dtype=torch.bfloat16),
        "convolution": torch.randn((conv_channels, conv_k), dtype=torch.bfloat16),
        "convolution_bias": torch.zeros(conv_channels, dtype=torch.bfloat16),
        "A": torch.randn(mamba_heads, dtype=torch.float32),
        "D": torch.ones(mamba_heads, dtype=torch.float32),
        "dt_bias": torch.zeros(mamba_heads, dtype=torch.float32),
        "output_norm": torch.ones(mamba_width, dtype=torch.bfloat16),
        "output": torch.randn((hidden, mamba_width), dtype=torch.bfloat16),
    }
    attn_layer = {
        "norm": torch.ones(hidden, dtype=torch.bfloat16),
        "qkv": torch.randn((4 * 128 + 2 * 2 * 128, hidden), dtype=torch.bfloat16),
        "output": torch.randn((hidden, 4 * 128), dtype=torch.bfloat16),
    }
    moe_layer = {
        "norm": torch.ones(hidden, dtype=torch.bfloat16),
        "router": torch.randn((num_experts, hidden), dtype=torch.float32),
        "correction": torch.zeros(num_experts, dtype=torch.float32),
        "latent_down": torch.randn((latent, hidden), dtype=torch.bfloat16),
        "latent_up": torch.randn((hidden, latent), dtype=torch.bfloat16),
        "experts": _make_prepared_w4a8_experts(num_experts, latent, moe_inter, nonlinearity="relu2"),
        "shared_up": torch.randn((shared_inter, hidden), dtype=torch.bfloat16),
        "shared_down": torch.randn((hidden, shared_inter), dtype=torch.bfloat16),
    }
    from hyperflare_recipes.recipes.nemotron_h.vision import VisionConfig, VisionWeights
    from hyperflare_recipes.recipes.nemotron_h.weights import ModelWeights as NemotronWeights

    vision_obj = VisionWeights(
        config=VisionConfig(radio={}, projector_hidden=20480, hidden=hidden, final_layernorm=False),
        tensors={"norm.weight": torch.ones(16, dtype=torch.bfloat16)},
        patch=torch.randn((16, 16), dtype=torch.bfloat16),
    )
    weights_obj = NemotronWeights(
        config=None,
        shard=TensorParallelShard(0, 1),
        embedding=torch.randn((vocab, hidden), dtype=torch.bfloat16),
        norm=torch.ones(hidden, dtype=torch.bfloat16),
        head=torch.randn((vocab, hidden), dtype=torch.bfloat16),
        layers=(mamba_layer, attn_layer, moe_layer),
        allocated_bytes=0,
        vision=vision_obj,
        draft=None,
        scale_scratch=(),
    )
    declared = declare_weights(weights_obj, components=("embedding", "norm", "head", "vision", "draft"))
    store = _store_from_declared(declared)
    importer = _fake_importer(recipe_name="nemotron_h")

    rebuilt = load_prepared_model_weights(
        importer,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        drafting=False,
        store=store,
    )
    assert tuple(rebuilt.config.text["layers_block_type"]) == ("mamba", "attention", "moe")
    assert torch.equal(rebuilt.layers[0]["A"], mamba_layer["A"])
    assert torch.equal(rebuilt.layers[1]["qkv"], attn_layer["qkv"])
    assert torch.equal(rebuilt.layers[2]["experts"]._impl.w1_fp4, moe_layer["experts"]._impl.w1_fp4)
    assert rebuilt.vision is not None and torch.equal(rebuilt.vision.patch, vision_obj.patch)

    with pytest.raises(ValueError, match="draft"):
        load_prepared_model_weights(
            importer,
            torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            drafting=True,
            store=store,
        )


def test_glm53_prepared_weights_roundtrip():
    from hyperflare_recipes.recipes.glm53.prepared_weights import (
        build_model_tree,
        reconstruct_layer_types,
    )
    from hyperflare_recipes.recipes.glm53.weights import LayerWeights, ModelWeights as Glm53Weights

    # Verify 45-layer attention-type inference and canonical tree reconstruction.
    layers = []
    for i in range(45):
        if i % 3 == 2:
            attn = {"qkv_a_proj": torch.ones((16, 16), dtype=torch.bfloat16)}
        else:
            attn = {"A_log": torch.ones(8, dtype=torch.float32)}
        layers.append(LayerWeights(attention=attn, mlp=None, residual={}))
    weights_obj = Glm53Weights(
        tree=None,
        shard=TensorParallelShard(0, 1),
        layers=tuple(layers),
        expert_scale_scratch=None,
        allocated_bytes=0,
        head=torch.ones((16, 16), dtype=torch.bfloat16),
        mtp=None,
        vision=None,
        steering=None,
    )
    declared = declare_weights(weights_obj, components=("head",))
    store = _store_from_declared(declared)
    layer_types = reconstruct_layer_types(store)
    assert len(layer_types) == 45
    assert layer_types[0] == "linear_attention" and layer_types[2] == "indexed_attention"
    tree = build_model_tree(layer_types)
    assert len(tree.model.language_model.layers) == 45


def test_glm54_prepared_weights_roundtrip():
    from hyperflare_recipes.recipes.glm54.prepared_weights import load_prepared_model_weights
    from hyperflare_recipes.recipes.glm54.weights import (
        BF16ExpertWeights,
        LayerWeights,
        LoopGateWeights,
        MoEWeights,
        ModelWeights as Glm54Weights,
    )

    hidden, vocab, dense_inter, moe_inter, num_experts = 256, 512, 512, 256, 4
    attn_full = {
        "qkv_a_proj": _make_mxfp8_linear(256, hidden),
        "q_b_proj": _make_mxfp8_linear(2 * 256, 256),
        "kv_b_proj": _make_mxfp8_linear(2 * 256, 256),
        "o_proj": _make_mxfp8_linear(hidden, 2 * 256),
        "indexer.wq_b": _make_mxfp8_linear(256, hidden),
        "indexer.wk": torch.randn((128, hidden), dtype=torch.bfloat16),
    }
    attn_shared = {
        "qkv_a_proj": _make_mxfp8_linear(256, hidden),
        "q_b_proj": _make_mxfp8_linear(2 * 256, 256),
        "kv_b_proj": _make_mxfp8_linear(2 * 256, 256),
        "o_proj": _make_mxfp8_linear(hidden, 2 * 256),
    }
    l0 = LayerWeights(
        attention=attn_full,
        mlp=MLPWeights(
            gate_up=_make_mxfp8_linear(2 * dense_inter, hidden),
            down=_make_mxfp8_linear(hidden, dense_inter),
        ),
        input_layernorm=torch.ones(hidden, dtype=torch.bfloat16),
        post_attention_layernorm=torch.ones(hidden, dtype=torch.bfloat16),
    )
    l1 = LayerWeights(
        attention=attn_shared,
        mlp=MoEWeights(
            router=torch.randn((num_experts, hidden), dtype=torch.bfloat16),
            correction=torch.zeros(num_experts, dtype=torch.float32),
            experts=BF16ExpertWeights(
                gate_up=torch.randn((num_experts, 2 * moe_inter, hidden), dtype=torch.bfloat16),
                down=torch.randn((num_experts, hidden, moe_inter), dtype=torch.bfloat16),
            ),
            shared=MLPWeights(
                gate_up=_make_mxfp8_linear(2 * moe_inter, hidden),
                down=_make_mxfp8_linear(hidden, moe_inter),
            ),
        ),
        input_layernorm=torch.ones(hidden, dtype=torch.bfloat16),
        post_attention_layernorm=torch.ones(hidden, dtype=torch.bfloat16),
    )
    weights_obj = Glm54Weights(
        tree=None,
        config=None,
        shard=TensorParallelShard(0, 1),
        embedding=torch.randn((vocab, hidden), dtype=torch.bfloat16),
        norm=torch.ones(hidden, dtype=torch.bfloat16),
        head=torch.randn((vocab, hidden), dtype=torch.bfloat16),
        layers=(l0, l1),
        loop_gates=(
            LoopGateWeights(
                weight=torch.randn((hidden, hidden), dtype=torch.bfloat16),
                bias=torch.zeros(hidden, dtype=torch.bfloat16),
            ),
        ),
        expert_scale_scratch=None,
        allocated_bytes=0,
        mtp=None,
        vision=None,
    )
    declared = declare_weights(weights_obj, components=("embedding", "norm", "head", "loop_gates"))
    store = _store_from_declared(declared)
    importer = _fake_importer(recipe_name="glm54")

    rebuilt = load_prepared_model_weights(
        importer,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        mtp=False,
        expert_activation="a8",
        host_embedding=False,
        language_model_only=True,
        store=store,
    )
    assert rebuilt.config.text_config.indexer_types == ("full", "shared")
    assert rebuilt.config.text_config.mlp_layer_types == ("dense", "sparse")
    assert len(rebuilt.loop_gates) == 1
    assert isinstance(rebuilt.layers[1].mlp.experts, BF16ExpertWeights)
    assert torch.equal(rebuilt.layers[1].mlp.router, l1.mlp.router)


def test_gemma4_prepared_weights_roundtrip():
    from hyperflare_recipes.recipes.gemma4.prepared_weights import load_prepared_model_weights
    from hyperflare_recipes.recipes.gemma4.weights import ModelWeights as Gemma4Weights

    hidden, inter, vocab = 512, 1024, 512
    embed = torch.randn((vocab, hidden), dtype=torch.bfloat16)
    l0 = {
        "input_norm": torch.ones(hidden, dtype=torch.bfloat16),
        "post_attention_norm": torch.ones(hidden, dtype=torch.bfloat16),
        "pre_feedforward_norm": torch.ones(hidden, dtype=torch.bfloat16),
        "post_feedforward_norm": torch.ones(hidden, dtype=torch.bfloat16),
        "q_norm": torch.ones(256, dtype=torch.bfloat16),
        "k_norm": torch.ones(256, dtype=torch.bfloat16),
        "qkv_proj": torch.randn((2 * 256 + 2 * 256, hidden), dtype=torch.bfloat16),
        "o_proj": torch.randn((hidden, 2 * 256), dtype=torch.bfloat16),
        "gate_up_proj": torch.randn((2 * inter, hidden), dtype=torch.bfloat16),
        "down_proj": torch.randn((hidden, inter), dtype=torch.bfloat16),
        "layer_scalar": torch.ones(1, dtype=torch.bfloat16),
    }
    l1 = {
        "input_norm": torch.ones(hidden, dtype=torch.bfloat16),
        "post_attention_norm": torch.ones(hidden, dtype=torch.bfloat16),
        "pre_feedforward_norm": torch.ones(hidden, dtype=torch.bfloat16),
        "post_feedforward_norm": torch.ones(hidden, dtype=torch.bfloat16),
        "q_norm": torch.ones(512, dtype=torch.bfloat16),
        "k_norm": torch.ones(512, dtype=torch.bfloat16),
        "qkv_proj": torch.randn((2 * 512 + 2 * 512, hidden), dtype=torch.bfloat16),
        "o_proj": torch.randn((hidden, 2 * 512), dtype=torch.bfloat16),
        "gate_up_proj": torch.randn((2 * inter, hidden), dtype=torch.bfloat16),
        "down_proj": torch.randn((hidden, inter), dtype=torch.bfloat16),
        "layer_scalar": torch.ones(1, dtype=torch.bfloat16),
    }
    weights_obj = Gemma4Weights(
        config=None,
        embedding=embed,
        norm=torch.ones(hidden, dtype=torch.bfloat16),
        head=embed,
        layers=(l0, l1),
        allocated_bytes=0,
        ple=None,
        shard=TensorParallelShard(0, 1),
        draft=None,
        vision=None,
    )
    declared = declare_weights(
        weights_obj,
        components=("embedding", "norm", "head", "ple", "draft", "vision"),
        aliases=(("weights.head", "weights.embedding"),),
    )
    store = _store_from_declared(declared)
    importer = _fake_importer(recipe_name="gemma4")

    rebuilt = load_prepared_model_weights(
        importer,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        drafting=False,
        language_model_only=True,
        store=store,
    )
    assert tuple(rebuilt.config.text["layer_types"]) == ("sliding_attention", "full_attention")
    assert rebuilt.config.text["tie_word_embeddings"] is True
    assert rebuilt.head.data_ptr() == rebuilt.embedding.data_ptr()
    assert torch.equal(rebuilt.layers[0]["qkv_proj"], l0["qkv_proj"])


def test_mistral5_prepared_weights_roundtrip_and_validations():
    from hyperflare_recipes.recipes.mistral5.config import (
        DSAConfig,
        GDPConfig,
        MTPConfig,
        Mistral5Config,
        MoEConfig,
        PixtralVisionConfig,
        WideResidualConfig,
        _build_fused_blocks,
    )
    from hyperflare_recipes.recipes.mistral5.localspark import GlobalKVTapWeights
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
    from hyperflare_recipes.recipes.mistral5.prepared_weights import load_prepared_mistral5_weights_from_store
    from hyperflare_recipes.recipes.mistral5.vision import (
        PixtralLayerWeights,
        PixtralVisionSpec,
        PixtralVisionWeights,
    )
    from hyperflare_recipes.recipes.mistral5.weights import (
        BlockWeights,
        DSAIndexerWeights,
        GDPWeights,
        LatentMoEWeights,
        MTPWeights,
        Mistral5Weights,
        SparseMQAWeights,
        WideResidualWeights,
    )

    dim, hidden_dim, head_dim, n_heads, n_kv_heads, vocab = 256, 512, 64, 4, 1, 512
    num_experts, latent, expert_inter = 4, 256, 128
    pattern = "M-M*E"
    dsa = DSAConfig(
        topk=2048,
        n_heads=4,
        head_dim=32,
        rope_head_dim=0,
        match_nope=True,
        ssmax_scaling=False,
        norm_eps=1e-6,
        sharing=("off", "off", "off", "full", "off"),
        fp8_indexer=True,
        fp8_kv_cache=True,
    )
    gdp_cfg = GDPConfig(
        n_qk_heads=4,
        n_v_heads=4,
        qk_head_dim=32,
        v_head_dim=32,
        conv_kernel_size=4,
        output_gate="mamba2",
        decay_activation="softplus",
        decay_lower_bound=None,
        num_householder=3,
    )
    moe_cfg = MoEConfig(
        num_experts=num_experts,
        num_experts_per_tok=4,
        num_expert_groups=1,
        num_expert_groups_per_tok=1,
        routed_scale=3.16,
        expert_hidden_dim=expert_inter,
        num_shared_experts=1,
        expert_latent_dim=latent,
        expert_latent_rms_norm=True,
        shortcut_moe_pos1=True,
        experts_fake_quant="mxfp4",
        renorm_strategy="NORMALIZED_SIGMOID",
        use_load_balancing_bias=True,
        router_bias_space="score",
        route_every_n=1,
        first_k_dense_replace=0,
    )
    wr_cfg = WideResidualConfig(
        num_residuals=3,
        wide_embedding=False,
        write_init_scale=0.01,
        retention_init=0.999,
        max_forget=0.1,
    )
    vis_cfg = PixtralVisionConfig(
        image_token_id=10,
        image_break_token_id=12,
        image_end_token_id=13,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        mm_projector_id="patch_merge",
        spatial_merge_size=2,
        hidden_size=128,
        num_channels=3,
        image_size=448,
        max_image_size=448,
        patch_size=14,
        rope_theta=10000.0,
        add_pre_mm_projector_layer_norm=True,
        adapter_bias=False,
        projector_gelu_tanh_approximate=True,
    )
    mtp_dsa = DSAConfig(**{**dsa.__dict__, "sharing": None, "fp8_kv_cache": False})
    mtp_cfg = MTPConfig(
        n_layers=1,
        depth=3,
        target_activation_layers="-1",
        norm_strategy="megatron",
        is_moe=True,
        nope="nope",
        shortcut_moe=True,
        dsa=mtp_dsa,
    )
    blocks_spec = _build_fused_blocks(pattern, dsa, moe_cfg)
    cfg = Mistral5Config(
        dim=dim,
        n_layers=len(pattern),
        head_dim=head_dim,
        hidden_dim=hidden_dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        rope_theta=10000.0,
        norm_eps=1e-5,
        vocab_size=vocab,
        tied_embeddings=False,
        max_position_embeddings=1_048_576,
        nope="nope",
        hybrid_layer_pattern=pattern,
        layer_naming_convention="megatron",
        ffn_type="squared_relu",
        squared_relu_tanh_clamp_scale=16.0,
        unemb_logits_in_fp32=True,
        gdp=gdp_cfg,
        dsa=dsa,
        moe=moe_cfg,
        wide_residual=wr_cfg,
        quantization=None,
        vision=vis_cfg,
        mtp=mtp_cfg,
        blocks=blocks_spec,
        pack_mxfp4_routed_experts=True,
    )

    def _wr():
        return WideResidualWeights(
            read_logit=torch.zeros(3, dtype=torch.float32),
            write_logit=torch.zeros(3, dtype=torch.float32),
            retention_logit=torch.zeros(3, dtype=torch.float32),
        )

    def _gdp():
        rows = gdp_cfg.q_dim + gdp_cfg.k_dim + gdp_cfg.v_dim + gdp_cfg.output_dim
        return GDPWeights(
            wqkv_gate=torch.randn((rows, dim), dtype=torch.bfloat16),
            w_decay_beta=torch.randn((gdp_cfg.n_v_heads * (1 + gdp_cfg.num_householder), dim), dtype=torch.bfloat16),
            wo=torch.randn((dim, gdp_cfg.output_dim), dtype=torch.bfloat16),
            conv1d=torch.randn((gdp_cfg.conv_dim, gdp_cfg.conv_kernel_size), dtype=torch.bfloat16),
            A_log=torch.randn(gdp_cfg.n_v_heads, dtype=torch.float32),
            dt_bias=torch.randn(gdp_cfg.n_v_heads, dtype=torch.float32),
            o_norm=torch.ones(gdp_cfg.output_dim, dtype=torch.bfloat16),
            q_dim=gdp_cfg.q_dim,
            k_dim=gdp_cfg.k_dim,
            v_dim=gdp_cfg.v_dim,
            output_dim=gdp_cfg.output_dim,
            local_heads=gdp_cfg.n_v_heads,
        )

    def _sparse(has_idx: bool = True):
        q_size = n_heads * head_dim
        kv_size = n_kv_heads * head_dim
        idx = (
            DSAIndexerWeights(
                q_input_norm_weight=torch.ones(dim, dtype=torch.bfloat16),
                q_input_norm_bias=torch.zeros(dim, dtype=torch.bfloat16),
                wq_b=_make_mxfp8_linear(dsa.n_heads * dsa.head_dim, dim),
                wk_weights_proj=torch.randn((dsa.head_dim + dsa.n_heads, dim), dtype=torch.bfloat16),
                k_norm_weight=torch.ones(dsa.head_dim, dtype=torch.bfloat16),
                k_norm_bias=torch.zeros(dsa.head_dim, dtype=torch.bfloat16),
                head_dim=dsa.head_dim,
                n_heads=dsa.n_heads,
            )
            if has_idx
            else None
        )
        return SparseMQAWeights(
            qkv_proj=_make_mxfp8_linear(q_size + 2 * kv_size, dim),
            wo=_make_mxfp8_linear(dim, q_size),
            indexer=idx,
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=n_heads,
        )

    def _moe(with_wr: bool):
        return LatentMoEWeights(
            shortcut_read_logit=torch.zeros(3, dtype=torch.float32) if with_wr else None,
            shortcut_norm=torch.ones(dim, dtype=torch.bfloat16),
            gate=torch.randn((num_experts, dim), dtype=torch.bfloat16),
            router_biases=torch.zeros(num_experts, dtype=torch.float32),
            routed_expert_down_proj=torch.randn((latent, dim), dtype=torch.bfloat16),
            routed_expert_norm=torch.ones(latent, dtype=torch.bfloat16),
            routed_expert_up_proj=torch.randn((dim, latent), dtype=torch.bfloat16),
            experts=_make_prepared_w4a8_experts(
                num_experts, latent, expert_inter, nonlinearity="clamped_relu2", relu2_clamp_scale=16.0
            ),
            shared_experts=UngatedMLPWeights(
                w1=_make_mxfp8_linear(expert_inter, dim),
                w2=_make_mxfp8_linear(dim, expert_inter),
            ),
        )

    blocks = (
        BlockWeights(
            spec=blocks_spec[0],
            attention_norm=torch.ones(dim, dtype=torch.bfloat16),
            attention_connection=_wr(),
            mixer=_gdp(),
            ffn_norm=torch.ones(dim, dtype=torch.bfloat16),
            ffn_connection=_wr(),
            ffn=UngatedMLPWeights(w1=_make_mxfp8_linear(hidden_dim, dim), w2=_make_mxfp8_linear(dim, hidden_dim)),
        ),
        BlockWeights(
            spec=blocks_spec[1],
            attention_norm=torch.ones(dim, dtype=torch.bfloat16),
            attention_connection=_wr(),
            mixer=_gdp(),
            ffn_norm=None,
            ffn_connection=None,
            ffn=None,
        ),
        BlockWeights(
            spec=blocks_spec[2],
            attention_norm=torch.ones(dim, dtype=torch.bfloat16),
            attention_connection=_wr(),
            mixer=_sparse(True),
            ffn_norm=torch.ones(dim, dtype=torch.bfloat16),
            ffn_connection=_wr(),
            ffn=_moe(True),
        ),
    )
    gkv = GlobalKVTapWeights(
        in_norm=torch.ones(dim, dtype=torch.float32),
        q_down=torch.randn((256, dim), dtype=torch.bfloat16),
        q_norm=torch.ones(256, dtype=torch.float32),
        q_up=torch.randn((4096, 256), dtype=torch.bfloat16),
        attn_sink=torch.zeros(16, dtype=torch.float32),
        o_down=torch.randn((256, 4096), dtype=torch.bfloat16),
        o_up=torch.randn((dim, 256), dtype=torch.bfloat16),
    )
    mtp = MTPWeights(
        norm_e=torch.ones(dim, dtype=torch.bfloat16),
        norm_h=torch.ones(dim, dtype=torch.bfloat16),
        linear=_make_mxfp8_linear(dim, 2 * dim),
        norm=torch.ones(dim, dtype=torch.bfloat16),
        attention_norm=torch.ones(dim, dtype=torch.bfloat16),
        attention=_sparse(True),
        ffn_norm=torch.ones(dim, dtype=torch.bfloat16),
        ffn=_moe(False),
        draft_head=_make_nvfp4_linear(vocab, dim),
        global_kv_tap=gkv,
    )
    steering = SteeringSidecarV2(
        layers=MappingProxyType(
            {0: LayerSteeringV2(basis=torch.randn((1, dim), dtype=torch.bfloat16), strength=torch.tensor([0.5]))}
        ),
        sha256=bytes.fromhex("cd" * 32),
    )
    weights = Mistral5Weights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=torch.randn((vocab, dim), dtype=torch.bfloat16),
        readout_logit=torch.zeros(3, dtype=torch.float32),
        norm=torch.ones(dim, dtype=torch.bfloat16),
        lm_head=torch.randn((vocab, dim), dtype=torch.bfloat16),
        blocks=blocks,
        mtp=mtp,
        allocated_bytes=0,
        steering=steering,
    )
    vis_spec = PixtralVisionSpec.from_config(cfg)
    vision = PixtralVisionWeights(
        spec=vis_spec,
        patch_conv=torch.randn((128, 3 * 14 * 14), dtype=torch.bfloat16),
        ln_pre=torch.ones(128, dtype=torch.bfloat16),
        layers=(
            PixtralLayerWeights(
                attention_norm=torch.ones(128, dtype=torch.bfloat16),
                qkv=torch.randn((384, 128), dtype=torch.bfloat16),
                wo=torch.randn((128, 128), dtype=torch.bfloat16),
                ffn_norm=torch.ones(128, dtype=torch.bfloat16),
                mlp=MLPWeights(
                    gate_up=torch.randn((512, 128), dtype=torch.bfloat16),
                    down=torch.randn((128, 256), dtype=torch.bfloat16),
                ),
            ),
        ),
        pre_mm_projector_norm=torch.ones(128, dtype=torch.bfloat16),
        patch_merger=torch.randn((128, 128 * 4), dtype=torch.bfloat16),
        adapter_w_in=torch.randn((dim, 128), dtype=torch.bfloat16),
        adapter_w_out=torch.randn((dim, dim), dtype=torch.bfloat16),
        allocated_bytes=0,
        shard=TensorParallelShard(0, 1),
    )

    declared = declare_weights(
        {"weights": weights, "vision": vision},
        components={
            "weights.embedding": "embedding",
            "weights.readout_logit": "readout",
            "weights.norm": "norm",
            "weights.lm_head": "lm_head",
            "weights.mtp": "mtp",
            "weights.steering": "steering",
            "vision": "vision",
        },
        layers=("blocks",),
    )
    store = _store_from_declared(declared)

    r_cfg, r_weights, r_vision = load_prepared_mistral5_weights_from_store(
        store,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        include_mtp=True,
        include_vision=True,
        expected_gdp_quantization=None,
        expected_draft_head_quantization="nvfp4",
        expected_mtp_local_window=None,
        expected_steering_sha256="cd" * 32,
    )
    assert r_cfg.hybrid_layer_pattern == pattern
    assert r_cfg.dim == dim and r_cfg.n_heads == n_heads and r_cfg.head_dim == head_dim
    assert r_cfg.gdp.n_v_heads == gdp_cfg.n_v_heads and r_cfg.gdp.num_householder == 3
    assert r_cfg.dsa.n_heads == dsa.n_heads and r_cfg.dsa.head_dim == dsa.head_dim
    assert r_cfg.moe.num_experts == num_experts and r_cfg.moe.expert_latent_dim == latent
    assert r_cfg.moe.expert_hidden_dim == expert_inter
    assert r_weights.mtp is not None and r_weights.mtp.global_kv_tap is not None
    assert isinstance(r_weights.mtp.draft_head, NVFP4LinearWeight)
    assert torch.equal(r_weights.mtp.global_kv_tap.attn_sink, gkv.attn_sink)
    assert r_weights.steering is not None and r_weights.steering.sha256 == steering.sha256
    assert r_vision is not None and torch.equal(r_vision.patch_conv, vision.patch_conv)

    # Fail-closed checks for mismatched quantization/local-window flags.
    with pytest.raises(ValueError, match="--gdp-quantization mxfp8"):
        load_prepared_mistral5_weights_from_store(
            store,
            torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            expected_gdp_quantization="mxfp8",
            expected_draft_head_quantization="nvfp4",
        )
    with pytest.raises(ValueError, match="--draft-head-quantization"):
        load_prepared_mistral5_weights_from_store(
            store,
            torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            expected_draft_head_quantization="mxfp8",
        )
    with pytest.raises(ValueError, match="--mtp-local-window"):
        load_prepared_mistral5_weights_from_store(
            store,
            torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            expected_draft_head_quantization="nvfp4",
            expected_mtp_local_window=128,
        )


# ---------------------------------------------------------------------------
# 4. Real CUDA PreparedWeightImporter + NumericStorage + weight reconstruction
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires explicit CUDA test opt-in")
def test_cuda_prepared_weight_importer_numeric_storage_and_reconstruction():
    """Verify CUDA `PreparedWeightImporter` registers numeric storage and reconstructs quantized weights."""
    from ignition.preparation.runtime_core import Allocation
    from ignition.preparation.tensor_metadata import NumericStorage, live_metadata

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign CUDA_VISIBLE_DEVICES before running GPU tests"
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    mx8 = _make_mxfp8_linear(128, 128, seed=7)
    nv4 = _make_nvfp4_linear(128, 128, kind="multiplier", with_act=True)
    bf16 = torch.randn((128, 128), dtype=torch.bfloat16)
    declared = {"mx8": mx8, "nv4": nv4, "bf16": bf16}
    meta = rebuild_weights_metadata(declared)

    tensor_map = {name: tensor for name, _owner, tensor in weight_views(declared)}
    buf = bytearray()
    views_raw = []
    for entry in meta["tensors"]:
        t = tensor_map[entry["name"]].contiguous()
        raw_bytes = bytes(t.view(torch.uint8).reshape(-1).numpy().tobytes())
        align = max(16, int(entry["element_bytes"]))
        pad = (-len(buf)) % align
        buf.extend(b"\x00" * pad)
        offset = len(buf)
        buf.extend(raw_bytes)
        views_raw.append(
            {
                "name": entry["name"],
                "group": "layer-000",
                "dtype": entry["dtype"],
                "element_bytes": entry["element_bytes"],
                "shape": list(entry["shape"]),
                "stride": list(entry["stride"]),
                "layout_type": entry.get("layout_type", ""),
                "allocation": 0,
                "allocation_name": "arena-0",
                "memory": "device",
                "offset": offset,
                "nbytes": len(raw_bytes),
                "storage_class": "weights",
                "packing": entry.get("packing"),
                "sources": [],
                "padding": [],
                "statistics_domain": "",
            }
        )
    backing = bytes(buf)

    class _FakeNative:
        def read_allocation_span_into(self, rank, allocation, offset, dst):
            assert rank == 0 and allocation == 0
            dst[:] = backing[offset : offset + len(dst)]
            return len(dst)

        def close(self):
            pass

    source_spec = PreparedCoreSource(
        source="/tmp/cuda-core",
        profiles=({"publisher": "test", "public_key": "00" * 32},),
        deployment="sm120-tp1",
        tensor_parallel=1,
    )
    importer = PreparedWeightImporter(
        _FakeNative(),
        source_spec,
        {
            "source_path": "/tmp/cuda-core",
            "core_id": "abcd" * 16,
            "model_identity": "org/cuda-test",
            "hardware_identity": "sm120",
            "deployment_id": "sm120-tp1",
            "tensor_parallel": 1,
            "architecture": [12, 0],
            "assets": [],
            "ranks": [{"rank": 0, "version": 1, "views": views_raw, "unavailable": []}],
        },
    )

    numeric_storage = NumericStorage()
    with numeric_storage:
        store = PreparedViewStore.from_importer(importer, rank=0, device=device)
        r_mx8 = reconstruct_linear_weight(store, "mx8")
        r_nv4 = reconstruct_linear_weight(store, "nv4")
        r_bf16 = reconstruct_linear_weight(store, "bf16")

        assert _tensor_bytes_equal(r_mx8.weight.values.cpu(), mx8.weight.values)
        assert torch.equal(r_mx8.weight.scale_mma.cpu(), mx8.weight.scale_mma)
        assert torch.equal(r_nv4.values.cpu(), nv4.values)
        assert torch.equal(r_bf16.cpu(), bf16)

        cuda_tensors = (r_mx8.weight.values, r_mx8.weight.scale_mma, r_nv4.values, r_nv4.scale_mma, r_bf16)
        allocs = [Allocation(f"t-{i}", t.data_ptr(), t.nbytes) for i, t in enumerate(cuda_tensors)]
        live_numeric, _ = live_metadata(allocs, numeric_storage, {})
        for tensor in cuda_tensors:
            ptr = tensor.data_ptr()
            end = ptr + tensor.nbytes
            assert any(lo <= ptr and end <= hi for lo, hi in live_numeric), (ptr, end, live_numeric)
