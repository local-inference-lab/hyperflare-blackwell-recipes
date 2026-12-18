# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense GDN loading groups, transfer counts, and canonical BF16 parameter views."""

import json
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.model import canonical_tree
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig, TEXT_PREFIX
from hyperflare_recipes.recipes.qwen38_dense import weights


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    config = Qwen3_5TextConfig(hidden_size=128, intermediate_size=256, num_hidden_layers=1,
        layer_types=["linear_attention"], num_attention_heads=1, num_key_value_heads=1,
        linear_num_key_heads=16, linear_num_value_heads=48, vocab_size=128, head_dim=256)
    raw = dict(architectures=["Qwen3_5ForConditionalGeneration"], text_config=config.to_dict(),
        quantization_config=dict(quant_method="modelopt", quant_algo="MIXED_PRECISION", quantized_layers={}))
    (tmp_path / "config.json").write_text(json.dumps(raw))
    tree = canonical_tree(Qwen3_5TextModel, config)
    sources = {TEXT_PREFIX + "." + name: torch.full(parameter.shape, (index + 1) / 16,
                                                   dtype=torch.bfloat16)
               for index, (name, parameter) in enumerate(tree.named_parameters())}
    sources["lm_head.weight"] = torch.ones((128, 128), dtype=torch.bfloat16)
    manifest = SimpleNamespace(snapshot=tmp_path, metadata_path=tmp_path,
        tensors={name: SimpleNamespace(shape=tensor.shape,
            dtype="BF16" if tensor.dtype == torch.bfloat16 else "F32") for name, tensor in sources.items()})
    copies = []

    def enter(loader):
        loader._sources = sources
        loader._session = SimpleNamespace(flush=lambda: None)

        def copy(destination, source, **kwargs):
            copies.append(next(name for name, tensor in sources.items()
                               if tensor.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()))
            destination.copy_(source)

        loader._copy = copy
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    return manifest, sources, copies


def test_text_only_load_ignores_an_unsupported_vision_configuration(tmp_path):
    from transformers import Qwen3_5TextConfig
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig

    text = Qwen3_5TextConfig(hidden_size=128, intermediate_size=256, num_hidden_layers=1,
        layer_types=["linear_attention"], num_attention_heads=1, num_key_value_heads=1,
        linear_num_key_heads=16, linear_num_value_heads=48, vocab_size=128, head_dim=256)
    raw = dict(architectures=["Qwen3_5ForConditionalGeneration"], text_config=text.to_dict(),
        quantization_config=dict(quant_method="modelopt", quant_algo="MIXED_PRECISION",
                                 quantized_layers={}),
        vision_config=dict(model_type="some_other_vision"))
    (tmp_path / "config.json").write_text(json.dumps(raw))
    # A text-only preparation reads neither vision_config nor the position sections; an
    # image preparation requires the qwen3_5_vision family and interleaved sections that
    # cover every frequency pair.
    assert ModelConfig.load(tmp_path).vision is None
    with pytest.raises(ValueError, match="qwen3_5_vision"):
        ModelConfig.load(tmp_path, vision=True)
    raw["text_config"]["rope_parameters"] = {**raw["text_config"]["rope_parameters"],
                                            "mrope_interleaved": False}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    assert ModelConfig.load(tmp_path).vision is None
    with pytest.raises(ValueError, match="interleaved"):
        ModelConfig.load(tmp_path, vision=True)
    raw["text_config"]["rope_parameters"] = {**raw["text_config"]["rope_parameters"],
        "mrope_interleaved": True, "mrope_section": [1, 1, 1]}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    assert ModelConfig.load(tmp_path).vision is None
    with pytest.raises(ValueError, match="rotary sections"):
        ModelConfig.load(tmp_path, vision=True)


def test_image_slots_require_vision_config_and_weights(checkpoint):
    manifest, _, _ = checkpoint
    with pytest.raises(ValueError, match="qwen3_5_vision"):
        weights.ModelWeights.load(manifest, "cpu", vision=True)
    path = manifest.snapshot / "config.json"
    raw = json.loads(path.read_text())
    raw["vision_config"] = dict(
        model_type="qwen3_5_vision",
        hidden_size=1152,
        num_heads=16,
        intermediate_size=4304,
        depth=27,
        out_hidden_size=128,
        num_position_embeddings=2304,
    )
    raw["text_config"]["rope_parameters"] = {
        **raw["text_config"]["rope_parameters"],
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
    }
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=r"model\.visual\.\* weights"):
        weights.ModelWeights.load(manifest, "cpu", vision=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_grouped_ba_loads_each_source_once_and_shares_canonical_views(checkpoint, dtype):
    manifest, sources, copies = checkpoint
    names = tuple(f"{TEXT_PREFIX}.layers.0.linear_attn.in_proj_{field}.weight" for field in ("b", "a"))
    for name in names:
        sources[name] = sources[name].to(dtype)
    loaded = weights.ModelWeights.load(manifest, "cpu")
    combined = loaded.projections["layers.0.linear_attn.in_proj_ba"]
    assert combined.dtype == dtype
    assert torch.equal(combined, torch.cat([sources[name] for name in names]))
    for field, name in zip(("b", "a"), names, strict=True):
        assert copies.count(name) == 1
        assert f"layers.0.linear_attn.in_proj_{field}" not in loaded.projections
        parameter = getattr(loaded.tree.layers[0].linear_attn, "in_proj_" + field).weight
        assert torch.equal(parameter, sources[name])
        assert parameter.untyped_storage().data_ptr() == combined.untyped_storage().data_ptr()


def test_online_ba_conversion_receives_only_the_grouped_matrix(checkpoint, monkeypatch):
    manifest, sources, copies = checkpoint
    converted = []

    def convert(tensor):
        converted.append(tensor)
        return SimpleNamespace(out_features=tensor.shape[0], in_features=tensor.shape[1], source=tensor)

    monkeypatch.setattr(weights, "quantize_bf16_linear_as_mxfp8", convert)
    loaded = weights.ModelWeights.load(manifest, "cpu", online_mxfp8=True)
    combined = loaded.projections["layers.0.linear_attn.in_proj_ba"].source
    names = [f"{TEXT_PREFIX}.layers.0.linear_attn.in_proj_{field}.weight" for field in ("b", "a")]
    assert torch.equal(combined, torch.cat([sources[name] for name in names]))
    assert all(copies.count(name) == 1 for name in names)
    assert [tensor.shape[0] for tensor in converted].count(48) == 0
    assert [tensor.shape[0] for tensor in converted].count(96) == 1
    assert loaded.tree.layers[0].linear_attn.in_proj_a.weight.is_meta
    assert loaded.tree.layers[0].linear_attn.in_proj_b.weight.is_meta


@pytest.mark.parametrize("shapes", [((49, 128), (47, 128)), ((48, 64), (48, 64)), ((48, 128, 1), (48, 128))])
def test_grouped_components_reject_individual_shape_mismatches(checkpoint, shapes):
    manifest, sources, _ = checkpoint
    for field, shape in zip(("b", "a"), shapes, strict=True):
        name = f"{TEXT_PREFIX}.layers.0.linear_attn.in_proj_{field}.weight"
        sources[name] = torch.zeros(shape, dtype=torch.bfloat16)
        manifest.tensors[name] = SimpleNamespace(shape=shape)
    with pytest.raises(ValueError, match="checkpoint projection shape differs|missing quantized_layers declaration"):
        weights.ModelWeights.load(manifest, "cpu")


@pytest.mark.parametrize("fmt,fields,shapes", [
    ("MXFP8", ("qkv", "z"), ((10241, 128), (6143, 128))),
    ("NVFP4", ("b", "a"), ((48, 128), (48, 128))),
    ("MXFP4", ("b", "a"), ((48, 128), (48, 128))),
])
def test_quantized_group_members_validate_logical_geometry(checkpoint, fmt, fields, shapes):
    manifest, sources, _ = checkpoint
    path = manifest.snapshot / "config.json"
    raw = json.loads(path.read_text())
    quantization = raw["quantization_config"]["quantized_layers"]
    for field, shape in zip(fields, shapes, strict=True):
        prefix = f"{TEXT_PREFIX}.layers.0.linear_attn.in_proj_{field}"
        quantization[prefix] = dict(quant_algo=fmt, group_size=16 if fmt == "NVFP4" else 32)
        sources[prefix + ".weight"] = torch.empty(shape, device="meta", dtype=(
            torch.float8_e4m3fn if fmt == "MXFP8" else torch.uint8))
        manifest.tensors[prefix + ".weight"] = SimpleNamespace(shape=shape)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="checkpoint projection shape differs"):
        weights.ModelWeights.load(manifest, "cpu")


@pytest.mark.parametrize("formats,expected", [
    (("MXFP8", "MXFP8", None, None), ("ba", "qkvz")),
    (("FP8", "FP8", None, None), ("ba",)),
    (("MXFP8", "FP8", None, None), ("ba",)),
    ((None, None, None, None), ("ba",)),
    (("MXFP8", "MXFP8", "MXFP8", "MXFP8"), ("qkvzba",)),
])
def test_gdn_group_plan_preserves_format_eligibility(formats, expected):
    prefix = f"{TEXT_PREFIX}.layers.0.linear_attn.in_proj_"
    quantization = {prefix + field: dict(quant_algo=fmt, **({"group_size": 32} if fmt == "MXFP8" else {}))
                    for field, fmt in zip(("qkv", "z", "b", "a"), formats, strict=True) if fmt is not None}
    config = ModelConfig(dict(layer_types=["linear_attention"]), quantization)
    loader = DirectWeightLoader(SimpleNamespace(), "meta")
    loader.quantization = quantization
    loader._sources = {prefix + field + ".weight": torch.empty((128, 128), device="meta", dtype=torch.bfloat16)
                       for field in ("qkv", "z", "b", "a")}
    groups = weights._gdn_projection_groups(config, loader)
    assert tuple(groups) == tuple("layers.0.linear_attn.in_proj_" + field for field in expected)
    assert tuple(part for parts in groups.values() for part in parts) == tuple(
        prefix + field for group in expected for field in {
            "ba": ("b", "a"), "qkvz": ("qkv", "z"), "qkvzba": ("qkv", "z", "b", "a")}[group])


def test_four_way_grouping_requires_all_gdn_layers_to_have_mxfp8_inputs():
    fields = ("qkv", "z", "b", "a")
    quantization = {f"{TEXT_PREFIX}.layers.0.linear_attn.in_proj_{field}":
                    dict(quant_algo="MXFP8", group_size=32) for field in fields}
    config = ModelConfig(dict(layer_types=["linear_attention", "linear_attention", "full_attention"]), quantization)
    loader = DirectWeightLoader(SimpleNamespace(), "meta")
    loader.quantization = quantization
    loader._sources = {f"{TEXT_PREFIX}.layers.{layer}.linear_attn.in_proj_{field}.weight":
                       torch.empty((128, 128), device="meta", dtype=torch.bfloat16)
                       for layer in (0, 1) for field in fields}
    assert set(weights._gdn_projection_groups(config, loader)) == {
        "layers.0.linear_attn.in_proj_ba", "layers.0.linear_attn.in_proj_qkvz",
        "layers.1.linear_attn.in_proj_ba"}


@pytest.mark.parametrize("formats,expected", [
    (("MXFP8", "MXFP8", None, None), ("ba", "qkvz")),
    (("FP8", "FP8", None, None), ("qkv", "z", "ba")),
    (("MXFP8", "FP8", None, None), ("qkv", "z", "ba")),
    (("MXFP8", "MXFP8", "MXFP8", "MXFP8"), ("qkvzba",)),
    ((None, None, "NVFP4", "NVFP4"), ("qkv", "z", "ba")),
])
def test_quantized_load_plan_never_loads_replaced_individual_projections(checkpoint, monkeypatch, formats, expected):
    from ignition.preparation.quantization import projection_group_format

    manifest, sources, copies = checkpoint
    path = manifest.snapshot / "config.json"
    raw = json.loads(path.read_text())
    prefix = f"{TEXT_PREFIX}.layers.0.linear_attn.in_proj_"
    quantization = {}
    for field, fmt in zip(("qkv", "z", "b", "a"), formats, strict=True):
        if fmt is None:
            continue
        quantization[prefix + field] = dict(quant_algo=fmt)
        if fmt in ("MXFP8", "NVFP4"):
            quantization[prefix + field]["group_size"] = 32 if fmt == "MXFP8" else 16
        name = prefix + field + ".weight"
        rows, columns = sources[name].shape
        shape = (rows, columns // 2 if fmt == "NVFP4" else columns)
        sources[name] = torch.empty(shape, device="meta", dtype=torch.uint8 if fmt == "NVFP4" else torch.float8_e4m3fn)
        manifest.tensors[name] = SimpleNamespace(shape=shape)
    raw["quantization_config"]["quantized_layers"] = quantization
    path.write_text(json.dumps(raw))
    original = DirectWeightLoader.load_linear_group
    groups = []

    def pack(loader, parts, **kwargs):
        if not any(part in quantization for part in parts):
            return original(loader, parts, **kwargs)
        fmt = projection_group_format(quantization, parts)
        groups.append(tuple(part.removeprefix(prefix) for part in parts))
        copies.extend(part + ".weight" for part in parts)
        return SimpleNamespace(out_features=sum(sources[part + ".weight"].shape[0] for part in parts),
            in_features=sources[parts[0] + ".weight"].shape[1] * (2 if fmt == "nvfp4" else 1))

    monkeypatch.setattr(DirectWeightLoader, "load_linear_group", pack)
    loaded = weights.ModelWeights.load(manifest, "cpu")
    projected = tuple(name.removeprefix("layers.0.linear_attn.in_proj_")
                      for name in loaded.projections if name.startswith("layers.0.linear_attn.in_proj_"))
    assert projected == expected
    assert all(copies.count(prefix + field + ".weight") == 1 for field in ("qkv", "z", "b", "a"))
    if "qkvz" in expected:
        assert ("qkv", "z") in groups
        assert ("qkv",) not in groups and ("z",) not in groups
    if "qkvzba" in expected:
        assert groups == [("qkv", "z", "b", "a")]


def test_qwen35_08b_config_layout_vision_and_recipe_registration(tmp_path):
    from hyperflare_recipes.recipes import resolve
    from hyperflare_recipes.recipes.qwen38.vision import VisionScratch
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig
    from hyperflare_recipes.recipes.qwen38_dense.pool import continuation_layout, page_bytes
    from hyperflare_recipes.recipes.qwen38_dense.recipe import (
        QWEN35_08B_RECIPE,
        VISION_BYTES_08B,
        VISION_SLOT_BYTES_08B,
    )

    raw = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_act": "silu",
            "attention_bias": False,
            "hidden_size": 1024,
            "intermediate_size": 3584,
            "vocab_size": 248320,
            "num_hidden_layers": 24,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": True,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
        "vision_config": {
            "model_type": "qwen3_5",
            "hidden_size": 768,
            "num_heads": 12,
            "intermediate_size": 3072,
            "depth": 12,
            "out_hidden_size": 1024,
            "num_position_embeddings": 2304,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(raw))
    cfg = ModelConfig.load(tmp_path, vision=True)
    assert cfg.quantization == {}
    assert (cfg.linear_key_heads, cfg.linear_value_heads) == (16, 16)
    assert cfg.tie_word_embeddings is True

    costs = QWEN35_08B_RECIPE.plain_ranks[1]
    assert continuation_layout(cfg, mtp=False, rotary_offset=False).row_bytes == costs.state_row_bytes
    assert continuation_layout(cfg, mtp=False, rotary_offset=True).row_bytes == costs.image_state_row_bytes
    assert page_bytes(cfg, mtp=False) == costs.page_bytes
    assert costs.vision_bytes == VISION_BYTES_08B
    assert costs.vision_slot_bytes == VISION_SLOT_BYTES_08B

    scratch = VisionScratch.allocate(
        256,
        torch.device("meta"),
        1024,
        hidden_size=768,
        num_heads=12,
        intermediate_size=3072,
    )
    from hyperflare_recipes.recipes.qwen38_dense.recipe import VISION_TOWER_BYTES_08B, _estimate_vision_tower_bytes

    assert tuple(scratch.query.shape) == (256, 12, 64)
    assert tuple(scratch.merger_intermediate.shape) == (64, 3072)
    assert tuple(scratch.output.shape) == (64, 1024)
    scratch_asym = VisionScratch.allocate(
        256, torch.device("meta"), 1024, hidden_size=512, num_heads=8, intermediate_size=1536,
    )
    assert tuple(scratch_asym.intermediate.shape) == (256, 1536)
    assert tuple(scratch_asym.merger_intermediate.shape) == (64, 2048)
    assert _estimate_vision_tower_bytes(raw["vision_config"], 1024) == VISION_TOWER_BYTES_08B

    resolved = resolve("qwen3.5-0.8b")
    assert resolved.recipe is QWEN35_08B_RECIPE
    assert resolve("Qwen/Qwen3.5-0.8B").recipe is QWEN35_08B_RECIPE

    local_resolved = resolve(str(tmp_path))
    assert local_resolved.checkpoint.plain_ranks[1].state_row_bytes == costs.state_row_bytes
    assert local_resolved.checkpoint.plain_ranks[1].image_state_row_bytes == costs.image_state_row_bytes
    assert local_resolved.checkpoint.plain_ranks[1].page_bytes == costs.page_bytes
    assert local_resolved.checkpoint.plain_ranks[1].vision_slot_bytes == VISION_SLOT_BYTES_08B


def test_qwen35_08b_replacement_disables_27b_speculation_clamps_context_and_preserves_27b(tmp_path):
    from ignition import planning
    from ignition.cli import parse_args
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from ignition.planning import Gpu
    from hyperflare_recipes.recipes import recipes, resolve
    from hyperflare_recipes.recipes.qwen38_dense.recipe import RECIPE, _inspect_replacement

    # 27B geometry leaves declared costs untouched (returns None).
    cfg27 = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "hidden_size": 5120,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "max_position_embeddings": 262144,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 16,
        },
    }
    dir27 = tmp_path / "m27"
    dir27.mkdir()
    (dir27 / "config.json").write_text(json.dumps(cfg27))
    assert _inspect_replacement(dir27, RECIPE.checkpoints[0]) is None

    # Local 0.8B replacement with short context clamps context and auto-disables 27B DFlash2.
    cfg08 = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_act": "silu",
            "attention_bias": False,
            "hidden_size": 1024,
            "intermediate_size": 3584,
            "vocab_size": 248320,
            "num_hidden_layers": 24,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "max_position_embeddings": 32768,
            "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
        "vision_config": {
            "model_type": "qwen3_5",
            "hidden_size": 768,
            "num_heads": 12,
            "intermediate_size": 3072,
            "depth": 12,
            "out_hidden_size": 1024,
            "num_position_embeddings": 2304,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
        },
    }
    dir08 = tmp_path / "m08"
    dir08.mkdir()
    (dir08 / "config.json").write_text(json.dumps(cfg08))
    resolved = resolve(str(dir08))
    assert resolved.checkpoint.context == 32768
    assert resolved.checkpoint.draft_bytes == 0
    gpu = Gpu(index=0, name="GB10", uuid="GPU-0", total_bytes=128 << 30, free_bytes=120 << 30, capability=(12, 1), integrated=True)
    ctx = ParameterContext(
        recipe=resolved.recipe,
        checkpoint=resolved.checkpoint,
        root=resolved.recipe.parameters,
        defaults=resolved.recipe.parameters,
        gpus=(gpu,),
        world_size=1,
    )
    default_args = parse_args(["export", str(dir08)], recipes=recipes())
    resolved_params = resolved.recipe.parameters.resolve(default_args, None, resolved.checkpoint.alias, ctx)
    assert resolved_params.speculation is None
    plan = planning.plan(resolved.recipe, resolved.checkpoint, (gpu,), parameters=resolved_params)
    assert plan.parameters.speculation is None
    assert plan.context == 32768
    for flag_args in (
        ["--mtp-draft-tokens", "7"],
        ["--speculative-method", "dflash2"],
        ["--no-mtp-adaptive-verification"],
        ["--include-no-mtp"],
    ):
        explicit_args = parse_args(["export", str(dir08), *flag_args], recipes=recipes())
        with pytest.raises(UsageError, match="--no-mtp"):
            resolved.recipe.parameters.resolve(explicit_args, None, resolved.checkpoint.alias, ctx)
    with pytest.raises(UsageError, match="--no-mtp"):
        planning.plan(resolved.recipe, resolved.checkpoint, (gpu,), parameters=resolved.recipe.parameters)

    # Context below PAGE_TOKENS or non-int max_position_embeddings is rejected.
    for bad_pos in (64, True, "8192", 32768.0):
        cfg_bad_pos = json.loads(json.dumps(cfg08))
        cfg_bad_pos["text_config"]["max_position_embeddings"] = bad_pos
        dir_bad_pos = tmp_path / f"bad_pos_{type(bad_pos).__name__}_{bad_pos}"
        dir_bad_pos.mkdir()
        (dir_bad_pos / "config.json").write_text(json.dumps(cfg_bad_pos))
        with pytest.raises(UsageError, match="integer >= 128"):
            resolve(str(dir_bad_pos))

    # Unsupported layer_types fails closed rather than reverting to 27B costs.
    cfg_bad_layers = json.loads(json.dumps(cfg08))
    cfg_bad_layers["text_config"]["layer_types"] = ["sliding_attention"] * 24
    dir_bad_layers = tmp_path / "bad_layers"
    dir_bad_layers.mkdir()
    (dir_bad_layers / "config.json").write_text(json.dumps(cfg_bad_layers))
    with pytest.raises(UsageError, match="layer_types"):
        resolve(str(dir_bad_layers))


def test_qwen35_08b_unquantized_loader_tied_head_alias_template_and_vision_guards(tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    from ignition.preparation.frontend import annotated_template_asset
    from ignition.preparation.rebuild_manifest import declare_weights
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.qwen38.vision import PreparedVision, VisionMetadata, VisionScratch
    from hyperflare_recipes.recipes.qwen38_dense.bootstrap import _declared_weight_roots
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig

    # 1. Unquantized config loads empty quantization, while empty {} quantization_config fails closed.
    raw_plain = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_act": "silu",
            "attention_bias": False,
            "hidden_size": 1024,
            "intermediate_size": 3584,
            "vocab_size": 248320,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
        },
    }
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    (plain_dir / "config.json").write_text(json.dumps(raw_plain))
    cfg = ModelConfig.load(plain_dir)
    assert cfg.tie_word_embeddings is True
    assert cfg.quantization == {}
    loader = DirectWeightLoader(SimpleNamespace(metadata_path=plain_dir), torch.device("cpu"))
    assert loader.quantization == {}

    bad_dir = tmp_path / "bad_qcfg"
    bad_dir.mkdir()
    (bad_dir / "config.json").write_text(json.dumps({**raw_plain, "quantization_config": {}}))
    with pytest.raises(ValueError, match="MIXED_PRECISION"):
        ModelConfig.load(bad_dir)
    bad_loader = DirectWeightLoader(SimpleNamespace(metadata_path=bad_dir), torch.device("cpu"))
    with pytest.raises(ValueError, match="MIXED_PRECISION"):
        _ = bad_loader.quantization

    # 2. Tied lm_head aliases embed_tokens.weight in _declared_weight_roots + declare_weights.
    embed = torch.nn.Embedding(16, 8, dtype=torch.bfloat16)
    fake_weights = SimpleNamespace(
        tree=SimpleNamespace(embed_tokens=embed, norm=torch.nn.LayerNorm(8), layers=[]),
        projections={},
        head=embed.weight,
        draft=None,
        draft_head=None,
        vision=None,
    )
    roots, components = _declared_weight_roots(fake_weights)
    aliases = (("head", "embedding.weight"),) if fake_weights.head is fake_weights.tree.embed_tokens.weight else ()
    decl = declare_weights(roots, components=components, layers=(), aliases=aliases)
    assert decl.aliases == (("head", "embedding.weight"),)
    assert roots["head"] is roots["embedding"].weight

    # 3. Chat-template patch asset exists and enforces exact source SHA-256.
    patch_path = Path(__file__).parents[2] / "hyperflare_recipes/recipes/qwen38_dense/assets/chat_template.qwen35.patch.json"
    patch_data = json.loads(patch_path.read_text())
    assert patch_data["insertions"] == [3598, 7490]
    with pytest.raises(ValueError, match="SHA-256"):
        annotated_template_asset(b"mismatched template", patch_path)

    # 4. PreparedVision rejects mismatched scratch geometry against 0.8B module config.
    bad_scratch = VisionScratch.allocate(16, torch.device("meta"), 1024, hidden_size=1152, num_heads=16, intermediate_size=4304)
    fake_mod = SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=768,
            num_heads=12,
            intermediate_size=3072,
            depth=12,
            out_hidden_size=1024,
            spatial_merge_size=2,
            in_channels=3,
            temporal_patch_size=2,
            patch_size=16,
        )
    )
    with pytest.raises(ValueError, match="vision scratch geometry differs"):
        PreparedVision(fake_mod, bad_scratch, VisionMetadata.allocate(16, 1, torch.device("meta")), None, session=None)


def test_qwen35_08b_model_weights_load_tied_head_and_chat_template_selection(checkpoint, tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
    from ignition.preparation.rebuild_manifest import declare_weights
    from hyperflare_recipes.recipes.qwen38_dense.bootstrap import _chat_template_asset, _declared_weight_roots

    manifest, sources, _ = checkpoint
    path = manifest.snapshot / "config.json"
    raw = json.loads(path.read_text())
    raw.pop("quantization_config")
    raw["tie_word_embeddings"] = True
    raw["text_config"]["tie_word_embeddings"] = True
    raw["text_config"]["linear_num_key_heads"] = 16
    raw["text_config"]["linear_num_value_heads"] = 16
    path.write_text(json.dumps(raw))

    cfg = Qwen3_5TextConfig(**raw["text_config"])
    tree = canonical_tree(Qwen3_5TextModel, cfg)
    sources.clear()
    manifest.tensors.clear()
    for idx, (name, param) in enumerate(tree.named_parameters()):
        key = TEXT_PREFIX + "." + name
        tensor = torch.full(param.shape, (idx + 1) / 16, dtype=torch.bfloat16)
        sources[key] = tensor
        manifest.tensors[key] = SimpleNamespace(shape=tensor.shape, dtype="BF16")

    from ignition.preparation.rebuild_manifest import weight_payload_declaration
    from hyperflare_recipes.recipes.qwen38_dense.bootstrap import (
        PreparationConfig,
        _resolve_sampling_defaults,
        _weight_aliases,
    )
    from hyperflare_recipes.recipes.qwen38_dense.recipe import (
        QWEN35_08B_RECIPE,
        RECIPE,
        _sampling_defaults_for_plan,
    )

    loaded = weights.ModelWeights.load(manifest, "cpu")
    assert loaded.config.tie_word_embeddings is True
    assert loaded.head is loaded.tree.embed_tokens.weight
    roots, components = _declared_weight_roots(loaded)
    aliases = _weight_aliases(loaded)
    decl = declare_weights(roots, components=components, layers=(), aliases=aliases)
    assert decl.aliases == (("head", "embedding.weight"),)
    assert roots["head"] is roots["embedding"].weight
    views = {view["name"]: view for view in weight_payload_declaration(decl)["views"]}
    assert views["head"]["alias_of"] == "embedding.weight"
    assert views["head"]["address"] == views["embedding.weight"]["address"]
    assert "alias_of" not in views["embedding.weight"]

    # Local 0.8B replacement via 27B RECIPE resolves 0.8B sampling defaults, and direct bootstrap fails closed on unknown geometry.
    dir08_sd = tmp_path / "sd08"
    dir08_sd.mkdir()
    (dir08_sd / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "hidden_size": 1024,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
        },
    }))
    sd_plan = _sampling_defaults_for_plan(dir08_sd, SimpleNamespace(recipe=RECIPE))
    assert sd_plan == QWEN35_08B_RECIPE.sampling_defaults.as_dict()
    cfg_08b = ModelConfig({
        "hidden_size": 1024,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
    }, {})
    cfg_27b = ModelConfig({
        "hidden_size": 5120,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 16,
    }, {})
    cfg_other = ModelConfig({
        "hidden_size": 2048,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 8,
    }, {})
    assert _resolve_sampling_defaults(
        PreparationConfig(parameters=QWEN35_08B_RECIPE.parameters), cfg_08b,
    ) == QWEN35_08B_RECIPE.sampling_defaults.as_dict()
    assert _resolve_sampling_defaults(
        PreparationConfig(parameters=QWEN35_08B_RECIPE.parameters), cfg_27b,
    ) == RECIPE.sampling_defaults.as_dict()
    with pytest.raises(ValueError, match="non-canonical Qwen dense geometry"):
        _resolve_sampling_defaults(
            PreparationConfig(parameters=QWEN35_08B_RECIPE.parameters), cfg_other,
        )

    qwen35_patch = Path(__file__).parents[2] / "hyperflare_recipes/recipes/qwen38_dense/assets/chat_template.qwen35_08b.patch.json"
    qwen38_patch = Path(__file__).parents[2] / "hyperflare_recipes/recipes/qwen38/assets/chat_template.patch.json"
    qwen35_sha = json.loads(qwen35_patch.read_text())["source_sha256"]
    qwen38_sha = json.loads(qwen38_patch.read_text())["source_sha256"]

    seen_patches = []
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.qwen38_dense.bootstrap.annotated_template_asset",
        lambda data, patch: (seen_patches.append(Path(patch).resolve()), {"patch": Path(patch).name})[1],
    )
    snap = tmp_path / "tpl"
    snap.mkdir()
    (snap / "chat_template.jinja").write_bytes(b"unknown template")
    with pytest.raises(ValueError, match="does not match any bundled Qwen dense patch"):
        _chat_template_asset(snap)

    monkeypatch.setattr(hashlib, "sha256", lambda _b: SimpleNamespace(hexdigest=lambda: qwen38_sha))
    _chat_template_asset(snap)
    assert seen_patches[-1] == qwen38_patch.resolve()

    monkeypatch.setattr(hashlib, "sha256", lambda _b: SimpleNamespace(hexdigest=lambda: qwen35_sha))
    _chat_template_asset(snap)
    assert seen_patches[-1] == qwen35_patch.resolve()
