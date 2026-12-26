# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 dense 2B, 4B, and 9B declarations, geometry, tied embeddings, vision, and replacements."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.cli.config import Configuration
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.rebuild_manifest import declare_weights, weight_payload_declaration

from hyperflare_recipes.components.model import canonical_tree
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.qwen38.vision import PreparedVision, VisionScratch
from hyperflare_recipes.recipes.qwen38_dense import bootstrap, frontend, weights
from hyperflare_recipes.recipes.qwen38_dense.config import (
    ModelConfig,
    TEXT_PREFIX,
    kv_page_bytes,
    state_row_bytes,
    vision_tower_bytes,
)
from hyperflare_recipes.recipes.qwen38_dense.decoder import Scratch
from hyperflare_recipes.recipes.qwen38_dense.pool import continuation_layout, page_bytes
from hyperflare_recipes.recipes.qwen38_dense.recipe import (
    QWEN35_9B_RECIPE,
    QWEN35_DENSE_RECIPE,
    RECIPE as QWEN38_DENSE_RECIPE,
    VISION_INPUT_BYTES,
    VISION_SLOT_BYTES_2B,
    VISION_SLOT_BYTES_4B,
    VISION_SLOT_BYTES_9B,
    VISION_TOWER_BYTES,
    VISION_TOWER_BYTES_2B,
    VISION_TOWER_BYTES_4B,
    VISION_TOWER_BYTES_9B,
    _DRAFT_BYTES_9B,
    _MMFLASH_PAGE_BYTES,
    _MMFLASH_PARTIAL_REGION_BYTES,
)


def _layer_types(num_layers: int) -> list[str]:
    return ["full_attention" if index % 4 == 3 else "linear_attention" for index in range(num_layers)]


def _qwen35_2b_raw(*, vision: bool = True, quantization_config=None) -> dict:
    raw = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "vocab_size": 248320,
            "num_hidden_layers": 24,
            "layer_types": _layer_types(24),
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": True,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 248044,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
    }
    if vision:
        raw["vision_config"] = {
            "model_type": "qwen3_5",
            "depth": 24,
            "hidden_size": 1024,
            "num_heads": 16,
            "intermediate_size": 4096,
            "out_hidden_size": 2048,
            "num_position_embeddings": 2304,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
        }
    if quantization_config is not None:
        raw["quantization_config"] = quantization_config
    return raw


def _qwen35_4b_raw(*, vision: bool = True, quantization_config=None) -> dict:
    raw = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2560,
            "intermediate_size": 9216,
            "vocab_size": 248320,
            "num_hidden_layers": 32,
            "layer_types": _layer_types(32),
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": True,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 248044,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
    }
    if vision:
        raw["vision_config"] = {
            "model_type": "qwen3_5",
            "depth": 24,
            "hidden_size": 1024,
            "num_heads": 16,
            "intermediate_size": 4096,
            "out_hidden_size": 2560,
            "num_position_embeddings": 2304,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
        }
    if quantization_config is not None:
        raw["quantization_config"] = quantization_config
    return raw


def _qwen35_9b_raw(*, vision: bool = True, quantization_config=None) -> dict:
    raw = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "vocab_size": 248320,
            "num_hidden_layers": 32,
            "layer_types": _layer_types(32),
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "hidden_act": "silu",
            "attention_bias": False,
            # Omitted inside text_config on Qwen/Qwen3.5-9B; top-level declares false.
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 248044,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
    }
    if vision:
        raw["vision_config"] = {
            "model_type": "qwen3_5",
            "depth": 27,
            "hidden_size": 1152,
            "num_heads": 16,
            "intermediate_size": 4304,
            "out_hidden_size": 4096,
            "num_position_embeddings": 2304,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
        }
    if quantization_config is not None:
        raw["quantization_config"] = quantization_config
    return raw


def _qwen38_27b_raw(*, vision: bool = True, quantization_config=None) -> dict:
    raw = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "vocab_size": 248320,
            "num_hidden_layers": 64,
            "layer_types": _layer_types(64),
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 248044,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
    }
    if vision:
        raw["vision_config"] = {
            "model_type": "qwen3_5_vision",
            "depth": 27,
            "hidden_size": 1152,
            "num_heads": 16,
            "intermediate_size": 4304,
            "out_hidden_size": 5120,
            "num_position_embeddings": 2304,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
        }
    if quantization_config is not None:
        raw["quantization_config"] = quantization_config
    return raw


def _write_local_checkpoint(directory: Path, raw: dict, total_size: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(raw))
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": {}})
    )
    return directory


def _gpu(vram_gib: int = 72) -> planning.Gpu:
    return planning.Gpu(0, "NVIDIA RTX PRO 5000 Blackwell", "GPU-0", vram_gib << 30, (vram_gib - 1) << 30, (12, 0))


def test_qwen35_dense_declaration_and_layout_bytes():
    for alias, repository, served_name, expected_recipe, raw_fn, tower_bytes, slot_bytes, expected_page_bytes, expected_draft_bytes in (
        ("qwen3.5-2b", "Qwen/Qwen3.5-2B", "Qwen3.5-2B", QWEN35_DENSE_RECIPE, _qwen35_2b_raw, VISION_TOWER_BYTES_2B, VISION_SLOT_BYTES_2B, 786_432, 0),
        ("qwen3.5-4b", "Qwen/Qwen3.5-4B", "Qwen3.5-4B", QWEN35_DENSE_RECIPE, _qwen35_4b_raw, VISION_TOWER_BYTES_4B, VISION_SLOT_BYTES_4B, 2_097_152, 0),
        ("qwen3.5-9b", "Qwen/Qwen3.5-9B", "Qwen3.5-9B", QWEN35_9B_RECIPE, _qwen35_9b_raw, VISION_TOWER_BYTES_9B, VISION_SLOT_BYTES_9B, 2_097_152, _DRAFT_BYTES_9B),
    ):
        model = resolve(alias)
        assert model.recipe is expected_recipe
        assert resolve(repository).checkpoint is model.checkpoint
        assert model.recipe.served_name(model.checkpoint) == served_name
        assert model.checkpoint.draft_bytes == expected_draft_bytes
        assert set(model.checkpoint.ranks) == set(model.checkpoint.plain_ranks) == {1}

        raw = raw_fn()
        config = ModelConfig.from_dict(raw, vision=True)
        assert vision_tower_bytes(config.vision) == tower_bytes
        plain_layout = continuation_layout(config, mtp=False, rotary_offset=False)
        image_layout = continuation_layout(config, mtp=False, rotary_offset=True)
        plain_costs = model.recipe.costs(1, None, model.checkpoint)
        assert plain_costs.state_row_bytes == plain_layout.row_bytes == state_row_bytes(config, mtp=False, rotary_offset=False)
        assert plain_costs.image_state_row_bytes == image_layout.row_bytes == state_row_bytes(config, mtp=False, rotary_offset=True)
        assert plain_costs.page_bytes == page_bytes(config) == kv_page_bytes(config) == expected_page_bytes
        assert plain_costs.vision_bytes == tower_bytes + VISION_INPUT_BYTES
        assert plain_costs.vision_slot_bytes == slot_bytes
        if expected_draft_bytes > 0:
            assert model.recipe.speculation is not None
            assert model.recipe.speculation.method == "dflash"
            assert model.recipe.speculation.draft_tokens == 15
            mtp_costs = model.recipe.costs(1, model.recipe.speculation, model.checkpoint)
            assert mtp_costs.state_row_bytes == state_row_bytes(
                config, mtp=True, verification_width=16, rotary_offset=False,
                draft_region_bytes=_MMFLASH_PARTIAL_REGION_BYTES,
            )
            assert mtp_costs.image_state_row_bytes == state_row_bytes(
                config, mtp=True, verification_width=16, rotary_offset=True,
                draft_region_bytes=_MMFLASH_PARTIAL_REGION_BYTES,
            )
            assert mtp_costs.page_bytes == expected_page_bytes + _MMFLASH_PAGE_BYTES
        else:
            assert model.recipe.speculation is None

    # 27B vision tower and plain continuation layout remain exact.
    raw_27b = _qwen38_27b_raw()
    cfg_27b = ModelConfig.from_dict(raw_27b, vision=True)
    assert vision_tower_bytes(cfg_27b.vision) == VISION_TOWER_BYTES
    assert state_row_bytes(cfg_27b, mtp=False, rotary_offset=False) == 158_148_864
    assert state_row_bytes(cfg_27b, mtp=False, rotary_offset=True) == 158_149_120
    assert kv_page_bytes(cfg_27b) == 4_194_304


def test_config_resolves_tie_word_embeddings_plain_bf16_and_vision_geometries():
    from transformers import Qwen3_5TextConfig

    cfg_4b = ModelConfig.from_dict(_qwen35_4b_raw(), vision=True)
    assert cfg_4b.tie_word_embeddings is True
    assert cfg_4b.quantization == {}
    assert (cfg_4b.gdn_key_heads, cfg_4b.gdn_value_heads, cfg_4b.gdn_conv_dim, cfg_4b.gdn_value_dim) == (
        16, 32, 8192, 4096,
    )
    assert Qwen3_5TextConfig.from_dict(cfg_4b.text).tie_word_embeddings is True

    # 9B omits tie_word_embeddings inside text_config and declares false at top level.
    cfg_9b = ModelConfig.from_dict(_qwen35_9b_raw(), vision=True)
    assert cfg_9b.tie_word_embeddings is False
    assert cfg_9b.text["tie_word_embeddings"] is False
    assert Qwen3_5TextConfig.from_dict(cfg_9b.text).tie_word_embeddings is False

    # Conflicting or non-boolean tie_word_embeddings fail closed.
    conflicting = _qwen35_4b_raw()
    conflicting["tie_word_embeddings"] = False
    with pytest.raises(ValueError, match="conflicting"):
        ModelConfig.from_dict(conflicting)
    non_bool = _qwen35_9b_raw()
    non_bool["tie_word_embeddings"] = 1
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        ModelConfig.from_dict(non_bool)

    # Unsupported non-None quantization_config fails closed.
    bad_quant = _qwen35_9b_raw(quantization_config={"quant_method": "unsupported"})
    with pytest.raises(ValueError, match="MIXED_PRECISION"):
        ModelConfig.from_dict(bad_quant)

    # Unsupported vision tower geometry fails closed when vision=True, ignored when vision=False.
    bad_vision = _qwen35_4b_raw()
    bad_vision["vision_config"]["hidden_size"] = 768
    bad_vision["vision_config"]["depth"] = 12
    assert ModelConfig.from_dict(bad_vision, vision=False).vision is None
    with pytest.raises(ValueError, match="vision geometry"):
        ModelConfig.from_dict(bad_vision, vision=True)

    # Non-divisible GDN head counts fail closed.
    bad_gdn = _qwen35_4b_raw()
    bad_gdn["text_config"]["linear_num_value_heads"] = 30
    with pytest.raises(ValueError, match="divide"):
        ModelConfig.from_dict(bad_gdn)


def _mock_loader(monkeypatch, sources):
    def enter(loader):
        loader._sources = sources
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, **kwargs: dst.copy_(src)
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)


def _synthetic_dense_sources(config_dict: dict, *, include_lm_head: bool, include_vision: bool = False):
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel, Qwen3_5VisionConfig, Qwen3_5VisionModel

    text_cfg = Qwen3_5TextConfig.from_dict(config_dict["text_config"])
    tree = canonical_tree(Qwen3_5TextModel, text_cfg)
    sources = {
        TEXT_PREFIX + "." + name: torch.zeros(param.shape, dtype=torch.bfloat16)
        for name, param in tree.named_parameters()
    }
    if include_lm_head:
        sources["lm_head.weight"] = torch.ones((text_cfg.vocab_size, text_cfg.hidden_size), dtype=torch.bfloat16)
    if include_vision:
        vision_model = canonical_tree(Qwen3_5VisionModel, Qwen3_5VisionConfig.from_dict(config_dict["vision_config"]))
        for name, param in vision_model.named_parameters():
            sources["model.visual." + name] = torch.zeros(param.shape, dtype=torch.bfloat16)
    return sources


def _manifest_for(snapshot: Path, sources: dict[str, torch.Tensor]):
    return SimpleNamespace(
        snapshot=snapshot,
        metadata_path=snapshot,
        tensors={
            name: SimpleNamespace(shape=t.shape, dtype="BF16" if t.dtype == torch.bfloat16 else "F8_E4M3")
            for name, t in sources.items()
        },
    )


def test_plain_bf16_tied_and_untied_loading_and_rebuild_aliases(tmp_path, monkeypatch):
    # Synthetic 4B-style tied BF16 checkpoint without quantization_config and without lm_head.weight.
    raw_tied = _qwen35_4b_raw(vision=False)
    raw_tied["text_config"].update(
        hidden_size=128, intermediate_size=256, vocab_size=128,
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2, num_key_value_heads=1,
        linear_num_key_heads=16, linear_num_value_heads=32,
    )
    tied_dir = tmp_path / "tied"
    tied_dir.mkdir()
    (tied_dir / "config.json").write_text(json.dumps(raw_tied))
    sources = _synthetic_dense_sources(raw_tied, include_lm_head=False)
    _mock_loader(monkeypatch, sources)

    loaded = weights.ModelWeights.load(_manifest_for(tied_dir, sources), "cpu")
    assert loaded.head is loaded.tree.embed_tokens.weight
    roots, components = bootstrap._declared_weight_roots(loaded)
    aliases = bootstrap._declared_weight_aliases(loaded)
    assert aliases == (("head", "embedding.weight"),)
    payload = weight_payload_declaration(declare_weights(roots, components=components, layers=(), aliases=aliases))
    by_name = {entry["name"]: entry for entry in payload["views"]}
    assert by_name["head"]["alias_of"] == "embedding.weight"

    # Untied checkpoint (top-level false, omitted in text_config) loads distinct lm_head and emits no alias.
    raw_untied = _qwen35_9b_raw(vision=False)
    raw_untied["text_config"].update(
        hidden_size=128, intermediate_size=256, vocab_size=128,
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2, num_key_value_heads=1,
        linear_num_key_heads=16, linear_num_value_heads=32,
    )
    untied_dir = tmp_path / "untied"
    untied_dir.mkdir()
    (untied_dir / "config.json").write_text(json.dumps(raw_untied))
    untied_sources = _synthetic_dense_sources(
        {**raw_untied, "text_config": {**raw_untied["text_config"], "tie_word_embeddings": False}},
        include_lm_head=True,
    )
    _mock_loader(monkeypatch, untied_sources)
    untied = weights.ModelWeights.load(_manifest_for(untied_dir, untied_sources), "cpu")
    assert untied.head is not untied.tree.embed_tokens.weight
    assert bootstrap._declared_weight_aliases(untied) == ()

    # Untied checkpoint missing lm_head fails closed.
    missing_sources = {k: v for k, v in untied_sources.items() if not k.startswith("lm_head.")}
    _mock_loader(monkeypatch, missing_sources)
    with pytest.raises(ValueError, match="missing lm_head"):
        weights.ModelWeights.load(_manifest_for(untied_dir, missing_sources), "cpu")

    # Tied checkpoint declaring quantized lm_head without lm_head.* weights fails closed.
    quantized_tied = _qwen35_4b_raw(vision=False, quantization_config={
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {"lm_head": {"quant_algo": "MXFP8", "group_size": 32}},
    })
    quantized_tied["text_config"].update(
        hidden_size=128, intermediate_size=256, vocab_size=128,
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2, num_key_value_heads=1,
        linear_num_key_heads=16, linear_num_value_heads=32,
    )
    quantized_tied_dir = tmp_path / "tied_quantized_missing_head"
    quantized_tied_dir.mkdir()
    (quantized_tied_dir / "config.json").write_text(json.dumps(quantized_tied))
    _mock_loader(monkeypatch, sources)
    with pytest.raises(ValueError, match="quantized lm_head without lm_head weights"):
        weights.ModelWeights.load(_manifest_for(quantized_tied_dir, sources), "cpu")

    # Plain BF16 checkpoint smuggling an undeclared FP8 tensor still fails closed in linear_format.
    smuggled = dict(untied_sources)
    smuggled["lm_head.weight"] = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
    _mock_loader(monkeypatch, smuggled)
    with pytest.raises(ValueError, match="missing quantized_layers declaration"):
        weights.ModelWeights.load(_manifest_for(untied_dir, smuggled), "cpu")


def test_online_mxfp8_groups_bf16_gdn_qkvz_and_ba_into_contiguous_targets(tmp_path, monkeypatch):
    raw = _qwen35_4b_raw(vision=False)
    raw["text_config"].update(
        hidden_size=128, intermediate_size=256, vocab_size=128,
        num_hidden_layers=1, layer_types=["linear_attention"],
        num_attention_heads=2, num_key_value_heads=1,
        linear_num_key_heads=16, linear_num_value_heads=32,
    )
    ckpt_dir = tmp_path / "bf16_online_mxfp8"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(raw))
    sources = _synthetic_dense_sources(raw, include_lm_head=False)
    _mock_loader(monkeypatch, sources)

    converted_shapes = []

    def fake_quantize(tensor):
        converted_shapes.append(tuple(tensor.shape))
        return SimpleNamespace(out_features=tensor.shape[0], in_features=tensor.shape[1])

    monkeypatch.setattr(weights, "quantize_bf16_linear_as_mxfp8", fake_quantize)
    loaded = weights.ModelWeights.load(_manifest_for(ckpt_dir, sources), "cpu", online_mxfp8=True)
    assert loaded.head is loaded.tree.embed_tokens.weight
    assert "layers.0.linear_attn.in_proj_qkvz" in loaded.projections
    assert "layers.0.linear_attn.in_proj_ba" in loaded.projections
    assert "layers.0.linear_attn.in_proj_qkv" not in loaded.projections
    assert "layers.0.linear_attn.in_proj_z" not in loaded.projections
    # Combined qkv (8192) + z (4096) = 12288 rows and ba (32 + 32) = 64 rows.
    assert (12288, 128) in converted_shapes
    assert (64, 128) in converted_shapes


def test_plain_bf16_4b_vision_weights_load_without_quantization_config(tmp_path, monkeypatch):
    raw = _qwen35_4b_raw(vision=True)
    raw["text_config"].update(
        hidden_size=128, intermediate_size=256, vocab_size=128,
        num_hidden_layers=1, layer_types=["linear_attention"],
        num_attention_heads=2, num_key_value_heads=1,
        linear_num_key_heads=16, linear_num_value_heads=32,
    )
    raw["vision_config"].update(out_hidden_size=128)
    ckpt_dir = tmp_path / "bf16_4b_vision"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(raw))
    sources = _synthetic_dense_sources(raw, include_lm_head=False, include_vision=True)
    _mock_loader(monkeypatch, sources)

    loaded = weights.ModelWeights.load(_manifest_for(ckpt_dir, sources), "cpu", vision=True)
    assert loaded.vision is not None
    assert loaded.vision.projections["blocks.0.attn.qkv"].shape == (3072, 1024)
    assert loaded.vision.projections["merger.linear_fc1"].shape == (4096, 4096)
    assert loaded.vision.projections["merger.linear_fc2"].shape == (128, 4096)


def test_vision_scratch_and_prepared_vision_parameterization():
    scratch_4b = VisionScratch.allocate(
        256, torch.device("cpu"), 2560, hidden_size=1024, num_heads=16, intermediate_size=4096,
    )
    assert scratch_4b.hidden.shape == (256, 1024)
    assert scratch_4b.qkv.shape == (256, 3072)
    assert scratch_4b.query.shape == (256, 16, 64)
    assert scratch_4b.intermediate.shape == (256, 4096)
    assert scratch_4b.merger_intermediate.shape == (64, 4096)
    assert scratch_4b.output.shape == (64, 2560)

    scratch_9b = VisionScratch.allocate(
        256, torch.device("cpu"), 4096, hidden_size=1152, num_heads=16, intermediate_size=4304,
    )
    assert scratch_9b.hidden.shape == (256, 1152)
    assert scratch_9b.query.shape == (256, 16, 72)
    assert scratch_9b.merger_intermediate.shape == (64, 4608)
    assert scratch_9b.output.shape == (64, 4096)

    # Mismatched scratch hidden width for 4B vision module fails closed.
    cfg_4b = SimpleNamespace(
        hidden_size=1024, num_heads=16, intermediate_size=4096, depth=24, out_hidden_size=2560, spatial_merge_size=2,
    )
    wrong_scratch = VisionScratch.allocate(256, torch.device("cpu"), 2560)
    with pytest.raises(ValueError, match="scratch geometry differs"):
        PreparedVision(SimpleNamespace(config=cfg_4b), wrong_scratch, None, None, session=None)

    # Unsupported vision tower geometry fails closed.
    bad_cfg = SimpleNamespace(
        hidden_size=512, num_heads=8, intermediate_size=2048, depth=12, out_hidden_size=2560, spatial_merge_size=2,
    )
    with pytest.raises(ValueError, match="vision geometry differs"):
        PreparedVision(SimpleNamespace(config=bad_cfg), wrong_scratch, None, None, session=None)


def test_decoder_scratch_parameterizes_gdn_and_mlp_tensor_fp8_width():
    cfg_4b = ModelConfig.from_dict(_qwen35_4b_raw())
    scratch = Scratch.allocate(8, 2, cfg_4b, torch.device("cpu"))
    assert scratch.gdn.projected_qkv.shape == (8, 8192)
    assert scratch.gdn.recurrence.shape == (8, 4096)
    assert scratch.quantized.shape == (0,)

    # Tensor-FP8 MLP down_proj widens quantized staging to intermediate_size.
    raw_fp8 = _qwen35_4b_raw(quantization_config={
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {
            f"{TEXT_PREFIX}.layers.0.mlp.down_proj": {"quant_algo": "FP8"},
        },
    })
    cfg_fp8 = ModelConfig.from_dict(raw_fp8)
    scratch_fp8 = Scratch.allocate(4, 1, cfg_fp8, torch.device("cpu"))
    assert scratch_fp8.quantized.shape == (4 * 9216,)


def test_chat_template_patch_dispatch_and_fail_closed(tmp_path, monkeypatch):
    assert len(frontend.PATCHES) == 3
    digests = {}
    for path in frontend.PATCHES:
        payload = json.loads(path.read_text())
        digests[path.name] = payload["source_sha256"]
        assert len(payload["source_sha256"]) == 64
        assert len(payload["result_sha256"]) == 64
        assert payload["insertions"] == sorted(payload["insertions"]) and len(payload["insertions"]) == 2
    assert digests["chat_template.qwen35.patch.json"] == (
        "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
    )

    # Synthetic patch dispatch selects matching digest and fails closed on modified bytes.
    source_a = b"alpha {{ messages }}"
    source_b = b"beta {{ messages }}"
    mark = b"{%- mark -%}"
    patch_a = tmp_path / "a.patch.json"
    patch_b = tmp_path / "b.patch.json"
    for path, src in ((patch_a, source_a), (patch_b, source_b)):
        res = src + mark
        path.write_text(json.dumps({
            "source_sha256": hashlib.sha256(src).hexdigest(),
            "result_sha256": hashlib.sha256(res).hexdigest(),
            "insertions": [len(src)],
        }))
    monkeypatch.setattr(frontend, "PATCHES", (patch_a, patch_b))
    assert frontend.chat_template_patch(source_a) == patch_a
    assert frontend.chat_template_patch(source_b) == patch_b
    (tmp_path / "chat_template.jinja").write_bytes(source_b)
    assert frontend.chat_template_asset(tmp_path)["text"] == (source_b + mark).decode()

    unmatched = source_b + b" "
    with pytest.raises(ValueError, match=hashlib.sha256(unmatched).hexdigest()):
        frontend.chat_template_patch(unmatched)


def test_replacement_inspection_and_parameter_lifecycle(tmp_path):
    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    host = preparation.Host((_gpu(72),), None)

    # 1. Unregistered local 9B BF16 replacement enables MMFlash DFlash by default and supports --no-mtp.
    dir_9b = _write_local_checkpoint(tmp_path / "local-9b", _qwen35_9b_raw(), 19_306_216_416)
    model_9b = resolve(str(dir_9b))
    assert model_9b.recipe is QWEN38_DENSE_RECIPE
    assert model_9b.checkpoint.draft_bytes == _DRAFT_BYTES_9B
    assert model_9b.checkpoint.expansion_bytes == 0
    assert model_9b.checkpoint.device_bytes == (19_306_216_416 - VISION_TOWER_BYTES_9B) + _DRAFT_BYTES_9B
    assert model_9b.checkpoint.plain_ranks[1].state_row_bytes == 53_616_896
    assert model_9b.checkpoint.plain_ranks[1].image_state_row_bytes == 53_617_152
    assert model_9b.checkpoint.plain_ranks[1].page_bytes == 2_097_152
    assert model_9b.checkpoint.ranks[1].state_row_bytes == 60_825_856
    assert model_9b.checkpoint.ranks[1].image_state_row_bytes == 60_826_112
    assert model_9b.checkpoint.ranks[1].page_bytes == 2_097_152 + _MMFLASH_PAGE_BYTES

    default_9b_args = parse_args(["export", str(dir_9b)], recipes=recipes())
    default_9b_params = preparation.resolve_parameters(model_9b, default_9b_args, configuration)
    default_9b_plan = preparation.derive(configuration, model_9b, host, gpus="0", parameters=default_9b_params)
    assert default_9b_plan.speculation is not None
    assert default_9b_plan.speculation.method == "dflash"
    assert default_9b_plan.speculation.draft_tokens == 15
    assert default_9b_plan.image_concurrency == 4

    # Default local 9B reproduction_args round-trip through parse_args -> resolve_parameters,
    # explicit --speculative-method dflash parses cleanly, and --speculative-method dflash2 is rejected.
    default_9b_ctx = ParameterContext(
        recipe=model_9b.recipe, checkpoint=model_9b.checkpoint,
        root=default_9b_plan.parameters, defaults=model_9b.recipe.parameters,
        world_size=default_9b_plan.world_size, gpus=default_9b_plan.gpus,
    )
    default_9b_repro = default_9b_plan.parameters.reproduction_args(default_9b_ctx)
    default_9b_repro_args = parse_args(["export", str(dir_9b), *default_9b_repro], recipes=recipes())
    default_9b_repro_params = preparation.resolve_parameters(model_9b, default_9b_repro_args, configuration)
    assert default_9b_repro_params.speculation is not None
    assert default_9b_repro_params.speculation.method == "dflash"
    assert default_9b_repro_params.speculation.draft_tokens == 15

    explicit_9b_args = parse_args(
        ["export", str(dir_9b), "--speculative-method", "dflash", "--online-mxfp8"],
        recipes=recipes(),
    )
    explicit_9b_params = preparation.resolve_parameters(model_9b, explicit_9b_args, configuration)
    explicit_9b_plan = preparation.derive(configuration, model_9b, host, gpus="0", parameters=explicit_9b_params)
    explicit_9b_ctx = ParameterContext(
        recipe=model_9b.recipe, checkpoint=model_9b.checkpoint,
        root=explicit_9b_plan.parameters, defaults=model_9b.recipe.parameters,
        world_size=explicit_9b_plan.world_size, gpus=explicit_9b_plan.gpus,
    )
    assert (
        "speculation.draft_body_quantization",
        ParameterScope.DRAFT_WEIGHT,
        "mxfp8",
    ) in explicit_9b_plan.parameters.manifest_parameters(explicit_9b_ctx)
    explicit_9b_repro = explicit_9b_plan.parameters.reproduction_args(explicit_9b_ctx)
    explicit_9b_repro_args = parse_args(["export", str(dir_9b), *explicit_9b_repro], recipes=recipes())
    explicit_9b_repro_params = preparation.resolve_parameters(model_9b, explicit_9b_repro_args, configuration)
    assert explicit_9b_repro_params.speculation is not None
    assert explicit_9b_repro_params.speculation.method == "dflash"
    assert explicit_9b_repro_params.online_mxfp8.enabled is True

    with pytest.raises(SystemExit) as bad_9b_method:
        parse_args(["export", str(dir_9b), "--speculative-method", "dflash2"], recipes=recipes())
    assert bad_9b_method.value.code == 2

    # --no-mtp disables speculation and allows --mixed-prefill on 9B replacements.
    for extra in (["--no-mtp"], ["--no-mtp", "--mixed-prefill"], ["--no-mtp", "--online-mxfp8"]):
        args = parse_args(["export", str(dir_9b), *extra], recipes=recipes())
        params = preparation.resolve_parameters(model_9b, args, configuration)
        plan = preparation.derive(configuration, model_9b, host, gpus="0", parameters=params)
        assert plan.speculation is None
        assert plan.image_concurrency == 4
        ctx = ParameterContext(
            recipe=model_9b.recipe, checkpoint=model_9b.checkpoint,
            root=plan.parameters, defaults=model_9b.recipe.parameters,
            world_size=plan.world_size, gpus=plan.gpus,
        )
        repro = plan.parameters.reproduction_args(ctx)
        repro_args = parse_args(["export", str(dir_9b), *repro], recipes=recipes())
        repro_params = preparation.resolve_parameters(model_9b, repro_args, configuration)
        assert repro_params.speculation is None

    # 1b. Unregistered local 4B and 2B BF16 replacements stay non-speculative by default and reject speculation flags.
    dir_4b = _write_local_checkpoint(tmp_path / "local-4b-lifecycle", _qwen35_4b_raw(), 9_319_737_856)
    model_4b = resolve(str(dir_4b))
    assert model_4b.checkpoint.draft_bytes == 0
    assert model_4b.checkpoint.device_bytes == 9_319_737_856 - VISION_TOWER_BYTES_4B
    assert model_4b.checkpoint.ranks[1].state_row_bytes == 53_613_824
    assert model_4b.checkpoint.ranks[1].page_bytes == 2_097_152

    dir_2b = _write_local_checkpoint(tmp_path / "local-2b-lifecycle", _qwen35_2b_raw(), 4_548_144_832)
    model_2b = resolve(str(dir_2b))
    assert model_2b.checkpoint.draft_bytes == 0
    for local_dir, local_model in ((dir_4b, model_4b), (dir_2b, model_2b)):
        for extra in ([], ["--no-mtp"], ["--mixed-prefill"], ["--online-mxfp8"]):
            args = parse_args(["export", str(local_dir), *extra], recipes=recipes())
            params = preparation.resolve_parameters(local_model, args, configuration)
            plan = preparation.derive(configuration, local_model, host, gpus="0", parameters=params)
            assert plan.speculation is None
            if not extra:
                ctx = ParameterContext(
                    recipe=local_model.recipe, checkpoint=local_model.checkpoint,
                    root=plan.parameters, defaults=local_model.recipe.parameters,
                    world_size=plan.world_size, gpus=plan.gpus,
                )
                repro = plan.parameters.reproduction_args(ctx)
                assert "--no-mtp" not in repro
                repro_args = parse_args(["export", str(local_dir), *repro], recipes=recipes())
                assert preparation.resolve_parameters(local_model, repro_args, configuration).speculation is None
        for bad_flags in (
            ["--mtp-draft-tokens", "7"],
            ["--speculative-token-capacity", "64"],
            ["--include-no-mtp"],
            ["--draft-head-quantization", "mxfp8"],
        ):
            args = parse_args(["export", str(local_dir), *bad_flags], recipes=recipes())
            with pytest.raises(UsageError, match="compatible checkpoint"):
                preparation.resolve_parameters(local_model, args, configuration)
        with pytest.raises(UsageError, match="compatible checkpoint"):
            planning.plan(
                local_model.recipe, local_model.checkpoint, (_gpu(72),), selected=(0,),
                parameters=local_model.recipe.parameters, reserve_bytes=0,
            )

    # 2. Unregistered local 27B BF16 replacement: no scaled draft inflation or spurious NVFP4 expansion.
    dir_27b = _write_local_checkpoint(tmp_path / "local-27b-bf16", _qwen38_27b_raw(), 55_000_000_000)
    model_27b = resolve(str(dir_27b))
    assert model_27b.checkpoint.draft_bytes == 3_953_666_560
    assert model_27b.checkpoint.expansion_bytes == 0
    assert model_27b.checkpoint.device_bytes == (55_000_000_000 - VISION_TOWER_BYTES) + 3_953_666_560
    assert model_27b.checkpoint.ranks[1].state_row_bytes == 193_865_984
    assert model_27b.checkpoint.plain_ranks[1].state_row_bytes == 158_148_864

    # 3. Unregistered local text-only 9B replacement: auto-disables vision and fails closed on --image-concurrency.
    dir_9b_text = _write_local_checkpoint(tmp_path / "local-9b-text", _qwen35_9b_raw(vision=False), 17_907_614_208)
    model_9b_text = resolve(str(dir_9b_text))
    assert model_9b_text.checkpoint.ranks[1].vision_bytes == 0
    assert model_9b_text.checkpoint.draft_bytes == _DRAFT_BYTES_9B
    assert model_9b_text.checkpoint.device_bytes == 17_907_614_208 + _DRAFT_BYTES_9B
    args = parse_args(["export", str(dir_9b_text)], recipes=recipes())
    params = preparation.resolve_parameters(model_9b_text, args, configuration)
    plan = preparation.derive(configuration, model_9b_text, host, gpus="0", parameters=params)
    assert plan.image_concurrency == 0
    assert plan.parameters.vision.language_model_only is True
    bad_img = parse_args(["export", str(dir_9b_text), "--image-concurrency", "1"], recipes=recipes())
    with pytest.raises(UsageError, match="vision tower is not supported"):
        preparation.resolve_parameters(model_9b_text, bad_img, configuration)

    # 4. Unsupported text geometry in replacement fails closed at resolve().
    bad_raw = _qwen35_9b_raw()
    bad_raw["text_config"]["head_dim"] = 128
    bad_dir = _write_local_checkpoint(tmp_path / "bad-head-dim", bad_raw, 10_000_000_000)
    with pytest.raises(UsageError, match="head_dim"):
        resolve(str(bad_dir))


def test_qwen35_dense_adapter_forwards_recipe_sampling_defaults(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.qwen38_dense.bootstrap.prepare",
        lambda snapshot, config, **kwargs: captured.append(config) or "prepared",
    )
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda *args, **kwargs: str(tmp_path / "mmflash-draft"),
    )
    for alias, expected_recipe, expect_mtp in (
        ("qwen3.5-2b", QWEN35_DENSE_RECIPE, False),
        ("qwen3.5-4b", QWEN35_DENSE_RECIPE, False),
        ("qwen3.5-9b", QWEN35_9B_RECIPE, True),
    ):
        model = resolve(alias)
        plan = planning.plan(
            model.recipe, model.checkpoint, (_gpu(72),), selected=(0,),
            parameters=replace(model.recipe.parameters, max_concurrency=4), reserve_bytes=0,
        )
        assert model.recipe.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None) == "prepared"
        config = captured.pop()
        assert config.sampling_defaults == expected_recipe.sampling_defaults
        assert config.sampling_defaults.presence_penalty == 1.5
        assert config.mtp is expect_mtp


def test_hub_repository_and_revision_routing(monkeypatch, tmp_path):
    pinned_2b = resolve("qwen3.5-2b").checkpoint.revision
    pinned_4b = resolve("qwen3.5-4b").checkpoint.revision
    pinned_9b = resolve("qwen3.5-9b").checkpoint.revision

    for spec, expected_alias, expected_recipe in (
        ("Qwen/Qwen3.5-2B", "qwen3.5-2b", QWEN35_DENSE_RECIPE),
        (f"Qwen/Qwen3.5-2B@{pinned_2b}", "qwen3.5-2b", QWEN35_DENSE_RECIPE),
        ("Qwen/Qwen3.5-4B", "qwen3.5-4b", QWEN35_DENSE_RECIPE),
        (f"Qwen/Qwen3.5-4B@{pinned_4b}", "qwen3.5-4b", QWEN35_DENSE_RECIPE),
        ("Qwen/Qwen3.5-9B", "qwen3.5-9b", QWEN35_9B_RECIPE),
        (f"Qwen/Qwen3.5-9B@{pinned_9b}", "qwen3.5-9b", QWEN35_9B_RECIPE),
    ):
        resolved = resolve(spec)
        assert resolved.recipe is expected_recipe
        assert resolved.checkpoint.alias == expected_alias

    # Any unpinned @<revision> falls through to qwen38_dense via _supporting + _inspect_replacement.
    unpinned = "0123456789abcdef0123456789abcdef01234567"
    snapshot = _write_local_checkpoint(tmp_path / unpinned, _qwen35_9b_raw(), 19_306_216_416)
    monkeypatch.setattr("ignition.registry._hub_overlay_metadata", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "ignition.registry._hub_metadata",
        lambda repository, revision, hub_cache, all_recipes: (
            snapshot / "config.json",
            snapshot / "model.safetensors.index.json",
        ),
    )
    resolved_unpinned = resolve(f"Qwen/Qwen3.5-9B@{unpinned}")
    assert resolved_unpinned.recipe is QWEN38_DENSE_RECIPE
    assert resolved_unpinned.checkpoint.revision == unpinned
    assert resolved_unpinned.checkpoint.draft_bytes == _DRAFT_BYTES_9B
    assert resolved_unpinned.checkpoint.device_bytes == (19_306_216_416 - VISION_TOWER_BYTES_9B) + _DRAFT_BYTES_9B
    assert resolved_unpinned.checkpoint.plain_ranks[1].state_row_bytes == 53_616_896
    assert resolved_unpinned.checkpoint.ranks[1].state_row_bytes == 60_825_856

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    unpinned_spec = f"Qwen/Qwen3.5-9B@{unpinned}"
    unpinned_args = parse_args(["export", unpinned_spec, "--speculative-method", "dflash"], recipes=recipes())
    unpinned_params = preparation.resolve_parameters(resolved_unpinned, unpinned_args, configuration)
    assert unpinned_params.speculation is not None
    assert unpinned_params.speculation.method == "dflash"
    assert unpinned_params.speculation.draft_tokens == 15
    unpinned_ctx = ParameterContext(
        recipe=resolved_unpinned.recipe, checkpoint=resolved_unpinned.checkpoint,
        root=unpinned_params, defaults=resolved_unpinned.recipe.parameters,
        world_size=1, gpus=(_gpu(72),),
    )
    unpinned_repro = unpinned_params.reproduction_args(unpinned_ctx)
    unpinned_repro_args = parse_args(["export", unpinned_spec, *unpinned_repro], recipes=recipes())
    unpinned_repro_params = preparation.resolve_parameters(resolved_unpinned, unpinned_repro_args, configuration)
    assert unpinned_repro_params.speculation is not None
    assert unpinned_repro_params.speculation.method == "dflash"
    assert unpinned_repro_params.speculation.draft_tokens == 15


def test_qwen35_dense_bench_requires_prefill_and_builds_prefill_config(tmp_path):
    from ignition.cli.bench import Settings
    from ignition.parameters import explicit_flags_from_args
    from ignition.preparation.selection import BenchmarkSelection

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    model_9b = resolve("qwen3.5-9b")

    # Speculative qwen3.5-9b supports both decode and --prefill benchmark validation.
    decode_args = parse_args(["bench", "qwen3.5-9b"], recipes=recipes())
    decode_settings = Settings.from_args(decode_args)
    decode_params = preparation.resolve_parameters(model_9b, decode_args, configuration)
    decode_ctx = ParameterContext(
        recipe=model_9b.recipe,
        checkpoint=model_9b.checkpoint,
        root=decode_params,
        defaults=model_9b.recipe.parameters,
        explicit_flags=explicit_flags_from_args(decode_args),
        command="bench",
    )
    decode_params.validate_for_benchmark(decode_settings, decode_ctx)

    # With zero draft tokens and without --prefill, validate_for_benchmark fails closed.
    zero_params = replace(
        decode_params,
        speculation=replace(decode_params.speculation, draft_tokens=0, mtp_only=False, graph_budget=None),
    )
    zero_ctx = ParameterContext(
        recipe=model_9b.recipe,
        checkpoint=model_9b.checkpoint,
        root=zero_params,
        defaults=model_9b.recipe.parameters,
        explicit_flags=frozenset(),
        command="bench",
    )
    with pytest.raises(UsageError, match="requires speculative decoding; pass --prefill"):
        zero_params.validate_for_benchmark(decode_settings, zero_ctx)

    # Non-speculative qwen3.5-4b requires --prefill and builds a valid prefill PreparationConfig.
    model_4b = resolve("qwen3.5-4b")
    decode_4b_args = parse_args(["bench", "qwen3.5-4b"], recipes=recipes())
    decode_4b_settings = Settings.from_args(decode_4b_args)
    decode_4b_params = preparation.resolve_parameters(model_4b, decode_4b_args, configuration)
    decode_4b_ctx = ParameterContext(
        recipe=model_4b.recipe,
        checkpoint=model_4b.checkpoint,
        root=decode_4b_params,
        defaults=model_4b.recipe.parameters,
        explicit_flags=explicit_flags_from_args(decode_4b_args),
        command="bench",
    )
    with pytest.raises(UsageError, match="requires speculative decoding; pass --prefill"):
        decode_4b_params.validate_for_benchmark(decode_4b_settings, decode_4b_ctx)

    prefill_args = parse_args(["bench", "qwen3.5-4b", "--prefill"], recipes=recipes())
    prefill_settings = Settings.from_args(prefill_args)
    prefill_params = preparation.resolve_parameters(model_4b, prefill_args, configuration)
    prefill_ctx = ParameterContext(
        recipe=model_4b.recipe,
        checkpoint=model_4b.checkpoint,
        root=prefill_params,
        defaults=model_4b.recipe.parameters,
        explicit_flags=explicit_flags_from_args(prefill_args),
        command="bench",
    )
    prefill_params.validate_for_benchmark(prefill_settings, prefill_ctx)
    lm_only_params = replace(
        prefill_params,
        max_concurrency=max(prefill_settings.batches),
        vision=replace(prefill_params.vision, language_model_only=True, image_concurrency=None),
    )
    selection = BenchmarkSelection(
        batches=prefill_settings.batches,
        contexts=prefill_settings.contexts,
        width=prefill_settings.width,
        prefill_chunk=lm_only_params.prefill_chunk,
    )
    config = bootstrap.PreparationConfig(
        parameters=lm_only_params,
        benchmark_selection=selection,
        sampling_defaults=model_4b.recipe.sampling_defaults,
    )
    assert config.benchmark_selection.prefill_chunk == 4096
    assert config.mtp is False

    # Non-speculative unregistered local 2B replacement through qwen38_dense requires --prefill.
    dir_2b = _write_local_checkpoint(tmp_path / "bench-local-2b", _qwen35_2b_raw(), 4_548_144_832)
    repl = resolve(str(dir_2b))
    repl_args = parse_args(["bench", str(dir_2b)], recipes=recipes())
    repl_settings = Settings.from_args(repl_args)
    repl_params = preparation.resolve_parameters(repl, repl_args, configuration)
    repl_ctx = ParameterContext(
        recipe=repl.recipe,
        checkpoint=repl.checkpoint,
        root=repl_params,
        defaults=repl.recipe.parameters,
        explicit_flags=explicit_flags_from_args(repl_args),
        command="bench",
    )
    with pytest.raises(UsageError, match="requires speculative decoding; pass --prefill"):
        repl_params.validate_for_benchmark(repl_settings, repl_ctx)

    repl_prefill_args = parse_args(["bench", str(dir_2b), "--prefill"], recipes=recipes())
    repl_prefill_settings = Settings.from_args(repl_prefill_args)
    repl_prefill_params = preparation.resolve_parameters(repl, repl_prefill_args, configuration)
    repl_prefill_ctx = ParameterContext(
        recipe=repl.recipe,
        checkpoint=repl.checkpoint,
        root=repl_prefill_params,
        defaults=repl.recipe.parameters,
        explicit_flags=explicit_flags_from_args(repl_prefill_args),
        command="bench",
    )
    repl_prefill_params.validate_for_benchmark(repl_prefill_settings, repl_prefill_ctx)


def test_qwen35_2b_geometry_vision_scratch_replacement_and_prefill_bench(tmp_path):
    from ignition.cli.bench import Settings
    from ignition.parameters import explicit_flags_from_args

    cfg_2b = ModelConfig.from_dict(_qwen35_2b_raw(), vision=True)
    assert cfg_2b.tie_word_embeddings is True
    assert (cfg_2b.hidden, cfg_2b.gdn_key_heads, cfg_2b.gdn_value_heads, cfg_2b.gdn_conv_dim, cfg_2b.gdn_value_dim) == (
        2048, 16, 16, 6144, 2048,
    )
    scratch_2b = VisionScratch.allocate(
        256, torch.device("cpu"), 2048, hidden_size=1024, num_heads=16, intermediate_size=4096,
    )
    assert scratch_2b.hidden.shape == (256, 1024)
    assert scratch_2b.query.shape == (256, 16, 64)
    assert scratch_2b.merger_intermediate.shape == (64, 4096)
    assert scratch_2b.output.shape == (64, 2048)

    dir_2b = _write_local_checkpoint(tmp_path / "local-2b", _qwen35_2b_raw(), 4_548_144_832)
    repl = resolve(str(dir_2b))
    assert repl.recipe is QWEN38_DENSE_RECIPE
    assert repl.checkpoint.draft_bytes == 0
    assert repl.checkpoint.expansion_bytes == 0
    assert repl.checkpoint.device_bytes == 4_548_144_832 - VISION_TOWER_BYTES_2B
    assert repl.checkpoint.ranks[1].state_row_bytes == 20_328_704
    assert repl.checkpoint.ranks[1].image_state_row_bytes == 20_328_960
    assert repl.checkpoint.ranks[1].page_bytes == 786_432
    assert repl.checkpoint.ranks[1].vision_bytes == VISION_TOWER_BYTES_2B + VISION_INPUT_BYTES
    assert repl.checkpoint.ranks[1].vision_slot_bytes == VISION_SLOT_BYTES_2B

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    model_2b = resolve("qwen3.5-2b")
    for argv, should_fail in ((["bench", "qwen3.5-2b"], True), (["bench", "qwen3.5-2b", "--prefill"], False)):
        args = parse_args(argv, recipes=recipes())
        settings = Settings.from_args(args)
        params = preparation.resolve_parameters(model_2b, args, configuration)
        ctx = ParameterContext(
            recipe=model_2b.recipe,
            checkpoint=model_2b.checkpoint,
            root=params,
            defaults=model_2b.recipe.parameters,
            explicit_flags=explicit_flags_from_args(args),
            command="bench",
        )
        if should_fail:
            with pytest.raises(UsageError, match="requires speculative decoding; pass --prefill"):
                params.validate_for_benchmark(settings, ctx)
        else:
            params.validate_for_benchmark(settings, ctx)

