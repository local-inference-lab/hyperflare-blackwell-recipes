# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Gemma 4 recipe, configuration, pool layout, and numerical kernels."""

import json
from dataclasses import replace
from pathlib import Path
import pickle
import struct

import pytest
import torch

from ignition import planning
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.gemma4.attention import (
    _mixed_staged_pages,
    apply_rotary_pos_emb,
    attention_descales,
    rms_norm,
    rms_norm_no_scale,
)
from hyperflare_recipes.recipes.gemma4.bootstrap import chat_template_asset
from hyperflare_recipes.recipes.gemma4.config import PAGE_TOKENS, ModelConfig
from hyperflare_recipes.recipes.gemma4.contract import FRONTEND, prepare as prepare_contract
from hyperflare_recipes.recipes.gemma4.decoder import softcap_logits
from hyperflare_recipes.recipes.gemma4.moe import dequantize_nvfp4_tensor, geglu_moe_reference
from hyperflare_recipes.recipes.gemma4.pool import ContinuationPool, continuation_layout, page_bytes
from hyperflare_recipes.recipes.gemma4.recipe import RECIPE
from hyperflare_recipes.recipes.gemma4.weights import BF16ExpertsWeight, NVFP4ExpertsWeight


def _rope_params():
    return {
        "full_attention": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 1_000_000.0,
            "rope_type": "proportional",
        },
        "sliding_attention": {
            "rope_theta": 10_000.0,
            "rope_type": "default",
        },
    }


def _vision_raw(*, clipped):
    return {
        "model_type": "gemma4_vision",
        "hidden_size": 768 if clipped else 1152,
        "num_attention_heads": 12 if clipped else 16,
        "num_key_value_heads": 12 if clipped else 16,
        "head_dim": 64 if clipped else 72,
        "intermediate_size": 3072 if clipped else 4304,
        "num_hidden_layers": 16 if clipped else 27,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "position_embedding_size": 10240,
        "rope_parameters": {"rope_type": "default", "rope_theta": 100.0},
        "attention_bias": False,
        "hidden_activation": "gelu_pytorch_tanh",
        "standardize": not clipped,
        "use_clipped_linears": clipped,
    }


def _e2b_raw():
    layer_types = ["full_attention" if (i + 1) % 5 == 0 else "sliding_attention" for i in range(35)]
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "attention_k_eq_v": False,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 1536,
            "intermediate_size": 6144,
            "vocab_size": 262144,
            "num_hidden_layers": 35,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": None,
            "num_kv_shared_layers": 20,
            "use_double_wide_mlp": True,
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144,
            "enable_moe_block": False,
            "sliding_window": 512,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "layer_types": layer_types,
            "rope_parameters": _rope_params(),
        },
    }


def _e4b_raw():
    layer_types = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(42)]
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "attention_k_eq_v": False,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "vocab_size": 262144,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": None,
            "num_kv_shared_layers": 18,
            "use_double_wide_mlp": False,
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144,
            "enable_moe_block": False,
            "sliding_window": 512,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "layer_types": layer_types,
            "rope_parameters": _rope_params(),
        },
    }


def _gemma4_12b_raw():
    layer_types = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(48)]
    return {
        "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "attention_k_eq_v": True,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 3840,
            "intermediate_size": 15360,
            "vocab_size": 262144,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 1,
            "num_kv_shared_layers": 0,
            "use_double_wide_mlp": False,
            "hidden_size_per_layer_input": 0,
            "enable_moe_block": False,
            "sliding_window": 1024,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "layer_types": layer_types,
            "rope_parameters": _rope_params(),
        },
    }


def _moe_26b_raw(*, nvfp4=False):
    layer_types = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(30)]
    text = {
        "model_type": "gemma4_text",
        "hidden_activation": "gelu_pytorch_tanh",
        "attention_bias": False,
        "head_dim": 256,
        "global_head_dim": 512,
        "hidden_size": 2816,
        "intermediate_size": 2112,
        "moe_intermediate_size": 704,
        "num_experts": 128,
        "top_k_experts": 8,
        "vocab_size": 262144,
        "num_hidden_layers": 30,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "num_global_key_value_heads": 2,
        "sliding_window": 1024,
        "max_position_embeddings": 262144,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "layer_types": layer_types,
        "rope_parameters": _rope_params(),
        "attention_k_eq_v": True,
        "enable_moe_block": True,
        "num_kv_shared_layers": 0,
        "hidden_size_per_layer_input": 0,
    }
    raw = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": text,
    }
    if nvfp4:
        raw["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "config_groups": {
                "group_0": {
                    "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                }
            },
            "ignore": [
                "lm_head",
                "*embed_vision*",
                "*mlp*",
                "*router*",
                "*self_attn*",
                "*vision_tower*",
            ],
        }
    return raw


def _dense_31b_raw(*, nvfp4=False):
    layer_types = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(60)]
    raw = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "attention_k_eq_v": True,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 5376,
            "intermediate_size": 21504,
            "vocab_size": 262144,
            "num_hidden_layers": 60,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "num_global_key_value_heads": 4,
            "num_kv_shared_layers": 0,
            "use_double_wide_mlp": False,
            "hidden_size_per_layer_input": 0,
            "enable_moe_block": False,
            "sliding_window": 1024,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "layer_types": layer_types,
            "rope_parameters": _rope_params(),
        },
    }
    if nvfp4:
        raw["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "config_groups": {
                "group_0": {
                    "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                }
            },
            "ignore": ["lm_head", "*embed_vision*", "*self_attn*", "*vision_tower*"],
        }
    return raw


@pytest.mark.parametrize(
    "alias,raw_factory",
    [
        ("gemma-4-e2b", _e2b_raw),
        ("gemma-4-e4b", _e4b_raw),
        ("gemma-4-12b", _gemma4_12b_raw),
        ("gemma-4-26b-a4b", lambda: _moe_26b_raw(nvfp4=False)),
        ("gemma-4-31b", lambda: _dense_31b_raw(nvfp4=False)),
        ("gemma-4-26b-a4b-nvfp4", lambda: _moe_26b_raw(nvfp4=True)),
        ("gemma-4-31b-nvfp4", lambda: _dense_31b_raw(nvfp4=True)),
    ],
)
def test_declared_checkpoints_match_pool_and_page_layouts(alias, raw_factory):
    resolved = resolve(alias)
    assert resolved.recipe is RECIPE
    config = ModelConfig.from_dict(raw_factory())
    assert config.architecture == resolved.checkpoint.architecture
    costs = RECIPE.costs(1, None, resolved.checkpoint)
    layout = continuation_layout(config)
    assert costs.state_row_bytes == layout.row_bytes
    assert costs.page_bytes == page_bytes(config)

    pool = ContinuationPool.for_model(config, 2, 3, "meta")
    assert pool.layout.row_bytes == costs.state_row_bytes
    assert sum(page[0].nbytes for page in pool.pages.values()) == costs.page_bytes

    for layer in range(config.num_layers):
        views = pool.attention(layer, config)
        donor = config.kv_source_layer(layer)
        assert all(view.dtype == torch.float8_e4m3fn for view in views)
        if config.is_sliding(layer):
            assert len(views) == 2
            assert views[0].shape == (2, config.sliding_window, config.layer_kv_heads(donor), 256)
            assert views[1].shape == (2, config.sliding_window, config.layer_kv_heads(donor), 256)
        else:
            assert len(views) == 3
            assert views[0].shape == (3, PAGE_TOKENS, config.layer_kv_heads(donor), 512)
            assert views[1].shape == (3, PAGE_TOKENS, config.layer_kv_heads(donor), 256)
            assert views[2].shape == (3, PAGE_TOKENS, config.layer_kv_heads(donor), 256)
        if config.is_kv_shared(layer):
            donor_views = pool.attention(donor, config)
            assert all(v.data_ptr() == dv.data_ptr() for v, dv in zip(views, donor_views, strict=True))


def test_e2b_kv_sharing_and_double_wide_mlp_geometry():
    config = ModelConfig.from_dict(_e2b_raw())
    assert config.first_kv_shared_layer == 15
    assert config.ple_dim == 256 and config.ple_vocabulary == 262144
    for layer in range(15):
        assert not config.is_kv_shared(layer)
        assert config.kv_source_layer(layer) == layer
        assert config.layer_intermediate_size(layer) == 6144
        assert config.layer_has_v_proj(layer)
    for layer in range(15, 35):
        assert config.is_kv_shared(layer)
        assert config.layer_intermediate_size(layer) == 12288
        assert not config.layer_has_v_proj(layer)
        if config.is_sliding(layer):
            assert config.kv_source_layer(layer) == 13
        else:
            assert config.kv_source_layer(layer) == 14


def test_moe_k_eq_v_and_quantization_expansion():
    moe_nvfp4 = ModelConfig.from_dict(_moe_26b_raw(nvfp4=True))
    assert moe_nvfp4.text_prefix == "model.language_model"
    assert moe_nvfp4.enable_moe and moe_nvfp4.attention_k_eq_v
    assert moe_nvfp4.layer_kv_heads(0) == 8 and moe_nvfp4.layer_has_v_proj(0)
    assert moe_nvfp4.layer_kv_heads(5) == 2 and not moe_nvfp4.layer_has_v_proj(5)
    assert len(moe_nvfp4.quantization) == 30 * 128 * 3
    assert "model.language_model.layers.0.experts.0.gate_proj" in moe_nvfp4.quantization

    dense_nvfp4 = ModelConfig.from_dict(_dense_31b_raw(nvfp4=True))
    assert len(dense_nvfp4.quantization) == 60 * 3
    assert "model.language_model.layers.0.mlp.gate_proj" in dense_nvfp4.quantization
    assert "model.language_model.layers.0.self_attn.q_proj" not in dense_nvfp4.quantization


def test_config_rejects_invalid_geometry():
    bad = _e2b_raw()
    bad["architectures"] = ["LlamaForCausalLM"]
    with pytest.raises(ValueError, match="Gemma 4 preparation requires"):
        ModelConfig.from_dict(bad)

    bad = _e2b_raw()
    bad["text_config"]["head_dim"] = 128
    with pytest.raises(ValueError, match="head_dim"):
        ModelConfig.from_dict(bad)

    bad = _e2b_raw()
    bad["text_config"]["layer_types"][-1] = "sliding_attention"
    with pytest.raises(ValueError, match="end with full_attention"):
        ModelConfig.from_dict(bad)

    bad = _e2b_raw()
    bad["text_config"]["num_kv_shared_layers"] = 31
    with pytest.raises(ValueError, match="no non-shared donor layer"):
        ModelConfig.from_dict(bad)

    bad = _e2b_raw()
    bad["baseten_modeling_overrides"] = {"readout": "slot_lm", "n_slots": 256}
    with pytest.raises(ValueError, match="baseten_modeling_overrides"):
        ModelConfig.from_dict(bad)


def test_proportional_and_default_rope_and_norms():
    config = ModelConfig.from_dict(_moe_26b_raw())
    sliding_inv = config.rotary_inverse("sliding_attention", "cpu")
    full_inv = config.rotary_inverse("full_attention", "cpu")
    assert sliding_inv.shape == (128,)
    assert full_inv.shape == (256,)
    assert torch.all(full_inv[:64] > 0)
    assert torch.all(full_inv[64:] == 0)

    pos = torch.tensor([[3.0], [7.0]])
    f_freq = pos * full_inv[None, :]
    f_emb = torch.cat((f_freq, f_freq), dim=-1)
    cos, sin = f_emb.cos(), f_emb.sin()
    x = torch.randn(2, 4, 512)
    rotated = apply_rotary_pos_emb(x, cos, sin)
    assert torch.allclose(rotated[:, :, 64:256], x[:, :, 64:256], atol=1e-6)
    assert torch.allclose(rotated[:, :, 320:512], x[:, :, 320:512], atol=1e-6)
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-4)

    weight = torch.full((16,), 2.0, dtype=torch.bfloat16)
    sample = torch.randn(3, 16, dtype=torch.bfloat16)
    normed = rms_norm(sample, weight, 1e-6)
    unscaled = rms_norm_no_scale(sample, 1e-6)
    assert normed.dtype == torch.bfloat16 and unscaled.dtype == torch.bfloat16
    assert torch.allclose(normed.float(), unscaled.float() * 2.0, atol=2e-2)

    unit, s_descale, f_descale = attention_descales(config, "cpu")
    assert unit.item() == 1.0
    assert s_descale.item() == 16.0
    assert abs(f_descale.item() - (512**0.5)) < 1e-5


def test_softcap_logits_and_moe_reference():
    logits = torch.tensor([[-100.0, 0.0, 15.0, 100.0]], dtype=torch.bfloat16)
    softcap_logits(logits, 30.0)
    expected = (torch.tanh(torch.tensor([[-100.0, 0.0, 15.0, 100.0]]) / 30.0) * 30.0).bfloat16()
    assert torch.equal(logits, expected)

    torch.manual_seed(0)
    tokens, hidden, inter, num_experts, top_k = 4, 32, 16, 6, 2
    residual = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    pre_norm_2 = torch.ones(hidden, dtype=torch.bfloat16)
    post_norm_2 = torch.ones(hidden, dtype=torch.bfloat16)
    router_scale = torch.ones(hidden, dtype=torch.bfloat16)
    per_expert_scale = torch.linspace(0.5, 1.5, num_experts, dtype=torch.bfloat16)
    router_proj = torch.randn(num_experts, hidden, dtype=torch.bfloat16)
    gate_up = torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16) * 0.1
    down = torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.1
    bf16_experts = BF16ExpertsWeight(gate_up_proj=gate_up, down_proj=down)

    out = geglu_moe_reference(
        residual,
        pre_norm_weight=pre_norm_2,
        post_norm_weight=post_norm_2,
        router_scale=router_scale,
        per_expert_scale=per_expert_scale,
        router_proj_weight=router_proj,
        experts=bf16_experts,
        top_k=top_k,
        eps=1e-6,
    )
    assert out.shape == (tokens, hidden) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    packed = torch.tensor([[[0x32] * (hidden // 2)] * (2 * inter)] * num_experts, dtype=torch.uint8)
    scale = torch.ones((num_experts, 2 * inter, hidden // 16), dtype=torch.float8_e4m3fn)
    scale_2 = torch.full((num_experts, 1, 1), 0.5, dtype=torch.float32)
    deq = dequantize_nvfp4_tensor(packed, scale, scale_2)
    assert deq.shape == (num_experts, 2 * inter, hidden)
    assert torch.allclose(deq[:, :, 0::2], torch.full_like(deq[:, :, 0::2], 0.5))
    assert torch.allclose(deq[:, :, 1::2], torch.full_like(deq[:, :, 1::2], 0.75))

    nvfp4_experts = NVFP4ExpertsWeight(
        gate_up_weight=packed,
        gate_up_scale=scale,
        gate_up_scale_2=torch.full((num_experts, 2), 0.5, dtype=torch.float32),
        down_weight=torch.tensor([[[0x21] * (inter // 2)] * hidden] * num_experts, dtype=torch.uint8),
        down_scale=torch.ones((num_experts, hidden, inter // 16), dtype=torch.float8_e4m3fn),
        down_scale_2=torch.full((num_experts,), 0.25, dtype=torch.float32),
    )
    out_nvfp4 = geglu_moe_reference(
        residual,
        pre_norm_weight=pre_norm_2,
        post_norm_weight=post_norm_2,
        router_scale=router_scale,
        per_expert_scale=per_expert_scale,
        router_proj_weight=router_proj,
        experts=nvfp4_experts,
        top_k=top_k,
        eps=1e-6,
    )
    assert out_nvfp4.shape == (tokens, hidden) and torch.isfinite(out_nvfp4).all()


def test_single_file_safetensors_checkpoint_resolution_and_inspection(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_e2b_raw()))
    header = json.dumps({
        "model.language_model.norm.weight": {
            "dtype": "BF16",
            "shape": [1536],
            "data_offsets": [0, 3072],
        }
    }).encode("utf-8")
    payload = b"\x00" * 3072
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + payload)

    resolved = resolve(str(tmp_path))
    assert resolved.recipe is RECIPE
    assert resolved.cached(tmp_path)
    resolved.verify(tmp_path)
    assert resolved.checkpoint.stored_bytes == 8 + len(header) + len(payload)

    manifest = inspect_indexed_checkpoint(tmp_path)
    assert manifest.index_path is None
    assert len(manifest.shards) == 1
    assert "model.language_model.norm.weight" in manifest.tensors


def test_gemma4_recipe_adapter_configures_bootstrap(monkeypatch, tmp_path):
    seen = {}

    def fake_prepare(snapshot, config, *, progress, core_storage):
        seen.update(snapshot=snapshot, config=config, core_storage=core_storage)
        return "prepared"

    monkeypatch.setattr("hyperflare_recipes.recipes.gemma4.bootstrap.prepare", fake_prepare)
    model = resolve("gemma-4-26b-a4b-nvfp4")
    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    params = replace(model.recipe.parameters, max_concurrency=4, speculation=None)
    plan = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params, reserve_bytes=0)
    assert model.recipe.prepare(
        tmp_path,
        plan,
        compile_forwards=True,
        kernel_cache=tmp_path / "cache",
        progress=None,
        core_storage="storage",
    ) == "prepared"
    assert seen["config"].max_active == 4
    assert seen["config"].context == 262144
    assert seen["config"].prefill_chunk_size == 4096
    assert seen["config"].compile_decoder is True
    assert seen["core_storage"] == "storage"


def test_frontend_contract_and_cache_regions():
    assert FRONTEND["assistant_marker"] == "<|turn>model\n"
    assert FRONTEND["tools"]["kind"] == p.GEMMA_CALL
    assert FRONTEND["reasoning"]["kind"] == p.CHANNEL_THOUGHT
    assert FRONTEND["reasoning"]["open"] == "<|channel>thought"
    assert FRONTEND["reasoning"]["close"] == "<channel|>"
    assert FRONTEND["reasoning"]["terminal_markers"] == ["<|tool_call>"]
    assert "<turn|>" in FRONTEND["message_end_markers"]

    raw = _moe_26b_raw()
    raw["text_config"]["hidden_size"] = 32
    raw["text_config"]["intermediate_size"] = 16
    raw["text_config"]["num_hidden_layers"] = 5
    raw["text_config"]["layer_types"] = ["sliding_attention"] * 4 + ["full_attention"]
    config = ModelConfig.from_dict(raw)

    pool = ContinuationPool.for_model(config, 2, 8, "cpu")
    buffers = {}
    contract = prepare_contract({}, buffers, pool, vocabulary=config.vocabulary)
    assert contract["vocabulary"] == config.vocabulary
    assert contract["cache"]["page_tokens"] == PAGE_TOKENS
    assert len(contract["cache"]["regions"]) == 1 + len(pool.pages)


@pytest.mark.parametrize(
    "alias,raw_fn,filename",
    [
        ("gemma-4-e2b", _e2b_raw, "chat_template.google-e2b-e4b.jinja"),
        ("gemma-4-e4b", _e4b_raw, "chat_template.google-e2b-e4b.jinja"),
        ("gemma-4-e4b-nvfp4", _e4b_raw, "chat_template.google-e2b-e4b.jinja"),
        ("gemma-4-12b", _gemma4_12b_raw, "chat_template.google.jinja"),
        ("gemma-4-12b-nvfp4", _gemma4_12b_raw, "chat_template.google.jinja"),
        ("gemma-4-26b-a4b", _moe_26b_raw, "chat_template.google.jinja"),
        ("gemma-4-26b-a4b-nvfp4", _moe_26b_raw, "chat_template.google.jinja"),
        ("gemma-4-31b", _dense_31b_raw, "chat_template.google.jinja"),
        ("gemma-4-31b-nvfp4", _dense_31b_raw, "chat_template.google.jinja"),
    ],
)
def test_model_sizes_select_canonical_chat_templates(alias, raw_fn, filename, monkeypatch):
    import os
    import huggingface_hub

    template_dir = os.environ.get("FLARE_TEST_TEMPLATE_DIR")
    if not template_dir:
        pytest.skip("requires FLARE_TEST_TEMPLATE_DIR (run tests/frontend/prepare_templates.py)")
    directory = Path(template_dir) / "gemma4"
    source = directory / filename.replace(".jinja", ".source.jinja")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *args, **kwargs: str(source))
    assert resolve(alias).recipe is RECIPE
    config = ModelConfig.from_dict(raw_fn())
    asset = chat_template_asset(config.hidden)
    assert asset["text"].encode() == (directory / filename).read_bytes()
    assert asset["text"].count("{%- mark -%}") == 2


@pytest.mark.parametrize(
    "checkpoint",
    [checkpoint for checkpoint in RECIPE.checkpoints if checkpoint.repository.startswith("google/")],
    ids=lambda checkpoint: checkpoint.alias,
)
def test_canonical_chat_templates_match_pinned_google_sources(checkpoint):
    snapshot = (Path.home() / ".cache/huggingface/hub" / ("models--" + checkpoint.repository.replace("/", "--"))
                / "snapshots" / checkpoint.revision)
    if not all((snapshot / name).exists() for name in ("config.json", "chat_template.jinja")):
        pytest.skip("Google checkpoint configuration and chat template are not cached")
    source = (snapshot / "chat_template.jinja").read_bytes()
    config = ModelConfig.load(snapshot)
    annotated = chat_template_asset(config.hidden)["text"].encode()
    assert annotated.replace(b"{%- mark -%}", b"") == source
    assert annotated.count(b"{%- mark -%}") == 2


def test_unknown_model_size_has_no_chat_template():
    with pytest.raises(ValueError, match="unsupported Gemma 4 chat template hidden size"):
        chat_template_asset(4096)


@pytest.mark.parametrize(
    "alias,raw_fn",
    [
        ("gemma-4-e2b", _e2b_raw),
        ("gemma-4-e4b", _e4b_raw),
        ("gemma-4-e4b-nvfp4", _e4b_raw),
        ("gemma-4-12b", _gemma4_12b_raw),
        ("gemma-4-12b-nvfp4", _gemma4_12b_raw),
        ("gemma-4-26b-a4b", _moe_26b_raw),
        ("gemma-4-26b-a4b-nvfp4", _moe_26b_raw),
        ("gemma-4-31b", _dense_31b_raw),
        ("gemma-4-31b-nvfp4", _dense_31b_raw),
    ],
)
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_gemma4_tp_sharding_and_declared_rank_costs(alias, raw_fn, world_size):
    from hyperflare_recipes.components.parallel import TensorParallelShard

    model = resolve(alias)
    config = ModelConfig.from_dict(raw_fn())
    for rank in range(world_size):
        shard = TensorParallelShard(rank, world_size)
        config.validate_shard(shard)
        pool = ContinuationPool.for_model(config, 2, 2, "meta", shard=shard)
        for spec in (None, model.recipe.speculation):
            costs = model.recipe.costs(world_size, spec, model.checkpoint)
            assert pool.layout.row_bytes == costs.state_row_bytes
            assert sum(page[0].nbytes for page in pool.pages.values()) == costs.page_bytes


def test_gemma4_draft_config_and_donor_kv_sharing():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.gemma4.config import DraftConfig

    target_31b = ModelConfig.from_dict(_dense_31b_raw())
    assert target_31b.sliding_donor_layer == 58
    assert target_31b.full_donor_layer == 59
    draft_raw = {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 5376,
        "use_ordered_embeddings": False,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "attention_k_eq_v": True,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 768,
            "intermediate_size": 3072,
            "vocab_size": 262144,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "num_global_key_value_heads": 4,
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "enable_moe_block": False,
            "sliding_window": 1024,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": _rope_params(),
        },
    }
    draft_31b = DraftConfig.from_dict(draft_raw, target_31b)
    assert draft_31b.kv_source_layer(0) == 58
    assert draft_31b.kv_source_layer(1) == 59
    assert draft_31b.is_kv_shared(0) and draft_31b.is_kv_shared(1)
    from dataclasses import replace

    target_with_draft = replace(target_31b, draft=draft_31b)
    for w in (1, 2, 4):
        shard = TensorParallelShard(0, w)
        target_with_draft.validate_shard(shard)
        pool = ContinuationPool.for_model(target_31b, 2, 2, "meta", shard=shard)
        assert pool.attention(0, draft_31b, shard)[0].data_ptr() == pool.attention(58, target_31b, shard)[0].data_ptr()
        assert pool.attention(1, draft_31b, shard)[0].data_ptr() == pool.attention(59, target_31b, shard)[0].data_ptr()

    target_e4b = ModelConfig.from_dict(_e4b_raw())
    # E4B has 42 layers with 18 KV-shared layers; donor layers are 22 (sliding) and 23 (full).
    assert target_e4b.sliding_donor_layer == 22
    assert target_e4b.full_donor_layer == 23
    draft_e4b_raw = {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 2560,
        "use_ordered_embeddings": True,
        "num_centroids": 2048,
        "centroid_intermediate_top_k": 32,
        "text_config": {
            **draft_raw["text_config"],
            "attention_k_eq_v": False,
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": None,
            "sliding_window": 512,
        },
    }
    draft_e4b = DraftConfig.from_dict(draft_e4b_raw, target_e4b)
    assert draft_e4b.use_ordered_embeddings and draft_e4b.cluster_size == 128
    assert draft_e4b.kv_source_layer(0) == 22
    assert draft_e4b.kv_source_layer(1) == 23

    target_12b = ModelConfig.from_dict(_gemma4_12b_raw())
    draft_12b_raw = {
        **draft_raw,
        "architectures": ["Gemma4UnifiedAssistantForCausalLM"],
        "model_type": "gemma4_unified_assistant",
        "backbone_hidden_size": 3840,
        "text_config": {
            **draft_raw["text_config"],
            "model_type": "gemma4_unified_text",
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 1,
            "sliding_window": 1024,
        },
    }
    draft_12b = DraftConfig.from_dict(draft_12b_raw, target_12b)
    assert draft_12b.architecture == "Gemma4UnifiedAssistantForCausalLM"


def test_gemma4_per_layer_config_normalization_and_validation():
    from hyperflare_recipes.recipes.gemma4.config import DraftConfig

    target_raw = _dense_31b_raw()
    target_text = dict(target_raw["text_config"])
    target_text.pop("global_head_dim")
    target_text.pop("num_global_key_value_heads")
    full_layers = [
        str(idx) for idx, kind in enumerate(target_text["layer_types"]) if kind == "full_attention"
    ]
    target_text["per_layer_config"] = {
        idx: {"head_dim": 512, "num_key_value_heads": 4} for idx in full_layers
    }
    target_cfg = ModelConfig.from_dict({**target_raw, "text_config": target_text})
    assert "global_head_dim" not in target_text
    assert target_cfg.text["global_head_dim"] == 512
    assert target_cfg.text["num_global_key_value_heads"] == 4
    assert target_cfg.layer_head_dim(0) == 256 and target_cfg.layer_head_dim(5) == 512
    assert target_cfg.layer_kv_heads(0) == 16 and target_cfg.layer_kv_heads(5) == 4

    draft_text = {
        "model_type": "gemma4_text",
        "hidden_activation": "gelu_pytorch_tanh",
        "attention_bias": False,
        "attention_k_eq_v": True,
        "head_dim": 256,
        "hidden_size": 1024,
        "intermediate_size": 8192,
        "vocab_size": 262144,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "num_kv_shared_layers": 4,
        "hidden_size_per_layer_input": 0,
        "enable_moe_block": False,
        "sliding_window": 1024,
        "max_position_embeddings": 262144,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": None,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "per_layer_config": {"3": {"head_dim": 512, "num_key_value_heads": 4}},
        "rope_parameters": _rope_params(),
    }
    draft_raw = {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 5376,
        "use_ordered_embeddings": False,
        "text_config": draft_text,
    }
    draft_cfg = DraftConfig.from_dict(draft_raw, target_cfg)
    assert "global_head_dim" not in draft_text
    assert draft_cfg.text["global_head_dim"] == 512
    assert draft_cfg.text["num_global_key_value_heads"] == 4
    assert draft_cfg.layer_head_dim(0) == 256 and draft_cfg.layer_head_dim(3) == 512
    assert draft_cfg.layer_kv_heads(0) == 16 and draft_cfg.layer_kv_heads(3) == 4
    assert draft_cfg.rotary_inverse("full_attention", "cpu").shape == (256,)

    # Conflicting top-level key
    with pytest.raises(ValueError, match="conflicts with per_layer_config"):
        DraftConfig.from_dict(
            {**draft_raw, "text_config": {**draft_text, "global_head_dim": 256}},
            target_cfg,
        )

    # Non-uniform full_attention geometry across target layers
    partial_target_text = dict(target_text)
    partial_target_text["per_layer_config"] = {full_layers[0]: {"head_dim": 512, "num_key_value_heads": 4}}
    with pytest.raises(ValueError, match="uniform geometry"):
        ModelConfig.from_dict({**target_raw, "text_config": partial_target_text})

    # Sliding layer override rejected
    with pytest.raises(ValueError, match="sliding_attention layer 0"):
        DraftConfig.from_dict(
            {**draft_raw, "text_config": {**draft_text, "per_layer_config": {**draft_text["per_layer_config"], "0": {"head_dim": 512}}}},
            target_cfg,
        )

    # Out-of-range index and unsupported per-layer key rejected
    with pytest.raises(ValueError, match="outside"):
        DraftConfig.from_dict(
            {**draft_raw, "text_config": {**draft_text, "per_layer_config": {"4": {"head_dim": 512}}}},
            target_cfg,
        )
    with pytest.raises(ValueError, match="unsupported"):
        DraftConfig.from_dict(
            {**draft_raw, "text_config": {**draft_text, "per_layer_config": {"3": {"head_dim": 512, "num_key_value_heads": 4, "intermediate_size": 4096}}}},
            target_cfg,
        )

    # Distinct global KV heads require attention_k_eq_v=True
    e4b_raw = _e4b_raw()
    e4b_text = dict(e4b_raw["text_config"])
    e4b_text.pop("global_head_dim")
    e4b_text["per_layer_config"] = {
        str(idx): {"head_dim": 512, "num_key_value_heads": 1}
        for idx, kind in enumerate(e4b_text["layer_types"])
        if kind == "full_attention"
    }
    with pytest.raises(ValueError, match="attention_k_eq_v"):
        ModelConfig.from_dict({**e4b_raw, "text_config": e4b_text})


def test_gemma4_unsloth_compressed_tensors_quantization_parsing():
    raw = _e4b_raw()
    raw["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
            "group_0_fp8": {
                "format": "float-quantized",
                "targets": ["re:.*self_attn\\.(q|k|v|o)_proj$"],
                "weights": {"num_bits": 8, "strategy": "channel", "type": "float"},
            },
            "group_0_nvfp4": {
                "format": "nvfp4-pack-quantized",
                "targets": ["re:.*mlp\\.(gate|up|down)_proj$"],
                "weights": {"num_bits": 4, "strategy": "tensor_group", "group_size": 16, "type": "float"},
                "input_activations": {"num_bits": 4, "strategy": "tensor_group", "group_size": 16, "type": "float"},
            },
            "group_2_ple": {
                "format": "pack-quantized",
                "targets": ["re:.*embed_tokens_per_layer$"],
                "weights": {"num_bits": 8, "strategy": "channel", "type": "int"},
            },
        },
        "ignore": ["lm_head", "re:.*per_layer_input_gate$"],
    }
    config = ModelConfig.from_dict(raw)
    assert config.quantization["model.language_model.layers.0.self_attn.q_proj"]["quant_algo"] == "FP8_CHANNEL"
    assert config.quantization["model.language_model.layers.0.mlp.gate_proj"]["quant_algo"] == "COMPRESSED_NVFP4"
    assert config.quantization["model.language_model.embed_tokens_per_layer"]["quant_algo"] == "INT8_PACK_CHANNEL"
    assert "model.language_model.layers.0.per_layer_input_gate" not in config.quantization


def test_gemma4_multi_rank_and_speculative_adapter(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import huggingface_hub

    seen = []
    monkeypatch.setattr(
        "ignition.preparation.rank_group.prepare_group",
        lambda snapshot, config, prepare, *, progress, core_storage=None, ranks=None, checkpoint=None: seen.append(
            (config, prepare, ranks, checkpoint)
        )
        or "group",
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: f"/hub/{repo}")

    model = resolve("gemma-4-31b-nvfp4")
    gpus = tuple(
        planning.Gpu(i, "NVIDIA GB10", f"GPU-{i}", 128 << 30, 120 << 30, (12, 1)) for i in range(4)
    )
    params = replace(model.recipe.parameters, max_concurrency=4)
    plan = planning.fit(model.recipe, model.checkpoint, gpus, parameters=params, reserve_bytes=0)
    rendezvous = SimpleNamespace(hosts=("host0", "host1", "host2", "host3"))
    assert (
        model.recipe.prepare(
            tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None, ranks=rendezvous
        )
        == "group"
    )
    config, _, ranks, checkpoint = seen.pop()
    assert config.devices == (0, 0, 0, 0) and config.hosts == ("host0", "host1", "host2", "host3")
    assert config.draft_checkpoint == "/hub/google/gemma-4-31B-it-assistant"
    assert config.draft_is_embedded is False
    assert config.draft_source == (
        "google/gemma-4-31B-it-assistant",
        "627c5ec1458b9086b841a91e0512fd31fd2fbbf1",
    )
    assert config.speculative_widths == (1, 2, 4, 6)
    assert ranks is rendezvous and checkpoint == model.checkpoint


@pytest.mark.parametrize("layout", ["partial_config_only", "missing_shard", "single_file", "sharded"])
def test_gemma4_recipe_validates_embedded_draft_files_before_selecting(monkeypatch, tmp_path, layout):
    import huggingface_hub
    from hyperflare_recipes.recipes.gemma4.config import ASSISTANT_REPOSITORIES, DRAFT_DIRECTORY

    embedded = tmp_path / DRAFT_DIRECTORY
    embedded.mkdir()
    (embedded / "config.json").write_text("{}")
    if layout == "single_file":
        (embedded / "model.safetensors").write_text("")
    elif layout in ("missing_shard", "sharded"):
        (embedded / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}})
        )
        if layout == "sharded":
            (embedded / "model-00001-of-00002.safetensors").write_text("")

    downloads = []
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda repo, **kw: downloads.append((repo, kw)) or str(tmp_path / "hub_assistant"),
    )
    seen = []
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.gemma4.bootstrap.prepare",
        lambda snapshot, config, **kw: seen.append(config) or "ok",
    )

    model = resolve("gemma-4-26b-a4b-nvfp4")
    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    plan = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=model.recipe.parameters, reserve_bytes=0)
    assert model.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None) == "ok"

    config = seen.pop()
    expect_embedded = layout in ("single_file", "sharded")
    assert config.draft_is_embedded is expect_embedded
    assert config.draft_source == ASSISTANT_REPOSITORIES[2816]
    if expect_embedded:
        assert config.draft_checkpoint == str(embedded)
        assert downloads == []
    else:
        assert config.draft_checkpoint == str(tmp_path / "hub_assistant")
        assert len(downloads) == 1 and downloads[0][0] == ASSISTANT_REPOSITORIES[2816][0]


@pytest.mark.parametrize(
    "case",
    [
        "peer_download",
        "peer_config_only_downloads",
        "peer_local_subdir",
        "peer_embedded_missing",
        "peer_inferred_source",
        "rank0_no_download",
    ],
)
def test_gemma4_prepare_rank_resolves_peer_draft_checkpoint(tmp_path, monkeypatch, case):
    from types import SimpleNamespace

    from hyperflare_recipes.components.draft_snapshot import SINGLE_FILE_DRAFT_ALLOW_PATTERNS
    from hyperflare_recipes.recipes.gemma4 import bootstrap
    from hyperflare_recipes.recipes.gemma4.config import ASSISTANT_REPOSITORIES, DRAFT_DIRECTORY

    class _StopAfterLoad(RuntimeError):
        pass

    model_snapshot = tmp_path / "gemma4_model"
    model_snapshot.mkdir()
    (model_snapshot / "config.json").write_text(json.dumps(_moe_26b_raw()))

    rank0_real = tmp_path / "rank0_mount" / "assistant_cache"
    if case == "peer_config_only_downloads":
        rank0_real.mkdir(parents=True)
        (rank0_real / "config.json").write_text("{}")
    rank0_link = tmp_path / "rank0_assistant_link"
    rank0_link.symlink_to(rank0_real)

    peer_hub_draft = tmp_path / "peer_hub_assistant"
    peer_hub_draft.mkdir()
    peer_hub_link = tmp_path / "peer_hub_assistant_link"
    peer_hub_link.symlink_to(peer_hub_draft)
    peer_hub_cache = str(tmp_path / "peer_hf_cache")
    rank0_hub_cache = tmp_path / "rank0_only_hf_cache"
    monkeypatch.setenv("HF_HUB_CACHE", peer_hub_cache)

    if case in ("peer_local_subdir", "peer_download"):
        bundled = model_snapshot / DRAFT_DIRECTORY
        bundled.mkdir()
        (bundled / "config.json").write_text("{}")
        (bundled / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}})
        )
        (bundled / "model-00001-of-00002.safetensors").write_text("")

    downloads = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda repo, **kw: downloads.append((repo, kw)) or str(peer_hub_link),
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(
        bootstrap,
        "inspect_indexed_checkpoint",
        lambda _p: SimpleNamespace(shards=(), shard_paths=()),
    )

    seen_draft = []

    def fake_load(*a, draft_checkpoint=None, **kw):
        seen_draft.append(draft_checkpoint)
        raise _StopAfterLoad()

    monkeypatch.setattr(bootstrap.ModelWeights, "load", staticmethod(fake_load))

    expected_repo, expected_rev = ASSISTANT_REPOSITORIES[2816]
    config = bootstrap.PreparationConfig(
        parameters=RECIPE.parameters,
        devices=(0, 0),
        hosts=("spark-0", "spark-1"),
        hub_cache=rank0_hub_cache,
        draft_checkpoint=str(rank0_link),
        draft_is_embedded=(case in ("peer_local_subdir", "peer_embedded_missing")),
        draft_source=None if case == "peer_inferred_source" else (expected_repo, expected_rev),
    )

    if case == "peer_embedded_missing":
        with pytest.raises(FileNotFoundError, match="embedded draft checkpoint"):
            bootstrap.prepare_rank(model_snapshot, config, rank=1, group=object())
        assert downloads == []
        return

    with pytest.raises(_StopAfterLoad):
        bootstrap.prepare_rank(
            model_snapshot,
            config,
            rank=0 if case == "rank0_no_download" else 1,
            group=object(),
        )

    assert len(seen_draft) == 1
    if case in ("peer_download", "peer_config_only_downloads", "peer_inferred_source"):
        assert seen_draft[0] == peer_hub_draft.resolve()
        assert downloads == [
            (
                expected_repo,
                {
                    "revision": expected_rev,
                    "cache_dir": peer_hub_cache,
                    "allow_patterns": SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
                },
            )
        ]
    elif case == "peer_local_subdir":
        assert seen_draft[0] == (model_snapshot / DRAFT_DIRECTORY).resolve()
        assert downloads == []
    else:
        assert seen_draft[0] == rank0_real.resolve()
        assert downloads == []


def test_gemma4_speculative_rounds_prepare_consume_inputs(monkeypatch):
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.gemma4 import speculative as module

    seen_verify_kwargs = []

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.probabilities = torch.zeros(1)
            self.valid = torch.ones(1, dtype=torch.bool)
            self.output = object()

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

    class _StubVerify(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            seen_verify_kwargs.append(kwargs)

    monkeypatch.setattr(module, "PreparedSpeculativeDistributions", _StubOp)
    monkeypatch.setattr(module, "PreparedDraftDistribution", _StubOp)
    monkeypatch.setattr(module, "PreparedStochasticVerification", _StubVerify)
    monkeypatch.setattr(module, "PreparedSpeculativeCommit", _StubOp)
    monkeypatch.setattr(module, "PreparedSampling", _StubOp)
    monkeypatch.setattr(module, "prepare_sampling_broadcasts", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "prepare_sampling_broadcast", lambda *args, **kwargs: None)

    stub_func = SimpleNamespace(functional=lambda **kwargs: None)
    for round_cls in (module.PreparedRound, module.PreparedMixedRound):
        inst = round_cls.__new__(round_cls)
        inst.batch, inst.width = 1, 2
        inst.requests = SimpleNamespace(generation=torch.zeros(1, dtype=torch.int64))
        inst.inputs = SimpleNamespace(
            row_slot_ids=torch.zeros(1, dtype=torch.int32),
            row_generations=torch.zeros(1, dtype=torch.int64),
            live_rows=torch.zeros(1, dtype=torch.int32),
            query_lengths=torch.ones(1, dtype=torch.int32),
        )
        inst.metadata = SimpleNamespace(query_start_loc=torch.zeros(2, dtype=torch.int32))
        inst.decoder = SimpleNamespace(scratch=SimpleNamespace(logits=torch.zeros(4, 16)), release_outputs=lambda: None)
        inst.draft = SimpleNamespace(logits=torch.zeros(1, 16), release_examples=lambda: None)
        inst.probabilities = torch.zeros(1, 1, 16)
        inst.candidates = torch.zeros(1, 2, dtype=torch.int64)
        inst.drafts = torch.zeros(1, 1, dtype=torch.int64)
        inst.seed = inst.offset = inst.sampled = torch.zeros(1)
        inst.valid = torch.ones(1, 1, dtype=torch.bool)
        inst.completion = inst.decode_completion = inst.prompt_completion = None
        inst.frame = inst.sequence = None
        inst.validation = inst.validator = inst.mixed_batch = stub_func
        inst.rng = object()
        inst.collectives = {"vocabulary_runtime": None, "coordinator": None}
        inst.session = None
        inst.name = round_cls.__name__
        inst.operations = None
        inst.prepare()

    assert len(seen_verify_kwargs) == 2
    assert all(kw.get("consume_inputs") is True for kw in seen_verify_kwargs)


@pytest.mark.parametrize("alias,raw_factory,text_bytes", [
    ("gemma-4-e2b", _e2b_raw, 9_257_138_758),
    ("gemma-4-e4b", _e4b_raw, 14_926_026_836),
    ("gemma-4-e4b-nvfp4", _e4b_raw, 7_152_144_372),
])
def test_clipped_vision_planning_and_replacement_bytes(tmp_path, alias, raw_factory, text_bytes):
    from ignition.cli import parse_args
    from ignition.cli.preparation import resolve_parameters

    from hyperflare_recipes.recipes.gemma4.config import (
        VISION_FEATURES,
        VISION_UPLOAD_BYTES,
        vision_tower_bytes,
    )

    model = resolve(alias)
    checkpoint = model.checkpoint
    raw = raw_factory()
    raw["vision_config"] = _vision_raw(clipped=True)
    hidden = raw["text_config"]["hidden_size"]
    weights = 334_730_112 + hidden * 768 * 2
    assert vision_tower_bytes(hidden, vision_hidden=768) == weights
    assert checkpoint.device_bytes == text_bytes + checkpoint.draft_bytes
    slot = VISION_FEATURES * hidden * 2
    for ranks in (checkpoint.ranks, checkpoint.plain_ranks):
        for tp in (1, 2, 4):
            assert ranks[tp].vision_bytes == weights + VISION_UPLOAD_BYTES
            assert ranks[tp].vision_slot_bytes == slot

    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))

    def fit(*flags):
        args = parse_args(["export", alias, *flags], recipes=(RECIPE,))
        params = resolve_parameters(model, args)
        return planning.fit(RECIPE, checkpoint, (gpu,), parameters=params, reserve_bytes=0)

    text = fit("--language-model-only")
    vision = fit("--image-concurrency", "2")
    assert text.fits and text.language_model_only and text.image_concurrency == 0
    assert vision.fits and not vision.language_model_only and vision.image_concurrency == 2
    assert vision.weights_bytes == text.weights_bytes
    assert vision.graph_bytes - text.graph_bytes == weights + VISION_UPLOAD_BYTES + 2 * slot
    assert vision.pages < text.pages

    (tmp_path / "config.json").write_text(json.dumps(raw))
    replacement = replace(checkpoint, alias="custom", device_bytes=checkpoint.stored_bytes)
    inspected = RECIPE.inspect_replacement(tmp_path, replacement)
    assert inspected.ranks == inspected.plain_ranks == checkpoint.ranks
    assert inspected.device_bytes == checkpoint.stored_bytes - weights + checkpoint.draft_bytes


@pytest.mark.parametrize("alias", ["gemma-4-12b", "gemma-4-12b-nvfp4"])
def test_unified_vision_has_no_resident_tower_or_feature_slots(tmp_path, alias):
    checkpoint = resolve(alias).checkpoint
    raw = _gemma4_12b_raw()
    raw["vision_config"] = {"model_type": "gemma4_unified_vision"}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    inspected = RECIPE.inspect_replacement(tmp_path, replace(checkpoint, ranks={}, plain_ranks={}))
    assert inspected.ranks == inspected.plain_ranks == checkpoint.ranks
    assert inspected.device_bytes == checkpoint.device_bytes
    assert all(cost.vision_bytes == cost.vision_slot_bytes == 0 for cost in inspected.ranks.values())


def test_rank_costs_match_circular_pool_for_all_variants_and_tp():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.gemma4.pool import continuation_layout, page_bytes

    factories = {
        "gemma-4-e2b": _e2b_raw,
        "gemma-4-e4b": _e4b_raw,
        "gemma-4-12b": _gemma4_12b_raw,
        "gemma-4-26b-a4b": _moe_26b_raw,
        "gemma-4-31b": _dense_31b_raw,
    }
    by_alias = {cp.alias: cp for cp in RECIPE.checkpoints}
    for alias, factory in factories.items():
        config = ModelConfig.from_dict(factory())
        cp = by_alias[alias]
        for ws in (1, 2, 4):
            shard = TensorParallelShard(0, ws)
            costs = RECIPE.costs(ws, None, cp)
            assert costs.state_row_bytes == continuation_layout(config, shard).row_bytes, f"{alias} TP{ws}"
            assert costs.page_bytes == page_bytes(config, shard), f"{alias} TP{ws}"


@pytest.mark.parametrize(
    "flags", [("--packed-prefill",), ("--mixed-prefill",), ("--packed-prefill", "--mixed-prefill")]
)
@pytest.mark.parametrize("mtp", [False, True])
def test_gemma4_prefill_plan_and_preparation_catalog(flags, mtp, tmp_path):
    from ignition.cli import parse_args, preparation
    from ignition.parameters import ParameterContext
    from ignition.preparation.bootstrap import common_preparation_kwargs

    from hyperflare_recipes.recipes import recipes
    from hyperflare_recipes.recipes.gemma4.bootstrap import PreparationConfig

    alias = "gemma-4-31b-nvfp4"
    model = resolve(alias)
    spec = ["--mtp-draft-tokens", "3", "--speculative-token-capacity", "16"] if mtp else ["--no-mtp"]
    args = parse_args(["export", alias, "--gpus", "0", "--max-concurrency", "4", *spec, *flags], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    params.validate(ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint, root=params))
    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    plan = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params, reserve_bytes=0)
    assert plan.fits
    config = PreparationConfig(
        **common_preparation_kwargs(plan, kernel_cache=None, retain_graphs=False),
        draft_checkpoint=tmp_path if mtp else None,
    )
    packed = "--packed-prefill" in flags
    mixed = "--mixed-prefill" in flags
    assert config.packed_prefill_shapes == (((4, 128, 512),) if packed else ())
    assert config.mixed_shapes == plan.mixed_shapes
    assert any(w == 1 for _, _, w, _ in config.mixed_shapes) == mixed
    assert any(enabled and w == 4 for enabled, _, w, _ in config.mixed_shapes) == (mtp and mixed)
    assert config.token_capacity == config.prefill_chunk_size + (3 if mixed else 0)
    assert config.mixed_max_samples == ((17 if mtp else 5) if mixed else 0)
    for _, batch, width, prefill in config.mixed_shapes:
        tokens = prefill + (batch - 1) * width
        assert tokens <= config.token_capacity
        if width > 1:
            assert tokens <= config.all_reduce_tokens


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_gemma4_mixed_staged_pages_follow_prompt_row(dtype):
    config = ModelConfig.from_dict(_dense_31b_raw())
    prompt_row = torch.zeros((), dtype=dtype)
    pages_for = torch.compile(_mixed_staged_pages, backend="eager", fullgraph=True, dynamic=False)
    for row in range(4):
        prompt_row.fill_(row)
        pages = pages_for(prompt_row, 4, 40, 9)
        assert pages.shape == (4, 40) and pages.dtype == torch.int32 and pages.is_contiguous()
        torch.testing.assert_close(pages[row], torch.arange(40, dtype=torch.int32))
        decode = pages[torch.arange(4) != row]
        torch.testing.assert_close(decode[:, :9], torch.arange(40, 67, dtype=torch.int32).view(3, 9))
        assert (decode[:, 9:] == decode[:, 8:9]).all()
        slots = pages.unique().numel() * PAGE_TOKENS
        assert slots * config.layer_kv_heads(0) * config.layer_head_dim(0) * 2 * 2 == 134 << 20


@pytest.fixture
def sliding_decoder_weights(monkeypatch):
    """Run the decoder's metadata, layer and sampling paths with CPU embedding and head operations."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.gemma4 import decoder

    raw = _e2b_raw()
    raw["text_config"].update(hidden_size=4, vocab_size=64, hidden_size_per_layer_input=0)
    config = ModelConfig.from_dict(raw)
    embedding = torch.arange(256, dtype=torch.bfloat16).reshape(64, 4)
    monkeypatch.setattr(
        decoder, "PreparedEmbedding", Mock(return_value=Mock(side_effect=lambda **kw: embedding[kw["token_ids"]]))
    )
    monkeypatch.setattr(
        decoder, "PreparedVocabularyProjection", Mock(return_value=Mock(side_effect=lambda x: x @ embedding.T))
    )
    return SimpleNamespace(
        config=config,
        shard=TensorParallelShard(0, 1),
        embedding=embedding,
        head=embedding,
        norm=torch.ones(config.hidden),
        ple=None,
        layers=(),
    )


@pytest.mark.parametrize("mode", ["prefill", "decode", "verify", "extend"])
@pytest.mark.parametrize("defer", [None, False, True])
def test_gemma4_decoder_sliding_commit_modes(sliding_decoder_weights, mode, defer):
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.gemma4.decoder import PreparedDecoder, Scratch

    weights = sliding_decoder_weights
    metadata = Metadata.allocate(4, 2, 1, "cpu")
    scratch = Scratch.allocate(4, 2, weights.config, device="cpu", examples={})
    options = dict(mode=mode, session=None, name="target", workspace=None, examples={})
    if defer is not None:
        options["defer_sliding"] = defer
    if defer and mode in ("prefill", "decode"):
        with pytest.raises(ValueError, match="deferred circular sliding KV commits require verify or extend mode"):
            PreparedDecoder(weights, scratch, metadata, None, **options)
        return
    if defer is False and mode == "verify":
        with pytest.raises(ValueError, match="verify mode requires deferred circular sliding KV commits"):
            PreparedDecoder(weights, scratch, metadata, None, **options)
        return
    decoder = PreparedDecoder(weights, scratch, metadata, None, **options)
    _, _, deferred, _ = decoder(metadata)
    assert (deferred is not None) == (mode == "verify" if defer is None else defer)


@pytest.mark.parametrize(
    "prompt_row,prompt_length,emitted,expected",
    [
        (0, 7, [0, 2, 4, 0], [7, 2, 4, 0]),
        (1, 7, [2, 0, 1, 0], [2, 7, 1, 0]),
        (2, 7, [2, 1, 0, 4], [2, 1, 7, 4]),
        (3, 7, [1, 3, 2, 0], [1, 3, 2, 7]),
        (-1, 0, [2, 4, 1, 0], [2, 4, 1, 0]),
        (0, 7, [0, 0, 0, 0], [7, 0, 0, 0]),
    ],
)
def test_gemma4_mixed_round_sliding_commits(
    monkeypatch, sliding_decoder_weights, prompt_row, prompt_length, emitted, expected
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ignition.components.sampling import RUNNING, DeviceRequestState

    from hyperflare_recipes.components import paged_batch
    from hyperflare_recipes.components.mixed_batch import mixed_token_capacity
    from hyperflare_recipes.recipes.gemma4 import decoder, speculative

    batch, width, prefill = 4, 4, 8
    tokens = mixed_token_capacity(batch, width, prefill)
    inputs = paged_batch.BatchInputs.allocate(tokens, 8, "cpu", capacity=batch, mixed=True)
    requests = DeviceRequestState.allocate("cpu", vocab_size=64, capacity=batch)
    starts = torch.tensor([511, 699, 128, 519])
    requests.consumed_tokens.copy_(starts)
    requests.status.fill_(RUNNING)
    requests.pending_token.fill_(5)
    lengths = torch.tensor([width if n else 0 for n in emitted], dtype=torch.int32)
    if prompt_row >= 0:
        lengths[prompt_row] = prompt_length
        requests.pending_token[prompt_row] = -1
    inputs.prefill_row.fill_(prompt_row)
    inputs.row_slot_ids.copy_(torch.where(lengths > 0, torch.arange(batch), -1))
    inputs.row_generations.copy_(requests.generation)
    inputs.query_lengths.copy_(lengths)
    inputs.live_rows.fill_(int((lengths > 0).sum()))
    inputs.request_state_rows[:, 0] = torch.tensor([3, 1, 4, 2])
    inputs.page_tables.copy_(torch.arange(32).view(batch, 8))
    inputs.token_ids.fill_(7)

    def gather(slots, generations, live_rows):
        safe = slots.clamp_min(0).long()
        active = (slots >= 0) & (torch.arange(slots.numel()) < live_rows) & (requests.status[safe] == RUNNING)
        return requests.pending_token[safe], requests.consumed_tokens[safe], None, active

    # Keep role validation and packing on the same path as the prepared round.
    token_state = Mock()
    token_state.gather.side_effect = gather
    monkeypatch.setattr(paged_batch, "PreparedTokenState", Mock(return_value=token_state))
    monkeypatch.setattr(speculative, "PreparedAssistant", Mock())
    pool = SimpleNamespace(
        backing=torch.zeros(1),
        memory_capacity=torch.tensor([5, 32]),
        last_hidden=torch.zeros(5, 4, dtype=torch.bfloat16),
    )
    owner = SimpleNamespace(
        weights=sliding_decoder_weights,
        inputs=inputs,
        requests=requests,
        pool=pool,
        collectives=dict(runtime=None, coordinator=None),
        session=None,
        workspace=None,
        examples={},
        completion=Mock(),
        frame=None,
        sequence=None,
        rng=None,
        offset=torch.zeros_like(starts),
        generation=torch.zeros_like(starts),
    )
    step = speculative.PreparedMixedRound(
        owner, batch, width, prefill, "mixed", prompt_completion=None, decode_completion=None
    )
    assert step.metadata.max_query_tokens == prefill and step.metadata.mixed_decode_width == width
    torch.testing.assert_close(step.metadata.mixed_prompt_row, torch.tensor(0, dtype=torch.int64))
    step.validation.functional(session=None)
    step.mixed_batch.functional()
    history = torch.full((batch + 1, 512), -1, dtype=torch.long)

    class PositionLayer:
        is_sliding = True

        def __call__(self, hidden, *args, metadata, deferred_sliding, **kwargs):
            positions = metadata.positions[:, None, None]
            deferred_sliding.append((history, history, positions, positions))
            return hidden

    step.decoder.layers.append(PositionLayer())
    counts = torch.tensor(emitted, dtype=torch.int32)
    target = SimpleNamespace(layout={}, run=lambda out, *a, **kw: out.update(probabilities=None, valid=None))
    verify = SimpleNamespace(layout={}, run=Mock())
    commit = Mock(return_value=SimpleNamespace(emitted_count=counts))
    step.operations = target, (), verify, commit, Mock()

    def store(key, value, hk, hv, metadata, accepted):
        assert commit.called
        assert accepted.dtype == torch.int32 and accepted.tolist() == expected
        assert metadata.lengths.tolist() == lengths.tolist()
        assert metadata.mixed_decode_width == width and metadata.max_query_tokens == prefill
        torch.testing.assert_close(metadata.mixed_prompt_row, torch.tensor(max(prompt_row, 0)))
        for row, count in enumerate(accepted.tolist()):
            begin = int(metadata.query_start_loc[row])
            slots = (metadata.starts[row] + torch.arange(count)) % 512
            hk[metadata.state_rows[row], slots] = key[begin : begin + count, 0, 0]

    monkeypatch.setattr(decoder, "commit_circular_kv", store)
    step()
    reference = torch.full_like(history, -1)
    for row, count in enumerate(expected):
        positions = starts[row] + torch.arange(count)
        reference[inputs.request_state_rows[row, 0], positions % 512] = positions
    assert torch.equal(history, reference)
    assert counts.tolist() == emitted
    assert pool.last_hidden.any(1).tolist() == (reference >= 0).any(1).tolist()


def test_gemma4_parameters_validate_allows_none_mixed_prefill():
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes.gemma4.recipe import Gemma4Parameters

    Gemma4Parameters().validate(ParameterContext())


def test_bf16_kv_rank_costs_and_parameters():
    """Verify --kv-cache-dtype bf16 adjusts RankCosts byte-accurately across declared and replacement Gemma 4 geometries."""
    from ignition.declaration import Checkpoint, RankCosts
    from ignition.parameters import ParameterContext, UsageError

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.parameters import KvCacheDtypeParameters
    from hyperflare_recipes.recipes.gemma4.pool import continuation_layout, page_bytes

    variants = (
        ("gemma-4-e2b", _e2b_raw()),
        ("gemma-4-e4b", _e4b_raw()),
        ("gemma-4-12b", _gemma4_12b_raw()),
        ("gemma-4-26b-a4b", _moe_26b_raw()),
        ("gemma-4-31b", _dense_31b_raw()),
    )
    for alias, raw in variants:
        model = resolve(alias)
        assert model.recipe.parameters.kv_cache_dtype.dtype == "fp8"
        cfg = ModelConfig.from_dict(raw)
        for tp in (1, 2, 4):
            shard = TensorParallelShard(0, tp)
            gpus = tuple(
                planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0))
                for i in range(tp)
            )
            bf16_params = replace(
                model.recipe.parameters,
                max_concurrency=4,
                speculation=None,
                kv_cache_dtype=replace(model.recipe.parameters.kv_cache_dtype, dtype="bf16"),
            )
            plan = planning.fit(model.recipe, model.checkpoint, gpus, parameters=bf16_params, reserve_bytes=0)
            expected_row = continuation_layout(cfg, shard, kv_dtype=torch.bfloat16).row_bytes
            expected_page = page_bytes(cfg, shard, kv_dtype=torch.bfloat16)
            assert plan.costs.state_row_bytes == expected_row, f"{alias} TP{tp} row mismatch"
            assert plan.costs.page_bytes == expected_page, f"{alias} TP{tp} page mismatch"
            assert plan.to_dict()["kv_cache_dtype"] == "bf16"

    # Unregistered replacement geometry (e.g. 72-layer depth-upscaled 31B): exact pages, conservative row bound.
    upscaled_raw = _dense_31b_raw()
    upscaled_raw["text_config"]["num_hidden_layers"] = 72
    upscaled_raw["text_config"]["layer_types"] = [
        "full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(72)
    ]
    upscaled_cfg = ModelConfig.from_dict(upscaled_raw)
    base_31b = resolve("gemma-4-31b")
    upscaled_ranks = {
        tp: RankCosts(
            continuation_layout(upscaled_cfg, TensorParallelShard(0, tp), kv_dtype=torch.float8_e4m3fn).row_bytes,
            page_bytes(upscaled_cfg, TensorParallelShard(0, tp), kv_dtype=torch.float8_e4m3fn),
            4 << 30,
        )
        for tp in (1, 2, 4)
    }
    upscaled_ckpt = Checkpoint(
        alias="spectre-37b-replacement",
        repository="TheDrummer/Spectre-37B-v1",
        revision="rev",
        architecture="Gemma4ForConditionalGeneration",
        stored_bytes=74_261_399_280,
        device_bytes=74_261_399_280,
        draft_bytes=939_037_192,
        ranks=upscaled_ranks,
        plain_ranks=upscaled_ranks,
    )
    fixed_tail_overhead = ((2 * 5376 + 255) // 256) * 256 + 256  # align256(last_hidden) + align256(consumed_tokens)
    for tp in (1, 2, 4):
        shard = TensorParallelShard(0, tp)
        gpus = tuple(
            planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0))
            for i in range(tp)
        )
        bf16_params = replace(
            base_31b.recipe.parameters,
            max_concurrency=4,
            speculation=None,
            kv_cache_dtype=replace(base_31b.recipe.parameters.kv_cache_dtype, dtype="bf16"),
        )
        round_tripped_params = pickle.loads(pickle.dumps(bf16_params))
        plan = planning.fit(base_31b.recipe, upscaled_ckpt, gpus, parameters=round_tripped_params, reserve_bytes=0)
        expected_row = continuation_layout(upscaled_cfg, shard, kv_dtype=torch.bfloat16).row_bytes
        expected_page = page_bytes(upscaled_cfg, shard, kv_dtype=torch.bfloat16)
        assert plan.costs.page_bytes == expected_page
        assert plan.costs.state_row_bytes == expected_row + fixed_tail_overhead >= expected_row
        assert plan.to_dict()["kv_cache_dtype"] == "bf16"

    # Unconfigured recipes with no bf16_rank_costs_fn and non-positive costs must fail closed.
    model = resolve("gemma-4-31b-nvfp4")
    unconfigured = KvCacheDtypeParameters(supported_dtypes=("fp8", "bf16"), dtype="bf16")
    ctx = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint)
    with pytest.raises(UsageError, match="no declared BF16 cost mapping"):
        unconfigured.validate(ctx)
    with pytest.raises(UsageError, match="no declared BF16 cost mapping"):
        unconfigured.adjust_rank_costs(RankCosts(424_684_288, 5_242_880, 4 << 30), ctx)

    bf16_group = replace(model.recipe.parameters.kv_cache_dtype, dtype="bf16")
    with pytest.raises(UsageError, match="requires positive FP8 rank costs"):
        bf16_group.adjust_rank_costs(RankCosts(0, 5_242_880, 4 << 30), ctx)
    with pytest.raises(TypeError, match="bf16_rank_costs_fn must be callable"):
        KvCacheDtypeParameters(supported_dtypes=("fp8", "bf16"), bf16_rank_costs_fn="invalid")  # type: ignore[arg-type]


def test_bf16_kv_codec_layout_classifies_uint8_global_pages_and_rings_as_bfloat16():
    """Verify BF16 Gemma 4 KV pools classify uint8 global pages (kv_heads 1/2/4) and BF16 rings as BFLOAT16."""
    from types import SimpleNamespace

    from google.protobuf.json_format import ParseDict
    from ignition.components.state import StateLayout
    from ignition.preparation import contract as c
    from ignition.preparation import runtime_core_pb2 as wire

    from hyperflare_recipes.recipes.gemma4 import contract as gemma4_contract
    from hyperflare_recipes.recipes.gemma4.config import PAGE_TOKENS

    enc = c.CodecEncoding
    for kv_heads in (1, 2, 4):
        bf16_layout = StateLayout.from_specs([
            ("layer0.key", (PAGE_TOKENS * kv_heads * 512 * 2,), torch.uint8),
            ("layer0.value_lo", (PAGE_TOKENS * kv_heads * 256 * 2,), torch.uint8),
            ("layer0.value_hi", (PAGE_TOKENS * kv_heads * 256 * 2,), torch.uint8),
            ("layer1.key", (1024, 4, 256), torch.bfloat16),
            ("layer1.value", (1024, 4, 256), torch.bfloat16),
            ("last_hidden", (5376,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        ])
        bf16_pages = {
            "layer0.key": torch.zeros((2, PAGE_TOKENS * kv_heads * 512 * 2), dtype=torch.uint8),
            "layer0.value_lo": torch.zeros((2, PAGE_TOKENS * kv_heads * 256 * 2), dtype=torch.uint8),
            "layer0.value_hi": torch.zeros((2, PAGE_TOKENS * kv_heads * 256 * 2), dtype=torch.uint8),
        }
        bf16_pool = SimpleNamespace(layout=bf16_layout, pages=bf16_pages, kv_dtype=torch.bfloat16)
        bf16_buffers = {}
        bf16_parsed = ParseDict(
            gemma4_contract.prepare({}, bf16_buffers, bf16_pool, vocabulary=262144),
            wire.ModelContract(),
        )
        bf16_key = {(f.buffer, f.offset): enc(f.encoding) for f in bf16_parsed.cache.codec_layout.fields}
        for name in ("layer0.key", "layer0.value_lo", "layer0.value_hi", "layer1.key", "layer1.value"):
            assert bf16_key[("state_pool", bf16_layout.region(name).offset)] == enc.BFLOAT16
        for name in ("cache.layer0.key", "cache.layer0.value_lo", "cache.layer0.value_hi"):
            assert bf16_key[(name, 0)] == enc.BFLOAT16

    fp8_layout = StateLayout.from_specs([
        ("layer0.key", (PAGE_TOKENS * 512,), torch.uint8),
        ("layer0.value_lo", (PAGE_TOKENS * 256,), torch.uint8),
        ("layer1.key", (PAGE_TOKENS * 2 * 512,), torch.uint8),
        ("layer1.value_lo", (PAGE_TOKENS * 2 * 256,), torch.uint8),
        ("layer2.key", (PAGE_TOKENS * 4 * 512,), torch.uint8),
        ("last_hidden", (5376,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    fp8_pages = {
        "layer0.key": torch.zeros((2, PAGE_TOKENS * 512), dtype=torch.uint8),
        "layer0.value_lo": torch.zeros((2, PAGE_TOKENS * 256), dtype=torch.uint8),
        "layer1.key": torch.zeros((2, PAGE_TOKENS * 2 * 512), dtype=torch.uint8),
        "layer1.value_lo": torch.zeros((2, PAGE_TOKENS * 2 * 256), dtype=torch.uint8),
        "layer2.key": torch.zeros((2, PAGE_TOKENS * 4 * 512), dtype=torch.uint8),
    }
    fp8_pool = SimpleNamespace(layout=fp8_layout, pages=fp8_pages)
    fp8_buffers = {}
    fp8_parsed = ParseDict(
        gemma4_contract.prepare({}, fp8_buffers, fp8_pool, vocabulary=262144),
        wire.ModelContract(),
    )
    fp8_key = {(f.buffer, f.offset): enc(f.encoding) for f in fp8_parsed.cache.codec_layout.fields}
    assert fp8_key[("cache.layer0.key", 0)] == enc.FP8_PAGE_512
    assert fp8_key[("cache.layer0.value_lo", 0)] == enc.BYTES
    assert fp8_key[("cache.layer1.key", 0)] == enc.BYTES
    assert fp8_key[("cache.layer1.value_lo", 0)] == enc.FP8_PAGE_512
    assert fp8_key[("cache.layer2.key", 0)] == enc.BYTES


def test_bf16_kv_cli_parse_args():
    """Verify CLI parse_args accepts --kv-cache-dtype bf16 on Gemma 4 and rejects unsupported combinations."""
    from hyperflare_recipes.recipes import recipes as official_recipes
    from ignition.cli import parse_args, preparation

    resolved_31b = resolve("gemma-4-31b")
    bf16_args = parse_args(
        ["export", "gemma-4-31b", "--gpus", "0", "--no-mtp", "--kv-cache-dtype", "bf16"],
        recipes=official_recipes(),
    )
    bf16_params = preparation.resolve_parameters(resolved_31b, bf16_args)
    assert bf16_params.kv_cache_dtype.dtype == "bf16"

    packed_args = parse_args(["export", "gemma-4-31b", "--kv-cache-dtype", "nvfp4"], recipes=official_recipes())
    assert preparation.resolve_parameters(resolved_31b, packed_args).kv_cache_dtype.dtype == "nvfp4"

    with pytest.raises(SystemExit) as bad_nvfp4_only:
        parse_args(["export", "nemotron-bolt-24gb", "--kv-cache-dtype", "bf16"], recipes=official_recipes())
    assert bad_nvfp4_only.value.code == 2


def test_preparation_config_validates_kv_cache_dtype_eagerly():
    """Verify Gemma 4 PreparationConfig validates kv_cache_dtype in __post_init__ without loading weights."""
    from hyperflare_recipes.recipes.gemma4 import bootstrap
    from hyperflare_recipes.recipes.gemma4.pool import resolve_kv_dtype

    for bad in ("int4", "bfloat16", "float8_e4m3fn"):
        bad_params = replace(
            RECIPE.parameters,
            kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype=bad),
        )
        with pytest.raises(ValueError, match="Gemma 4 unsupported kv_cache_dtype"):
            bootstrap.PreparationConfig(parameters=bad_params)

    for good in ("fp8", "bf16", "nvfp4"):
        good_params = replace(
            RECIPE.parameters,
            speculation=None,
            kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype=good),
        )
        cfg = bootstrap.PreparationConfig(parameters=good_params)
        assert cfg.kv_cache_dtype == good

    assert resolve_kv_dtype(torch.float8_e4m3fn) == torch.float8_e4m3fn
    assert resolve_kv_dtype(torch.bfloat16) == torch.bfloat16

