# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM121 CUDA tests for Muse-Glimmer mixed-precision MXFP8/BF16 weights and calibrated FP8 KV."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.window_attention import commit_window, stage_windows
from hyperflare_recipes.recipes.muse_glimmer.attention import projection_activation_mode
from hyperflare_recipes.recipes.muse_glimmer.config import ModelConfig, PREFIX, glimmer_quantized_layers
from hyperflare_recipes.recipes.muse_glimmer.recipe import (
    RECIPE,
    MuseGlimmerCheckpoint,
    inspect_replacement,
)
from hyperflare_recipes.recipes.muse_glimmer.weights import GlimmerLoader
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.checkpoint import inspect_indexed_checkpoint


def _base_config(
    *,
    mixed_qad: bool = False,
    embed_mode: str | None = None,
    lm_head_mode: str = "w4a16",
    kv_algo: str | None = None,
) -> dict:
    qlayers: dict[str, dict] = {}
    resolved_embed = embed_mode if embed_mode is not None else ("bf16" if mixed_qad else "w4a16")
    if resolved_embed == "w4a16":
        qlayers[PREFIX + ".embed_tokens"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    elif resolved_embed == "nvfp4":
        qlayers[PREFIX + ".embed_tokens"] = {"quant_algo": "NVFP4", "group_size": 16}
    elif resolved_embed != "bf16":
        raise ValueError(resolved_embed)
    if lm_head_mode == "w4a16":
        qlayers["lm_head"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    elif lm_head_mode == "mxfp8":
        qlayers["lm_head"] = {"quant_algo": "MXFP8", "group_size": 32}
    elif lm_head_mode == "fp8":
        qlayers["lm_head"] = {"quant_algo": "FP8"}
    elif lm_head_mode != "bf16":
        raise ValueError(lm_head_mode)

    attn_spec = {"quant_algo": "MXFP8", "group_size": 32} if mixed_qad else {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    for layer in range(52):
        base = f"{PREFIX}.layers.{layer}"
        for role in ("q", "k", "v", "gate", "o"):
            qlayers[f"{base}.self_attn.{role}_proj"] = dict(attn_spec)
        for role in ("gate", "up", "down"):
            qlayers[f"{base}.mlp.{role}_proj"] = {"quant_algo": "NVFP4", "group_size": 16}

    fc1_spec = {"quant_algo": "MXFP8", "group_size": 32} if mixed_qad else {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    for layer in range(50):
        vbase = f"model.vision_tower.layers.{layer}"
        for role in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc2"):
            qlayers[f"{vbase}.{role}"] = {"quant_algo": "MXFP8", "group_size": 32}
        qlayers[f"{vbase}.mlp.fc1"] = dict(fc1_spec)

    return {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "image_token_id": 200092,
        "video_token_id": 200091,
        "out_hidden_size": 6144,
        "projector_hidden_size": 4096,
        "projector_hidden_act": "gelu",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_activation": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "num_hidden_layers": 52,
            "vocab_size": 202048,
            "sliding_window": 2048,
            "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 13,
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
            "rope_parameters": {"rope_type": "default"},
            "rms_norm_eps": 1e-6,
            "post_norm_eps": 1e-6,
            "qk_scale_factor": 1.0,
            "output_multiplier": 1.0,
            "final_logit_softcapping": 30.0,
            "max_position_embeddings": 1_048_576,
            "eos_token_id": [200001, 200008],
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_attention_heads": 16,
            "num_hidden_layers": 50,
            "patch_size": 14,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 32,
            "pos_emb_width": 32,
            "hidden_act": "gelu",
            "layer_types": ["window_attention"] * 46 + ["full_attention"] * 4,
            "layer_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": kv_algo,
            "quantized_layers": qlayers,
        },
    }


def test_config_accepts_el8_mixed_precision_bf16_head_and_fp8_kv():
    raw = _base_config(mixed_qad=True, lm_head_mode="bf16", kv_algo="FP8")
    cfg = ModelConfig.from_dict(raw)
    assert cfg.kv_cache_quant_algo == "FP8"
    assert (PREFIX + ".embed_tokens") not in cfg.quantization
    assert "lm_head" not in cfg.quantization
    assert cfg.quantization[f"{PREFIX}.layers.0.self_attn.q_proj"]["quant_algo"] == "MXFP8"
    assert cfg.quantization["model.vision_tower.layers.0.mlp.fc1"]["quant_algo"] == "MXFP8"


def test_config_accepts_mxfp8_lm_head_and_weight_block_size():
    raw = _base_config(mixed_qad=True, lm_head_mode="mxfp8", kv_algo="FP8")
    raw["quantization_config"]["quantized_layers"]["lm_head"] = {
        "quant_algo": "MXFP8",
        "weight_block_size": [1, 32],
    }
    cfg = ModelConfig.from_dict(raw)
    assert cfg.quantization["lm_head"]["quant_algo"] == "MXFP8"


def test_config_accepts_nvfp4_embed_and_tensor_fp8_lm_head():
    raw = _base_config(mixed_qad=True, embed_mode="nvfp4", lm_head_mode="fp8", kv_algo="FP8")
    cfg = ModelConfig.from_dict(raw)
    assert cfg.kv_cache_quant_algo == "FP8"
    assert cfg.quantization[PREFIX + ".embed_tokens"] == {"quant_algo": "NVFP4", "group_size": 16}
    assert cfg.quantization["lm_head"] == {"quant_algo": "FP8"}

    bad_fp8_group = _base_config(mixed_qad=True, embed_mode="nvfp4", lm_head_mode="fp8", kv_algo="FP8")
    bad_fp8_group["quantization_config"]["quantized_layers"]["lm_head"] = {
        "quant_algo": "FP8",
        "group_size": 32,
    }
    with pytest.raises(ValueError, match="lm_head requires"):
        ModelConfig.from_dict(bad_fp8_group)

    bad_fp8_block = _base_config(mixed_qad=True, embed_mode="nvfp4", lm_head_mode="fp8", kv_algo="FP8")
    bad_fp8_block["quantization_config"]["quantized_layers"]["lm_head"] = {
        "quant_algo": "FP8",
        "weight_block_size": [128, 128],
    }
    with pytest.raises(ValueError, match="lm_head requires"):
        ModelConfig.from_dict(bad_fp8_block)

    bad_embed_group = _base_config(mixed_qad=True, embed_mode="nvfp4", lm_head_mode="fp8", kv_algo="FP8")
    bad_embed_group["quantization_config"]["quantized_layers"][PREFIX + ".embed_tokens"] = {
        "quant_algo": "NVFP4",
        "group_size": 32,
    }
    with pytest.raises(ValueError, match="embed_tokens requires"):
        ModelConfig.from_dict(bad_embed_group)


def test_config_rejects_unsupported_kv_algo_and_mismatched_qkv_group():
    raw = _base_config(mixed_qad=True, lm_head_mode="bf16", kv_algo="NVFP4")
    with pytest.raises(ValueError, match="kv_cache_quant_algo"):
        glimmer_quantized_layers(raw)

    mixed_qkv = _base_config(mixed_qad=True, lm_head_mode="bf16", kv_algo="FP8")
    mixed_qkv["quantization_config"]["quantized_layers"][
        f"{PREFIX}.layers.0.self_attn.k_proj"
    ] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    with pytest.raises(ValueError, match="share one quantization format"):
        ModelConfig.from_dict(mixed_qkv)


def test_inspect_replacement_and_online_mxfp8_validation(tmp_path):
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    (meta_dir / "config.json").write_text(json.dumps(_base_config(mixed_qad=False, lm_head_mode="w4a16", kv_algo=None)))
    base_cp = RECIPE.checkpoints[0]
    meta_cp = inspect_replacement(meta_dir, base_cp)
    assert isinstance(meta_cp, MuseGlimmerCheckpoint)
    assert meta_cp.bf16_lm_head is False
    assert meta_cp.device_bytes == base_cp.device_bytes
    assert meta_cp.expansion_bytes == base_cp.expansion_bytes

    el8_dir = tmp_path / "el8"
    el8_dir.mkdir()
    (el8_dir / "config.json").write_text(json.dumps(_base_config(mixed_qad=True, lm_head_mode="bf16", kv_algo="FP8")))
    el8_cp = inspect_replacement(el8_dir, base_cp)
    assert isinstance(el8_cp, MuseGlimmerCheckpoint)
    assert el8_cp.bf16_lm_head is True
    assert el8_cp.expansion_bytes == 0
    assert meta_cp.online_quantized_device_bytes == {}
    # Checkpoint-native MXFP8 retains both scale_rows and scale_mma (34/32 B/elem), while BF16 lm_head is 64/32 B/elem.
    expected_attn_delta = 52 * ((32 * 128 * 2 + 2 * 128 * 2) + 32 * 128) * 6656 * (34 - 18) // 32
    expected_head_delta = 202048 * 6656 * (64 - 18) // 32
    expected_embed_delta = 202048 * 6656 * (32 - 9) // 16 - 4
    expected_vision_delta = 50 * 8960 * 1536 * (34 - 18) // 32
    assert el8_cp.device_bytes == meta_cp.device_bytes + expected_embed_delta + expected_head_delta + expected_attn_delta
    assert el8_cp.ranks[2].vision_bytes == meta_cp.ranks[2].vision_bytes + expected_vision_delta
    assert el8_cp.online_quantized_device_bytes["all"] == el8_cp.device_bytes - (202048 * 6656 * (64 - 33) // 32)

    params_on = replace(RECIPE.parameters, online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True))
    ctx_meta = ParameterContext(recipe=RECIPE, checkpoint=meta_cp, world_size=2, root=params_on)
    with pytest.raises(UsageError, match="--online-mxfp8 requires"):
        params_on.validate(ctx_meta)

    ctx_el8 = ParameterContext(recipe=RECIPE, checkpoint=el8_cp, world_size=2, root=params_on)
    params_on.validate(ctx_el8)
    assert RECIPE.weights_bytes(el8_cp, 2, params_on) < RECIPE.weights_bytes(el8_cp, 2, RECIPE.parameters)
    manifest_keys = {k for k, _, _ in params_on.manifest_parameters(ctx_el8)}
    assert "speculation.draft_body_quantization" not in manifest_keys

    # Round 3 QAD layout: NVFP4 embed_tokens + per-tensor FP8 lm_head + MXFP8 attn/vision + FP8 KV.
    r3_dir = tmp_path / "el8_r3"
    r3_dir.mkdir()
    (r3_dir / "config.json").write_text(
        json.dumps(_base_config(mixed_qad=True, embed_mode="nvfp4", lm_head_mode="fp8", kv_algo="FP8"))
    )
    r3_cp = inspect_replacement(r3_dir, base_cp)
    assert isinstance(r3_cp, MuseGlimmerCheckpoint)
    assert r3_cp.bf16_lm_head is False
    assert r3_cp.expansion_bytes == base_cp.expansion_bytes
    assert r3_cp.online_quantized_device_bytes == {}
    expected_fp8_head_extra = (
        ((((202048 + 127) // 128) * 128) - 202048) * (6656 // 32)
        + ((202048 + 127) // 128) * (6656 // 128) * 4
    )
    expected_fp8_head_delta = 202048 * 6656 * (33 - 18) // 32 + expected_fp8_head_extra
    assert r3_cp.device_bytes == meta_cp.device_bytes + expected_fp8_head_delta + expected_attn_delta
    assert r3_cp.ranks[2].vision_bytes == meta_cp.ranks[2].vision_bytes + expected_vision_delta
    ctx_r3 = ParameterContext(recipe=RECIPE, checkpoint=r3_cp, world_size=2, root=params_on)
    with pytest.raises(UsageError, match="--online-mxfp8 requires"):
        params_on.validate(ctx_r3)


def _cpu_loader(sources: dict[str, torch.Tensor]) -> GlimmerLoader:
    loader = GlimmerLoader.__new__(GlimmerLoader)
    loader._sources = sources
    loader.load_tensor = lambda name, **_: sources[name].clone()
    return loader


def test_kv_scale_loader_conventions_and_validation_cpu():
    attn = f"{PREFIX}.layers.0.self_attn"

    # 1. Flat self_attn.{k,v}_scale convention
    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor(0.25), f"{attn}.v_scale": torch.tensor(0.5)})
    ks, vs = loader._load_kv_scales(attn, required=True)
    assert ks is not None and torch.allclose(ks, torch.tensor([0.25]))
    assert vs is not None and torch.allclose(vs, torch.tensor([0.5]))

    # 2. Nested k_proj.k_scale / v_proj.v_scale convention
    loader = _cpu_loader({f"{attn}.k_proj.k_scale": torch.tensor(0.125), f"{attn}.v_proj.v_scale": torch.tensor(0.75)})
    ks, vs = loader._load_kv_scales(attn, required=True)
    assert ks is not None and torch.allclose(ks, torch.tensor([0.125]))
    assert vs is not None and torch.allclose(vs, torch.tensor([0.75]))

    # 3. Reject missing when required, unpaired, ambiguous, and non-positive
    loader = _cpu_loader({})
    assert loader._load_kv_scales(attn, required=False) == (None, None)
    with pytest.raises(ValueError, match="requires paired"):
        loader._load_kv_scales(attn, required=True)

    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor(0.25)})
    with pytest.raises(ValueError, match="must be paired"):
        loader._load_kv_scales(attn, required=True)

    loader = _cpu_loader({
        f"{attn}.k_scale": torch.tensor(0.25),
        f"{attn}.v_scale": torch.tensor(0.25),
        f"{attn}.k_proj.k_scale": torch.tensor(0.25),
        f"{attn}.v_proj.v_scale": torch.tensor(0.25),
    })
    with pytest.raises(ValueError, match="ambiguous"):
        loader._load_kv_scales(attn, required=True)

    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor(0.0), f"{attn}.v_scale": torch.tensor(0.25)})
    with pytest.raises(ValueError, match="finite positive scalar"):
        loader._load_kv_scales(attn, required=True)

    # Multi-element, non-floating-point, and subnormal scales whose reciprocal overflows must raise ValueError.
    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor([0.25, 0.5]), f"{attn}.v_scale": torch.tensor(0.25)})
    with pytest.raises(ValueError, match="finite positive scalar"):
        loader._load_kv_scales(attn, required=True)

    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor(1, dtype=torch.int32), f"{attn}.v_scale": torch.tensor(0.25)})
    with pytest.raises(ValueError, match="finite positive scalar"):
        loader._load_kv_scales(attn, required=True)

    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor(1e-39, dtype=torch.float32), f"{attn}.v_scale": torch.tensor(0.25)})
    with pytest.raises(ValueError, match="finite positive scalar"):
        loader._load_kv_scales(attn, required=True)


def test_head_activation_mode_threaded_to_resume_and_dflash_cpu(monkeypatch):
    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
    from hyperflare_recipes.recipes.muse_glimmer import decoder as glimmer_decoder
    from hyperflare_recipes.recipes.muse_glimmer import dflash as glimmer_dflash

    seen_resume: list[str | None] = []

    def fake_resume_init(self, weights, *args, **kwargs):
        seen_resume.append(kwargs.get("activation_mode"))
        self.projection = lambda x: x

    monkeypatch.setattr(glimmer_decoder._PreparedResume, "__init__", fake_resume_init)
    dummy_cfg = SimpleNamespace(text={"output_multiplier": 1.0, "final_logit_softcapping": 30.0})

    mxfp8_head = MXFP8LinearWeight.__new__(MXFP8LinearWeight)
    w4a16_head = NVFP4LinearWeight.__new__(NVFP4LinearWeight)
    object.__setattr__(w4a16_head, 'activation_global_scale', None)
    fp8_head = TensorFP8Weight(packed=object(), input_scale=torch.ones((), dtype=torch.float32))
    bf16_head = torch.empty((4, 4), dtype=torch.bfloat16)

    glimmer_decoder.PreparedResume(SimpleNamespace(head=mxfp8_head, config=dummy_cfg))
    glimmer_decoder.PreparedResume(SimpleNamespace(head=fp8_head, config=dummy_cfg))
    glimmer_decoder.PreparedResume(SimpleNamespace(head=bf16_head, config=dummy_cfg))
    glimmer_decoder.PreparedResume(SimpleNamespace(head=w4a16_head, config=dummy_cfg))
    assert seen_resume == ["auto", "auto", "auto", "a16"]

    seen_dflash: list[str | None] = []

    def fake_dflash_init(self, *args, **kwargs):
        seen_dflash.append(kwargs.get("head_activation_mode"))

    monkeypatch.setattr(glimmer_dflash.DFlash2Preparation, "__init__", fake_dflash_init)
    for head in (mxfp8_head, fp8_head, bf16_head, w4a16_head):
        w = SimpleNamespace(embedding=None, head=head, config=SimpleNamespace(vocabulary=202048))
        glimmer_dflash.SpeculativePreparation(w, None, None, None, None, embedding_runtime=None)
    assert seen_dflash == ["auto", "auto", "auto", "a16"]


def test_tensor_fp8_load_head_row_alignment_and_nvfp4_embed_cpu(monkeypatch):
    from b12x.gemm import blockscaled
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
    from hyperflare_recipes.recipes.muse_glimmer.weights import _FP4_E2M1_TABLE

    vocab, hidden = 192, 128
    # Build NVFP4 embed_tokens and per-tensor FP8 lm_head tensors on CPU.
    torch.manual_seed(7)
    emb_u8 = torch.randint(0, 256, (vocab, hidden // 2), dtype=torch.uint8)
    emb_scale = (torch.rand((vocab, hidden // 16)) * 2.0 + 0.5).to(torch.float8_e4m3fn)
    emb_scale2 = torch.tensor(0.00125, dtype=torch.float32)

    head_fp8 = (torch.randn((vocab, hidden)) * 0.5).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
    head_w_scale = torch.tensor(0.005, dtype=torch.float32)
    head_i_scale = torch.tensor(0.15, dtype=torch.float32)

    sources = {
        f"{PREFIX}.embed_tokens.weight": emb_u8,
        f"{PREFIX}.embed_tokens.weight_scale": emb_scale,
        f"{PREFIX}.embed_tokens.weight_scale_2": emb_scale2,
        "lm_head.weight": head_fp8,
        "lm_head.weight_scale": head_w_scale,
        "lm_head.input_scale": head_i_scale,
    }
    quant = {
        f"{PREFIX}.embed_tokens": {"quant_algo": "NVFP4", "group_size": 16},
        "lm_head": {"quant_algo": "FP8"},
    }

    loader = GlimmerLoader.__new__(GlimmerLoader)
    loader._sources = sources
    loader.device = torch.device("cpu")
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    loader.__dict__["quantization"] = quant

    tiny_cfg = ModelConfig(
        text={"hidden_size": hidden, "vocab_size": vocab},
        quantization=quant,
        kv_cache_quant_algo="FP8",
    )

    # Verify NVFP4 embedding dequantization on both TP1 and TP2 shards against FP32 reference.
    lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32)
    lo = lut[(emb_u8 & 0x0F).to(torch.int64)]
    hi = lut[((emb_u8 >> 4) & 0x0F).to(torch.int64)]
    ref_emb = (
        torch.stack((lo, hi), dim=-1).view(vocab, hidden // 16, 16)
        * (emb_scale.float() * float(emb_scale2.item())).unsqueeze(-1)
    ).reshape(vocab, hidden).to(torch.bfloat16)

    emb_tp1 = loader.load_embedding(tiny_cfg, TensorParallelShard(0, 1))
    assert emb_tp1.dtype == torch.bfloat16 and torch.equal(emb_tp1, ref_emb)
    emb_tp2_r1 = loader.load_embedding(tiny_cfg, TensorParallelShard(1, 2))
    assert torch.equal(emb_tp2_r1, ref_emb[:, hidden // 2:])

    # Spy on pack_weight to verify values, combined scale, and row_alignment zero-padding on CPU.
    packed_calls: list[tuple[torch.Tensor, torch.Tensor, str]] = []

    def fake_pack_weight(values, scale, *, recipe=None, allocate=None, **kwargs):
        packed_calls.append((values.clone(), scale.clone(), recipe))
        return SimpleNamespace(
            values=values,
            output_scale=scale.reshape(1),
            in_features=values.shape[1],
            padded_in_features=values.shape[1],
            out_features=values.shape[0],
        )

    monkeypatch.setattr(blockscaled, "pack_weight", fake_pack_weight)

    # TP1: exact width (192 -> 192, no padding rows).
    first1, last1, width1 = tiny_cfg.vocabulary_partition(TensorParallelShard(0, 1))
    assert (first1, last1, width1) == (0, 192, 192)
    head_tp1 = loader.load_head(first1, last1, width1, online_mxfp8=False)
    assert isinstance(head_tp1, TensorFP8Weight)
    assert head_tp1.out_features == 192
    assert torch.equal(head_tp1.packed.values.view(torch.uint8), head_fp8.view(torch.uint8))
    assert torch.allclose(head_tp1.packed.output_scale, (head_w_scale * head_i_scale).reshape(1))
    assert torch.allclose(head_tp1.input_scale, head_i_scale)

    # TP2 rank 1: 64 real rows padded to width=128 via row_alignment=128, tail rows zero-filled.
    first2, last2, width2 = tiny_cfg.vocabulary_partition(TensorParallelShard(1, 2))
    assert (first2, last2, width2) == (128, 192, 128)
    head_tp2_r1 = loader.load_head(first2, last2, width2, online_mxfp8=False)
    assert isinstance(head_tp2_r1, TensorFP8Weight)
    assert head_tp2_r1.out_features == 128
    assert torch.equal(head_tp2_r1.packed.values[:64].view(torch.uint8), head_fp8[128:192].view(torch.uint8))
    assert int(head_tp2_r1.packed.values[64:].view(torch.uint8).sum().item()) == 0

    with pytest.raises(ValueError, match="already quantized"):
        loader.load_head(first1, last1, width1, online_mxfp8=True)
    with pytest.raises(ValueError, match="row_alignment must be a positive integer"):
        loader._load_tensor_fp8_group(("lm_head",), row_ranges=((0, 192),), row_alignment=0)


def test_draft_head_quantization_parameters_and_wiring_cpu(tmp_path, monkeypatch):
    from b12x.gemm.blockscaled import NVFP4LinearWeight
    from hyperflare_recipes.components import vocabulary as vocab_mod
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
    from hyperflare_recipes.recipes.muse_glimmer import dflash as glimmer_dflash
    from hyperflare_recipes.recipes.muse_glimmer.recipe import _draft_head_bytes

    base_cp = RECIPE.checkpoints[0]
    r3_dir = tmp_path / "r3"
    r3_dir.mkdir()
    (r3_dir / "config.json").write_text(
        json.dumps(_base_config(mixed_qad=True, embed_mode="nvfp4", lm_head_mode="fp8", kv_algo="FP8"))
    )
    r3_cp = inspect_replacement(r3_dir, base_cp)
    assert r3_cp.lm_head_format == "fp8"

    r2_dir = tmp_path / "r2"
    r2_dir.mkdir()
    (r2_dir / "config.json").write_text(
        json.dumps(_base_config(mixed_qad=True, embed_mode="bf16", lm_head_mode="bf16", kv_algo="FP8"))
    )
    r2_cp = inspect_replacement(r2_dir, base_cp)
    assert r2_cp.lm_head_format == "bf16"

    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    (meta_dir / "config.json").write_text(
        json.dumps(_base_config(mixed_qad=False, embed_mode="w4a16", lm_head_mode="w4a16", kv_algo=None))
    )
    meta_cp = inspect_replacement(meta_dir, base_cp)
    assert meta_cp.lm_head_format == "w4a16_nvfp4"

    params_nvfp4 = replace(
        RECIPE.parameters,
        draft_quantization=replace(RECIPE.parameters.draft_quantization, draft_head_quantization="nvfp4"),
    )
    params_mxfp8 = replace(
        RECIPE.parameters,
        draft_quantization=replace(RECIPE.parameters.draft_quantization, draft_head_quantization="mxfp8"),
    )

    # Round 3 (FP8 lm_head) accepts --draft-head-quantization nvfp4 and rejects mxfp8.
    params_nvfp4.validate(ParameterContext(recipe=RECIPE, checkpoint=r3_cp, world_size=2, root=params_nvfp4))
    with pytest.raises(UsageError, match="--draft-head-quantization mxfp8 requires"):
        params_mxfp8.validate(ParameterContext(recipe=RECIPE, checkpoint=r3_cp, world_size=2, root=params_mxfp8))

    # Meta checkpoint (W4A16_NVFP4 lm_head) rejects redundant nvfp4 draft head.
    with pytest.raises(UsageError, match="already W4A16_NVFP4"):
        params_nvfp4.validate(ParameterContext(recipe=RECIPE, checkpoint=meta_cp, world_size=2, root=params_nvfp4))

    # Round 2 (BF16 lm_head) accepts nvfp4 with or without --online-mxfp8, and rejects mxfp8 + --online-mxfp8.
    params_mxfp8.validate(ParameterContext(recipe=RECIPE, checkpoint=r2_cp, world_size=2, root=params_mxfp8))
    params_online_nvfp4 = replace(
        params_nvfp4,
        online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True),
    )
    params_online_nvfp4.validate(ParameterContext(recipe=RECIPE, checkpoint=r2_cp, world_size=2, root=params_online_nvfp4))
    params_online_mxfp8 = replace(
        params_mxfp8,
        online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True),
    )
    with pytest.raises(UsageError, match="redundant with --online-mxfp8"):
        params_online_mxfp8.validate(ParameterContext(recipe=RECIPE, checkpoint=r2_cp, world_size=2, root=params_online_mxfp8))

    # Speculation=None rejects --draft-head-quantization.
    params_no_spec = replace(params_nvfp4, speculation=None)
    with pytest.raises(UsageError, match="positive learned draft depth"):
        params_no_spec.validate(ParameterContext(recipe=RECIPE, checkpoint=r3_cp, world_size=2, root=params_no_spec))

    # Verify adjust_weights_bytes accounts for the exact per-rank NVFP4 and MXFP8 draft head footprint
    # and composes cleanly with --draft-body-quantization nvfp4.
    params_both = replace(
        params_nvfp4,
        draft_quantization=replace(params_nvfp4.draft_quantization, draft_body_quantization="nvfp4"),
    )
    params_body_only = replace(
        RECIPE.parameters,
        draft_quantization=replace(RECIPE.parameters.draft_quantization, draft_body_quantization="nvfp4"),
    )
    for world in (1, 2):
        base_bytes = RECIPE.weights_bytes(r3_cp, world, RECIPE.parameters)
        nvfp4_bytes = RECIPE.weights_bytes(r3_cp, world, params_nvfp4)
        assert nvfp4_bytes == base_bytes + _draft_head_bytes("nvfp4", world)
        body_bytes = RECIPE.weights_bytes(r3_cp, world, params_body_only)
        both_bytes = RECIPE.weights_bytes(r3_cp, world, params_both)
        assert both_bytes == body_bytes + _draft_head_bytes("nvfp4", world)
        r2_base_bytes = RECIPE.weights_bytes(r2_cp, world, RECIPE.parameters)
        mxfp8_bytes = RECIPE.weights_bytes(r2_cp, world, params_mxfp8)
        assert mxfp8_bytes == r2_base_bytes + _draft_head_bytes("mxfp8", world)

    # Verify SpeculativePreparation threads weights.draft_head + "a16" while keeping weights.head untouched.
    seen_dflash: list[tuple[object, str | None]] = []

    def fake_dflash_init(self, *args, **kwargs):
        seen_dflash.append((kwargs.get("head"), kwargs.get("head_activation_mode")))

    monkeypatch.setattr(glimmer_dflash.DFlash2Preparation, "__init__", fake_dflash_init)
    fp8_head = TensorFP8Weight(packed=object(), input_scale=torch.ones((), dtype=torch.float32))
    nvfp4_head = NVFP4LinearWeight.__new__(NVFP4LinearWeight)
    object.__setattr__(nvfp4_head, "activation_global_scale", None)

    w_with_draft = SimpleNamespace(
        embedding=None, head=fp8_head, draft_head=nvfp4_head, config=SimpleNamespace(vocabulary=202048)
    )
    w_without_draft = SimpleNamespace(
        embedding=None, head=fp8_head, draft_head=None, config=SimpleNamespace(vocabulary=202048)
    )
    glimmer_dflash.SpeculativePreparation(w_with_draft, None, None, None, None, embedding_runtime=None)
    glimmer_dflash.SpeculativePreparation(w_without_draft, None, None, None, None, embedding_runtime=None)
    assert seen_dflash == [(nvfp4_head, "a16"), (fp8_head, "auto")]

    # Verify load_head_pair forwards norm_channel_importance(draft_norm) to nvfp4_draft_projection for FP8 head.
    captured: dict[str, object] = {}

    def fake_nvfp4_proj(weight, *, rows_per_chunk=1024, channel_importance=None):
        captured["weight"] = weight
        captured["channel_importance"] = channel_importance
        return nvfp4_head

    monkeypatch.setattr(vocab_mod, "nvfp4_draft_projection", fake_nvfp4_proj)
    monkeypatch.setattr(vocab_mod, "nvfp4_draft_head", fake_nvfp4_proj)
    loader = GlimmerLoader.__new__(GlimmerLoader)
    loader.__dict__["quantization"] = {"lm_head": {"quant_algo": "FP8"}}
    loader._sources = {"lm_head.weight_scale": torch.ones(())}
    loader.load_linear_group = lambda *args, **kwargs: fp8_head
    draft_norm = torch.full((128,), 2.0, dtype=torch.bfloat16)
    draft_norm[7] = 8.0
    head_out, draft_out = loader.load_head_pair(
        0, 192, 192, online_mxfp8=False, draft_head_quantization="nvfp4", draft_norm=draft_norm
    )
    assert head_out is fp8_head and draft_out is nvfp4_head
    assert captured["weight"] is fp8_head
    torch.testing.assert_close(captured["channel_importance"], vocab_mod.norm_channel_importance(draft_norm))

    # Verify BF16 head paths: (a) draft_head_quantization="mxfp8" keeps target BF16 untouched,
    # and (b) online_mxfp8=True + draft_head_quantization="nvfp4" quantizes draft directly from BF16.
    bf16_raw = torch.randn((192, 128), dtype=torch.bfloat16)
    fake_mxfp8_draft = SimpleNamespace(tag="mxfp8_draft_head")
    fake_mxfp8_target = SimpleNamespace(tag="mxfp8_target_head")
    draft_mxfp8_calls: list[torch.Tensor] = []
    target_mxfp8_calls: list[tuple[torch.Tensor, bool]] = []

    monkeypatch.setattr(
        vocab_mod,
        "mxfp8_draft_head",
        lambda tensor, **_kw: (draft_mxfp8_calls.append(tensor), fake_mxfp8_draft)[1],
    )
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.muse_glimmer.weights.quantize_bf16_linear_as_mxfp8",
        lambda tensor, *, retain_scale_rows=True, **_kw: (
            target_mxfp8_calls.append((tensor, retain_scale_rows)),
            fake_mxfp8_target,
        )[1],
    )
    bf16_loader = GlimmerLoader.__new__(GlimmerLoader)
    bf16_loader.__dict__["quantization"] = {}
    bf16_loader.linear_format = lambda _prefix: "bfloat16"
    bf16_loader.load_padded_tensor = lambda *_a, **_kw: bf16_raw

    h_bf16, d_mxfp8 = bf16_loader.load_head_pair(
        0, 192, 192, online_mxfp8=False, draft_head_quantization="mxfp8"
    )
    assert h_bf16 is bf16_raw and d_mxfp8 is fake_mxfp8_draft
    assert len(draft_mxfp8_calls) == 1 and draft_mxfp8_calls[0] is bf16_raw
    assert target_mxfp8_calls == []

    captured.clear()
    h_online, d_nvfp4 = bf16_loader.load_head_pair(
        0, 192, 192, online_mxfp8=True, draft_head_quantization="nvfp4", draft_norm=draft_norm
    )
    assert h_online is fake_mxfp8_target and d_nvfp4 is nvfp4_head
    assert target_mxfp8_calls == [(bf16_raw, False)]
    assert captured["weight"] is bf16_raw
    torch.testing.assert_close(captured["channel_importance"], vocab_mod.norm_channel_importance(draft_norm))


def test_stage_and_commit_window_calibrated_fp8_scales_cpu():
    window = 4
    heads, dim = 1, 8
    scale = torch.tensor([0.05], dtype=torch.float32)

    hist_raw = torch.tensor([[[1.5, -2.0, 0.25, 3.0, -4.0, 0.5, 2.5, -1.0]],
                             [[-1.5, 2.5, 1.0, -0.5, 3.5, -2.5, 0.75, 4.0]]], dtype=torch.bfloat16)
    history = torch.zeros((2, window, heads, dim), dtype=torch.float8_e4m3fn)
    commit_window(history, hist_raw, torch.tensor(1, dtype=torch.int64), torch.tensor(0), torch.tensor(2), scale=scale)

    expected_hist = (hist_raw.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(history[1, :2], expected_hist)

    new_vals = torch.tensor([[[5.0, -6.0, 0.1, 10.0, -12.0, 1.25, -3.5, 8.0]],
                             [[-7.5, 9.0, 2.0, -11.0, 6.5, -0.25, 4.5, -9.5]]], dtype=torch.bfloat16)
    output = torch.zeros((1, 8, heads, dim), dtype=torch.float8_e4m3fn)
    meta = SimpleNamespace(
        starts=torch.tensor([2], dtype=torch.int64),
        lengths=torch.tensor([2], dtype=torch.int64),
        state_rows=torch.tensor([1], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int64),
    )
    stage_windows(history, new_vals, output, meta, scale=scale)
    assert torch.equal(output[0, :2], expected_hist)
    expected_new = (new_vals.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(output[0, 2:4], expected_new)
    reconstructed = output[0, :4].float() * scale.float()
    reference = torch.cat([hist_raw, new_vals], dim=0).float()
    assert torch.allclose(reconstructed, reference, rtol=0.08, atol=0.1)

    commit_window(history, new_vals, torch.tensor(1, dtype=torch.int64), torch.tensor(2), torch.tensor(2), scale=scale)
    assert torch.equal(history[1, :2], expected_hist)
    assert torch.equal(history[1, 2:4], expected_new)

    # Verify BF16 history/output ignores scale cleanly.
    bf16_hist = torch.zeros((2, window, heads, dim), dtype=torch.bfloat16)
    commit_window(bf16_hist, hist_raw, torch.tensor(1, dtype=torch.int64), torch.tensor(0), torch.tensor(2), scale=scale)
    assert torch.equal(bf16_hist[1, :2], hist_raw)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_el8_loader_and_kv_scales_cuda(tmp_path):
    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    device = torch.device("cuda:0")
    vocab, hidden, inter = 256, 256, 256
    q_w = torch.randn((256, hidden), dtype=torch.bfloat16, device=device) * 0.1
    k_w = torch.randn((128, hidden), dtype=torch.bfloat16, device=device) * 0.1
    v_w = torch.randn((128, hidden), dtype=torch.bfloat16, device=device) * 0.1
    g_w = torch.randn((256, hidden), dtype=torch.bfloat16, device=device) * 0.1
    o_w = torch.randn((hidden, 256), dtype=torch.bfloat16, device=device) * 0.1

    tensors: dict[str, torch.Tensor] = {}
    embed_w = torch.randn((vocab, hidden), dtype=torch.bfloat16)
    head_w = torch.randn((vocab, hidden), dtype=torch.bfloat16)
    tensors[f"{PREFIX}.embed_tokens.weight"] = embed_w
    tensors["lm_head.weight"] = head_w
    tensors[f"{PREFIX}.norm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)

    base = f"{PREFIX}.layers.0"
    for name, mat in (("q", q_w), ("k", k_w), ("v", v_w), ("gate", g_w), ("o", o_w)):
        qblock = quantize_mxfp8_rows_torch(mat)
        tensors[f"{base}.self_attn.{name}_proj.weight"] = qblock.values.cpu()
        tensors[f"{base}.self_attn.{name}_proj.weight_scale_inv"] = (
            qblock.scale_rows.view(torch.uint8).reshape(mat.shape[0], hidden // 32).cpu()
        )

    tensors[f"{base}.self_attn.k_scale"] = torch.tensor(0.0625, dtype=torch.float32)
    tensors[f"{base}.self_attn.v_scale"] = torch.tensor(0.125, dtype=torch.float32)
    for ln in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
        tensors[f"{base}.{ln}_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
    for role, shape in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
        tensors[f"{base}.mlp.{role}_proj.weight"] = torch.zeros((shape[0], shape[1] // 2), dtype=torch.uint8)
        tensors[f"{base}.mlp.{role}_proj.weight_scale"] = torch.ones((shape[0], shape[1] // 16), dtype=torch.float8_e4m3fn)
        tensors[f"{base}.mlp.{role}_proj.weight_scale_2"] = torch.tensor(1.0, dtype=torch.float32)
        tensors[f"{base}.mlp.{role}_proj.input_scale"] = torch.tensor(1.0, dtype=torch.float32)

    save_file(tensors, str(tmp_path / "model.safetensors"))
    qlayers = {
        f"{base}.self_attn.{r}_proj": {"quant_algo": "MXFP8", "group_size": 32}
        for r in ("q", "k", "v", "gate", "o")
    }
    for r in ("gate", "up", "down"):
        qlayers[f"{base}.mlp.{r}_proj"] = {"quant_algo": "NVFP4", "group_size": 16}
    (tmp_path / "config.json").write_text(json.dumps({
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": qlayers,
        }
    }))

    tiny_cfg = ModelConfig(
        text={
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "num_hidden_layers": 1,
            "vocab_size": vocab,
            "sliding_window": 4,
            "layer_types": ["sliding_attention"],
            "layer_rope_theta": [500000.0],
        },
        quantization=qlayers,
        kv_cache_quant_algo="FP8",
    )
    manifest = inspect_indexed_checkpoint(tmp_path)
    shard = TensorParallelShard(0, 1)
    with GlimmerLoader(manifest, device, prefixes=(PREFIX + ".", "lm_head.")) as loader:
        emb = loader.load_embedding(tiny_cfg, shard)
        assert emb.dtype == torch.bfloat16 and torch.equal(emb.cpu(), embed_w)

        head_bf16 = loader.load_head(0, vocab, vocab, online_mxfp8=False)
        assert isinstance(head_bf16, torch.Tensor) and head_bf16.dtype == torch.bfloat16
        assert torch.equal(head_bf16.cpu(), head_w)
        assert projection_activation_mode(head_bf16) == "auto"

        head_mxfp8 = loader.load_head(0, vocab, vocab, online_mxfp8=True)
        assert isinstance(head_mxfp8, MXFP8LinearWeight)
        assert head_mxfp8.out_features == vocab
        assert projection_activation_mode(head_mxfp8) == "auto"

        layer = loader.load_layer(0, tiny_cfg, shard)
        assert isinstance(layer.qkv, MXFP8LinearWeight)
        assert isinstance(layer.output, MXFP8LinearWeight)
        assert isinstance(layer.mlp_gate_up, NVFP4LinearWeight)
        assert projection_activation_mode(layer.qkv) == "auto"
        assert projection_activation_mode(layer.output) == "auto"
        assert layer.k_scale is not None and torch.allclose(layer.k_scale.cpu(), torch.tensor([0.0625]))
        assert layer.v_scale is not None and torch.allclose(layer.v_scale.cpu(), torch.tensor([0.125]))

    # Verify calibrated FP8 SWA stage_windows + commit_window parity under CUDA & torch.compile(fullgraph=True).
    scale = torch.tensor([0.05], dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(0)
    hist_raw = torch.randn((2, 1, 128), dtype=torch.bfloat16, device=device, generator=gen) * 4.0
    new_vals = torch.randn((2, 1, 128), dtype=torch.bfloat16, device=device, generator=gen) * 4.0
    history = torch.zeros((2, 4, 1, 128), dtype=torch.float8_e4m3fn, device=device)
    output = torch.zeros((1, 8, 1, 128), dtype=torch.float8_e4m3fn, device=device)
    meta = SimpleNamespace(
        starts=torch.tensor([2], dtype=torch.int64, device=device),
        lengths=torch.tensor([2], dtype=torch.int64, device=device),
        state_rows=torch.tensor([1], dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int64, device=device),
    )

    @torch.compile(fullgraph=True)
    def run_swa_step(h, v_init, v_new, out, row, start0, len0, s):
        commit_window(h, v_init, row, start0, len0, scale=s)
        stage_windows(h, v_new, out, meta, scale=s)
        return out

    staged = run_swa_step(
        history,
        hist_raw,
        new_vals,
        output,
        torch.tensor(1, dtype=torch.int64, device=device),
        torch.tensor(0, dtype=torch.int64, device=device),
        torch.tensor(2, dtype=torch.int64, device=device),
        scale,
    )
    reconstructed = staged[0, :4].float() * scale.float()
    reference = torch.cat([hist_raw, new_vals], dim=0).float()
    assert torch.allclose(reconstructed, reference, rtol=0.1, atol=0.15)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
@torch.no_grad()
def test_round3_nvfp4_embed_and_tensor_fp8_head_cuda(tmp_path):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight
    from hyperflare_recipes.recipes.muse_glimmer.weights import _FP4_E2M1_TABLE

    device = torch.device("cuda:0")
    # 192 % 64 == 0 and 192 % 128 == 64 (mirrors vocab_size=202048 and TP2 rank-1 tail padding).
    vocab, hidden = 192, 256
    torch.manual_seed(11)
    emb_u8 = torch.randint(0, 256, (vocab, hidden // 2), dtype=torch.uint8)
    emb_scale = (torch.rand((vocab, hidden // 16)) * 2.0 + 0.5).to(torch.float8_e4m3fn)
    emb_scale2 = torch.tensor(0.00107, dtype=torch.float32)

    head_fp8 = (torch.randn((vocab, hidden)) * 0.5).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
    head_w_scale = torch.tensor(0.00488, dtype=torch.float32)
    head_i_scale = torch.tensor(0.145, dtype=torch.float32)

    save_file(
        {
            f"{PREFIX}.embed_tokens.weight": emb_u8,
            f"{PREFIX}.embed_tokens.weight_scale": emb_scale,
            f"{PREFIX}.embed_tokens.weight_scale_2": emb_scale2,
            "lm_head.weight": head_fp8,
            "lm_head.weight_scale": head_w_scale,
            "lm_head.input_scale": head_i_scale,
        },
        str(tmp_path / "model.safetensors"),
    )
    qlayers = {
        f"{PREFIX}.embed_tokens": {"quant_algo": "NVFP4", "group_size": 16},
        "lm_head": {"quant_algo": "FP8"},
    }
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "MIXED_PRECISION",
                    "kv_cache_quant_algo": "FP8",
                    "quantized_layers": qlayers,
                }
            }
        )
    )
    tiny_cfg = ModelConfig(
        text={"hidden_size": hidden, "vocab_size": vocab},
        quantization=qlayers,
        kv_cache_quant_algo="FP8",
    )
    manifest = inspect_indexed_checkpoint(tmp_path)

    lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32)
    lo = lut[(emb_u8 & 0x0F).to(torch.int64)]
    hi = lut[((emb_u8 >> 4) & 0x0F).to(torch.int64)]
    ref_emb = (
        torch.stack((lo, hi), dim=-1).view(vocab, hidden // 16, 16)
        * (emb_scale.float() * float(emb_scale2.item())).unsqueeze(-1)
    ).reshape(vocab, hidden).to(torch.bfloat16)

    with GlimmerLoader(manifest, device, prefixes=(PREFIX + ".", "lm_head.")) as loader:
        emb = loader.load_embedding(tiny_cfg, TensorParallelShard(0, 1))
        assert emb.dtype == torch.bfloat16 and torch.equal(emb.cpu(), ref_emb)

        first1, last1, width1 = tiny_cfg.vocabulary_partition(TensorParallelShard(0, 1))
        head_tp1 = loader.load_head(first1, last1, width1, online_mxfp8=False)
        assert isinstance(head_tp1, TensorFP8Weight)
        assert head_tp1.out_features == width1 == 192
        assert projection_activation_mode(head_tp1) == "auto"

        first2, last2, width2 = tiny_cfg.vocabulary_partition(TensorParallelShard(1, 2))
        head_tp2_r1 = loader.load_head(first2, last2, width2, online_mxfp8=False)
        assert isinstance(head_tp2_r1, TensorFP8Weight)
        assert head_tp2_r1.out_features == width2 == 128
        assert int(head_tp2_r1.packed.values[64:].cpu().view(torch.uint8).sum().item()) == 0

    # Verify numerical parity and CUDA-graph replay for rows < 128 (b12x blockscaled.mm) and rows >= 128 (scaled_mm).
    tp2_r1_ref = torch.cat([head_fp8[128:192], torch.zeros((64, hidden), dtype=torch.float8_e4m3fn)], dim=0)
    for rows, head_w, ref_slice in (
        (4, head_tp1, head_fp8),
        (128, head_tp1, head_fp8),
        (4, head_tp2_r1, tp2_r1_ref),
        (128, head_tp2_r1, tp2_r1_ref),
    ):
        x = (torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 2.0).contiguous()
        out = torch.full((rows, head_w.out_features), float("nan"), dtype=torch.bfloat16, device=device)
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            proj = TensorFP8Projection(
                x, head_w, out, session=session, name=f"test_r3_head_{rows}_{head_w.out_features}"
            )
            assert proj.use_scaled_mm == (rows >= 128)
            proj(x)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                proj(x)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
        x_q = (x.float() / head_i_scale.to(device)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        ref = (x_q.float() @ ref_slice.to(device).float().t()) * (float(head_w_scale.item()) * float(head_i_scale.item()))
        assert torch.isfinite(out).all()
        assert torch.allclose(out.float(), ref, rtol=0.05, atol=0.05)
        if head_w is head_tp2_r1:
            assert torch.equal(out[:, 64:], torch.zeros_like(out[:, 64:]))


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
@torch.no_grad()
def test_round3_nvfp4_draft_head_from_tensor_fp8_cuda(tmp_path):
    from b12x.gemm.blockscaled import NVFP4LinearWeight
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight

    device = torch.device("cuda:0")
    vocab, hidden = 192, 256
    torch.manual_seed(23)
    head_fp8 = (torch.randn((vocab, hidden)) * 0.6).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
    head_w_scale = torch.tensor(0.00488, dtype=torch.float32)
    head_i_scale = torch.tensor(0.145, dtype=torch.float32)

    save_file(
        {
            "lm_head.weight": head_fp8,
            "lm_head.weight_scale": head_w_scale,
            "lm_head.input_scale": head_i_scale,
        },
        str(tmp_path / "model.safetensors"),
    )
    qlayers = {"lm_head": {"quant_algo": "FP8"}}
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "MIXED_PRECISION",
                    "kv_cache_quant_algo": "FP8",
                    "quantized_layers": qlayers,
                }
            }
        )
    )
    tiny_cfg = ModelConfig(
        text={"hidden_size": hidden, "vocab_size": vocab},
        quantization=qlayers,
        kv_cache_quant_algo="FP8",
    )
    draft_norm = torch.full((hidden,), 2.0, dtype=torch.bfloat16, device=device)
    draft_norm[[3, 19, 65, 131]] = 10.0

    manifest = inspect_indexed_checkpoint(tmp_path)
    with GlimmerLoader(manifest, device, prefixes=("lm_head.",)) as loader:
        first1, last1, width1 = tiny_cfg.vocabulary_partition(TensorParallelShard(0, 1))
        head_tp1, draft_tp1 = loader.load_head_pair(
            first1, last1, width1, draft_head_quantization="nvfp4", draft_norm=draft_norm
        )
        first2, last2, width2 = tiny_cfg.vocabulary_partition(TensorParallelShard(1, 2))
        head_tp2_r1, draft_tp2_r1 = loader.load_head_pair(
            first2, last2, width2, draft_head_quantization="nvfp4", draft_norm=draft_norm
        )

    assert isinstance(head_tp1, TensorFP8Weight)
    assert isinstance(draft_tp1, NVFP4LinearWeight)
    assert draft_tp1.out_features == width1 == 192
    assert draft_tp1.activation_global_scale is None
    assert projection_activation_mode(draft_tp1) == "a16"

    assert isinstance(head_tp2_r1, TensorFP8Weight)
    assert isinstance(draft_tp2_r1, NVFP4LinearWeight)
    assert draft_tp2_r1.out_features == width2 == 128
    assert draft_tp2_r1.activation_global_scale is None

    for draft_w, ref_slice, is_tp2_r1 in (
        (draft_tp1, head_fp8, False),
        (draft_tp2_r1, torch.cat([head_fp8[128:192], torch.zeros((64, hidden), dtype=torch.float8_e4m3fn)], dim=0), True),
    ):
        rows = 16
        x = (torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 1.5).contiguous()
        out = torch.full((rows, draft_w.out_features), float("nan"), dtype=torch.bfloat16, device=device)
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            proj = QuantizedProjection(
                x, draft_w, out, session=session, name=f"test_r3_draft_nvfp4_{draft_w.out_features}", activation_mode="a16"
            )
            proj(x)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                proj(x)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
        ref = (x.float() @ (ref_slice.to(device).float() * float(head_w_scale.item())).t())
        assert torch.isfinite(out).all()
        cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
        assert cos > 0.99, f"expected NVFP4 draft head cosine > 0.99, got {cos:.4f}"
        if is_tp2_r1:
            assert torch.equal(out[:, 64:], torch.zeros_like(out[:, 64:]))


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
@torch.no_grad()
def test_bf16_head_draft_quantization_mxfp8_and_online_nvfp4_cuda(tmp_path):
    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.linear import QuantizedProjection

    device = torch.device("cuda:0")
    vocab, hidden = 192, 256
    torch.manual_seed(29)
    head_bf16 = (torch.randn((vocab, hidden), dtype=torch.bfloat16) * 0.25).contiguous()
    save_file({"lm_head.weight": head_bf16}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {},
                }
            }
        )
    )
    draft_norm = torch.full((hidden,), 2.0, dtype=torch.bfloat16, device=device)
    draft_norm[[5, 31, 97, 149]] = 8.0
    manifest = inspect_indexed_checkpoint(tmp_path)

    with GlimmerLoader(manifest, device, prefixes=("lm_head.",)) as loader:
        target_bf16, draft_mxfp8 = loader.load_head_pair(
            0, vocab, vocab, online_mxfp8=False, draft_head_quantization="mxfp8"
        )
        target_mxfp8, draft_nvfp4 = loader.load_head_pair(
            0, vocab, vocab, online_mxfp8=True, draft_head_quantization="nvfp4", draft_norm=draft_norm
        )

    assert isinstance(target_bf16, torch.Tensor) and target_bf16.dtype == torch.bfloat16
    assert torch.equal(target_bf16.cpu(), head_bf16)
    assert isinstance(draft_mxfp8, MXFP8LinearWeight)
    assert projection_activation_mode(draft_mxfp8) == "auto"

    assert isinstance(target_mxfp8, MXFP8LinearWeight)
    assert isinstance(draft_nvfp4, NVFP4LinearWeight)
    assert draft_nvfp4.activation_global_scale is None
    assert projection_activation_mode(draft_nvfp4) == "a16"

    x = (torch.randn((16, hidden), dtype=torch.bfloat16, device=device) * 1.5).contiguous()
    ref = x.float() @ head_bf16.to(device).float().t()
    for label, weight, act_mode in (
        ("mxfp8", draft_mxfp8, "auto"),
        ("online_nvfp4", draft_nvfp4, "a16"),
    ):
        out = torch.full((16, vocab), float("nan"), dtype=torch.bfloat16, device=device)
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            proj = QuantizedProjection(
                x, weight, out, session=session, name=f"test_bf16_draft_{label}", activation_mode=act_mode
            )
            proj(x)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                proj(x)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
        assert cos > 0.99, f"expected {label} draft head cosine > 0.99, got {cos:.4f}"
