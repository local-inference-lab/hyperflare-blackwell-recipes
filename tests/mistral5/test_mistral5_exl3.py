# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and GPU integration tests for Mistral 5 Hugging Face NemoChonk + EXL3 MUL1 support."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.checkpoint import CheckpointError
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from safetensors.torch import save_file

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.exl3 import (
    EXL3_MUL1_SENTINEL,
    Mistral5Exl3Bytes,
    dequantize_mul1_linear,
    estimate_mistral5_exl3_bytes,
    hadamard_128_matrix,
    is_exl3_quantization,
    is_hf_nemochonk_config,
    mistral5_config_dict_from_hf,
    mul1_codebook_lut,
    validate_hf_checkpoint_inventory,
    validate_mistral5_exl3_quantization,
)
from hyperflare_recipes.recipes.mistral5.recipe import (
    RECIPE,
    Mistral5Exl3Checkpoint,
    Mistral5Parameters,
)
from hyperflare_recipes.recipes.mistral5.vision import (
    VISION_WEIGHT_PREFIXES,
    PixtralVisionSpec,
    PixtralVisionWeights,
)
from hyperflare_recipes.recipes.mistral5.weights import (
    Mistral5Weights,
    inspect_mistral5_checkpoint,
    validate_checkpoint_inventory,
)


def _sample_hf_nemochonk_config(*, tiny: bool = False) -> dict:
    if tiny:
        pattern = "M-*E"
        text = {
            "vocab_size": 512,
            "hidden_size": 256,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": False,
            "unemb_logits_in_fp32": True,
            "hybrid_layer_pattern": pattern,
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp_n_qk_heads": 4,
            "gdp_n_v_heads": 4,
            "gdp_qk_head_dim": 128,
            "gdp_v_head_dim": 64,
            "gdp_conv_kernel_size": 4,
            "gdp_num_householder": 2,
            "gdp_decay_lower_bound": None,
            "dsa_topk": 64,
            "dsa_n_heads": 2,
            "dsa_head_dim": 128,
            "dsa_norm_eps": 1e-6,
            "moe_num_experts": 6,
            "moe_num_experts_per_tok": 2,
            "moe_routed_scale": 3.16,
            "moe_expert_hidden_dim": 256,
            "moe_num_shared_experts": 1,
            "moe_expert_latent_dim": 128,
            "moe_expert_latent_rms_norm": True,
            "moe_shortcut_pos1": True,
            "moe_router_bias_space": "score",
            "wide_residual_num_streams": 3,
            "wide_residual_max_forget": 0.1,
            "mtp_num_hidden_layers": 1,
            "mtp_depth": 3,
            "mtp_is_moe": True,
            "mtp_shortcut_moe": True,
            "mtp_norm_strategy": "megatron",
            "mtp_dsa_topk": 64,
            "mtp_dsa_n_heads": 2,
            "mtp_dsa_head_dim": 128,
            "mtp_dsa_norm_eps": 1e-6,
        }
        vision = {
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_channels": 3,
            "image_size": 28,
            "patch_size": 14,
            "rope_theta": 10000.0,
        }
    else:
        pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        text = {
            "vocab_size": 262144,
            "hidden_size": 3072,
            "intermediate_size": 12288,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": False,
            "unemb_logits_in_fp32": True,
            "hybrid_layer_pattern": pattern,
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp_n_qk_heads": 24,
            "gdp_n_v_heads": 24,
            "gdp_qk_head_dim": 128,
            "gdp_v_head_dim": 64,
            "gdp_conv_kernel_size": 4,
            "gdp_num_householder": 3,
            "gdp_decay_lower_bound": None,
            "dsa_topk": 2048,
            "dsa_n_heads": 4,
            "dsa_head_dim": 128,
            "dsa_norm_eps": 1e-6,
            "moe_num_experts": 512,
            "moe_num_experts_per_tok": 10,
            "moe_routed_scale": 3.16,
            "moe_expert_hidden_dim": 4096,
            "moe_num_shared_experts": 1,
            "moe_expert_latent_dim": 768,
            "moe_expert_latent_rms_norm": True,
            "moe_shortcut_pos1": True,
            "moe_router_bias_space": "score",
            "wide_residual_num_streams": 3,
            "wide_residual_max_forget": 0.1,
            "mtp_num_hidden_layers": 1,
            "mtp_depth": 3,
            "mtp_is_moe": True,
            "mtp_shortcut_moe": True,
            "mtp_norm_strategy": "megatron",
            "mtp_dsa_topk": 2048,
            "mtp_dsa_n_heads": 4,
            "mtp_dsa_head_dim": 128,
            "mtp_dsa_norm_eps": 1e-6,
        }
        vision = {
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "num_channels": 3,
            "image_size": 1540,
            "patch_size": 14,
            "rope_theta": 10000.0,
        }

    return {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "model_type": "nemochonk",
        "hidden_size": text["hidden_size"],
        "vocab_size": text["vocab_size"],
        "num_hidden_layers": text["num_hidden_layers"],
        "max_position_embeddings": text["max_position_embeddings"],
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "spatial_merge_size": 2,
        "projector_hidden_act": "gelu_pytorch_tanh",
        "add_pre_mm_projector_layer_norm": True,
        "adapter_bias": False,
        "tie_word_embeddings": False,
        "text_config": text,
        "vision_config": vision,
        "quantization_config": {
            "quant_method": "exl3",
            "version": "1.7.5",
            "bits": 2,
            "bpw": 2.1833,
            "head_bits": 6,
            "out_scales": "auto",
            "codebook": "mul1",
            "vision_bits": 6,
            "mtp_bits": 2,
        },
    }


def _make_exl3_tensors(
    prefix: str, out_dim: int, in_dim: int, bits: float, *, seed: int
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    half_bits = int(round(bits * 2))
    tile_i16 = 8 * half_bits
    trellis = torch.randint(
        -32768, 32767, (in_dim // 16, out_dim // 16, tile_i16), generator=g, dtype=torch.int16
    )
    suh = (torch.randn((in_dim,), generator=g) * 0.2 + 0.5).to(torch.float16)
    svh = (torch.randn((out_dim,), generator=g) * 0.2 + 0.5).to(torch.float16)
    mul1 = torch.tensor([int(EXL3_MUL1_SENTINEL) - (1 << 32)], dtype=torch.int32)
    return {
        f"{prefix}.trellis": trellis,
        f"{prefix}.suh": suh,
        f"{prefix}.svh": svh,
        f"{prefix}.mul1": mul1,
    }


def _write_tiny_hf_exl3_snapshot(root: Path, *, mixed_bits: tuple[int | float, ...] = (2, 2.5, 3)) -> Path:
    raw = _sample_hf_nemochonk_config(tiny=True)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    cfg = Mistral5Config.load(root)

    g = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": torch.randn(
            (cfg.vocab_size, cfg.dim), generator=g, dtype=torch.bfloat16
        )
        * 0.05,
        "model.language_model.norm.weight": torch.ones((cfg.dim,), dtype=torch.bfloat16),
        "model.language_model.wide_residual_readout.read_logit": torch.zeros((3,), dtype=torch.bfloat16),
    }
    tensors.update(_make_exl3_tensors("lm_head", cfg.vocab_size, cfg.dim, 4, seed=10))

    # Block 0: GDP + Dense FFN
    b0 = "model.language_model.layers.0"
    tensors[f"{b0}.attention_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    for k in ("reader.read_logit", "writer.write_logit", "writer.retention_logit"):
        tensors[f"{b0}.attention_connection.{k}"] = torch.zeros((3,), dtype=torch.bfloat16)
        tensors[f"{b0}.ffn_connection.{k}"] = torch.zeros((3,), dtype=torch.bfloat16)
    gdp = cfg.gdp
    tensors.update(_make_exl3_tensors(f"{b0}.mixer.q_proj", gdp.q_dim, cfg.dim, 3, seed=20))
    tensors.update(_make_exl3_tensors(f"{b0}.mixer.k_proj", gdp.k_dim, cfg.dim, 3, seed=21))
    tensors.update(_make_exl3_tensors(f"{b0}.mixer.v_proj", gdp.v_dim, cfg.dim, 3, seed=22))
    tensors.update(_make_exl3_tensors(f"{b0}.mixer.o_gate_proj", gdp.output_dim, cfg.dim, 3, seed=23))
    tensors.update(_make_exl3_tensors(f"{b0}.mixer.o_proj", cfg.dim, gdp.output_dim, 3, seed=24))
    tensors[f"{b0}.mixer.decay_proj.weight"] = torch.randn(
        (gdp.decay_dim, cfg.dim), generator=g, dtype=torch.float16
    ) * 0.05
    tensors[f"{b0}.mixer.beta_proj.weight"] = torch.randn(
        (gdp.beta_dim, cfg.dim), generator=g, dtype=torch.float16
    ) * 0.05
    tensors[f"{b0}.mixer.conv1d.weight"] = torch.randn(
        (gdp.conv_dim, 1, gdp.conv_kernel_size), generator=g, dtype=torch.bfloat16
    ) * 0.05
    tensors[f"{b0}.mixer.A_log"] = torch.zeros((gdp.n_v_heads,), dtype=torch.float32)
    tensors[f"{b0}.mixer.dt_bias"] = torch.ones((gdp.n_v_heads,), dtype=torch.bfloat16)
    tensors[f"{b0}.mixer.o_norm.weight"] = torch.ones((gdp.output_dim,), dtype=torch.bfloat16)
    tensors[f"{b0}.ffn_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    tensors.update(_make_exl3_tensors(f"{b0}.ffn.w1", cfg.hidden_dim, cfg.dim, 3, seed=25))
    tensors.update(_make_exl3_tensors(f"{b0}.ffn.w2", cfg.dim, cfg.hidden_dim, 3, seed=26))

    # Block 1: Sparse MQA + Shortcut Latent MoE (mixed-tier routed experts)
    b1 = "model.language_model.layers.1"
    tensors[f"{b1}.attention_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    tensors[f"{b1}.ffn_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    for k in ("reader.read_logit", "writer.write_logit", "writer.retention_logit"):
        tensors[f"{b1}.attention_connection.{k}"] = torch.zeros((3,), dtype=torch.bfloat16)
        tensors[f"{b1}.ffn_connection.{k}"] = torch.zeros((3,), dtype=torch.bfloat16)
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    tensors.update(_make_exl3_tensors(f"{b1}.mixer.q_proj", q_dim, cfg.dim, 4, seed=30))
    tensors.update(_make_exl3_tensors(f"{b1}.mixer.k_proj", kv_dim, cfg.dim, 4, seed=31))
    tensors.update(_make_exl3_tensors(f"{b1}.mixer.v_proj", kv_dim, cfg.dim, 4, seed=32))
    tensors.update(_make_exl3_tensors(f"{b1}.mixer.o_proj", cfg.dim, q_dim, 4, seed=33))
    dsa = cfg.dsa
    for nname, width in (("indexer_q_input_norm", cfg.dim), ("indexer_k_norm", dsa.head_dim)):
        tensors[f"{b1}.mixer.{nname}.weight"] = torch.ones((width,), dtype=torch.float16)
        tensors[f"{b1}.mixer.{nname}.bias"] = torch.zeros((width,), dtype=torch.float16)
    tensors[f"{b1}.mixer.indexer_wq_b.weight"] = torch.randn(
        (dsa.n_heads * dsa.head_dim, cfg.dim), generator=g, dtype=torch.float16
    ) * 0.05
    tensors[f"{b1}.mixer.indexer_wk.weight"] = torch.randn(
        (dsa.head_dim, cfg.dim), generator=g, dtype=torch.float16
    ) * 0.05
    tensors[f"{b1}.mixer.indexer_weights_proj.weight"] = torch.randn(
        (dsa.n_heads, cfg.dim), generator=g, dtype=torch.float16
    ) * 0.05

    moe = cfg.moe
    tensors[f"{b1}.ffn.shortcut_moe_reader.read_logit"] = torch.zeros((3,), dtype=torch.bfloat16)
    tensors[f"{b1}.ffn.shortcut_moe_pre_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    tensors[f"{b1}.ffn.gate.weight"] = torch.randn(
        (moe.num_experts, cfg.dim), generator=g, dtype=torch.float16
    ) * 0.1
    tensors[f"{b1}.ffn.router_biases"] = torch.zeros((moe.num_experts,), dtype=torch.float32)
    tensors.update(
        _make_exl3_tensors(f"{b1}.ffn.routed_expert_down_proj", moe.expert_latent_dim, cfg.dim, 4, seed=40)
    )
    tensors[f"{b1}.ffn.routed_expert_norm.weight"] = torch.ones(
        (moe.expert_latent_dim,), dtype=torch.bfloat16
    )
    tensors.update(
        _make_exl3_tensors(f"{b1}.ffn.routed_expert_up_proj", cfg.dim, moe.expert_latent_dim, 4, seed=41)
    )
    tensors.update(
        _make_exl3_tensors(f"{b1}.ffn.shared_w1", moe.shared_intermediate_dim, cfg.dim, 3, seed=42)
    )
    tensors.update(
        _make_exl3_tensors(f"{b1}.ffn.shared_w2", cfg.dim, moe.shared_intermediate_dim, 3, seed=43)
    )
    for e in range(moe.num_experts):
        b_w1 = mixed_bits[e % len(mixed_bits)]
        b_w2 = mixed_bits[(e + 1) % len(mixed_bits)]
        tensors.update(
            _make_exl3_tensors(
                f"{b1}.ffn.experts.{e}.w1",
                moe.expert_hidden_dim,
                moe.expert_latent_dim,
                b_w1,
                seed=100 + 2 * e,
            )
        )
        tensors.update(
            _make_exl3_tensors(
                f"{b1}.ffn.experts.{e}.w2",
                moe.expert_latent_dim,
                moe.expert_hidden_dim,
                b_w2,
                seed=101 + 2 * e,
            )
        )

    # MTP layer (uniform K2 routed experts + float dense projections matching HF EXL3 layout)
    tensors["mtp.norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    tensors["mtp.pre_fc_norm_embedding.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    tensors["mtp.pre_fc_norm_hidden.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    tensors["mtp.fc.weight"] = torch.randn((cfg.dim, 2 * cfg.dim), generator=g, dtype=torch.float16) * 0.05
    mp0 = "mtp.layers.0"
    tensors[f"{mp0}.attention_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    tensors[f"{mp0}.ffn_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    tensors[f"{mp0}.mixer.q_proj.weight"] = torch.randn((q_dim, cfg.dim), generator=g, dtype=torch.float16) * 0.05
    tensors[f"{mp0}.mixer.k_proj.weight"] = torch.randn((kv_dim, cfg.dim), generator=g, dtype=torch.float16) * 0.05
    tensors[f"{mp0}.mixer.v_proj.weight"] = torch.randn((kv_dim, cfg.dim), generator=g, dtype=torch.float16) * 0.05
    tensors[f"{mp0}.mixer.o_proj.weight"] = torch.randn((cfg.dim, q_dim), generator=g, dtype=torch.float16) * 0.05
    for nname, width in (("indexer_q_input_norm", cfg.dim), ("indexer_k_norm", dsa.head_dim)):
        tensors[f"{mp0}.mixer.{nname}.weight"] = torch.ones((width,), dtype=torch.float16)
        tensors[f"{mp0}.mixer.{nname}.bias"] = torch.zeros((width,), dtype=torch.float16)
    tensors[f"{mp0}.mixer.indexer_wq_b.weight"] = torch.randn(
        (dsa.n_heads * dsa.head_dim, cfg.dim), generator=g, dtype=torch.float16
    ) * 0.05
    tensors[f"{mp0}.mixer.indexer_wk.weight"] = torch.randn(
        (dsa.head_dim, cfg.dim), generator=g, dtype=torch.float16
    ) * 0.05
    tensors[f"{mp0}.mixer.indexer_weights_proj.weight"] = torch.randn(
        (dsa.n_heads, cfg.dim), generator=g, dtype=torch.float16
    ) * 0.05
    tensors[f"{mp0}.ffn.shortcut_moe_pre_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    tensors[f"{mp0}.ffn.gate.weight"] = torch.randn((moe.num_experts, cfg.dim), generator=g, dtype=torch.float16) * 0.1
    tensors[f"{mp0}.ffn.router_biases"] = torch.zeros((moe.num_experts,), dtype=torch.float32)
    tensors[f"{mp0}.ffn.routed_expert_down_proj.weight"] = torch.randn(
        (moe.expert_latent_dim, cfg.dim), generator=g, dtype=torch.float16
    ) * 0.05
    tensors[f"{mp0}.ffn.routed_expert_norm.weight"] = torch.ones((moe.expert_latent_dim,), dtype=torch.bfloat16)
    tensors[f"{mp0}.ffn.routed_expert_up_proj.weight"] = torch.randn(
        (cfg.dim, moe.expert_latent_dim), generator=g, dtype=torch.float16
    ) * 0.05
    tensors[f"{mp0}.ffn.shared_w1.weight"] = torch.randn(
        (moe.shared_intermediate_dim, cfg.dim), generator=g, dtype=torch.float16
    ) * 0.05
    tensors[f"{mp0}.ffn.shared_w2.weight"] = torch.randn(
        (cfg.dim, moe.shared_intermediate_dim), generator=g, dtype=torch.float16
    ) * 0.05
    for e in range(moe.num_experts):
        tensors.update(
            _make_exl3_tensors(
                f"{mp0}.ffn.experts.{e}.w1",
                moe.expert_hidden_dim,
                moe.expert_latent_dim,
                2,
                seed=200 + 2 * e,
            )
        )
        tensors.update(
            _make_exl3_tensors(
                f"{mp0}.ffn.experts.{e}.w2",
                moe.expert_latent_dim,
                moe.expert_hidden_dim,
                2,
                seed=201 + 2 * e,
            )
        )

    # Pixtral vision tower (1 layer, EXL3 projections + BF16 patch_conv/norms + FP16 patch_merger)
    v = cfg.vision
    assert v is not None
    tensors["model.vision_tower.ln_pre.weight"] = torch.ones((v.hidden_size,), dtype=torch.bfloat16)
    tensors["model.vision_tower.patch_conv.weight"] = torch.randn(
        (v.hidden_size, v.num_channels, v.patch_size, v.patch_size), generator=g, dtype=torch.bfloat16
    ) * 0.05
    tensors["model.multi_modal_projector.pre_mm_projector_norm.weight"] = torch.ones(
        (v.hidden_size,), dtype=torch.bfloat16
    )
    tensors["model.multi_modal_projector.patch_merger.weight"] = torch.randn(
        (v.hidden_size, v.hidden_size * 4), generator=g, dtype=torch.float16
    ) * 0.05
    tensors.update(
        _make_exl3_tensors("model.multi_modal_projector.w_in", cfg.dim, v.hidden_size, 6, seed=300)
    )
    tensors.update(
        _make_exl3_tensors("model.multi_modal_projector.w_out", cfg.dim, cfg.dim, 6, seed=301)
    )
    vl0 = "model.vision_tower.layers.0"
    tensors[f"{vl0}.attention_norm.weight"] = torch.ones((v.hidden_size,), dtype=torch.bfloat16)
    tensors[f"{vl0}.ffn_norm.weight"] = torch.ones((v.hidden_size,), dtype=torch.bfloat16)
    for idx_p, proj in enumerate(("q_proj", "k_proj", "v_proj", "o_proj")):
        tensors.update(
            _make_exl3_tensors(f"{vl0}.attention.{proj}", v.hidden_size, v.hidden_size, 6, seed=310 + idx_p)
        )
    tensors.update(
        _make_exl3_tensors(f"{vl0}.feed_forward.w1", v.intermediate_size, v.hidden_size, 6, seed=320)
    )
    tensors.update(
        _make_exl3_tensors(f"{vl0}.feed_forward.w2", v.hidden_size, v.intermediate_size, 6, seed=321)
    )
    tensors.update(
        _make_exl3_tensors(f"{vl0}.feed_forward.w3", v.intermediate_size, v.hidden_size, 6, seed=322)
    )

    from hyperflare_recipes.recipes.mistral5.tokenizer import _encode_token_bytes

    num_special = 16
    added_tokens = [
        {"id": idx, "content": f"<SPECIAL_{idx}>", "special": True}
        for idx in range(num_special)
    ]
    vocab: dict[str, int] = {}
    for entry in added_tokens:
        vocab[entry["content"]] = entry["id"]
    for b in range(256):
        vocab[_encode_token_bytes(bytes([b]))] = num_special + b
    for extra in range(cfg.vocab_size - (num_special + 256)):
        raw_b = (
            f"tok{extra}".encode("ascii")
            if extra % 2 == 0
            else bytes([0xC3, 0x80 + (extra % 64)]) + f"{extra}".encode("ascii")
        )
        vocab[_encode_token_bytes(raw_b)] = num_special + 256 + extra
    (root / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": added_tokens,
                "model": {"type": "BPE", "vocab": vocab, "merges": []},
            }
        ),
        encoding="utf-8",
    )
    save_file(tensors, str(root / "model.safetensors"))
    return root


def test_hf_nemochonk_config_translation() -> None:
    raw = _sample_hf_nemochonk_config(tiny=False)
    assert is_hf_nemochonk_config(raw)
    assert is_exl3_quantization(raw["quantization_config"])
    translated = mistral5_config_dict_from_hf(raw)
    cfg = Mistral5Config.from_dict(raw)
    assert cfg.is_hf_layout is True
    assert cfg.is_exl3 is True
    assert cfg.n_layers == 72
    assert cfg.num_blocks == 40
    assert cfg.num_gdp_blocks == 32
    assert cfg.num_sparse_mqa_blocks == 8
    assert cfg.num_moe_blocks == 28
    assert cfg.num_dense_ffn_blocks == 4
    assert cfg.dsa.fp8_kv_cache is True
    assert cfg.mtp is not None and cfg.mtp.dsa is not None
    assert cfg.mtp.dsa.fp8_kv_cache is False
    assert translated["n_layers"] == 72


def test_exl3_quantization_validation_fail_closed() -> None:
    valid = _sample_hf_nemochonk_config(tiny=True)["quantization_config"]
    validate_mistral5_exl3_quantization(valid)
    with pytest.raises(ValueError, match="codebook='mul1'"):
        validate_mistral5_exl3_quantization({**valid, "codebook": "mcg"})
    with pytest.raises(ValueError, match="out_scales"):
        validate_mistral5_exl3_quantization({**valid, "out_scales": "bogus"})
    with pytest.raises(ValueError, match="out_scales"):
        validate_mistral5_exl3_quantization({**valid, "out_scales": "always"})
    with pytest.raises(ValueError, match="mtp_bits"):
        validate_mistral5_exl3_quantization({**valid, "mtp_bits": 7})


def test_exl3_recipe_rejects_sm103_and_offload(tmp_path: Path) -> None:
    snap = _write_tiny_hf_exl3_snapshot(tmp_path / "tiny_exl3")
    assert RECIPE.inspect_replacement is not None
    ckpt = RECIPE.inspect_replacement(snap, RECIPE.checkpoints[0])
    assert isinstance(ckpt, Mistral5Exl3Checkpoint)
    assert ckpt.exl3_codebook == "mul1"
    assert isinstance(ckpt.exl3_estimate, Mistral5Exl3Bytes)

    sm103_gpu = SimpleNamespace(
        capability=(10, 3), total_bytes=96 << 30, free_bytes=96 << 30, integrated=False
    )
    sm120_gpu = SimpleNamespace(
        capability=(12, 0), total_bytes=16 << 30, free_bytes=16 << 30, integrated=False
    )
    params: Mistral5Parameters = RECIPE.parameters
    ctx_sm103 = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt,
        root=params,
        defaults=params,
        gpus=(sm103_gpu, sm103_gpu),
        world_size=2,
    )
    with pytest.raises(UsageError, match="SM103"):
        params.validate(ctx_sm103)

    offload_params = replace(
        params,
        tiered_moe_offload=replace(params.tiered_moe_offload, enabled=True),
    )
    ctx_offload = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt,
        root=offload_params,
        defaults=params,
        gpus=(sm120_gpu, sm120_gpu),
        world_size=2,
    )
    with pytest.raises(UsageError, match="--enable-offload"):
        offload_params.validate(ctx_offload)


def test_tiny_hf_exl3_inventory_and_bytes(tmp_path: Path) -> None:
    snap = _write_tiny_hf_exl3_snapshot(tmp_path / "tiny_exl3")
    manifest = inspect_mistral5_checkpoint(snap)
    counts = validate_checkpoint_inventory(manifest, include_mtp=True, include_vision=True)
    assert counts["backbone"] > 0 and counts["mtp"] > 0 and counts["vision"] > 0
    counts_no_vis = validate_hf_checkpoint_inventory(manifest, include_mtp=False, include_vision=False)
    assert counts_no_vis["mtp"] == 0 and counts_no_vis["vision"] == 0

    est = estimate_mistral5_exl3_bytes(snap)
    b_tp1 = est.rank_weights_bytes(1, include_mtp=True, gdp_quantization="mxfp8")
    b_tp2 = est.rank_weights_bytes(2, include_mtp=True, gdp_quantization="mxfp8")
    assert 0 < b_tp2 < b_tp1

    # Exceeding 4 unique bitrates in one layer fails closed.
    bad_dir = tmp_path / "bad_5tier"
    _write_tiny_hf_exl3_snapshot(bad_dir, mixed_bits=(2, 2.5, 3, 3.5, 4))
    bad_manifest = inspect_mistral5_checkpoint(bad_dir)
    with pytest.raises(CheckpointError, match="at most 4 distinct bitrates"):
        validate_checkpoint_inventory(bad_manifest)


def test_staged_nemochonk_exl3_checkpoints_if_present() -> None:
    import os

    staged_dir = os.environ.get("MISTRAL5_EXL3_SNAPSHOT_DIR", "").strip()
    if not staged_dir or not Path(staged_dir).is_dir():
        pytest.skip("Set MISTRAL5_EXL3_SNAPSHOT_DIR to run against a local full EXL3 snapshot")
    path = Path(staged_dir)
    manifest = inspect_mistral5_checkpoint(path)
    counts = validate_checkpoint_inventory(manifest, include_mtp=True, include_vision=True)
    assert counts["total"] == len(manifest.tensors)
    est = estimate_mistral5_exl3_bytes(path)
    tp2_mxfp8 = est.rank_weights_bytes(2, include_mtp=True, gdp_quantization="mxfp8")
    tp1_mxfp8 = est.rank_weights_bytes(1, include_mtp=True, gdp_quantization="mxfp8")
    assert tp2_mxfp8 < tp1_mxfp8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for EXL3 GPU loader test")
def test_gpu_hf_exl3_loader_rebuild_declaration_and_moe_forward(tmp_path: Path) -> None:
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.mistral5.moe import (
        LatentMoEScratch,
        PreparedLatentMoE,
    )

    cap = torch.cuda.get_device_capability(0)
    if cap[0] != 12:
        pytest.skip(f"b12x SM120/SM121 required, got SM{cap[0]}{cap[1]}")

    snap = _write_tiny_hf_exl3_snapshot(tmp_path / "gpu_tiny_exl3", mixed_bits=(2, 2.5, 3))
    manifest = inspect_mistral5_checkpoint(snap)
    device = torch.device("cuda", 0)
    weights = Mistral5Weights.load(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        include_mtp=True,
        gdp_quantization="mxfp8",
    )

    vision_spec = PixtralVisionSpec.from_config(manifest.config)
    with DirectWeightLoader(manifest, device, prefixes=VISION_WEIGHT_PREFIXES) as vloader:
        vision_weights = PixtralVisionWeights.load(
            vloader, spec=vision_spec, shard=TensorParallelShard(0, 1)
        )

    decl = declare_weights(
        {"weights": weights, "vision": vision_weights},
        components={
            "weights.embedding": "embedding",
            "weights.readout_logit": "readout",
            "weights.norm": "readout",
            "weights.lm_head": "lm_head",
            "weights.mtp": "mtp",
            "vision": "vision",
        },
        layers=("blocks",),
    )
    views = list(declared_views(decl))
    names = [v[0] for v in views]
    assert any("blocks[1].ffn.expert_trellis.rotations.intermediate" in n for n in names)
    assert any("blocks[1].ffn.expert_trellis.descriptor_map" in n for n in names)
    assert any("mtp.ffn.expert_trellis.intermediate_rotations" in n for n in names)
    assert len(names) == len(set(names))
    assert any("blocks[1].ffn.experts._impl.w1_fp4" in n for n in names)
    assert any("blocks[1].ffn.experts._impl.w2_fp4" in n for n in names)

    moe_weights = weights.blocks[1].ffn
    assert moe_weights is not None
    tokens = 4
    shortcut_src = (torch.randn((tokens, manifest.config.dim), device=device) * 0.25).to(torch.bfloat16)
    ffn_src = (torch.randn((tokens, manifest.config.dim), device=device) * 0.25).to(torch.bfloat16)
    scratch = LatentMoEScratch.allocate(tokens, manifest.config.dim, manifest.config.moe, device)
    arena = ScratchArena(device, overlap=False)
    with PreparationSession(device=device) as session:
        op = PreparedLatentMoE(
            moe_weights,
            manifest.config.moe,
            shortcut_src,
            ffn_src,
            scratch,
            session=session,
            name="test_mixed_moe",
            routed_workspace=arena,
            clamp_scale=manifest.config.squared_relu_tanh_clamp_scale,
            norm_eps=manifest.config.norm_eps,
        )
    arena.finalize()
    routed_out, shared_out = op(shortcut_src, ffn_src)
    assert torch.isfinite(routed_out).all() and torch.isfinite(shared_out).all()

    from safetensors import safe_open

    _ = mul1_codebook_lut(device)
    _ = hadamard_128_matrix(device)
    latent = shortcut_src @ moe_weights.routed_expert_down_proj.t()
    logits = shortcut_src.float() @ moe_weights.gate.float().t()
    scores = torch.sigmoid(logits)
    _, top_ids = torch.topk(
        scores + moe_weights.router_biases, k=manifest.config.moe.num_experts_per_tok, dim=-1
    )
    sel_scores = scores.gather(1, top_ids)
    route_w = sel_scores / sel_scores.sum(dim=-1, keepdim=True) * manifest.config.moe.routed_scale

    ref_expert_out = torch.zeros(
        (tokens, manifest.config.moe.expert_latent_dim), dtype=torch.float32, device=device
    )
    with safe_open(str(snap / "model.safetensors"), framework="pt", device="cpu") as f:
        for e in range(manifest.config.moe.num_experts):
            ep = f"model.language_model.layers.1.ffn.experts.{e}"
            w1 = dequantize_mul1_linear(
                f.get_tensor(f"{ep}.w1.trellis").to(device),
                f.get_tensor(f"{ep}.w1.suh").to(device),
                f.get_tensor(f"{ep}.w1.svh").to(device),
                out_dtype=torch.float32,
            )
            w2 = dequantize_mul1_linear(
                f.get_tensor(f"{ep}.w2.trellis").to(device),
                f.get_tensor(f"{ep}.w2.suh").to(device),
                f.get_tensor(f"{ep}.w2.svh").to(device),
                out_dtype=torch.float32,
            )
            for t in range(tokens):
                for slot in range(manifest.config.moe.num_experts_per_tok):
                    if int(top_ids[t, slot].item()) == e:
                        h = latent[t].float() @ w1.t()
                        c = manifest.config.squared_relu_tanh_clamp_scale
                        act = (c * torch.tanh(torch.relu(h) / c)).square()
                        y = act @ w2.t()
                        ref_expert_out[t] += float(route_w[t, slot].item()) * y
    rms = torch.rsqrt(ref_expert_out.square().mean(dim=-1, keepdim=True) + manifest.config.norm_eps)
    normed = (ref_expert_out * rms).to(torch.bfloat16) * moe_weights.routed_expert_norm
    ref_routed = normed @ moe_weights.routed_expert_up_proj.t()
    cos = torch.nn.functional.cosine_similarity(
        routed_out.float().reshape(1, -1), ref_routed.float().reshape(1, -1)
    ).item()
    assert cos > 0.9999, f"Expected cosine > 0.9999 against dequantized EXL3 oracle, got {cos}"


def test_host_mapped_weights_param_subtracts_embeddings_in_weights_bytes(tmp_path: Path) -> None:
    from dataclasses import replace

    ckpt_dir = _write_tiny_hf_exl3_snapshot(tmp_path / "ckpt_host_map", mixed_bits=(2, 2.5, 3))
    ckpt = RECIPE.inspect_replacement(ckpt_dir, RECIPE.checkpoints[0])
    assert ckpt is not None
    base_bytes = RECIPE.weights_bytes(ckpt, 2, RECIPE.parameters)
    host_params = replace(RECIPE.parameters, host_mapped_weights="on")
    host_bytes = RECIPE.weights_bytes(ckpt, 2, host_params)
    vocab_rows = ckpt.exl3_estimate.config.vocab_size + (ckpt.exl3_estimate.config.vocab_size // 2)
    mapped_bytes = vocab_rows * ckpt.exl3_estimate.config.dim * 2
    assert host_bytes == base_bytes - mapped_bytes



def test_sm121_moe_reserve_sms_and_adaptive_width3(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.mistral5.decoder import _decoder_moe_reserve_sms

    cfg_d3 = PreparationConfig(parameters=RECIPE.parameters, devices=(0,), is_exl3=True)
    assert cfg_d3.speculative_widths == (1, 2, 3, 4)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(major=12, minor=1, multi_processor_count=48),
    )
    assert (
        _decoder_moe_reserve_sms(
            stream_overlap=True, mode="verify", device=torch.device("cuda:0"), collective_sms=0
        )
        == 0
    )
    assert (
        _decoder_moe_reserve_sms(
            stream_overlap=True, mode="verify", device=torch.device("cuda:0"), collective_sms=4
        )
        == 4
    )

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(major=12, minor=0, multi_processor_count=70),
    )
    assert (
        _decoder_moe_reserve_sms(
            stream_overlap=True, mode="verify", device=torch.device("cuda:0"), collective_sms=0
        )
        == 17
    )
    _ = replace


def test_draft_vocab_size_shortlist_and_weight_budget(tmp_path: Path) -> None:
    import base64
    from dataclasses import replace

    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    from hyperflare_recipes.recipes.mistral5.tokenizer import build_draft_vocab_shortlist

    special = [{"rank": i, "token_str": f"<SPECIAL_{i}>", "is_control": True} for i in range(8)]
    vocab = []
    for b in range(256):
        vocab.append({"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode("ascii")})
    for r in range(256, 504):
        raw = f"ascii_{r}".encode("ascii") if r % 2 == 0 else f"ру_{r}".encode("utf-8")
        vocab.append({"rank": r, "token_bytes": base64.b64encode(raw).decode("ascii")})
    tekken_file = tmp_path / "tekken.json"
    tekken_file.write_text(
        json.dumps(
            {
                "config": {
                    "pattern": r".+",
                    "default_vocab_size": 512,
                    "default_num_special_tokens": 8,
                    "version": "v15",
                },
                "special_tokens": special,
                "vocab": vocab,
            }
        ),
        encoding="utf-8",
    )
    short_384 = build_draft_vocab_shortlist(tekken_file, 384, full_vocab_size=512)
    assert len(short_384) == 384
    assert short_384 == sorted(set(short_384))
    assert short_384[:264] == list(range(264))

    ckpt_dir = _write_tiny_hf_exl3_snapshot(tmp_path / "ckpt_shortlist", mixed_bits=(2, 2.5, 3))
    ckpt = RECIPE.inspect_replacement(ckpt_dir, RECIPE.checkpoints[0])
    assert ckpt is not None

    p_full = replace(
        RECIPE.parameters,
        draft_quantization=replace(RECIPE.parameters.draft_quantization, draft_head_quantization="nvfp4"),
    )
    p_short = replace(p_full, draft_vocab_size=65536)
    assert p_short.filter_world_sizes((1, 2, 4), ParameterContext(checkpoint=ckpt)) == (1,)
    with pytest.raises(UsageError, match="TP1"):
        p_short.validate(ParameterContext(checkpoint=ckpt, world_size=2))

    full_meta_dir = tmp_path / "full_nano_meta"
    full_meta_dir.mkdir(parents=True, exist_ok=True)
    (full_meta_dir / "config.json").write_text(json.dumps(_sample_hf_nemochonk_config(tiny=False)), encoding="utf-8")
    full_ckpt = RECIPE.inspect_replacement(full_meta_dir, RECIPE.checkpoints[0])
    assert full_ckpt is not None
    b_full = RECIPE.weights_bytes(full_ckpt, 1, p_full)
    b_short = RECIPE.weights_bytes(full_ckpt, 1, p_short)
    assert b_short < b_full



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for EXL3 MTP shortlist GPU test")
def test_gpu_hf_exl3_mtp_draft_vocab_shortlist_projection_and_scatter(tmp_path: Path) -> None:
    from dataclasses import replace
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.components.vocabulary import WidenedQuantizedProjection
    from hyperflare_recipes.recipes.mistral5.mtp import _lm_head_out_features

    cap = torch.cuda.get_device_capability(0)
    if cap[0] != 12:
        pytest.skip(f"b12x SM120/SM121 required, got SM{cap[0]}{cap[1]}")

    snap = _write_tiny_hf_exl3_snapshot(tmp_path / "gpu_tiny_shortlist", mixed_bits=(2, 2.5, 3))
    manifest = inspect_mistral5_checkpoint(snap)
    from ignition.preparation.tensor_metadata import NumericStorage

    assert manifest.config.vocab_size == 512
    device = torch.device("cuda", 0)
    with NumericStorage() as numeric_reg:
        weights = Mistral5Weights.load(
            manifest,
            device,
            shard=TensorParallelShard(0, 1),
            include_mtp=True,
            draft_head_quantization="nvfp4",
            draft_vocab_size=384,
            gdp_quantization="mxfp8",
        )
        numeric_ranges = numeric_reg.ranges()
    assert weights.mtp is not None
    assert weights.mtp.draft_vocab_ids is not None
    ids_ptr = weights.mtp.draft_vocab_ids.data_ptr()
    assert any(start <= ids_ptr < end for start, end in numeric_ranges)
    assert weights.mtp.draft_head is not None
    assert tuple(weights.mtp.draft_vocab_ids.shape) == (384,)
    assert _lm_head_out_features(weights.mtp.draft_head) == 384

    rows = 2
    hidden = torch.randn((rows, manifest.config.dim), dtype=torch.bfloat16, device=device)
    short_logits = torch.zeros((rows, 384), dtype=torch.float32, device=device)
    rounded = torch.zeros((rows, 384), dtype=torch.bfloat16, device=device)
    full_logits = torch.zeros((rows, manifest.config.vocab_size), dtype=torch.float32, device=device)
    arena = ScratchArena(device, overlap=False)
    with PreparationSession(device=device) as session:
        proj = WidenedQuantizedProjection(
            hidden,
            weights.mtp.draft_head,
            short_logits,
            session=session,
            name="test_short_mtp.lm_head",
            activation_mode="a16",
            workspace=arena,
            rounded=rounded,
        )
    arena.finalize()
    proj(hidden)
    full_logits.fill_(-1.0e9)
    full_logits.index_copy_(1, weights.mtp.draft_vocab_ids, short_logits)
    torch.cuda.synchronize()
    assert torch.equal(full_logits.index_select(1, weights.mtp.draft_vocab_ids), short_logits)
    excluded = sorted(set(range(manifest.config.vocab_size)) - set(weights.mtp.draft_vocab_ids.cpu().tolist()))
    assert len(excluded) == 128
    assert torch.all(full_logits[:, excluded] == -1.0e9)
    picked = torch.argmax(full_logits, dim=-1).cpu().tolist()
    allowed = set(weights.mtp.draft_vocab_ids.cpu().tolist())
    assert all(tok_id in allowed for tok_id in picked)
    _ = replace


def test_cpu_metadata_only_inspect_replacement_and_world_sizes(tmp_path: Path) -> None:
    """Remote metadata-only EXL3 directory (config.json without local safetensors) plans cleanly."""
    meta_dir = tmp_path / "remote_meta_only"
    meta_dir.mkdir(parents=True, exist_ok=True)
    raw = _sample_hf_nemochonk_config(tiny=False)
    (meta_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")

    assert RECIPE.inspect_replacement is not None
    ckpt = RECIPE.inspect_replacement(meta_dir, RECIPE.checkpoints[0])
    assert isinstance(ckpt, Mistral5Exl3Checkpoint)
    assert ckpt.exl3_estimate is not None
    tp1_bytes = ckpt.exl3_estimate.rank_weights_bytes(1, include_mtp=True, gdp_quantization="mxfp8")
    tp2_bytes = ckpt.exl3_estimate.rank_weights_bytes(2, include_mtp=True, gdp_quantization="mxfp8")
    assert 0 < tp2_bytes < tp1_bytes

    params: Mistral5Parameters = RECIPE.parameters
    # Fallback when exl3_estimate is None uses Nano expert_hidden_dim=4096 (admitting TP8: 4096 % 1024 == 0).
    ckpt_no_est = replace(ckpt, exl3_estimate=None)
    ctx_no_est = ParameterContext(recipe=RECIPE, checkpoint=ckpt_no_est, root=params, defaults=params)
    assert 8 in params.filter_world_sizes((1, 2, 4, 8), ctx_no_est)

    # Single-GPU SM103 auto-selection probe passes validate() and is disqualified by adjust_headroom_bytes.
    sm103_probe = SimpleNamespace(
        index=0, capability=(10, 3), total_bytes=96 << 30, free_bytes=96 << 30, integrated=False
    )
    ctx_probe = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt,
        root=params,
        defaults=params,
        gpus=(sm103_probe, sm103_probe),
        world_size=2,
    )
    params.validate(ctx_probe)
    assert params.adjust_headroom_bytes(1 << 30, ctx_probe) > sm103_probe.free_bytes


def test_cpu_pixtral_vision_spec_from_hf_config_nano_and_flash(tmp_path: Path) -> None:
    """PixtralVisionSpec.from_config parses nested HF vision_config/text_config and projector_hidden_act."""
    flash_raw = _sample_hf_nemochonk_config(tiny=False)
    flash_raw["hidden_size"] = 5632
    flash_raw["text_config"]["hidden_size"] = 5632
    flash_raw["text_config"]["rms_norm_eps"] = 1e-6
    flash_raw["vision_config"]["hidden_size"] = 1792
    flash_raw["vision_config"]["num_hidden_layers"] = 24
    flash_raw["projector_hidden_act"] = "gelu"

    hf_dir = tmp_path / "hf_vision_only"
    hf_dir.mkdir(parents=True, exist_ok=True)
    (hf_dir / "config.json").write_text(json.dumps(flash_raw), encoding="utf-8")

    spec = PixtralVisionSpec.from_config(hf_dir)
    assert spec.text_hidden_size == 5632
    assert spec.norm_eps == pytest.approx(1e-6)
    assert spec.hidden_size == 1792
    assert spec.num_hidden_layers == 24
    assert spec.projector_gelu_tanh_approximate is False


def test_cpu_draft_vocab_shortlist_tekken_vs_tokenizer_json_parity_and_byte_completeness(
    tmp_path: Path,
) -> None:
    import base64
    from hyperflare_recipes.recipes.mistral5.tokenizer import (
        build_draft_vocab_shortlist,
        convert_with_config,
    )

    num_special = 16
    vocab_size = 640
    specials = [
        {"rank": i, "token_str": f"<SP_{i}>", "is_control": True}
        for i in range(num_special)
    ]
    vocab_entries = []
    for r in range(vocab_size - num_special):
        if r < 256:
            tb = bytes([r])
        elif r % 2 == 0:
            tb = f"ascii_{r}".encode("ascii")
        else:
            tb = bytes([0xC3, 0x80 + (r % 64)]) + f"u_{r}".encode("ascii")
        vocab_entries.append(
            {"rank": r, "token_bytes": base64.b64encode(tb).decode("ascii")}
        )

    tekken_dir = tmp_path / "with_tekken"
    tekken_dir.mkdir()
    (tekken_dir / "tekken.json").write_text(
        json.dumps(
            {
                "config": {
                    "pattern": r".+",
                    "default_vocab_size": vocab_size,
                    "default_num_special_tokens": num_special,
                    "version": "v15",
                },
                "special_tokens": specials,
                "vocab": vocab_entries,
            }
        ),
        encoding="utf-8",
    )
    tok, _ = convert_with_config(tekken_dir)
    hf_only_dir = tmp_path / "hf_tokenizer_only"
    hf_only_dir.mkdir()
    tok.save(str(hf_only_dir / "tokenizer.json"))

    from_tekken = build_draft_vocab_shortlist(tekken_dir, 384, full_vocab_size=vocab_size)
    from_hf = build_draft_vocab_shortlist(hf_only_dir, 384, full_vocab_size=vocab_size)
    assert from_hf == from_tekken
    # Byte completeness: all specials (0..15) + all 256 byte tokens (16..271) must be present.
    assert set(range(num_special + 256)).issubset(from_hf)

    with pytest.raises(ValueError, match="preserve all"):
        build_draft_vocab_shortlist(hf_only_dir, 256, full_vocab_size=vocab_size)
    with pytest.raises(FileNotFoundError):
        build_draft_vocab_shortlist(tmp_path / "empty_dir", 384, full_vocab_size=vocab_size)

    with pytest.raises(ValueError, match="1280"):
        Mistral5Parameters(draft_vocab_size=1024)


def test_cpu_host_mapped_weights_policy_unification(tmp_path: Path) -> None:
    import inspect
    from hyperflare_recipes.recipes.mistral5.bootstrap import _prepare_rank_body
    from hyperflare_recipes.recipes.mistral5.recipe import (
        LocalSparkParameters,
        resolve_host_mapped_weights,
    )
    from hyperflare_recipes.recipes.mistral5.tokenizer import build_draft_vocab_shortlist

    assert resolve_host_mapped_weights(
        "auto",
        is_exl3=False,
        tiered_enabled=True,
        offload_only=False,
        is_low_vram_discrete=True,
        unified_offload_export=True,
    ) is False
    assert resolve_host_mapped_weights(
        "auto",
        is_exl3=False,
        tiered_enabled=True,
        offload_only=True,
        is_low_vram_discrete=True,
        unified_offload_export=True,
    ) is True
    assert resolve_host_mapped_weights(
        "auto",
        is_exl3=True,
        tiered_enabled=False,
        offload_only=False,
        is_low_vram_discrete=True,
        unified_offload_export=True,
    ) is True

    with pytest.raises(ValueError, match="host_mapped_weights"):
        Mistral5Parameters(host_mapped_weights="invalid")

    sig = inspect.signature(_prepare_rank_body)
    assert "host_mapped_weights" in sig.parameters
    assert "host_weight_allocator" not in _prepare_rank_body.__code__.co_names
    assert "host_weight_allocator" not in _prepare_rank_body.__code__.co_freevars

    # Sparse tokenizer.json with ID gaps (fewer BPE entries than draft_vocab_size) fails closed.
    from hyperflare_recipes.recipes.mistral5.tokenizer import _BYTE_DECODER

    byte_enc = {v: k for k, v in _BYTE_DECODER.items()}
    added_tokens = [{"id": i, "content": f"<SPECIAL_{i}>"} for i in range(64)]
    sparse_vocab = {byte_enc[b]: 64 + b for b in range(256)}
    # Gap from 320..510 with one valid GPT-2 BPE token at ID 511 -> max_id+1 == 512, only 321 tokens.
    sparse_vocab[byte_enc[ord("a")] + byte_enc[ord("b")]] = 511
    sparse_dir = tmp_path / "sparse_tok"
    sparse_dir.mkdir()
    (sparse_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "added_tokens": added_tokens,
                "model": {"type": "BPE", "vocab": sparse_vocab},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shortlist token IDs"):
        build_draft_vocab_shortlist(sparse_dir, 384, full_vocab_size=512)

    # EXL3 rejects --mtp-overlay fail-closed and accounts for --mtp-local-window indexer omission.
    snap = tmp_path / "exl3_localspark"
    _write_tiny_hf_exl3_snapshot(snap)
    exl3_ckpt = RECIPE.inspect_replacement(snap, RECIPE.checkpoints[0])
    assert exl3_ckpt is not None
    gpu_128g = SimpleNamespace(
        index=0,
        capability=(12, 1),
        integrated=True,
        total_bytes=128 << 30,
        free_bytes=120 << 30,
    )
    overlay_file = tmp_path / "dummy_overlay.safetensors"
    overlay_file.write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    overlay_params = replace(
        RECIPE.parameters,
        localspark=LocalSparkParameters(mtp_overlay=str(overlay_file)),
    )
    ctx = ParameterContext(
        checkpoint=exl3_ckpt,
        gpus=(gpu_128g,),
        world_size=1,
        root=overlay_params,
    )
    with pytest.raises(UsageError, match="--mtp-overlay is not supported for Mistral 5 EXL3"):
        overlay_params.validate(ctx)

    base_ctx = ParameterContext(
        checkpoint=exl3_ckpt,
        gpus=(gpu_128g,),
        world_size=1,
        root=RECIPE.parameters,
    )
    local_params = replace(
        RECIPE.parameters,
        localspark=LocalSparkParameters(mtp_local_window=64),
    )
    local_ctx = ParameterContext(
        checkpoint=exl3_ckpt,
        gpus=(gpu_128g,),
        world_size=1,
        root=local_params,
    )
    assert local_params.adjust_weights_bytes(exl3_ckpt.device_bytes, local_ctx) < (
        RECIPE.parameters.adjust_weights_bytes(exl3_ckpt.device_bytes, base_ctx)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for EXL3 GPU loader test")
def test_gpu_dense_exl3_to_mxfp8_parity_and_mapped_host_bytes(tmp_path: Path) -> None:
    import torch.nn.functional as F
    from ignition.preparation import provenance

    cap = torch.cuda.get_device_capability(0)
    if cap[0] != 12:
        pytest.skip(f"b12x SM120/SM121 required, got SM{cap[0]}{cap[1]}")

    snap = _write_tiny_hf_exl3_snapshot(tmp_path / "gpu_tiny_host_and_mxfp8")
    manifest = inspect_mistral5_checkpoint(snap)
    device = torch.device("cuda", 0)

    allocated_regions: list[tuple[str, int]] = []

    def _fake_host_alloc(name: str, shape: tuple[int, ...], dtype: torch.dtype):
        host_t = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        dev_t = torch.empty(shape, dtype=dtype, device=device)

        class _Reg:
            def __init__(self) -> None:
                self.nbytes = host_t.numel() * host_t.element_size()

            @property
            def host_view(self) -> torch.Tensor:
                return dev_t

            @property
            def device_view(self) -> torch.Tensor:
                return dev_t

        reg = _Reg()
        allocated_regions.append((name, reg.nbytes))
        return reg

    weights = Mistral5Weights.load(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        include_mtp=False,
        gdp_quantization="mxfp8",
        host_allocator=_fake_host_alloc,
    )
    expected_host_bytes = 2 * manifest.config.vocab_size * manifest.config.dim * 2
    assert weights.mapped_host_bytes == expected_host_bytes
    assert sum(nb for _, nb in allocated_regions) == expected_host_bytes
    head_prov = provenance.lookup(weights.lm_head)
    assert head_prov is not None
    assert {s["tensor"] for s in head_prov["sources"]} == {
        "lm_head.trellis",
        "lm_head.suh",
        "lm_head.svh",
        "lm_head.mul1",
    }

    # Verify dense EXL3 -> MXFP8 numerical parity on Block 0 dense FFN w1.
    from safetensors import safe_open

    with safe_open(str(snap / "model.safetensors"), framework="pt", device="cuda:0") as fh:
        p = "model.language_model.layers.0.ffn.w1"
        ref_w1 = dequantize_mul1_linear(
            fh.get_tensor(f"{p}.trellis"),
            fh.get_tensor(f"{p}.suh"),
            fh.get_tensor(f"{p}.svh"),
            mul1=fh.get_tensor(f"{p}.mul1"),
            name=p,
            out_dtype=torch.float32,
        )
    mx_w1 = weights.blocks[0].ffn.w1.weight
    vals_f32 = mx_w1.values.to(torch.float32)
    scales_u8 = mx_w1.scale_rows.view(torch.uint8)
    assert scales_u8 is not None
    scales_f32 = torch.ldexp(
        torch.ones_like(scales_u8, dtype=torch.float32),
        scales_u8.to(torch.int32) - 127,
    )
    recon = (
        vals_f32.reshape(ref_w1.shape[0], ref_w1.shape[1] // 32, 32)
        * scales_f32.unsqueeze(-1)
    ).reshape_as(ref_w1)
    cos = F.cosine_similarity(recon.reshape(1, -1), ref_w1.reshape(1, -1)).item()
    assert cos > 0.995, f"dense EXL3->MXFP8 cosine similarity {cos} below 0.995"


def test_cpu_flash_exl3_served_name_remote_bitrate_and_hf_vision_loaders(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from ignition.preparation.checkpoint import CheckpointError
    from hyperflare_recipes.components.exl3_mul1 import EXL3_MUL1_SENTINEL
    from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig, _preparation_identities
    from hyperflare_recipes.recipes.mistral5.recipe import (
        RECIPE,
        _FLASH_HIDDEN_SIZE,
        _FLASH_SERVED_NAME,
        _gdp_mxfp8_dimensions,
    )
    from hyperflare_recipes.recipes.mistral5.vision import (
        PixtralVisionSpec,
        ReferencePixtralVisionModel,
        load_vision_weights,
    )

    # 1. Missing remote bitrate fails closed with CheckpointError.
    import copy

    tmpl_dir = _write_tiny_hf_exl3_snapshot(tmp_path / "cfg_tmpl")
    tmpl_cfg = json.loads((tmpl_dir / "config.json").read_text(encoding="utf-8"))

    no_rate_dir = tmp_path / "remote_no_rate"
    no_rate_dir.mkdir()
    no_rate_cfg = copy.deepcopy(tmpl_cfg)
    no_rate_cfg["quantization_config"] = {"quant_method": "exl3", "version": "0.1.3", "codebook": "mul1"}
    (no_rate_dir / "config.json").write_text(json.dumps(no_rate_cfg), encoding="utf-8")
    nano_base = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-nano")
    with pytest.raises(CheckpointError, match="avg_bits, bpw, or bits"):
        RECIPE.inspect_replacement(no_rate_dir, nano_base)

    # 2. Flash EXL3 replacement gets _FLASH_SERVED_NAME and Flash GDP dimensions.
    flash_meta_dir = tmp_path / "remote_flash_exl3"
    flash_meta_dir.mkdir()
    flash_cfg = copy.deepcopy(tmpl_cfg)
    flash_cfg["quantization_config"] = {
        "quant_method": "exl3",
        "version": "0.1.3",
        "codebook": "mul1",
        "bpw": 2.5,
    }
    flash_cfg["text_config"]["hidden_size"] = _FLASH_HIDDEN_SIZE
    (flash_meta_dir / "config.json").write_text(json.dumps(flash_cfg), encoding="utf-8")
    flash_rep = RECIPE.inspect_replacement(flash_meta_dir, nano_base)
    assert flash_rep is not None
    assert flash_rep.served_model_name == _FLASH_SERVED_NAME
    assert _gdp_mxfp8_dimensions(flash_rep)[0] == _FLASH_HIDDEN_SIZE

    # 3. _preparation_identities keys on resolved host_mapped_weights boolean.
    cfg_a = PreparationConfig(devices=(0,))
    _, ns_false, id_false = _preparation_identities({"dim": 3072}, ["h0"], cfg_a, 1, host_mapped_weights=False)
    _, ns_true, id_true = _preparation_identities({"dim": 3072}, ["h0"], cfg_a, 1, host_mapped_weights=True)
    assert "host_mapped_weights" not in ns_false
    assert ns_true["host_mapped_weights"] is True
    assert id_false != id_true

    # 4. Standalone load_vision_weights & ReferencePixtralVisionModel.from_checkpoint support HF/EXL3 snapshots.
    vis_dir = tmp_path / "hf_exl3_vision"
    vis_dir.mkdir()
    vis_cfg = {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "projector_hidden_act": "gelu",
        "spatial_merge_size": 2,
        "text_config": {"hidden_size": 128, "rms_norm_eps": 1e-5},
        "vision_config": {
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "head_dim": 64,
            "patch_size": 16,
            "image_size": 64,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
        },
    }
    (vis_dir / "config.json").write_text(json.dumps(vis_cfg), encoding="utf-8")
    mul1_t = torch.tensor([EXL3_MUL1_SENTINEL], dtype=torch.uint32)

    def _exl3_lin(prefix: str, out_f: int, in_f: int) -> dict[str, torch.Tensor]:
        # 2 bpw -> half_bits=4 -> 32 int16 words per 16x16 tile
        return {
            f"{prefix}.trellis": torch.zeros((in_f // 16, out_f // 16, 32), dtype=torch.int16),
            f"{prefix}.suh": torch.ones((in_f,), dtype=torch.float16),
            f"{prefix}.svh": torch.ones((out_f,), dtype=torch.float16),
            f"{prefix}.mul1": mul1_t.clone(),
        }

    vt: dict[str, torch.Tensor] = {
        "model.vision_tower.patch_conv.weight": torch.ones((128, 3, 16, 16), dtype=torch.bfloat16),
        "model.vision_tower.ln_pre.weight": torch.ones((128,), dtype=torch.bfloat16),
        "model.multi_modal_projector.pre_mm_projector_norm.weight": torch.ones((128,), dtype=torch.bfloat16),
        "model.vision_tower.layers.0.attention_norm.weight": torch.ones((128,), dtype=torch.bfloat16),
        "model.vision_tower.layers.0.ffn_norm.weight": torch.ones((128,), dtype=torch.bfloat16),
    }
    # Mix dense BF16 HF linears and EXL3 MUL1 linears
    vt["model.multi_modal_projector.patch_merger.weight"] = torch.ones((128, 512), dtype=torch.bfloat16)
    vt.update(_exl3_lin("model.multi_modal_projector.w_in", 128, 128))
    vt.update(_exl3_lin("model.multi_modal_projector.w_out", 128, 128))
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        vt.update(_exl3_lin(f"model.vision_tower.layers.0.attention.{proj}", 128, 128))
    vt.update(_exl3_lin("model.vision_tower.layers.0.feed_forward.w1", 256, 128))
    vt.update(_exl3_lin("model.vision_tower.layers.0.feed_forward.w2", 128, 256))
    vt.update(_exl3_lin("model.vision_tower.layers.0.feed_forward.w3", 256, 128))
    save_file(vt, str(vis_dir / "model.safetensors"))

    spec = PixtralVisionSpec.from_config(vis_dir / "config.json")
    assert spec.num_hidden_layers == 1
    assert spec.projector_gelu_tanh_approximate is False
    loaded_vis = load_vision_weights(vis_dir, "cpu")
    assert loaded_vis.patch_conv.shape == (128, 768)
    assert len(loaded_vis.layers) == 1
    ref_vis = ReferencePixtralVisionModel.from_checkpoint(vis_dir, "cpu")
    assert "vision_language_adapter.w_in.weight" in ref_vis.tensors
    assert ref_vis.tensors["vision_language_adapter.w_in.weight"].shape == (128, 128)


def test_exl3_rejects_bf12_lm_head_and_native_bf12_composes_draft_vocab_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EXL3 rejects --lm-head-quantization bf12 fail-closed; native bf12 composes with --draft-vocab-size."""
    from contextlib import contextmanager
    from dataclasses import dataclass

    from hyperflare_recipes.components import bf12_csr
    from hyperflare_recipes.recipes.mistral5 import tokenizer as tok_mod
    from hyperflare_recipes.recipes.mistral5 import weights as wmod
    from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.mistral5.recipe import LMHeadQuantizationParameters

    snap = _write_tiny_hf_exl3_snapshot(tmp_path / "exl3_bf12_guard")
    nano_base = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-nano")
    exl3_cp = RECIPE.inspect_replacement(snap, nano_base)
    assert exl3_cp is not None

    params_bf12 = replace(
        RECIPE.parameters,
        lm_head_quantization=LMHeadQuantizationParameters(lm_head_quantization="bf12"),
    )
    ctx = ParameterContext(
        checkpoint=exl3_cp,
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0), total_bytes=128 << 30, free_bytes=120 << 30),),
        root=params_bf12,
    )
    with pytest.raises(UsageError, match="--lm-head-quantization is not supported for Mistral 5 EXL3"):
        params_bf12.validate(ctx)
    with pytest.raises(ValueError, match="--lm-head-quantization is not supported for Mistral 5 EXL3"):
        PreparationConfig(parameters=params_bf12, is_exl3=True)

    manifest = inspect_mistral5_checkpoint(snap)
    with pytest.raises(ValueError, match="lm_head_quantization is not supported for HF/EXL3"):
        Mistral5Weights.load(manifest, "cpu", include_mtp=False, lm_head_quantization="bf12")

    # Native checkpoint: lm_head_quantization='bf12' + draft_vocab_size slices raw_lm_head
    # inside the head transient scope before pack_bf12_csr_head, with and without draft_head_quantization.
    events: list[str] = []

    class _FakeCoreStorage:
        @contextmanager
        def transient(self):
            events.append("transient_enter")
            try:
                yield
            finally:
                events.append("transient_exit")

    @dataclass(frozen=True)
    class _FakeMTP:
        norm: torch.Tensor
        draft_head: object | None = None
        draft_vocab_ids: torch.Tensor | None = None

    raw_rows = torch.arange(256 * 8, dtype=torch.bfloat16).view(256, 8)
    fake_packed = object()

    class _FakeLoader:
        def __init__(self, manifest, device, *, shard, include_mtp, host_allocator, mtp_overlay=None, load_mtp_indexer=True, progress=None):
            self.device = device
            self.mapped_host_bytes = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def load_embeddings(self):
            return torch.zeros((256, 8), dtype=torch.bfloat16)

        def load_readout(self):
            return torch.zeros((3,), dtype=torch.float32), torch.ones((8,), dtype=torch.bfloat16)

        def load_lm_head(self, *, temporary: bool = False):
            events.append(f"load_lm_head(temporary={temporary})")
            return raw_rows.clone()

        def load_tensor(self, name: str, *, temporary: bool = False):
            events.append(f"load_tensor({name},temporary={temporary})")
            return torch.ones((8,), dtype=torch.bfloat16)

        def load_block(self, block_idx, **kwargs):
            events.append(f"load_block({block_idx})")
            return SimpleNamespace(block_idx=block_idx)

        def load_mtp(self, idx, **kwargs):
            events.append(f"load_mtp({idx})")
            return _FakeMTP(norm=torch.ones((8,), dtype=torch.bfloat16))

    shortlist = list(range(0, 256, 2))  # 128 ids
    monkeypatch.setattr(wmod, "allocated_tensor_bytes", lambda _device: 0)
    monkeypatch.setattr(wmod, "Mistral5WeightLoader", _FakeLoader)
    monkeypatch.setattr(tok_mod, "build_draft_vocab_shortlist", lambda _snap, size, *, full_vocab_size: shortlist[:size])
    monkeypatch.setattr(bf12_csr, "pack_bf12_csr_head", lambda raw, *, group=None: (events.append("pack_bf12"), fake_packed)[1])

    native_manifest = SimpleNamespace(
        snapshot=tmp_path,
        config=SimpleNamespace(
            vocab_size=256,
            blocks=(SimpleNamespace(block_idx=0, is_moe=False),),
            mtp=SimpleNamespace(num_layers=1, is_moe=False),
        ),
    )

    loaded_bf16_short = wmod.Mistral5Weights.load(
        native_manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        include_mtp=True,
        draft_vocab_size=128,
        lm_head_quantization="bf12",
        core_storage=_FakeCoreStorage(),
    )
    assert loaded_bf16_short.lm_head is fake_packed
    assert loaded_bf16_short.mtp is not None
    assert loaded_bf16_short.mtp.draft_vocab_ids is not None
    assert loaded_bf16_short.mtp.draft_vocab_ids.tolist() == shortlist
    assert isinstance(loaded_bf16_short.mtp.draft_head, torch.Tensor)
    assert torch.equal(loaded_bf16_short.mtp.draft_head, raw_rows[shortlist])
    assert events == [
        "transient_enter",
        "load_lm_head(temporary=True)",
        "pack_bf12",
        "transient_exit",
        "transient_enter",
        "load_block(0)",
        "transient_exit",
        "transient_enter",
        "load_mtp(0)",
        "transient_exit",
    ]

    events.clear()
    quant_shapes: list[tuple[int, ...]] = []
    fake_quant = object()

    def _fake_quant(raw, fmt, *, norm_weight=None):
        events.append(f"quant_draft({fmt})")
        quant_shapes.append(tuple(raw.shape))
        return fake_quant

    monkeypatch.setattr(wmod, "_quantize_draft_head", _fake_quant)
    loaded_q_short = wmod.Mistral5Weights.load(
        native_manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        include_mtp=True,
        draft_head_quantization="nvfp4",
        draft_vocab_size=128,
        lm_head_quantization="bf12",
        core_storage=_FakeCoreStorage(),
    )
    assert loaded_q_short.lm_head is fake_packed
    assert loaded_q_short.mtp is not None
    assert loaded_q_short.mtp.draft_head is fake_quant
    assert loaded_q_short.mtp.draft_vocab_ids is not None
    assert loaded_q_short.mtp.draft_vocab_ids.tolist() == shortlist
    assert quant_shapes == [(128, 8)]
    assert events == [
        "transient_enter",
        "load_lm_head(temporary=True)",
        "load_tensor(mtp_norm.weight,temporary=True)",
        "quant_draft(nvfp4)",
        "pack_bf12",
        "transient_exit",
        "transient_enter",
        "load_block(0)",
        "transient_exit",
        "transient_enter",
        "load_mtp(0)",
        "transient_exit",
    ]
