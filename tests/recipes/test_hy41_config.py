# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only validation of the Hy4.1-flash checkpoint geometry, EXL3 preflight, and component gaps."""

import copy
import json
import os
from pathlib import Path

import pytest
from safetensors.torch import save_file
import torch

from hyperflare_recipes.recipes.hy41.config import (
    ENGRAM_WEIGHT_LAYERS,
    SPARSE_LAYER_IDS,
    TEXT_GEOMETRY,
    ModelConfig,
    engram_head_offsets,
)
from hyperflare_recipes.recipes.hy41.exl3 import (
    EXL3_DENSE_BITS,
    EXL3_EXPERT_BITS,
    EXL3_MUL1_SENTINEL,
    _expert_trellis_bytes,
    estimate_exl3_checkpoint_bytes,
    exl3_bits_from_tile_i16,
    inspect_dense_trellis_bits,
    inspect_exl3_layer_bits,
    validate_exl3_quantization,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "hy41_exl3_config.json"
_EXL3_SNAPSHOT = os.environ.get("FLARE_HY41_EXL3_SNAPSHOT", "")
_SNAPSHOT_PRESENT = bool(_EXL3_SNAPSHOT) and (Path(_EXL3_SNAPSHOT) / "model.safetensors.index.json").is_file()


def _config() -> dict:
    return json.loads(FIXTURE.read_text())


def _trellis(in_features: int, out_features: int, bits: int | float) -> torch.Tensor:
    half_bits = int(round(float(bits) * 2))
    return torch.zeros((in_features // 16, out_features // 16, 8 * half_bits), dtype=torch.int16)


def _write_compact_checkpoint(root: Path, *, routed_bits: int | float = 4,
                              latent: int = 32, inter: int = 32,
                              dense_bits: dict[str, int | float] | None = None,
                              layers: int = 42, experts: int = 1) -> Path:
    """Write a header-only EXL3 checkpoint with Hy4 tensor naming and compact dimensions."""
    root.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(1, layers):
        for expert in range(experts):
            for proj, (k, n) in {"gate_proj": (latent, inter), "up_proj": (latent, inter),
                                 "down_proj": (inter, latent)}.items():
                prefix = f"model.layers.{layer}.mlp.experts.{expert}.{proj}"
                tensors[f"{prefix}.trellis"] = _trellis(k, n, routed_bits)
                tensors[f"{prefix}.suh"] = torch.ones(k, dtype=torch.float16)
                tensors[f"{prefix}.svh"] = torch.ones(n, dtype=torch.float16)
                tensors[f"{prefix}.mul1"] = torch.tensor(EXL3_MUL1_SENTINEL - 2**32, dtype=torch.int32)
    for name, bits in (dense_bits or {}).items():
        k, n = {"attn_q_a": (32, 16), "dense_ffn_up": (32, 32), "lm_head": (32, 128)}.get(name, (32, 32))
        if name == "lm_head":
            prefix = "lm_head"
        else:
            prefix = f"model.layers.0.{name}"
        tensors[f"{prefix}.trellis"] = _trellis(k, n, bits)
        tensors[f"{prefix}.suh"] = torch.ones(k, dtype=torch.float16)
        tensors[f"{prefix}.svh"] = torch.ones(n, dtype=torch.float16)
        tensors[f"{prefix}.mul1"] = torch.tensor(EXL3_MUL1_SENTINEL - 2**32, dtype=torch.int32)
    tensors["model.layers.0.input_layernorm.weight"] = torch.ones(32, dtype=torch.bfloat16)
    tensors["model.layers.0.mlp.gate_proj.weight"] = torch.ones((inter, 32), dtype=torch.float16)
    save_file(tensors, str(root / "model.safetensors"))
    return root


def test_published_config_geometry_and_schedule():
    config = _config()
    model = ModelConfig.from_dict(config)
    assert model.layers == 42 and model.hidden == 3072 and model.vocabulary == 120832
    assert model.sparse_layers == SPARSE_LAYER_IDS == (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
    assert len(model.sliding_layers) == 30
    assert model.engram_weight_layers == ENGRAM_WEIGHT_LAYERS == (1, 11, 21, 31)
    assert model.layer(0).attention == "sparse" and model.layer(0).heads == 32
    assert model.layer(2).attention == "sliding" and model.layer(2).heads == 64
    assert model.layer(2).window == 512 and not model.layer(2).has_indexer
    assert model.layer(0).mlp == "dense" and model.layer(1).mlp == "moe"
    offsets, total = engram_head_offsets(model, 1)
    assert offsets[0] == 0 and total == sum(
        size for order in config["text_config"]["engram_layer_head_vocab_sizes"]["2"] for size in order
    )
    assert model.is_exl3


@pytest.mark.parametrize("path,value", [
    (("text_config", "hidden_size"), 5120),
    (("text_config", "num_hidden_layers"), 40),
    (("text_config", "sliding_window"), 128),
    (("text_config", "qk_nope_head_dim"), 448),
    (("text_config", "swa_num_attention_heads"), 32),
    (("text_config", "routed_expert_hidden_size"), 2304),
    (("text_config", "swiglu_limit"), 7.0),
    (("text_config", "num_experts_per_tok"), 6),
    (("text_config", "n_routed_experts"), 384),
    (("text_config", "hc_mult"), 4 - 1),
    (("text_config", "moe_router_use_sigmoid"), False),
    (("text_config", "num_nextn_predict_layers"), 3),
    (("text_config", "compressed_indexer_compress_ratio"), 2),
])
def test_geometry_deltas_are_enforced(path, value):
    config = _config()
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        ModelConfig.from_dict(config)


def test_layer_schedule_and_engram_ids_are_enforced():
    config = _config()
    config["text_config"]["layer_types"][2] = "deepseek_sparse_attention"
    with pytest.raises(ValueError, match="attention schedule"):
        ModelConfig.from_dict(config)
    config = _config()
    config["text_config"]["mlp_layer_types"][0] = "sparse"
    with pytest.raises(ValueError, match="layer 0 dense"):
        ModelConfig.from_dict(config)
    config = _config()
    config["text_config"]["engram_layer_ids"] = [2, 12, 22, 33]
    with pytest.raises(ValueError, match="engram_layer_ids"):
        ModelConfig.from_dict(config)
    config = _config()
    config["text_config"]["engram_layer_head_vocab_sizes"]["2"][0] = [1, 2]
    with pytest.raises(ValueError, match="Engram layer 2"):
        ModelConfig.from_dict(config)
    config = _config()
    config["text_config"]["rope_parameters"]["sliding_attention"]["rope_theta"] = 1e6
    with pytest.raises(ValueError, match="rope_theta"):
        ModelConfig.from_dict(config)
    config = _config()
    config["text_config"]["rope_parameters"]["deepseek_sparse_attention"]["mrope_interleaved"] = False
    with pytest.raises(ValueError, match="interleaved"):
        ModelConfig.from_dict(config)


def test_quantization_metadata_is_enforced():
    config = _config()
    validate_exl3_quantization(config["quantization_config"])
    for key, value in (("codebook", "mul0"), ("bits", 3), ("out_scales", "sometimes"), ("head_bits", 9)):
        quant = copy.deepcopy(config["quantization_config"])
        quant[key] = value
        with pytest.raises(ValueError):
            validate_exl3_quantization(quant)
    config["quantization_config"]["quant_method"] = "fp8"
    with pytest.raises(ValueError, match="EXL3"):
        ModelConfig.from_dict(config)


def test_trellis_bitrate_decoding():
    assert exl3_bits_from_tile_i16(64, allowed=EXL3_EXPERT_BITS) == 4
    assert exl3_bits_from_tile_i16(96, allowed=EXL3_DENSE_BITS) == 6
    assert exl3_bits_from_tile_i16(80, allowed=EXL3_DENSE_BITS) == 5
    assert exl3_bits_from_tile_i16(40, allowed=EXL3_DENSE_BITS) == 2.5
    with pytest.raises(ValueError, match="tile width"):
        exl3_bits_from_tile_i16(0, allowed=EXL3_DENSE_BITS)
    with pytest.raises(ValueError, match="unsupported"):
        exl3_bits_from_tile_i16(72, allowed=EXL3_DENSE_BITS)


def test_uniform_k4_routed_preflight_and_dense_bits(tmp_path):
    root = _write_compact_checkpoint(tmp_path / "ckpt", routed_bits=4,
                                     dense_bits={"attn_q_a": 6, "dense_ffn_up": 5, "lm_head": 6})
    bits = inspect_exl3_layer_bits(root, hidden_size=32, intermediate_size=32)
    assert bits is not None and len(bits) == 42
    assert bits[0] is None and all(value == 4 for value in bits[1:])
    dense = inspect_dense_trellis_bits(root)
    assert sorted(dense.values()) == [5, 6, 6]
    assert dense["lm_head.trellis"] == 6
    assert dense["model.layers.0.attn_q_a.trellis"] == 6


def test_preflight_rejects_mixed_bitrate_and_bad_geometry(tmp_path):
    root = _write_compact_checkpoint(tmp_path / "mixed", routed_bits=4)
    path = root / "model.safetensors"
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    tensors["model.layers.5.mlp.experts.0.gate_proj.trellis"] = _trellis(32, 32, 6)
    save_file(tensors, str(path))
    with pytest.raises(ValueError, match="mixed-bitrate"):
        inspect_exl3_layer_bits(root, hidden_size=32, intermediate_size=32)

    root = tmp_path / "grid"
    root.mkdir()
    tensors = {}
    for layer in range(1, 42):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"model.layers.{layer}.mlp.experts.0.{proj}.trellis"] = torch.zeros((2, 2, 64), dtype=torch.int16)
    tensors["model.layers.1.mlp.experts.0.gate_proj.trellis"] = torch.zeros((1, 1, 64), dtype=torch.int16)
    save_file(tensors, str(root / "model.safetensors"))
    with pytest.raises(ValueError, match="tile grid"):
        inspect_exl3_layer_bits(root, hidden_size=32, intermediate_size=32)

    root = _write_compact_checkpoint(tmp_path / "dtype", routed_bits=4)
    with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as handle:
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    tensors["model.layers.3.mlp.experts.0.gate_proj.trellis"] = torch.zeros((2, 2, 64), dtype=torch.int32)
    save_file(tensors, str(root / "model.safetensors"))
    with pytest.raises(ValueError, match="I16"):
        inspect_exl3_layer_bits(root, hidden_size=32, intermediate_size=32)


def test_preflight_requires_every_moe_layer_and_no_layer0_experts(tmp_path):
    root = tmp_path / "missing"
    root.mkdir()
    tensors = {}
    for layer in range(2, 42):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"model.layers.{layer}.mlp.experts.0.{proj}.trellis"] = torch.zeros((2, 2, 64), dtype=torch.int16)
    save_file(tensors, str(root / "model.safetensors"))
    with pytest.raises(ValueError, match="layers.1: missing"):
        inspect_exl3_layer_bits(root, hidden_size=32, intermediate_size=32)

    root = tmp_path / "dense_layer"
    root.mkdir()
    tensors = {}
    for layer in range(0, 42):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"model.layers.{layer}.mlp.experts.0.{proj}.trellis"] = torch.zeros((2, 2, 64), dtype=torch.int16)
    save_file(tensors, str(root / "model.safetensors"))
    with pytest.raises(ValueError, match="layers.0"):
        inspect_exl3_layer_bits(root, hidden_size=32, intermediate_size=32)


def test_preflight_checks_mul1_sentinel_through_index(tmp_path):
    root = _write_compact_checkpoint(tmp_path / "indexed", routed_bits=4)
    index = {"metadata": {}, "weight_map": {}}
    from safetensors import safe_open
    with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as handle:
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    tensors["model.layers.5.mlp.experts.0.gate_proj.mul1"] = torch.tensor(0, dtype=torch.int32)
    save_file(tensors, str(root / "model.safetensors"))
    index["weight_map"] = {key: "model.safetensors" for key in tensors}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="MUL1 sentinel"):
        inspect_exl3_layer_bits(root, hidden_size=32, intermediate_size=32)


def test_expert_byte_accounting_is_three_trellises_per_weight():
    # K=4: 1536x1536 expert projection is 2 bytes per weight (8 * 4 / 16).
    assert _expert_trellis_bytes(1536, 1536, 1, 4) == 3 * 1536 * 1536 * 8 // 16
    assert _expert_trellis_bytes(1536, 1536, 512, 4) * 41 == 74289512448


def test_engram_table_bytes_require_mul1_k4_format(tmp_path):
    from hyperflare_recipes.recipes.hy41.exl3 import _engram_table_bytes

    config = _config()
    (tmp_path / "config.json").write_text(json.dumps(config))
    table = {"model.layers.1.engram_layer.multi_head_embedding.embedding.trellis":
             torch.zeros((4, 25), dtype=torch.int16)}
    save_file(table, str(tmp_path / "ngram_embedding.safetensors"),
              metadata={"format": "exl3_ngram_trellis", "K": "4", "codebook": "mul1", "row_dim": "96"})
    expected_rows = sum(
        size for layer in ENGRAM_WEIGHT_LAYERS
        for order in config["text_config"]["engram_layer_head_vocab_sizes"][str(layer + 1)]
        for size in order
    )
    assert _engram_table_bytes(tmp_path) == expected_rows * 25 * 2
    save_file(table, str(tmp_path / "ngram_embedding.safetensors"),
              metadata={"format": "exl3_ngram_trellis", "K": "4", "codebook": "mul1", "row_dim": "128"})
    with pytest.raises(ValueError, match="96-dim"):
        _engram_table_bytes(tmp_path)


@pytest.mark.skipif(not _SNAPSHOT_PRESENT, reason="set FLARE_HY41_EXL3_SNAPSHOT to the local Hy4.1 EXL3 snapshot")
def test_published_checkpoint_preflight_and_device_bytes():
    root = Path(_EXL3_SNAPSHOT)
    config = json.loads((root / "config.json").read_text())
    model = ModelConfig.from_dict(config)
    bits = inspect_exl3_layer_bits(root)
    assert bits is not None and bits[0] is None and set(bits[1:]) == {4}
    dense = inspect_dense_trellis_bits(root)
    assert set(dense.values()) == {5, 6}
    estimate = estimate_exl3_checkpoint_bytes(root, config)
    assert estimate.layer_expert_bits == (4,) * 41
    assert estimate.routed_experts_bytes == 74289512448
    assert estimate.engram_table_bytes == 33000320800
    assert 76 << 30 < estimate.device_bytes_no_vision < 80 << 30
    assert estimate.device_bytes - estimate.device_bytes_no_vision < 1 << 30


def test_mhc_accepts_hidden_3072_and_ihc_pre_only_kernels():
    from b12x.norm import mhc
    from b12x.norm.mhc import _impl, _kernels
    if not callable(getattr(mhc, "ihc_mix", None)):
        pytest.skip("requires local-inference-lab/flashinfer@main (b12x iHC kernels)")

    assert 3072 in _impl.MHC_SUPPORTED_HIDDEN_SIZES
    assert 3072 in _impl._COLLAPSE_SUPPORTED_HIDDEN_SIZES
    assert 3072 in _kernels._SUPPORTED_HIDDEN_SIZES
    assert callable(mhc.ihc_mix) and callable(mhc.ihc_apply) and callable(mhc.ihc_head_collapse)
    assert mhc.IHC_MIXES == 8 and mhc.IHC_MULT == 4


def test_engram_hy41_ngram_table_lookup():
    pytest.importorskip(
        "b12x.sequence.engram._ngram",
        reason="requires local-inference-lab/flashinfer@main (b12x Engram kernels)",
        exc_type=ImportError,
    )
    from b12x.sequence.engram import _ngram

    assert _ngram.NGRAM_HEAD_DIM == 96 and _ngram.NGRAM_HEADS == 16 and _ngram.NGRAM_WORDS == 25
    assert callable(_ngram.ngram_hash) and callable(_ngram.ngram_dequant)


def test_compressed_mla_accepts_head_dim_256():
    from b12x.attention._shared.mla import traits
    if not hasattr(traits.ModelType, "HY41"):
        pytest.skip("requires local-inference-lab/flashinfer@main (b12x Hy4.1 kernels)")

    assert traits.infer_model_type(256, torch.float16) == (
        traits.ModelType.HY41,
        traits.ComputeMode.BF16,
        traits.ScaleFormat.FP16_RECORD,
    )
    unified = traits.make_unified_traits(
        traits.ModelType.HY41, traits.ComputeMode.BF16, traits.ScaleFormat.FP16_RECORD
    )
    assert (unified.d_nope, unified.d_rope, unified.d_v) == (512, 64, 512)
    assert unified.kv_gmem_stride == 1152


def test_dsa_indexer_accepts_kpool4_topk2048():
    pytest.importorskip(
        "b12x.attention.dsa_indexer.hy41_kpool",
        reason="requires local-inference-lab/flashinfer@main (b12x Hy4.1 kernels)",
        exc_type=ImportError,
    )
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer import hy41_kpool

    # The recipe uses the standalone hy41_kpool kernels; it never passes
    # index_kpool into dsa_indexer.Caps.  Assert the kernel geometry and that
    # the paged indexer accepts the Hy4.1 topk=2048 budget.
    assert hy41_kpool.INDEX_KPOOL == 4 and hy41_kpool.INDEX_TOPK == 2048
    assert "topk" in dsa_indexer.Caps.__dataclass_fields__
    # The paged indexer accepts the topk=2048 budget.  The kpool-4 path runs
    # through the standalone hy41_kpool kernels, so this does not pass an
    # index_kpool selector into dsa_indexer.Caps.
    caps = dsa_indexer.Caps(
        device="cpu", num_q_heads=16, max_q_rows=8, max_page_table_width=256,
        topk=2048, mode="prefill", cache_format="fp8",
    )
    assert caps.topk == 2048


def test_latent_moe_geometry_is_inside_component_bounds():
    from b12x.moe._fused_router_topk import FUSED_ROUTER_TOPK_MAX_EXPERTS, FUSED_ROUTER_TOPK_MAX_K
    from hyperflare_recipes.components.moe import supports_fused_moe_combine_norm

    assert TEXT_GEOMETRY["n_routed_experts"] <= FUSED_ROUTER_TOPK_MAX_EXPERTS
    assert TEXT_GEOMETRY["num_experts_per_tok"] <= FUSED_ROUTER_TOPK_MAX_K
    assert supports_fused_moe_combine_norm(hidden_size=TEXT_GEOMETRY["hidden_size"], top_k=16)
    # The LatentMoE expert width (1536) is a legal fused MoE intermediate width.
    assert TEXT_GEOMETRY["routed_expert_hidden_size"] % 128 == 0
    assert TEXT_GEOMETRY["moe_intermediate_size"] % 128 == 0
