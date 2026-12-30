# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Small's preparation identity and strict checkpoint validation."""

import hashlib
import json
from pathlib import Path

import pytest

from hyperflare_recipes.recipes.inkling2.bootstrap import (
    preparation_identity,
    preparation_identity_payload,
)
from hyperflare_recipes.recipes.inkling2.config import ModelConfig, TextConfig


@pytest.fixture
def small():
    return json.loads((Path(__file__).parent / "fixtures/inkling2_small_nvfp4_config.json").read_text())


def test_small_preparation_identity(small):
    model = ModelConfig.from_dict(small)
    assert type(model.text) is TextConfig
    assert model.text.cache_config is model.text
    headers = ["00" * 32]
    payload = preparation_identity_payload(model, headers, world_size=4, decoder_layers=48)
    assert payload["contract"] == "inkling2.paged-text.v2"
    base_digest = preparation_identity(model, headers, world_size=4, decoder_layers=48)
    assert base_digest == hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()

    # Every preparation option that changes weights or execution graphs must mutate the identity.
    variants = (
        dict(draft_head_quantization="nvfp4"),
        dict(draft_body_quantization="mxfp8"),
        dict(markov_head_quantization="fp8"),
        dict(online_mxfp8=True, online_mxfp8_scope="all"),
        dict(online_mxfp8=True, online_mxfp8_scope="with-vocabulary-head"),
        dict(expert_scale_compression="csf"),
        dict(row_shard_prefill=True),
        dict(prefill_a16_max_tokens=2048),
    )
    digests = {base_digest}
    for kwargs in variants:
        digest = preparation_identity(model, headers, world_size=4, decoder_layers=48, **kwargs)
        assert digest not in digests, f"identity collision for {kwargs}"
        digests.add(digest)


@pytest.mark.parametrize("flag", ["pre_norm_pre_affine", "final_norm_pre_affine"])
def test_small_requires_explicit_affine_flags(small, flag):
    del small["text_config"][flag]
    with pytest.raises(ValueError, match=flag):
        ModelConfig.from_dict(small)


def test_small_rejects_parameter_groups_without_nvfp4(small):
    small["quantization_config"] = {"model": {"parameter_groups": [{"tensors": ["weight"]}]}}
    with pytest.raises(ValueError, match="NVFP4"):
        ModelConfig.from_dict(small)


def test_small_does_not_load_mini_precision_sidecar(small, tmp_path):
    del small["quantization_config"]
    (tmp_path / "config.json").write_text(json.dumps(small))
    (tmp_path / "hf_quant_config.json").write_text('{"quant_algo": "NVFP4"}')
    with pytest.raises(ValueError, match="NVFP4"):
        ModelConfig.load(tmp_path)


def test_small_rejects_loop_geometry(small):
    small["text_config"]["loop_config"] = dict(core_start=6, core_end=18, num_passes=3, gate_rank=64)
    with pytest.raises(ValueError, match="unsupported fields: loop_config"):
        ModelConfig.from_dict(small)


def test_small_rejects_mini_expert_geometry(small):
    small["text_config"].update(hidden_size=2304, intermediate_size=1152, n_routed_experts=128)
    with pytest.raises(ValueError, match="geometry"):
        ModelConfig.from_dict(small)


@pytest.mark.parametrize(
    "qcfg",
    [
        {"quant_algo": "NVFP4"},
        {"quant_algo": "MXFP8"},
        {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
                "model.language_model.layers.40.mlp.experts": {"quant_algo": "MXFP8"},
            },
        },
        {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
    ],
)
def test_small_accepts_nvfp4_mxfp8_and_mixed_precision(small, qcfg):
    small["quantization_config"] = qcfg
    model = ModelConfig.from_dict(small)
    assert model.quantization["quant_algo"] == qcfg["quant_algo"]


@pytest.mark.parametrize(
    "qcfg,match",
    [
        ({"quant_algo": "FP8"}, "NVFP4, MXFP8, or MIXED_PRECISION"),
        ({"quant_algo": "MIXED_PRECISION", "quantized_layers": []}, "mapping"),
    ],
)
def test_small_rejects_unsupported_or_malformed_quant_algo(small, qcfg, match):
    small["quantization_config"] = qcfg
    with pytest.raises(ValueError, match=match):
        ModelConfig.from_dict(small)


def _write_indexed_replacement(directory: Path, config: dict, weight_map: dict[str, str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map})
    )
    return directory


def test_small_inspect_replacement_handles_csf_for_mxfp8_and_mixed(small, tmp_path):
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters, ParameterContext
    from hyperflare_recipes.recipes.inkling2.recipe import RECIPE, inspect_replacement
    from ignition.cli import UsageError

    base = RECIPE.checkpoints[0]
    assert "csf" in base.scale_compressed_device_bytes
    num_layers = small["text_config"]["num_hidden_layers"]

    nvfp4_dir = tmp_path / "nvfp4"
    nvfp4_dir.mkdir()
    (nvfp4_dir / "config.json").write_text(json.dumps(small))
    assert inspect_replacement(nvfp4_dir, base) is None

    mxfp8_dir = tmp_path / "mxfp8"
    mxfp8_dir.mkdir()
    (mxfp8_dir / "config.json").write_text(json.dumps(dict(small, quantization_config={"quant_algo": "MXFP8"})))
    adjusted_mx = inspect_replacement(mxfp8_dir, base)
    assert adjusted_mx is not None
    assert dict(adjusted_mx.scale_compressed_device_bytes) == {}
    with pytest.raises(UsageError, match="does not prepare this scale encoding"):
        ExpertScaleCompressionParameters(encoding="csf").validate(
            ParameterContext(checkpoint=adjusted_mx, recipe=RECIPE, world_size=4)
        )

    # Indexed MIXED_PRECISION with all MXFP8 routed experts and NVFP4 attention o_proj:
    # attention weight_scale_2 must not make CSF eligible because the loader rejects it.
    mxfp8_experts_weight_map = {
        f"model.language_model.layers.{layer}.mlp.experts.0.up_proj.{suffix}": "model-00001-of-00001.safetensors"
        for layer in range(num_layers)
        for suffix in ("weight", "weight_scale")
    }
    mxfp8_experts_weight_map["model.language_model.layers.0.self_attn.o_proj.weight"] = (
        "model-00001-of-00001.safetensors"
    )
    mxfp8_experts_weight_map["model.language_model.layers.0.self_attn.o_proj.weight_scale_2"] = (
        "model-00001-of-00001.safetensors"
    )
    mixed_attn_only_dir = _write_indexed_replacement(
        tmp_path / "mixed_indexed_mxfp8_experts_nvfp4_attn",
        dict(small, quantization_config={"quant_algo": "MIXED_PRECISION"}),
        mxfp8_experts_weight_map,
    )
    adjusted_attn_only = inspect_replacement(mixed_attn_only_dir, base)
    assert adjusted_attn_only is not None
    assert dict(adjusted_attn_only.scale_compressed_device_bytes) == {}
    with pytest.raises(UsageError, match="does not prepare this scale encoding"):
        ExpertScaleCompressionParameters(encoding="csf").validate(
            ParameterContext(checkpoint=adjusted_attn_only, recipe=RECIPE, world_size=4)
        )

    # Companion indexed MIXED_PRECISION with one NVFP4 routed expert layer (layer 0 NVFP4, rest MXFP8):
    # CSF stays eligible and capped at replacement.device_bytes.
    mixed_with_nvfp4_expert_map = dict(mxfp8_experts_weight_map)
    mixed_with_nvfp4_expert_map["model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale_2"] = (
        "model-00001-of-00001.safetensors"
    )
    mixed_indexed_dir = _write_indexed_replacement(
        tmp_path / "mixed_indexed_one_nvfp4_layer",
        dict(small, quantization_config={"quant_algo": "MIXED_PRECISION"}),
        mixed_with_nvfp4_expert_map,
    )
    adjusted_mixed_indexed = inspect_replacement(mixed_indexed_dir, base)
    assert adjusted_mixed_indexed is not None
    assert dict(adjusted_mixed_indexed.scale_compressed_device_bytes) == {"csf": base.device_bytes}
    ExpertScaleCompressionParameters(encoding="csf").validate(
        ParameterContext(checkpoint=adjusted_mixed_indexed, recipe=RECIPE, world_size=4)
    )


def test_small_inspect_replacement_mixed_precision_quantized_layers_fallback_and_fail_closed(small, tmp_path):
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters, ParameterContext
    from hyperflare_recipes.recipes.inkling2.recipe import RECIPE, inspect_replacement
    from ignition.cli import UsageError

    base = RECIPE.checkpoints[0]
    num_layers = small["text_config"]["num_hidden_layers"]

    # Complete per-layer quantized_layers (no index): all MXFP8 routed experts + NVFP4 attention o_proj -> reject CSF.
    all_mxfp8_qlayers = {
        f"model.language_model.layers.{layer}.mlp.experts": {"quant_algo": "MXFP8"}
        for layer in range(num_layers)
    }
    all_mxfp8_qlayers["model.language_model.layers.0.self_attn.o_proj"] = {"quant_algo": "NVFP4"}
    qlayers_mxfp8_dir = tmp_path / "qlayers_all_mxfp8"
    qlayers_mxfp8_dir.mkdir()
    (qlayers_mxfp8_dir / "config.json").write_text(
        json.dumps(
            dict(
                small,
                quantization_config={"quant_algo": "MIXED_PRECISION", "quantized_layers": all_mxfp8_qlayers},
            )
        )
    )
    adjusted_q_mx = inspect_replacement(qlayers_mxfp8_dir, base)
    assert adjusted_q_mx is not None
    assert dict(adjusted_q_mx.scale_compressed_device_bytes) == {}
    with pytest.raises(UsageError, match="does not prepare this scale encoding"):
        ExpertScaleCompressionParameters(encoding="csf").validate(
            ParameterContext(checkpoint=adjusted_q_mx, recipe=RECIPE, world_size=4)
        )

    # Complete per-layer quantized_layers with layer 0 NVFP4 and remaining layers MXFP8 -> accept CSF.
    one_nvfp4_qlayers = dict(all_mxfp8_qlayers)
    one_nvfp4_qlayers["model.language_model.layers.0.mlp.experts"] = {"quant_algo": "NVFP4"}
    qlayers_nvfp4_dir = tmp_path / "qlayers_one_nvfp4"
    qlayers_nvfp4_dir.mkdir()
    (qlayers_nvfp4_dir / "config.json").write_text(
        json.dumps(
            dict(
                small,
                quantization_config={"quant_algo": "MIXED_PRECISION", "quantized_layers": one_nvfp4_qlayers},
            )
        )
    )
    adjusted_q_fp4 = inspect_replacement(qlayers_nvfp4_dir, base)
    assert adjusted_q_fp4 is not None
    assert dict(adjusted_q_fp4.scale_compressed_device_bytes) == {"csf": base.device_bytes}
    ExpertScaleCompressionParameters(encoding="csf").validate(
        ParameterContext(checkpoint=adjusted_q_fp4, recipe=RECIPE, world_size=4)
    )

    # Complete per-expert projection keys in quantized_layers with layer 0 NVFP4 -> accept CSF.
    per_expert_qlayers = {
        f"model.language_model.layers.{layer}.mlp.experts.0.up_proj": {
            "quant_algo": "NVFP4" if layer == 0 else "MXFP8"
        }
        for layer in range(num_layers)
    }
    qlayers_per_expert_dir = tmp_path / "qlayers_per_expert_one_nvfp4"
    qlayers_per_expert_dir.mkdir()
    (qlayers_per_expert_dir / "config.json").write_text(
        json.dumps(
            dict(
                small,
                quantization_config={"quant_algo": "MIXED_PRECISION", "quantized_layers": per_expert_qlayers},
            )
        )
    )
    adjusted_q_pe = inspect_replacement(qlayers_per_expert_dir, base)
    assert adjusted_q_pe is not None
    assert dict(adjusted_q_pe.scale_compressed_device_bytes) == {"csf": base.device_bytes}
    ExpertScaleCompressionParameters(encoding="csf").validate(
        ParameterContext(checkpoint=adjusted_q_pe, recipe=RECIPE, world_size=4)
    )

    # Missing or incomplete quantized_layers without a safetensors index fail closed.
    for name, qcfg in (
        ("missing_qlayers", {"quant_algo": "MIXED_PRECISION"}),
        (
            "incomplete_qlayers",
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
                    "model.language_model.layers.1.mlp.experts": {"quant_algo": "MXFP8"},
                },
            },
        ),
    ):
        fail_dir = tmp_path / name
        fail_dir.mkdir()
        (fail_dir / "config.json").write_text(json.dumps(dict(small, quantization_config=qcfg)))
        adjusted_fail = inspect_replacement(fail_dir, base)
        assert adjusted_fail is not None
        assert dict(adjusted_fail.scale_compressed_device_bytes) == {}
        with pytest.raises(UsageError, match="does not prepare this scale encoding"):
            ExpertScaleCompressionParameters(encoding="csf").validate(
                ParameterContext(checkpoint=adjusted_fail, recipe=RECIPE, world_size=4)
            )

    # When model.safetensors.index.json is present, indexed tensor names take precedence over quantized_layers.
    mxfp8_weight_map = {
        f"model.language_model.layers.{layer}.mlp.experts.0.up_proj.{suffix}": "model-00001-of-00001.safetensors"
        for layer in range(num_layers)
        for suffix in ("weight", "weight_scale")
    }
    mxfp8_weight_map["model.language_model.layers.0.self_attn.o_proj.weight_scale_2"] = (
        "model-00001-of-00001.safetensors"
    )
    index_overrides_dir = _write_indexed_replacement(
        tmp_path / "index_overrides_qlayers",
        dict(small, quantization_config={"quant_algo": "MIXED_PRECISION", "quantized_layers": one_nvfp4_qlayers}),
        mxfp8_weight_map,
    )
    adjusted_override = inspect_replacement(index_overrides_dir, base)
    assert adjusted_override is not None
    assert dict(adjusted_override.scale_compressed_device_bytes) == {}
    with pytest.raises(UsageError, match="does not prepare this scale encoding"):
        ExpertScaleCompressionParameters(encoding="csf").validate(
            ParameterContext(checkpoint=adjusted_override, recipe=RECIPE, world_size=4)
        )


def test_mini_recipe_preserves_csf_budget_without_small_inspect_replacement(tmp_path):
    from hyperflare_recipes.recipes.inkling2.recipe import MINI_RECIPE, inspect_replacement

    assert MINI_RECIPE.inspect_replacement is None
    mini = json.loads((Path(__file__).parent / "fixtures/inkling2_mini_config.json").read_text())
    assert mini["model_type"] == "inkling2_loop"

    for checkpoint in MINI_RECIPE.checkpoints:
        assert dict(checkpoint.scale_compressed_device_bytes) == {"csf": 19_068_838_224}
        for algo in ("NVFP4", "MXFP8", "MIXED_PRECISION"):
            mini_dir = tmp_path / f"{checkpoint.alias}-{algo.lower()}"
            mini_dir.mkdir()
            (mini_dir / "config.json").write_text(
                json.dumps(dict(mini, quantization_config={"quant_algo": algo}))
            )
            assert inspect_replacement(mini_dir, checkpoint) is None


@pytest.mark.parametrize("algo", ("MXFP8", "MIXED_PRECISION"))
def test_inkling2_parallax_rejects_non_nvfp4_checkpoints(small, tmp_path, algo):
    import torch
    from hyperflare_recipes.recipes.inkling2_parallax.weights import load_inkling2_parallax_weights

    cfg = dict(small, quantization_config={"quant_algo": algo})
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Inkling-2 Parallax requires an NVFP4 checkpoint"):
        load_inkling2_parallax_weights(tmp_path, torch.device("cpu"), parallax=None, storage=None)
