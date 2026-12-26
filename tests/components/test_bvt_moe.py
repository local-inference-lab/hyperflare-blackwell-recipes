# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for fail-closed standalone Hugging Face BVT (PAIR8K) loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperflare_recipes.components.bvt_moe import (
    detect_bvt_checkpoint,
    estimate_bvt_rank_bytes,
)


def _write_fake_bvt_checkpoint(
    root: Path,
    *,
    layers: tuple[int, ...] = (3, 4),
    tp_degree: int = 2,
    omit_file_for: tuple[int, int] | None = None,
    fmt: str = "bvt_v33_pair8k",
    codebook: str = "e4m3_pair8k",
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "glm_loop",
        "quantization_config": {
            "quant_method": "bvt",
            "format": fmt,
            "codebook": codebook,
            "tp_degree": tp_degree,
            "bvt_manifest": "bvt_manifest.json",
            "pair8k_lut_sha256": "a" * 64,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    shards = []
    for li in layers:
        for rk in range(tp_degree):
            fname = f"bvt_layer_{li:02d}_r{rk}.safetensors"
            if omit_file_for != (li, rk):
                (root / fname).write_bytes(b"0" * 128)
            prefix = f"model.layers.{li}.mlp.bvt_tp{tp_degree}_r{rk}"
            shards.append(
                {
                    "layer": li,
                    "rank": rk,
                    "file": fname,
                    "key_mapping": {
                        k: f"{prefix}.{k}"
                        for k in (
                            "w1_codes",
                            "w1_expert_offsets",
                            "w1_expert_rates",
                            "w1_row_scales",
                            "w2_codes",
                            "w2_expert_offsets",
                            "w2_expert_rates",
                            "w2_row_scales",
                            "pair8k_lut_u16",
                        )
                    },
                    "meta": {
                        "num_experts": 16,
                        "hidden_in": 512,
                        "intermediate": 128,
                        "clamp_scale": 0.0,
                        "byte_ledger": {
                            "total_resident_bytes": 1024,
                            "lut_bytes": 8192,
                        },
                    },
                }
            )
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "format": fmt,
        "codebook": codebook,
        "tp_degree": tp_degree,
        "layers": list(layers),
        "ranks": list(range(tp_degree)),
        "pair8k_lut_sha256": "a" * 64,
        "shards": shards,
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_non_bvt_checkpoint_returns_none(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "mxfp8"}}),
        encoding="utf-8",
    )
    assert detect_bvt_checkpoint(tmp_path) is None


def test_missing_manifest_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "bvt"}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="bvt_manifest.json"):
        detect_bvt_checkpoint(tmp_path)


def test_missing_layer_or_shard_file_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path / "missing_layer", layers=(3,), tp_degree=2)
    with pytest.raises(FileNotFoundError, match="layer=4"):
        detect_bvt_checkpoint(
            tmp_path / "missing_layer", expected_layers=(3, 4), world_size=2
        )

    _write_fake_bvt_checkpoint(
        tmp_path / "missing_file", layers=(3, 4), tp_degree=2, omit_file_for=(4, 1)
    )
    with pytest.raises(FileNotFoundError, match="bvt_layer_04_r1.safetensors"):
        detect_bvt_checkpoint(
            tmp_path / "missing_file", expected_layers=(3, 4), world_size=2
        )


def test_tp_degree_mismatch_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path, layers=(3, 4), tp_degree=4)
    with pytest.raises(ValueError, match="tp_degree=4"):
        detect_bvt_checkpoint(tmp_path, expected_layers=(3, 4), world_size=2)


def test_unsupported_format_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(
        tmp_path, fmt="bvt_v99_unknown", codebook="unknown_cb", tp_degree=2
    )
    with pytest.raises(ValueError, match="Unsupported BVT checkpoint"):
        detect_bvt_checkpoint(tmp_path, world_size=2)


def test_valid_pair8k_checkpoint_and_byte_estimate(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path, layers=(3, 4), tp_degree=2)
    src = detect_bvt_checkpoint(tmp_path, expected_layers=(3, 4), world_size=2)
    assert src is not None
    assert src.tp_degree == 2
    assert src.layers == (3, 4)
    assert src.lut_sha256 == "a" * 64
    assert len(src.manifest_sha256) == 64
    assert estimate_bvt_rank_bytes(src, rank=0) == 2 * (1024 + 8192)
    assert src.require_shard(3, 0).meta.get("w2_output_h512_fused", False) is False


def test_general_codebook_contract_v1(tmp_path: Path) -> None:
    root = tmp_path / "custom_cb"
    root.mkdir(parents=True, exist_ok=True)
    lut_sha = "b" * 64
    cfg = {
        "model_type": "nemotron_h",
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_e4m3_v1",
            "format": "bvt_v33_pair8k",
            "codebook": "custom_kmeans_v2",
            "tp_degree": 1,
            "bvt_manifest": "bvt_manifest.json",
            "lut": {
                "tensor_name": "codebook_lut_u16",
                "lut_entries": 4096,
                "num_luts": 8,
                "sign_xor_mode": "none",
                "sha256": lut_sha,
            },
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "bvt_layer_00_r0.safetensors").write_bytes(b"0" * 64)
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "format": "bvt_v33_pair8k",
        "codebook": "custom_kmeans_v2",
        "tp_degree": 1,
        "layers": [0],
        "ranks": [0],
        "lut": cfg["quantization_config"]["lut"],
        "shards": [
            {
                "layer": 0,
                "rank": 0,
                "file": "bvt_layer_00_r0.safetensors",
                "key_mapping": {
                    k: f"model.layers.0.mlp.bvt_tp1_r0.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                    )
                },
                "meta": {
                    "num_experts": 16,
                    "hidden_in": 512,
                    "intermediate": 128,
                    "activation": "relu2",
                    "clamp_scale": 16.0,
                    "lut": cfg["quantization_config"]["lut"],
                    "byte_ledger": {"total_resident_bytes": 2048, "lut_bytes": 65536},
                },
            }
        ],
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    src = detect_bvt_checkpoint(root, expected_layers=(0,), world_size=1)
    assert src is not None
    assert src.codec_contract == "bvt_pair_e4m3_v1"
    assert src.codebook == "custom_kmeans_v2"
    assert src.lut_sha256 == lut_sha
    assert estimate_bvt_rank_bytes(src, rank=0) == 2048 + 65536


def test_unknown_codec_contract_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path, tp_degree=1)
    m_path = tmp_path / "bvt_manifest.json"
    m = json.loads(m_path.read_text(encoding="utf-8"))
    m["codec_contract"] = "bvt_unknown_v9"
    m_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported BVT checkpoint"):
        detect_bvt_checkpoint(tmp_path, world_size=1)


def test_top_level_manifest_defaults_propagate_to_shards(tmp_path: Path) -> None:
    root = tmp_path / "top_level_meta"
    root.mkdir(parents=True, exist_ok=True)
    lut_sha = "c" * 64
    cfg = {
        "model_type": "glm_loop",
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_e4m3_v1",
            "tp_degree": 1,
            "bvt_manifest": "bvt_manifest.json",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    for li in (0, 1):
        (root / f"bvt_layer_{li:02d}_r0.safetensors").write_bytes(b"0" * 64)
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "tp_degree": 1,
        "hidden_in": 6144,
        "intermediate": 512,
        "num_experts": 256,
        "activation": "relu2",
        "clamp_scale": 16.0,
        "apply_h128_in": False,
        "apply_h128_mid": True,
        "w2_output_h512_fused": False,
        "lut": {
            "tensor_name": "codebook_lut_u16",
            "dtype": "e4m3x2",
            "lut_entries": 4096,
            "num_luts": 8,
            "sign_xor_mode": "pair_msb",
            "sha256": lut_sha,
        },
        "shards": [
            {
                "layer": 0,
                "rank": 0,
                "file": "bvt_layer_00_r0.safetensors",
                "key_mapping": {
                    k: f"l0.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                    )
                },
                # Omit activation / clamp_scale / lut / apply_h128_* at shard level.
                "meta": {"byte_ledger": {"total_resident_bytes": 1000}},
            },
            {
                "layer": 1,
                "rank": 0,
                "file": "bvt_layer_01_r0.safetensors",
                "key_mapping": {
                    k: f"l1.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                    )
                },
                # Shard-level override takes precedence over top-level defaults.
                "meta": {
                    "clamp_scale": 0.0,
                    "lut": {"sign_xor_mode": "none"},
                    "byte_ledger": {"total_resident_bytes": 2000},
                },
            },
        ],
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    src = detect_bvt_checkpoint(root, expected_layers=(0, 1), world_size=1)
    assert src is not None
    m0 = src.resolve_shard_meta(src.require_shard(0, 0))
    m1 = src.resolve_shard_meta(src.require_shard(1, 0))
    assert m0["activation"] == "relu2"
    assert m0["clamp_scale"] == 16.0
    assert m0["apply_h128_in"] is False
    assert m0["apply_h128_mid"] is True
    assert m0["w2_output_h512_fused"] is False
    assert m0["lut"]["lut_entries"] == 4096
    assert m0["lut"]["num_luts"] == 8
    assert m0["lut"]["sign_xor_mode"] == "pair_msb"
    assert m0["lut"]["sha256"] == lut_sha
    assert m1["activation"] == "relu2"
    assert m1["clamp_scale"] == 0.0
    assert m1["lut"]["sign_xor_mode"] == "none"
    assert m1["lut"]["sha256"] == lut_sha
    # lut_bytes omitted in byte_ledger -> computed as 4096 * 2 * 8 = 65536 per layer.
    assert estimate_bvt_rank_bytes(src, rank=0) == (1000 + 65536) + (2000 + 65536)
