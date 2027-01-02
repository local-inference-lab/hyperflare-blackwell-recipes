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


def test_hyb_n32k64_metadata_forwarding_and_int8_contract_rejected(tmp_path: Path) -> None:
    root = tmp_path / "hyb_n32k64_ds41"
    root.mkdir(parents=True, exist_ok=True)
    lut_sha = "d" * 64
    cfg = {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_e4m3_v1",
            "format": "bvt_v4_n32k64",
            "codebook": "hyb_e4m3",
            "tp_degree": 4,
            "bvt_manifest": "bvt_manifest.json",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    shards = []
    for rk in range(4):
        fname = f"bvt_layer_00_r{rk}.safetensors"
        (root / fname).write_bytes(b"0" * 64)
        shards.append(
            {
                "layer": 0,
                "rank": rk,
                "file": fname,
                "key_mapping": {
                    k: f"l0_r{rk}.{k}"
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
                "meta": {"byte_ledger": {"total_resident_bytes": 4096, "lut_bytes": 8192}},
            }
        )
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "format": "bvt_v4_n32k64",
        "codebook": "hyb_e4m3",
        "tp_degree": 4,
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": [0, 1, 3, 5, 6, 7],
        "rate_k_step": [3, 4, 5, 6, 7, 8],
        "rate_s_bits": [11, 11, 11, 10, 9, 8],
        "apply_h128_in": True,
        "apply_h128_mid": True,
        "w2_output_h512_fused": False,
        "lut": {
            "tensor_name": "codebook_lut_u16",
            "lut_entries": 4096,
            "num_luts": 1,
            "sha256": lut_sha,
        },
        "shards": shards,
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    src = detect_bvt_checkpoint(root, expected_layers=(0,), world_size=4)
    assert src is not None
    assert src.tp_degree == 4
    assert src.format == "bvt_v4_n32k64"
    assert src.codebook == "hyb_e4m3"
    m0 = src.resolve_shard_meta(src.require_shard(0, 0))
    assert m0["tile_layout"] == "hyb_n32k64"
    assert m0["sign_xor_mode"] == "hash_msb_d2"
    assert m0["rate_ids"] == [0, 1, 3, 5, 6, 7]
    assert m0["rate_k_step"] == [3, 4, 5, 6, 7, 8]
    assert m0["rate_s_bits"] == [11, 11, 11, 10, 9, 8]
    assert m0["lut"]["lut_entries"] == 4096

    # Wrong TP degree fails closed.
    with pytest.raises(ValueError, match="tp_degree=4"):
        detect_bvt_checkpoint(root, expected_layers=(0,), world_size=2)

    # Unsupported codec_contract (e.g. non-e4m3) fails closed.
    manifest["codec_contract"] = "bvt_unsupported_contract_v1"
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported BVT checkpoint"):
        detect_bvt_checkpoint(root, world_size=4)


def test_deepseek41_bvt_config_block_size_policy_and_record_tensors(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    import torch

    from ignition.parameters import ParameterContext
    from hyperflare_recipes.components import moe as moe_mod
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.config import (
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import (
        DeepSeek41Parameters,
        RECIPE,
        _inspect_trellismx_replacement,
    )
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    # 1. ModelConfig.from_dict accepts quant_method="bvt" + bvt_pair_e4m3_v1 and rejects invalid contracts.
    text_cfg = {**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE}
    valid_raw = {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": text_cfg,
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_e4m3_v1",
            "tp_degree": 2,
        },
    }
    mcfg = ModelConfig.from_dict(valid_raw)
    assert mcfg.quantization["quant_method"] == "bvt"

    bad_raw = {
        **valid_raw,
        "quantization_config": {"quant_method": "bvt", "codec_contract": "bvt_bad_v1"},
    }
    with pytest.raises(ValueError, match="Unsupported DeepSeek V4.1 BVT codec_contract"):
        ModelConfig.from_dict(bad_raw)

    # 2. DeepSeekWeightLoader.block_size falls back to 32 when weight_block_size is omitted on BVT checkpoints.
    loader = DeepSeekWeightLoader.__new__(DeepSeekWeightLoader)
    loader.config = mcfg
    loader._bvt_source = object()
    assert loader.block_size == 32

    # 3. Standalone BVT checkpoint inspection sets bvt_tp_degree, trellismx_sidecar_bytes, pins TP world size,
    #    and preserves #747 ZRA + host-staging reclaim + persistent_decode via trellismx=True policy.
    ckpt_dir = tmp_path / "ds41_bvt_tp2"
    _write_fake_bvt_checkpoint(ckpt_dir, layers=(0, 1), tp_degree=2, fmt="bvt_v4_n32k64", codebook="hyb_e4m3")
    inspected = _inspect_trellismx_replacement(ckpt_dir, RECIPE.checkpoints[0])
    assert inspected is not None
    assert inspected.bvt_tp_degree == 2
    assert inspected.trellismx_sidecar_bytes == 2 * 2 * (1024 + 8192)

    params = DeepSeek41Parameters(row_shard_prefill=True, row_shard_attention=True)
    fake_gpu = SimpleNamespace(index=0, capability=(12, 0), total_bytes=96 << 30, free_bytes=90 << 30, integrated=False)
    ctx_tp2 = ParameterContext(
        recipe=RECIPE,
        checkpoint=inspected,
        root=params,
        gpus=(fake_gpu, fake_gpu),
        world_size=2,
    )
    assert params.filter_world_sizes((1, 2, 3, 4, 6), ctx_tp2) == (2,)
    assert params.adjust_headroom_bytes(8 << 30, ctx_tp2) == 0
    pol_tp2 = params.resolve_policy(ctx_tp2)
    assert pol_tp2.memory.zero_rep_attention is True
    assert pol_tp2.memory.embed_host is True
    assert pol_tp2.decode.persistent_decode is True

    # PreparationConfig enforces bvt_tp_degree and passes trellismx=True into resolved policy.
    prep_cfg = PreparationConfig(
        parameters=params,
        devices=(0, 1),
        is_sm121=False,
        bvt_tp_degree=2,
    )
    assert prep_cfg.policy is not None
    assert prep_cfg.policy.memory.zero_rep_attention is True
    assert prep_cfg.policy.decode.persistent_decode is True
    with pytest.raises(ValueError):
        PreparationConfig(parameters=params, devices=(0, 1, 2, 3), is_sm121=False, bvt_tp_degree=2)

    # 4. record_routed_expert_tensors records p8.runtime.persistent_tensors.
    recorded: list[torch.Tensor] = []
    monkeypatch.setattr(moe_mod, "record_numeric_tensor", lambda t: recorded.append(t))
    t_codes = torch.zeros((16,), dtype=torch.uint8)
    t_lut = torch.zeros((32,), dtype=torch.uint8)
    fake_rt = SimpleNamespace(
        persistent_tensors=("w1_codes", "pair8k_lut_u8"),
        w1_codes=t_codes,
        pair8k_lut_u8=t_lut,
    )
    fake_experts = SimpleNamespace(
        _impl=SimpleNamespace(
            representation=SimpleNamespace(
                value=SimpleNamespace(p8=SimpleNamespace(runtime=fake_rt), trellis=None)
            )
        )
    )
    moe_mod.record_routed_expert_tensors(fake_experts)
    assert recorded == [t_codes, t_lut]


@pytest.mark.parametrize("escape", ["../outside.bin", "sub/../../outside.bin", "absolute"])
@pytest.mark.parametrize("field", ["manifest", "shard"])
def test_declared_paths_must_stay_inside_checkpoint(tmp_path: Path, field: str, escape: str) -> None:
    root = tmp_path / "ckpt"
    _write_fake_bvt_checkpoint(root)
    (root / "sub").mkdir()
    outside = tmp_path / "outside.bin"
    name = str(outside) if escape == "absolute" else escape
    target = root / ("config.json" if field == "manifest" else "bvt_manifest.json")
    doc = json.loads(target.read_text())
    if field == "manifest":
        # A valid manifest outside the checkpoint, so only the path check can reject it.
        outside.write_bytes((root / "bvt_manifest.json").read_bytes())
        doc["quantization_config"]["bvt_manifest"] = name
    else:
        outside.write_bytes(b"0" * 128)
        doc["shards"][0]["file"] = name
    target.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="must stay inside"):
        detect_bvt_checkpoint(root)


def test_hugging_face_cache_symlinks_are_accepted(tmp_path: Path) -> None:
    root = tmp_path / "snapshots" / "rev"
    _write_fake_bvt_checkpoint(root)
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    for i, path in enumerate(sorted(root.iterdir())):
        path.rename(blobs / str(i))
        path.symlink_to(Path("../../blobs") / str(i))
    source = detect_bvt_checkpoint(root)
    assert source is not None and source.layers == (3, 4)


def test_bvt_tp_degree_and_config_validation_fail_closed(tmp_path: Path) -> None:
    from hyperflare_recipes.recipes.deepseek41.config import (
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )

    # 1. Explicit tp_degree=0 in manifest must NOT silently fall back to config.json tp_degree.
    root_zero = tmp_path / "zero_tp"
    _write_fake_bvt_checkpoint(root_zero, tp_degree=2)
    m_path = root_zero / "bvt_manifest.json"
    m = json.loads(m_path.read_text(encoding="utf-8"))
    m["tp_degree"] = 0
    m_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid tp_degree=0"):
        detect_bvt_checkpoint(root_zero)

    # 2. Boolean tp_degree is rejected.
    root_bool = tmp_path / "bool_tp"
    _write_fake_bvt_checkpoint(root_bool, tp_degree=1)
    m_path_b = root_bool / "bvt_manifest.json"
    mb = json.loads(m_path_b.read_text(encoding="utf-8"))
    mb["tp_degree"] = True
    m_path_b.write_text(json.dumps(mb), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid tp_degree=True"):
        detect_bvt_checkpoint(root_bool)

    # 3. Conflicting manifest vs config.json tp_degree fails closed.
    root_conflict = tmp_path / "conflict_tp"
    _write_fake_bvt_checkpoint(root_conflict, tp_degree=2)
    cfg_path = root_conflict / "config.json"
    c = json.loads(cfg_path.read_text(encoding="utf-8"))
    c["quantization_config"]["tp_degree"] = 4
    cfg_path.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting tp_degree"):
        detect_bvt_checkpoint(root_conflict)

    # 4. ModelConfig.from_dict rejects invalid weight_block_size / scale_fmt and aligns codec_contract.
    text_cfg = {**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE}
    base = {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": text_cfg,
    }
    # Omitted codec_contract allowed when format/codebook identifies PAIR8K.
    inferred = ModelConfig.from_dict({
        **base,
        "quantization_config": {
            "quant_method": "bvt",
            "format": "bvt_v4_n32k64",
            "codebook": "hyb_e4m3",
            "tp_degree": 2,
        },
    })
    assert inferred.quantization["quant_method"] == "bvt"

    for bad_qcfg, pattern in (
        (
            {"quant_method": "bvt", "codec_contract": "bvt_pair_e4m3_v1", "weight_block_size": [128, 128]},
            "weight_block_size",
        ),
        (
            {"quant_method": "bvt", "codec_contract": "bvt_pair_e4m3_v1", "weight_block_size": None},
            "weight_block_size",
        ),
        (
            {"quant_method": "bvt", "codec_contract": "bvt_pair_e4m3_v1", "scale_fmt": "fp32"},
            "scale_fmt",
        ),
    ):
        with pytest.raises(ValueError, match=pattern):
            ModelConfig.from_dict({**base, "quantization_config": bad_qcfg})


def test_bvt_admission_offload_sm103_missing_layer_remote_hf_and_cache_identity(
    tmp_path: Path, monkeypatch
) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.parameters import TieredMoeOffloadParameters
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig,
        SM103Config,
        _preparation_identity_payload,
        _resolve_resident_canonical_offload_params,
    )
    from hyperflare_recipes.recipes.deepseek41.config import (
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import (
        DeepSeek41Parameters,
        RECIPE,
        _inspect_trellismx_replacement,
    )
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    # 1. Remote HF metadata-only resolution (no local shards, no manifest) succeeds without FileNotFoundError.
    remote_meta = tmp_path / "remote_meta_only"
    remote_meta.mkdir()
    (remote_meta / "config.json").write_text(
        json.dumps({
            "model_type": "deepseek_v41",
            "architectures": ["DeepseekV41ForCausalLM"],
            "quantization_config": {
                "quant_method": "bvt",
                "codec_contract": "bvt_pair_e4m3_v1",
                "tp_degree": 2,
            },
        }),
        encoding="utf-8",
    )
    inspected_remote = _inspect_trellismx_replacement(remote_meta, RECIPE.checkpoints[0])
    assert inspected_remote is not None
    assert inspected_remote.bvt_tp_degree == 2

    # Remote HF metadata with bvt_manifest.json present but shard .safetensors not downloaded yet.
    remote_manifest_only = tmp_path / "remote_manifest_only"
    _write_fake_bvt_checkpoint(
        remote_manifest_only, layers=(0, 1), tp_degree=2, omit_file_for=(1, 1)
    )
    inspected_m = _inspect_trellismx_replacement(remote_manifest_only, RECIPE.checkpoints[0])
    assert inspected_m is not None
    assert inspected_m.bvt_tp_degree == 2
    assert inspected_m.trellismx_sidecar_bytes == 2 * 2 * (1024 + 8192)

    # Local directory checkpoint with missing shard file fails closed with UsageError.
    local_replacement = replace(RECIPE.checkpoints[0], repository=str(remote_manifest_only))
    with pytest.raises(UsageError, match="bvt_layer_01_r1.safetensors"):
        _inspect_trellismx_replacement(remote_manifest_only, local_replacement)

    # 2. Offload, extents_dir, SM103, and lcm_shards auto-extents reject / exclude BVT.
    gpu_sm120_0 = SimpleNamespace(
        index=0, capability=(12, 0), total_bytes=96 << 30, free_bytes=90 << 30, integrated=False
    )
    gpu_sm120_1 = SimpleNamespace(
        index=1, capability=(12, 0), total_bytes=96 << 30, free_bytes=90 << 30, integrated=False
    )
    gpu_sm103_0 = SimpleNamespace(
        index=0, capability=(10, 3), total_bytes=180 << 30, free_bytes=170 << 30, integrated=False
    )
    gpu_sm103_1 = SimpleNamespace(
        index=1, capability=(10, 3), total_bytes=180 << 30, free_bytes=170 << 30, integrated=False
    )
    params_offload = DeepSeek41Parameters(
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=True)
    )
    ctx_offload = ParameterContext(
        recipe=RECIPE, checkpoint=inspected_remote, root=params_offload, gpus=(gpu_sm120_0, gpu_sm120_1), world_size=2
    )
    with pytest.raises(UsageError, match="--enable-offload is not supported for DeepSeek V4.1 BVT"):
        params_offload.validate(ctx_offload)

    params_ext = DeepSeek41Parameters(
        tiered_moe_offload=TieredMoeOffloadParameters(extents_dir="/tmp/fake_extents")
    )
    ctx_ext = ParameterContext(
        recipe=RECIPE, checkpoint=inspected_remote, root=params_ext, gpus=(gpu_sm120_0, gpu_sm120_1), world_size=2
    )
    with pytest.raises(UsageError, match="--offload-extents-dir is not supported for DeepSeek V4.1 BVT"):
        params_ext.validate(ctx_ext)

    params_plain = DeepSeek41Parameters()
    ctx_sm103_host = ParameterContext(
        recipe=RECIPE, checkpoint=inspected_remote, root=params_plain, gpus=(gpu_sm103_0, gpu_sm103_1), world_size=2
    )
    with pytest.raises(UsageError, match="not supported on SM103"):
        params_plain.filter_world_sizes((1, 2, 4), ctx_sm103_host)
    with pytest.raises(UsageError, match="not supported on SM103"):
        params_plain.validate(ctx_sm103_host)
    ctx_sm103_probe = ParameterContext(
        recipe=RECIPE, checkpoint=inspected_remote, root=params_plain, gpus=(gpu_sm103_0,), world_size=1
    )
    assert params_plain.adjust_headroom_bytes(8 << 30, ctx_sm103_probe) > gpu_sm103_0.free_bytes

    # PreparationConfig rejects SM103 and shared extents for BVT (SM103 cannot override bvt_tp_degree).
    from hyperflare_recipes.components.expert_placement import ExpertPlacement
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters

    params_sm103 = DeepSeek41Parameters(
        expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
        row_shard_prefill=False,
        row_shard_attention=False,
        packed_prefill=False,
    )
    sm103_cfg = SM103Config((("layers.0.ffn", ExpertPlacement(4, (0, 1), (2, 3))),))
    with pytest.raises(ValueError, match="do not support SM103"):
        PreparationConfig(
            parameters=params_sm103,
            devices=(0,),
            sm103=sm103_cfg,
            kernel_cache=tmp_path,
            bvt_tp_degree=2,
        )
    with pytest.raises(ValueError, match="do not support tiered MoE offload"):
        PreparationConfig(
            parameters=params_offload,
            devices=(0, 1),
            is_sm121=False,
            bvt_tp_degree=2,
        )

    # _resolve_resident_canonical_offload_params excludes BVT when lcm_shards > 1.
    base_off = TieredMoeOffloadParameters()
    resolved_off = _resolve_resident_canonical_offload_params(
        base_off,
        lcm_shards=2,
        lcm_atom_dir=tmp_path,
        tmx_source=None,
        device_capability=(12, 0),
        is_bvt=True,
    )
    assert resolved_off is base_off
    assert resolved_off.extents_dir is None

    # 3. weights.load_experts fails closed when layer is None or missing (never falls through to MXFP4).
    text_cfg = {**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE, "swiglu_limit": 10.0}
    mcfg = ModelConfig.from_dict({
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": text_cfg,
        "quantization_config": {"quant_method": "bvt", "codec_contract": "bvt_pair_e4m3_v1", "tp_degree": 2},
    })
    ckpt_one = tmp_path / "bvt_one_layer"
    _write_fake_bvt_checkpoint(ckpt_one, layers=(0,), tp_degree=2)
    bvt_src = detect_bvt_checkpoint(ckpt_one, expected_layers=(0,), world_size=2)
    loader = DeepSeekWeightLoader.__new__(DeepSeekWeightLoader)
    loader.config = mcfg
    loader._bvt_source = bvt_src
    loader.trellismx_source = None
    loader.shard = SimpleNamespace(rank=0, world_size=2)
    loader.device = __import__("torch").device("cpu")
    loader.load_mxfp4_experts = lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("BVT must never silently fall through to load_mxfp4_experts")
    )
    with pytest.raises(ValueError, match="requires layer index"):
        loader.load_experts(["layers.0.ffn.experts.0"], (0, 1152), layer=None, draft=False)
    with pytest.raises(FileNotFoundError, match="layer=1"):
        loader.load_experts(["layers.1.ffn.experts.0"], (0, 1152), layer=1, draft=False)

    # 4. _preparation_identity_payload incorporates bvt_manifest_sha256.
    p1 = _preparation_identity_payload({"a": 1}, ["h0"], world_size=2, bvt_manifest_sha256="1" * 64)
    p2 = _preparation_identity_payload({"a": 1}, ["h0"], world_size=2, bvt_manifest_sha256="2" * 64)
    assert p1["bvt_manifest_sha256"] == "1" * 64
    assert p1 != p2


def test_load_bvt_pair8k_layer_persists_by_identity_and_preserves_distinct_scales(
    tmp_path: Path, monkeypatch
) -> None:
    from contextlib import nullcontext
    from dataclasses import dataclass
    import sys
    from types import ModuleType
    import torch
    from safetensors.torch import save_file

    from hyperflare_recipes.components import bvt_moe as bvt_moe_mod
    from hyperflare_recipes.components.tiered_moe import packer as packer_mod

    root = tmp_path / "load_layer_ckpt"
    root.mkdir()
    shard_name = "bvt_layer_00_r0.safetensors"
    prefix = "l0_r0"
    shard_tensors = {
        f"{prefix}.w1_codes": torch.arange(16, dtype=torch.uint8),
        f"{prefix}.w1_expert_offsets": torch.zeros((2,), dtype=torch.int64),
        f"{prefix}.w1_expert_rates": torch.zeros((2,), dtype=torch.uint8),
        # FP32 row scales intentionally narrow to FP16.
        f"{prefix}.w1_row_scales": torch.ones((2, 8), dtype=torch.float32),
        f"{prefix}.w2_codes": torch.arange(16, dtype=torch.uint8),
        f"{prefix}.w2_expert_offsets": torch.zeros((2,), dtype=torch.int64),
        f"{prefix}.w2_expert_rates": torch.zeros((2,), dtype=torch.uint8),
        f"{prefix}.w2_row_scales": torch.full((2, 8), 2.0, dtype=torch.float16),
        f"{prefix}.codebook_lut_u16": torch.zeros((8,), dtype=torch.uint16),
    }
    save_file(shard_tensors, str(root / shard_name))
    (root / "config.json").write_text(
        json.dumps({
            "quantization_config": {
                "quant_method": "bvt",
                "codec_contract": "bvt_pair_e4m3_v1",
                "tp_degree": 1,
                "bvt_manifest": "bvt_manifest.json",
            }
        }),
        encoding="utf-8",
    )
    (root / "bvt_manifest.json").write_text(
        json.dumps({
            "codec_contract": "bvt_pair_e4m3_v1",
            "tp_degree": 1,
            "shards": [
                {
                    "layer": 0,
                    "rank": 0,
                    "file": shard_name,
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
                            "codebook_lut_u16",
                        )
                    },
                    "meta": {"num_experts": 2, "hidden_in": 8, "intermediate": 4},
                }
            ],
        }),
        encoding="utf-8",
    )
    src = detect_bvt_checkpoint(root, expected_layers=(0,), world_size=1)
    assert src is not None

    # Fake CUDA-flagged CPU tensor subclass so we can test CUDA persistence paths pure-CPU.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _as_fake_cuda(t: torch.Tensor) -> _FakeCudaTensor:
        return t.as_subclass(_FakeCudaTensor)

    persisted_copies: list[torch.Tensor] = []
    recorded: list[torch.Tensor] = []
    released_paths: list[tuple[Path, ...]] = []

    def _fake_persistent_empty(shape, dtype, _device):
        return _as_fake_cuda(torch.empty(shape, dtype=dtype))

    def _fake_persistent_copy(t: torch.Tensor):
        out = _as_fake_cuda(t.detach().clone())
        persisted_copies.append(out)
        return out

    monkeypatch.setattr(bvt_moe_mod, "persistent_empty", _fake_persistent_empty)
    monkeypatch.setattr(bvt_moe_mod, "persistent_copy", _fake_persistent_copy)
    monkeypatch.setattr(bvt_moe_mod, "record_numeric_tensor", lambda t: recorded.append(t))
    monkeypatch.setattr(bvt_moe_mod, "release_page_cache", lambda paths: released_paths.append(tuple(paths)))
    monkeypatch.setattr(packer_mod, "layer_transient_scope", lambda: nullcontext())

    # Fake runtime that keeps w1_codes as the pre-staged object, but REPLACES w2_codes
    # with a fresh tensor (testing identity-based persistence instead of name-based skipping!).
    class _FakeRuntime:
        persistent_tensors = ("w1_codes", "w2_codes", "pair8k_lut_u8")

        def __init__(self, tensors, meta, **_kw):
            self.w1_codes = tensors["w1_codes"]  # untouched pre-staged tensor
            self.w2_codes = _as_fake_cuda(tensors["w2_codes"].clone())  # repacked replacement!
            self.pair8k_lut_u8 = _as_fake_cuda(torch.ones((8,), dtype=torch.uint8))
            self.meta = meta

    @dataclass(frozen=True)
    class _FakeRepVal:
        w13: torch.Tensor
        w2: torch.Tensor
        w13_global_scale: torch.Tensor
        w2_global_scale: torch.Tensor

    @dataclass(frozen=True)
    class _FakeRep:
        value: _FakeRepVal

    @dataclass(frozen=True)
    class _FakeImpl:
        w1_fp4: torch.Tensor
        w2_fp4: torch.Tensor
        a1_gscale: torch.Tensor
        a2_gscale: torch.Tensor
        w1_alphas: torch.Tensor
        w2_alphas: torch.Tensor
        representation: _FakeRep

    @dataclass(frozen=True)
    class _FakePrepared:
        runtime: _FakeRuntime
        _impl: _FakeImpl

    w13_s = _as_fake_cuda(torch.tensor([1.25], dtype=torch.float32))
    w2_s = _as_fake_cuda(torch.tensor([2.50], dtype=torch.float32))
    a1_s = _as_fake_cuda(torch.tensor([3.75], dtype=torch.float32))
    a2_s = _as_fake_cuda(torch.tensor([4.50], dtype=torch.float32))
    ephemeral_w2_alias = _as_fake_cuda(torch.arange(4, dtype=torch.int16))

    def _fake_prepare(runtime, _meta, **_kw):
        # w13 is a distinct-id dtype view over pre-staged persistent w1_codes storage;
        # it must NOT be redundantly copied into CoreStorage.
        w13_view = runtime.w1_codes.view(torch.int16)
        rep = _FakeRep(
            value=_FakeRepVal(
                w13=w13_view,
                w2=ephemeral_w2_alias,
                w13_global_scale=w13_s,
                w2_global_scale=w2_s,
            )
        )
        impl = _FakeImpl(
            w1_fp4=w13_view,
            w2_fp4=ephemeral_w2_alias,
            a1_gscale=a1_s,
            a2_gscale=a2_s,
            w1_alphas=w13_s,  # intentionally shares identity with w13_global_scale
            w2_alphas=w2_s,  # intentionally distinct from w13_global_scale
            representation=rep,
        )
        return _FakePrepared(runtime=runtime, _impl=impl)

    fake_bvt33_rt_mod = ModuleType("b12x.moe._shared.p8.bvt33.runtime")
    fake_bvt33_rt_mod.Bvt33Pair8kNativeTPMoE = _FakeRuntime
    fake_tmx_p8_mod = ModuleType("b12x.moe.fused_moe.trellismx_p8")
    fake_tmx_p8_mod.prepare_trellismx_bvt32_experts = _fake_prepare
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.p8.bvt33.runtime", fake_bvt33_rt_mod)
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx_p8", fake_tmx_p8_mod)

    prepared = bvt_moe_mod.load_bvt_pair8k_layer(
        src,
        layer=0,
        tp_rank=0,
        world_size=1,
        device=torch.device("cuda", 0),
        num_experts=2,
        top_k=1,
        hidden_size=8,
        local_intermediate_size=4,
        global_intermediate_size=4,
    )
    # 1. Replaced w2_codes WAS copied into persistent storage (not skipped by attribute name!),
    #    while untouched pre-staged w1_codes was NOT re-copied.
    persisted_ids = {id(t) for t in persisted_copies}
    assert id(prepared.runtime.w2_codes) in persisted_ids
    assert id(prepared.runtime.w1_codes) not in persisted_ids
    assert id(prepared.runtime.pair8k_lut_u8) in persisted_ids

    # 2. Distinct global scales / alphas are preserved independently (no blind w13 aliasing),
    #    identical source objects share one copy, persistent storage views (w13) are not re-copied,
    #    and persisted ephemeral aliases (w2 -> impl.w2_fp4) remain synchronized.
    val_out = prepared._impl.representation.value
    assert id(val_out.w13) not in persisted_ids
    assert val_out.w13.untyped_storage().data_ptr() == prepared.runtime.w1_codes.untyped_storage().data_ptr()
    assert prepared._impl.w1_fp4 is val_out.w13
    assert id(val_out.w2) in persisted_ids
    assert prepared._impl.w2_fp4 is val_out.w2
    assert val_out.w13_global_scale.item() == pytest.approx(1.25)
    assert val_out.w2_global_scale.item() == pytest.approx(2.50)
    assert prepared._impl.a1_gscale.item() == pytest.approx(3.75)
    assert prepared._impl.a2_gscale.item() == pytest.approx(4.50)
    assert prepared._impl.w1_alphas is val_out.w13_global_scale
    assert prepared._impl.w2_alphas is val_out.w2_global_scale
    assert val_out.w13_global_scale is not val_out.w2_global_scale
    assert released_paths == [(root / shard_name,)]

    # 3. Unexpected shard bank dtype (e.g. int32 for w1_codes) fails closed.
    bad_tensors = {**shard_tensors, f"{prefix}.w1_codes": torch.zeros((16,), dtype=torch.int32)}
    save_file(bad_tensors, str(root / shard_name))
    with pytest.raises(ValueError, match="has dtype torch.int32, expected torch.uint8"):
        bvt_moe_mod.load_bvt_pair8k_layer(
            src,
            layer=0,
            tp_rank=0,
            world_size=1,
            device=torch.device("cpu"),
            num_experts=2,
            top_k=1,
            hidden_size=8,
            local_intermediate_size=4,
            global_intermediate_size=4,
        )


def test_load_bvt_pair8k_runtime_view_alias_dedup_impl_persist_and_null_clamp(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify runtime persistent-view skipping, aliased transient dedup, impl transient persistence, and null clamp_scale."""
    from contextlib import nullcontext
    from dataclasses import dataclass
    import sys
    from types import ModuleType

    import torch
    from safetensors.torch import save_file

    import hyperflare_recipes.components.bvt_moe as bvt_moe_mod
    import hyperflare_recipes.components.tiered_moe.packer as packer_mod

    root = tmp_path / "bvt_alias_dedup"
    root.mkdir()
    shard_name = "bvt_layer_00_r0.safetensors"
    prefix = "model.layers.0.mlp.experts"
    shard_tensors = {
        f"{prefix}.w1_codes": torch.arange(16, dtype=torch.uint8),
        f"{prefix}.w1_expert_offsets": torch.tensor([0, 8], dtype=torch.int64),
        f"{prefix}.w1_expert_rates": torch.tensor([3, 3], dtype=torch.uint8),
        f"{prefix}.w1_row_scales": torch.ones((2, 8), dtype=torch.float16),
        f"{prefix}.w2_codes": torch.arange(16, 32, dtype=torch.uint8),
        f"{prefix}.w2_expert_offsets": torch.tensor([0, 8], dtype=torch.int64),
        f"{prefix}.w2_expert_rates": torch.tensor([3, 3], dtype=torch.uint8),
        f"{prefix}.w2_row_scales": torch.full((2, 8), 2.0, dtype=torch.float16),
        f"{prefix}.codebook_lut_u16": torch.zeros((8,), dtype=torch.uint16),
    }
    save_file(shard_tensors, str(root / shard_name))
    (root / "config.json").write_text(
        json.dumps({
            "quantization_config": {
                "quant_method": "bvt",
                "codec_contract": "bvt_pair_e4m3_v1",
                "tp_degree": 1,
                "bvt_manifest": "bvt_manifest.json",
            }
        }),
        encoding="utf-8",
    )
    (root / "bvt_manifest.json").write_text(
        json.dumps({
            "codec_contract": "bvt_pair_e4m3_v1",
            "tp_degree": 1,
            "shards": [
                {
                    "layer": 0,
                    "rank": 0,
                    "file": shard_name,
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
                            "codebook_lut_u16",
                        )
                    },
                    "meta": {
                        "num_experts": 2,
                        "hidden_in": 8,
                        "intermediate": 4,
                        "clamp_scale": None,
                    },
                }
            ],
        }),
        encoding="utf-8",
    )
    src = detect_bvt_checkpoint(root, expected_layers=(0,), world_size=1)
    assert src is not None

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _as_fake_cuda(t: torch.Tensor) -> _FakeCudaTensor:
        return t.as_subclass(_FakeCudaTensor)

    persisted_copies: list[torch.Tensor] = []

    def _fake_persistent_empty(shape, dtype, _device):
        return _as_fake_cuda(torch.empty(shape, dtype=dtype))

    def _fake_persistent_copy(t: torch.Tensor):
        out = _as_fake_cuda(t.detach().clone())
        persisted_copies.append(out)
        return out

    monkeypatch.setattr(bvt_moe_mod, "persistent_empty", _fake_persistent_empty)
    monkeypatch.setattr(bvt_moe_mod, "persistent_copy", _fake_persistent_copy)
    monkeypatch.setattr(bvt_moe_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(bvt_moe_mod, "release_page_cache", lambda _p: None)
    monkeypatch.setattr(packer_mod, "layer_transient_scope", lambda: nullcontext())

    shared_transient_aux = _as_fake_cuda(torch.full((4,), 7, dtype=torch.uint8))
    impl_only_transient_scale = _as_fake_cuda(torch.tensor([9.5], dtype=torch.float16))

    class _FakeRuntime:
        persistent_tensors = ("w1_codes", "w1_view_alias", "aux_a", "aux_b")

        def __init__(self, tensors, meta, **kw):
            self.w1_codes = tensors["w1_codes"]
            # Distinct Python object viewing the pre-staged w1_codes persistent storage.
            self.w1_view_alias = tensors["w1_codes"].view(torch.int16)
            # Two runtime attributes aliasing the exact same newly allocated transient tensor.
            self.aux_a = shared_transient_aux
            self.aux_b = shared_transient_aux
            self.swiglu_limit = kw["swiglu_limit"]
            self.meta = meta

    @dataclass(frozen=True)
    class _FakeRepVal:
        w13: torch.Tensor

    @dataclass(frozen=True)
    class _FakeRep:
        value: _FakeRepVal

    @dataclass(frozen=True)
    class _FakeImpl:
        w1_fp4: torch.Tensor
        w1_blockscale: torch.Tensor
        representation: _FakeRep

    @dataclass(frozen=True)
    class _FakePrepared:
        runtime: _FakeRuntime
        _impl: _FakeImpl

    def _fake_prepare(runtime, _meta, **_kw):
        w13_view = runtime.w1_codes.view(torch.int16)
        rep = _FakeRep(value=_FakeRepVal(w13=w13_view))
        # impl.w1_blockscale holds an ephemeral CUDA tensor absent from rep.value;
        # _persist_bvt_prepared_fields must persist it rather than skipping it.
        impl = _FakeImpl(
            w1_fp4=w13_view,
            w1_blockscale=impl_only_transient_scale,
            representation=rep,
        )
        return _FakePrepared(runtime=runtime, _impl=impl)

    fake_bvt33_rt_mod = ModuleType("b12x.moe._shared.p8.bvt33.runtime")
    fake_bvt33_rt_mod.Bvt33Pair8kNativeTPMoE = _FakeRuntime
    fake_tmx_p8_mod = ModuleType("b12x.moe.fused_moe.trellismx_p8")
    fake_tmx_p8_mod.prepare_trellismx_bvt32_experts = _fake_prepare
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.p8.bvt33.runtime", fake_bvt33_rt_mod)
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx_p8", fake_tmx_p8_mod)

    prepared = bvt_moe_mod.load_bvt_pair8k_layer(
        src,
        layer=0,
        tp_rank=0,
        world_size=1,
        device=torch.device("cuda", 0),
        num_experts=2,
        top_k=1,
        hidden_size=8,
        local_intermediate_size=4,
        global_intermediate_size=4,
        default_swiglu_limit=10.0,
    )
    persisted_ids = {id(t) for t in persisted_copies}
    # 1. clamp_scale: null fell back cleanly to default_swiglu_limit=10.0.
    assert prepared.runtime.swiglu_limit == pytest.approx(10.0)
    # 2. Runtime view over pre-staged w1_codes was NOT redundantly copied.
    assert id(prepared.runtime.w1_view_alias) not in persisted_ids
    assert (
        prepared.runtime.w1_view_alias.untyped_storage().data_ptr()
        == prepared.runtime.w1_codes.untyped_storage().data_ptr()
    )
    # 3. Aliased transient runtime attributes aux_a / aux_b shared ONE persistent copy.
    assert id(prepared.runtime.aux_a) in persisted_ids
    assert prepared.runtime.aux_a is prepared.runtime.aux_b
    # 4. Ephemeral tensor placed solely on impl.w1_blockscale was persisted (not skipped).
    assert id(prepared._impl.w1_blockscale) in persisted_ids
    assert prepared._impl.w1_blockscale is not impl_only_transient_scale
    assert len(persisted_copies) == 2


def test_detect_bvt_checkpoint_expected_ranks_multihost_and_bootstrap_is_bvt(
    tmp_path: Path,
) -> None:
    """Multi-host exports verify only local expected_ranks on disk while validating full manifest."""
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig,
        _declaration_scratch_pools,
    )
    from hyperflare_recipes.recipes.deepseek41.config import (
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    # Host 0 only stores rank 0 shard files; rank 1 shard file is absent locally.
    host0 = tmp_path / "host0_rank0_only"
    _write_fake_bvt_checkpoint(host0, layers=(0, 1), tp_degree=2, omit_file_for=(0, 1))
    (host0 / "bvt_layer_01_r1.safetensors").unlink()

    # Default expected_ranks=None still checks all ranks and fails closed.
    with pytest.raises(FileNotFoundError, match="bvt_layer_00_r1.safetensors"):
        detect_bvt_checkpoint(host0, expected_layers=(0, 1), world_size=2)

    # Scoped expected_ranks=(0,) succeeds on host 0, while expected_ranks=(1,) fails closed.
    src_r0 = detect_bvt_checkpoint(
        host0, expected_layers=(0, 1), expected_ranks=(0,), world_size=2
    )
    assert src_r0 is not None
    assert src_r0.ranks == (0, 1)
    with pytest.raises(FileNotFoundError, match="bvt_layer_00_r1.safetensors"):
        detect_bvt_checkpoint(
            host0, expected_layers=(0, 1), expected_ranks=(1,), world_size=2
        )
    with pytest.raises(ValueError, match="outside manifest ranks"):
        detect_bvt_checkpoint(
            host0, expected_layers=(0, 1), expected_ranks=(2,), world_size=2
        )

    # Path confinement on peer rank entries is STILL enforced even when expected_ranks=(0,).
    bad_peer = tmp_path / "bad_peer_path"
    _write_fake_bvt_checkpoint(bad_peer, layers=(0,), tp_degree=2)
    m_path = bad_peer / "bvt_manifest.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    for sh in m_data["shards"]:
        if sh["rank"] == 1:
            sh["file"] = "../escape.safetensors"
    m_path.write_text(json.dumps(m_data), encoding="utf-8")
    with pytest.raises(ValueError, match="must stay inside"):
        detect_bvt_checkpoint(
            bad_peer, expected_layers=(0,), expected_ranks=(0,), world_size=2
        )

    # DeepSeekWeightLoader.__init__ passes expected_ranks=(int(shard.rank),) so host 0 loads rank 0.
    host0_full = tmp_path / "host0_40layers_rank0_only"
    _write_fake_bvt_checkpoint(host0_full, layers=range(40), tp_degree=2)
    for li in range(40):
        (host0_full / f"bvt_layer_{li:02d}_r1.safetensors").unlink()
    cfg_path = host0_full / "config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["model_type"] = "deepseek_v41"
    cfg_data["architectures"] = ["DeepseekV41ForCausalLM"]
    cfg_data["text_config"] = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "swiglu_limit": 10.0,
    }
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
    manifest_stub = SimpleNamespace(snapshot=host0_full, metadata_path=host0_full)
    loader = DeepSeekWeightLoader(
        manifest_stub,
        __import__("torch").device("cpu"),
        shard=SimpleNamespace(rank=0, world_size=2),
    )
    assert loader._bvt_source is not None
    assert loader._bvt_source.tp_degree == 2

    # PreparationConfig with bvt_manifest_sha256 (without bvt_tp_degree) admits TP=2 via has_trellismx,
    # and _declaration_scratch_pools skips TP=3 deferral for standalone BVT.
    prep_cfg = PreparationConfig(
        parameters=DeepSeek41Parameters(),
        devices=(0, 1),
        is_sm121=False,
        bvt_manifest_sha256="a" * 64,
    )
    assert prep_cfg.bvt_manifest_sha256 == "a" * 64
    pools, vis_pool = _declaration_scratch_pools(
        SimpleNamespace(scratch_pool=lambda: object()),
        world_size=3,
        total_memory=96 << 30,
        spans_hosts=False,
        offload_params=DeepSeek41Parameters().tiered_moe_offload,
        is_exl3=False,
        tmx_source=None,
        vision=True,
        is_bvt=True,
    )
    assert pools == () and vis_pool is None


def test_bvt_remote_source_detection_estimate_and_layer_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-host peer ranks with metadata-only RemoteSource directories validate and stream BVT shards."""
    from contextlib import nullcontext
    import sys
    from types import ModuleType, SimpleNamespace

    import torch
    from safetensors.torch import save_file

    from ignition.preparation import checkpoint_source as cs
    import hyperflare_recipes.components.bvt_moe as bvt_moe_mod
    import hyperflare_recipes.components.tiered_moe.packer as packer_mod

    class _FakeRemoteSource:
        def __init__(self, snapshot: Path, raw_bytes: dict[str, bytes], streams: int = 4):
            self.snapshot = snapshot.resolve()
            self._raw = raw_bytes
            self.streams = streams
            self.files: dict[str, dict[str, object]] = {}
            self.headers: dict[str, bytes] = {}
            self.read_calls = 0
            for rel, data in raw_bytes.items():
                hdr_len = int.from_bytes(data[:8], "little")
                hdr_end = 8 + hdr_len
                self.headers[rel] = data[:hdr_end]
                self.files[rel] = {"path": rel, "bytes": len(data), "header_bytes": hdr_end}

        def name(self, path: Path) -> str:
            return Path(path).resolve().relative_to(self.snapshot).as_posix()

        def read(self, name: str, offset: int, width: int, rows: int = 1, stride: int = 0) -> bytes:
            assert rows == 1 and stride == 0
            self.read_calls += 1
            return self._raw[name][offset : offset + width]

    prefix = "model.layers.0.mlp.experts"
    shard_tensors = {
        f"{prefix}.w1_codes": torch.randint(0, 255, (128,), dtype=torch.uint8),
        f"{prefix}.w1_expert_offsets": torch.tensor([0, 64, 128], dtype=torch.int64),
        f"{prefix}.w1_expert_rates": torch.tensor([2, 2], dtype=torch.uint8),
        f"{prefix}.w1_row_scales": torch.ones((2, 4), dtype=torch.float32),
        f"{prefix}.w2_codes": torch.randint(0, 255, (64,), dtype=torch.uint8),
        f"{prefix}.w2_expert_offsets": torch.tensor([0, 32, 64], dtype=torch.int64),
        f"{prefix}.w2_expert_rates": torch.tensor([2, 2], dtype=torch.uint8),
        f"{prefix}.w2_row_scales": torch.ones((2, 4), dtype=torch.float16),
    }
    tmp_st = tmp_path / "tmp_shard.safetensors"
    save_file(shard_tensors, str(tmp_st))
    raw_st = tmp_st.read_bytes()
    tmp_st.unlink()

    # Build a metadata-only remote snapshot directory with zero .safetensors files on disk.
    snap = tmp_path / "remote_snap"
    snap.mkdir()
    rel0 = "trellismx_bvt4_hyb_n32k64_tp2/layer-000-rank-0.safetensors"
    rel1 = "trellismx_bvt4_hyb_n32k64_tp2/layer-000-rank-1.safetensors"
    km = {k.split(".")[-1]: k for k in shard_tensors}
    (snap / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "bvt",
                    "codec_contract": "bvt_pair_e4m3_v1",
                    "format": "bvt_v4_n32k64",
                    "codebook": "hyb_e4m3",
                    "tp_degree": 2,
                }
            }
        ),
        encoding="utf-8",
    )
    (snap / "bvt_manifest.json").write_text(
        json.dumps(
            {
                "codec_contract": "bvt_pair_e4m3_v1",
                "format": "bvt_v4_n32k64",
                "codebook": "hyb_e4m3",
                "tp_degree": 2,
                "shards": [
                    {"layer": 0, "rank": 0, "file": rel0, "key_mapping": km, "meta": {}},
                    {"layer": 0, "rank": 1, "file": rel1, "key_mapping": km, "meta": {}},
                ],
            }
        ),
        encoding="utf-8",
    )

    # Without an active RemoteSource owner, local detection rejects missing files.
    with pytest.raises(FileNotFoundError, match="missing safetensors file"):
        detect_bvt_checkpoint(snap, expected_layers=[0], world_size=2, verify_files=True)

    # Incomplete RemoteSource catalog (missing rank 1 shard) fails closed.
    incomplete_remote = _FakeRemoteSource(snap, {rel0: raw_st}, streams=4)
    tok_inc = cs._OWNER.set(incomplete_remote)
    try:
        with pytest.raises(FileNotFoundError, match="missing safetensors file"):
            detect_bvt_checkpoint(snap, expected_layers=[0], world_size=2, verify_files=True)
    finally:
        cs._OWNER.reset(tok_inc)

    # Complete RemoteSource validates shards, estimates rank bytes, and streams chunks across workers.
    remote = _FakeRemoteSource(snap, {rel0: raw_st, rel1: raw_st}, streams=4)
    tok = cs._OWNER.set(remote)
    try:
        src = detect_bvt_checkpoint(snap, expected_layers=[0], world_size=2, verify_files=True)
        assert src is not None
        assert estimate_bvt_rank_bytes(src, rank=1) == len(raw_st)

        # Force multi-chunk parallel reads over ThreadPoolExecutor using a small BLOCK_BYTES.
        monkeypatch.setattr(bvt_moe_mod, "BLOCK_BYTES", 32)
        released_paths: list[tuple[Path, ...]] = []
        monkeypatch.setattr(bvt_moe_mod, "release_page_cache", lambda paths: released_paths.append(tuple(paths)))
        monkeypatch.setattr(packer_mod, "layer_transient_scope", nullcontext)

        captured_tensors: dict[str, torch.Tensor] = {}

        class _FakeRuntime:
            persistent_tensors = ()

            def __init__(self, tensors, meta, **_kw):
                captured_tensors.update(tensors)
                self.meta = meta

        class _FakePrepared:
            def __init__(self, runtime):
                self.runtime = runtime
                self._impl = SimpleNamespace(representation=None)

        fake_bvt33_rt_mod = ModuleType("b12x.moe._shared.p8.bvt33.runtime")
        fake_bvt33_rt_mod.Bvt33Pair8kNativeTPMoE = _FakeRuntime
        fake_tmx_p8_mod = ModuleType("b12x.moe.fused_moe.trellismx_p8")
        fake_tmx_p8_mod.prepare_trellismx_bvt32_experts = lambda rt, _meta, **_kw: _FakePrepared(rt)
        monkeypatch.setitem(sys.modules, "b12x.moe._shared.p8.bvt33.runtime", fake_bvt33_rt_mod)
        monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx_p8", fake_tmx_p8_mod)

        prepared = bvt_moe_mod.load_bvt_pair8k_layer(
            src,
            layer=0,
            tp_rank=1,
            world_size=2,
            device=torch.device("cpu"),
            num_experts=2,
            top_k=1,
            hidden_size=8,
            local_intermediate_size=4,
            global_intermediate_size=8,
        )
        assert prepared is not None
        assert remote.read_calls > len(km)
        assert released_paths == []
        assert torch.equal(captured_tensors["w1_codes"], shard_tensors[f"{prefix}.w1_codes"])
        assert torch.equal(captured_tensors["w2_codes"], shard_tensors[f"{prefix}.w2_codes"])
        assert captured_tensors["w1_row_scales"].dtype == torch.float16
        assert torch.equal(captured_tensors["w1_row_scales"], shard_tensors[f"{prefix}.w1_row_scales"].to(torch.float16))

        # Single-stream fallback and missing-tensor fail-closed checks.
        remote.streams = 1
        entry = src.require_shard(0, 1, verify_file=True)
        single_got = {
            raw_k: t.clone()
            for raw_k, _, t in bvt_moe_mod._iter_shard_tensors(
                src.root_dir, src.root_dir / entry.file, entry.key_mapping
            )
        }
        assert torch.equal(single_got["w1_codes"], shard_tensors[f"{prefix}.w1_codes"])
        with pytest.raises(KeyError, match="missing tensor"):
            list(
                bvt_moe_mod._iter_shard_tensors(
                    src.root_dir, src.root_dir / entry.file, {"w1_codes": "nonexistent.tensor"}
                )
            )
    finally:
        cs._OWNER.reset(tok)


def test_estimate_bvt_rank_bytes_dedups_shared_file_and_geometry_cross_check(
    tmp_path: Path,
) -> None:
    """Fallback rank byte estimation deduplicates shared shard files; loader validates manifest geometry."""
    import torch

    import hyperflare_recipes.components.bvt_moe as bvt_moe_mod

    root = tmp_path / "shared_file_ckpt"
    root.mkdir()
    shared_name = "all_layers_r0.safetensors"
    payload = b"x" * 4096
    (root / shared_name).write_bytes(payload)
    km = {k: f"t.{k}" for k in bvt_moe_mod._REQUIRED_SHARD_TENSORS}
    (root / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "bvt",
                    "codec_contract": "bvt_pair_e4m3_v1",
                    "tp_degree": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    (root / "bvt_manifest.json").write_text(
        json.dumps(
            {
                "codec_contract": "bvt_pair_e4m3_v1",
                "tp_degree": 1,
                "shards": [
                    {
                        "layer": 0,
                        "rank": 0,
                        "file": shared_name,
                        "key_mapping": km,
                        "meta": {"num_experts": 16, "hidden_in": 64},
                    },
                    {
                        "layer": 1,
                        "rank": 0,
                        "file": shared_name,
                        "key_mapping": km,
                        "meta": {"num_experts": 16, "hidden_in": 64},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    src = detect_bvt_checkpoint(root, expected_layers=(0, 1), world_size=1)
    assert src is not None
    # Two layers referencing the same safetensors file without byte_ledger must count its size once.
    assert estimate_bvt_rank_bytes(src, rank=0) == len(payload)

    # Mismatched num_experts or hidden_in fails closed before opening shard tensors.
    with pytest.raises(ValueError, match="declares num_experts=16, expected 8"):
        bvt_moe_mod.load_bvt_pair8k_layer(
            src,
            layer=0,
            tp_rank=0,
            world_size=1,
            device=torch.device("cpu"),
            num_experts=8,
            top_k=1,
            hidden_size=64,
            local_intermediate_size=32,
            global_intermediate_size=32,
        )
    with pytest.raises(ValueError, match="declares hidden_in=64, expected 128"):
        bvt_moe_mod.load_bvt_pair8k_layer(
            src,
            layer=0,
            tp_rank=0,
            world_size=1,
            device=torch.device("cpu"),
            num_experts=16,
            top_k=1,
            hidden_size=128,
            local_intermediate_size=32,
            global_intermediate_size=32,
        )


def test_load_bvt_pair8k_layer_releases_transient_tensors_before_scope_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replaced transient CUDA tensors (including the final persistent_tensors attr) must be released before layer_transient_scope exits."""
    import gc
    import sys
    import weakref
    from contextlib import contextmanager
    from dataclasses import dataclass
    from types import ModuleType

    import torch
    from safetensors.torch import save_file

    import hyperflare_recipes.components.bvt_moe as bvt_moe_mod
    import hyperflare_recipes.components.tiered_moe.packer as packer_mod

    root = tmp_path / "transient_release_ckpt"
    root.mkdir()
    shard_name = "bvt_layer_00_r0.safetensors"
    prefix = "model.layers.0.mlp.experts"
    shard_tensors = {
        f"{prefix}.w1_codes": torch.arange(16, dtype=torch.uint8),
        f"{prefix}.w1_expert_offsets": torch.tensor([0, 8], dtype=torch.int64),
        f"{prefix}.w1_expert_rates": torch.tensor([3, 3], dtype=torch.uint8),
        f"{prefix}.w1_row_scales": torch.ones((2, 8), dtype=torch.float16),
        f"{prefix}.w2_codes": torch.arange(16, 32, dtype=torch.uint8),
        f"{prefix}.w2_expert_offsets": torch.tensor([0, 8], dtype=torch.int64),
        f"{prefix}.w2_expert_rates": torch.tensor([3, 3], dtype=torch.uint8),
        f"{prefix}.w2_row_scales": torch.full((2, 8), 2.0, dtype=torch.float16),
        f"{prefix}.codebook_lut_u16": torch.zeros((8,), dtype=torch.uint16),
    }
    save_file(shard_tensors, str(root / shard_name))
    (root / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "bvt",
                    "codec_contract": "bvt_pair_e4m3_v1",
                    "tp_degree": 1,
                    "bvt_manifest": "bvt_manifest.json",
                }
            }
        ),
        encoding="utf-8",
    )
    (root / "bvt_manifest.json").write_text(
        json.dumps(
            {
                "codec_contract": "bvt_pair_e4m3_v1",
                "tp_degree": 1,
                "shards": [
                    {
                        "layer": 0,
                        "rank": 0,
                        "file": shard_name,
                        "key_mapping": {k.split(".")[-1]: k for k in shard_tensors},
                        "meta": {"num_experts": 2, "hidden_in": 8, "intermediate": 4},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    src = detect_bvt_checkpoint(root, expected_layers=(0,), world_size=1)
    assert src is not None

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _as_fake_cuda(t: torch.Tensor) -> _FakeCudaTensor:
        return t.as_subclass(_FakeCudaTensor)

    tracked_transient: list[tuple[str, weakref.ReferenceType[torch.Tensor]]] = []
    scope_exits = 0

    def _alloc_transient(label: str, tensor: torch.Tensor) -> _FakeCudaTensor:
        fake = _as_fake_cuda(tensor)
        tracked_transient.append((label, weakref.ref(fake)))
        return fake

    @contextmanager
    def _strict_transient_scope():
        nonlocal scope_exits
        yield
        gc.collect()
        pinned = [label for label, ref in tracked_transient if ref() is not None]
        if pinned:
            raise RuntimeError(
                f"CoreStorage.transient() exited with {len(pinned)} pinned allocation(s): {pinned}"
            )
        scope_exits += 1

    monkeypatch.setattr(
        bvt_moe_mod,
        "persistent_empty",
        lambda shape, dtype, _device: _as_fake_cuda(torch.empty(shape, dtype=dtype)),
    )
    monkeypatch.setattr(
        bvt_moe_mod,
        "persistent_copy",
        lambda t: _as_fake_cuda(t.detach().clone()),
    )
    monkeypatch.setattr(bvt_moe_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(bvt_moe_mod, "release_page_cache", lambda _p: None)
    monkeypatch.setattr(packer_mod, "layer_transient_scope", _strict_transient_scope)

    @dataclass(frozen=True)
    class _FakeRepVal:
        w13: torch.Tensor

    @dataclass(frozen=True)
    class _FakeRep:
        value: _FakeRepVal

    @dataclass(frozen=True)
    class _FakeImpl:
        w1_fp4: torch.Tensor
        ephemeral_scale: torch.Tensor
        representation: _FakeRep

    @dataclass(frozen=True)
    class _FakePrepared:
        runtime: object
        _impl: _FakeImpl

    class _FakeRuntimeWithTransientTail:
        persistent_tensors = ("w1_codes", "gate_up_suh", "alias_a", "alias_b", "down_svh")

        def __init__(self, tensors, meta, **_kw):
            self.w1_codes = tensors["w1_codes"]
            self.gate_up_suh = _alloc_transient(
                "gate_up_suh", torch.full((8,), 1.5, dtype=torch.float16)
            )
            shared_alias = _alloc_transient("alias", torch.full((4,), 2.0, dtype=torch.float16))
            self.alias_a = shared_alias
            self.alias_b = shared_alias
            self.down_svh = _alloc_transient("down_svh", torch.ones((8,), dtype=torch.float16))
            self.meta = meta

    def _fake_prepare(runtime, _meta, **_kw):
        w13_view = runtime.w1_codes.view(torch.int16)
        ephemeral = _alloc_transient(
            "ephemeral_scale", torch.tensor([3.5], dtype=torch.float32)
        )
        return _FakePrepared(
            runtime=runtime,
            _impl=_FakeImpl(
                w1_fp4=w13_view,
                ephemeral_scale=ephemeral,
                representation=_FakeRep(value=_FakeRepVal(w13=w13_view)),
            ),
        )

    fake_bvt33_rt_mod = ModuleType("b12x.moe._shared.p8.bvt33.runtime")
    fake_bvt33_rt_mod.Bvt33Pair8kNativeTPMoE = _FakeRuntimeWithTransientTail
    fake_tmx_p8_mod = ModuleType("b12x.moe.fused_moe.trellismx_p8")
    fake_tmx_p8_mod.prepare_trellismx_bvt32_experts = _fake_prepare
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.p8.bvt33.runtime", fake_bvt33_rt_mod)
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx_p8", fake_tmx_p8_mod)

    prepared = bvt_moe_mod.load_bvt_pair8k_layer(
        src,
        layer=0,
        tp_rank=0,
        world_size=1,
        device=torch.device("cuda", 0),
        num_experts=2,
        top_k=1,
        hidden_size=8,
        local_intermediate_size=4,
        global_intermediate_size=4,
    )
    assert scope_exits == 1
    assert len(tracked_transient) == 4
    assert all(ref() is None for _, ref in tracked_transient)
    assert prepared.runtime.alias_a is prepared.runtime.alias_b
    assert torch.equal(prepared.runtime.down_svh, torch.ones((8,), dtype=torch.float16))
    assert prepared._impl.ephemeral_scale.item() == pytest.approx(3.5)

    # Empty persistent_tensors must also exit cleanly without UnboundLocalError.
    tracked_transient.clear()

    class _FakeRuntimeEmptyPersistent:
        persistent_tensors = ()

        def __init__(self, tensors, meta, **_kw):
            self.w1_codes = tensors["w1_codes"]
            self.meta = meta

    fake_bvt33_rt_mod.Bvt33Pair8kNativeTPMoE = _FakeRuntimeEmptyPersistent
    prepared_empty = bvt_moe_mod.load_bvt_pair8k_layer(
        src,
        layer=0,
        tp_rank=0,
        world_size=1,
        device=torch.device("cuda", 0),
        num_experts=2,
        top_k=1,
        hidden_size=8,
        local_intermediate_size=4,
        global_intermediate_size=4,
    )
    assert scope_exits == 2
    assert prepared_empty._impl.ephemeral_scale.item() == pytest.approx(3.5)

