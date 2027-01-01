# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the shared PEFT LoRA dynamic weight-patching adapter exporter."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.lora_adapter import (
    LoraPatch,
    accumulate_lora_to_staging,
    mxfp8_begin_to_staging,
    mxfp8_commit_from_staging,
    nvfp4_begin_to_staging,
    nvfp4_commit_from_staging,
    parse_peft_config,
    parse_peft_lora_state_dict,
    register_cli_commands,
    resolve_base_views,
    shard_lora_patch_for_rank,
)
from ignition.cli import parse_args
from ignition.errors import UsageError


def test_parse_peft_config_and_rslora_scaling():
    cfg = parse_peft_config(
        {
            "peft_type": "LORA",
            "r": 16,
            "lora_alpha": 32,
            "use_rslora": False,
            "alpha_pattern": {"q_proj": 64},
        }
    )
    assert cfg.scale_for("model.layers.0.self_attn.v_proj", 16) == pytest.approx(2.0)
    assert cfg.scale_for("model.layers.0.self_attn.q_proj", 16) == pytest.approx(4.0)

    rs_cfg = parse_peft_config({"peft_type": "LORA", "r": 16, "lora_alpha": 32, "use_rslora": True})
    assert rs_cfg.scale_for("model.layers.0.self_attn.v_proj", 16) == pytest.approx(32.0 / math.sqrt(16))

    with pytest.raises(UsageError, match="unsupported PEFT adapter type"):
        parse_peft_config({"peft_type": "IA3", "r": 8, "lora_alpha": 16})


def test_parse_peft_lora_state_dict_and_tp_sharding():
    a = torch.randn(8, 256, dtype=torch.float32)
    b = torch.randn(128, 8, dtype=torch.float32)
    cfg = parse_peft_config({"peft_type": "LORA", "r": 8, "lora_alpha": 16})
    patches = parse_peft_lora_state_dict(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight": a,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight": b,
        },
        config=cfg,
    )
    assert len(patches) == 1
    patch = patches[0]
    assert patch.target_key == "model.layers.0.self_attn.q_proj"
    assert patch.alpha_scale == pytest.approx(2.0)
    assert patch.delta_shape == (128, 256)

    # Column-parallel sharding splits lora_b rows.
    col_r1 = shard_lora_patch_for_rank(patch, target_out=64, target_in=256, rank=1, world_size=2)
    assert col_r1.delta_shape == (64, 256)
    assert torch.equal(col_r1.lora_b, b[64:128, :])
    assert torch.equal(col_r1.lora_a, a)

    # Row-parallel sharding splits lora_a columns.
    row_r1 = shard_lora_patch_for_rank(patch, target_out=128, target_in=128, rank=1, world_size=2)
    assert row_r1.delta_shape == (128, 128)
    assert torch.equal(row_r1.lora_a, a[:, 128:256])
    assert torch.equal(row_r1.lora_b, b)

    # Replicated weight preserves full tensors.
    rep = shard_lora_patch_for_rank(patch, target_out=128, target_in=256, rank=1, world_size=2)
    assert torch.equal(rep.lora_a, a)
    assert torch.equal(rep.lora_b, b)

    with pytest.raises(UsageError, match="incompatible"):
        shard_lora_patch_for_rank(patch, target_out=32, target_in=32, rank=0, world_size=2)


def test_resolve_base_views_matches_bf16_mxfp8_and_nvfp4():
    allocs = [{"name": "weights", "memory": "device", "address": 0x800_0000_0000, "nbytes": 1 << 24}]
    views = [
        # BF16 dense linear [128, 256]
        {
            "name": "model.layers.0.self_attn.q_proj.weight",
            "allocation": "weights",
            "offset": 0,
            "nbytes": 128 * 256 * 2,
            "dtype": "bfloat16",
            "shape": [128, 256],
            "stride": [256, 1],
        },
        # MXFP8 linear [128, 256] -> m_tiles=1, k_tiles=2 -> scale_bytes=1024
        {
            "name": "model.layers.0.self_attn.k_proj.weight.values",
            "allocation": "weights",
            "offset": 0x10000,
            "nbytes": 128 * 256,
            "dtype": "float8_e4m3fn",
            "shape": [128, 256],
            "stride": [256, 1],
        },
        {
            "name": "model.layers.0.self_attn.k_proj.weight.scale_mma",
            "allocation": "weights",
            "offset": 0x20000,
            "nbytes": 1024,
            "dtype": "uint8",
            "shape": [32, 4, 1, 4, 2, 1],
            "stride": [16, 4, 1024, 1, 512, 1024],
        },
        # NVFP4 linear [128, 256] -> values uint8 [128, 128], k_blocks=16, k_tiles=4 -> scale_bytes=2048
        {
            "name": "model.layers.0.mlp.down_proj.values",
            "allocation": "weights",
            "offset": 0x30000,
            "nbytes": 128 * 128,
            "dtype": "uint8",
            "shape": [128, 128],
            "stride": [128, 1],
        },
        {
            "name": "model.layers.0.mlp.down_proj.scale_mma",
            "allocation": "weights",
            "offset": 0x40000,
            "nbytes": 2048,
            "dtype": "float8_e4m3fn",
            "shape": [32, 4, 1, 4, 4, 1],
            "stride": [16, 4, 2048, 1, 512, 2048],
        },
        {
            "name": "model.layers.0.mlp.down_proj.global_scale",
            "allocation": "weights",
            "offset": 0x50000,
            "nbytes": 4,
            "dtype": "float32",
            "shape": [1],
            "stride": [1],
        },
    ]
    patches = [
        LoraPatch("model.layers.0.self_attn.q_proj", torch.zeros(4, 256), torch.zeros(128, 4), 1.0),
        LoraPatch("model.layers.0.self_attn.k_proj", torch.zeros(4, 256), torch.zeros(128, 4), 1.0),
        LoraPatch("model.layers.0.mlp.down_proj", torch.zeros(4, 256), torch.zeros(128, 4), 1.0),
    ]
    matched = resolve_base_views(patches, views, allocs)
    assert len(matched) == 3
    by_target = {m.patch.target_key: m for m in matched}
    assert not by_target["model.layers.0.self_attn.q_proj"].is_staged
    assert by_target["model.layers.0.self_attn.k_proj"].mxfp8 is not None
    assert len(by_target["model.layers.0.self_attn.k_proj"].base_spans) == 2
    assert by_target["model.layers.0.mlp.down_proj"].nvfp4 is not None
    assert len(by_target["model.layers.0.mlp.down_proj"].base_spans) == 2
    assert len(by_target["model.layers.0.mlp.down_proj"].read_only_spans) == 1


def test_mxfp8_and_nvfp4_staged_roundtrip_matches_eager_delta():
    torch.manual_seed(0)
    m, k = 128, 256
    base = torch.randn(m, k, dtype=torch.float32) * 0.5
    lora_a = torch.randn(8, k, dtype=torch.float32) * 0.1
    lora_b = torch.randn(m, 8, dtype=torch.float32) * 0.1
    scale = torch.tensor([0.75], dtype=torch.float32)
    expected_delta = 0.75 * (lora_b @ lora_a)

    # MXFP8 round-trip: quantize base -> begin -> accumulate -> commit -> dequantize.
    mx_vals = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    mx_scale = torch.empty((1, 1, 2, 32, 4, 4), dtype=torch.uint8)
    staged = base.clone()
    mxfp8_commit_from_staging(staged, mx_vals, mx_scale, k)

    base_q = torch.empty((m, k), dtype=torch.float32)
    mxfp8_begin_to_staging(mx_vals, mx_scale, base_q)
    assert (base_q - base).abs().mean().item() < 0.03

    staged.zero_()
    mxfp8_begin_to_staging(mx_vals, mx_scale, staged)
    accumulate_lora_to_staging(staged, lora_a, lora_b, scale, k)
    mxfp8_commit_from_staging(staged, mx_vals, mx_scale, k)

    patched_mx = torch.empty((m, k), dtype=torch.float32)
    mxfp8_begin_to_staging(mx_vals, mx_scale, patched_mx)
    assert (patched_mx - (base_q + expected_delta)).abs().mean().item() < 0.04

    # NVFP4 round-trip: quantize base -> begin -> accumulate -> commit -> dequantize.
    fp4_vals = torch.empty((m, k // 2), dtype=torch.uint8)
    fp4_scale = torch.empty((1, 1, 4, 32, 4, 4), dtype=torch.uint8)
    global_scale = torch.tensor([0.05], dtype=torch.float32)
    staged = base.clone()
    nvfp4_commit_from_staging(staged, fp4_vals, fp4_scale, global_scale, k)

    base_fp4 = torch.empty((m, k), dtype=torch.float32)
    nvfp4_begin_to_staging(fp4_vals, fp4_scale, global_scale, base_fp4)
    assert (base_fp4 - base).abs().mean().item() < 0.08

    staged.zero_()
    nvfp4_begin_to_staging(fp4_vals, fp4_scale, global_scale, staged)
    accumulate_lora_to_staging(staged, lora_a, lora_b, scale, k)
    nvfp4_commit_from_staging(staged, fp4_vals, fp4_scale, global_scale, k)

    patched_fp4 = torch.empty((m, k), dtype=torch.float32)
    nvfp4_begin_to_staging(fp4_vals, fp4_scale, global_scale, patched_fp4)
    assert (patched_fp4 - (base_fp4 + expected_delta)).abs().mean().item() < 0.10


def test_export_adapter_cli_parses_flags():
    args = parse_args(
        [
            "export-adapter",
            "--base-core",
            "org/base-llm",
            "--adapter",
            "/tmp/my-lora",
            "--name",
            "sql-r16",
            "--default-scale",
            "0.8",
            "--nvfp4-global-scale-kind",
            "reciprocal",
        ],
        extra_commands=(register_cli_commands,),
    )
    assert args.command == "export-adapter"
    assert args.base_core == "org/base-llm"
    assert args.adapter == "/tmp/my-lora"
    assert args.name == "sql-r16"
    assert args.default_scale == pytest.approx(0.8)
    assert args.nvfp4_global_scale_kind == "reciprocal"
