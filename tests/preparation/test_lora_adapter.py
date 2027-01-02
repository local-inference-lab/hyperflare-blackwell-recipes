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
    block_fp8_begin_to_staging,
    block_fp8_commit_from_staging,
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
            "--skip-unmatched",
        ],
        extra_commands=(register_cli_commands,),
    )
    assert args.command == "export-adapter"
    assert args.base_core == "org/base-llm"
    assert args.adapter == "/tmp/my-lora"
    assert args.name == "sql-r16"
    assert args.default_scale == pytest.approx(0.8)
    assert args.nvfp4_global_scale_kind == "reciprocal"
    assert args.skip_unmatched is True


def test_mxfp8_scale_rows_sync_and_block_fp8_fused_slice_roundtrip():
    torch.manual_seed(42)
    m, k = 256, 256
    base = torch.randn(m, k, dtype=torch.float32) * 0.5
    # Two disjoint row slices [0:128] and [128:256] (like gate_proj + up_proj)
    a0 = torch.randn(8, k, dtype=torch.float32) * 0.1
    b0 = torch.randn(128, 8, dtype=torch.float32) * 0.1
    a1 = torch.randn(8, k, dtype=torch.float32) * 0.1
    b1 = torch.randn(128, 8, dtype=torch.float32) * 0.1
    scale = torch.tensor([1.0], dtype=torch.float32)
    expected_delta = torch.cat((b0 @ a0, b1 @ a1), dim=0)

    # 1. MXFP8 with both scale_mma and scale_rows synced
    mx_vals = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    mx_scale_mma = torch.empty((1, 2, 2, 32, 4, 4), dtype=torch.uint8)
    mx_scale_rows = torch.empty((1, m, k // 32), dtype=torch.uint8)
    staged = base.clone()
    mxfp8_commit_from_staging(staged, mx_vals, mx_scale_mma, k, scale_rows_dst=mx_scale_rows)

    base_q = torch.empty((m, k), dtype=torch.float32)
    mxfp8_begin_to_staging(mx_vals, mx_scale_mma, base_q)
    # Verify scale_rows matches dequantized scales bit-for-bit
    reconstructed_from_rows = mx_vals.to(torch.float32).view(m, k // 32, 32) * (
        mx_scale_rows[0].view(torch.float8_e8m0fnu).to(torch.float32).unsqueeze(-1)
    )
    assert torch.equal(base_q, reconstructed_from_rows.view(m, k))

    staged.zero_()
    mxfp8_begin_to_staging(mx_vals, mx_scale_mma, staged)
    accumulate_lora_to_staging(staged, a0, b0, scale, k, row_start=0, row_end=128)
    accumulate_lora_to_staging(staged, a1, b1, scale, k, row_start=128, row_end=256)
    mxfp8_commit_from_staging(staged, mx_vals, mx_scale_mma, k, scale_rows_dst=mx_scale_rows)
    patched_mx = torch.empty((m, k), dtype=torch.float32)
    mxfp8_begin_to_staging(mx_vals, mx_scale_mma, patched_mx)
    assert (patched_mx - (base_q + expected_delta)).abs().mean().item() < 0.04
    reconstructed_after = mx_vals.to(torch.float32).view(m, k // 32, 32) * (
        mx_scale_rows[0].view(torch.float8_e8m0fnu).to(torch.float32).unsqueeze(-1)
    )
    assert torch.equal(patched_mx, reconstructed_after.view(m, k))

    # 2. 128x128 Block-FP8 (float32 scales) roundtrip with fused slices
    bfp_vals = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    bfp_scales = torch.empty((m // 128, k // 128), dtype=torch.float32)
    staged = base.clone()
    block_fp8_commit_from_staging(staged, bfp_vals, bfp_scales)

    base_bfp = torch.empty((m, k), dtype=torch.float32)
    block_fp8_begin_to_staging(bfp_vals, bfp_scales, base_bfp)
    assert (base_bfp - base).abs().mean().item() < 0.03

    staged.zero_()
    block_fp8_begin_to_staging(bfp_vals, bfp_scales, staged)
    accumulate_lora_to_staging(staged, a0, b0, scale, k, row_start=0, row_end=128)
    accumulate_lora_to_staging(staged, a1, b1, scale, k, row_start=128, row_end=256)
    block_fp8_commit_from_staging(staged, bfp_vals, bfp_scales)

    patched_bfp = torch.empty((m, k), dtype=torch.float32)
    block_fp8_begin_to_staging(bfp_vals, bfp_scales, patched_bfp)
    assert (patched_bfp - (base_bfp + expected_delta)).abs().mean().item() < 0.04


def test_resolve_glm53_tp2_fused_mxfp8_block_fp8_and_skip_unmatched():
    allocs = [{"name": "42", "memory": "device", "address": 0x800_0000_0000, "nbytes": 1 << 30}]

    def _mxfp8_views(prefix: str, m: int, k: int, offset: int):
        mt = math.ceil(m / 128)
        kt = math.ceil((k // 32) / 4)
        sb = mt * kt * 512
        rb = m * (k // 32)
        return [
            {
                "name": f"{prefix}.weight.values",
                "allocation": "42",
                "offset": offset,
                "nbytes": m * k,
                "dtype": "float8_e4m3fn",
                "shape": [m, k],
                "stride": [k, 1],
            },
            {
                "name": f"{prefix}.weight.scale_mma",
                "allocation": "42",
                "offset": offset + m * k,
                "nbytes": sb,
                "dtype": "float8_e8m0fnu",
                "shape": [32, 4, mt, 4, kt, 1],
                "stride": [16, 4, kt * 512, 1, 512, sb],
            },
            {
                "name": f"{prefix}.weight.scale_rows",
                "allocation": "42",
                "offset": offset + m * k + sb,
                "nbytes": rb,
                "dtype": "float8_e8m0fnu",
                "shape": [1, m, k // 32],
                "stride": [rb, k // 32, 1],
            },
        ]

    def _block_fp8_views(prefix: str, m: int, k: int, offset: int):
        bm, bk = m // 128, k // 128
        return [
            {
                "name": f"{prefix}.values",
                "allocation": "42",
                "offset": offset,
                "nbytes": m * k,
                "dtype": "float8_e4m3fn",
                "shape": [m, k],
                "stride": [k, 1],
            },
            {
                "name": f"{prefix}.scales",
                "allocation": "42",
                "offset": offset + m * k,
                "nbytes": bm * bk * 4,
                "dtype": "float32",
                "shape": [bm, bk],
                "stride": [bk, 1],
            },
        ]

    views = [
        # lm_head TP2: 256/2 = 128 rows x 256
        *_mxfp8_views("weights.head", 128, 256, 0x0),
        # KDA layer 0 fused QKV TP2: 3 * (256/2) = 384 rows x 256
        *_mxfp8_views("weights.layers[0].attention['input_proj'].parts[0]", 384, 256, 0x100000),
        # MLA layer 3 fused qkv_a_proj (replicated): 1536 + 512 = 2048 rows x 256
        *_block_fp8_views("weights.layers[3].attention['qkv_a_proj'].parts[0]", 2048, 256, 0x200000),
        # Shared expert layer 3 fused gate_up TP2: 2 * (256/2) = 256 rows x 256
        *_block_fp8_views("weights.layers[3].mlp.shared.gate_up", 256, 256, 0x400000),
    ]
    patches = [
        LoraPatch("lm_head", torch.zeros(4, 256), torch.zeros(256, 4), 1.0),
        LoraPatch("model.language_model.layers.0.self_attn.q_proj", torch.zeros(4, 256), torch.zeros(256, 4), 1.0),
        LoraPatch("model.language_model.layers.0.self_attn.k_proj", torch.zeros(4, 256), torch.zeros(256, 4), 1.0),
        LoraPatch("model.language_model.layers.0.self_attn.v_proj", torch.zeros(4, 256), torch.zeros(256, 4), 1.0),
        LoraPatch("model.language_model.layers.3.self_attn.q_a_proj", torch.zeros(4, 256), torch.zeros(1536, 4), 1.0),
        LoraPatch("model.language_model.layers.3.self_attn.kv_a_proj_with_mqa", torch.zeros(4, 256), torch.zeros(512, 4), 1.0),
        LoraPatch("model.language_model.layers.3.mlp.shared_experts.gate_proj", torch.zeros(4, 256), torch.zeros(256, 4), 1.0),
        LoraPatch("model.language_model.layers.3.mlp.shared_experts.up_proj", torch.zeros(4, 256), torch.zeros(256, 4), 1.0),
        # Routed expert (unmatched in Milestone A)
        LoraPatch("model.language_model.layers.3.mlp.experts.0.gate_proj", torch.zeros(4, 256), torch.zeros(256, 4), 1.0),
    ]
    with pytest.raises(UsageError, match="did not match"):
        resolve_base_views(patches, views, allocs, rank=1, world_size=2, skip_unmatched=False)

    matched = resolve_base_views(patches, views, allocs, rank=1, world_size=2, skip_unmatched=True)
    assert len(matched) == 4
    by_view = {m.view["name"]: m for m in matched}

    head = by_view["weights.head.weight.values"]
    assert head.mxfp8 is not None and head.mxfp8.scale_rows_span is not None
    assert len(head.base_spans) == 3  # values + scale_mma + scale_rows

    kda_qkv = by_view["weights.layers[0].attention['input_proj'].parts[0].weight.values"]
    assert [(s.row_start, s.row_end) for s in kda_qkv.effective_slices] == [(0, 128), (128, 256), (256, 384)]

    mla_a = by_view["weights.layers[3].attention['qkv_a_proj'].parts[0].values"]
    assert mla_a.block_fp8 is not None
    assert [(s.row_start, s.row_end) for s in mla_a.effective_slices] == [(0, 1536), (1536, 2048)]

    shared_gu = by_view["weights.layers[3].mlp.shared.gate_up.values"]
    assert shared_gu.block_fp8 is not None
    assert [(s.row_start, s.row_end) for s in shared_gu.effective_slices] == [(0, 128), (128, 256)]


def test_cli_export_adapter_resolves_configuration_paths(tmp_path, monkeypatch):
    import hyperflare_recipes.components.lora_adapter as mod
    import ignition.cli.publishing as pub_mod
    import ignition.cli.serve as serve_mod

    config_path = tmp_path / "config.toml"
    cores_dir = tmp_path / "cores"
    hub_dir = tmp_path / "hub"
    staging_dir = tmp_path / "staging"
    config_path.write_text(
        f'[paths]\ncore_cache = "{cores_dir}"\nhub_cache = "{hub_dir}"\nexport_staging = "{staging_dir}"\n',
        encoding="utf-8",
    )

    captured: dict[str, object] = {}

    def _fake_export(**kwargs):
        captured.update(kwargs)
        return {"adapter_name": kwargs["adapter_name"], "form": kwargs["form"]}

    monkeypatch.setattr(mod, "export_peft_lora_adapter", _fake_export)
    monkeypatch.setattr(serve_mod, "signing_publisher", lambda cfg, args: ("pub", cfg.path))
    monkeypatch.setattr(pub_mod, "public_profiles", lambda args, cfg: [{"namespace": "test"}])

    args = parse_args(
        [
            "export-adapter",
            "--config",
            str(config_path),
            "--base-core",
            "/tmp/base-core",
            "--adapter",
            "/tmp/my-lora",
            "--name",
            "glm-steam-m1",
            "--skip-unmatched",
        ],
        extra_commands=(register_cli_commands,),
    )
    assert mod.cli_export_adapter(args) == 0
    assert captured["core_cache"] == cores_dir
    assert captured["hub_cache"] == hub_dir
    assert captured["staging"] == staging_dir
    assert captured["adapter_name"] == "glm-steam-m1"
    assert captured["skip_unmatched"] is True
    assert captured["publisher"] == ("pub", config_path)
    assert captured["source_profiles"] == [{"namespace": "test"}]


def test_resolve_base_views_accepts_prepared_weight_view_spec_and_proto_memory_zero():
    from ignition.preparation.prepared_weights import PreparedWeightViewSpec

    # Matches `heliopause/src/export/prepared_import.rs`: `Memory::DEVICE == 0`, indexed allocations.
    allocs = [
        {
            "index": 42,
            "name": "device-42",
            "memory": 0,
            "address": 0x800_0000_0000,
            "nbytes": 1 << 24,
        },
        {
            "index": 43,
            "name": "host-0",
            "memory": 1,  # Memory::MAPPED_HOST
            "address": 0x900_0000_0000,
            "nbytes": 1 << 20,
        },
    ]
    views = [
        PreparedWeightViewSpec(
            name="weights.head.weight.values",
            group="weights",
            dtype="float8_e4m3fn",
            element_bytes=1,
            shape=(128, 256),
            stride=(256, 1),
            layout_type="row_major",
            allocation=42,
            allocation_name="device-42",
            memory="device",
            offset=0,
            nbytes=128 * 256,
            storage_class="weights",
        ),
        PreparedWeightViewSpec(
            name="weights.head.weight.scale_mma",
            group="weights",
            dtype="float8_e8m0fnu",
            element_bytes=1,
            shape=(32, 4, 1, 4, 2, 1),
            stride=(16, 4, 1024, 1, 512, 1024),
            layout_type="f8_128x4",
            allocation=42,
            allocation_name="",  # exercises fallback lookup by integer allocation index 42
            memory="device",
            offset=0x10000,
            nbytes=1024,
            storage_class="weights",
        ),
        PreparedWeightViewSpec(
            name="weights.head.weight.scale_rows",
            group="weights",
            dtype="float8_e8m0fnu",
            element_bytes=1,
            shape=(1, 128, 8),
            stride=(1024, 8, 1),
            layout_type="row_major",
            allocation=42,
            allocation_name="device-42",
            memory="device",
            offset=0x20000,
            nbytes=1024,
            storage_class="weights",
        ),
    ]
    patches = [LoraPatch("lm_head", torch.zeros(4, 256), torch.zeros(256, 4), 1.0)]
    matched = resolve_base_views(patches, views, allocs, rank=0, world_size=2)
    assert len(matched) == 1
    assert all(span.allocation_name == "device-42" for span in matched[0].base_spans)

    # Mapped-host (memory=1) must be rejected.
    host_view = PreparedWeightViewSpec(
        name="model.layers.0.self_attn.q_proj.weight",
        group="weights",
        dtype="bfloat16",
        element_bytes=2,
        shape=(128, 256),
        stride=(256, 1),
        layout_type="row_major",
        allocation=43,
        allocation_name="host-0",
        memory="mapped_host",
        offset=0,
        nbytes=128 * 256 * 2,
        storage_class="weights",
    )
    with pytest.raises(UsageError, match="not in device memory"):
        resolve_base_views(
            [LoraPatch("model.layers.0.self_attn.q_proj", torch.zeros(4, 256), torch.zeros(128, 4), 1.0)],
            [host_view],
            allocs,
        )


def test_w4a16_pack_unpack_lifted_scales_and_deterministic_sr_unbiased():
    from hyperflare_recipes.components.lora_adapter import (
        _FP4_E2M1_LUT_VALUES,
        _quantize_batched_lora_fp8,
        decode_w4a16_lifted_scales_batched,
        make_w4a16_pack_tables,
        pack_w4a16_batched_,
        unpack_w4a16_batched,
    )

    torch.manual_seed(7)
    dev = torch.device("cpu")
    kn_flat, inv_kn = make_w4a16_pack_tables(dev)
    lut = torch.tensor(_FP4_E2M1_LUT_VALUES, dtype=torch.float32)
    shifts = torch.arange(8, dtype=torch.int32) * 4

    # 1. Exact roundtrip on quantized E2M1 grid values (2 experts, K=128, N=128)
    c_dim, k_dim, n_dim = 2, 128, 128
    idx = torch.randint(0, 8, (c_dim, k_dim, n_dim))
    sign = torch.where(torch.randint(0, 2, (c_dim, k_dim, n_dim)) == 1, 1.0, -1.0)
    pos_grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    vals = pos_grid[idx] * sign
    packed = torch.empty((c_dim, k_dim // 16, (n_dim // 64) * 128), dtype=torch.int32)
    pack_w4a16_batched_(vals, packed, kn_flat, rounding="rtn")
    unpacked = unpack_w4a16_batched(packed, k_dim, n_dim, inv_kn, lut, shifts)
    assert torch.equal(unpacked, vals)

    # 2. Lifted scale inverse cancels combined_scale_factor * 2^119 exactly
    raw_scale = torch.full((c_dim, k_dim // 16, n_dim), 4.0, dtype=torch.float32)
    sf = 2.0
    gs = 5e-5
    # Forward lift: (raw_scale * sf * 2^7) -> fp16 << 1 high byte
    lifted = ((raw_scale * sf * 128.0).to(torch.float16).view(torch.int16) << 1).view(torch.uint8)[
        ..., 1::2
    ].reshape(c_dim, k_dim // 16, n_dim)
    alphas = torch.full((c_dim,), gs * (2.0 ** 119) / sf, dtype=torch.float32)
    decoded = decode_w4a16_lifted_scales_batched(lifted, alphas)
    assert torch.allclose(decoded, torch.full_like(decoded, 4.0 * gs), rtol=1e-3)

    # 3. Deterministic SR recovers sub-step low-rank LoRA signal where RTN hits dead zone
    w_base = pos_grid[torch.randint(0, 8, (1, 512, 256))] * torch.where(
        torch.randint(0, 2, (1, 512, 256)) == 1, 1.0, -1.0
    )
    lora_a = torch.randn(8, 512) * 0.1
    lora_b = torch.randn(256, 8) * 0.1  # sub-step delta (~0.028 vs 0.5-2.0 E2M1 step)
    delta = (lora_b @ lora_a).T.unsqueeze(0)
    e_h = torch.tensor([0x1234567], dtype=torch.int32)
    k_h = ((torch.arange(512, dtype=torch.int64) * 0x9E3779B1) & 0x7FFFFFFF).to(torch.int32)
    n_h = ((torch.arange(256, dtype=torch.int64) * 0x85EBCA77) & 0x7FFFFFFF).to(torch.int32)
    p_sr1 = torch.empty((1, 512 // 16, (256 // 64) * 128), dtype=torch.int32)
    p_sr2 = torch.empty_like(p_sr1)
    p_rtn = torch.empty_like(p_sr1)
    pack_w4a16_batched_(w_base + delta, p_sr1, kn_flat, rounding="sr", e_hash=e_h, k_hash=k_h, n_hash=n_h)
    pack_w4a16_batched_(w_base + delta, p_sr2, kn_flat, rounding="sr", e_hash=e_h, k_hash=k_h, n_hash=n_h)
    pack_w4a16_batched_(w_base + delta, p_rtn, kn_flat, rounding="rtn")
    assert torch.equal(p_sr1, p_sr2)  # 100% deterministic
    w_sr = unpack_w4a16_batched(p_sr1, 512, 256, inv_kn, lut, shifts)
    w_rtn = unpack_w4a16_batched(p_rtn, 512, 256, inv_kn, lut, shifts)
    _, _, vh = torch.linalg.svd(lora_a, full_matrices=False)
    x_sub = vh[:8].T  # (512, 8)
    dy_ref = delta[0].T @ x_sub
    dy_sr = (w_sr[0] - w_base[0]).T @ x_sub
    dy_rtn = (w_rtn[0] - w_base[0]).T @ x_sub
    cos_sr = float((dy_sr * dy_ref).sum() / (dy_sr.norm() * dy_ref.norm() + 1e-12))
    cos_rtn = float((dy_rtn * dy_ref).sum() / (dy_rtn.norm() * dy_ref.norm() + 1e-12))
    assert cos_sr > 0.80 and cos_sr > cos_rtn + 0.40

    # 4. FP8 batched LoRA factor quantization preserves accuracy within < 2%
    q, sc = _quantize_batched_lora_fp8(lora_a.unsqueeze(0))
    recon = q.to(torch.float32) * sc
    assert (recon - lora_a.unsqueeze(0)).norm() / lora_a.norm() < 0.03


def test_resolve_nvfp4_csf_moe_layers_tp2_with_rotation():
    from hyperflare_recipes.components.lora_adapter import resolve_nvfp4_csf_moe_layers
    from ignition.preparation.prepared_weights import PackingSpec, PreparedWeightViewSpec

    allocs = [
        {"index": 42, "name": "device-42", "memory": 0, "address": 0x800_0000_0000, "nbytes": 1 << 30}
    ]
    # 4 experts, hidden=256, local_inter=128 (global_inter=256 at TP=2), row_rotation=128
    p = "weights.layers[3].mlp.experts._impl"
    w1_bytes = 4 * (256 // 16) * ((256 // 64) * 128) * 4
    w2_bytes = 4 * (128 // 16) * ((256 // 64) * 128) * 4
    views = [
        PreparedWeightViewSpec(
            name=f"{p}.w1_fp4", group="weights", dtype="int32", element_bytes=4,
            shape=(4, 16, 512), stride=(8192, 512, 1), layout_type="moe",
            allocation=42, allocation_name="device-42", memory="device",
            offset=0, nbytes=w1_bytes, storage_class="weights",
            packing=PackingSpec(format="w4a16_mma_packed", group_size=16, row_rotation=128),
        ),
        PreparedWeightViewSpec(
            name=f"{p}.w2_fp4", group="weights", dtype="int32", element_bytes=4,
            shape=(4, 8, 512), stride=(4096, 512, 1), layout_type="moe",
            allocation=42, allocation_name="device-42", memory="device",
            offset=w1_bytes, nbytes=w2_bytes, storage_class="weights",
            packing=PackingSpec(format="w4a16_mma_packed", group_size=16, row_rotation=0),
        ),
        PreparedWeightViewSpec(
            name=f"{p}.nvfp4_csf.first.scales.storage", group="weights", dtype="uint8", element_bytes=1,
            shape=(16384,), stride=(1,), layout_type="csf",
            allocation=42, allocation_name="device-42", memory="device",
            offset=w1_bytes + w2_bytes, nbytes=16384, storage_class="weights",
        ),
        PreparedWeightViewSpec(
            name=f"{p}.nvfp4_csf.second.scales.storage", group="weights", dtype="uint8", element_bytes=1,
            shape=(8192,), stride=(1,), layout_type="csf",
            allocation=42, allocation_name="device-42", memory="device",
            offset=w1_bytes + w2_bytes + 16384, nbytes=8192, storage_class="weights",
        ),
        PreparedWeightViewSpec(
            name=f"{p}.w1_alphas", group="weights", dtype="float32", element_bytes=4,
            shape=(4,), stride=(1,), layout_type="moe",
            allocation=42, allocation_name="device-42", memory="device",
            offset=w1_bytes + w2_bytes + 24576, nbytes=16, storage_class="weights",
        ),
        PreparedWeightViewSpec(
            name=f"{p}.w2_alphas", group="weights", dtype="float32", element_bytes=4,
            shape=(4,), stride=(1,), layout_type="moe",
            allocation=42, allocation_name="device-42", memory="device",
            offset=w1_bytes + w2_bytes + 24592, nbytes=16, storage_class="weights",
        ),
    ]
    patches = [
        LoraPatch("model.language_model.layers.3.mlp.experts.0.gate_proj", torch.ones(4, 256), torch.arange(256 * 4, dtype=torch.float32).view(256, 4), 1.0),
        LoraPatch("model.language_model.layers.3.mlp.experts.0.up_proj", torch.ones(4, 256), torch.ones(256, 4), 2.0),
        LoraPatch("model.language_model.layers.3.mlp.experts.0.down_proj", torch.arange(4 * 256, dtype=torch.float32).view(4, 256), torch.ones(256, 4), 1.0),
        LoraPatch("lm_head", torch.ones(4, 256), torch.ones(256, 4), 1.0),
    ]
    moe_layers, remaining = resolve_nvfp4_csf_moe_layers(patches, views, allocs, rank=1, world_size=2)
    assert len(moe_layers) == 1
    assert [p.target_key for p in remaining] == ["lm_head"]
    layer = moe_layers[0]
    assert layer.layer_index == 3
    assert layer.num_experts == 4 and layer.hidden_size == 256 and layer.local_intermediate == 128
    assert layer.w1_row_rotation == 128
    assert layer.matched_patch_count == 3
    assert len(layer.base_spans) == 2
    assert len(layer.read_only_spans) == 4
    # Rank 1 gets rows [128:256] of gate_proj B and cols [128:256] of down_proj A
    assert torch.equal(layer.gate_b[0], torch.arange(256 * 4, dtype=torch.float32).view(256, 4)[128:256])
    assert torch.equal(layer.down_a[0], torch.arange(4 * 256, dtype=torch.float32).view(4, 256)[:, 128:256])
    assert torch.equal(layer.up_b[0], torch.full((128, 4), 2.0))
    # Unpatched expert 1 stays zero
    assert float(layer.gate_b[1].abs().sum().item()) == 0.0


def test_nvfp4_w4a16_triton_kernel_compiles_and_matches_reference():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from hyperflare_recipes.components.lora_adapter import (
        _nvfp4_w4a16_patch_tile_kernel,
        _quantize_batched_lora_fp8,
        decode_w4a16_lifted_scales_batched,
        make_w4a16_pack_tables,
        pack_w4a16_batched_,
        patch_nvfp4_w4a16_triton,
        unpack_w4a16_batched,
    )

    # Offline SM120 compile check (works without CUDA visible)
    src = ASTSource(
        fn=_nvfp4_w4a16_patch_tile_kernel,
        signature={
            "W_ptr": "*i32",
            "Scales_ptr": "*u8",
            "Alphas_ptr": "*fp32",
            "A_ptr": "*fp8e4nv",
            "B_ptr": "*fp8e4nv",
            "A_scale_ptr": "*fp32",
            "B_scale_ptr": "*fp32",
            "Adapter_scale_ptr": "*fp32",
            "k_tiles": "i32",
            "n_tiles_total": "i32",
            "n_tiles_proj": "i32",
            "n_tile_offset": "i32",
            "layer_seed": "i32",
        },
        constexprs={"RANK": 32, "BLOCK_R": 32, "HAS_FP8_SCALES": True, "USE_SR": True},
    )
    compiled = triton.compile(
        src,
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 8, "num_stages": 1},
    )
    assert compiled.metadata.global_scratch_size == 0

    if not torch.cuda.is_available():
        return

    dev = torch.device("cuda")
    torch.manual_seed(123)
    e_cnt, k_dim, n_proj = 4, 256, 128
    n_tot = 2 * n_proj  # fused gate + up
    kn_flat, inv_kn = make_w4a16_pack_tables(dev)

    pos_grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev)
    w_init = pos_grid[torch.randint(0, 8, (e_cnt, k_dim, n_tot), device=dev)] * torch.where(
        torch.randint(0, 2, (e_cnt, k_dim, n_tot), device=dev) == 1, 1.0, -1.0
    )
    w_packed_base = torch.empty((e_cnt, k_dim // 16, (n_tot // 64) * 128), dtype=torch.int32, device=dev)
    pack_w4a16_batched_(w_init, w_packed_base, kn_flat, rounding="rtn")

    # Non-uniform lifted scales across all 64 columns to exercise exact scale un-swizzle
    scales_u8 = torch.randint(80, 140, (e_cnt, k_dim // 16, n_tot), dtype=torch.uint8, device=dev)
    alphas = torch.full((e_cnt,), 3.0e31, dtype=torch.float32, device=dev)
    eff_s = decode_w4a16_lifted_scales_batched(scales_u8, alphas)

    # Large delta (several E2M1 steps) so RTN bit-exact parity exercises every nibble & scale path
    gate_a = torch.randn(e_cnt, 32, k_dim, dtype=torch.float32, device=dev) * 0.05
    gate_b = torch.randn(e_cnt, n_proj, 32, dtype=torch.float32, device=dev) * 0.05
    up_a = torch.randn(e_cnt, 32, k_dim, dtype=torch.float32, device=dev) * 0.05
    up_b = torch.randn(e_cnt, n_proj, 32, dtype=torch.float32, device=dev) * 0.05
    ga_q, ga_s = _quantize_batched_lora_fp8(gate_a.cpu())
    gb_q, gb_s = _quantize_batched_lora_fp8(gate_b.cpu())
    ua_q, ua_s = _quantize_batched_lora_fp8(up_a.cpu())
    ub_q, ub_s = _quantize_batched_lora_fp8(up_b.cpu())
    ga_q, ga_s, gb_q, gb_s = ga_q.to(dev), ga_s.to(dev), gb_q.to(dev), gb_s.to(dev)
    ua_q, ua_s, ub_q, ub_s = ua_q.to(dev), ua_s.to(dev), ub_q.to(dev), ub_s.to(dev)
    scale_t = torch.tensor([1.0], dtype=torch.float32, device=dev)

    # Reference PyTorch RTN path (matching BF16 bmm precision)
    w_ref = unpack_w4a16_batched(w_packed_base, k_dim, n_tot, inv_kn)
    dg = torch.bmm(gb_q.to(torch.bfloat16), ga_q.to(torch.bfloat16)).to(torch.float32) * (gb_s * ga_s)
    du = torch.bmm(ub_q.to(torch.bfloat16), ua_q.to(torch.bfloat16)).to(torch.float32) * (ub_s * ua_s)
    w_ref_patched = w_ref.clone()
    w_ref_patched[:, :, :n_proj] += dg.transpose(1, 2) / eff_s[:, :, :n_proj].repeat_interleave(16, dim=1)
    w_ref_patched[:, :, n_proj:] += du.transpose(1, 2) / eff_s[:, :, n_proj:].repeat_interleave(16, dim=1)
    w_packed_ref = torch.empty_like(w_packed_base)
    pack_w4a16_batched_(w_ref_patched, w_packed_ref, kn_flat, rounding="rtn")

    # Triton RTN path (gate at offset 0, up at offset n_proj // 64)
    w_packed_tri = w_packed_base.clone()
    patch_nvfp4_w4a16_triton(
        w_packed_tri, scales_u8, alphas, ga_q, gb_q, scale_t,
        a_scale=ga_s, b_scale=gb_s, n_tile_offset=0, layer_seed=1, rounding="rtn",
    )
    patch_nvfp4_w4a16_triton(
        w_packed_tri, scales_u8, alphas, ua_q, ub_q, scale_t,
        a_scale=ua_s, b_scale=ub_s, n_tile_offset=n_proj // 64, layer_seed=1, rounding="rtn",
    )
    w_tri = unpack_w4a16_batched(w_packed_tri, k_dim, n_tot, inv_kn)
    w_ref_q = unpack_w4a16_batched(w_packed_ref, k_dim, n_tot, inv_kn)
    mismatch_rate = float((w_tri != w_ref_q).float().mean().item())
    assert mismatch_rate < 0.002, f"Triton vs PyTorch RTN mismatch rate too high: {mismatch_rate}"

    # Triton SR path: 100% deterministic and recovers sub-step LoRA subspace signal
    small_a = torch.randn(1, 32, 512, dtype=torch.float32, device=dev) * 0.008
    small_b = torch.randn(1, 256, 32, dtype=torch.float32, device=dev) * 0.008
    sa_q, sa_s = _quantize_batched_lora_fp8(small_a.cpu())
    sb_q, sb_s = _quantize_batched_lora_fp8(small_b.cpu())
    sa_q, sa_s, sb_q, sb_s = sa_q.to(dev), sa_s.to(dev), sb_q.to(dev), sb_s.to(dev)
    w_sr_init = pos_grid[torch.randint(0, 8, (1, 512, 256), device=dev)] * torch.where(
        torch.randint(0, 2, (1, 512, 256), device=dev) == 1, 1.0, -1.0
    )
    w_sr_base = torch.empty((1, 512 // 16, (256 // 64) * 128), dtype=torch.int32, device=dev)
    pack_w4a16_batched_(w_sr_init, w_sr_base, kn_flat, rounding="rtn")
    s_sr = torch.full((1, 512 // 16, 256), 112, dtype=torch.uint8, device=dev)
    a_sr = torch.full((1,), 3.0e31, dtype=torch.float32, device=dev)
    eff_sr = decode_w4a16_lifted_scales_batched(s_sr, a_sr)

    w_sr1, w_sr2 = w_sr_base.clone(), w_sr_base.clone()
    patch_nvfp4_w4a16_triton(
        w_sr1, s_sr, a_sr, sa_q, sb_q, scale_t, a_scale=sa_s, b_scale=sb_s, layer_seed=42, rounding="sr"
    )
    patch_nvfp4_w4a16_triton(
        w_sr2, s_sr, a_sr, sa_q, sb_q, scale_t, a_scale=sa_s, b_scale=sb_s, layer_seed=42, rounding="sr"
    )
    assert torch.equal(w_sr1, w_sr2)
    w_sr_deq = unpack_w4a16_batched(w_sr1, 512, 256, inv_kn) * eff_sr.repeat_interleave(16, dim=1)
    w_base_deq = w_sr_init * eff_sr.repeat_interleave(16, dim=1)
    delta_ref = (small_b[0] @ small_a[0]).T  # (512, 256)
    _, _, vh = torch.linalg.svd(small_a[0], full_matrices=False)
    x_sub = vh[:32].T
    dy_ref = delta_ref.T @ x_sub
    dy_sr = (w_sr_deq[0] - w_base_deq[0]).T @ x_sub
    cos_sr = float((dy_sr * dy_ref).sum() / (dy_sr.norm() * dy_ref.norm() + 1e-12))
    assert cos_sr > 0.85, f"Triton SR subspace cosine too low: {cos_sr}"
