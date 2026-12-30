# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit, planning, contract, and cooperative-grid tests for OvisOCR3."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.parameters import OnlineMXFP8Parameters
from hyperflare_recipes.recipes import aliases, recipes, resolve
from hyperflare_recipes.recipes.ovis_ocr3 import config as ovis_config
from hyperflare_recipes.recipes.ovis_ocr3 import contract as ovis_contract
from hyperflare_recipes.recipes.ovis_ocr3 import cute_decode_megakernel as ovis_mg
from hyperflare_recipes.recipes.ovis_ocr3 import cute_kernels as ovis_ck
from hyperflare_recipes.recipes.ovis_ocr3 import frontend as ovis_frontend
from hyperflare_recipes.recipes.ovis_ocr3 import pool as ovis_pool
from hyperflare_recipes.recipes.ovis_ocr3 import recipe as ovis_recipe
from hyperflare_recipes.recipes.ovis_ocr3 import weights as ovis_weights
from hyperflare_recipes.recipes.ovis_ocr3.bootstrap import (
    PRECISION_SCOPES,
    PreparationConfig,
    resolve_precision,
)
from hyperflare_recipes.recipes.qwen38_dense.recipe import VISION_TOWER_BYTES_08B
from ignition.preparation import contract as ignition_contract
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature


def _sample_ovis_ocr3_raw_config() -> dict:
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "image_token_id": ovis_config.IMAGE_TOKEN_ID,
        "video_token_id": ovis_config.VIDEO_TOKEN_ID,
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": ovis_config.HIDDEN,
            "intermediate_size": ovis_config.INTERMEDIATE,
            "num_hidden_layers": ovis_config.NUM_LAYERS,
            "num_attention_heads": ovis_config.Q_HEADS,
            "num_key_value_heads": ovis_config.KV_HEADS,
            "head_dim": ovis_config.HEAD_DIM,
            "hidden_act": "silu",
            "attention_bias": False,
            "attn_output_gate": True,
            "linear_conv_kernel_dim": ovis_config.GDN_CONV_KERNEL,
            "linear_key_head_dim": ovis_config.GDN_HEAD_DIM,
            "linear_num_key_heads": ovis_config.GDN_K_HEADS,
            "linear_num_value_heads": ovis_config.GDN_V_HEADS,
            "linear_value_head_dim": ovis_config.GDN_HEAD_DIM,
            "tie_word_embeddings": True,
            "vocab_size": ovis_config.VOCABULARY,
            "rms_norm_eps": ovis_config.RMS_NORM_EPS,
            "layer_types": list(ovis_config.LAYER_TYPES),
            "rope_parameters": {
                "rope_type": "default",
                "partial_rotary_factor": ovis_config.PARTIAL_ROTARY_FACTOR,
                "mrope_interleaved": True,
                "mrope_section": list(ovis_config.MROPE_SECTIONS),
                "rope_theta": ovis_config.ROPE_THETA,
            },
        },
        "vision_config": {
            "model_type": "qwen3_5",
            "depth": ovis_config.VISION_DEPTH,
            "hidden_size": ovis_config.VISION_HIDDEN,
            "num_heads": ovis_config.VISION_HEADS,
            "intermediate_size": ovis_config.VISION_INTERMEDIATE,
            "hidden_act": "gelu_pytorch_tanh",
            "in_channels": ovis_config.VISION_IN_CHANNELS,
            "patch_size": ovis_config.VISION_PATCH_SIZE,
            "temporal_patch_size": ovis_config.VISION_TEMPORAL_PATCH_SIZE,
            "spatial_merge_size": ovis_config.VISION_MERGE_SIZE,
            "num_position_embeddings": ovis_config.VISION_POS_EMBEDS,
            "out_hidden_size": ovis_config.HIDDEN,
            "deepstack_visual_indexes": [],
        },
    }


def test_ovis_ocr3_recipe_registration_and_torch_free_declaration():
    registered = [r for r in recipes() if r.name == "ovis_ocr3"]
    assert len(registered) == 1
    assert registered[0] is ovis_recipe.RECIPE
    assert "ovis-ocr3" in aliases()
    assert getattr(ovis_recipe.RECIPE, "matches_config", None) is None

    pinned = ovis_recipe.RECIPE.checkpoints[0].revision
    assert len(pinned) == 40
    for query in ("ovis-ocr3", "ATH-MaaS/OvisOCR3", f"ATH-MaaS/OvisOCR3@{pinned}"):
        resolved = resolve(query)
        assert resolved.recipe is ovis_recipe.RECIPE
        assert resolved.recipe.served_model_name == "OvisOCR3"
        assert resolved.checkpoint.repository == "ATH-MaaS/OvisOCR3"
        assert resolved.checkpoint.revision == pinned
        assert resolved.checkpoint.architecture == "Qwen3_5ForConditionalGeneration"
        assert resolved.checkpoint.device_bytes <= resolved.checkpoint.stored_bytes

    # Qwen/Qwen3.5-0.8B continues to resolve to qwen35_08b (no unintended config-match shadowing).
    assert resolve("Qwen/Qwen3.5-0.8B").recipe.name == "qwen35_08b"

    # Exact vision tower byte budget matches 12L/768 ViT + merger BF16 weights.
    expected_vision_bytes = sum(
        math.prod(shape) * 2
        for key, shape in ovis_weights.expected_checkpoint_shapes(vision=True).items()
        if key.startswith(f"{ovis_config.VISION_PREFIX}.")
    )
    assert expected_vision_bytes == 201_185_792
    assert ovis_recipe.VISION_TOWER_BYTES == expected_vision_bytes == VISION_TOWER_BYTES_08B

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.recipes.ovis_ocr3.recipe import RECIPE; "
            "assert RECIPE.name == 'ovis_ocr3'; "
            "assert not {'torch', 'transformers', 'flare_heliopause'} & set(sys.modules)",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_ovis_ocr3_config_load_rotary_precision_and_preparation_validation(tmp_path):
    raw = _sample_ovis_ocr3_raw_config()
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")

    cfg_bf16 = ovis_config.OvisOCR3Config.load(tmp_path, kv_dtype="bfloat16")
    assert cfg_bf16.num_layers == 24
    assert cfg_bf16.hidden == 1024
    assert cfg_bf16.intermediate == 3584
    assert cfg_bf16.vocabulary == 248320
    assert cfg_bf16.kv_torch_dtype == torch.bfloat16
    assert cfg_bf16.kv_element_bytes == 2

    cfg_fp8 = ovis_config.OvisOCR3Config.load(tmp_path, vision=False, kv_dtype="float8_e4m3fn")
    assert cfg_fp8.vision is None
    assert cfg_fp8.kv_torch_dtype == torch.float8_e4m3fn
    assert cfg_fp8.kv_element_bytes == 1

    axes = ovis_config.rotary_axes(raw["text_config"]["rope_parameters"])
    assert axes.shape == (32,)
    assert int((axes == 0).sum()) == 11
    assert int((axes == 1).sum()) == 11
    assert int((axes == 2).sum()) == 10

    with pytest.raises(ValueError, match="must be 'bfloat16' or 'float8_e4m3fn'"):
        ovis_config.OvisOCR3Config.load(tmp_path, kv_dtype="int8")

    base_params = ovis_recipe.RECIPE.parameters
    assert resolve_precision(base_params) == (False, False, False, False, "bfloat16")
    assert tuple(PRECISION_SCOPES) == base_params.online_mxfp8.supported_scopes
    assert base_params.online_mxfp8.default_scope == "llm-bf16kv-bf16vit"

    # Default --online-mxfp8 quantizes LLM body only, leaving KV, head, and ViT in BF16.
    default_on = replace(base_params, online_mxfp8=replace(base_params.online_mxfp8, enabled=True, scope=None))
    assert resolve_precision(default_on) == (True, False, False, False, "bfloat16")

    for scope in base_params.online_mxfp8.supported_scopes:
        enabled = replace(base_params, online_mxfp8=replace(base_params.online_mxfp8, enabled=True, scope=scope))
        llm_mxfp8, vit_mxfp8, head_mxfp8, fp8_attn, kv_dtype = resolve_precision(enabled)
        assert llm_mxfp8 is True
        assert head_mxfp8 is ("-head-" in scope)
        assert kv_dtype == ("float8_e4m3fn" if "-fp8kv-" in scope else "bfloat16")
        assert vit_mxfp8 is (not scope.endswith("-bf16vit"))
        assert fp8_attn is scope.endswith("-fp8vit")

    bad_scope = replace(
        base_params,
        online_mxfp8=OnlineMXFP8Parameters(
            enabled=True,
            scope="bad-scope",
            supported_scopes=("llm-bf16kv-bf16vit", "bad-scope"),
            default_scope="llm-bf16kv-bf16vit",
        ),
    )
    with pytest.raises(ValueError, match="unsupported ovis_ocr3 online_mxfp8 scope"):
        resolve_precision(bad_scope)

    prep = PreparationConfig(parameters=base_params)
    assert prep.vision is True
    assert prep.request_capacity >= base_params.max_concurrency

    with pytest.raises(ValueError, match="128-aligned"):
        PreparationConfig(parameters=base_params, context=50)
    with pytest.raises(ValueError, match="128-aligned"):
        PreparationConfig(parameters=replace(base_params, prefill_chunk=100))


def test_ovis_ocr3_pool_contract_frontend_and_manifest_verification(tmp_path):
    raw = _sample_ovis_ocr3_raw_config()
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    cfg_bf16 = ovis_config.OvisOCR3Config.load(tmp_path, kv_dtype="bfloat16")
    cfg_fp8 = ovis_config.OvisOCR3Config.load(tmp_path, kv_dtype="float8_e4m3fn")

    layout_text = ovis_pool.continuation_layout(cfg_bf16, rotary_offset=False)
    layout_image = ovis_pool.continuation_layout(cfg_bf16, rotary_offset=True)
    assert layout_text.row_bytes == ovis_recipe.STATE_ROW_BYTES_TEXT
    assert layout_image.row_bytes == ovis_recipe.STATE_ROW_BYTES_IMAGE
    assert ovis_pool.page_bytes(cfg_bf16) == ovis_recipe.KV_PAGE_BYTES_BF16
    assert ovis_pool.page_bytes(cfg_fp8) == ovis_recipe.KV_PAGE_BYTES_BF16 // 2

    # Checkpoint manifest verification covers all 473 keys.
    expected_shapes = ovis_weights.expected_checkpoint_shapes(vision=True)
    assert len(expected_shapes) == 473
    full_manifest = SimpleNamespace(tensors={k: SimpleNamespace(shape=v) for k, v in expected_shapes.items()})
    report = ovis_weights.verify_checkpoint_manifest(full_manifest, vision=True)
    assert report == {"total_keys": 473, "missing": 0, "unexpected": 0, "shape_mismatches": 0}

    missing_key = next(iter(expected_shapes))
    bad_manifest = SimpleNamespace(
        tensors={k: SimpleNamespace(shape=v) for k, v in expected_shapes.items() if k != missing_key}
    )
    with pytest.raises(ValueError, match="missing"):
        ovis_weights.verify_checkpoint_manifest(bad_manifest, vision=True)

    # SHA-256-pinned chat_template.patch.json validates exact source digest and fails closed on drift.
    patch_data = json.loads(ovis_frontend.CHAT_TEMPLATE_PATCH.read_text(encoding="utf-8"))
    assert patch_data["source"] == {
        "repository": "ATH-MaaS/OvisOCR3",
        "revision": ovis_recipe.RECIPE.checkpoints[0].revision,
        "filename": "chat_template.jinja",
    }
    assert len(patch_data["source_sha256"]) == 64
    assert len(patch_data["result_sha256"]) == 64
    assert patch_data["insertions"] == sorted(patch_data["insertions"])
    assert len(patch_data["insertions"]) == 2

    (tmp_path / "chat_template.jinja").write_bytes(b"modified template without matching sha256")
    with pytest.raises(ValueError, match="checkpoint chat template does not match"):
        ovis_frontend.chat_template_asset(tmp_path)

    # If the pinned checkpoint template is present locally, verify exact SHA-256 patching end-to-end.
    local_template = Path("/data/cz_ocr_dataset/models/OvisOCR3/chat_template.jinja")
    if local_template.is_file():
        src_bytes = local_template.read_bytes()
        (tmp_path / "chat_template.jinja").write_bytes(src_bytes)
        asset = ovis_frontend.chat_template_asset(tmp_path)
        assert asset["sha256"] == patch_data["result_sha256"]
        assert asset["text"].count("{%- mark -%}") == len(patch_data["insertions"])
        assert asset["text"].replace("{%- mark -%}", "").encode("utf-8") == src_bytes
        (tmp_path / "chat_template.jinja").write_bytes(src_bytes + b" ")
        with pytest.raises(ValueError, match="checkpoint chat template does not match") as exc_info:
            ovis_frontend.chat_template_asset(tmp_path)
        assert hashlib.sha256(src_bytes + b" ").hexdigest() in str(exc_info.value)

    # Contract validation for text-only and vision modes.
    pool_fp8 = ovis_pool.ContinuationPool.for_model(cfg_fp8, slots=2, pages=3, device=torch.device("meta"))
    assert ovis_contract.checkpoint_encoding("cache.layer3.key", torch.uint8, (ovis_config.PAGE_TOKENS * 512,)) == (
        ignition_contract.CodecEncoding.FP8_PAGE_512
    )
    buffers = {
        "state_pool": pool_fp8.backing,
        "request_pending_token": torch.empty((2,), dtype=torch.int64, device="meta"),
        "page_tables": torch.empty((2, 4), dtype=torch.int32, device="meta"),
        **pool_fp8.pages,
    }
    sigs = {
        "decode1": GraphSignature("decode", 1, 1, ("token_ids",), speculation_enabled=False),
        "prefill128": GraphSignature("prefill", 1, 128, ("token_ids", "prefill_positions"), speculation_enabled=False),
        "vision512": GraphSignature("vision", 1, 512, ("vision_pixel_values",), speculation_enabled=None),
    }
    mc = ovis_contract.prepare(sigs, buffers, pool_fp8, image_slots=2)
    assert mc["vision"]["feature_slots"] == 2
    assert mc["frontend"]["position_dimensions"] == 3
    assert mc["frontend"]["image_preparation"] == p.QWEN_IMAGE_PREPARATION
    assert mc["frontend"]["image_layout"] == p.QWEN_IMAGE_LAYOUT

    with pytest.raises(ValueError, match="vision graphs require"):
        ovis_contract.prepare(sigs, buffers, pool_fp8, image_slots=0)


def test_ovis_ocr3_megakernel_cooperative_sm_contract(monkeypatch):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

    assert ovis_mg.MEGAKERNEL_MIN_COMPUTE_SMS == 1
    assert ovis_mg.COOPERATIVE_GRID_POLICY == "clamp_largest_axis"

    # Scratch layout and split count are independent of GPU SM count, and reserve
    # per-split partial buffers for deterministic o_proj and down_proj reduction.
    for batch_size in (1, 2, 4, 8):
        layout = ovis_mg.megakernel_scratch_layout(batch_size)
        assert ovis_mg.megakernel_scratch_layout(batch_size, 376) == ovis_mg.megakernel_scratch_layout(batch_size, 2)
        assert layout == ovis_mg.megakernel_scratch_layout(batch_size, 80)
        assert layout["o_fp32"] % 256 == 0
        assert layout["down_fp32"] % 256 == 0
        assert layout["down_fp32"] - layout["o_fp32"] >= batch_size * ovis_mg.O_SPLIT_K * ovis_mg.HIDDEN * 4
        assert layout["split_o"] - layout["down_fp32"] >= batch_size * ovis_mg.DOWN_SPLIT_K * ovis_mg.HIDDEN * 4

    # optimal_num_ctas sizes to active SMs * min(2, blocks_per_sm) across SKUs and Green Context partitions.
    for active_sms, bps, expected_ctas in (
        (188, 2, 376),
        (188, 4, 376),
        (188, 1, 188),
        (48, 2, 96),
        (40, 2, 80),
        (16, 2, 32),
        (1, 2, 2),
        (1, 1, 1),
    ):
        monkeypatch.setattr(ovis_mg, "get_active_sm_count", lambda _dev, s=active_sms: s)
        monkeypatch.setattr(ovis_mg, "_compiled_blocks_per_sm", lambda _c, block_threads=128, b=bps: b)
        assert ovis_mg.optimal_num_ctas(torch.device("cpu"), 1, compiled=object()) == expected_ctas

    fn_handle = 0x72C0
    monkeypatch.setattr(ovis_mg, "_compiled_cu_function_handle", lambda _c: fn_handle)
    monkeypatch.setattr(ovis_mg, "_compiled_blocks_per_sm", lambda _c, block_threads=128: 2)

    with track_capture_min_compute_sms() as sm_tr, _static_triton.track_capture_cooperative_policies() as pol_tr:
        ovis_mg._record_megakernel_cooperative_capture(object(), 376)
    assert sm_tr["min_compute_sms"] == 1
    assert pol_tr == {fn_handle: "clamp_largest_axis"}

    # Without an active cooperative policy tracker, falls back to conservative grid-derived SM floor.
    with track_capture_min_compute_sms() as sm_tr:
        ovis_mg._record_megakernel_cooperative_capture(object(), 96)
    assert sm_tr["min_compute_sms"] == 48

    # Invalid negative num_ctas and invalid page_table layouts fail closed before launch.
    dummy = torch.zeros(1, dtype=torch.int64)
    res_b2 = torch.zeros((2, ovis_config.HIDDEN), dtype=torch.bfloat16)

    def _call_mg(res, pt, num_ctas=0):
        ovis_mg._op_decode_megakernel_24l(
            res, dummy, dummy, pt, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, 0,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            *([dummy] * 12),
            False, False, num_ctas,
        )

    with pytest.raises(ValueError, match="num_ctas must be nonnegative"):
        _call_mg(dummy, torch.zeros((1, 4), dtype=torch.int32), num_ctas=-1)
    with pytest.raises(ValueError, match="contiguous int32 2D page_table"):
        _call_mg(res_b2, torch.zeros((4,), dtype=torch.int32))
    with pytest.raises(ValueError, match="contiguous int32 2D page_table"):
        _call_mg(res_b2, torch.zeros((2, 8), dtype=torch.int32)[:, :4])
    with pytest.raises(ValueError, match="contiguous int32 2D page_table"):
        _call_mg(res_b2, torch.zeros((4, 2), dtype=torch.int32).t())
    with pytest.raises(ValueError, match="contiguous int32 2D page_table"):
        _call_mg(res_b2, torch.zeros((2, 4), dtype=torch.int64))
    with pytest.raises(ValueError, match="contiguous int32 2D page_table"):
        _call_mg(res_b2, torch.zeros((1, 4), dtype=torch.int32))


def test_ovis_ocr3_cute_kernels_validation_and_precompile_contracts(monkeypatch):
    # _op_vision_qkv_rope_split fails closed on non-float32 cos/sin, non-contiguous tensors, and wrong shapes/dtypes.
    seq = 16
    qkv = torch.zeros((seq, 2304), dtype=torch.bfloat16)
    cos = torch.zeros((seq, 32), dtype=torch.float32)
    sin = torch.zeros((seq, 32), dtype=torch.float32)
    q_bf16 = torch.zeros((seq, 12, 64), dtype=torch.bfloat16)
    k_bf16 = torch.zeros((seq, 12, 64), dtype=torch.bfloat16)
    v_bf16 = torch.zeros((seq, 12, 64), dtype=torch.bfloat16)
    q_fp8 = torch.zeros((seq, 12, 64), dtype=torch.float8_e4m3fn)
    k_fp8 = torch.zeros((seq, 12, 64), dtype=torch.float8_e4m3fn)
    v_fp8 = torch.zeros((seq, 12, 64), dtype=torch.float8_e4m3fn)

    with pytest.raises(ValueError, match="contiguous float32 cos"):
        ovis_ck.cute_vision_qkv_rope_split_fp8(qkv, cos.to(torch.bfloat16), sin, q_fp8, k_fp8, v_fp8)
    with pytest.raises(ValueError, match="contiguous float32 sin"):
        ovis_ck.cute_vision_qkv_rope_split(qkv, cos, sin.to(torch.bfloat16), q_bf16, k_bf16, v_bf16)
    with pytest.raises(ValueError, match="contiguous float32 cos"):
        ovis_ck.cute_vision_qkv_rope_split(qkv, cos.t().contiguous().t(), sin, q_bf16, k_bf16, v_bf16)
    with pytest.raises(ValueError, match="contiguous float32 sin"):
        ovis_ck.cute_vision_qkv_rope_split(qkv, cos, torch.zeros((seq, 16), dtype=torch.float32), q_bf16, k_bf16, v_bf16)
    with pytest.raises(ValueError, match="contiguous torch.float8_e4m3fn q_out"):
        ovis_ck.cute_vision_qkv_rope_split_fp8(qkv, cos, sin, q_bf16, k_fp8, v_fp8)

    # validate_fp8_vision_attn_support admits SM120/SM121 and rejects unsupported GPUs or missing symbols.
    for cap in ((10, 3), (9, 0), (12, 2)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        with pytest.raises(ValueError, match="requires SM120 or SM121"):
            ovis_ck.validate_fp8_vision_attn_support(torch.device("cpu"))

    fake_fmha = SimpleNamespace(compile_sm120_fmha_fp8_ragged_kernel=lambda *a, **k: None)
    for cap in ((12, 0), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.attention.fmha.sm120", fake_fmha)
        ovis_ck.validate_fp8_vision_attn_support(torch.device("cpu"))

        monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.attention.fmha.sm120", SimpleNamespace())
        with pytest.raises(RuntimeError, match="compile_sm120_fmha_fp8_ragged_kernel"):
            ovis_ck.validate_fp8_vision_attn_support(torch.device("cpu"))

    # precompile_all compiles both pos_cols=1 and pos_cols=3 for FP8 Q + FP8 KV and threads eps.
    qk_calls: list[tuple] = []
    rms_calls: list[tuple] = []
    monkeypatch.setattr(ovis_ck, "_get_gdn_decode_fused", lambda _d: None)
    monkeypatch.setattr(
        ovis_ck,
        "_get_qk_norm_mrope_kv",
        lambda _d, kv_fp8, q_fp8, pos_cols, eps: qk_calls.append((kv_fp8, q_fp8, pos_cols, eps)),
    )
    monkeypatch.setattr(ovis_ck, "_get_attn_output_gate", lambda _d, _m: None)
    monkeypatch.setattr(
        ovis_ck,
        "_get_residual_rmsnorm_mxfp8_1024",
        lambda _d, add_r, emit_b, eps: rms_calls.append((add_r, emit_b, eps)),
    )
    monkeypatch.setattr(ovis_ck, "_get_vision_pos_rope", lambda _d: None)
    monkeypatch.setattr(ovis_ck, "_get_vision_res_ln", lambda _d, _a, _m, _e: None)
    monkeypatch.setattr(ovis_ck, "_get_vision_qkv_rope", lambda _d, _f: None)
    monkeypatch.setattr(ovis_ck, "_get_vision_gelu_mxfp8", lambda _d: None)

    ovis_ck.precompile_all(
        torch.device("cpu"),
        include_vision=False,
        include_mxfp8=True,
        include_fp8_vit=False,
        kv_fp8=True,
        eps=1e-5,
    )
    assert qk_calls == [
        (True, False, 1, 1e-5),
        (True, True, 1, 1e-5),
        (True, False, 3, 1e-5),
        (True, True, 3, 1e-5),
    ]
    assert rms_calls == [
        (False, False, 1e-5),
        (True, False, 1e-5),
        (False, True, 1e-5),
        (True, True, 1e-5),
    ]


@pytest.mark.parametrize("quantized", [False, True])
def test_ovis_ocr3_model_weights_batches_flushes_and_matches_fields(monkeypatch, quantized):
    dims = {
        "NUM_LAYERS": 2,
        "NUM_GDN_LAYERS": 1,
        "NUM_FULL_LAYERS": 1,
        "LAYER_TYPES": ("linear_attention", "full_attention"),
        "HIDDEN": 32,
        "INTERMEDIATE": 64,
        "VOCABULARY": 48,
        "Q_HEADS": 2,
        "HEAD_DIM": 16,
        "Q_DIM": 32,
        "KV_DIM": 16,
        "QGKV_DIM": 96,
        "GDN_V_HEADS": 4,
        "GDN_HEAD_DIM": 8,
        "GDN_V_DIM": 32,
        "GDN_CONV_DIM": 96,
        "GDN_CONV_KERNEL": 4,
        "GDN_QKVZ_DIM": 128,
        "GDN_BA_DIM": 8,
        "VISION_DEPTH": 2,
        "VISION_HIDDEN": 32,
        "VISION_INTERMEDIATE": 64,
        "VISION_MERGER_DIM": 128,
        "VISION_POS_EMBEDS": 8,
        "VISION_IN_CHANNELS": 3,
        "VISION_TEMPORAL_PATCH_SIZE": 2,
        "VISION_PATCH_SIZE": 2,
    }
    for name, val in dims.items():
        monkeypatch.setattr(ovis_weights, name, val)

    shapes = ovis_weights.expected_checkpoint_shapes(vision=True)
    gen = torch.Generator().manual_seed(3026 if not quantized else 3027)
    sources = {k: torch.randn(shape, generator=gen, dtype=torch.bfloat16) for k, shape in shapes.items()}
    manifest = SimpleNamespace(tensors={k: SimpleNamespace(shape=shape) for k, shape in shapes.items()})

    flushes_by_label: list[tuple[str, int]] = []
    temp_flags: dict[str, bool] = {}

    class _RecordingLoader:
        def __init__(self, _manifest, _device, *, prefixes=(), progress=None, progress_label=""):
            self._prefixes = prefixes
            self._label = progress_label
            self._pending: list[tuple[torch.Tensor, torch.Tensor]] = []
            self._flushes = 0
            self._session = SimpleNamespace(flush=self._flush)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            flushes_by_label.append((self._label, self._flushes))
            return False

        def _require_open(self):
            pass

        def _flush(self):
            self._flushes += 1
            for dst, src in self._pending:
                dst.copy_(src)
            self._pending.clear()

        def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            assert any(name.startswith(pref) for pref in self._prefixes), name
            src = sources[name]
            dst = torch.empty_like(src, dtype=src.dtype if dtype is None else dtype)
            temp_flags[name] = bool(temporary)
            self._pending.append((dst, src))
            return dst

        def load_tensors(self, names, *, extents=None, temporary=False):
            del extents
            out = tuple(self._queue_tensor(name, temporary=temporary) for name in names)
            self._flush()
            return out

        def load_tensor(self, name, **_kw):
            raise AssertionError(f"unbatched load_tensor({name!r}) should not be called")

    monkeypatch.setattr(ovis_weights, "DirectWeightLoader", _RecordingLoader)
    monkeypatch.setattr(ovis_weights, "persistent_empty", lambda shape, **kw: torch.empty(shape, **kw))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: 0)

    def _fake_quantize_linear(tensor: torch.Tensor):
        return ("mxfp8", tensor.clone())

    def _fake_quantize_rows(mat: torch.Tensor, *, retain_scale_rows: bool = True):
        del retain_scale_rows
        rows, cols = mat.shape
        return SimpleNamespace(
            values=mat.to(torch.float8_e4m3fn),
            scale_rows=torch.full((rows, cols // 32), 5, dtype=torch.uint8),
            scale_mma=torch.full((rows, cols // 32), 6, dtype=torch.uint8),
        )

    monkeypatch.setattr(ovis_weights, "quantize_bf16_linear_as_mxfp8", _fake_quantize_linear)
    monkeypatch.setattr(ovis_weights, "quantize_mxfp8_rows_torch", _fake_quantize_rows)
    monkeypatch.setattr(ovis_weights.mxfp8, "dense_rows_storage_shapes", lambda m, k: ((m, k), (m, k // 32), (m, k // 32)))
    monkeypatch.setattr(ovis_weights.mxfp8, "dense_scale_storage", lambda t: t)
    monkeypatch.setattr(ovis_weights.mxfp8, "dense_rows_from_bases", lambda v, sr, sm: (v, sr, sm))
    monkeypatch.setattr(ovis_weights, "MXFP8LinearWeight", lambda view, k, kp, m: ("mx_slice", view, k, kp, m))

    cfg = ovis_config.OvisOCR3Config(
        text={},
        vision={"depth": dims["VISION_DEPTH"]},
        online_mxfp8=quantized,
        mxfp8_vision=quantized,
        mxfp8_head=quantized,
    )
    loaded = ovis_weights.ModelWeights.load(manifest, cfg, torch.device("cpu"), vision=True)

    assert flushes_by_label == [
        ("Load OvisOCR3 LLM weights", 1 + dims["NUM_LAYERS"]),
        ("Load OvisOCR3 vision weights", 1 + dims["VISION_DEPTH"] if quantized else 1),
    ]
    assert set(temp_flags) == set(sources)
    assert temp_flags[f"{ovis_config.TEXT_PREFIX}.embed_tokens.weight"] is False
    assert temp_flags[f"{ovis_config.TEXT_PREFIX}.norm.weight"] is False
    assert torch.equal(loaded.embedding, sources[f"{ovis_config.TEXT_PREFIX}.embed_tokens.weight"])
    assert torch.equal(loaded.norm, sources[f"{ovis_config.TEXT_PREFIX}.norm.weight"])
    if quantized:
        assert loaded.head[0] == "mxfp8" and torch.equal(loaded.head[1], loaded.embedding)
    else:
        assert loaded.head is loaded.embedding

    gdn_layer, full_layer = loaded.layers
    p0 = f"{ovis_config.TEXT_PREFIX}.layers.0"
    assert torch.equal(gdn_layer.input_norm, sources[f"{p0}.input_layernorm.weight"])
    assert torch.equal(gdn_layer.post_attention_norm, sources[f"{p0}.post_attention_layernorm.weight"])
    assert torch.equal(
        gdn_layer.in_proj_ba,
        torch.cat((sources[f"{p0}.linear_attn.in_proj_b.weight"], sources[f"{p0}.linear_attn.in_proj_a.weight"]), dim=0),
    )
    assert torch.equal(gdn_layer.conv1d_weight, sources[f"{p0}.linear_attn.conv1d.weight"].squeeze(1))
    assert torch.equal(gdn_layer.a_log, sources[f"{p0}.linear_attn.A_log"].float())
    assert torch.equal(gdn_layer.dt_bias, sources[f"{p0}.linear_attn.dt_bias"].float())
    assert torch.equal(gdn_layer.gdn_norm, sources[f"{p0}.linear_attn.norm.weight"])
    exp_qkvz = torch.cat(
        (sources[f"{p0}.linear_attn.in_proj_qkv.weight"], sources[f"{p0}.linear_attn.in_proj_z.weight"]),
        dim=0,
    )
    exp_gu0 = torch.cat((sources[f"{p0}.mlp.gate_proj.weight"], sources[f"{p0}.mlp.up_proj.weight"]), dim=0)
    if quantized:
        assert torch.equal(gdn_layer.in_proj_qkvz[1][0], exp_qkvz.to(torch.float8_e4m3fn))
        assert torch.equal(gdn_layer.out_proj[1][0], sources[f"{p0}.linear_attn.out_proj.weight"].to(torch.float8_e4m3fn))
        assert torch.equal(gdn_layer.mlp.gate_up[1][0], exp_gu0.to(torch.float8_e4m3fn))
        assert torch.equal(gdn_layer.mlp.down[1][0], sources[f"{p0}.mlp.down_proj.weight"].to(torch.float8_e4m3fn))
    else:
        assert torch.equal(gdn_layer.in_proj_qkvz, exp_qkvz)
        assert torch.equal(gdn_layer.out_proj, sources[f"{p0}.linear_attn.out_proj.weight"])
        assert torch.equal(gdn_layer.mlp.gate_up, exp_gu0)
        assert torch.equal(gdn_layer.mlp.down, sources[f"{p0}.mlp.down_proj.weight"])

    p1 = f"{ovis_config.TEXT_PREFIX}.layers.1"
    q_part, gate_part = (
        sources[f"{p1}.self_attn.q_proj.weight"]
        .view(dims["Q_HEADS"], 2, dims["HEAD_DIM"], dims["HIDDEN"])
        .unbind(1)
    )
    exp_qgkv = torch.cat(
        (
            q_part.reshape(dims["Q_DIM"], dims["HIDDEN"]),
            gate_part.reshape(dims["Q_DIM"], dims["HIDDEN"]),
            sources[f"{p1}.self_attn.k_proj.weight"],
            sources[f"{p1}.self_attn.v_proj.weight"],
        ),
        dim=0,
    )
    exp_gu1 = torch.cat((sources[f"{p1}.mlp.gate_proj.weight"], sources[f"{p1}.mlp.up_proj.weight"]), dim=0)
    assert torch.equal(full_layer.input_norm, sources[f"{p1}.input_layernorm.weight"])
    assert torch.equal(full_layer.post_attention_norm, sources[f"{p1}.post_attention_layernorm.weight"])
    assert torch.equal(full_layer.q_norm, sources[f"{p1}.self_attn.q_norm.weight"])
    assert torch.equal(full_layer.k_norm, sources[f"{p1}.self_attn.k_norm.weight"])
    if quantized:
        assert torch.equal(full_layer.qgkv_proj[1][0], exp_qgkv.to(torch.float8_e4m3fn))
        assert torch.equal(full_layer.o_proj[1][0], sources[f"{p1}.self_attn.o_proj.weight"].to(torch.float8_e4m3fn))
        assert torch.equal(full_layer.mlp.gate_up[1][0], exp_gu1.to(torch.float8_e4m3fn))
        assert torch.equal(full_layer.mlp.down[1][0], sources[f"{p1}.mlp.down_proj.weight"].to(torch.float8_e4m3fn))
    else:
        assert torch.equal(full_layer.qgkv_proj, exp_qgkv)
        assert torch.equal(full_layer.o_proj, sources[f"{p1}.self_attn.o_proj.weight"])
        assert torch.equal(full_layer.mlp.gate_up, exp_gu1)
        assert torch.equal(full_layer.mlp.down, sources[f"{p1}.mlp.down_proj.weight"])

    vp = ovis_config.VISION_PREFIX
    vw = loaded.vision
    assert vw is not None
    assert vw.patch_weight.is_contiguous()
    assert torch.equal(vw.patch_weight, sources[f"{vp}.patch_embed.proj.weight"].flatten(1).contiguous())
    assert torch.equal(vw.patch_bias, sources[f"{vp}.patch_embed.proj.bias"])
    assert torch.equal(vw.pos_embed, sources[f"{vp}.pos_embed.weight"])
    assert torch.equal(vw.merger_norm_weight, sources[f"{vp}.merger.norm.weight"])
    assert torch.equal(vw.merger_norm_bias, sources[f"{vp}.merger.norm.bias"])
    assert torch.equal(vw.merger_fc1_weight, sources[f"{vp}.merger.linear_fc1.weight"])
    assert torch.equal(vw.merger_fc1_bias, sources[f"{vp}.merger.linear_fc1.bias"])
    assert torch.equal(vw.merger_fc2_weight, sources[f"{vp}.merger.linear_fc2.weight"])
    assert torch.equal(vw.merger_fc2_bias, sources[f"{vp}.merger.linear_fc2.bias"])
    for b, blk in enumerate(vw.blocks):
        bp = f"{vp}.blocks.{b}"
        assert temp_flags[f"{bp}.norm1.weight"] is False
        assert temp_flags[f"{bp}.attn.qkv.weight"] is quantized
        assert temp_flags[f"{bp}.attn.qkv.bias"] is False
        assert temp_flags[f"{bp}.mlp.linear_fc2.weight"] is quantized
        assert torch.equal(blk.norm1_weight, sources[f"{bp}.norm1.weight"])
        assert torch.equal(blk.norm1_bias, sources[f"{bp}.norm1.bias"])
        assert torch.equal(blk.qkv_bias, sources[f"{bp}.attn.qkv.bias"])
        assert torch.equal(blk.proj_bias, sources[f"{bp}.attn.proj.bias"])
        assert torch.equal(blk.norm2_weight, sources[f"{bp}.norm2.weight"])
        assert torch.equal(blk.norm2_bias, sources[f"{bp}.norm2.bias"])
        assert torch.equal(blk.fc1_bias, sources[f"{bp}.mlp.linear_fc1.bias"])
        assert torch.equal(blk.fc2_bias, sources[f"{bp}.mlp.linear_fc2.bias"])
        if quantized:
            assert blk.qkv_weight[0] == "mxfp8" and torch.equal(blk.qkv_weight[1], sources[f"{bp}.attn.qkv.weight"])
            assert blk.proj_weight[0] == "mxfp8" and torch.equal(blk.proj_weight[1], sources[f"{bp}.attn.proj.weight"])
            assert blk.fc1_weight[0] == "mxfp8" and torch.equal(blk.fc1_weight[1], sources[f"{bp}.mlp.linear_fc1.weight"])
            assert blk.fc2_weight[0] == "mxfp8" and torch.equal(blk.fc2_weight[1], sources[f"{bp}.mlp.linear_fc2.weight"])
        else:
            assert torch.equal(blk.qkv_weight, sources[f"{bp}.attn.qkv.weight"])
            assert torch.equal(blk.proj_weight, sources[f"{bp}.attn.proj.weight"])
            assert torch.equal(blk.fc1_weight, sources[f"{bp}.mlp.linear_fc1.weight"])
            assert torch.equal(blk.fc2_weight, sources[f"{bp}.mlp.linear_fc2.weight"])
