# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit, planning, contract, and cooperative-grid tests for Nemotron-3.5-Parse."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes import aliases, recipes, resolve
from hyperflare_recipes.recipes.nemotron_parse import config as np_config
from hyperflare_recipes.recipes.nemotron_parse import contract as np_contract
from hyperflare_recipes.recipes.nemotron_parse import cute_decode_megakernel as np_mg
from hyperflare_recipes.recipes.nemotron_parse import frontend as np_frontend
from hyperflare_recipes.recipes.nemotron_parse import pool as np_pool
from hyperflare_recipes.recipes.nemotron_parse import recipe as np_recipe
from hyperflare_recipes.recipes.nemotron_parse import weights as np_weights
from hyperflare_recipes.recipes.nemotron_parse.bootstrap import PreparationConfig, resolve_precision
from ignition.parameters import SpeculationParameters
from hyperflare_recipes.parameters import OnlineMXFP8Parameters
from ignition.preparation import contract as ignition_contract
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature


def _sample_nemotron_parse_raw_config() -> dict:
    return {
        "architectures": ["RadioMBartPrefixForCausalLM"],
        "model_type": "nemotron_parse",
        "is_encoder_decoder": False,
        "num_hidden_layers": 10,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "intermediate_size": 4096,
        "vocab_size": 72512,
        "num_extra_heads": 1,
        "decoder": {
            "decoder_layers": 10,
            "d_model": 1024,
            "decoder_attention_heads": 16,
            "self_attention_kv_heads": 8,
            "decoder_ffn_dim": 4096,
            "vocab_size": 72512,
        },
        "encoder": {
            "model_type": "radio",
        },
    }


def test_nemotron_parse_recipe_registration_and_torch_free_declaration():
    registered = [r for r in recipes() if r.name == "nemotron_parse"]
    assert len(registered) == 1
    assert registered[0] is np_recipe.RECIPE
    assert "nemotron-3.5-parse" in aliases()
    assert "nemotron-parse" in aliases()

    for query in ("nemotron-3.5-parse", "nemotron-parse", "nvidia/Nemotron-3.5-Parse"):
        resolved = resolve(query)
        assert resolved.recipe is np_recipe.RECIPE
        assert resolved.recipe.served_model_name == "Nemotron-3.5-Parse"
        assert resolved.checkpoint.repository == "nvidia/Nemotron-3.5-Parse"
        assert len(resolved.checkpoint.revision) == 40
        assert resolved.checkpoint.architecture == "RadioMBartPrefixForCausalLM"

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.recipes.nemotron_parse.recipe import RECIPE; "
            "assert RECIPE.name == 'nemotron_parse'; "
            "assert not {'torch', 'transformers', 'flare_heliopause'} & set(sys.modules)",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_matches_nemotron_parse_config_positive_and_negative_cases():
    from types import MappingProxyType

    raw = _sample_nemotron_parse_raw_config()
    assert np_config.matches_nemotron_parse_config(raw)
    # Registry passes read-only MappingProxyType views; verify non-dict Mapping support.
    assert np_config.matches_nemotron_parse_config(MappingProxyType(raw))
    assert np_config.matches_nemotron_parse_config(
        MappingProxyType({**raw, "decoder": MappingProxyType(raw["decoder"])})
    )

    # Fine-tuned checkpoint using NemotronParseForConditionalGeneration with identical geometry.
    alt_arch = {**raw, "architectures": ["NemotronParseForConditionalGeneration"]}
    assert np_config.matches_nemotron_parse_config(alt_arch)

    # Decoder-nested fields without duplicated top-level keys.
    nested_only = {
        "architectures": ["RadioMBartPrefixForCausalLM"],
        "is_encoder_decoder": False,
        "decoder": {
            "decoder_layers": 10,
            "d_model": 1024,
            "decoder_attention_heads": 16,
            "decoder_kv_heads": 8,
            "decoder_ffn_dim": 4096,
            "vocab_size": 72512,
        },
    }
    assert np_config.matches_nemotron_parse_config(nested_only)

    # Negative cases.
    assert not np_config.matches_nemotron_parse_config("not-a-dict")  # type: ignore[arg-type]
    assert not np_config.matches_nemotron_parse_config({**raw, "is_encoder_decoder": True})
    assert not np_config.matches_nemotron_parse_config(
        {**raw, "architectures": ["LlamaForCausalLM"], "model_type": "llama"}
    )
    for key, bad_val in (
        ("num_hidden_layers", 12),
        ("hidden_size", 2048),
        ("num_attention_heads", 32),
        ("num_key_value_heads", 4),
        ("intermediate_size", 8192),
        ("vocab_size", 32000),
    ):
        assert not np_config.matches_nemotron_parse_config({**raw, key: bad_val})


def test_nemotron_parse_config_load_precision_and_preparation_validation(tmp_path):
    raw = _sample_nemotron_parse_raw_config()
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")

    cfg_bf16 = np_config.NemotronParseConfig.load(tmp_path, kv_dtype="bfloat16")
    assert cfg_bf16.num_layers == 10
    assert cfg_bf16.hidden == 1024
    assert cfg_bf16.intermediate == 4096
    assert cfg_bf16.vocabulary == 72512
    assert cfg_bf16.has_mtp is True
    assert cfg_bf16.num_extra_heads == 1
    assert cfg_bf16.kv_torch_dtype == torch.bfloat16
    assert cfg_bf16.kv_element_bytes == 2

    cfg_fp8 = np_config.NemotronParseConfig.load(tmp_path, mtp=False, kv_dtype="float8_e4m3fn")
    assert cfg_fp8.has_mtp is False
    assert cfg_fp8.num_extra_heads == 0
    assert cfg_fp8.kv_torch_dtype == torch.float8_e4m3fn
    assert cfg_fp8.kv_element_bytes == 1

    with pytest.raises(ValueError, match="unsupported kv_dtype"):
        np_config.NemotronParseConfig.load(tmp_path, kv_dtype="int4")

    (tmp_path / "config.json").write_text(json.dumps({**raw, "hidden_size": 512}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a supported Nemotron-3.5-Parse checkpoint"):
        np_config.NemotronParseConfig.load(tmp_path)

    # resolve_precision covers disabled mode, default scope, all supported scopes, and invalid scope.
    base_params = np_recipe.RECIPE.parameters
    assert resolve_precision(base_params) == (False, False, False, False, "bfloat16")
    for scope in base_params.online_mxfp8.supported_scopes:
        enabled = replace(base_params, online_mxfp8=replace(base_params.online_mxfp8, enabled=True, scope=scope))
        llm_mxfp8, _vit_mxfp8, _head_mxfp8, _fp8_attn, kv_dtype = resolve_precision(enabled)
        assert llm_mxfp8 is True
        assert kv_dtype in np_config.SUPPORTED_KV_DTYPES

    bad_scope = replace(
        base_params,
        online_mxfp8=OnlineMXFP8Parameters(
            enabled=True,
            scope="unsupported-scope",
            supported_scopes=("all", "unsupported-scope"),
            default_scope="all",
        ),
    )
    with pytest.raises(ValueError, match="unsupported nemotron_parse online_mxfp8 scope"):
        resolve_precision(bad_scope)

    # PreparationConfig validation.
    default_prep = PreparationConfig(parameters=base_params)
    assert default_prep.mtp is True
    assert default_prep.completion_token_capacity == 2
    assert default_prep.vision is True

    with pytest.raises(ValueError, match="128-aligned"):
        PreparationConfig(parameters=base_params, context=100)
    with pytest.raises(ValueError, match="at most 1 draft token"):
        PreparationConfig(
            parameters=replace(base_params, speculation=SpeculationParameters(draft_tokens=2, max_draft_tokens=2)),
        )
    with pytest.raises(ValueError, match="128-aligned"):
        PreparationConfig(parameters=replace(base_params, prefill_chunk=100))
    with pytest.raises(ValueError, match="MTP-only"):
        PreparationConfig(
            parameters=replace(base_params, speculation=SpeculationParameters(draft_tokens=0, max_draft_tokens=1, mtp_only=True)),
        )


def test_nemotron_parse_pool_contract_and_manifest_verification(tmp_path):
    raw = _sample_nemotron_parse_raw_config()
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    cfg_bf16 = np_config.NemotronParseConfig.load(tmp_path, kv_dtype="bfloat16")
    cfg_fp8 = np_config.NemotronParseConfig.load(tmp_path, kv_dtype="float8_e4m3fn")

    layout_bf16 = np_pool.continuation_layout(cfg_bf16)
    pbytes_bf16 = np_pool.page_bytes(cfg_bf16)
    assert pbytes_bf16 == np_recipe.KV_PAGE_BYTES_BF16
    assert layout_bf16.row_bytes == np_recipe.STATE_ROW_BYTES
    assert np_pool.page_bytes(cfg_fp8) == np_recipe.KV_PAGE_BYTES_BF16 // 2

    # Checkpoint manifest verifier checks all 510 tensors and rejects missing/mismatched/unexpected keys.
    expected_shapes = np_weights.expected_checkpoint_shapes(vision=True, mtp=True)
    assert len(expected_shapes) == 510
    full_manifest = SimpleNamespace(tensors={k: SimpleNamespace(shape=v) for k, v in expected_shapes.items()})
    report = np_weights.verify_checkpoint_manifest(full_manifest, vision=True, mtp=True)
    assert report == {"checked": 510, "total_in_manifest": 510}

    missing_key = next(iter(expected_shapes))
    bad_manifest = SimpleNamespace(
        tensors={k: SimpleNamespace(shape=v) for k, v in expected_shapes.items() if k != missing_key}
    )
    with pytest.raises(ValueError, match="missing"):
        np_weights.verify_checkpoint_manifest(bad_manifest, vision=True, mtp=True)

    # Text-only contract builds cleanly and uses FP8_PAGE_512 encoding for FP8 KV pages.
    pool_fp8 = np_pool.ContinuationPool.for_model(cfg_fp8, slots=2, pages=3, device=torch.device("meta"))
    assert np_contract.checkpoint_encoding("cache.layer0.key", torch.uint8, (np_config.PAGE_TOKENS * 512,)) == (
        ignition_contract.CodecEncoding.FP8_PAGE_512
    )
    assert np_contract.checkpoint_encoding("cache.layer0.key", torch.uint8, (np_config.PAGE_TOKENS * 1024,)) == (
        ignition_contract.CodecEncoding.BYTES
    )

    buffers = {
        "state_pool": pool_fp8.backing,
        "request_pending_token": torch.empty((2,), dtype=torch.int64, device="meta"),
        "page_tables": torch.empty((2, 4), dtype=torch.int32, device="meta"),
        **pool_fp8.pages,
    }
    sigs = {
        "decode1": GraphSignature("decode", 1, 1, ("token_ids",), speculation_enabled=False),
    }
    mc = np_contract.prepare(sigs, buffers, pool_fp8, image_slots=0, mtp=False)
    assert mc["vision"]["feature_slots"] == 0
    assert mc["frontend"]["position_dimensions"] == 0
    assert mc["frontend"]["image_tokens"] is None

    # Vision graph without image slots fails closed.
    vision_sigs = {
        **sigs,
        "vision1024": GraphSignature("vision", 1, 1024, ("vision_pixel_values",), speculation_enabled=None),
    }
    with pytest.raises(ValueError, match="vision graphs require"):
        np_contract.prepare(vision_sigs, buffers, pool_fp8, image_slots=0, mtp=False)

    # Vision frontend contract matches Helios enum availability (succeeds if present, fails closed if absent).
    if hasattr(p, "NEMOTRON_PARSE_IMAGE_PREPARATION") and hasattr(p, "NEMOTRON_PARSE_IMAGE_LAYOUT"):
        fc = np_frontend.frontend_contract(vision=True)
        assert fc["image_preparation"] == p.NEMOTRON_PARSE_IMAGE_PREPARATION
        assert fc["image_layout"] == p.NEMOTRON_PARSE_IMAGE_LAYOUT
    else:
        with pytest.raises(RuntimeError, match="NEMOTRON_PARSE_IMAGE_PREPARATION"):
            np_frontend.frontend_contract(vision=True)


def test_nemotron_parse_megakernel_cooperative_sm_contract(monkeypatch):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

    assert np_mg.MEGAKERNEL_MIN_COMPUTE_SMS == 1
    assert np_mg.COOPERATIVE_GRID_POLICY == "clamp_largest_axis"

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
        monkeypatch.setattr(np_mg, "get_active_sm_count", lambda _dev, s=active_sms: s)
        monkeypatch.setattr(np_mg, "_compiled_blocks_per_sm", lambda _c, block_threads=128, b=bps: b)
        assert np_mg.optimal_num_ctas(torch.device("cpu"), compiled=object()) == expected_ctas

    # Cooperative capture registration records clamp_largest_axis + min_compute_sms=1 when policy tracking is active.
    track_policies = getattr(_static_triton, "track_capture_cooperative_policies", None)
    if track_policies is None:
        policy_local = threading.local()

        def _fallback_record_policy(function: int, policy: str) -> None:
            stack = getattr(policy_local, "stack", None)
            if stack:
                stack[-1][int(function)] = policy

        @contextmanager
        def _fallback_track_policies():
            entry: dict[int, str] = {}
            policy_local.stack = [entry]
            try:
                yield entry
            finally:
                policy_local.stack.pop()

        monkeypatch.setattr(_static_triton, "_CAPTURE_COOPERATIVE_POLICIES_LOCAL", policy_local, raising=False)
        monkeypatch.setattr(_static_triton, "record_cooperative_grid_policy", _fallback_record_policy, raising=False)
        track_policies = _fallback_track_policies

    fn_handle = 0x51A0
    monkeypatch.setattr(np_mg, "_compiled_cu_function_handle", lambda _c: fn_handle)
    monkeypatch.setattr(np_mg, "_compiled_blocks_per_sm", lambda _c, block_threads=128: 2)

    with track_capture_min_compute_sms() as sm_tr, track_policies() as pol_tr:
        np_mg._record_megakernel_cooperative_capture(object(), 376)
    assert sm_tr["min_compute_sms"] == 1
    assert pol_tr == {fn_handle: "clamp_largest_axis"}

    # Without an active cooperative policy tracker, falls back to conservative grid-derived SM floor.
    with track_capture_min_compute_sms() as sm_tr:
        np_mg._record_megakernel_cooperative_capture(object(), 96)
    assert sm_tr["min_compute_sms"] == 48

    # Invalid negative num_ctas fails closed before launch.
    dummy = torch.zeros(1, dtype=torch.int64)
    with pytest.raises(ValueError, match="num_ctas must be nonnegative"):
        np_mg._op_decode_megakernel_10l(
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy,
            *([dummy] * 20),
            1, 1, False, False, -1,
        )


def test_nemotron_parse_fp8_vit_guard_and_template_parts(monkeypatch):
    from contextlib import nullcontext
    import sys
    import types
    from hyperflare_recipes.recipes.nemotron_parse import cute_kernels as np_ck

    # Calibrated static scales preserve >11x Q/K headroom and >10x V headroom over C-RADIOv4 amax.
    assert np_ck.RADIO_FP8_QK_SCALE == 2.0
    assert np_ck.RADIO_FP8_V_SCALE == 4.0

    # Unsupported capabilities (outside SM120 and SM121) fail closed before importing flashinfer.
    for bad_cap in ((9, 0), (10, 3), (12, 2)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d, c=bad_cap: c)
        with pytest.raises(RuntimeError, match="requires SM120 or SM121"):
            np_ck._get_radio_sm120_fp8_attn(torch.device("cpu"))

    # Both SM120 and SM121 fail closed on missing symbol or missing valid_head_dim, and cache distinctly.
    monkeypatch.setattr(np_ck, "_CACHE", {})
    for good_cap in ((12, 0), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d, c=good_cap: c)

        empty_mod = types.ModuleType("flashinfer.cute_dsl.attention.fmha.sm120")
        monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.attention.fmha.sm120", empty_mod)
        with pytest.raises(RuntimeError, match="compile_sm120_fmha_fp8_ragged_kernel"):
            np_ck._get_radio_sm120_fp8_attn(torch.device("cpu"))

        old_sig_mod = types.ModuleType("flashinfer.cute_dsl.attention.fmha.sm120")
        old_sig_mod.compile_sm120_fmha_fp8_ragged_kernel = lambda in_dtype, out_dtype: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.attention.fmha.sm120", old_sig_mod)
        with pytest.raises(RuntimeError, match="valid_head_dim"):
            np_ck._get_radio_sm120_fp8_attn(torch.device("cpu"))

    compiled_calls = []

    def _fake_compile(*, in_dtype, out_dtype, num_qo_heads, num_kv_heads, head_dim, is_causal,
                      kv_tile, q_tile, device, with_lse=False, balanced_scheduler=False,
                      enable_skip_softmax=False, valid_head_dim=None):
        token = ("compiled", torch.cuda.get_device_capability(device), num_qo_heads, head_dim)
        compiled_calls.append(token)
        return token

    good_mod = types.ModuleType("flashinfer.cute_dsl.attention.fmha.sm120")
    good_mod.compile_sm120_fmha_fp8_ragged_kernel = _fake_compile  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.attention.fmha.sm120", good_mod)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(np_ck, "_CACHE", {})

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
    sm120_fn = np_ck._get_radio_sm120_fp8_attn(torch.device("cpu"))
    assert np_ck._get_radio_sm120_fp8_attn(torch.device("cpu")) is sm120_fn

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 1))
    sm121_fn = np_ck._get_radio_sm120_fp8_attn(torch.device("cpu"))
    assert np_ck._get_radio_sm120_fp8_attn(torch.device("cpu")) is sm121_fn
    assert sm120_fn != sm121_fn
    assert compiled_calls == [("compiled", (12, 0), 16, 128), ("compiled", (12, 1), 16, 128)]

    # Chat template places image segments before text for both 'image' and 'image_url' parts.
    template_path = np_frontend._CHAT_TEMPLATE_PATH
    template_text = template_path.read_text(encoding="utf-8")
    assert "part['type'] in ['image', 'image_url']" in template_text
    assert "part['image_index'] is defined" in template_text

    # pos_meta validation rejects non-int64, wrong numel, and non-contiguous tensors.
    dummy = torch.zeros(1)
    with pytest.raises(TypeError, match="torch.int64"):
        np_ck.cute_radio_pos_and_cls(dummy, dummy, dummy, torch.zeros(4, dtype=torch.int32), dummy, dummy)
    with pytest.raises(ValueError, match="exactly 4"):
        np_ck.cute_radio_pos_and_cls(dummy, dummy, dummy, torch.zeros(2, dtype=torch.int64), dummy, dummy)
    with pytest.raises(ValueError, match="contiguous"):
        np_ck.cute_radio_pos_and_cls(dummy, dummy, dummy, torch.zeros((2, 4), dtype=torch.int64)[:, ::2], dummy, dummy)

    # Config matcher handles nested self_attention_kv_heads and explicit JSON null fields cleanly.
    nested_kv = _sample_nemotron_parse_raw_config()
    nested_kv["num_key_value_heads"] = None
    nested_kv["self_attention_kv_heads"] = None
    nested_kv["decoder"].pop("decoder_kv_heads", None)
    nested_kv["decoder"]["self_attention_kv_heads"] = 8
    assert np_config.matches_nemotron_parse_config(nested_kv)

    null_fields = _sample_nemotron_parse_raw_config()
    null_fields["hidden_size"] = None
    null_fields["decoder"]["d_model"] = None
    assert not np_config.matches_nemotron_parse_config(null_fields)
