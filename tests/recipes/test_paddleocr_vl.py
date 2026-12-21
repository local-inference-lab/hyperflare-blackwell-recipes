# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for the PaddleOCR-VL recipe and shared component extensions."""

from __future__ import annotations

from dataclasses import replace
import inspect
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import paged_batch, paged_tma
from hyperflare_recipes.recipes import aliases, recipes, resolve
from hyperflare_recipes.recipes.paddleocr_vl import (
    bootstrap,
    config,
    contract,
    cute_kernels,
    draft_config,
    frontend,
    pool as paddle_pool,
    recipe,
    vision as paddle_vision,
)
from hyperflare_recipes.recipes.paddleocr_vl import cute_decode_megakernel as megakernel
from ignition.declaration import Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature


def _valid_raw_config() -> dict:
    return {
        "model_type": "paddleocr_vl",
        "architectures": ["PaddleOCRVLForConditionalGeneration"],
        "hidden_size": config.HIDDEN,
        "num_hidden_layers": config.NUM_LAYERS,
        "num_attention_heads": config.Q_HEADS,
        "num_key_value_heads": config.KV_HEADS,
        "head_dim": config.HEAD_DIM,
        "intermediate_size": config.INTER,
        "vocab_size": config.VOCABULARY,
        "tie_word_embeddings": False,
        "use_bias": False,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "vision_config": {
            "hidden_size": config.VISION_HIDDEN,
            "num_hidden_layers": config.VISION_LAYERS,
            "num_attention_heads": config.VISION_HEADS,
            "intermediate_size": config.VISION_INTER,
            "patch_size": config.VISION_PATCH_SIZE,
            "layer_norm_eps": 1e-6,
        },
    }


def test_recipe_registration_and_torch_free_declaration():
    assert "paddleocr-vl" in aliases()
    resolved = resolve("paddleocr-vl")
    assert resolved.recipe is recipe.RECIPE
    assert resolved.recipe.name == "paddleocr_vl"
    assert resolved.recipe.served_model_name == "PaddleOCR-VL-1.8"
    assert resolved.checkpoint.repository == "PaddlePaddle/PaddleOCR-VL-1.8"
    assert len(resolved.checkpoint.revision) == 40
    assert resolved.checkpoint.architecture == "PaddleOCRVLForConditionalGeneration"
    assert resolved.checkpoint.draft_bytes == 0
    assert resolved.recipe.speculation is None
    if "matches_config" in Recipe.__dataclass_fields__:
        assert resolved.recipe.matches_config is config.matches_paddleocr_vl_config

    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.recipes.paddleocr_vl.recipe import RECIPE; "
            "assert RECIPE.name == 'paddleocr_vl'; "
            "assert not {'torch', 'transformers', 'flare_heliopause'} & set(sys.modules)",
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_matches_paddleocr_vl_config_positive_and_negative():
    base = _valid_raw_config()
    assert config.matches_paddleocr_vl_config(base) is True

    # Fine-tune metadata differences outside architecture geometry still match.
    finetune = {**base, "transformers_version": "4.56.0", "custom_tag": "ocr-ft"}
    assert config.matches_paddleocr_vl_config(finetune) is True

    negatives = [
        {**base, "model_type": "qwen2_5_vl"},
        {**base, "hidden_size": 2048},
        {**base, "num_hidden_layers": 24},
        {**base, "num_attention_heads": 8},
        {**base, "num_key_value_heads": 4},
        {**base, "head_dim": 64},
        {**base, "intermediate_size": 4096},
        {**base, "vocab_size": 100000},
        {**base, "vision_config": None},
        {**base, "vision_config": {**base["vision_config"], "hidden_size": 1024}},
        {**base, "vision_config": {**base["vision_config"], "num_hidden_layers": 24}},
        {**base, "vision_config": {**base["vision_config"], "num_attention_heads": 12}},
        {**base, "vision_config": {**base["vision_config"], "intermediate_size": 4096}},
        {**base, "vision_config": {**base["vision_config"], "patch_size": 16}},
    ]
    for bad in negatives:
        assert config.matches_paddleocr_vl_config(bad) is False


def test_config_load_draft_config_and_precision_scopes(tmp_path):
    snap = tmp_path / "model"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps(_valid_raw_config()), encoding="utf-8")

    cfg = config.PaddleOCRVLConfig.load(snap)
    assert (cfg.layers, cfg.hidden, cfg.intermediate, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim) == (
        18, 1024, 3072, 16, 2, 128
    )
    assert cfg.vocabulary == 103424
    assert cfg.kv_torch_dtype == torch.bfloat16 and cfg.kv_element_bytes == 2

    cfg_fp8 = config.PaddleOCRVLConfig.load(snap, online_mxfp8=True, kv_dtype="float8_e4m3fn")
    assert cfg_fp8.kv_torch_dtype == torch.float8_e4m3fn and cfg_fp8.kv_element_bytes == 1
    assert cfg_fp8.mxfp8_vision is True

    dcfg = draft_config.from_dict(draft_config.default_config_dict(), cfg)
    assert dcfg.target_layers == (3, 8, 13, 16)
    assert dcfg.block_size == 8

    for bad_patch, match in (
        ({"tie_word_embeddings": True}, "untied lm_head"),
        ({"use_bias": True}, "use_bias=false"),
    ):
        bad_dir = tmp_path / f"bad_{next(iter(bad_patch))}"
        bad_dir.mkdir()
        (bad_dir / "config.json").write_text(json.dumps({**_valid_raw_config(), **bad_patch}), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            config.PaddleOCRVLConfig.load(bad_dir)

    with pytest.raises(ValueError, match="kv_dtype"):
        config.PaddleOCRVLConfig.load(snap, kv_dtype="fp4")

    base_params = recipe.RECIPE.parameters
    assert bootstrap.resolve_precision(base_params) == (False, False, False, False, "bfloat16")
    for scope, expected in (
        ("bf16kv-bf16vit", (True, False, False, False, "bfloat16")),
        ("llm-only", (True, False, False, False, "bfloat16")),
        ("vit-only", (False, True, False, False, "bfloat16")),
        ("bf16kv", (True, True, False, False, "bfloat16")),
        ("bf16kv-fp8vit", (True, True, False, True, "bfloat16")),
        ("all", (True, True, False, False, "float8_e4m3fn")),
        ("all-head", (True, True, True, False, "float8_e4m3fn")),
        ("all-head-fp8vit", (True, True, True, True, "float8_e4m3fn")),
        ("all-head-bf16kv", (True, True, True, False, "bfloat16")),
        ("all-head-bf16kv-fp8vit", (True, True, True, True, "bfloat16")),
    ):
        p = replace(base_params, online_mxfp8=replace(base_params.online_mxfp8, enabled=True, scope=scope))
        assert bootstrap.resolve_precision(p) == expected


def test_resolve_local_draft_snapshot_and_no_env_var_switch(tmp_path, monkeypatch):
    snap = tmp_path / "model"
    snap.mkdir()

    # Missing draft checkpoint fails closed even if legacy env var is set (Principle 10).
    env_draft = tmp_path / "env_draft"
    env_draft.mkdir()
    (env_draft / "config.json").write_text("{}", encoding="utf-8")
    (env_draft / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setenv("PADDLEOCR_VL_DFLASH2_DIR", str(env_draft))
    with pytest.raises(FileNotFoundError, match="--draft-checkpoint"):
        recipe.resolve_local_draft_snapshot(snap, None)

    # Explicit --draft-checkpoint resolves.
    assert recipe.draft_snapshot_path(snap, str(env_draft)) == env_draft
    assert recipe.resolve_local_draft_snapshot(snap, str(env_draft)) == env_draft.resolve()

    # Embedded <model>/dflash2 resolves when present.
    embedded = snap / draft_config.DRAFT_SUBDIR
    assert recipe.draft_snapshot_path(snap, None) == embedded
    embedded.mkdir()
    (embedded / "config.json").write_text("{}", encoding="utf-8")
    (embedded / "model.safetensors").write_bytes(b"weights")
    assert recipe.validate_local_draft_snapshot(embedded) == embedded.resolve()
    assert recipe.resolve_local_draft_snapshot(snap, None) == embedded.resolve()


def test_no_draft_option_clears_speculation_and_rejects_draft_checkpoint():
    base_params = recipe.RECIPE.parameters
    assert base_params.speculation is None
    base_ctx = ParameterContext(recipe=recipe.RECIPE, checkpoint=recipe.RECIPE.checkpoints[0], root=base_params)
    with pytest.raises(UsageError, match="--draft-checkpoint requires enabled DFlash2 speculation"):
        recipe.PaddleOCRVLOptions(draft_checkpoint="/tmp/draft").validate(base_ctx)

    spec_params = replace(
        base_params,
        speculation=SpeculationParameters(draft_tokens=7, method="dflash2", supported_methods=("dflash2",)),
    )
    spec_ctx = ParameterContext(recipe=recipe.RECIPE, checkpoint=recipe.RECIPE.checkpoints[0], root=spec_params)
    cleared = recipe.PaddleOCRVLOptions(no_draft=True).adjust_resolved(spec_params, spec_ctx)
    assert cleared.speculation is None

    conflict = recipe.PaddleOCRVLOptions(no_draft=True, draft_checkpoint="/tmp/draft")
    with pytest.raises(UsageError, match="--no-draft cannot be combined with --draft-checkpoint"):
        conflict.validate(spec_ctx)


def test_frontend_contract_and_chat_template_assets(tmp_path):
    vc = frontend.frontend_contract(vision=True)
    assert vc["position_dimensions"] == 3
    assert vc["image_tokens"]["feature_token"] == config.IMAGE_TOKEN_ID
    tc = frontend.frontend_contract(vision=False)
    assert tc["position_dimensions"] == 0
    assert "image_tokens" not in tc

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    (snap / "chat_template.jinja").write_text(
        '{{- "<|begin_of_sentence|>" -}}'
        '{{ "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>" }}'
        '{{ "\\n" -}}{{ eos_token -}}',
        encoding="utf-8",
    )
    assets = frontend.runtime_assets(snap)
    assert "<|IMAGE_START|>" not in assets["chat_template"]["text"]
    assert "<|IMAGE_PLACEHOLDER|>" in assets["chat_template"]["text"]
    assert "{%- mark -%}" in assets["chat_template"]["text"]

    (snap / "chat_template.jinja").write_text("plain template without image wrapper", encoding="utf-8")
    with pytest.raises(ValueError, match="IMAGE_START"):
        frontend.runtime_assets(snap)

    # Missing marker anchors fail closed instead of silently skipping {%- mark -%}.
    (snap / "chat_template.jinja").write_text(
        '{{ "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>" }}{{ eos_token -}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="marker anchor"):
        frontend.runtime_assets(snap)

    (snap / "chat_template.jinja").write_text(
        '{{ "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>" }}{{ "\\n" -}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="marker anchor"):
        frontend.runtime_assets(snap)


def test_paged_batch_packed_prefill_allows_validate_prefill(monkeypatch):
    assert "allow_packed_vision" not in inspect.signature(paged_batch.PreparedBatch.__init__).parameters
    assert "allow_packed_vision" not in inspect.signature(paged_batch.prepare_batch).parameters

    monkeypatch.setattr(
        paged_batch,
        "PreparedTokenState",
        lambda *a, **kw: SimpleNamespace(prepare=lambda: None, functional=lambda **_: None),
    )

    rows, tokens, cap = 4, 32, 8
    metadata = SimpleNamespace(
        starts=torch.zeros(rows, dtype=torch.int64),
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        sample_indices=torch.arange(rows, dtype=torch.int64),
        max_query_tokens=8,
        steering_scale=None,
        lengths=torch.zeros(rows, dtype=torch.int32),
        query_start_loc=torch.zeros(rows + 1, dtype=torch.int32),
        positions=torch.zeros(tokens, dtype=torch.int64),
        requests=torch.zeros(tokens, dtype=torch.int64),
        state_rows=torch.zeros(rows, dtype=torch.int64),
        page_table=torch.zeros((rows, 4), dtype=torch.int32),
        token_page_table=torch.zeros((tokens, 4), dtype=torch.int32),
        live_counts=torch.zeros(2, dtype=torch.int32),
    )
    requests = SimpleNamespace(
        capacity=cap,
        vocab_size=1024,
        generation=torch.ones(cap, dtype=torch.int64),
        consumed_tokens=torch.zeros(cap, dtype=torch.int64),
        pending_token=torch.full((cap,), -1, dtype=torch.int64),
        status=torch.ones(cap, dtype=torch.int32),
    )
    inputs = SimpleNamespace(
        row_slot_ids=torch.arange(rows, dtype=torch.int32),
        row_generations=torch.ones(rows, dtype=torch.int64),
        live_rows=torch.tensor([rows], dtype=torch.int32),
        query_lengths=torch.full((rows,), 4, dtype=torch.int32),
        page_tables=torch.zeros((cap, 4), dtype=torch.int32),
        request_state_rows=torch.ones((cap, 1), dtype=torch.int64),
        token_ids=torch.zeros(tokens, dtype=torch.int64),
    )
    pool = SimpleNamespace(
        layout=SimpleNamespace(rotary_region=None),
        memory_capacity=torch.tensor([16, 16], dtype=torch.int64),
    )

    def validator(toks, lens):
        return torch.ones(rows, dtype=torch.bool)

    batch = paged_batch.PreparedBatch(
        inputs,
        requests,
        metadata,
        mode="prefill",
        shard=SimpleNamespace(rank=0, world_size=1),
        pool=pool,
        validate_prefill=validator,
    )
    assert batch.validate_prefill is validator
    batch.validate()

    # Scalar or single-element masks must fail closed for multi-row packed prefill.
    for bad_mask in (torch.tensor(True), torch.tensor([True])):
        bad_batch = paged_batch.PreparedBatch(
            inputs,
            requests,
            metadata,
            mode="prefill",
            shard=SimpleNamespace(rank=0, world_size=1),
            pool=pool,
            validate_prefill=lambda _t, _l, m=bad_mask: m,
        )
        with pytest.raises(ValueError, match=r"validate_prefill must return shape \(4,\)"):
            bad_batch.validate()

    bad_metadata = SimpleNamespace(**{**metadata.__dict__, "sample_indices": torch.arange(rows - 1, dtype=torch.int64)})
    with pytest.raises(ValueError, match="one sample index per request row"):
        paged_batch.PreparedBatch(
            inputs,
            requests,
            bad_metadata,
            mode="prefill",
            shard=SimpleNamespace(rank=0, world_size=1),
            pool=pool,
            validate_prefill=validator,
        )


def test_paged_tma_supports_dim_128_256_and_packed_pages(monkeypatch):
    assert paged_tma.CONTRACT.semantic_version == 4
    assert paged_tma.Query(128, 16, 2, 128, 128, False, True).balanced is True
    assert paged_tma.Query(128, 16, 2, 128, 128, False, True, False).balanced is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    for dim in (128, 256):
        # Single-row TMA accepts both BF16 and FP8 queries.
        for q_dtype in (torch.bfloat16, torch.float8_e4m3fn):
            q = torch.empty((128, 16, dim), dtype=q_dtype)
            k = torch.empty((4, 128, 2, dim), dtype=torch.float8_e4m3fn)
            v = torch.empty((4, 128, 2, dim), dtype=torch.float8_e4m3fn)
            pages = torch.zeros((1, 4), dtype=torch.int32)
            cu = torch.zeros((2,), dtype=torch.int32)
            out = torch.empty((128, 16, dim), dtype=torch.bfloat16)
            assert paged_tma.supports(q, k, v, pages, cu, out) is True

        # Multi-row packed TMA admits explicit FP8-query callers and rejects BF16-query callers.
        for q_dtype, expected in ((torch.float8_e4m3fn, True), (torch.bfloat16, False)):
            q = torch.empty((128, 16, dim), dtype=q_dtype)
            k = torch.empty((4, 128, 2, dim), dtype=torch.float8_e4m3fn)
            v = torch.empty((4, 128, 2, dim), dtype=torch.float8_e4m3fn)
            pages = torch.zeros((4, 4), dtype=torch.int32)
            cu = torch.zeros((5,), dtype=torch.int32)
            out = torch.empty((128, 16, dim), dtype=torch.bfloat16)
            assert paged_tma.supports(q, k, v, pages, cu, out) is expected

    # Unsupported head_dim, empty pages, short rows, and non-SM120/121 fail closed.
    for dim, rows, page_rows, cap in (
        (64, 128, 1, (12, 0)),
        (192, 128, 1, (12, 0)),
        (128, 64, 1, (12, 0)),
        (128, 128, 0, (12, 0)),
        (128, 128, 1, (9, 0)),
    ):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        q = torch.empty((rows, 16, dim), dtype=torch.float8_e4m3fn)
        k = torch.empty((4, 128, 2, dim), dtype=torch.float8_e4m3fn)
        v = torch.empty((4, 128, 2, dim), dtype=torch.float8_e4m3fn)
        pages = torch.zeros((page_rows, 4), dtype=torch.int32)
        cu = torch.zeros((page_rows + 1,), dtype=torch.int32)
        out = torch.empty((rows, 16, dim), dtype=torch.bfloat16)
        assert paged_tma.supports(q, k, v, pages, cu, out) is False


def test_megakernel_cooperative_sm_contract_and_grid_sizing(monkeypatch):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches.static_triton import track_capture_cooperative_policies

    assert megakernel.MEGAKERNEL_MAX_BATCH == 4
    assert megakernel.MEGAKERNEL_SERVE_MAX_BATCH == 4
    assert megakernel.MEGAKERNEL_BARRIER_BYTES == 256

    # 1. Verify disposable scratch layout excludes persistent barrier and aligns cleanly across B=1..4.
    for b in range(1, megakernel.MEGAKERNEL_MAX_BATCH + 1):
        for ctas in (1, 2, 32, 80, 376):
            layout = megakernel.megakernel_scratch_layout(b, ctas)
            assert "barrier" not in layout
            assert layout["splits"] >= 1
            assert layout["total_bytes"] % 256 == 0
            assert layout["split_ml"] > layout["split_o"] > layout["down_fp32"] > layout["o_fp32"] > layout["res_tmp"] == 0

    # 2. Verify resolve_launch_grid_x and optimal_num_ctas scale with active SM count and occupancy.
    fake_compiled = SimpleNamespace()
    monkeypatch.setattr(megakernel, "_compiled_cufunction_handle", lambda _c: 0x4242)
    for active_sms, bps, expected in (
        (1, 1, 1),
        (1, 2, 2),
        (16, 2, 32),
        (40, 2, 80),
        (48, 1, 48),
        (188, 2, 376),
        (188, 4, 376),
    ):
        monkeypatch.setattr(megakernel, "get_active_sm_count", lambda _d, s=active_sms: s)
        monkeypatch.setattr(megakernel, "_compiled_blocks_per_sm", lambda _c, **_kw: bps)
        assert megakernel.resolve_launch_grid_x(fake_compiled, torch.device("cpu"), 1) == expected
        assert megakernel.optimal_num_ctas(torch.device("cpu"), 1) == active_sms * 2

    # Active SM count below floor or invalid occupancy fails closed.
    monkeypatch.setattr(megakernel, "get_active_sm_count", lambda _d: 0)
    with pytest.raises(ValueError, match="at least 1 active SM"):
        megakernel.resolve_launch_grid_x(fake_compiled, torch.device("cpu"), 1)
    monkeypatch.setattr(megakernel, "get_active_sm_count", lambda _d: 40)
    monkeypatch.setattr(megakernel, "_compiled_blocks_per_sm", lambda _c, **_kw: 0)
    with pytest.raises(RuntimeError, match="invalid occupancy"):
        megakernel.resolve_launch_grid_x(fake_compiled, torch.device("cpu"), 1)

    # 3. Verify cooperative policy + min_compute_sms=1 capture recording via ignition's tracker API.
    with track_capture_min_compute_sms() as sm_tr, track_capture_cooperative_policies() as pol_tr:
        megakernel._record_megakernel_cooperative_capture(fake_compiled, 376)
    assert sm_tr["min_compute_sms"] == 1
    assert pol_tr == {0x4242: "clamp_largest_axis"}

    # Only min_compute_sms tracker active -> still records floor 1.
    with track_capture_min_compute_sms() as sm_tr:
        megakernel._record_megakernel_cooperative_capture(fake_compiled, 80)
    assert sm_tr["min_compute_sms"] == 1

    # Missing function handle is a no-op outside capture and fails closed inside capture.
    monkeypatch.setattr(megakernel, "_compiled_cufunction_handle", lambda _c: 0)
    megakernel._record_megakernel_cooperative_capture(fake_compiled, 80)
    with track_capture_min_compute_sms(), track_capture_cooperative_policies():
        with pytest.raises(ValueError, match="positive integer"):
            megakernel._record_megakernel_cooperative_capture(fake_compiled, 80)


def test_fp8_vision_attn_fails_closed_on_sm121_and_missing_valid_head_dim(monkeypatch):
    # Non-SM120 (including SM121 / GB10) must fail closed rather than silently falling back.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    with pytest.raises(ValueError, match="SM120"):
        cute_kernels.validate_fp8_vision_attn_support(torch.device("cpu"))

    # SM120 with FlashInfer missing valid_head_dim must fail closed.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    from flashinfer.cute_dsl.attention.fmha import sm120 as sm120_fmha

    def _old_compile(*, in_dtype, out_dtype, num_qo_heads, num_kv_heads, head_dim):
        return None

    monkeypatch.setattr(sm120_fmha, "compile_sm120_fmha_fp8_ragged_kernel", _old_compile)
    with pytest.raises(RuntimeError, match="valid_head_dim"):
        cute_kernels.validate_fp8_vision_attn_support(torch.device("cpu"))

    def _new_compile(*, in_dtype, out_dtype, num_qo_heads, num_kv_heads, head_dim, valid_head_dim=None):
        return None

    monkeypatch.setattr(sm120_fmha, "compile_sm120_fmha_fp8_ragged_kernel", _new_compile)
    cute_kernels.validate_fp8_vision_attn_support(torch.device("cpu"))


def test_contract_prepare_bindings_vision_and_mtp(tmp_path):
    snap = tmp_path / "model"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps(_valid_raw_config()), encoding="utf-8")
    draft_dir = snap / draft_config.DRAFT_SUBDIR
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(json.dumps(draft_config.default_config_dict()), encoding="utf-8")

    # 1. Vision + plain (mtp=False): batched vision inputs and packed vision_feature_slots bindings.
    cfg_plain = config.PaddleOCRVLConfig.load(snap)
    pool_plain = paddle_pool.ContinuationPool.for_model(cfg_plain, slots=4, pages=4, device=torch.device("cpu"))
    base_buffers = {
        "state_pool": pool_plain.backing,
        "request_pending_token": torch.zeros(4, dtype=torch.int64),
        "page_tables": torch.zeros((4, 8), dtype=torch.int32),
    }
    vision_fields = tuple(paddle_vision.VisionInputs.allocate(torch.device("cpu"), 4, 64).buffers().keys())
    text_prefill_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "prefill_positions",
        "vision_token_indices",
        "vision_feature_slot",
    )
    packed_prefill_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "prefill_positions",
        "vision_token_indices",
        "vision_feature_slots",
    )
    decode_fields = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    sigs_vision = {
        "prefill256": GraphSignature("prefill", 1, 256, text_prefill_fields, speculation_enabled=False),
        "terminal_prefill4x256_p512": GraphSignature(
            "terminal_prefill", 4, 256, packed_prefill_fields, speculation_enabled=False, packed_token_capacity=512
        ),
        "decode1": GraphSignature("decode", 1, 1, decode_fields, speculation_enabled=False),
        "vision256": GraphSignature("vision", config.MAX_VISION_BATCH, 256, vision_fields),
    }
    doc_vision = contract.prepare(
        sigs_vision,
        dict(base_buffers),
        pool_plain,
        vocabulary=cfg_plain.vocabulary,
        frontend=frontend.frontend_contract(vision=True),
        image_slots=8,
    )
    assert doc_vision["vocabulary"] == config.VOCABULARY
    assert doc_vision["cache"]["page_tokens"] == config.PAGE_TOKENS
    assert doc_vision["vision"] == dict(
        feature_slots=8,
        features_per_request=config.FEATURES_PER_REQUEST,
        max_images=4,
        patches_per_feature=4,
        patch_features=1176,
        patch_capacities=list(config.PATCH_CAPACITIES),
    )
    assert doc_vision["frontend"]["image_tokens"] == dict(feature_token=config.IMAGE_TOKEN_ID, span=None)
    assert doc_vision["frontend"]["position_dimensions"] == 3

    graphs_by_name = {g["graph"]: g for g in doc_vision["graphs"]}
    single_inputs = {b["buffer"]: b for b in graphs_by_name["prefill256"]["inputs"]}
    assert {"vision_token_indices", "vision_feature_slot", "prefill_positions"} <= set(single_inputs)
    packed_inputs = {b["buffer"]: b for b in graphs_by_name["terminal_prefill4x256_p512"]["inputs"]}
    assert packed_inputs["vision_token_indices"]["source"] == p.IMAGE_FEATURE_INDEX
    assert packed_inputs["vision_token_indices"]["indexing"] == p.PACKED_TOKEN
    assert packed_inputs["vision_feature_slots"]["source"] == p.IMAGE_FEATURE_SLOT
    assert packed_inputs["vision_feature_slots"]["indexing"] == p.SUBMISSION_ROW
    assert packed_inputs["vision_feature_slots"]["padding"] == -1
    assert "prefill_positions" in packed_inputs

    vis_inputs = {b["buffer"] for b in graphs_by_name["vision256"]["inputs"]}
    assert vis_inputs == set(vision_fields)
    dec_inputs = {b["buffer"] for b in graphs_by_name["decode1"]["inputs"]}
    assert "prefill_positions" not in dec_inputs and "vision_feature_slots" not in dec_inputs
    assert graphs_by_name["decode1"]["draft_cursor"] is None

    # 2. Text-only + DFlash2 (vision=False, mtp=True): strips vision frontend and binds cursor.
    cfg_mtp = config.PaddleOCRVLConfig.load(snap, draft_snapshot=draft_dir)
    pool_mtp = paddle_pool.ContinuationPool.for_model(
        cfg_mtp, slots=4, pages=4, device=torch.device("cpu"), mtp=True, rotary_offset=False
    )
    mtp_buffers = {
        "state_pool": pool_mtp.backing,
        "request_pending_token": torch.zeros(4, dtype=torch.int64),
        "page_tables": torch.zeros((4, 8), dtype=torch.int32),
    }
    sigs_mtp = {
        "prefill256": GraphSignature("prefill", 1, 256, decode_fields, speculation_enabled=True),
        "speculative1x8": GraphSignature("speculative", 1, 8, decode_fields, speculation_enabled=True),
    }
    doc_mtp = contract.prepare(
        sigs_mtp,
        mtp_buffers,
        pool_mtp,
        vocabulary=cfg_mtp.vocabulary,
        frontend=frontend.frontend_contract(vision=True),
        image_slots=0,
    )
    assert doc_mtp["vision"]["feature_slots"] == 0
    assert doc_mtp["vision"]["patch_capacities"] == []
    for removed in ("image_tokens", "image_preparation", "image_layout"):
        assert removed not in doc_mtp["frontend"]
    mtp_graphs = {g["graph"]: g for g in doc_mtp["graphs"]}
    assert mtp_graphs["speculative1x8"]["draft_cursor"]["lag_tokens"] == 0
    consumed = pool_mtp.layout.region("consumed_tokens")
    assert mtp_graphs["speculative1x8"]["draft_cursor"]["state"]["offset"] == consumed.offset
    assert mtp_graphs["speculative1x8"]["draft_cursor"]["state"]["nbytes"] == consumed.nbytes


def test_checkpoint_encoding_and_contract_defaults():
    assert contract.checkpoint_encoding("cache.layer0.key", torch.uint8, (128,)) == contract.c.CodecEncoding.BYTES
    assert contract.checkpoint_encoding("cache.layer0.value", torch.uint8, (128,)) == contract.c.CodecEncoding.BYTES
    assert any(r.name == "paddleocr_vl" for r in recipes())
