# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for the Dots.OCR recipe and cooperative megakernel."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm.blockscaled import MXFP8LinearWeight
from hyperflare_recipes.parameters import OnlineMXFP8Parameters
from hyperflare_recipes.recipes import aliases, resolve
from hyperflare_recipes.recipes.dots_ocr import contract as dots_contract
from hyperflare_recipes.recipes.dots_ocr import cute_decode_megakernel as mg
from hyperflare_recipes.recipes.dots_ocr import cute_kernels as ck
from hyperflare_recipes.recipes.dots_ocr import frontend as dots_frontend
from hyperflare_recipes.recipes.dots_ocr.bootstrap import (
    PreparationConfig,
    _kv_pool_pages,
    _resolve_device_precision,
    _resolve_precision,
)
from hyperflare_recipes.recipes.dots_ocr.config import (
    DotsOCRConfig,
    FEATURES_PER_REQUEST,
    IMAGE_END_TOKEN_ID,
    IMAGE_START_TOKEN_ID,
    IMAGE_TOKEN_ID,
    MAX_PIXELS_CAP,
    PAGE_TOKENS,
    PATCH_CAPACITIES,
    VIDEO_TOKEN_ID,
)
from hyperflare_recipes.recipes.dots_ocr.pool import continuation_layout, page_bytes
from hyperflare_recipes.recipes.dots_ocr.recipe import (
    DotsOCRParameters,
    RECIPE,
    VISION_BYTES,
    VISION_SLOT_BYTES,
    VISION_TOWER_BYTES,
)
from ignition import planning
from ignition.parameters import VisionParameters
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.execution import GraphSignature

ROOT = Path(__file__).resolve().parents[2]


def _sample_config_dict() -> dict:
    return {
        "architectures": ["DotsOCRForCausalLM"],
        "model_type": "dots_ocr",
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 28,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "hidden_act": "silu",
        "attention_bias": True,
        "tie_word_embeddings": False,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "image_token_id": IMAGE_TOKEN_ID,
        "video_token_id": VIDEO_TOKEN_ID,
        "vision_config": {
            "embed_dim": 1536,
            "hidden_size": 1536,
            "intermediate_size": 4224,
            "num_hidden_layers": 42,
            "num_attention_heads": 12,
            "num_channels": 3,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 1,
            "use_bias": False,
            "post_norm": True,
            "is_causal": False,
            "rms_norm_eps": 1e-5,
        },
    }


def _write_fake_snapshot(snapshot: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "config.json").write_text(json.dumps(_sample_config_dict()))
    (snapshot / "generation_config.json").write_text(
        json.dumps({"max_length": 32768, "eos_token_id": [151643, 151672, 151673]})
    )
    (snapshot / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|endoftext|>"}))
    (snapshot / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "Qwen2VLImageProcessor",
                "patch_size": 14,
                "merge_size": 2,
                "temporal_patch_size": 1,
                "min_pixels": 3136,
                "max_pixels": 11289600,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
            }
        )
    )
    vocab = {
        "<|endoftext|>": 151643,
        "<|video_pad|>": VIDEO_TOKEN_ID,
        "<|imgpad|>": IMAGE_TOKEN_ID,
        "<|img|>": IMAGE_START_TOKEN_ID,
        "<|endofimg|>": IMAGE_END_TOKEN_ID,
        "<|user|>": 151670,
        "<|endofuser|>": 151671,
        "<|assistant|>": 151672,
        "<|endofassistant|>": 151673,
    }
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tokenizer.save(str(snapshot / "tokenizer.json"))
    template = (
        "{%- for m in messages %}"
        "{%- if m.role == 'system' %}{{- '<|system|>' + m.content + '<|endofsystem|>\n' }}"
        "{%- elif m.role == 'user' %}{% if m.content is string %}{{- '<|user|>' + m.content + '<|endofuser|>' }}"
        "{% else %}{{- '<|user|>' }}<|img|><|imgpad|><|endofimg|>{{- '<|endofuser|>' }}{%- endif %}"
        "{%- elif m.role == 'assistant' %}{{- '<|assistant|>' + m.content }}"
        "{%- if not loop.last %}{{- '<|endofassistant|>' }}{%- endif %}{%- endif %}"
        "{%- endfor %}{%- if messages[-1].role != 'assistant' %}{{- '<|assistant|>' }}{%- endif %}"
    )
    (snapshot / "chat_template.json").write_text(json.dumps({"chat_template": template}))


def test_dots_ocr_registration_and_lazy_recipe_import():
    assert "dots-ocr" in aliases()
    resolved = resolve("dots-ocr")
    assert resolved.recipe is RECIPE
    assert resolved.recipe.name == "dots_ocr"
    assert resolved.recipe.served_model_name == "dots.mocr"
    assert resolved.checkpoint.repository == "dots-studio/dots.mocr"
    assert resolved.checkpoint.revision == "6f8b484f2b2ab8f8fb7817ca41b38958776ca9aa"
    assert resolved.checkpoint.architecture == "DotsOCRForCausalLM"
    assert resolved.checkpoint.device_bytes == resolved.checkpoint.stored_bytes - VISION_TOWER_BYTES == 3_554_158_528
    assert resolved.recipe.benchmark_world_sizes == ()
    assert resolve("dots-studio/dots.mocr").checkpoint is resolved.checkpoint
    assert resolve(f"dots-studio/dots.mocr@{resolved.checkpoint.revision}").checkpoint is resolved.checkpoint
    assert resolved.recipe.sampling_defaults.as_dict() == {
        "seed": 0,
        "temperature": 0.1,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.recipes.dots_ocr.recipe import RECIPE;"
            " assert RECIPE.name == 'dots_ocr';"
            " assert not {'torch', 'transformers', 'flare_heliopause'} & set(sys.modules)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_dots_ocr_rank_costs_and_single_gpu_planning(tmp_path):
    _write_fake_snapshot(tmp_path)
    cfg = DotsOCRConfig.load(tmp_path)
    costs = RECIPE.costs(1, None)
    assert costs.page_bytes == page_bytes(cfg) == 3_670_016
    assert costs.state_row_bytes == continuation_layout(cfg).row_bytes == 3_673_344

    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    plan = planning.fit(RECIPE, RECIPE.checkpoints[0], (gpu,), parameters=RECIPE.parameters, reserve_bytes=0)
    assert plan.fits and plan.world_size == 1
    assert plan.image_concurrency > 0

    # `--language-model-only` must reclaim VISION_BYTES + per-slot vision arena bytes (no vision double-count).
    lmo_params = replace(
        RECIPE.parameters,
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
    )
    lmo_plan = planning.fit(RECIPE, RECIPE.checkpoints[0], (gpu,), parameters=lmo_params, reserve_bytes=0)
    assert lmo_plan.fits and lmo_plan.image_concurrency == 0 and lmo_plan.max_images == 0
    assert plan.graph_bytes - lmo_plan.graph_bytes == VISION_BYTES + plan.image_concurrency * VISION_SLOT_BYTES
    assert lmo_plan.graph_bytes == 2 << 30

    # FP8-KV scopes halve page_bytes and reduce continuation state_row_bytes; default bf16kv-fp8vit keeps BF16 KV.
    cfg_fp8 = DotsOCRConfig.load(tmp_path, online_mxfp8=True, kv_dtype="float8_e4m3fn")
    fp8_params = replace(
        RECIPE.parameters,
        online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True, scope="all"),
    )
    fp8_plan = planning.fit(RECIPE, RECIPE.checkpoints[0], (gpu,), parameters=fp8_params, reserve_bytes=0)
    assert fp8_plan.costs.page_bytes == page_bytes(cfg_fp8) == 1_835_008
    assert fp8_plan.costs.state_row_bytes == continuation_layout(cfg_fp8).row_bytes == 1_838_336

    default_mxfp8_params = replace(
        RECIPE.parameters,
        online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True, scope=None),
    )
    default_mxfp8_plan = planning.fit(
        RECIPE, RECIPE.checkpoints[0], (gpu,), parameters=default_mxfp8_params, reserve_bytes=0
    )
    assert default_mxfp8_plan.costs.page_bytes == 3_670_016
    assert default_mxfp8_plan.costs.state_row_bytes == 3_673_344

    # Benchmark admission must reject dots-ocr because benchmark_world_sizes is empty.
    from ignition.errors import UsageError

    with pytest.raises(UsageError, match="benchmark graph preparation is not supported"):
        replace(plan, benchmark_selection=planning.BenchmarkSelection(batches=(1,), prefill_chunk=4096))

    with pytest.raises(ValueError, match="TP=1"):
        RECIPE.prepare(
            tmp_path,
            replace(plan, gpus=(gpu, replace(gpu, index=1))),
            compile_forwards=False,
            kernel_cache=None,
            progress=None,
        )
    with pytest.raises(ValueError, match="TP=1"):
        RECIPE.prepare(
            tmp_path,
            plan,
            compile_forwards=False,
            kernel_cache=None,
            progress=None,
            ranks=SimpleNamespace(hosts=("a",)),
        )


def test_dots_ocr_config_loading_and_validation(tmp_path):
    _write_fake_snapshot(tmp_path)
    cfg = DotsOCRConfig.load(tmp_path)
    assert (cfg.layers, cfg.hidden, cfg.intermediate) == (28, 1536, 8960)
    assert (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim) == (12, 2, 128)
    assert (cfg.vocabulary, cfg.kv_dtype, cfg.kv_element_bytes, cfg.kv_torch_dtype) == (
        151936,
        "bfloat16",
        2,
        torch.bfloat16,
    )

    cfg_fp8 = DotsOCRConfig.load(tmp_path, online_mxfp8=True, mxfp8_head=True, fp8_vision_attn=True, kv_dtype="float8_e4m3fn")
    assert cfg_fp8.online_mxfp8 and cfg_fp8.mxfp8_vision and cfg_fp8.mxfp8_head and cfg_fp8.fp8_vision_attn
    assert cfg_fp8.kv_element_bytes == 1 and cfg_fp8.kv_torch_dtype == torch.float8_e4m3fn

    with pytest.raises(ValueError, match="kv_dtype"):
        DotsOCRConfig.load(tmp_path, kv_dtype="int8")

    raw = _sample_config_dict()
    raw["model_type"] = "qwen2"
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="model_type"):
        DotsOCRConfig.load(tmp_path)

    raw = _sample_config_dict()
    raw["hidden_size"] = 2048
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="text config hidden_size"):
        DotsOCRConfig.load(tmp_path)

    raw = _sample_config_dict()
    del raw["vision_config"]
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="vision_config"):
        DotsOCRConfig.load(tmp_path)

    raw = _sample_config_dict()
    raw["vision_config"]["num_hidden_layers"] = 24
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="vision config num_hidden_layers"):
        DotsOCRConfig.load(tmp_path)

    raw = _sample_config_dict()
    raw["rms_norm_eps"] = 1e-5
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="text config rms_norm_eps"):
        DotsOCRConfig.load(tmp_path)

    raw = _sample_config_dict()
    raw["vision_config"]["rms_norm_eps"] = 1e-6
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="vision config rms_norm_eps"):
        DotsOCRConfig.load(tmp_path)


@pytest.mark.parametrize(
    ("enabled", "scope", "expected"),
    [
        (False, None, (False, False, False, False, "bfloat16")),
        (True, None, (True, True, False, True, "bfloat16")),
        (True, "all", (True, True, False, False, "float8_e4m3fn")),
        (True, "all-head", (True, True, True, False, "float8_e4m3fn")),
        (True, "bf16kv", (True, True, False, False, "bfloat16")),
        (True, "all-head-bf16kv", (True, True, True, False, "bfloat16")),
        (True, "bf16kv-fp8vit", (True, True, False, True, "bfloat16")),
        (True, "all-head-bf16kv-fp8vit", (True, True, True, True, "bfloat16")),
        (True, "llm-only", (True, False, False, False, "float8_e4m3fn")),
    ],
)
def test_precision_scope_resolution_and_preparation_config(enabled, scope, expected):
    params = replace(
        RECIPE.parameters,
        online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=enabled, scope=scope),
    )
    assert _resolve_precision(params) == expected

    bad_params = DotsOCRParameters(
        online_mxfp8=OnlineMXFP8Parameters(
            enabled=True,
            scope="unsupported-scope",
            default_scope="unsupported-scope",
            supported_scopes=("unsupported-scope",),
        )
    )
    with pytest.raises(ValueError, match="unsupported dots_ocr online_mxfp8 scope"):
        _resolve_precision(bad_params)

    cfg = PreparationConfig(parameters=RECIPE.parameters)
    assert cfg.vision is True and cfg.request_capacity == 32
    lmo = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            vision=VisionParameters(separable_encoder=True, language_model_only=True, image_concurrency=0),
        ),
    )
    assert lmo.vision is False
    with pytest.raises(ValueError, match="non-negative GPU ordinal"):
        PreparationConfig(parameters=RECIPE.parameters, device=-1)
    with pytest.raises(ValueError, match="128-aligned"):
        PreparationConfig(parameters=RECIPE.parameters, context=100)
    with pytest.raises(ValueError, match="64-aligned"):
        PreparationConfig(parameters=replace(RECIPE.parameters, prefill_chunk=100))

    # Ceiling division for 64-aligned prefill chunks avoids under-allocating KV pages on odd multiples of 64.
    assert _kv_pool_pages(64, 4) == 1 + 8
    assert _kv_pool_pages(128, 4) == 1 + 8
    assert _kv_pool_pages(192, 4) == 2 + 8
    assert _kv_pool_pages(320, 4) == 3 + 8
    assert _kv_pool_pages(4096, 32) == 32 + 64


def test_dots_ocr_frontend_assets_and_contract(tmp_path):
    _write_fake_snapshot(tmp_path)
    settings = dots_frontend.prepare(tmp_path, vision=True)
    assert settings["eos_token_ids"] == [151643, 151672, 151673]
    pm = settings["image"]["patch_merge"]
    assert pm["patch_size"] == 14
    assert pm["max_pixels"] == MAX_PIXELS_CAP
    assert (pm["image_token"], pm["start_token"], pm["end_token"]) == ("<|imgpad|>", "<|img|>", "<|endofimg|>")

    text_only = dots_frontend.prepare(tmp_path, vision=False)
    assert "image" not in text_only

    assets = dots_frontend.runtime_assets(tmp_path)
    assert set(assets) == {"tokenizer", "chat_template"}
    tpl = assets["chat_template"]["text"]
    assert "<|img|><|imgpad|><|endofimg|>" not in tpl
    assert "<|imgpad|>" in tpl
    assert tpl.count("{%- mark -%}") == 4

    # Fail closed if generation_config.json eos_token_id mismatches or is missing.
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [151643, 151673]}))
    with pytest.raises(ValueError, match="eos_token_id"):
        dots_frontend.prepare(tmp_path, vision=False)
    (tmp_path / "generation_config.json").unlink()
    with pytest.raises(ValueError, match="generation_config.json"):
        dots_frontend.prepare(tmp_path, vision=False)

    # Fail closed if any expected message-end marker is missing from chat_template.json.
    bad_tpl = json.loads((tmp_path / "chat_template.json").read_text())["chat_template"].replace(
        "'<|endofuser|>' }}", "'<|user_done|>' }}"
    )
    (tmp_path / "chat_template.json").write_text(json.dumps({"chat_template": bad_tpl}))
    with pytest.raises(ValueError, match="message-end marker"):
        dots_frontend.runtime_assets(tmp_path)

    _write_fake_snapshot(tmp_path)

    # Contract validation (with and without vision graphs) using real meta tensors.
    cfg = DotsOCRConfig.load(tmp_path)
    layout = continuation_layout(cfg)
    pages = {
        f"layer{layer}.{kind}": torch.empty((2, PAGE_TOKENS * cfg.num_kv_heads * cfg.head_dim * 2), dtype=torch.uint8, device="meta")
        for layer in range(cfg.layers)
        for kind in ("key", "value")
    }
    pool = SimpleNamespace(layout=layout, pages=pages)
    buffers = {
        "state_pool": torch.empty((4, layout.row_bytes), dtype=torch.uint8, device="meta"),
        "request_pending_token": torch.empty((4,), dtype=torch.int64, device="meta"),
        "page_tables": torch.empty((4, 16), dtype=torch.int32, device="meta"),
        **{f"cache.{name}": tensor for name, tensor in pages.items()},
    }
    vision_fields = (
        "vision_pixel_values",
        "vision_position_ids",
        "vision_cu_seqlens",
        "vision_num_patches",
        "vision_num_features",
        "vision_slot",
        "vision_generation",
        "vision_feature_offset",
        "vision_feature_slot",
    )
    sigs = {
        "decode1": GraphSignature("decode", 1, 1, ("token_ids", "sampling_grammar_mask"), speculation_enabled=False),
        "vision512": GraphSignature("vision", 1, 512, vision_fields, speculation_enabled=None),
    }
    with_vis = dots_contract.prepare(
        sigs, buffers, pool, vocabulary=cfg.vocabulary, frontend=dots_frontend.FRONTEND, image_slots=4
    )
    assert with_vis["vision"]["feature_slots"] == 4
    assert with_vis["vision"]["features_per_request"] == FEATURES_PER_REQUEST
    assert with_vis["vision"]["patch_capacities"] == list(PATCH_CAPACITIES)
    assert with_vis["frontend"]["image_preparation"] == pb.PATCH_MERGE_IMAGE_PREPARATION
    assert with_vis["frontend"]["image_layout"] == pb.BRACKETED_IMAGE_LAYOUT

    text_sigs = {"decode1": sigs["decode1"]}
    without_vis = dots_contract.prepare(
        text_sigs, buffers, pool, vocabulary=cfg.vocabulary, frontend=dots_frontend.FRONTEND, image_slots=0
    )
    assert without_vis["vision"]["feature_slots"] == 0
    assert without_vis["vision"]["patch_capacities"] == []
    assert "image_tokens" not in without_vis["frontend"]
    assert "image_preparation" not in without_vis["frontend"]
    assert "image_layout" not in without_vis["frontend"]
    assert dots_contract.checkpoint_encoding("cache.layer0.key", torch.uint8, (65536,)) == dots_contract.c.CodecEncoding.BYTES


def test_megakernel_scratch_layout_and_sm_residency_policy(monkeypatch):
    # Scratch layout and split capacity must not depend on runtime CTA count.
    l_full = mg.megakernel_scratch_layout(1, 376)
    l_half = mg.megakernel_scratch_layout(1, 188)
    l_min = mg.megakernel_scratch_layout(1, 2)
    assert l_full == l_half == l_min
    assert l_full["splits"] == 64
    assert l_full["total_bytes"] % 256 == 0
    for key, val in l_full.items():
        if key not in ("splits", "total_bytes"):
            assert val % 256 == 0

    cuda0 = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    # Active SM count across full SKUs, smaller-SM SKUs, and Green Context partitions.
    for sms in (2, 16, 40, 48, 96, 128, 188):
        monkeypatch.setattr(mg, "get_active_sm_count", lambda _dev, s=sms: s)
        assert mg.supports_decode_megakernel(cuda0, 1, blocks_per_sm=2) is True
        assert mg.supports_decode_megakernel(cuda0, 1, blocks_per_sm=1) is True
        assert mg.optimal_num_ctas(cuda0, 1, blocks_per_sm=2) == sms * 2
        assert mg.optimal_num_ctas(cuda0, 1, blocks_per_sm=1) == sms

    # Clean fallback on SM103 even when active SM count is high.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (10, 3))
    monkeypatch.setattr(mg, "get_active_sm_count", lambda _dev: 188)
    assert mg.supports_decode_megakernel(cuda0, 1, blocks_per_sm=2) is False

    # Clean fallback when active SM residency or occupancy drops below floor, on CPU, or B > MAX_BATCH.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    for low_sms in (0, 1):
        monkeypatch.setattr(mg, "get_active_sm_count", lambda _dev, s=low_sms: s)
        assert mg.supports_decode_megakernel(cuda0, 1, blocks_per_sm=2) is False
    monkeypatch.setattr(mg, "get_active_sm_count", lambda _dev: 48)
    assert mg.supports_decode_megakernel(cuda0, 1, blocks_per_sm=0) is False
    assert mg.optimal_num_ctas(cuda0, 1, blocks_per_sm=0) == 0
    # Unverified occupancy (None) or 1 CTA/SM must cap optimal_num_ctas to 1 * active_sms (never 2 * active_sms).
    fake_compiled = SimpleNamespace()
    monkeypatch.setattr(mg, "_compiled_blocks_per_sm", lambda _c: None)
    assert mg.optimal_num_ctas(cuda0, 1) == 48
    assert mg.optimal_num_ctas(cuda0, 1, compiled=fake_compiled) == 48
    monkeypatch.setattr(mg, "_compiled_blocks_per_sm", lambda _c: 1)
    assert mg.optimal_num_ctas(cuda0, 1, compiled=fake_compiled) == 48
    monkeypatch.setattr(mg, "_compiled_blocks_per_sm", lambda _c: 2)
    assert mg.optimal_num_ctas(cuda0, 1, compiled=fake_compiled) == 96
    monkeypatch.setattr(mg, "_compiled_blocks_per_sm", lambda _c: 0)
    assert mg.optimal_num_ctas(cuda0, 1, compiled=fake_compiled) == 0
    assert mg.supports_decode_megakernel(torch.device("cpu"), 1) is False
    assert mg.supports_decode_megakernel(cuda0, 0) is False
    assert mg.supports_decode_megakernel(cuda0, mg.MEGAKERNEL_MAX_BATCH + 1) is False

    # Reject launching below the cooperative CTA floor.
    dummy = torch.empty((1, mg.HIDDEN), dtype=torch.bfloat16)
    dummy_weights = SimpleNamespace(
        norm1_all=dummy,
        norm2_all=dummy,
        w_qkv_all=dummy,
        s_qkv_all=dummy,
        b_qkv_all=dummy,
        w_o_all=dummy,
        s_o_all=dummy,
        w_gu_all=dummy,
        s_gu_all=dummy,
        w_down_all=dummy,
        s_down_all=dummy,
    )
    for bad_ctas in (0, 1):
        with pytest.raises(ValueError, match=f"at least {mg.MEGAKERNEL_MIN_CTAS} CTAs"):
            mg.cute_decode_megakernel_28l(
                dummy,
                torch.zeros((1,), dtype=torch.int64),
                torch.zeros((1,), dtype=torch.int64),
                torch.zeros((1, 4), dtype=torch.int32),
                torch.zeros((1,), dtype=torch.int32),
                torch.zeros((16, 64), dtype=torch.float32),
                torch.zeros((16, 64), dtype=torch.float32),
                dummy_weights,
                torch.zeros((1024,), dtype=torch.uint8),
                [dummy],
                [dummy],
                num_ctas=bad_ctas,
            )


def test_megakernel_cpu_torch_compile_fullgraph_eager(monkeypatch):
    """Trace cute_decode_megakernel_28l through torch.compile(fullgraph=True, backend='eager') on CPU."""
    dummy = torch.empty((1, mg.HIDDEN), dtype=torch.bfloat16)
    dummy_weights = SimpleNamespace(
        norm1_all=dummy,
        norm2_all=dummy,
        w_qkv_all=dummy,
        s_qkv_all=dummy,
        b_qkv_all=dummy,
        w_o_all=dummy,
        s_o_all=dummy,
        w_gu_all=dummy,
        s_gu_all=dummy,
        w_down_all=dummy,
        s_down_all=dummy,
    )
    positions = torch.zeros((1,), dtype=torch.int64)
    slots = torch.zeros((1,), dtype=torch.int64)
    page_table = torch.zeros((1, 4), dtype=torch.int32)
    lengths = torch.zeros((1,), dtype=torch.int32)
    cos_table = torch.zeros((16, 64), dtype=torch.float32)
    sin_table = torch.zeros((16, 64), dtype=torch.float32)
    raw_scratch = torch.zeros((1536,), dtype=torch.uint8)
    align_off = (-raw_scratch.data_ptr()) % 256
    scratch = raw_scratch[align_off : align_off + 1024]
    k_caches = [torch.zeros((1, 128, 2, 128), dtype=torch.bfloat16)]
    v_caches = [torch.zeros((1, 128, 2, 128), dtype=torch.bfloat16)]

    observed: list[tuple[int | None, int]] = []
    monkeypatch.setattr(
        mg,
        "get_compiled_megakernel",
        lambda _dev, _b, _kv, _mp, _pt, num_ctas=None: (observed.append((num_ctas, 64)) or SimpleNamespace(), 64),
    )
    monkeypatch.setattr(mg, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mg, "run_compiled", lambda _c, _a: None)
    monkeypatch.setattr(mg, "_record_megakernel_cooperative_capture", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())

    def step(res_in):
        mg.cute_decode_megakernel_28l(
            res_in,
            positions,
            slots,
            page_table,
            lengths,
            cos_table,
            sin_table,
            dummy_weights,
            scratch,
            k_caches,
            v_caches,
        )
        return res_in

    compiled = torch.compile(step, fullgraph=True, backend="eager")
    out = compiled(dummy)
    assert out is dummy
    assert observed == [(None, 64)]


def test_dots_ocr_architecture_gating_sm103_sm121_sm120(monkeypatch):
    from hyperflare_recipes.recipes.dots_ocr import decoder as dots_decoder
    from hyperflare_recipes.recipes.dots_ocr import vision as dots_vision

    cuda0 = torch.device("cuda:0")
    # 1. Capability helpers on SM120, SM121, SM103, and CPU.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    assert ck.supports_sm12x_fused_mxfp8(cuda0) is True
    assert ck.supports_sm120_fp8_vit_attn(cuda0) is True

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 1))
    assert ck.supports_sm12x_fused_mxfp8(cuda0) is True
    assert ck.supports_sm120_fp8_vit_attn(cuda0) is True

    for cap in ((10, 3), (9, 0), (12, 2)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None, c=cap: c)
        assert ck.supports_sm120_fp8_vit_attn(cuda0) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (10, 3))
    assert ck.supports_sm12x_fused_mxfp8(cuda0) is False
    assert ck.supports_sm12x_fused_mxfp8(torch.device("cpu")) is False
    assert ck.supports_sm120_fp8_vit_attn(torch.device("cpu")) is False

    # 2. _resolve_device_precision gating for default vs explicit *-fp8vit scopes.
    default_mxfp8 = replace(
        RECIPE.parameters,
        online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True, scope=None),
    )
    explicit_fp8vit = replace(
        RECIPE.parameters,
        online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True, scope="bf16kv-fp8vit"),
    )
    for cap in ((12, 0), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None, c=cap: c)
        assert _resolve_device_precision(default_mxfp8, cuda0, vision=True) == (True, True, False, True, "bfloat16")
        assert _resolve_device_precision(explicit_fp8vit, cuda0, vision=True) == (True, True, False, True, "bfloat16")

    for cap in ((10, 3), (9, 0), (12, 2)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None, c=cap: c)
        assert _resolve_device_precision(default_mxfp8, cuda0, vision=True) == (True, True, False, False, "bfloat16")
        assert _resolve_device_precision(explicit_fp8vit, cuda0, vision=False) == (True, True, False, False, "bfloat16")
        with pytest.raises(ValueError, match="requires SM120 or SM121"):
            _resolve_device_precision(explicit_fp8vit, cuda0, vision=True)

    # 3. PreparedDecoderLayer and PreparedVision disable _fused_mxfp8 (encoded=None) on SM103.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (10, 3))
    seen_encoded: list[object] = []

    class _StubOp:
        def __init__(self, *args, **kwargs):
            if "encoded" in kwargs:
                seen_encoded.append(kwargs["encoded"])

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(dots_decoder, "PreparedRMSNorm", _StubOp)
    monkeypatch.setattr(dots_decoder, "PreparedPagedAttention", _StubOp)
    monkeypatch.setattr(dots_decoder, "PreparedMLP", _StubOp)
    monkeypatch.setattr(dots_decoder, "_linear", lambda *a, encoded=None, **kw: seen_encoded.append(encoded))

    fake_mxfp8_w = object.__new__(MXFP8LinearWeight)
    fake_res = SimpleNamespace(shape=(256, 1536), device=cuda0)
    fake_attended = SimpleNamespace(flatten=lambda _d: fake_res)
    dec_scratch = SimpleNamespace(
        residual=fake_res,
        normalized=fake_res,
        qkv=fake_res,
        query=SimpleNamespace(shape=(256, 12, 128)),
        attended=fake_attended,
        attn_out=fake_res,
        mlp=SimpleNamespace(gate_up=fake_res, intermediate=fake_res, output=fake_res),
    )
    dec_weights = SimpleNamespace(
        qkv_bias=fake_res,
        input_norm=fake_res,
        post_attention_norm=fake_res,
        qkv=fake_mxfp8_w,
        output=fake_mxfp8_w,
        mlp=object(),
    )
    dec_pool = SimpleNamespace(
        attention=lambda _i, _c: (object(), object()),
        memory_capacity=torch.tensor([1, 4]),
    )
    dec_meta = SimpleNamespace(page_table=object(), query_start_loc=object())
    layer = dots_decoder.PreparedDecoderLayer(
        0,
        dec_weights,
        SimpleNamespace(rms_norm_eps=1e-6),
        dec_scratch,
        dec_meta,
        dec_pool,
        mode="prefill",
        lengths=torch.zeros((1,), dtype=torch.int32),
        schedules=object(),
        session=object(),
        workspace=object(),
        name="prefill256.l0",
    )
    assert layer._fused_mxfp8 is False
    assert all(enc is None for enc in seen_encoded)

    seen_vis_encoded: list[object] = []

    class _StubVisOp:
        def __init__(self, *args, **kwargs):
            if "encoded" in kwargs:
                seen_vis_encoded.append(kwargs["encoded"])

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(dots_vision, "PreparedRMSNorm", _StubVisOp)
    monkeypatch.setattr(dots_vision, "PreparedVarlenAttention", _StubVisOp)
    monkeypatch.setattr(dots_vision, "PreparedMLP", _StubVisOp)
    monkeypatch.setattr(dots_vision, "_linear", lambda *a, encoded=None, **kw: seen_vis_encoded.append(encoded))
    monkeypatch.setattr(dots_vision, "persistent_copy", lambda t: t)
    orig_arange = torch.arange
    orig_zeros = torch.zeros
    monkeypatch.setattr(
        dots_vision.torch,
        "arange",
        lambda *a, device=None, **kw: orig_arange(*a, **{k: v for k, v in kw.items() if k != "device"}),
    )
    monkeypatch.setattr(
        dots_vision.torch,
        "zeros",
        lambda *a, device=None, **kw: orig_zeros(*a, **{k: v for k, v in kw.items() if k != "device"}),
    )

    vis_scratch = SimpleNamespace(
        patches_588=fake_res,
        residual=fake_res,
        normalized=fake_res,
        qkv=fake_res,
        query=fake_res,
        key=fake_res,
        value=fake_res,
        attended=fake_attended,
        projected=fake_res,
        mlp=SimpleNamespace(gate_up=fake_res, intermediate=fake_res, output=fake_res),
        merged=fake_res,
        merger_mid=fake_res,
        output=fake_res,
    )
    vis_weights = SimpleNamespace(
        config={"rms_norm_eps": 1e-5},
        patch_weight=object(),
        patch_bias=object(),
        patch_norm=object(),
        layers=(SimpleNamespace(norm1=object(), norm2=object(), qkv=fake_mxfp8_w, proj=fake_mxfp8_w, mlp=object()),),
        merger_fc0_weight=object(),
        merger_fc0_bias=object(),
        merger_fc2_weight=object(),
        merger_fc2_bias=object(),
    )
    vis = dots_vision.PreparedVision(
        vis_weights,
        vis_scratch,
        inputs=object(),
        session=object(),
        workspace=object(),
        name="vision256",
        use_fp8_attn=False,
    )
    assert vis._fused_mxfp8 is False
    assert all(enc is None for enc in seen_vis_encoded)


def test_megakernel_cooperative_capture_records_clamp_policy_and_min_sms(monkeypatch):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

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

    # 1. With both trackers active: records clamp_largest_axis + min_compute_sms == 2 (not 188!).
    fake_compiled = SimpleNamespace(function=0xCAFEBABE)
    with track_capture_min_compute_sms() as sm_tr, track_policies() as pol_tr:
        mg._record_megakernel_cooperative_capture(fake_compiled, 376, blocks_per_sm=2)
    assert sm_tr["min_compute_sms"] == mg.MEGAKERNEL_MIN_COMPUTE_SMS == 2
    assert pol_tr == {0xCAFEBABE: "clamp_largest_axis"}

    # 2. Policy tracker inactive: conservative ceil(total_ctas / blocks_per_sm) floor.
    with track_capture_min_compute_sms() as sm_tr:
        mg._record_megakernel_cooperative_capture(fake_compiled, 376, blocks_per_sm=2)
    assert sm_tr["min_compute_sms"] == 188

    # 3. Policy recorder unavailable: conservative floor, no policy recorded.
    monkeypatch.setattr(_static_triton, "record_cooperative_grid_policy", None, raising=False)
    with track_capture_min_compute_sms() as sm_tr, track_policies() as pol_tr:
        mg._record_megakernel_cooperative_capture(fake_compiled, 80, blocks_per_sm=2)
    assert sm_tr["min_compute_sms"] == 40
    assert pol_tr == {}

    # 4. Neither tracker active: clean no-op even without a loaded function handle.
    mg._record_megakernel_cooperative_capture(SimpleNamespace(), 376)


def test_prepared_decoder_falls_back_when_active_sms_below_megakernel_floor(monkeypatch):
    from hyperflare_recipes.recipes.dots_ocr import decoder as dots_decoder

    class _StubOp:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def finalize(self, *args, **kwargs):
            pass

    monkeypatch.setattr(dots_decoder, "PreparedEmbedding", _StubOp)
    monkeypatch.setattr(dots_decoder, "PreparedPagedSchedules", _StubOp)
    monkeypatch.setattr(dots_decoder, "PreparedDecoderLayer", _StubOp)
    monkeypatch.setattr(dots_decoder, "PreparedIndexedRMSNorm", _StubOp)
    monkeypatch.setattr(dots_decoder, "PreparedVocabularyProjection", _StubOp)

    cuda0 = torch.device("cuda:0")
    fake_residual = SimpleNamespace(shape=(1, mg.HIDDEN), device=cuda0)
    scratch = SimpleNamespace(
        residual=fake_residual,
        hidden=fake_residual,
        local_logits=fake_residual,
        logits=fake_residual,
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros((1,), dtype=torch.int64),
        live_counts=torch.ones((1,), dtype=torch.int32),
        lengths=torch.zeros((1,), dtype=torch.int32),
        query_start_loc=torch.zeros((2,), dtype=torch.int32),
        sample_indices=torch.zeros((1,), dtype=torch.int64),
    )
    cfg = SimpleNamespace(layers=2, rms_norm_eps=1e-6)
    weights = SimpleNamespace(
        config=cfg,
        embedding=object(),
        layers=[object(), object()],
        norm=object(),
        head=object(),
        stacked_mxfp8=object(),
    )
    pool = SimpleNamespace(attention=lambda i, c: (object(), object()))
    mg_scratch = torch.zeros((256,), dtype=torch.uint8)

    # megakernel_scratch=None (bootstrap fell back due to SM floor / SM103 / BF16) uses layer-by-layer.
    dec_fallback = dots_decoder.PreparedDecoder(
        weights,
        scratch,
        metadata,
        pool,
        cos_table=torch.zeros((16, 64)),
        sin_table=torch.zeros((16, 64)),
        mode="decode",
        session=SimpleNamespace(),
        workspace=SimpleNamespace(),
        name="decode1",
        sample=False,
        megakernel_scratch=None,
    )
    assert dec_fallback._use_megakernel is False
    assert len(dec_fallback.layers) == 2

    # megakernel_scratch provided for B=1 decode enables the 28L cooperative megakernel.
    dec_coop = dots_decoder.PreparedDecoder(
        weights,
        scratch,
        metadata,
        pool,
        cos_table=torch.zeros((16, 64)),
        sin_table=torch.zeros((16, 64)),
        mode="decode",
        session=SimpleNamespace(),
        workspace=SimpleNamespace(),
        name="decode1",
        sample=False,
        megakernel_scratch=mg_scratch,
    )
    assert dec_coop._use_megakernel is True
    assert dec_coop.layers == ()

    # Batch size > MEGAKERNEL_MAX_BATCH stays on layer-by-layer even if scratch is passed.
    scratch_b2 = SimpleNamespace(
        residual=SimpleNamespace(shape=(2, mg.HIDDEN), device=cuda0),
        hidden=fake_residual,
        local_logits=fake_residual,
        logits=fake_residual,
    )
    dec_b2 = dots_decoder.PreparedDecoder(
        weights,
        scratch_b2,
        metadata,
        pool,
        cos_table=torch.zeros((16, 64)),
        sin_table=torch.zeros((16, 64)),
        mode="decode",
        session=SimpleNamespace(),
        workspace=SimpleNamespace(),
        name="decode2",
        sample=False,
        megakernel_scratch=mg_scratch,
    )
    assert dec_b2._use_megakernel is False
    assert len(dec_b2.layers) == 2


@pytest.mark.parametrize("n_layers", (1, 3))
def test_dots_ocr_non_sampling_prefill_skips_last_layer_tail(monkeypatch, n_layers: int):
    """Non-sampling prefill writes final-layer KV across chunks and skips its unused attention/MLP tail."""
    from hyperflare_recipes.recipes.dots_ocr import decoder as dots_decoder

    calls: list[tuple[int, str]] = []
    kv_writes: dict[bool, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}

    def fake_kv_write(qkv, bias, positions, slots, cos_table, sin_table, query, key_cache, value_cache):
        layer_idx = int(bias[0].item())
        calls.append((layer_idx, "kv_write"))
        pos_scale = (positions.to(torch.bfloat16) + 1.0).unsqueeze(1)
        query.copy_((qkv[:, :4] * pos_scale).view_as(query))
        key_cache.index_copy_(0, slots, qkv[:, : key_cache.shape[1]] * pos_scale)
        value_cache.index_copy_(
            0, slots, qkv[:, key_cache.shape[1] : key_cache.shape[1] + value_cache.shape[1]] + pos_scale * 0.125
        )

    monkeypatch.setattr(dots_decoder, "cute_llm_qkv_bias_rope_kv_write", fake_kv_write)

    tokens, hidden = 4, 8
    total_slots = tokens * 2
    for sample in (True, False):
        calls.clear()
        layers = []
        k_caches = []
        v_caches = []
        for idx in range(n_layers):
            layer = dots_decoder.PreparedDecoderLayer.__new__(dots_decoder.PreparedDecoderLayer)
            layer.index = idx
            layer._fused_mxfp8 = False
            layer.qkv_bias = torch.full((hidden,), float(idx), dtype=torch.bfloat16)
            kc = torch.zeros((total_slots, 4), dtype=torch.bfloat16)
            vc = torch.zeros((total_slots, 4), dtype=torch.bfloat16)
            layer.key_cache = kc
            layer.value_cache = vc
            layer.q_shape = (tokens, 1, 4)

            def _make_in_norm(i):
                def _fn(res, prev=None):
                    calls.append((i, "input_norm"))
                    if prev is not None:
                        res.add_(prev)
                    return res + (i + 1) * 0.25

                return _fn

            def _make_qkv(i):
                def _fn(normed):
                    calls.append((i, "qkv"))
                    return normed * (1.0 + 0.1 * i)

                return _fn

            def _make_attn(i):
                def _fn(query, **kwargs):
                    calls.append((i, "attention"))
                    return query * 0.5

                return _fn

            def _make_o_proj(i):
                def _fn(flat):
                    calls.append((i, "o_proj"))
                    return torch.cat([flat, flat * 0.5], dim=1) + 0.1 * (i + 1)

                return _fn

            def _make_post_norm(i):
                def _fn(res, attn_out):
                    calls.append((i, "post_norm"))
                    res.add_(attn_out)
                    return res

                return _fn

            def _make_mlp(i):
                def _fn(normed):
                    calls.append((i, "mlp"))
                    return normed * 0.25 + 0.2 * (i + 1)

                return _fn

            layer.input_norm = _make_in_norm(idx)
            layer.qkv = _make_qkv(idx)
            layer.attention = _make_attn(idx)
            layer.o_proj = _make_o_proj(idx)
            layer.post_norm = _make_post_norm(idx)
            layer.mlp = _make_mlp(idx)
            layers.append(layer)
            k_caches.append(kc)
            v_caches.append(vc)

        dec = dots_decoder.PreparedDecoder.__new__(dots_decoder.PreparedDecoder)
        dec._use_megakernel = False
        dec.sample = sample
        dec.vision = None
        dec.layers = layers
        dec.cos_table = torch.zeros((16, 2))
        dec.sin_table = torch.zeros((16, 2))
        dec.embedding = lambda *, token_ids, num_rows: (
            torch.arange(tokens * hidden, dtype=torch.bfloat16).view(tokens, hidden) * 0.01
            + token_ids.to(torch.bfloat16).unsqueeze(1) * 0.1
        )
        dec.schedules = lambda lengths, qsl: None
        dec.norm = lambda res, idx: res.index_select(0, idx)
        dec.head = lambda sampled: sampled * 2.0

        # Execute two prefill chunks into contiguous KV slots (0..3 and 4..7).
        for chunk in (0, 1):
            start = chunk * tokens
            metadata = SimpleNamespace(
                lengths=torch.tensor([start + tokens], dtype=torch.int32),
                starts=torch.tensor([start], dtype=torch.int32),
                positions=torch.arange(start, start + tokens, dtype=torch.int32),
                token_page_table=torch.zeros((tokens, 1), dtype=torch.int32),
                token_ids=torch.arange(start, start + tokens, dtype=torch.int32),
                live_counts=torch.tensor([tokens], dtype=torch.int32),
                page_table=torch.zeros((1, 1), dtype=torch.int32),
                query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
                sample_indices=torch.tensor([tokens - 1], dtype=torch.int32),
            )
            out = dec(metadata)
            if sample:
                assert out[0] is not None and out[1] is not None
                assert torch.equal(out[1], out[0] * 2.0)
            else:
                assert out == (None, None, None, None)

        kv_writes[sample] = {i: (k_caches[i].clone(), v_caches[i].clone()) for i in range(n_layers)}
        last_idx = n_layers - 1
        if sample:
            assert (last_idx, "attention") in calls and (last_idx, "o_proj") in calls and (last_idx, "mlp") in calls
        else:
            for idx in range(last_idx):
                assert (idx, "kv_write") in calls and (idx, "attention") in calls and (idx, "mlp") in calls
            assert (last_idx, "input_norm") in calls and (last_idx, "qkv") in calls and (last_idx, "kv_write") in calls
            assert (last_idx, "attention") not in calls
            assert (last_idx, "o_proj") not in calls
            assert (last_idx, "post_norm") not in calls
            assert (last_idx, "mlp") not in calls

    # Every layer's committed KV cache (including the final layer across both chunks) must be bit-identical.
    for idx in range(n_layers):
        assert torch.equal(kv_writes[False][idx][0], kv_writes[True][idx][0])
        assert torch.equal(kv_writes[False][idx][1], kv_writes[True][idx][1])


@pytest.mark.parametrize("quantized", [False, True])
def test_dots_ocr_model_weights_batches_flushes_and_matches_fields(monkeypatch, quantized):
    from hyperflare_recipes.recipes.dots_ocr import weights as dots_weights

    nl, n_v = 2, 2
    h_dim, i_dim, n_heads, n_kv, head_dim, vocab = 32, 64, 2, 2, 16, 48
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    v_dim, v_inter, m_dim = 24, 48, 96
    gen = torch.Generator().manual_seed(2026 if not quantized else 2027)

    def rand(shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    sources: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": rand((vocab, h_dim)),
        "model.norm.weight": rand((h_dim,)),
        "lm_head.weight": rand((vocab, h_dim)),
    }
    for i in range(nl):
        p = f"model.layers.{i}"
        sources[f"{p}.input_layernorm.weight"] = rand((h_dim,))
        sources[f"{p}.post_attention_layernorm.weight"] = rand((h_dim,))
        sources[f"{p}.self_attn.q_proj.weight"] = rand((q_dim, h_dim))
        sources[f"{p}.self_attn.k_proj.weight"] = rand((kv_dim, h_dim))
        sources[f"{p}.self_attn.v_proj.weight"] = rand((kv_dim, h_dim))
        sources[f"{p}.self_attn.q_proj.bias"] = rand((q_dim,))
        sources[f"{p}.self_attn.k_proj.bias"] = rand((kv_dim,))
        sources[f"{p}.self_attn.v_proj.bias"] = rand((kv_dim,))
        sources[f"{p}.self_attn.o_proj.weight"] = rand((h_dim, h_dim))
        sources[f"{p}.mlp.gate_proj.weight"] = rand((i_dim, h_dim))
        sources[f"{p}.mlp.up_proj.weight"] = rand((i_dim, h_dim))
        sources[f"{p}.mlp.down_proj.weight"] = rand((h_dim, i_dim))
    sources["vision_tower.patch_embed.patchifier.proj.weight"] = rand((v_dim, 3, 2, 2))
    sources["vision_tower.patch_embed.patchifier.proj.bias"] = rand((v_dim,))
    sources["vision_tower.patch_embed.patchifier.norm.weight"] = rand((v_dim,))
    for i in range(n_v):
        p = f"vision_tower.blocks.{i}"
        sources[f"{p}.norm1.weight"] = rand((v_dim,))
        sources[f"{p}.norm2.weight"] = rand((v_dim,))
        sources[f"{p}.attn.qkv.weight"] = rand((3 * v_dim, v_dim))
        sources[f"{p}.attn.proj.weight"] = rand((v_dim, v_dim))
        sources[f"{p}.mlp.fc1.weight"] = rand((v_inter, v_dim))
        sources[f"{p}.mlp.fc3.weight"] = rand((v_inter, v_dim))
        sources[f"{p}.mlp.fc2.weight"] = rand((v_dim, v_inter))
    sources["vision_tower.post_trunk_norm.weight"] = rand((v_dim,))
    sources["vision_tower.merger.ln_q.weight"] = rand((v_dim,))
    sources["vision_tower.merger.ln_q.bias"] = rand((v_dim,))
    sources["vision_tower.merger.mlp.0.weight"] = rand((m_dim, m_dim))
    sources["vision_tower.merger.mlp.0.bias"] = rand((m_dim,))
    sources["vision_tower.merger.mlp.2.weight"] = rand((h_dim, m_dim))
    sources["vision_tower.merger.mlp.2.bias"] = rand((h_dim,))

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

    monkeypatch.setattr(dots_weights, "DirectWeightLoader", _RecordingLoader)
    monkeypatch.setattr(dots_weights, "persistent_empty", lambda shape, **kw: torch.empty(shape, **kw))
    monkeypatch.setattr(dots_weights, "persistent_cat", lambda tensors, dim=0: torch.cat(list(tensors), dim=dim))
    monkeypatch.setattr(dots_weights, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: 0)

    def _fake_quantize_linear(tensor: torch.Tensor):
        return ("mxfp8", tensor.clone())

    def _fake_quantize_rows(mat: torch.Tensor, *, retain_scale_rows: bool = True):
        del retain_scale_rows
        rows, cols = mat.shape
        return SimpleNamespace(
            values=mat.to(torch.float8_e4m3fn),
            scale_rows=torch.full((rows, cols // 32), 7, dtype=torch.uint8),
            scale_mma=torch.full((rows, cols // 32), 9, dtype=torch.uint8),
        )

    monkeypatch.setattr(dots_weights, "quantize_bf16_linear_as_mxfp8", _fake_quantize_linear)
    monkeypatch.setattr(dots_weights, "quantize_mxfp8_rows_torch", _fake_quantize_rows)
    monkeypatch.setattr(dots_weights.mxfp8, "dense_rows_storage_shapes", lambda m, k: ((m, k), (m, k // 32), (m, k // 32)))
    monkeypatch.setattr(dots_weights.mxfp8, "dense_scale_storage", lambda t: t)
    monkeypatch.setattr(dots_weights.mxfp8, "dense_rows_from_bases", lambda v, sr, sm: (v, sr, sm))
    monkeypatch.setattr(dots_weights, "MXFP8LinearWeight", lambda view, k, kp, m: ("mx_slice", view, k, kp, m))

    cfg = DotsOCRConfig(
        text={
            "hidden_size": h_dim,
            "intermediate_size": i_dim,
            "num_hidden_layers": nl,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
        },
        vision={"num_hidden_layers": n_v},
        online_mxfp8=quantized,
        mxfp8_vision=quantized,
        mxfp8_head=quantized,
    )
    loaded = dots_weights.ModelWeights.load(object(), cfg, torch.device("cpu"), vision=True)

    assert flushes_by_label == [
        ("Load Dots.OCR LLM weights", 1 + nl),
        ("Load Dots.OCR vision weights", 1 + n_v),
    ]
    assert set(temp_flags) == set(sources)
    assert temp_flags["model.embed_tokens.weight"] is False
    assert temp_flags["model.norm.weight"] is False
    assert temp_flags["lm_head.weight"] is quantized
    assert torch.equal(loaded.embedding, sources["model.embed_tokens.weight"])
    assert torch.equal(loaded.norm, sources["model.norm.weight"])
    if quantized:
        assert loaded.head[0] == "mxfp8" and torch.equal(loaded.head[1], sources["lm_head.weight"])
        assert loaded.stacked_mxfp8 is not None
    else:
        assert torch.equal(loaded.head, sources["lm_head.weight"])
        assert loaded.stacked_mxfp8 is None

    for i, layer in enumerate(loaded.layers):
        p = f"model.layers.{i}"
        assert torch.equal(layer.input_norm, sources[f"{p}.input_layernorm.weight"])
        assert torch.equal(layer.post_attention_norm, sources[f"{p}.post_attention_layernorm.weight"])
        expected_qkv = torch.cat(
            (sources[f"{p}.self_attn.q_proj.weight"], sources[f"{p}.self_attn.k_proj.weight"], sources[f"{p}.self_attn.v_proj.weight"]),
            dim=0,
        )
        expected_bias = torch.cat(
            (sources[f"{p}.self_attn.q_proj.bias"], sources[f"{p}.self_attn.k_proj.bias"], sources[f"{p}.self_attn.v_proj.bias"]),
            dim=0,
        )
        expected_gu = torch.cat((sources[f"{p}.mlp.gate_proj.weight"], sources[f"{p}.mlp.up_proj.weight"]), dim=0)
        assert torch.equal(layer.qkv_bias, expected_bias)
        if quantized:
            assert temp_flags[f"{p}.input_layernorm.weight"] is True
            assert temp_flags[f"{p}.self_attn.o_proj.weight"] is True
            assert torch.equal(layer.qkv[1][0], expected_qkv.to(torch.float8_e4m3fn))
            assert torch.equal(layer.output[1][0], sources[f"{p}.self_attn.o_proj.weight"].to(torch.float8_e4m3fn))
            assert torch.equal(layer.mlp.gate_up[1][0], expected_gu.to(torch.float8_e4m3fn))
            assert torch.equal(layer.mlp.down[1][0], sources[f"{p}.mlp.down_proj.weight"].to(torch.float8_e4m3fn))
            assert torch.equal(loaded.stacked_mxfp8.norm1_all[i], sources[f"{p}.input_layernorm.weight"])
            assert torch.equal(loaded.stacked_mxfp8.norm2_all[i], sources[f"{p}.post_attention_layernorm.weight"])
            assert torch.equal(loaded.stacked_mxfp8.b_qkv_all[i], expected_bias)
        else:
            assert temp_flags[f"{p}.input_layernorm.weight"] is False
            assert temp_flags[f"{p}.self_attn.o_proj.weight"] is False
            assert temp_flags[f"{p}.mlp.down_proj.weight"] is False
            assert temp_flags[f"{p}.self_attn.q_proj.weight"] is True
            assert torch.equal(layer.qkv, expected_qkv)
            assert torch.equal(layer.output, sources[f"{p}.self_attn.o_proj.weight"])
            assert torch.equal(layer.mlp.gate_up, expected_gu)
            assert torch.equal(layer.mlp.down, sources[f"{p}.mlp.down_proj.weight"])

    vw = loaded.vision
    assert vw is not None
    assert torch.equal(vw.patch_weight, sources["vision_tower.patch_embed.patchifier.proj.weight"].flatten(1))
    assert torch.equal(vw.patch_bias, sources["vision_tower.patch_embed.patchifier.proj.bias"])
    assert torch.equal(vw.patch_norm, sources["vision_tower.patch_embed.patchifier.norm.weight"])
    assert torch.equal(vw.post_trunk_norm, sources["vision_tower.post_trunk_norm.weight"])
    assert torch.equal(vw.merger_ln_weight, sources["vision_tower.merger.ln_q.weight"])
    assert torch.equal(vw.merger_ln_bias, sources["vision_tower.merger.ln_q.bias"])
    assert torch.equal(vw.merger_fc0_weight, sources["vision_tower.merger.mlp.0.weight"])
    assert torch.equal(vw.merger_fc0_bias, sources["vision_tower.merger.mlp.0.bias"])
    assert torch.equal(vw.merger_fc2_weight, sources["vision_tower.merger.mlp.2.weight"])
    assert torch.equal(vw.merger_fc2_bias, sources["vision_tower.merger.mlp.2.bias"])
    for i, blk in enumerate(vw.layers):
        p = f"vision_tower.blocks.{i}"
        assert temp_flags[f"{p}.norm1.weight"] is False
        assert temp_flags[f"{p}.norm2.weight"] is False
        assert temp_flags[f"{p}.attn.qkv.weight"] is quantized
        assert temp_flags[f"{p}.mlp.fc1.weight"] is True
        assert torch.equal(blk.norm1, sources[f"{p}.norm1.weight"])
        assert torch.equal(blk.norm2, sources[f"{p}.norm2.weight"])
        expected_fc13 = torch.cat((sources[f"{p}.mlp.fc1.weight"], sources[f"{p}.mlp.fc3.weight"]), dim=0)
        if quantized:
            assert blk.qkv[0] == "mxfp8" and torch.equal(blk.qkv[1], sources[f"{p}.attn.qkv.weight"])
            assert blk.proj[0] == "mxfp8" and torch.equal(blk.proj[1], sources[f"{p}.attn.proj.weight"])
            assert blk.mlp.gate_up[0] == "mxfp8" and torch.equal(blk.mlp.gate_up[1], expected_fc13)
            assert blk.mlp.down[0] == "mxfp8" and torch.equal(blk.mlp.down[1], sources[f"{p}.mlp.fc2.weight"])
        else:
            assert torch.equal(blk.qkv, sources[f"{p}.attn.qkv.weight"])
            assert torch.equal(blk.proj, sources[f"{p}.attn.proj.weight"])
            assert torch.equal(blk.mlp.gate_up, expected_fc13)
            assert torch.equal(blk.mlp.down, sources[f"{p}.mlp.fc2.weight"])
