# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CLI, config, memory-planning, contract, weight-declaration, and chat-template tests for MiniCPM5-15B-A2.5B."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.minicpm5_moe.config import (
    ARCHITECTURE,
    MODEL_ID,
    ModelConfig,
    PAGE_TOKENS,
    REVISION,
    kv_page_bytes,
    state_row_bytes,
)
from hyperflare_recipes.recipes.minicpm5_moe.recipe import (
    BF16_PAGE_BYTES,
    BF16_STATE_ROW_BYTES,
    DEVICE_BYTES,
    FP8_PAGE_BYTES,
    FP8_STATE_ROW_BYTES,
    NVFP4_EXPERTS_SAVED_BYTES,
    ONLINE_MXFP8_DEVICE_BYTES,
    RECIPE,
    STORED_BYTES,
    _estimate_device_bytes,
    _expert_nvfp4_savings,
    _online_mxfp8_device_bytes,
)
from ignition import planning

REPO_ROOT = Path(__file__).resolve().parents[2]
FLARE_CACHE_HUB = Path.home() / ".cache/huggingface/hub"


def _snapshot_or_skip() -> Path:
    hub = Path(os.environ.get("HF_HUB_CACHE", str(FLARE_CACHE_HUB)))
    model = resolve("minicpm5-15b-a2.5b")
    snap = model.snapshot(hub)
    if not (snap / "config.json").is_file():
        pytest.skip("openbmb/MiniCPM5-15B-A2.5B snapshot is not cached locally")
    return snap


def _synthetic_raw_config() -> dict:
    return {
        "architectures": [ARCHITECTURE],
        "model_type": "minicpm5_moe",
        "attention_bias": False,
        "bos_token_id": 0,
        "eos_token_id": [1, 130073],
        "pad_token_id": 1,
        "first_k_dense_replace": 1,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "max_position_embeddings": 524288,
        "mlp_layer_types": ["dense", *(["sparse"] * 27)],
        "moe_intermediate_size": 512,
        "n_group": 1,
        "n_routed_experts": 160,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 32,
        "num_experts_per_tok": 16,
        "num_hidden_layers": 28,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5_000_000.0,
        "routed_scaling_factor": 3.66,
        "tie_word_embeddings": False,
        "topk_group": 1,
        "use_gated_attention": True,
        "vocab_size": 130560,
    }


def test_offline_cli_help_imports_zero_gpu_or_ml_libraries():
    script = """
import contextlib
import io
import sys
from ignition.cli import main
from hyperflare_recipes.recipes import recipes, resolve

resolved = resolve("minicpm5-15b-a2.5b")
assert resolved.recipe.name == "minicpm5_moe"
assert resolved.checkpoint.repository == "openbmb/MiniCPM5-15B-A2.5B"
assert resolved.checkpoint.revision == "060a32668a2363f99451509bac436c103e7c5268"
with contextlib.redirect_stdout(io.StringIO()) as buf:
    try:
        main(["export", "minicpm5-15b-a2.5b", "--help"], recipes=recipes())
    except SystemExit as exc:
        assert exc.code == 0
out = " ".join(buf.getvalue().split())
assert "--kv-cache-dtype DTYPE" in out and "choices: fp8, bf16; default: fp8" in out
assert "--online-mxfp8" in out
assert "--expert-quantization" in out
assert "--packed-prefill" in out
assert not {"torch", "transformers", "flare_heliopause", "huggingface_hub", "pynvml"} & set(sys.modules)
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(REPO_ROOT)}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_config_validation_and_cost_formulas():
    raw = _synthetic_raw_config()
    cfg = ModelConfig.from_dict(raw)
    assert cfg.hidden == 2048
    assert cfg.vocabulary == 130560
    assert cfg.num_layers == 28
    assert cfg.num_experts == 160  # non-power-of-two routed experts supported directly
    assert cfg.top_k == 16
    assert cfg.intermediate_size == 8192
    assert cfg.moe_intermediate == 512
    assert cfg.shared_intermediate == 512
    assert cfg.mlp_layer_types == ("dense", *(["sparse"] * 27))
    assert cfg.tie_word_embeddings is False
    assert _estimate_device_bytes(cfg) == DEVICE_BYTES == STORED_BYTES
    assert _online_mxfp8_device_bytes(cfg, DEVICE_BYTES) == ONLINE_MXFP8_DEVICE_BYTES
    assert _expert_nvfp4_savings(cfg) == NVFP4_EXPERTS_SAVED_BYTES
    assert kv_page_bytes(cfg, kv_cache_dtype="fp8") == FP8_PAGE_BYTES
    assert kv_page_bytes(cfg, kv_cache_dtype="bf16") == BF16_PAGE_BYTES
    assert state_row_bytes(cfg, kv_cache_dtype="fp8") == FP8_STATE_ROW_BYTES
    assert state_row_bytes(cfg, kv_cache_dtype="bf16") == BF16_STATE_ROW_BYTES

    with pytest.raises(ValueError, match="architectures"):
        ModelConfig.from_dict({**raw, "architectures": ["Qwen3_5MoeForCausalLM"]})
    with pytest.raises(ValueError, match="use_gated_attention"):
        ModelConfig.from_dict({**raw, "use_gated_attention": False})
    with pytest.raises(ValueError, match="KV cache dtype"):
        ModelConfig.from_dict(raw, kv_cache_dtype="nvfp4")


def test_pool_meta_layouts_and_96gb_32gb_16gb_planning():
    import torch
    from hyperflare_recipes.recipes.minicpm5_moe.pool import ContinuationPool

    raw = _synthetic_raw_config()
    for dtype_name, expected_row, expected_page, expected_torch_dtype in (
        ("fp8", FP8_STATE_ROW_BYTES, FP8_PAGE_BYTES, torch.float8_e4m3fn),
        ("bf16", BF16_STATE_ROW_BYTES, BF16_PAGE_BYTES, torch.bfloat16),
    ):
        cfg = ModelConfig.from_dict(raw, kv_cache_dtype=dtype_name)
        pool = ContinuationPool.for_model(cfg, 3, 4, "meta")
        assert pool.layout.row_bytes == expected_row
        assert sum(plane[0].nbytes for plane in pool.pages.values()) == expected_page
        for index in range(cfg.num_layers):
            k_view, v_view = pool.attention(index, cfg)
            assert k_view.dtype == expected_torch_dtype and v_view.dtype == expected_torch_dtype
            assert k_view.shape == (4, PAGE_TOKENS, 2, 128)

    model = resolve("minicpm5-15b-a2.5b")
    gpu_96gb = (planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0)),)
    fp8_plan = planning.fit(model.recipe, model.checkpoint, gpu_96gb, parameters=RECIPE.parameters, reserve_bytes=0)
    assert fp8_plan.fits
    assert fp8_plan.weights_bytes == DEVICE_BYTES
    assert fp8_plan.costs.state_row_bytes == FP8_STATE_ROW_BYTES
    assert fp8_plan.costs.page_bytes == FP8_PAGE_BYTES

    gpu_48gb = (planning.Gpu(0, "NVIDIA RTX 6000 Ada", "GPU-0", 48 << 30, 47 << 30, (12, 0)),)
    bf16_48gb = planning.fit(model.recipe, model.checkpoint, gpu_48gb, parameters=RECIPE.parameters, reserve_bytes=0)
    assert bf16_48gb.fits

    gpu_32gb = (planning.Gpu(0, "NVIDIA GeForce RTX 5090", "GPU-0", 32 << 30, 31 << 30, (12, 0)),)
    bf16_32gb = planning.fit(model.recipe, model.checkpoint, gpu_32gb, parameters=RECIPE.parameters, reserve_bytes=0)
    assert not bf16_32gb.fits
    nvfp4_32gb = planning.fit(
        model.recipe,
        model.checkpoint,
        gpu_32gb,
        parameters=replace(RECIPE.parameters, expert_quantization="nvfp4"),
        reserve_bytes=0,
    )
    assert nvfp4_32gb.fits

    gpu_16gb = (planning.Gpu(0, "NVIDIA GeForce RTX 5070 Ti", "GPU-0", 16 << 30, 15 << 30, (12, 0)),)
    bf16_16gb = planning.fit(model.recipe, model.checkpoint, gpu_16gb, parameters=RECIPE.parameters, reserve_bytes=0)
    assert not bf16_16gb.fits

    compact_params = replace(
        RECIPE.parameters,
        online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True),
        expert_quantization="nvfp4",
    )
    compact_16gb = planning.fit(model.recipe, model.checkpoint, gpu_16gb, parameters=compact_params, reserve_bytes=0)
    assert compact_16gb.fits
    assert compact_16gb.weights_bytes == ONLINE_MXFP8_DEVICE_BYTES - NVFP4_EXPERTS_SAVED_BYTES
    assert compact_16gb.pages >= 512


def test_cached_checkpoint_bytes_and_eos_ids():
    from hyperflare_recipes.recipes.minicpm5_moe.frontend import resolve_eos_token_ids, runtime_assets
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    snap = _snapshot_or_skip()
    manifest = inspect_indexed_checkpoint(snap)
    assert sum(t.nbytes for t in manifest.tensors.values()) == STORED_BYTES == DEVICE_BYTES

    cfg = ModelConfig.load(snap)
    assert resolve_eos_token_ids(snap, cfg) == [1, 130073]
    assets = runtime_assets(snap)
    assert set(assets) == {"tokenizer", "chat_template"}
    assert assets["chat_template"]["sha256"] == "a87a73b02450a654f0601a1df35f4e4702aaddcb032928fcb88f6c72051e917b"


def test_weight_declarations_group_per_layer_with_zero_unavailable_views():
    import torch
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.minicpm5_moe.bootstrap import _declared_weight_aliases, _declared_weight_roots
    from hyperflare_recipes.recipes.minicpm5_moe.moe import BF16ExpertWeights, MiniCPM5MoeWeights
    from hyperflare_recipes.recipes.minicpm5_moe.weights import LayerNormWeights
    from ignition.preparation.rebuild_manifest import (
        declare_weights,
        declared_views,
        rebuild_weights_metadata,
        weight_payload_declaration,
    )

    embed = torch.nn.Embedding(8, 4)
    dense_ffn = MLPWeights(gate_up=torch.ones((8, 4)), down=torch.ones((4, 4)))
    sparse_ffn = MiniCPM5MoeWeights(
        router=torch.full((6, 4), 2.0),
        correction=torch.zeros((6,), dtype=torch.float32),
        shared=MLPWeights(gate_up=torch.full((4, 4), 2.0), down=torch.full((4, 2), 2.0)),
        experts=BF16ExpertWeights(gate_up=torch.full((6, 4, 4), 2.0), down=torch.full((6, 4, 2), 2.0)),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(num_layers=2),
        embed_tokens=embed,
        norm=torch.ones((4,)),
        head=torch.zeros((8, 4)),
        layer_norms=(
            LayerNormWeights(input_norm=torch.ones((4,)), post_attention_norm=torch.ones((4,))),
            LayerNormWeights(input_norm=torch.full((4,), 2.0), post_attention_norm=torch.full((4,), 2.0)),
        ),
        projections={
            "layers.0.self_attn.q_proj": torch.ones((8, 4)),
            "layers.0.self_attn.k_proj": torch.ones((4, 4)),
            "layers.1.self_attn.qgkv_proj": torch.full((12, 4), 2.0),
        },
        ffn_layers=(dense_ffn, sparse_ffn),
    )
    roots, components = _declared_weight_roots(weights)
    decl = declare_weights(roots, components=components, layers=(), aliases=_declared_weight_aliases(weights))
    views = list(declared_views(decl))
    groups = {group for _n, _o, _t, group, _s in views}
    assert groups == {"misc", "layer-000", "layer-001"}
    catalog = rebuild_weights_metadata(decl)
    assert catalog["unavailable"] == []
    payload = weight_payload_declaration(decl)
    assert len(payload["views"]) == len(views)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "bf16"])
def test_model_contract_passes_native_heliopause_validation(kv_cache_dtype):
    import flare_heliopause
    import torch
    from hyperflare_recipes.components.paged_batch import BatchInputs
    from hyperflare_recipes.components.prompt_logprobs import PromptOutputs, scored_prefill_capacities
    from hyperflare_recipes.recipes.minicpm5_moe.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.minicpm5_moe.contract import VOCABULARY, prepare as prepare_contract
    from hyperflare_recipes.recipes.minicpm5_moe.pool import ContinuationPool
    from ignition.components.capacity import batch_capacities, prefill_capacities
    from ignition.components.completion import CompletionOutputs
    from ignition.components.sampling import AdmissionBuffers
    from ignition.components.state_transfer import StateCommands
    from ignition.preparation import contract as c
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.preparation.execution import GraphSignature, PreparedExecution

    params = replace(
        RECIPE.parameters,
        kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype=kv_cache_dtype),
    )
    prep_cfg = PreparationConfig(parameters=params)
    small_raw = {
        **_synthetic_raw_config(),
        "num_hidden_layers": 4,
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
    }
    model_cfg = ModelConfig.from_dict(small_raw, kv_cache_dtype=kv_cache_dtype)
    capacity = prep_cfg.decode_tokens
    pool = ContinuationPool.for_model(model_cfg, capacity * 2 + 1, 8, "cpu")
    inputs = BatchInputs.allocate(prep_cfg.prefill_chunk_size, prep_cfg.context // PAGE_TOKENS, "cpu", capacity=capacity)
    buffers = inputs.buffers()
    admission = AdmissionBuffers.allocate("cpu", vocab_size=VOCABULARY, capacity=capacity)
    buffers.update({name: getattr(admission, name) for name in admission.__dataclass_fields__})
    buffers.update(StateCommands.allocate("cpu", capacity=capacity).buffers())
    buffers.update(
        state_pool=pool.backing,
        memory_capacity=pool.memory_capacity,
        request_pending_token=torch.zeros(capacity, dtype=torch.int64),
        sampling_grammar_mask=torch.zeros((capacity, (VOCABULARY + 31) // 32), dtype=torch.int32),
        frame_index=torch.zeros(1, dtype=torch.int32),
        submission_sequence=torch.zeros(1, dtype=torch.int64),
    )
    buffers.update(CompletionOutputs.allocate((2, capacity, 17), device="cpu").buffers())
    buffers.update(PromptOutputs(prep_cfg.prefill_chunk_size, "cpu").buffers())

    signatures = {}
    strip = {
        "prefill_positions",
        "vision_token_indices",
        "vision_feature_slot",
        "vision_left",
        "vision_right",
        "language_indices",
        "audio_feature_slots",
    }

    def add_sig(kind: str, batch: int, width: int):
        fields = [f for f in c.text_inputs(kind) if f in buffers and f not in strip]
        if kind == "decode":
            fields = [f for f in fields if f != "token_ids"]
        signatures[f"{kind}-{batch}-{width}"] = GraphSignature(
            kind,
            batch,
            width,
            tuple(fields),
            speculation_enabled=None,
        )

    for b in batch_capacities(prep_cfg.max_active):
        for kind in ("init", "restore", "snapshot", "resume", "decode"):
            add_sig(kind, b, 1)
    for t in prefill_capacities(prep_cfg.prefill_chunk_size):
        add_sig("prefill", 1, t)
        add_sig("terminal_prefill", 1, t)
    for t in scored_prefill_capacities(prep_cfg.prefill_chunk_size):
        add_sig("scored_prefill", 1, t)

    contract = prepare_contract(signatures, buffers, pool, vocabulary=VOCABULARY)
    assert contract["frontend"]["tools"]["kind"] == p.XML_FUNCTION_ELEMENTS
    assert contract["cache"]["codec_layout"] is not None
    validator = getattr(flare_heliopause, "validate_prepared_contract", None)
    if validator is not None:
        bundle = PreparedExecution(
            buffers=buffers,
            signatures=signatures,
            graphs=dict.fromkeys(signatures),
            max_active=capacity,
            device=0,
            estimated_durations_ns=dict.fromkeys(signatures, 1),
        )
        bundle._validate_resources = lambda: (
            1,
            list(range(1, len(signatures) + 1)),
            [(tensor.data_ptr(), tensor.nbytes) for tensor in buffers.values()],
        )
        manifest = PreparedExecution.manifest(bundle, all_variants=True)
        validator(manifest, json.dumps(contract))


def test_annotated_chat_template_renders_xml_function_calls_and_matches_helios_frontend(tmp_path):
    import shutil
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import _compile_jinja_template
    import ignition
    from hyperflare_recipes.recipes.minicpm5_moe.frontend import chat_template_asset

    snap = _snapshot_or_skip()
    raw_template = (snap / "chat_template.jinja").read_text(encoding="utf-8")
    annotated = chat_template_asset(snap)["text"]
    marker = "\0message-position\0"
    plain_compiled = _compile_jinja_template(raw_template)
    marked_compiled = _compile_jinja_template(annotated.replace("{%- mark -%}", "{{- message_position() -}}"))
    tokenizer = Tokenizer.from_file(str(snap / "tokenizer.json"))

    for ctrl in ("<function", "</function>", "<param", "</param>", "<think>", "</think>"):
        tok_id = tokenizer.token_to_id(ctrl)
        assert tok_id is not None, f"expected single-token control {ctrl!r}"

    tool_def = {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Lookup city weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
    conversations = [
        (
            "simple_non_thinking",
            [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "2+2?"}],
            {"add_generation_prompt": True, "enable_thinking": False},
        ),
        (
            "default_thinking",
            [{"role": "user", "content": "Compute 17*23."}],
            {"add_generation_prompt": True},
        ),
        (
            "xml_function_tool_turn",
            [
                {"role": "user", "content": "Compare Paris and Tokyo weather."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": {"city": "Paris"}}},
                        {"id": "c2", "type": "function", "function": {"name": "lookup", "arguments": {"city": "Tokyo"}}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "Paris: 18C"},
                {"role": "tool", "tool_call_id": "c2", "content": "Tokyo: 22C"},
            ],
            {"add_generation_prompt": True, "tools": [tool_def]},
        ),
    ]

    cases = []
    for name, messages, options in conversations:
        rendered = plain_compiled.render(messages=messages, bos_token="<s>", eos_token="</s>", **options)
        if name == "xml_function_tool_turn":
            assert '<function name="lookup">' in rendered
            assert '<param name="city">Paris</param>' in rendered
        marked = marked_compiled.render(
            messages=messages,
            bos_token="<s>",
            eos_token="</s>",
            **options,
            message_position=lambda: marker,
        )
        chunks = marked.split(marker)
        assert "".join(chunks) == rendered
        prefix = ""
        positions = []
        for chunk in chunks[:-1]:
            prefix += chunk
            assert prefix.endswith("<|im_end|>\n"), f"mark in {name} landed inside an unclosed frame: {prefix[-40:]!r}"
            assert prefix.count("<|im_start|>") == prefix.count("<|im_end|>")
            positions.append(len(prefix))

        encoding = tokenizer.encode(rendered, add_special_tokens=False)
        prefix_ends = [0]
        for _, end in encoding.offsets:
            prefix_ends.append(max(prefix_ends[-1], end))
        suffix_starts = [len(rendered)] * (len(encoding.ids) + 1)
        for idx in range(len(encoding.ids) - 1, -1, -1):
            suffix_starts[idx] = min(suffix_starts[idx + 1], encoding.offsets[idx][0])
        boundaries = sorted(
            {
                idx
                for pos in positions
                for idx in range(1, len(encoding.ids))
                if prefix_ends[idx] <= pos <= suffix_starts[idx]
            }
        )
        cases.append(
            dict(
                name=name,
                messages=messages,
                options=options,
                rendered=rendered,
                token_ids=encoding.ids,
                message_boundaries=boundaries,
            )
        )

    manifest_path = Path(ignition.__file__).resolve().parents[1] / "helios/Cargo.toml"
    test_frontend_bin = None
    if manifest_path.is_file() and shutil.which("cargo") is not None:
        subprocess.run(
            [
                "cargo",
                "build",
                "--quiet",
                "--manifest-path",
                str(manifest_path),
                "--features",
                "frontend,test-tools",
                "--bin",
                "test_frontend",
            ],
            check=True,
        )
        target_dir = json.loads(
            subprocess.check_output(
                ["cargo", "metadata", "--format-version", "1", "--no-deps", "--manifest-path", str(manifest_path)],
                text=True,
            )
        )["target_directory"]
        test_frontend_bin = Path(target_dir) / "debug/test_frontend"
    elif (manifest_path.parent / "target/debug/test_frontend").is_file():
        test_frontend_bin = manifest_path.parent / "target/debug/test_frontend"

    if test_frontend_bin is not None:
        assets_dir = tmp_path / "assets"
        assets_dir.mkdir()
        for fname in ("tokenizer.json", "tokenizer_config.json"):
            (assets_dir / fname).symlink_to(snap / fname)
        (assets_dir / "chat_template.jinja").write_text(annotated, encoding="utf-8")
        fixture = tmp_path / "cases.json"
        fixture.write_text(
            json.dumps(
                dict(
                    cases=cases,
                    encode_cases=[],
                    decode_cases=[],
                    default_overrides=[],
                    assets={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in assets_dir.iterdir()},
                )
            ),
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(test_frontend_bin), str(assets_dir), str(fixture)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        assert json.loads(res.stdout)["cases"] == len(cases)


def test_minicpm5_moe_adjust_weights_bytes_preserves_zero_nvfp4_savings():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.minicpm5_moe.recipe import MiniCPM5MoEParameters, RECIPE
    from ignition.parameters import ParameterContext

    params = MiniCPM5MoEParameters(expert_quantization="nvfp4")
    zero_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=SimpleNamespace(expert_nvfp4_saved_bytes=0),
    )
    assert params.adjust_weights_bytes(10_000_000, zero_ctx) == 10_000_000

