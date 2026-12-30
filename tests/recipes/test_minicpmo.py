# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CLI, config, memory-planning, contract, weight-declaration, and chat-template tests for MiniCPM-o 5.5."""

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

from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.minicpmo.config import (
    ARCHITECTURE,
    MODEL_ID,
    ModelConfig,
    PAGE_TOKENS,
    REVISION,
    kv_page_bytes,
    state_row_bytes,
)
from hyperflare_recipes.recipes.minicpmo.recipe import (
    BF16_IMAGE_STATE_ROW_BYTES,
    BF16_PAGE_BYTES,
    BF16_STATE_ROW_BYTES,
    FP8_IMAGE_STATE_ROW_BYTES,
    FP8_PAGE_BYTES,
    FP8_STATE_ROW_BYTES,
    LLM_DEVICE_BYTES,
    NVFP4_EXPERTS_SAVED_BYTES,
    ONLINE_MXFP8_DEVICE_BYTES,
    RECIPE,
    STORED_BYTES,
    _estimate_llm_device_bytes,
    _online_mxfp8_device_bytes,
)
from ignition import planning

REPO_ROOT = Path(__file__).resolve().parents[2]
FLARE_CACHE_HUB = Path.home() / ".cache/huggingface/hub"


def _snapshot_or_skip() -> Path:
    hub = Path(os.environ.get("HF_HUB_CACHE", str(FLARE_CACHE_HUB)))
    model = resolve("minicpm-o-5.5")
    snap = model.snapshot(hub)
    if not (snap / "config.json").is_file():
        pytest.skip("openbmb/MiniCPM-o-5_5 snapshot is not cached locally")
    return snap


def _synthetic_raw_config() -> dict:
    return {
        "architectures": [ARCHITECTURE],
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "attention_bias": False,
        "attn_output_gate": True,
        "bos_token_id": 248045,
        "eos_token_id": 248046,
        "pad_token_id": 248044,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "max_position_embeddings": 262144,
        "mlp_only_layers": [],
        "moe_intermediate_size": 512,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "shared_expert_intermediate_size": 512,
        "tie_word_embeddings": False,
        "vocab_size": 248168,
    }


def test_offline_cli_help_imports_zero_gpu_or_ml_libraries():
    script = """
import contextlib
import io
import sys
from ignition.cli import main
from hyperflare_recipes.recipes import recipes, resolve

resolved = resolve("minicpm-o-5.5")
assert resolved.recipe.name == "minicpmo"
assert resolved.checkpoint.repository == "openbmb/MiniCPM-o-5_5"
with contextlib.redirect_stdout(io.StringIO()) as buf:
    try:
        main(["export", "minicpm-o-5.5", "--help"], recipes=recipes())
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
    assert cfg.vocabulary == 248168
    assert cfg.num_experts == 256
    assert cfg.top_k == 8
    assert cfg.moe_intermediate == 512
    assert cfg.shared_intermediate == 512
    assert cfg.gdn_conv_dim == 8192
    assert cfg.tie_word_embeddings is False
    assert _estimate_llm_device_bytes(cfg) == LLM_DEVICE_BYTES
    assert _online_mxfp8_device_bytes(cfg, LLM_DEVICE_BYTES) == ONLINE_MXFP8_DEVICE_BYTES
    assert kv_page_bytes(cfg, kv_cache_dtype="fp8") == FP8_PAGE_BYTES
    assert kv_page_bytes(cfg, kv_cache_dtype="bf16") == BF16_PAGE_BYTES
    assert state_row_bytes(cfg, kv_cache_dtype="fp8") == FP8_STATE_ROW_BYTES
    assert state_row_bytes(cfg, kv_cache_dtype="bf16") == BF16_STATE_ROW_BYTES

    with pytest.raises(ValueError, match="architectures"):
        ModelConfig.from_dict({**raw, "architectures": ["Qwen3_5MoeForCausalLM"]})
    with pytest.raises(ValueError, match="power of two"):
        ModelConfig.from_dict({**raw, "num_experts": 192})
    with pytest.raises(ValueError, match="KV cache dtype"):
        ModelConfig.from_dict(raw, kv_cache_dtype="nvfp4")


def test_pool_meta_layouts_and_96gb_planning():
    import torch
    from hyperflare_recipes.recipes.minicpmo.pool import ContinuationPool

    raw = _synthetic_raw_config()
    for dtype_name, expected_row, expected_page, expected_torch_dtype in (
        ("fp8", FP8_STATE_ROW_BYTES, FP8_PAGE_BYTES, torch.float8_e4m3fn),
        ("bf16", BF16_STATE_ROW_BYTES, BF16_PAGE_BYTES, torch.bfloat16),
    ):
        cfg = ModelConfig.from_dict(raw, kv_cache_dtype=dtype_name)
        pool = ContinuationPool.for_model(cfg, 3, 4, "meta")
        assert pool.layout.row_bytes == expected_row
        assert sum(plane[0].nbytes for plane in pool.pages.values()) == expected_page
        for index, kind in enumerate(cfg.layers):
            if kind == "full_attention":
                k_view, v_view = pool.attention(index, cfg)
                assert k_view.dtype == expected_torch_dtype and v_view.dtype == expected_torch_dtype
                assert k_view.shape == (4, PAGE_TOKENS, 2, 256)

    model = resolve("minicpm-o-5.5")
    gpu = (planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0)),)
    fp8_plan = planning.fit(model.recipe, model.checkpoint, gpu, parameters=RECIPE.parameters, reserve_bytes=0)
    assert fp8_plan.fits
    assert fp8_plan.weights_bytes == LLM_DEVICE_BYTES
    assert fp8_plan.costs.state_row_bytes == FP8_IMAGE_STATE_ROW_BYTES
    assert fp8_plan.costs.page_bytes == FP8_PAGE_BYTES

    lmonly_params = replace(
        RECIPE.parameters,
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
    )
    lmonly_plan = planning.fit(model.recipe, model.checkpoint, gpu, parameters=lmonly_params, reserve_bytes=0)
    assert lmonly_plan.fits
    assert lmonly_plan.costs.state_row_bytes == FP8_STATE_ROW_BYTES
    assert fp8_plan.costs.graph_bytes > lmonly_plan.costs.graph_bytes
    assert lmonly_plan.pages > fp8_plan.pages

    bf16_params = replace(
        RECIPE.parameters,
        kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="bf16"),
    )
    bf16_plan = planning.fit(model.recipe, model.checkpoint, gpu, parameters=bf16_params, reserve_bytes=0)
    assert bf16_plan.fits
    assert bf16_plan.costs.state_row_bytes == BF16_IMAGE_STATE_ROW_BYTES
    assert bf16_plan.costs.page_bytes == BF16_PAGE_BYTES

    mxfp8_params = replace(
        RECIPE.parameters,
        online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True),
    )
    mxfp8_plan = planning.fit(model.recipe, model.checkpoint, gpu, parameters=mxfp8_params, reserve_bytes=0)
    assert mxfp8_plan.fits
    assert mxfp8_plan.weights_bytes == ONLINE_MXFP8_DEVICE_BYTES

    gpu_32gb = (planning.Gpu(0, "NVIDIA GeForce RTX 5090", "GPU-0", 32 << 30, 31 << 30, (12, 0)),)
    bf16_32gb = planning.fit(model.recipe, model.checkpoint, gpu_32gb, parameters=RECIPE.parameters, reserve_bytes=0)
    assert not bf16_32gb.fits
    nvfp4_mxfp8_params = replace(
        mxfp8_params,
        expert_quantization="nvfp4",
    )
    nvfp4_32gb = planning.fit(model.recipe, model.checkpoint, gpu_32gb, parameters=nvfp4_mxfp8_params, reserve_bytes=0)
    assert nvfp4_32gb.fits
    assert nvfp4_32gb.weights_bytes == ONLINE_MXFP8_DEVICE_BYTES - NVFP4_EXPERTS_SAVED_BYTES
    assert nvfp4_32gb.pages >= 64


def test_cached_checkpoint_bytes_and_eos_ids():
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.recipes.minicpmo.frontend import resolve_eos_token_ids, runtime_assets

    snap = _snapshot_or_skip()
    manifest = inspect_indexed_checkpoint(snap)
    assert sum(t.nbytes for t in manifest.tensors.values()) == STORED_BYTES
    assert sum(t.nbytes for n, t in manifest.tensors.items() if n.startswith("llm.")) == LLM_DEVICE_BYTES

    cfg = ModelConfig.load(snap)
    assert resolve_eos_token_ids(snap, cfg) == [248046, 248044, 248101]
    assets = runtime_assets(snap)
    assert set(assets) == {"tokenizer", "chat_template"}
    assert assets["chat_template"]["sha256"] == "a9ffa477e9a4bfeb325609e9cd7dd2d2b0b60f9d0788d96617434ffade7aa7b5"


def test_weight_declarations_group_per_layer_with_zero_unavailable_views():
    import torch
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.minicpmo.bootstrap import _declared_weight_aliases, _declared_weight_roots
    from hyperflare_recipes.recipes.minicpmo.moe import BF16ExpertWeights, MiniCPMMoeWeights
    from ignition.preparation.rebuild_manifest import (
        declare_weights,
        declared_views,
        rebuild_weights_metadata,
        weight_payload_declaration,
    )

    class FakeLayer(torch.nn.Module):
        def __init__(self, val: float):
            super().__init__()
            self.input_layernorm = torch.nn.Parameter(torch.full((4,), val), requires_grad=False)
            self.mlp = None

    tree = torch.nn.Module()
    tree.embed_tokens = torch.nn.Module()
    tree.embed_tokens.weight = torch.nn.Parameter(torch.zeros((8, 4)), requires_grad=False)
    tree.norm = torch.nn.Parameter(torch.zeros((4,)), requires_grad=False)
    tree.layers = torch.nn.ModuleList([FakeLayer(1.0), FakeLayer(2.0)])

    def make_moe(val: float) -> MiniCPMMoeWeights:
        return MiniCPMMoeWeights(
            router=torch.full((4, 4), val),
            shared_gate=torch.full((1, 4), val),
            shared=MLPWeights(gate_up=torch.full((4, 4), val), down=torch.full((4, 2), val)),
            experts=BF16ExpertWeights(gate_up=torch.full((4, 4, 4), val), down=torch.full((4, 4, 2), val)),
        )

    weights = SimpleNamespace(
        tree=tree,
        head=torch.zeros((8, 4)),
        projections={
            "layers.0.linear_attn.in_proj_ba": torch.ones((4, 4)),
            "layers.1.self_attn.q_proj": torch.full((4, 4), 2.0),
        },
        moe_layers=(make_moe(1.0), make_moe(2.0)),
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
    from hyperflare_recipes.recipes.minicpmo.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.minicpmo.contract import VOCABULARY, prepare as prepare_contract
    from hyperflare_recipes.recipes.minicpmo.pool import ContinuationPool
    from ignition.components.capacity import batch_capacities, prefill_capacities
    from ignition.components.completion import CompletionOutputs
    from ignition.components.sampling import AdmissionBuffers
    from ignition.components.state_transfer import StateCommands
    from ignition.preparation import contract as c
    from ignition.preparation.execution import GraphSignature, PreparedExecution

    params = replace(
        RECIPE.parameters,
        kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype=kv_cache_dtype),
    )
    prep_cfg = PreparationConfig(parameters=params)
    small_raw = {
        **_synthetic_raw_config(),
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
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

    def add_sig(kind: str, batch: int, width: int):
        fields = [
            f
            for f in c.text_inputs(kind)
            if f in buffers
            and f not in ("prefill_positions", "vision_token_indices", "vision_feature_slot", "vision_left", "vision_right", "language_indices", "audio_feature_slots")
        ]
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


def test_annotated_chat_template_merges_tool_turns_and_matches_helios_frontend(tmp_path):
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import _compile_jinja_template
    import ignition
    from hyperflare_recipes.recipes.minicpmo.frontend import chat_template_asset

    snap = _snapshot_or_skip()
    raw_template = (snap / "chat_template.jinja").read_text(encoding="utf-8")
    annotated = chat_template_asset(snap)["text"]
    marker = "\0message-position\0"
    plain_compiled = _compile_jinja_template(raw_template)
    marked_compiled = _compile_jinja_template(annotated.replace("{%- mark -%}", "{{- message_position() -}}"))
    tokenizer = Tokenizer.from_file(str(snap / "tokenizer.json"))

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
            "thinking_enabled",
            [{"role": "user", "content": "Compute 17*23."}],
            {"add_generation_prompt": True, "enable_thinking": True},
        ),
        (
            "merged_consecutive_tool_turns",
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
        rendered = plain_compiled.render(messages=messages, **options)
        marked = marked_compiled.render(messages=messages, **options, message_position=lambda: marker)
        chunks = marked.split(marker)
        assert "".join(chunks) == rendered
        # Every boundary mark must sit immediately after a closed <|im_end|>\n frame.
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

    # Also verify exact agreement with Helios's Rust frontend engine when available.
    import shutil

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


def test_minicpmo_adjust_weights_bytes_preserves_zero_nvfp4_savings():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.minicpmo.recipe import MiniCPMOParameters, RECIPE
    from ignition.parameters import ParameterContext

    params = MiniCPMOParameters(expert_quantization="nvfp4")
    zero_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=SimpleNamespace(expert_nvfp4_saved_bytes=0),
    )
    assert params.adjust_weights_bytes(10_000_000, zero_ctx) == 10_000_000

