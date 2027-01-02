# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU contract, planning, tokenizer, frontend, and audio-state tests for Voxtral."""

from __future__ import annotations

import base64
import json
import pickle
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

from google.protobuf.json_format import ParseDict
import jinja2
import numpy as np
import pytest
import torch

from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.components.capacity import request_capacity
from ignition.components.sampling import ERROR, RUNNING
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation import runtime_core_pb2 as wire
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import OnlineMXFP8Parameters, mxfp8_linear_bytes
from hyperflare_recipes.recipes import aliases as official_aliases, recipes as official_recipes, resolve
from hyperflare_recipes.recipes.voxtral import bootstrap as voxtral_bootstrap
from hyperflare_recipes.recipes.voxtral import contract as voxtral_contract
from hyperflare_recipes.recipes.voxtral import frontend as voxtral_frontend
from hyperflare_recipes.recipes.voxtral import pool as voxtral_pool
from hyperflare_recipes.recipes.voxtral import recipe as voxtral_recipe
from hyperflare_recipes.recipes.voxtral import tokenizer as voxtral_tokenizer
from hyperflare_recipes.recipes.voxtral.audio import VoxtralAudioFrontend
from hyperflare_recipes.recipes.voxtral.audio_state import (
    AudioInputs,
    AudioState,
    ERR_AUDIO_INPUT_INVALID,
    ERR_AUDIO_OUTPUT_NONFINITE,
    PrefillAudioInputs,
    PreparedAudioEncode,
    VoxtralPrefillValidator,
)
from hyperflare_recipes.recipes.voxtral.config import (
    AUDIO_CHANNELS,
    AUDIO_CHUNK_SAMPLES,
    AUDIO_ENCODER_HIDDEN,
    AUDIO_ENCODER_INTERMEDIATE,
    AUDIO_ENCODER_LAYERS,
    AUDIO_NUM_MEL_BINS,
    AUDIO_PROJECTOR_INPUT_DIM,
    AUDIO_SAMPLE_RATE,
    AUDIO_SOURCE_POSITIONS,
    AUDIO_TOKEN_ID,
    AUDIO_TOKENS_PER_CHUNK,
    AUDIO_TOWER_BYTES,
    BEGIN_AUDIO_TOKEN_ID,
    DEFAULT_MAX_AUDIO_CHUNKS,
    MAX_MAX_AUDIO_CHUNKS,
    PAGE_TOKENS,
    TRANSCRIBE_TOKEN_ID,
    VoxtralConfig,
    audio_chunk_count,
    audio_max_samples,
    audio_max_tokens,
    audio_token_count,
    audio_tower_bytes,
    audio_upload_bytes,
    matches_supported_audio_contract,
    online_mxfp8_device_bytes,
    online_mxfp8_linear_shapes,
)
from hyperflare_recipes.recipes.voxtral.weights import AudioEncoderWeights, ModelWeights

ROOT = Path(__file__).resolve().parents[2]


def _audio_config() -> dict:
    return {
        "model_type": "voxtral_encoder",
        "hidden_size": 1280,
        "num_hidden_layers": 32,
        "num_attention_heads": 20,
        "num_key_value_heads": 20,
        "head_dim": 64,
        "intermediate_size": 5120,
        "num_mel_bins": 128,
        "max_source_positions": 1500,
        "activation_function": "gelu",
        "scale_embedding": False,
    }


def _mini_raw_config() -> dict:
    return {
        "architectures": ["VoxtralForConditionalGeneration"],
        "model_type": "voxtral",
        "torch_dtype": "bfloat16",
        "audio_token_id": 24,
        "hidden_size": 3072,
        "vocab_size": 131072,
        "projector_hidden_act": "gelu",
        "audio_config": _audio_config(),
        "text_config": {
            "model_type": "llama",
            "hidden_size": 3072,
            "intermediate_size": 8192,
            "num_hidden_layers": 30,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-5,
            "rope_theta": 100000000.0,
            "rope_scaling": None,
            "sliding_window": None,
            "attention_bias": False,
            "mlp_bias": False,
            "max_position_embeddings": 131072,
            "vocab_size": 131072,
        },
    }


def _small_raw_config() -> dict:
    raw = _mini_raw_config()
    raw["hidden_size"] = 5120
    raw["text_config"] = {
        **raw["text_config"],
        "hidden_size": 5120,
        "intermediate_size": 32768,
        "num_hidden_layers": 40,
    }
    return raw


def _synthetic_tekken_v7_payload(*, extra_bpe_count: int = 128) -> dict:
    """Build a valid Tekken v7 JSON payload with 1000 special tokens and >130,072 BPE entries."""
    special_names = {
        0: ("<unk>", True),
        1: ("<s>", True),
        2: ("</s>", True),
        3: ("[INST]", True),
        4: ("[/INST]", True),
        5: ("[AVAILABLE_TOOLS]", True),
        6: ("[/AVAILABLE_TOOLS]", True),
        7: ("[TOOL_RESULTS]", True),
        8: ("[/TOOL_RESULTS]", True),
        9: ("[TOOL_CALLS]", True),
        10: ("[IMG]", True),
        11: ("<pad>", True),
        12: ("[IMG_BREAK]", True),
        13: ("[IMG_END]", True),
        14: ("[PREFIX]", True),
        15: ("[MIDDLE]", True),
        16: ("[SUFFIX]", True),
        17: ("[SYSTEM_PROMPT]", True),
        18: ("[/SYSTEM_PROMPT]", True),
        19: ("[TOOL_CONTENT]", True),
        20: ("<SPECIAL_20>", False),
        21: ("<SPECIAL_21>", False),
        24: ("[AUDIO]", True),
        25: ("[BEGIN_AUDIO]", True),
        27: ("<SPECIAL_27>", False),
        28: ("<SPECIAL_28>", False),
        34: ("[TRANSCRIBE]", True),
    }
    special_tokens = []
    for rank in range(1000):
        tok_str, is_ctrl = special_names.get(rank, (f"<SPECIAL_{rank}>", True))
        special_tokens.append({"rank": rank, "token_str": tok_str, "is_control": is_ctrl})

    # Ranks 0..255 are raw bytes 0x00..0xFF; add deterministic multi-byte entries up to 130,072 + extra.
    vocab = []
    seen = set()
    for byte in range(256):
        raw = bytes([byte])
        seen.add(raw)
        vocab.append({"rank": byte, "token_bytes": base64.b64encode(raw).decode("ascii")})
    # Include specific tokens needed for lang:en / lang:nl checks.
    for raw in (b"la", b"ng", b"lang", b"en", b":n", b"nl"):
        if raw not in seen:
            seen.add(raw)
            vocab.append({"rank": len(vocab), "token_bytes": base64.b64encode(raw).decode("ascii")})
    target_total = 130_072 + extra_bpe_count
    # Generate unique 2-byte and 3-byte sequences from base bytes so every merge split exists.
    b0 = 0
    while len(vocab) < target_total:
        hi = (b0 >> 8) & 0xFF
        lo = b0 & 0xFF
        raw = bytes([hi, lo]) if b0 < 65536 else bytes([(b0 >> 16) & 0xFF, hi, lo])
        b0 += 1
        if raw not in seen:
            seen.add(raw)
            vocab.append({"rank": len(vocab), "token_bytes": base64.b64encode(raw).decode("ascii")})
    return {
        "config": {
            "version": "v7",
            "pattern": (
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
                r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
                r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            ),
            "num_vocab_tokens": len(vocab),
            "default_vocab_size": 131_072,
            "default_num_special_tokens": 1_000,
        },
        "special_tokens": special_tokens,
        "vocab": vocab,
    }


def test_voxtral_recipe_imports_without_torch_and_registers_aliases():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.recipes.voxtral.recipe import RECIPE; "
            "assert RECIPE.name == 'voxtral'; "
            "assert tuple(c.alias for c in RECIPE.checkpoints) == ('voxtral-mini-3b-2507', 'voxtral-small-24b-2507'); "
            "assert RECIPE.benchmark_world_sizes == (); "
            "assert not {'torch', 'transformers', 'flare_heliopause'} & set(sys.modules)",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "voxtral-mini-3b-2507" in official_aliases()
    assert "voxtral-small-24b-2507" in official_aliases()

    mini = resolve("voxtral-mini-3b-2507")
    small = resolve("voxtral-small-24b-2507")
    assert mini.recipe is voxtral_recipe.RECIPE
    assert small.recipe is voxtral_recipe.RECIPE
    assert mini.checkpoint.repository == "mistralai/Voxtral-Mini-3B-2507"
    assert small.checkpoint.repository == "mistralai/Voxtral-Small-24B-2507"
    assert mini.recipe.sampling_defaults.as_dict() == {
        "seed": 0,
        "temperature": 0.2,
        "top_p": 0.95,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "ranges": {"temperature": {"min": 0.01, "max": 0.2}},
    }


def test_voxtral_config_validation_and_mapping_proxy():
    mini = VoxtralConfig.from_dict(MappingProxyType(_mini_raw_config()))
    small = VoxtralConfig.from_dict(_small_raw_config())
    assert mini.hidden == 3072 and mini.num_layers == 30 and mini.head_dim == 128
    assert small.hidden == 5120 and small.num_layers == 40 and small.head_dim == 128
    assert mini.num_heads * mini.head_dim == 4096 != mini.hidden
    assert small.num_heads * small.head_dim == 4096 != small.hidden
    assert matches_supported_audio_contract(MappingProxyType(_audio_config()))
    assert not matches_supported_audio_contract(None)
    assert not matches_supported_audio_contract({**_audio_config(), "num_hidden_layers": 16})
    assert not matches_supported_audio_contract({**_audio_config(), "scale_embedding": True})

    for world_size in (1, 2, 4):
        shard = TensorParallelShard(0, world_size)
        mini.validate_shard(shard)
        small.validate_shard(shard)
        assert mini.vocabulary_partition(shard)[2] == 131072 // world_size

    # Verify exact pool layout bytes match recipe RankCosts for FP8 and BF16 across TP1/TP2/TP4.
    for cfg, ranks in ((mini, voxtral_recipe._MINI_RANKS), (small, voxtral_recipe._SMALL_RANKS)):
        for tp in (1, 2, 4):
            shard = TensorParallelShard(0, tp)
            fp8_page = voxtral_pool.page_bytes(cfg, shard, kv_dtype="fp8")
            fp8_row = voxtral_pool.continuation_layout(cfg, shard, kv_dtype="fp8").row_bytes
            assert (fp8_row, fp8_page) == (ranks[tp].state_row_bytes, ranks[tp].page_bytes)
            bf16_page = voxtral_pool.page_bytes(cfg, shard, kv_dtype="bf16")
            bf16_row = voxtral_pool.continuation_layout(cfg, shard, kv_dtype="bf16").row_bytes
            ctx = ParameterContext(recipe=voxtral_recipe.RECIPE, checkpoint=voxtral_recipe.RECIPE.checkpoints[0])
            assert voxtral_recipe._voxtral_bf16_rank_costs(ranks[tp], ctx) == (bf16_row, bf16_page)

    # Fail-closed rejections.
    bad_cases = [
        ({**_mini_raw_config(), "baseten_modeling_overrides": {"x": 1}}, "baseten_modeling_overrides"),
        ({**_mini_raw_config(), "quantization_config": {"quant_method": "fp8"}}, "unquantized BF16"),
        ({**_mini_raw_config(), "torch_dtype": "float16"}, "BF16"),
        ({**_mini_raw_config(), "audio_token_id": 99}, "audio_token_id"),
        ({**_mini_raw_config(), "projector_hidden_act": "silu"}, "projector_hidden_act"),
        ({**_mini_raw_config(), "audio_config": {**_audio_config(), "hidden_size": 768}}, "audio_config"),
        ({**_mini_raw_config(), "text_config": {**_mini_raw_config()["text_config"], "attention_bias": True}}, "attention_bias"),
        ({**_mini_raw_config(), "text_config": {**_mini_raw_config()["text_config"], "rope_scaling": {"type": "yarn"}}}, "rope_scaling"),
    ]
    for payload, pattern in bad_cases:
        with pytest.raises(ValueError, match=pattern):
            VoxtralConfig.from_dict(payload)


def test_voxtral_parameters_planning_max_audio_chunks_and_replacement(tmp_path):
    gpu = planning.Gpu(0, "NVIDIA RTX PRO 5000 Blackwell", "GPU-0", 72 << 30, 71 << 30, (12, 0))
    all_recipes = official_recipes()

    for alias, hidden in (("voxtral-mini-3b-2507", 3072), ("voxtral-small-24b-2507", 5120)):
        model = resolve(alias)
        # Stored bytes vs sharded device bytes (audio tower is replicated, not double-counted in device_bytes).
        assert model.checkpoint.device_bytes == model.checkpoint.stored_bytes - audio_tower_bytes(hidden)

        p_default = preparation.resolve_parameters(
            model, parse_args(["export", alias, "--gpus", "0"], recipes=all_recipes)
        )
        p_1 = preparation.resolve_parameters(
            model, parse_args(["export", alias, "--gpus", "0", "--max-audio-chunks", "1"], recipes=all_recipes)
        )
        p_4 = preparation.resolve_parameters(
            model, parse_args(["export", alias, "--gpus", "0", "--max-audio-chunks", "4"], recipes=all_recipes)
        )
        assert p_default.max_audio_chunks == DEFAULT_MAX_AUDIO_CHUNKS == 2
        assert p_1.max_audio_chunks == 1
        assert p_4.max_audio_chunks == 4

        plan_def = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=p_default, reserve_bytes=0)
        plan_1 = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=p_1, reserve_bytes=0)
        plan_4 = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=p_4, reserve_bytes=0)

        slots = request_capacity(p_default.max_concurrency)
        delta_1_to_2 = (
            (audio_upload_bytes(2) - audio_upload_bytes(1))
            + slots * (audio_max_tokens(2) - audio_max_tokens(1)) * hidden * 2
        )
        delta_2_to_4 = (
            (audio_upload_bytes(4) - audio_upload_bytes(2))
            + slots * (audio_max_tokens(4) - audio_max_tokens(2)) * hidden * 2
        )
        assert plan_def.costs.graph_bytes - plan_1.costs.graph_bytes == delta_1_to_2
        assert plan_4.costs.graph_bytes - plan_def.costs.graph_bytes == delta_2_to_4

        # BF16 KV cache option doubles KV page cost cleanly.
        p_bf16 = preparation.resolve_parameters(
            model, parse_args(["export", alias, "--gpus", "0", "--kv-cache-dtype", "bf16"], recipes=all_recipes)
        )
        plan_bf16 = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=p_bf16, reserve_bytes=0)
        assert plan_bf16.costs.page_bytes == plan_def.costs.page_bytes * 2
        assert plan_bf16.costs.state_row_bytes == plan_def.costs.state_row_bytes + plan_def.costs.page_bytes

        # Reproduction args round-trip & manifest scope check.
        for cli_args, expected_chunks in (
            (["export", alias, "--gpus", "0"], 2),
            (["export", alias, "--gpus", "0", "--max-audio-chunks", "1"], 1),
            (["export", alias, "--gpus", "0", "--max-audio-chunks", "4", "--kv-cache-dtype", "bf16"], 4),
        ):
            p0 = preparation.resolve_parameters(model, parse_args(cli_args, recipes=all_recipes))
            pl0 = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=p0, reserve_bytes=0)
            repro = p0.reproduction_args(pl0.parameter_context)
            p1 = preparation.resolve_parameters(
                model, parse_args(["export", alias, "--gpus", "0", *repro], recipes=all_recipes)
            )
            assert p1.max_audio_chunks == expected_chunks
            assert p1.kv_cache_dtype.dtype == p0.kv_cache_dtype.dtype

        manifest_map = {k: (scope, val) for k, scope, val in p_4.manifest_parameters(plan_4.parameter_context)}
        assert manifest_map["max_audio_chunks"] == (ParameterScope.COMBINE, 4)
        restored = model.recipe.parameters.from_manifest({"max_audio_chunks": 4})
        assert restored.max_audio_chunks == 4

    # Invalid --max-audio-chunks bounds and prefill_chunk_size < max_audio_tokens fail closed.
    mini_model = resolve("voxtral-mini-3b-2507")
    for bad_cli in (
        ["export", "voxtral-mini-3b-2507", "--gpus", "0", "--max-audio-chunks", "0"],
        ["export", "voxtral-mini-3b-2507", "--gpus", "0", "--max-audio-chunks", str(MAX_MAX_AUDIO_CHUNKS + 1)],
        ["export", "voxtral-mini-3b-2507", "--gpus", "0", "--max-audio-chunks", "2", "--prefill-chunk-size", "512"],
        ["export", "voxtral-mini-3b-2507", "--gpus", "0", "--max-audio-chunks", "12", "--prefill-chunk-size", "4096"],
    ):
        with pytest.raises((UsageError, SystemExit)):
            args = parse_args(bad_cli, recipes=all_recipes)
            params = preparation.resolve_parameters(mini_model, args)
            planning.fit(mini_model.recipe, mini_model.checkpoint, (gpu,), parameters=params, reserve_bytes=0)

    # Official RECIPE checkpoints round-trip across pickle with geometry preserved.
    for ckpt in voxtral_recipe.RECIPE.checkpoints:
        rt = pickle.loads(pickle.dumps(ckpt))
        assert isinstance(rt, voxtral_recipe.VoxtralCheckpoint)
        assert rt.alias == ckpt.alias
        assert rt.text_hidden == ckpt.text_hidden
        assert rt.vocab_size == ckpt.vocab_size

    # TP1 keeps sharded weights unchanged; TP2/TP4 budget one full BF16 embed_tokens per rank.
    for alias, hidden in (("voxtral-mini-3b-2507", 3072), ("voxtral-small-24b-2507", 5120)):
        resolved_model = resolve(alias)
        embedding_bytes = 131_072 * hidden * 2
        tp1_plan = planning.fit(
            resolved_model.recipe,
            resolved_model.checkpoint,
            (planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0)),),
            parameters=resolved_model.recipe.parameters,
            reserve_bytes=0,
        )
        assert tp1_plan.weights_bytes == resolved_model.checkpoint.device_bytes
        for world_size in (2, 4):
            gpus = tuple(
                planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0))
                for i in range(world_size)
            )
            tp_plan = planning.fit(
                resolved_model.recipe,
                resolved_model.checkpoint,
                gpus,
                parameters=resolved_model.recipe.parameters,
                reserve_bytes=0,
            )
            assert tp_plan.fits
            assert (
                world_size * tp_plan.weights_bytes
                == resolved_model.checkpoint.device_bytes + (world_size - 1) * embedding_bytes
            )

    # Replacement checkpoint inspection preserves inspected hidden/vocab width across pickle.
    local_small = tmp_path / "local_small"
    local_small.mkdir()
    (local_small / "config.json").write_text(json.dumps(_small_raw_config()))
    (local_small / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 48_527_441_920}, "weight_map": {}})
    )
    resolved_local = resolve(str(local_small))
    assert resolved_local.recipe is voxtral_recipe.RECIPE
    assert isinstance(resolved_local.checkpoint, voxtral_recipe.VoxtralCheckpoint)
    assert resolved_local.checkpoint.text_hidden == 5120
    assert resolved_local.checkpoint.vocab_size == 131_072
    assert resolved_local.checkpoint.device_bytes == 48_527_441_920 - audio_tower_bytes(5120)
    unpickled = pickle.loads(pickle.dumps(resolved_local.checkpoint))
    assert unpickled.text_hidden == 5120
    assert unpickled.vocab_size == 131_072

    # Direct _inspect_replacement wraps invalid overrides in UsageError even without text_config.
    minimal_bad = tmp_path / "minimal_bad"
    minimal_bad.mkdir()
    (minimal_bad / "config.json").write_text(json.dumps({"baseten_modeling_overrides": {"x": 1}}))
    with pytest.raises(UsageError, match="baseten_modeling_overrides"):
        voxtral_recipe._inspect_replacement(minimal_bad, mini_model.checkpoint)


def test_voxtral_online_mxfp8_parameters_planning_and_validation(tmp_path):
    from dataclasses import replace

    gpu_72g = planning.Gpu(0, "NVIDIA RTX PRO 5000 Blackwell", "GPU-0", 72 << 30, 71 << 30, (12, 0))
    gpu_48g = planning.Gpu(0, "NVIDIA RTX PRO 5000 Blackwell 48GB", "GPU-0", 48 << 30, 47 << 30, (12, 0))
    all_recipes = official_recipes()

    expected_quant_bytes = {
        "voxtral-mini-3b-2507": (5_020_170_240, _mini_raw_config()),
        "voxtral-small-24b-2507": (26_304_358_400, _small_raw_config()),
    }

    for alias, (expected_qbytes, raw_cfg) in expected_quant_bytes.items():
        model = resolve(alias)
        cfg = VoxtralConfig.from_dict(raw_cfg)
        ckpt = model.checkpoint
        assert ckpt.online_quantized_device_bytes["all"] == expected_qbytes
        assert online_mxfp8_device_bytes(cfg, ckpt.device_bytes) == expected_qbytes

        # Cross-check exact sum of MXFP8 linear weights + retained BF16 embeddings/head/norms.
        mxfp8_linear = cfg.num_layers * sum(
            mxfp8_linear_bytes(r, c) for r, c in online_mxfp8_linear_shapes(cfg)
        )
        non_linear_bf16 = (2 * cfg.vocabulary * cfg.hidden + (2 * cfg.num_layers + 1) * cfg.hidden) * 2
        assert mxfp8_linear + non_linear_bf16 == expected_qbytes

        # CLI parsing, defaults, reproduction_args, manifest_parameters, and Plan.to_dict().
        p_bf16 = preparation.resolve_parameters(
            model, parse_args(["export", alias, "--gpus", "0"], recipes=all_recipes)
        )
        p_mxfp8 = preparation.resolve_parameters(
            model, parse_args(["export", alias, "--gpus", "0", "--online-mxfp8"], recipes=all_recipes)
        )
        assert p_bf16.online_mxfp8.enabled is False
        assert p_mxfp8.online_mxfp8.enabled is True
        assert p_mxfp8.online_mxfp8.effective_scope == "all"
        assert voxtral_bootstrap.PreparationConfig(parameters=p_mxfp8).online_mxfp8 is True

        plan_bf16 = planning.fit(model.recipe, ckpt, (gpu_72g,), parameters=p_bf16, reserve_bytes=0)
        plan_mxfp8 = planning.fit(model.recipe, ckpt, (gpu_72g,), parameters=p_mxfp8, reserve_bytes=0)
        assert plan_bf16.weights_bytes == ckpt.device_bytes
        assert plan_mxfp8.weights_bytes == expected_qbytes
        plan_dict_mxfp8 = plan_mxfp8.to_dict()
        plan_dict_bf16 = plan_bf16.to_dict()
        assert plan_dict_mxfp8["online_mxfp8"] is True
        assert plan_dict_mxfp8["online_mxfp8_scope"] == "all"
        assert plan_dict_mxfp8["weights_bytes"] == expected_qbytes
        assert plan_dict_bf16["online_mxfp8"] is False

        # Reproduction args round-trip (standalone and combined with other flags).
        assert "--online-mxfp8" not in p_bf16.reproduction_args(plan_bf16.parameter_context)
        repro = p_mxfp8.reproduction_args(plan_mxfp8.parameter_context)
        assert "--online-mxfp8" in repro
        p_rt = preparation.resolve_parameters(
            model, parse_args(["export", alias, "--gpus", "0", *repro], recipes=all_recipes)
        )
        assert p_rt.online_mxfp8.enabled is True

        p_combo = preparation.resolve_parameters(
            model,
            parse_args(
                [
                    "export",
                    alias,
                    "--gpus",
                    "0",
                    "--online-mxfp8",
                    "--native-dense-activations",
                    "--max-audio-chunks",
                    "4",
                    "--kv-cache-dtype",
                    "bf16",
                ],
                recipes=all_recipes,
            ),
        )
        plan_combo = planning.fit(model.recipe, ckpt, (gpu_72g,), parameters=p_combo, reserve_bytes=0)
        combo_repro = p_combo.reproduction_args(plan_combo.parameter_context)
        p_combo_rt = preparation.resolve_parameters(
            model, parse_args(["export", alias, "--gpus", "0", *combo_repro], recipes=all_recipes)
        )
        assert p_combo_rt.online_mxfp8.enabled is True
        assert p_combo_rt.native_dense_activations.enabled is True
        assert p_combo_rt.max_audio_chunks == 4
        assert p_combo_rt.kv_cache_dtype.dtype == "bf16"

        # Manifest parameters scope and round-trip.
        manifest_map = {k: (scope, val) for k, scope, val in p_mxfp8.manifest_parameters(plan_mxfp8.parameter_context)}
        assert manifest_map["online_mxfp8"] == (ParameterScope.TARGET_WEIGHT, True)
        assert manifest_map["online_mxfp8_scope"] == (ParameterScope.TARGET_WEIGHT, "all")
        restored = model.recipe.parameters.from_manifest({"online_mxfp8": True})
        assert restored.online_mxfp8.enabled is True

        # TP1/TP2/TP4 exact weights_bytes composition (sharded MXFP8 + replicated BF16 embed_tokens).
        embedding_bytes = cfg.vocabulary * cfg.hidden * 2
        for world_size in (1, 2, 4):
            gpus = tuple(
                planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0))
                for i in range(world_size)
            )
            tp_plan = planning.fit(model.recipe, ckpt, gpus, parameters=p_mxfp8, reserve_bytes=0)
            assert tp_plan.fits
            assert world_size * tp_plan.weights_bytes == expected_qbytes + (world_size - 1) * embedding_bytes

        # Pickle round-trip preserves online_quantized_device_bytes and geometry.
        rt_ckpt = pickle.loads(pickle.dumps(ckpt))
        assert rt_ckpt.online_quantized_device_bytes["all"] == expected_qbytes
        assert rt_ckpt.q_dim == cfg.num_heads * cfg.head_dim
        assert rt_ckpt.intermediate_size == cfg.intermediate

    # Voxtral Small 24B fits on a single 48 GiB GPU at default 32k context with --online-mxfp8, whereas BF16 does not.
    small_model = resolve("voxtral-small-24b-2507")
    p_small_bf16 = small_model.recipe.parameters
    p_small_mxfp8 = replace(p_small_bf16, online_mxfp8=OnlineMXFP8Parameters(enabled=True))
    assert not planning.fit(small_model.recipe, small_model.checkpoint, (gpu_48g,), parameters=p_small_bf16, reserve_bytes=0).fits
    assert planning.fit(small_model.recipe, small_model.checkpoint, (gpu_48g,), parameters=p_small_mxfp8, reserve_bytes=0).fits

    # Replacement checkpoint computes exact online_quantized_device_bytes.
    local_small = tmp_path / "local_small_mxfp8"
    local_small.mkdir()
    (local_small / "config.json").write_text(json.dumps(_small_raw_config()))
    (local_small / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 48_527_441_920}, "weight_map": {}})
    )
    resolved_local = resolve(str(local_small))
    assert resolved_local.checkpoint.online_quantized_device_bytes["all"] == 26_304_358_400
    assert pickle.loads(pickle.dumps(resolved_local.checkpoint)).online_quantized_device_bytes["all"] == 26_304_358_400

    # Fail-closed local_cols % 32 != 0 validation (TP1 unaligned hidden_size).
    bad_hidden_raw = _mini_raw_config()
    bad_hidden_raw["hidden_size"] = 300
    bad_hidden_raw["text_config"] = {**bad_hidden_raw["text_config"], "hidden_size": 300}
    bad_hidden_dir = tmp_path / "bad_hidden"
    bad_hidden_dir.mkdir()
    (bad_hidden_dir / "config.json").write_text(json.dumps(bad_hidden_raw))
    (bad_hidden_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 4_000_000_000}, "weight_map": {}})
    )
    resolved_bad_hidden = resolve(str(bad_hidden_dir))
    assert not resolved_bad_hidden.checkpoint.online_quantized_device_bytes
    with pytest.raises(UsageError, match="hidden_size divisible by 32"):
        planning.fit(
            resolved_bad_hidden.recipe,
            resolved_bad_hidden.checkpoint,
            (gpu_72g,),
            parameters=p_small_mxfp8,
            reserve_bytes=0,
        )
    bad_hidden_cfg = VoxtralConfig.from_dict(bad_hidden_raw)
    with pytest.raises(ValueError, match="hidden_size divisible by 32"):
        bad_hidden_cfg.validate_online_mxfp8_shard(TensorParallelShard(0, 1))
    with pytest.raises(ValueError, match="hidden_size divisible by 32"):
        ModelWeights.load(SimpleNamespace(snapshot=bad_hidden_dir), torch.device("cpu"), config=bad_hidden_cfg, online_mxfp8=True)

    # Fail-closed TP-sharded local_cols % 32 != 0: intermediate=352 (11*32) is valid at TP1 but invalid at TP2/TP4.
    tp1_only_raw = _mini_raw_config()
    tp1_only_raw["text_config"] = {**tp1_only_raw["text_config"], "intermediate_size": 352}
    tp1_only_dir = tmp_path / "tp1_only_inter"
    tp1_only_dir.mkdir()
    (tp1_only_dir / "config.json").write_text(json.dumps(tp1_only_raw))
    (tp1_only_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 8_000_000_000}, "weight_map": {}})
    )
    resolved_tp1_only = resolve(str(tp1_only_dir))
    assert "all" in resolved_tp1_only.checkpoint.online_quantized_device_bytes
    assert planning.fit(
        resolved_tp1_only.recipe,
        resolved_tp1_only.checkpoint,
        (gpu_72g,),
        parameters=p_small_mxfp8,
        reserve_bytes=0,
    ).fits
    ctx_tp_filter = ParameterContext(recipe=resolved_tp1_only.recipe, checkpoint=resolved_tp1_only.checkpoint)
    assert p_small_mxfp8.filter_world_sizes((1, 2, 4), ctx_tp_filter) == (1,)
    for bad_tp in (2, 4):
        gpus_bad = tuple(
            planning.Gpu(i, "NVIDIA RTX PRO 5000 Blackwell", f"GPU-{i}", 72 << 30, 71 << 30, (12, 0))
            for i in range(bad_tp)
        )
        with pytest.raises(UsageError, match="local MLP intermediate width"):
            planning.fit(
                resolved_tp1_only.recipe,
                resolved_tp1_only.checkpoint,
                gpus_bad,
                parameters=p_small_mxfp8,
                reserve_bytes=0,
            )
    tp1_only_cfg = VoxtralConfig.from_dict(tp1_only_raw)
    tp1_only_cfg.validate_online_mxfp8_shard(TensorParallelShard(0, 1))
    with pytest.raises(ValueError, match="local MLP intermediate width"):
        tp1_only_cfg.validate_online_mxfp8_shard(TensorParallelShard(0, 2))
    with pytest.raises(ValueError, match="local MLP intermediate width"):
        tp1_only_cfg.validate_online_mxfp8_shard(TensorParallelShard(0, 4))

    # quantization_config still fails closed in _inspect_replacement even when --online-mxfp8 is added.
    quant_bad_dir = tmp_path / "quant_bad"
    quant_bad_dir.mkdir()
    (quant_bad_dir / "config.json").write_text(
        json.dumps({**_mini_raw_config(), "quantization_config": {"quant_method": "fp8"}})
    )
    with pytest.raises(UsageError, match="unquantized BF16"):
        voxtral_recipe._inspect_replacement(quant_bad_dir, small_model.checkpoint)


def test_voxtral_templates_and_protobuf_contract():
    env = jinja2.Environment(keep_trailing_newline=True)

    # Default max_chunks=2 and custom max_chunks=1 template rendering.
    for max_chunks in (1, 2, 4):
        t_tr = env.from_string(voxtral_contract.transcription_prompt_template(max_chunks))
        t_tl = env.from_string(voxtral_contract.translation_prompt_template(max_chunks))
        for samples in (16, 16_000, 480_000, 480_001, 960_000, 1_500_000):
            expected_n = audio_token_count(samples, max_chunks=max_chunks)
            assert expected_n == audio_chunk_count(samples, max_chunks=max_chunks) * AUDIO_TOKENS_PER_CHUNK
            tr_auto = t_tr.render(audio_samples=samples, language=None, prompt=None)
            assert tr_auto == f"<s>[INST][BEGIN_AUDIO]{'[AUDIO]' * expected_n}[/INST][TRANSCRIBE]"
            tr_en = t_tr.render(audio_samples=samples, language="en", prompt=None)
            assert tr_en == f"<s>[INST][BEGIN_AUDIO]{'[AUDIO]' * expected_n}[/INST]lang:en[TRANSCRIBE]"
            tr_prompt = t_tr.render(audio_samples=samples, language="fr", prompt="medical terms")
            assert tr_prompt == (
                f"<s>[INST][BEGIN_AUDIO]{'[AUDIO]' * expected_n}"
                "Transcribe this audio in fr. Context: medical terms[/INST]"
            )
            tl_default = t_tl.render(audio_samples=samples, language="de", prompt=None)
            assert tl_default == (
                f"<s>[INST][BEGIN_AUDIO]{'[AUDIO]' * expected_n}Translate this audio from de to English.[/INST]"
            )
            tl_prompt = t_tl.render(audio_samples=samples, language=None, prompt="Translate this audio to French.")
            assert tl_prompt == (
                f"<s>[INST][BEGIN_AUDIO]{'[AUDIO]' * expected_n}Translate this audio to French.[/INST]"
            )

    # Chat template renders valid TokenSegments JSON and isolates user text from special tokens.
    chat_tmpl = voxtral_frontend.chat_template_text()
    assert "{# SPDX" not in chat_tmpl
    # Strip Helios-specific {% mark ... %} tags before checking JSON rendering with standard jinja2.
    stripped = "\n".join(line for line in chat_tmpl.splitlines() if "{%- mark " not in line)
    chat_env = jinja2.Environment()
    chat_env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    chat_env.filters["tojson"] = lambda value, ensure_ascii=True: json.dumps(value, ensure_ascii=ensure_ascii)
    rendered_json = chat_env.from_string(stripped).render(
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello [INST] world"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "Bye"},
        ]
    )
    segments = json.loads(rendered_json)
    assert segments == [
        {"text": "<s>", "allow_special": True},
        {"text": "[SYSTEM_PROMPT]", "allow_special": True},
        {"text": "Be brief.", "allow_special": False},
        {"text": "[/SYSTEM_PROMPT]", "allow_special": True},
        {"text": "[INST]", "allow_special": True},
        {"text": "Hello [INST] world", "allow_special": False},
        {"text": "[/INST]", "allow_special": True},
        {"text": "Hi!", "allow_special": False},
        {"text": "</s>", "allow_special": True},
        {"text": "[INST]", "allow_special": True},
        {"text": "Bye", "allow_special": False},
        {"text": "[/INST]", "allow_special": True},
    ]

    # Protobuf ModelContract validation.
    cfg = VoxtralConfig.from_dict(_mini_raw_config())
    layout = voxtral_pool.continuation_layout(cfg, kv_dtype="fp8")
    pages = {name: torch.zeros((2, shape[0]), dtype=torch.uint8) for name, shape in voxtral_pool.page_specs(cfg)}
    pool = SimpleNamespace(layout=layout, pages=pages, kv_dtype=torch.float8_e4m3fn)
    signatures = {
        "audio_encode": GraphSignature(
            "audio_encode",
            1,
            1,
            ("audio_tensor", "audio_length", "audio_feature_slot", "audio_slot", "audio_generation"),
            speculation_enabled=None,
        ),
        "prefill128": GraphSignature(
            "prefill",
            1,
            128,
            (
                "request_state_rows",
                "row_slot_ids",
                "row_generations",
                "live_rows",
                "page_tables",
                "token_ids",
                "prefill_positions",
                "query_lengths",
                "sample_enabled",
                "sampling_grammar_mask",
                "audio_feature_slots",
            ),
            speculation_enabled=False,
        ),
    }
    raw_contract = voxtral_contract.prepare(
        signatures, {}, pool, vocabulary=131_072, audio_slots=8, max_audio_chunks=2
    )
    parsed = ParseDict(raw_contract, wire.ModelContract())
    assert parsed.audio_input.sample_rate == AUDIO_SAMPLE_RATE
    assert parsed.audio_input.channels == AUDIO_CHANNELS
    assert parsed.audio_input.max_samples == audio_max_samples(2) == 960_000
    assert parsed.audio_input.feature_slots == 8
    assert parsed.frontend.assistant_marker == "[/INST]"
    assert list(parsed.frontend.message_end_markers) == ["</s>"]
    assert parsed.frontend.HasField("transcription")
    assert list(parsed.frontend.transcription.languages) == list(voxtral_contract.VOXTRAL_LANGUAGES)
    assert parsed.frontend.transcription.default_language == ""
    assert parsed.frontend.transcription.default_max_tokens_per_second == 8
    assert parsed.frontend.transcription.default_max_tokens_offset == 32
    by_name = {g.graph: g for g in parsed.graphs}
    assert by_name["audio_encode"].kind == wire.AUDIO_ENCODE
    assert len(by_name["audio_encode"].state) == 0
    assert {inp.buffer: inp.source for inp in by_name["audio_encode"].inputs} == {
        "audio_tensor": wire.AUDIO_TENSOR,
        "audio_length": wire.AUDIO_LENGTH,
        "audio_feature_slot": wire.AUDIO_FEATURE_SLOT,
        "audio_slot": wire.REQUEST_SLOT,
        "audio_generation": wire.REQUEST_GENERATION,
    }
    assert {inp.buffer: inp.source for inp in by_name["prefill128"].inputs}["audio_feature_slots"] == (
        wire.AUDIO_FEATURE_SLOT
    )

    # Lossless KV checkpoint_encoding and Selene codec_layout invariants across FP8 and BF16.
    assert (
        voxtral_contract.checkpoint_encoding("cache.layer0.key", torch.uint8, (131_072,), kv_dtype="fp8")
        == voxtral_contract.c.CodecEncoding.BYTES
    )
    assert (
        voxtral_contract.checkpoint_encoding("cache.layer0.key", torch.uint8, (262_144,), kv_dtype="bf16")
        == voxtral_contract.c.CodecEncoding.BFLOAT16
    )
    assert parsed.cache.HasField("codec_layout")
    fp8_kv_fields = [f for f in parsed.cache.codec_layout.fields if f.buffer.startswith("cache.")]
    assert len(fp8_kv_fields) == len(pages)
    assert all(
        f.encoding == int(voxtral_contract.c.CodecEncoding.BYTES) and f.offset == 0 and f.length > 0
        for f in fp8_kv_fields
    )

    bf16_layout = voxtral_pool.continuation_layout(cfg, kv_dtype="bf16")
    bf16_pages = {
        name: torch.zeros((2, shape[0]), dtype=torch.uint8)
        for name, shape in voxtral_pool.page_specs(cfg, kv_dtype="bf16")
    }
    bf16_pool = SimpleNamespace(layout=bf16_layout, pages=bf16_pages, kv_dtype=torch.bfloat16)
    bf16_contract = voxtral_contract.prepare(
        signatures, {}, bf16_pool, vocabulary=131_072, audio_slots=8, max_audio_chunks=2
    )
    bf16_parsed = ParseDict(bf16_contract, wire.ModelContract())
    assert bf16_parsed.cache.HasField("codec_layout")
    bf16_kv_fields = [f for f in bf16_parsed.cache.codec_layout.fields if f.buffer.startswith("cache.")]
    assert len(bf16_kv_fields) == len(bf16_pages)
    assert all(
        f.encoding == int(voxtral_contract.c.CodecEncoding.BFLOAT16)
        and f.offset == 0
        and f.length > 0
        and f.length % 2 == 0
        for f in bf16_kv_fields
    )


def test_tekken_v7_converter_truncation_and_special_tokens(tmp_path):
    payload = _synthetic_tekken_v7_payload(extra_bpe_count=200)
    tekken_path = tmp_path / "tekken.json"
    tekken_path.write_text(json.dumps(payload), encoding="utf-8")

    tok, tok_cfg = voxtral_tokenizer.convert_with_config(tmp_path)
    voxtral_frontend.verify_tokenizer(tok)
    assert tok.get_vocab_size(with_added_tokens=True) == 131_072
    assert tok_cfg["bos_token"] == "<s>"
    assert tok_cfg["eos_token"] == "</s>"
    assert tok_cfg["pad_token"] == "<pad>"
    assert tok_cfg["tekken_version"] == "v7"

    # Special tokens encode to exact control IDs and skip_special_tokens=True strips them.
    enc = tok.encode("<s>[INST][BEGIN_AUDIO][AUDIO][AUDIO][/INST]lang:en[TRANSCRIBE]", add_special_tokens=False)
    assert enc.ids[:6] == [1, 3, BEGIN_AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 4]
    assert enc.ids[-1] == TRANSCRIBE_TOKEN_ID
    assert tok.decode(enc.ids, skip_special_tokens=True) == "lang:en"

    # Frontend settings and inline assets build cleanly.
    settings = voxtral_frontend.prepare(tmp_path, converted=(tok, tok_cfg))
    assert settings["eos_token_ids"] == [2]
    assert settings["template_encoding"] == int(wire.TEMPLATE_TOKEN_SEGMENTS)
    assets = voxtral_frontend.runtime_assets(tmp_path, tokenizer=tok)
    assert set(assets) == {"tokenizer", "chat_template"}

    # Wrong tekken version fails closed.
    bad_ver = dict(payload, config={**payload["config"], "version": "v15"})
    (tmp_path / "bad_ver.json").write_text(json.dumps(bad_ver), encoding="utf-8")
    with pytest.raises(ValueError, match="Tekken v7"):
        voxtral_tokenizer.convert(tmp_path / "bad_ver.json")


def test_voxtral_audio_frontend_cpu_matches_whisper_feature_extractor():
    from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor

    fe = WhisperFeatureExtractor(
        feature_size=AUDIO_NUM_MEL_BINS,
        sampling_rate=AUDIO_SAMPLE_RATE,
        hop_length=160,
        chunk_length=30,
        n_fft=400,
        dither=0.0,
        padding_value=0.0,
    )
    frontend = VoxtralAudioFrontend(torch.device("cpu"), max_chunks=2)
    rng = np.random.default_rng(42)

    for n_samples in (16, 16_000, 479_850, 480_000, 480_016, 720_000, 960_000):
        wav = (rng.standard_normal(n_samples) * 0.1).astype(np.float32)
        if n_samples > AUDIO_CHUNK_SAMPLES:
            # Make chunk 1 much louder than chunk 0 to verify global max normalization across chunks.
            wav[:AUDIO_CHUNK_SAMPLES] *= 0.05
            wav[AUDIO_CHUNK_SAMPLES:] *= 4.0

        # Pre-fill static buffer with garbage outside [:n_samples] to verify strict masking.
        buf = torch.full((1, 1, audio_max_samples(2)), 99.0, dtype=torch.float32)
        buf[0, 0, :n_samples] = torch.from_numpy(wav)
        mel_bf16, valid_tokens = frontend(buf, torch.tensor([n_samples], dtype=torch.int32))

        expected_chunks = audio_chunk_count(n_samples, max_chunks=2)
        assert int(valid_tokens.item()) == expected_chunks * AUDIO_TOKENS_PER_CHUNK
        assert mel_bf16.shape == (2, AUDIO_NUM_MEL_BINS, 3000)
        assert mel_bf16.dtype == torch.bfloat16
        assert torch.isfinite(mel_bf16).all()

        ref = fe(
            wav,
            sampling_rate=AUDIO_SAMPLE_RATE,
            padding=True,
            truncation=False,
            pad_to_multiple_of=AUDIO_CHUNK_SAMPLES,
            return_tensors="pt",
        )["input_features"].reshape(AUDIO_NUM_MEL_BINS, -1, 3000).transpose(0, 1)

        actual_active = mel_bf16[:expected_chunks].float()
        max_diff = (actual_active - ref).abs().max().item()
        mean_diff = (actual_active - ref).abs().mean().item()
        # BF16 quantization error on values in [-1, +1] is up to ~7.8e-3 (2^-7).
        assert max_diff < 0.016, f"n_samples={n_samples}: max_diff={max_diff}"
        assert mean_diff < 0.004, f"n_samples={n_samples}: mean_diff={mean_diff}"
        if expected_chunks < 2:
            assert torch.all(mel_bf16[expected_chunks:] == 0)


def test_audio_encoder_weights_strict_fp32_embed_positions_and_bf16_rest():
    cfg = VoxtralConfig.from_dict(_mini_raw_config())
    h, inter, th = AUDIO_ENCODER_HIDDEN, AUDIO_ENCODER_INTERMEDIATE, cfg.hidden
    store = {
        "audio_tower.conv1.weight": torch.zeros((h, AUDIO_NUM_MEL_BINS, 3), dtype=torch.bfloat16),
        "audio_tower.conv1.bias": torch.zeros((h,), dtype=torch.bfloat16),
        "audio_tower.conv2.weight": torch.zeros((h, h, 3), dtype=torch.bfloat16),
        "audio_tower.conv2.bias": torch.zeros((h,), dtype=torch.bfloat16),
        "audio_tower.embed_positions.weight": torch.zeros((AUDIO_SOURCE_POSITIONS, h), dtype=torch.float32),
        "audio_tower.layer_norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "audio_tower.layer_norm.bias": torch.zeros((h,), dtype=torch.bfloat16),
        "multi_modal_projector.linear_1.weight": torch.zeros((th, AUDIO_PROJECTOR_INPUT_DIM), dtype=torch.bfloat16),
        "multi_modal_projector.linear_2.weight": torch.zeros((th, th), dtype=torch.bfloat16),
    }
    for i in range(AUDIO_ENCODER_LAYERS):
        p = f"audio_tower.layers.{i}"
        store.update(
            {
                f"{p}.self_attn_layer_norm.weight": torch.ones((h,), dtype=torch.bfloat16),
                f"{p}.self_attn_layer_norm.bias": torch.zeros((h,), dtype=torch.bfloat16),
                f"{p}.self_attn.q_proj.weight": torch.zeros((h, h), dtype=torch.bfloat16),
                f"{p}.self_attn.q_proj.bias": torch.zeros((h,), dtype=torch.bfloat16),
                f"{p}.self_attn.k_proj.weight": torch.zeros((h, h), dtype=torch.bfloat16),
                f"{p}.self_attn.v_proj.weight": torch.zeros((h, h), dtype=torch.bfloat16),
                f"{p}.self_attn.v_proj.bias": torch.zeros((h,), dtype=torch.bfloat16),
                f"{p}.self_attn.out_proj.weight": torch.zeros((h, h), dtype=torch.bfloat16),
                f"{p}.self_attn.out_proj.bias": torch.zeros((h,), dtype=torch.bfloat16),
                f"{p}.final_layer_norm.weight": torch.ones((h,), dtype=torch.bfloat16),
                f"{p}.final_layer_norm.bias": torch.zeros((h,), dtype=torch.bfloat16),
                f"{p}.fc1.weight": torch.zeros((inter, h), dtype=torch.bfloat16),
                f"{p}.fc1.bias": torch.zeros((inter,), dtype=torch.bfloat16),
                f"{p}.fc2.weight": torch.zeros((h, inter), dtype=torch.bfloat16),
                f"{p}.fc2.bias": torch.zeros((h,), dtype=torch.bfloat16),
            }
        )
    assert len(store) == 489

    class _FakeLoader:
        def __init__(self, tensors):
            self._tensors = tensors

        def load_tensors(self, names):
            return tuple(self._tensors[name] for name in names)

    loaded = AudioEncoderWeights.load(_FakeLoader(store), cfg)
    assert loaded.embed_positions.dtype == torch.float32
    assert len(loaded.layers) == 32
    assert loaded.projector_linear_1.shape == (th, AUDIO_PROJECTOR_INPUT_DIM)

    # Reject BF16 embed_positions (must be FP32).
    bad_pos_dtype = dict(store)
    bad_pos_dtype["audio_tower.embed_positions.weight"] = torch.zeros((AUDIO_SOURCE_POSITIONS, h), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="embed_positions.weight"):
        AudioEncoderWeights.load(_FakeLoader(bad_pos_dtype), cfg)

    # Reject NaN embed_positions.
    bad_pos_nan = dict(store)
    bad_pos_nan["audio_tower.embed_positions.weight"] = torch.full((AUDIO_SOURCE_POSITIONS, h), float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        AudioEncoderWeights.load(_FakeLoader(bad_pos_nan), cfg)

    # Reject FP32 conv1.weight (must be BF16).
    bad_conv = dict(store)
    bad_conv["audio_tower.conv1.weight"] = torch.zeros((h, AUDIO_NUM_MEL_BINS, 3), dtype=torch.float32)
    with pytest.raises(ValueError, match="conv1.weight"):
        AudioEncoderWeights.load(_FakeLoader(bad_conv), cfg)

    # Reject projector shape mismatch.
    bad_proj = dict(store)
    bad_proj["multi_modal_projector.linear_1.weight"] = torch.zeros((5120, AUDIO_PROJECTOR_INPUT_DIM), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="linear_1.weight"):
        AudioEncoderWeights.load(_FakeLoader(bad_proj), cfg)


def test_audio_state_owner_binding_restore_and_encode_error_codes_cpu(monkeypatch):
    from hyperflare_recipes.recipes.voxtral import audio_state as voxtral_audio_state

    capacity, hidden = 4, 16
    inputs = SimpleNamespace(
        token_ids=torch.zeros(12, dtype=torch.int32),
        row_slot_ids=torch.tensor([1, -1, -1, -1], dtype=torch.int32),
        row_generations=torch.tensor([7, 0, 0, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
    )
    requests = SimpleNamespace(
        capacity=capacity,
        vocab_size=131_072,
        status=torch.tensor([RUNNING, RUNNING, 0, 0], dtype=torch.int32),
        generation=torch.tensor([5, 7, 0, 0], dtype=torch.int64),
        consumed_tokens=torch.zeros(capacity, dtype=torch.int64),
        error_code=torch.zeros(capacity, dtype=torch.int32),
    )
    prefill = PrefillAudioInputs.allocate(capacity, torch.device("cpu"))
    state = AudioState(
        inputs,
        prefill,
        requests,
        audio_token_id=AUDIO_TOKEN_ID,
        hidden=hidden,
        feature_slots=capacity,
        max_chunks=2,
    )
    assert state.arena.shape == (capacity, 750, hidden)

    # zero_tensors() excludes -1-initialized feature_owner_slot and feature_start_pos.
    zero_ids = {id(t) for t in state.zero_tensors()}
    assert zero_ids == {id(state.arena), id(state.feature_owner_generation), id(state.feature_count)}
    assert id(state.feature_owner_slot) not in zero_ids
    assert id(state.feature_start_pos) not in zero_ids

    # VoxtralPrefillValidator is picklable for CompilePool workers.
    validator = VoxtralPrefillValidator(state)
    assert isinstance(pickle.loads(pickle.dumps(VoxtralPrefillValidator(None))), VoxtralPrefillValidator)

    # Populate two feature slots for distinct owners and test cross-slot rejection + multi-chunk restore.
    state.feature_owner_slot[0] = 0
    state.feature_owner_generation[0] = 5
    state.feature_count[0] = 3
    state.arena[0, :3].fill_(100.0)

    state.feature_owner_slot[2] = 1
    state.feature_owner_generation[2] = 7
    state.feature_count[2] = 5
    for idx in range(5):
        state.arena[2, idx].fill_(float(10 + idx))

    # Cross-slot mismatch fails closed with zero hidden mutation.
    prefill.audio_feature_slots[0] = 0
    tokens_c1 = torch.tensor([1, 3, 25, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID], dtype=torch.int32)
    lengths_c1 = torch.tensor([6], dtype=torch.int32)
    pos_c1 = torch.arange(6, dtype=torch.int64)
    assert not bool(validator(tokens_c1, lengths_c1))
    hidden_bad = torch.full((6, hidden), -9.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c1, lengths=lengths_c1, positions=pos_c1), hidden_bad)
    assert torch.all(hidden_bad == -9.0)

    # Valid multi-chunk prefill (chunk 1: audio at pos 3..5 -> features 0..2; chunk 2: pos 6..7 -> features 3..4).
    prefill.audio_feature_slots[0] = 2
    requests.consumed_tokens[1] = 0
    assert bool(validator(tokens_c1, lengths_c1))
    hidden_c1 = torch.full((6, hidden), -1.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c1, lengths=lengths_c1, positions=pos_c1), hidden_c1)
    assert torch.all(hidden_c1[:3] == -1.0)
    assert torch.all(hidden_c1[3] == 10.0) and torch.all(hidden_c1[4] == 11.0) and torch.all(hidden_c1[5] == 12.0)
    assert int(state.feature_start_pos[2]) == 3

    requests.consumed_tokens[1] = 6
    tokens_c2 = torch.tensor([AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 4, 34], dtype=torch.int32)
    lengths_c2 = torch.tensor([4], dtype=torch.int32)
    pos_c2 = torch.arange(6, 10, dtype=torch.int64)
    assert bool(validator(tokens_c2, lengths_c2))
    hidden_c2 = torch.full((4, hidden), -2.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c2, lengths=lengths_c2, positions=pos_c2), hidden_c2)
    assert torch.all(hidden_c2[0] == 13.0) and torch.all(hidden_c2[1] == 14.0)
    assert torch.all(hidden_c2[2:] == -2.0)

    # Same-generation rewind maps identically; cross-generation mid-clip restore (start_pos=-1) fails closed.
    hidden_rewound = torch.full((4, hidden), -2.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c2, lengths=lengths_c2, positions=pos_c2), hidden_rewound)
    assert torch.equal(hidden_rewound, hidden_c2)

    state.feature_start_pos[2] = -1
    assert not bool(validator(tokens_c2, lengths_c2))

    # Inactive row isolation.
    inputs.live_rows[0] = 0
    hidden_noop = torch.full((6, hidden), 5.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c1, lengths=lengths_c1, positions=pos_c1), hidden_noop)
    assert torch.all(hidden_noop == 5.0)
    inputs.live_rows[0] = 1

    # PreparedAudioEncode error codes 129 (invalid input) and 192 (non-finite output).
    completed_calls = []

    class _StubCompletion:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            pass

        def __call__(self):
            completed_calls.append(1)

    monkeypatch.setattr(voxtral_audio_state, "PreparedCompletion", _StubCompletion)
    audio_inputs = AudioInputs.allocate(torch.device("cpu"), max_chunks=1)
    state_1 = AudioState(
        inputs,
        prefill,
        requests,
        audio_token_id=AUDIO_TOKEN_ID,
        hidden=hidden,
        feature_slots=capacity,
        max_chunks=1,
    )
    frame = torch.zeros(1, dtype=torch.int32)
    seq = torch.zeros(1, dtype=torch.int64)
    emit_nan = {"flag": False}

    def _stub_encoder(audio_tensor, audio_length):
        feats = torch.ones((375, hidden), dtype=torch.bfloat16)
        if emit_nan["flag"]:
            feats[0, 0] = float("nan")
        valid = torch.where(audio_length > 0, torch.tensor([375], dtype=torch.int32), torch.tensor([0], dtype=torch.int32))
        return feats, valid

    encode_op = PreparedAudioEncode(_stub_encoder, audio_inputs, state_1, None, frame, seq)

    # Valid run with NaN garbage BEYOND audio_length succeeds!
    requests.status[1] = RUNNING
    requests.error_code[1] = 0
    audio_inputs.audio_slot[0] = 1
    audio_inputs.audio_generation[0] = 7
    audio_inputs.audio_feature_slot[0] = 0
    audio_inputs.audio_length[0] = 32
    audio_inputs.audio_tensor.zero_()
    audio_inputs.audio_tensor[0, 0, 32] = float("nan")
    encode_op()
    assert int(requests.status[1]) == RUNNING
    assert int(state_1.feature_owner_slot[0]) == 1
    assert int(state_1.feature_count[0]) == 375

    # NaN INSIDE live samples fails with error code 129.
    audio_inputs.audio_tensor[0, 0, 10] = float("nan")
    encode_op()
    assert int(requests.status[1]) == ERROR
    assert int(requests.error_code[1]) == ERR_AUDIO_INPUT_INVALID

    # OOB length fails with error code 129.
    requests.status[1] = RUNNING
    requests.error_code[1] = 0
    audio_inputs.audio_tensor.zero_()
    audio_inputs.audio_length[0] = AUDIO_CHUNK_SAMPLES + 1
    encode_op()
    assert int(requests.status[1]) == ERROR
    assert int(requests.error_code[1]) == ERR_AUDIO_INPUT_INVALID

    # Non-finite encoder output fails with error code 192.
    requests.status[1] = RUNNING
    requests.error_code[1] = 0
    audio_inputs.audio_length[0] = 32
    emit_nan["flag"] = True
    encode_op()
    assert int(requests.status[1]) == ERROR
    assert int(requests.error_code[1]) == ERR_AUDIO_OUTPUT_NONFINITE


def test_preparation_config_guards_and_failure_cleanup():
    from dataclasses import replace

    bad_chunk = replace(voxtral_recipe.RECIPE.parameters, max_audio_chunks=2, prefill_chunk=512)
    with pytest.raises(ValueError, match="prefill chunk of at least 750"):
        voxtral_bootstrap.PreparationConfig(parameters=bad_chunk)

    closed = []

    class _FakeSession:
        def __exit__(self, *args):
            closed.append("session")

    class _FakeClosable:
        def close(self):
            closed.append("closable")

    sess = _FakeSession()
    res = _FakeClosable()
    with pytest.raises(RuntimeError, match="boom"):
        with voxtral_bootstrap._close_on_failure(lambda: (sess, res, res)):
            raise RuntimeError("boom")
    assert closed == ["session", "closable"]


def test_audio_state_torch_compile_fullgraph_cpu():
    capacity, hidden = 4, 16
    inputs = SimpleNamespace(
        token_ids=torch.zeros(8, dtype=torch.int32),
        row_slot_ids=torch.tensor([0, -1, -1, -1], dtype=torch.int32),
        row_generations=torch.tensor([3, 0, 0, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
    )
    requests = SimpleNamespace(
        capacity=capacity,
        vocab_size=131_072,
        status=torch.tensor([RUNNING, 0, 0, 0], dtype=torch.int32),
        generation=torch.tensor([3, 0, 0, 0], dtype=torch.int64),
        consumed_tokens=torch.zeros(capacity, dtype=torch.int64),
    )
    prefill = PrefillAudioInputs.allocate(capacity, torch.device("cpu"))
    prefill.audio_feature_slots[0] = 0
    state = AudioState(
        inputs,
        prefill,
        requests,
        audio_token_id=AUDIO_TOKEN_ID,
        hidden=hidden,
        feature_slots=capacity,
        max_chunks=1,
    )
    state.feature_owner_slot[0] = 0
    state.feature_owner_generation[0] = 3
    state.feature_count[0] = 3
    state.arena[0, 0].fill_(1.0)
    state.arena[0, 1].fill_(2.0)
    state.arena[0, 2].fill_(3.0)

    validator = VoxtralPrefillValidator(state)
    compiled_validate = torch.compile(validator, backend="eager", fullgraph=True)

    tokens = torch.tensor([1, 3, 25, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 4, 34], dtype=torch.int32)
    lengths = torch.tensor([8], dtype=torch.int32)
    positions = torch.arange(8, dtype=torch.int64)
    metadata = SimpleNamespace(token_ids=tokens, lengths=lengths, positions=positions)

    def _inject_step(hidden_states):
        state.inject(metadata, hidden_states)
        return hidden_states

    compiled_inject = torch.compile(_inject_step, backend="eager", fullgraph=True)
    assert bool(compiled_validate(tokens, lengths).item())
    h = torch.full((8, hidden), -1.0, dtype=torch.bfloat16)
    compiled_inject(h)
    assert torch.all(h[3] == 1.0) and torch.all(h[4] == 2.0) and torch.all(h[5] == 3.0)
    assert int(state.feature_start_pos[0]) == 3
