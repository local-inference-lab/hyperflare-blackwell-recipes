# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, planning, numerical parity, and CUDA graph tests for Gemma 4 E2B/E4B audio."""

from __future__ import annotations

import os
from types import SimpleNamespace

import jinja2
import numpy as np
import pytest
import torch

from google.protobuf.json_format import ParseDict
from ignition import planning
from ignition.components.capacity import request_capacity
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING, RequestAdmission
from ignition.components.state import StateLayout
from ignition.preparation import runtime_core_pb2 as wire
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.recipes import recipes as official_recipes, resolve
from hyperflare_recipes.recipes.gemma4 import contract as gemma4_contract
from hyperflare_recipes.recipes.gemma4.audio import (
    AudioWeights,
    PreparedAudioEncoder,
    matches_supported_audio_contract,
    supports_audio_config,
)
from hyperflare_recipes.recipes.gemma4.audio_state import (
    AudioInputs,
    AudioState,
    PrefillAudioInputs,
    PreparedAudioEncode,
)
from hyperflare_recipes.recipes.gemma4.config import (
    AUDIO_CHANNELS,
    AUDIO_MAX_SAMPLES,
    AUDIO_MAX_TOKENS,
    AUDIO_SAMPLE_RATE,
    AUDIO_TOKEN_ID,
    AUDIO_TOWER_BYTES,
    AUDIO_UPLOAD_BYTES,
    PAGE_TOKENS,
    ModelConfig,
    audio_token_count,
    audio_tower_bytes,
)
from hyperflare_recipes.recipes.gemma4.weights import should_load_audio


def _e2b_audio_config() -> dict:
    return {
        "model_type": "gemma4_audio",
        "hidden_size": 1024,
        "num_hidden_layers": 12,
        "num_attention_heads": 8,
        "hidden_act": "silu",
        "subsampling_conv_channels": [128, 32],
        "conv_kernel_size": 5,
        "residual_weight": 0.5,
        "attention_chunk_size": 12,
        "attention_context_left": 13,
        "attention_context_right": 0,
        "attention_logit_cap": 50.0,
        "attention_invalid_logits_value": -1.0e9,
        "use_clipped_linears": True,
        "rms_norm_eps": 1e-6,
        "gradient_clipping": 1e10,
        "output_proj_dims": 1536,
    }


def _e2b_raw_with_audio() -> dict:
    from .test_gemma4 import _e2b_raw

    raw = _e2b_raw()
    raw["audio_config"] = _e2b_audio_config()
    raw["audio_token_id"] = AUDIO_TOKEN_ID
    raw["boa_token_id"] = 256_000
    raw["eoa_token_id"] = 258_883
    return raw


def _e4b_raw_with_audio() -> dict:
    from .test_gemma4 import _e4b_raw

    raw = _e4b_raw()
    raw["audio_config"] = _e2b_audio_config()
    raw["audio_token_id"] = AUDIO_TOKEN_ID
    raw["boa_token_id"] = 256_000
    raw["eoa_token_id"] = 258_883
    return raw


def test_gemma4_audio_config_and_support_detection():
    from .test_gemma4 import _dense_31b_raw, _gemma4_12b_raw, _moe_26b_raw

    e2b = ModelConfig.from_dict(_e2b_raw_with_audio())
    e4b = ModelConfig.from_dict(_e4b_raw_with_audio())
    assert supports_audio_config(e2b)
    assert supports_audio_config(e4b)
    assert e2b.audio_token_id == AUDIO_TOKEN_ID
    assert audio_tower_bytes(1536) == AUDIO_TOWER_BYTES + 1536 * 1536 * 2 == 614_368_768
    assert audio_tower_bytes(2560) == AUDIO_TOWER_BYTES + 2560 * 1536 * 2 == 617_514_496

    for factory in (_gemma4_12b_raw, _moe_26b_raw, _dense_31b_raw):
        cfg = ModelConfig.from_dict(factory())
        assert not supports_audio_config(cfg)
        assert not should_load_audio(cfg, {"model.audio_tower.output_proj.weight"})

    assert should_load_audio(e2b, {"model.audio_tower.output_proj.weight"}, include_audio=True)
    assert not should_load_audio(e2b, {"model.audio_tower.output_proj.weight"}, include_audio=False)
    # Supported audio_config with include_audio=True must still enter the strict loader
    # even when a tower tensor is missing so partial checkpoints fail closed.
    assert should_load_audio(e2b, {}, include_audio=True)

    # Default audio_token_id (258881) must also be validated against vocab_size when audio_config is present.
    small_vocab = _e2b_raw_with_audio()
    small_vocab.pop("audio_token_id", None)
    small_vocab["text_config"]["vocab_size"] = 32_768
    small_vocab["text_config"]["vocab_size_per_layer_input"] = 32_768
    with pytest.raises(ValueError, match="audio_token_id"):
        ModelConfig.from_dict(small_vocab)

    # Unsupported audio tower geometry and malformed/null numeric fields must fail closed.
    bad_audio = _e2b_audio_config()
    bad_audio["num_hidden_layers"] = 6
    assert not matches_supported_audio_contract(bad_audio)
    assert not matches_supported_audio_contract({**_e2b_audio_config(), "residual_weight": None})
    assert not matches_supported_audio_contract({**_e2b_audio_config(), "attention_logit_cap": None})
    assert not matches_supported_audio_contract({**_e2b_audio_config(), "residual_weight": True})
    assert not matches_supported_audio_contract({**_e2b_audio_config(), "attention_logit_cap": "bad"})
    bad_audio = _e2b_audio_config()
    bad_audio["use_clipped_linears"] = False
    assert not matches_supported_audio_contract(bad_audio)

    bad_raw = _e2b_raw_with_audio()
    bad_raw["audio_config"] = "invalid"
    with pytest.raises(ValueError, match="audio_config must be an object"):
        ModelConfig.from_dict(bad_raw)

    bad_tok = _e2b_raw_with_audio()
    bad_tok["audio_token_id"] = 999_999
    with pytest.raises(ValueError, match="audio_token_id"):
        ModelConfig.from_dict(bad_tok)


def test_audio_token_count_matches_transformers_and_jinja_templates():
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    from transformers.models.gemma4.processing_gemma4 import Gemma4Processor

    fe = Gemma4AudioFeatureExtractor()
    stub_proc = SimpleNamespace(feature_extractor=fe, audio_seq_length=AUDIO_MAX_TOKENS)
    env = jinja2.Environment(keep_trailing_newline=True)
    t_transcribe = env.from_string(gemma4_contract.GEMMA4_TRANSCRIPTION_TEMPLATE)
    t_translate = env.from_string(gemma4_contract.GEMMA4_TRANSLATION_TEMPLATE)

    for n_samples in (0, 1, 160, 161, 320, 480, 1_600, 16_000, 114_560, 240_000, 480_000):
        expected = Gemma4Processor._compute_audio_num_tokens(stub_proc, np.empty(n_samples, dtype=np.float32), 16_000)
        assert audio_token_count(n_samples) == expected, f"mismatch at n_samples={n_samples}"

        rendered_tr = t_transcribe.render(audio_samples=n_samples, language="en", prompt="Flare")
        rendered_tl = t_translate.render(audio_samples=n_samples, language="fr", prompt=None)
        assert rendered_tr.count("<|audio|>") == expected
        assert rendered_tl.count("<|audio|>") == expected
        assert rendered_tr.startswith(
            "<bos><|turn>user\nTranscribe the following speech in en. Context: Flare<|audio>"
        )
        assert rendered_tr.endswith("<audio|><turn|>\n<|turn>model\n")
        assert rendered_tl.startswith(
            "<bos><|turn>user\nTranslate the following speech from fr into English.<|audio>"
        )
        assert rendered_tl.endswith("<audio|><turn|>\n<|turn>model\n")

    # Oversized sample counts clamp cleanly at AUDIO_MAX_TOKENS (750).
    assert audio_token_count(600_000) == AUDIO_MAX_TOKENS
    assert t_transcribe.render(audio_samples=600_000, language=None, prompt=None).count("<|audio|>") == AUDIO_MAX_TOKENS


def test_gemma4_audio_contract_is_hybrid_and_validates_protobuf():
    layout = StateLayout.from_specs([
        ("layer0.key", (PAGE_TOKENS * 512,), torch.uint8),
        ("last_hidden", (1536,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pages = {"layer0.key": torch.zeros((2, PAGE_TOKENS * 512), dtype=torch.uint8)}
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

    raw_contract = gemma4_contract.prepare(
        signatures,
        {},
        pool,
        vocabulary=262_144,
        audio=True,
        audio_slots=4,
    )
    parsed = ParseDict(raw_contract, wire.ModelContract())

    assert parsed.audio_input.sample_rate == AUDIO_SAMPLE_RATE
    assert parsed.audio_input.channels == AUDIO_CHANNELS
    assert parsed.audio_input.max_samples == AUDIO_MAX_SAMPLES
    assert parsed.audio_input.feature_slots == 4

    # Hybrid contract: keeps chat/tools/reasoning alongside transcription + translation.
    assert parsed.frontend.assistant_marker == "<|turn>model\n"
    assert parsed.frontend.tools.kind == wire.GEMMA_CALL
    assert parsed.frontend.reasoning.kind == wire.CHANNEL_THOUGHT
    assert parsed.frontend.HasField("transcription")
    assert "<|audio|>" in parsed.frontend.transcription.prompt_template
    assert "<|audio|>" in parsed.frontend.transcription.translation_prompt_template
    assert parsed.frontend.transcription.default_max_tokens_per_second == 8
    assert parsed.frontend.transcription.default_max_tokens_offset == 32

    by_name = {g.graph: g for g in parsed.graphs}
    ae = by_name["audio_encode"]
    assert ae.kind == wire.AUDIO_ENCODE
    assert len(ae.state) == 0
    ae_sources = {inp.buffer: inp.source for inp in ae.inputs}
    assert ae_sources == {
        "audio_tensor": wire.AUDIO_TENSOR,
        "audio_length": wire.AUDIO_LENGTH,
        "audio_feature_slot": wire.AUDIO_FEATURE_SLOT,
        "audio_slot": wire.REQUEST_SLOT,
        "audio_generation": wire.REQUEST_GENERATION,
    }
    prefill_sources = {inp.buffer: inp.source for inp in by_name["prefill128"].inputs}
    assert prefill_sources["audio_feature_slots"] == wire.AUDIO_FEATURE_SLOT

    # Text-only contract omits audio_input and frontend.transcription.
    text_only = ParseDict(
        gemma4_contract.prepare({"prefill128": signatures["prefill128"]}, {}, pool, vocabulary=262_144, audio=False),
        wire.ModelContract(),
    )
    assert not text_only.HasField("audio_input")
    assert not text_only.frontend.HasField("transcription")


def test_gemma4_audio_parameters_cli_and_planning():
    from ignition.cli import parse_args, preparation

    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    all_recipes = official_recipes()

    for alias, hidden in (("gemma-4-e2b", 1536), ("gemma-4-e4b", 2560), ("gemma-4-e4b-nvfp4", 2560)):
        model = resolve(alias)
        args_default = parse_args(["export", alias, "--gpus", "0", "--no-mtp"], recipes=all_recipes)
        params_default = preparation.resolve_parameters(model, args_default)
        assert params_default.audio.enabled is True
        assert params_default.vision.language_model_only is False  # E2B/E4B clipped-linear vision is enabled by default

        args_no_audio = parse_args(["export", alias, "--gpus", "0", "--no-mtp", "--no-audio"], recipes=all_recipes)
        params_no_audio = preparation.resolve_parameters(model, args_no_audio)
        assert params_no_audio.audio.enabled is False
        assert params_no_audio.vision.language_model_only is False

        # --language-model-only and --no-audio are strictly orthogonal.
        args_lmo = parse_args(["export", alias, "--gpus", "0", "--no-mtp", "--language-model-only"], recipes=all_recipes)
        params_lmo = preparation.resolve_parameters(model, args_lmo)
        assert params_lmo.vision.language_model_only is True
        assert params_lmo.audio.enabled is True

        args_both_off = parse_args(
            ["export", alias, "--gpus", "0", "--no-mtp", "--language-model-only", "--no-audio"], recipes=all_recipes
        )
        params_both_off = preparation.resolve_parameters(model, args_both_off)
        assert params_both_off.vision.language_model_only is True
        assert params_both_off.audio.enabled is False

        plan_audio = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params_default, reserve_bytes=0)
        plan_no_audio = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params_no_audio, reserve_bytes=0)
        slots = request_capacity(params_default.max_concurrency)
        expected_delta = audio_tower_bytes(hidden) + AUDIO_UPLOAD_BYTES + slots * AUDIO_MAX_TOKENS * hidden * 2
        assert plan_audio.costs.graph_bytes - plan_no_audio.costs.graph_bytes == expected_delta
        assert plan_audio.costs.state_row_bytes == plan_no_audio.costs.state_row_bytes
        assert plan_audio.costs.page_bytes == plan_no_audio.costs.page_bytes

        # Round-trip reproduction arguments across default, --no-audio, --language-model-only, and both.
        for expected_lmo, expected_audio, cli_args in (
            (False, True, ["export", alias, "--gpus", "0", "--no-mtp"]),
            (False, False, ["export", alias, "--gpus", "0", "--no-mtp", "--no-audio"]),
            (True, True, ["export", alias, "--gpus", "0", "--no-mtp", "--language-model-only"]),
            (True, False, ["export", alias, "--gpus", "0", "--no-mtp", "--language-model-only", "--no-audio"]),
        ):
            p0 = preparation.resolve_parameters(model, parse_args(cli_args, recipes=all_recipes))
            pl0 = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=p0, reserve_bytes=0)
            repro = p0.reproduction_args(pl0.parameter_context)
            p1 = preparation.resolve_parameters(
                model, parse_args(["export", alias, "--gpus", "0", *repro], recipes=all_recipes)
            )
            assert p1.vision.language_model_only is expected_lmo, f"{alias} {cli_args} repro={repro}"
            assert p1.audio.enabled is expected_audio, f"{alias} {cli_args} repro={repro}"

    # Non-audio checkpoints (12B/26B/31B) keep audio disabled with zero extra cost and no spurious CLI args.
    from ignition.parameters import ParameterContext, ParameterScope

    e2b_model = resolve("gemma-4-e2b")
    e2b_ctx = ParameterContext(recipe=e2b_model.recipe, checkpoint=e2b_model.checkpoint)
    e2b_params = preparation.resolve_parameters(
        e2b_model, parse_args(["export", "gemma-4-e2b", "--gpus", "0", "--no-mtp"], recipes=all_recipes)
    )
    manifest_map = {k: (scope, val) for k, scope, val in e2b_params.manifest_parameters(e2b_ctx)}
    assert manifest_map["audio_encoder"] == (ParameterScope.COMBINE, True)
    assert "--no-audio" in e2b_params.audio.capacity_relief_options(e2b_ctx)
    restored_no_audio = e2b_model.recipe.parameters.from_manifest({"audio_encoder": False})
    assert restored_no_audio.audio.enabled is False

    for alias in ("gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b"):
        model = resolve(alias)
        args = parse_args(["export", alias, "--gpus", "0", "--no-mtp"], recipes=all_recipes)
        params = preparation.resolve_parameters(model, args)
        assert params.audio.enabled is False
        plan = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params, reserve_bytes=0)
        assert plan.parameters.audio.enabled is False
        assert plan.to_dict()["audio_encoder"] is False
        ctx = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint)
        assert "--no-audio" not in params.reproduction_args(ctx)
        assert "no audio" not in params.status_parts(ctx)
        assert params.audio.capacity_relief_options(ctx) == []


def test_prepare_rank_fails_closed_when_audio_enabled_without_tower(monkeypatch, tmp_path):
    from dataclasses import replace
    from hyperflare_recipes.recipes.gemma4 import bootstrap, recipe as gemma4_recipe

    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", lambda snapshot: SimpleNamespace(shard_paths=()))
    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        lambda *args, **kwargs: SimpleNamespace(
            vision=None,
            audio=None,
            draft=None,
            config=SimpleNamespace(text={"max_position_embeddings": 8192}),
        ),
    )

    params = replace(
        bootstrap.RECIPE.parameters,
        speculation=None,
        vision=replace(bootstrap.RECIPE.parameters.vision, language_model_only=True),
        audio=replace(bootstrap.RECIPE.parameters.audio, enabled=True),
    )
    with pytest.raises(ValueError, match="12-layer 1024-dim USM Conformer audio tower"):
        bootstrap.prepare_rank(tmp_path, bootstrap.PreparationConfig(draft_checkpoint=None, parameters=params))

    # When weights.audio is present, prefill_chunk_size < AUDIO_MAX_TOKENS fails closed (also verifies AUDIO_MAX_TOKENS import).
    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        lambda *args, **kwargs: SimpleNamespace(
            vision=None,
            audio=object(),
            draft=None,
            config=SimpleNamespace(text={"max_position_embeddings": 8192}),
        ),
    )
    small_chunk_params = replace(params, prefill_chunk=512)
    with pytest.raises(ValueError, match=f"prefill chunk of at least {AUDIO_MAX_TOKENS}"):
        bootstrap.prepare_rank(tmp_path, bootstrap.PreparationConfig(draft_checkpoint=None, parameters=small_chunk_params))

    # Programmatic planning.fit(..., parameters=RECIPE.parameters) + RECIPE.prepare() normalizes
    # audio.enabled=False on non-audio checkpoints (e.g. gemma-4-31b).
    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    model_31b = resolve("gemma-4-31b")
    plan_31b = planning.fit(
        model_31b.recipe,
        model_31b.checkpoint,
        (gpu,),
        parameters=replace(model_31b.recipe.parameters, speculation=None),
        reserve_bytes=0,
    )
    captured = {}
    monkeypatch.setattr(
        bootstrap,
        "prepare",
        lambda snapshot, cfg, **kwargs: captured.setdefault("config", cfg),
    )
    gemma4_recipe.prepare(tmp_path, plan_31b, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert captured["config"].audio_enabled is False


def test_replacement_checkpoint_audio_costs_use_inspected_geometry(tmp_path):
    from dataclasses import replace
    import json
    import pickle
    from ignition.cli import parse_args, preparation

    from .test_gemma4 import _e4b_raw
    from hyperflare_recipes.recipes.gemma4.recipe import Gemma4Checkpoint, _inspect_replacement

    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    all_recipes = official_recipes()
    e2b_model = resolve("gemma-4-e2b")

    # Case 1: E4B audio checkpoint inspected under the gemma-4-e2b alias must charge E4B width (2560),
    # not 1536, and preserve audio_hidden across pickle (e.g. prepare_group worker processes).
    e4b_dir = tmp_path / "local_e4b_audio"
    e4b_dir.mkdir()
    (e4b_dir / "config.json").write_text(json.dumps(_e4b_raw_with_audio()))
    base_cp = replace(e2b_model.checkpoint, repository=str(e4b_dir), revision="local", stored_bytes=15_992_595_884)
    inspected = _inspect_replacement(e4b_dir, base_cp)
    assert isinstance(inspected, Gemma4Checkpoint)
    assert inspected.audio_hidden == 2560
    inspected = pickle.loads(pickle.dumps(inspected))
    assert inspected.audio_hidden == 2560
    p_on = preparation.resolve_parameters(
        replace(e2b_model, checkpoint=inspected),
        parse_args(["export", "gemma-4-e2b", "--gpus", "0", "--no-mtp"], recipes=all_recipes),
    )
    p_off = preparation.resolve_parameters(
        replace(e2b_model, checkpoint=inspected),
        parse_args(["export", "gemma-4-e2b", "--gpus", "0", "--no-mtp", "--no-audio"], recipes=all_recipes),
    )
    plan_on = planning.fit(e2b_model.recipe, inspected, (gpu,), parameters=p_on, reserve_bytes=0)
    plan_off = planning.fit(e2b_model.recipe, inspected, (gpu,), parameters=p_off, reserve_bytes=0)
    slots = request_capacity(p_on.max_concurrency)
    expected_e4b_delta = audio_tower_bytes(2560) + AUDIO_UPLOAD_BYTES + slots * AUDIO_MAX_TOKENS * 2560 * 2
    assert plan_on.costs.graph_bytes - plan_off.costs.graph_bytes == expected_e4b_delta

    # Case 2: Audio-free replacement inspected under gemma-4-e2b alias must clear audio_hidden and charge zero audio bytes
    # even after pickling across worker processes.
    no_audio_dir = tmp_path / "local_e4b_text_only"
    no_audio_dir.mkdir()
    (no_audio_dir / "config.json").write_text(json.dumps(_e4b_raw()))
    base_cp2 = replace(e2b_model.checkpoint, repository=str(no_audio_dir), revision="local2", stored_bytes=14_000_000_000)
    inspected2 = _inspect_replacement(no_audio_dir, base_cp2)
    assert isinstance(inspected2, Gemma4Checkpoint)
    assert inspected2.audio_hidden is None
    inspected2 = pickle.loads(pickle.dumps(inspected2))
    assert inspected2.audio_hidden is None
    p2_on = preparation.resolve_parameters(
        replace(e2b_model, checkpoint=inspected2),
        parse_args(["export", "gemma-4-e2b", "--gpus", "0", "--no-mtp"], recipes=all_recipes),
    )
    p2_off = preparation.resolve_parameters(
        replace(e2b_model, checkpoint=inspected2),
        parse_args(["export", "gemma-4-e2b", "--gpus", "0", "--no-mtp", "--no-audio"], recipes=all_recipes),
    )
    plan2_on = planning.fit(e2b_model.recipe, inspected2, (gpu,), parameters=p2_on, reserve_bytes=0)
    plan2_off = planning.fit(e2b_model.recipe, inspected2, (gpu,), parameters=p2_off, reserve_bytes=0)
    assert plan2_on.costs.graph_bytes == plan2_off.costs.graph_bytes
    assert plan2_on.to_dict()["audio_encoder"] is False


def test_gemma4_audio_frontend_cpu_shape_and_finiteness():
    from hyperflare_recipes.recipes.gemma4.audio import Gemma4AudioFrontend
    from hyperflare_recipes.recipes.gemma4.config import (
        AUDIO_HOP_LENGTH,
        AUDIO_MAX_MEL_FRAMES,
        AUDIO_MAX_SAMPLES,
        AUDIO_NUM_MEL_BINS,
    )

    frontend = Gemma4AudioFrontend(torch.device("cpu"))
    pcm = torch.zeros(AUDIO_MAX_SAMPLES, dtype=torch.float32)
    t = torch.arange(16_000, dtype=torch.float32) / 16_000.0
    pcm[:16_000] = 0.25 * torch.sin(2.0 * torch.pi * 440.0 * t)
    log_mel, mask = frontend(pcm, torch.tensor([16_000], dtype=torch.int32))
    assert log_mel.shape == (1, AUDIO_MAX_MEL_FRAMES, AUDIO_NUM_MEL_BINS)
    assert log_mel.dtype == torch.bfloat16
    assert mask.shape == (1, AUDIO_MAX_MEL_FRAMES)
    assert torch.isfinite(log_mel).all()
    assert int(mask.sum().item()) == (16_000 - 1) // AUDIO_HOP_LENGTH


def test_combined_prefill_validator_serializes_for_compile_pool():
    import pickle
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.gemma4.audio_state import CombinedPrefillValidator

    class _StubState:
        def __init__(self, result: bool):
            self.result = result

        def validate_prefill(self, tokens, lengths):
            return torch.tensor(self.result, dtype=torch.bool)

    validator = CombinedPrefillValidator(
        SimpleNamespace(validate_prefill=None),
        SimpleNamespace(validate_prefill=None),
    )
    assert validator.vision_state is not None and validator.audio_state is not None

    # Module-level CombinedPrefillValidator must be picklable (no <locals>.<lambda>) for CompilePool.
    v_pickled = pickle.loads(pickle.dumps(CombinedPrefillValidator(None, None)))
    assert isinstance(v_pickled, CombinedPrefillValidator)
    # Direct combination logic check.
    v_both = CombinedPrefillValidator(_StubState(True), _StubState(False))
    assert not bool(v_both(torch.zeros(1), torch.ones(1)).item())
    v_ok = CombinedPrefillValidator(_StubState(True), _StubState(True))
    assert bool(v_ok(torch.zeros(1), torch.ones(1)).item())


def test_audio_weights_loader_loads_752_tensors_and_rejects_bad_dtype_or_shape():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig, Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel, Gemma4MultimodalEmbedder

    audio_cfg = Gemma4AudioConfig.from_dict(_e2b_audio_config())
    text_cfg = Gemma4TextConfig(hidden_size=1536)
    with torch.device("meta"):
        meta_mod = Gemma4AudioModel(audio_cfg)
        meta_emb = Gemma4MultimodalEmbedder(audio_cfg, text_cfg)

    store = {}
    for k, v in meta_mod.state_dict().items():
        store[f"model.audio_tower.{k}"] = torch.zeros(v.shape, dtype=torch.bfloat16)
    store["model.embed_audio.embedding_projection.weight"] = torch.zeros((1536, 1536), dtype=torch.bfloat16)
    assert len(store) == 752

    class _FakeLoader:
        def __init__(self, tensors):
            self._tensors = tensors

        def load_tensors(self, names):
            return tuple(self._tensors[name] for name in names)

        def load_tensor(self, name):
            return self._tensors[name]

    loaded = AudioWeights.from_checkpoint(_FakeLoader(store), _e2b_audio_config(), {"hidden_size": 1536})
    assert len(loaded.parameters) == 271
    assert len(loaded.buffers) == 480
    assert loaded.projection.shape == (1536, 1536)

    # Wrong parameter dtype fails closed.
    bad_dtype = dict(store)
    bad_dtype["model.audio_tower.output_proj.weight"] = torch.zeros((1536, 1024), dtype=torch.float32)
    with pytest.raises(ValueError, match="BF16"):
        AudioWeights.from_checkpoint(_FakeLoader(bad_dtype), _e2b_audio_config(), {"hidden_size": 1536})

    # Wrong projection shape fails closed.
    bad_shape = dict(store)
    bad_shape["model.embed_audio.embedding_projection.weight"] = torch.zeros((2560, 1536), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="audio projection"):
        AudioWeights.from_checkpoint(_FakeLoader(bad_shape), _e2b_audio_config(), {"hidden_size": 1536})

    # NaN clip-bound buffer fails closed.
    nan_buf_key = next(k for k in store if k.endswith(".input_min"))
    bad_nan = dict(store)
    bad_nan[nan_buf_key] = torch.tensor(float("nan"), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="NaN"):
        AudioWeights.from_checkpoint(_FakeLoader(bad_nan), _e2b_audio_config(), {"hidden_size": 1536})

    # Partial tower (missing output_proj.weight) fails closed instead of silently dropping audio.
    partial = dict(store)
    partial.pop("model.audio_tower.output_proj.weight")
    with pytest.raises(KeyError, match="output_proj.weight"):
        AudioWeights.from_checkpoint(_FakeLoader(partial), _e2b_audio_config(), {"hidden_size": 1536})


def test_audio_state_owner_binding_restore_parity_and_multi_slot_isolation_cpu():
    capacity, hidden = 4, 16
    inputs = SimpleNamespace(
        token_ids=torch.zeros(12, dtype=torch.int32),
        row_slot_ids=torch.tensor([1, -1, -1, -1], dtype=torch.int32),
        row_generations=torch.tensor([7, 0, 0, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
    )
    requests = SimpleNamespace(
        capacity=capacity,
        vocab_size=262_144,
        status=torch.tensor([RUNNING, RUNNING, 0, 0], dtype=torch.int32),
        generation=torch.tensor([5, 7, 0, 0], dtype=torch.int64),
        consumed_tokens=torch.zeros(capacity, dtype=torch.int64),
    )
    prefill = PrefillAudioInputs.allocate(capacity, torch.device("cpu"))
    state = AudioState(inputs, prefill, requests, audio_token_id=AUDIO_TOKEN_ID, hidden=hidden, feature_slots=capacity)

    # Populate two feature slots simultaneously for two distinct requests:
    # - feature slot 0 owned by (req_slot=0, gen=5), 3 features (values 100..102)
    # - feature slot 2 owned by (req_slot=1, gen=7), 5 features (values 10..14)
    state.feature_owner_slot[0] = 0
    state.feature_owner_generation[0] = 5
    state.feature_count[0] = 3
    state.feature_start_pos[0] = -1
    for idx in range(3):
        state.arena[0, idx].fill_(float(idx + 100))

    state.feature_owner_slot[2] = 1
    state.feature_owner_generation[2] = 7
    state.feature_count[2] = 5
    state.feature_start_pos[2] = -1
    for idx in range(5):
        state.arena[2, idx].fill_(float(idx + 10))

    # Cross-slot mismatch: req_slot=1 (gen=7) supplied with feature_slot=0 (owned by req_slot=0) MUST fail!
    prefill.audio_feature_slots[0] = 0
    tokens_c1 = torch.tensor([10, 20, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID], dtype=torch.int32)
    lengths_c1 = torch.tensor([5], dtype=torch.int32)
    pos_c1 = torch.arange(6, dtype=torch.int64)
    assert not bool(state.validate_prefill(tokens_c1, lengths_c1))
    hidden_bad = torch.full((6, hidden), -9.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c1, lengths=lengths_c1, positions=pos_c1), hidden_bad)
    assert torch.all(hidden_bad == -9.0)  # zero cross-slot injection!

    # Correct feature_slot=2 for req_slot=1: Chunk 1 (positions 0..4, audio at 2,3,4 -> features 0,1,2)
    prefill.audio_feature_slots[0] = 2
    requests.consumed_tokens[1] = 0
    assert bool(state.validate_prefill(tokens_c1, lengths_c1))
    hidden_c1 = torch.full((6, hidden), -1.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c1, lengths=lengths_c1, positions=pos_c1), hidden_c1)
    assert torch.all(hidden_c1[0] == -1.0)
    assert torch.all(hidden_c1[1] == -1.0)
    assert torch.all(hidden_c1[2] == 10.0)
    assert torch.all(hidden_c1[3] == 11.0)
    assert torch.all(hidden_c1[4] == 12.0)
    assert torch.all(hidden_c1[5] == -1.0)
    assert int(state.feature_start_pos[2]) == 2

    # Chunk 2 (positions 5..8, audio at 5,6 -> features 3,4)
    requests.consumed_tokens[1] = 5
    tokens_c2 = torch.tensor([AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 30, 40], dtype=torch.int32)
    lengths_c2 = torch.tensor([4], dtype=torch.int32)
    pos_c2 = torch.arange(5, 9, dtype=torch.int64)
    assert bool(state.validate_prefill(tokens_c2, lengths_c2))
    hidden_c2 = torch.full((4, hidden), -2.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c2, lengths=lengths_c2, positions=pos_c2), hidden_c2)
    assert torch.all(hidden_c2[0] == 13.0)
    assert torch.all(hidden_c2[1] == 14.0)
    assert torch.all(hidden_c2[2] == -2.0)
    assert torch.all(hidden_c2[3] == -2.0)

    # Same-generation rewind: restore consumed_tokens back to 5 with latched feature_start_pos=2 -> bit-exact!
    requests.consumed_tokens[1] = 5
    assert bool(state.validate_prefill(tokens_c2, lengths_c2))
    hidden_restored = torch.full((4, hidden), -2.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c2, lengths=lengths_c2, positions=pos_c2), hidden_restored)
    assert torch.equal(hidden_restored, hidden_c2)

    # Cross-generation mid-clip restore after re-encoding (feature_start_pos reset to -1) MUST
    # fail closed rather than silently shifting audio features 0..1 onto positions 5..6.
    state.feature_start_pos[2] = -1
    requests.consumed_tokens[1] = 5
    assert not bool(state.validate_prefill(tokens_c2, lengths_c2))

    # By contrast, a complete clip starting right at chunk boundary base_pos=5 (all 5 audio
    # tokens present in the chunk) passes validate_prefill and latches start_pos=5.
    full_clip_at_boundary = torch.tensor([AUDIO_TOKEN_ID] * 5 + [99], dtype=torch.int32)
    assert bool(state.validate_prefill(full_clip_at_boundary, torch.tensor([6], dtype=torch.int32)))
    state.feature_start_pos[2] = 2

    # zero_tensors() excludes -1-initialized feature_owner_slot and feature_start_pos.
    zero_ids = {id(t) for t in state.zero_tensors()}
    assert {id(state.arena), id(state.feature_owner_generation), id(state.feature_count)} == zero_ids
    assert id(state.feature_owner_slot) not in zero_ids
    assert id(state.feature_start_pos) not in zero_ids

    # Non-contiguous audio tokens within a chunk fail validate_prefill.
    state.feature_start_pos[2] = -1
    requests.consumed_tokens[1] = 0
    gapped = torch.tensor([10, AUDIO_TOKEN_ID, 20, AUDIO_TOKEN_ID], dtype=torch.int32)
    assert not bool(state.validate_prefill(gapped, torch.tensor([4], dtype=torch.int32)))

    # Continuation chunk with a leading text gap inside a latched clip fails validate_prefill.
    state.feature_start_pos[2] = 2
    requests.consumed_tokens[1] = 5
    gapped_cont = torch.tensor([20, AUDIO_TOKEN_ID, 30, 40], dtype=torch.int32)
    assert not bool(state.validate_prefill(gapped_cont, torch.tensor([4], dtype=torch.int32)))

    # Exceeding published audio token count (position 7 -> audio_idx=5 >= count=5) fails validate_prefill.
    requests.consumed_tokens[1] = 7
    extra = torch.tensor([AUDIO_TOKEN_ID], dtype=torch.int32)
    assert not bool(state.validate_prefill(extra, torch.tensor([1], dtype=torch.int32)))

    # Feature slot reuse by a new generation invalidates old generation and binds new owner cleanly.
    state.feature_owner_slot[2] = 1
    state.feature_owner_generation[2] = 99
    state.feature_count[2] = 2
    state.feature_start_pos[2] = -1
    requests.consumed_tokens[1] = 0
    assert not bool(state.validate_prefill(tokens_c1, lengths_c1))  # gen 7 != 99

    # Text-only chunk with audio_feature_slots=-1 passes validation and leaves hidden untouched.
    prefill.audio_feature_slots[0] = -1
    text_only = torch.tensor([10, 20, 30], dtype=torch.int32)
    assert bool(state.validate_prefill(text_only, torch.tensor([3], dtype=torch.int32)))
    hidden_txt = torch.full((3, hidden), 3.0, dtype=torch.bfloat16)
    state.inject(
        SimpleNamespace(token_ids=text_only, lengths=torch.tensor([3], dtype=torch.int32), positions=torch.arange(3)),
        hidden_txt,
    )
    assert torch.all(hidden_txt == 3.0)


    # inject() is a no-op when live_rows == 0 or request status != RUNNING.
    prefill.audio_feature_slots[0] = 2
    state.feature_owner_slot[2] = 1
    state.feature_owner_generation[2] = 7
    state.feature_count[2] = 5
    state.feature_start_pos[2] = -1
    inputs.live_rows[0] = 0
    hidden_noop = torch.full((6, hidden), 4.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c1, lengths=lengths_c1, positions=pos_c1), hidden_noop)
    assert torch.all(hidden_noop == 4.0)
    assert int(state.feature_start_pos[2]) == -1
    inputs.live_rows[0] = 1
    requests.status[1] = 0
    state.inject(SimpleNamespace(token_ids=tokens_c1, lengths=lengths_c1, positions=pos_c1), hidden_noop)
    assert torch.all(hidden_noop == 4.0)
    assert int(state.feature_start_pos[2]) == -1


def test_prepared_decoder_injects_audio_and_masks_ple_token_ids():
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.gemma4.decoder import PreparedDecoder

    hidden_dim, ple_dim, capacity = 4, 2, 2
    inputs = SimpleNamespace(
        token_ids=torch.zeros(4, dtype=torch.int32),
        row_slot_ids=torch.tensor([0, -1], dtype=torch.int32),
        row_generations=torch.tensor([3, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
    )
    requests = SimpleNamespace(
        capacity=capacity,
        vocab_size=262_144,
        status=torch.tensor([RUNNING, 0], dtype=torch.int32),
        generation=torch.tensor([3, 0], dtype=torch.int64),
        consumed_tokens=torch.zeros(capacity, dtype=torch.int64),
    )
    prefill = PrefillAudioInputs.allocate(capacity, torch.device("cpu"))
    prefill.audio_feature_slots[0] = 0
    audio_state = AudioState(
        inputs, prefill, requests, audio_token_id=AUDIO_TOKEN_ID, hidden=hidden_dim, feature_slots=capacity
    )
    audio_state.feature_owner_slot[0] = 0
    audio_state.feature_owner_generation[0] = 3
    audio_state.feature_count[0] = 2
    audio_state.feature_start_pos[0] = -1
    audio_state.arena[0, 0] = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.bfloat16)
    audio_state.arena[0, 1] = torch.tensor([50.0, 60.0, 70.0, 80.0], dtype=torch.bfloat16)

    seen_ple_ids = []
    seen_hidden = []

    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.sliding_inv_freq = decoder.full_inv_freq = torch.ones(1)
    decoder.embedding = lambda *, token_ids, num_rows: torch.ones((token_ids.numel(), hidden_dim), dtype=torch.bfloat16)
    decoder.embed_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.vision = None
    decoder.audio = audio_state
    decoder.config = SimpleNamespace(
        ple_vocabulary=262_144, pad_token_id=0, text={"pad_token_id": 0}, num_layers=1, ple_dim=ple_dim
    )
    decoder.ple_embed_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.ple_input_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.ple_combine_scale = torch.tensor(1.0, dtype=torch.bfloat16)

    def _ple_embed(*, token_ids, num_rows):
        seen_ple_ids.append(token_ids.clone())
        return torch.zeros((token_ids.numel(), ple_dim), dtype=torch.bfloat16)

    decoder.ple_embedding = _ple_embed
    decoder.ple_model_proj = lambda h: (seen_hidden.append(h.clone()) or torch.zeros((h.shape[0], ple_dim), dtype=torch.bfloat16))
    decoder.layers = []
    decoder.weights = SimpleNamespace(
        norm=torch.ones(hidden_dim, dtype=torch.bfloat16),
        ple=SimpleNamespace(norm=torch.ones(ple_dim, dtype=torch.bfloat16)),
    )
    decoder.eps = 1e-6
    decoder.softcap = None
    decoder.scoring = None
    decoder.head = lambda s: s.clone()

    ids = torch.tensor([42, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 99], dtype=torch.int32)
    m = Metadata.pack(
        torch.tensor([0]),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([1]),
        torch.zeros((1, 1), dtype=torch.int32),
        ids[None],
        torch.tensor([1], dtype=torch.int32),
        token_capacity=4,
        sample_count=1,
    )
    decoder(m)

    # PLE token lookup must replace audio placeholder IDs with pad_token_id (0) while keeping text tokens.
    assert seen_ple_ids[0].tolist() == [42, 0, 0, 99]
    # PLE model projection must observe post-injection audio embeddings.
    assert torch.equal(seen_hidden[0][1], audio_state.arena[0, 0])
    assert torch.equal(seen_hidden[0][2], audio_state.arena[0, 1])

    # Simultaneous vision + audio PLE masking handles non-zero pad_token_id, None, and out-of-range values.
    IMAGE_TOKEN_ID = 258_880

    class _MockVision:
        image_token = IMAGE_TOKEN_ID

        def inject(self, metadata, hidden):
            pass

    decoder.vision = _MockVision()
    mixed_ids = torch.tensor([42, IMAGE_TOKEN_ID, AUDIO_TOKEN_ID, 99], dtype=torch.int32)
    m_mixed = Metadata.pack(
        torch.tensor([0]),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([1]),
        torch.zeros((1, 1), dtype=torch.int32),
        mixed_ids[None],
        torch.tensor([1], dtype=torch.int32),
        token_capacity=4,
        sample_count=1,
    )
    for pad_val, expected_pad in ((7, 7), (None, 0), (999_999, 0)):
        seen_ple_ids.clear()
        audio_state.feature_start_pos[0] = -1
        decoder.config = SimpleNamespace(
            ple_vocabulary=262_144, pad_token_id=0, text={"pad_token_id": pad_val}, num_layers=1, ple_dim=ple_dim
        )
        decoder(m_mixed)
        assert seen_ple_ids[0].tolist() == [42, expected_pad, expected_pad, 99]


def test_audio_state_and_decoder_torch_compile_fullgraph():
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.gemma4.decoder import PreparedDecoder

    hidden_dim, ple_dim, capacity = 4, 2, 2
    inputs = SimpleNamespace(
        token_ids=torch.zeros(4, dtype=torch.int32),
        row_slot_ids=torch.tensor([0, -1], dtype=torch.int32),
        row_generations=torch.tensor([5, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
    )
    requests = SimpleNamespace(
        capacity=capacity,
        vocab_size=262_144,
        status=torch.tensor([RUNNING, 0], dtype=torch.int32),
        generation=torch.tensor([5, 0], dtype=torch.int64),
        consumed_tokens=torch.zeros(capacity, dtype=torch.int64),
    )
    prefill = PrefillAudioInputs.allocate(capacity, torch.device("cpu"))
    prefill.audio_feature_slots[0] = 0
    audio_state = AudioState(
        inputs, prefill, requests, audio_token_id=AUDIO_TOKEN_ID, hidden=hidden_dim, feature_slots=capacity
    )
    audio_state.feature_owner_slot[0] = 0
    audio_state.feature_owner_generation[0] = 5
    audio_state.feature_count[0] = 2
    audio_state.feature_start_pos[0] = -1
    audio_state.arena[0, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
    audio_state.arena[0, 1] = torch.tensor([5.0, 6.0, 7.0, 8.0], dtype=torch.bfloat16)

    # Combined vision_state & audio_state validate_prefill predicate compiles with fullgraph=True.
    class _DummyVision:
        image_token = 258880

        def validate_prefill(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
            return (tokens >= 0).all()

        def inject(self, metadata, hidden: torch.Tensor) -> None:
            pass

    vision_state = _DummyVision()
    combined_validate = torch.compile(
        lambda t, l: vision_state.validate_prefill(t, l) & audio_state.validate_prefill(t, l),
        backend="eager",
        fullgraph=True,
    )
    ids = torch.tensor([42, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 99], dtype=torch.int32)
    lengths = torch.tensor([4], dtype=torch.int32)
    assert bool(combined_validate(ids, lengths))

    # PreparedDecoder prefill path (AudioState.inject + PLE masking) compiles with fullgraph=True.
    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.sliding_inv_freq = decoder.full_inv_freq = torch.ones(1)
    decoder.embedding = lambda *, token_ids, num_rows: torch.ones((token_ids.numel(), hidden_dim), dtype=torch.bfloat16)
    decoder.embed_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.vision = None
    decoder.audio = audio_state
    decoder.config = SimpleNamespace(
        ple_vocabulary=262_144, pad_token_id=0, text={"pad_token_id": 0}, num_layers=1, ple_dim=ple_dim
    )
    decoder.ple_embed_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.ple_input_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.ple_combine_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.ple_embedding = lambda *, token_ids, num_rows: torch.zeros((token_ids.numel(), ple_dim), dtype=torch.bfloat16)
    decoder.ple_model_proj = lambda h: torch.zeros((h.shape[0], ple_dim), dtype=torch.bfloat16)
    decoder.layers = []
    decoder.weights = SimpleNamespace(
        norm=torch.ones(hidden_dim, dtype=torch.bfloat16),
        ple=SimpleNamespace(norm=torch.ones(ple_dim, dtype=torch.bfloat16)),
    )
    decoder.eps = 1e-6
    decoder.softcap = None
    decoder.scoring = None
    decoder.head = lambda s: s.clone()

    m = Metadata.pack(
        torch.tensor([0]),
        lengths,
        torch.tensor([1]),
        torch.zeros((1, 1), dtype=torch.int32),
        ids[None],
        torch.tensor([1], dtype=torch.int32),
        token_capacity=4,
        sample_count=1,
    )
    compiled_decoder = torch.compile(decoder, backend="eager", fullgraph=True)
    out = compiled_decoder(m)
    assert out[0].shape == (1, hidden_dim)
    assert int(audio_state.feature_start_pos[0]) == 1


_RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


@pytest.mark.skipif(not _RUN_CUDA, reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host to run GPU audio parity tests")
def test_gemma4_audio_encoder_cuda_numerical_parity_and_graph_capture():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig, Gemma4TextConfig
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4AudioModel,
        Gemma4AudioRelPositionalEncoding,
        Gemma4MultimodalEmbedder,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(1234)

    audio_cfg = Gemma4AudioConfig.from_dict(_e2b_audio_config())
    text_cfg = Gemma4TextConfig(hidden_size=1536)
    ref_model = Gemma4AudioModel(audio_cfg).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    ref_embed = Gemma4MultimodalEmbedder(audio_cfg, text_cfg).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    # Restore FP32 non-persistent sinusoidal timescales and softcap matching constructor precision.
    ref_model.rel_pos_enc = Gemma4AudioRelPositionalEncoding(audio_cfg).to(device)
    for layer in ref_model.layers:
        layer.self_attn.register_buffer(
            "softcap",
            torch.tensor(audio_cfg.attention_logit_cap, dtype=torch.float32, device=device),
            persistent=False,
        )

    # Populate finite BF16 clip bounds so Gemma4ClippableLinear clamping executes identically on both paths.
    for mod in ref_model.modules():
        if hasattr(mod, "input_min"):
            mod.input_min.fill_(-8.0)
            mod.input_max.fill_(8.0)
            mod.output_min.fill_(-8.0)
            mod.output_max.fill_(8.0)

    param_names = {k for k, _ in ref_model.named_parameters()}
    sd = ref_model.state_dict()
    weights = AudioWeights(
        parameters={k: v.detach().clone() for k, v in sd.items() if k in param_names},
        buffers={k: v.detach().clone() for k, v in sd.items() if k not in param_names},
        projection=ref_embed.embedding_projection.weight.detach().clone(),
    )

    with torch.device("meta"):
        our_mod = Gemma4AudioModel(audio_cfg)
        our_emb = Gemma4MultimodalEmbedder(audio_cfg, text_cfg)
    our_mod.eval().requires_grad_(False)
    our_emb.eval().requires_grad_(False)
    encoder = PreparedAudioEncoder(our_mod, our_emb, weights, device=device)

    fe = Gemma4AudioFeatureExtractor()
    with torch.no_grad():
        for n_samples in (320, 1_600, 16_000, 114_560, 480_000):
            rng = np.random.default_rng(n_samples)
            wav = (rng.standard_normal(n_samples) * 0.2).astype(np.float32)
            ref_in = fe([wav], return_tensors="pt")
            ref_out = ref_model(
                ref_in["input_features"].to(device=device, dtype=torch.bfloat16),
                ref_in["input_features_mask"].to(device=device),
            )
            ref_proj = ref_embed(inputs_embeds=ref_out.last_hidden_state)[0]
            ref_valid = int(ref_out.attention_mask.sum().item())

            pcm_buf = torch.zeros((1, 1, AUDIO_MAX_SAMPLES), dtype=torch.float32, device=device)
            pcm_buf[0, 0, :n_samples].copy_(torch.from_numpy(wav))
            len_buf = torch.tensor([n_samples], dtype=torch.int32, device=device)
            got_feats, got_valid = encoder(pcm_buf, len_buf)

            # Bit-exact match against canonical Gemma4AudioModel + Gemma4MultimodalEmbedder at fixed shape.
            our_mel, our_mask = encoder.frontend(pcm_buf, len_buf)
            fixed_ref = ref_embed(inputs_embeds=ref_model(our_mel, our_mask).last_hidden_state)[0]
            assert torch.equal(got_feats[:ref_valid], fixed_ref[:ref_valid])

            assert int(got_valid.item()) == ref_valid == audio_token_count(n_samples)
            cos = torch.nn.functional.cosine_similarity(
                got_feats[:ref_valid].float().reshape(-1),
                ref_proj[:ref_valid].float().reshape(-1),
                dim=0,
            ).item()
            max_diff = (got_feats[:ref_valid].float() - ref_proj[:ref_valid].float()).abs().max().item()
            assert cos > 0.9995, f"n_samples={n_samples}: cosine similarity {cos:.6f}"
            assert max_diff < 8e-2, f"n_samples={n_samples}: max_abs_diff {max_diff:.4f}"
            if ref_valid < AUDIO_MAX_TOKENS:
                assert torch.all(got_feats[ref_valid:] == 0)

    # Verify full CUDA graph capture, replay determinism, multi-slot isolation, and error handling.
    slots = 4
    vocab = 1024
    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=slots)
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    dummy_batch_inputs = SimpleNamespace(
        token_ids=torch.zeros(256, dtype=torch.int32, device=device),
        row_slot_ids=torch.full((slots,), -1, dtype=torch.int32, device=device),
        row_generations=torch.zeros(slots, dtype=torch.int64, device=device),
        live_rows=torch.zeros(1, dtype=torch.int32, device=device),
    )
    audio_inputs = AudioInputs.allocate(device)
    audio_prefill = PrefillAudioInputs.allocate(slots, device)
    audio_state = AudioState(
        dummy_batch_inputs,
        audio_prefill,
        requests,
        audio_token_id=100,
        hidden=1536,
        feature_slots=slots,
    )
    runner = PreparedAudioEncode(encoder, audio_inputs, audio_state, completion, frame, sequence)

    # Warm up and capture on a dedicated non-default stream (zero host-device syncs).
    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(stream):
        runner()
        runner()
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        runner()
    stream.synchronize()

    # 1. Admit slot 0 and replay with 1.0 s clip into feature slot 0 (all uploads ordered on replay stream).
    requests.admit(0, RequestAdmission(generation=11, seed=1, max_new_tokens=32), [1, 2, 3])
    wav_1s = torch.from_numpy((np.random.default_rng(7).standard_normal(16_000) * 0.2).astype(np.float32)).to(device)
    with torch.no_grad():
        eager_buf = torch.zeros((1, 1, AUDIO_MAX_SAMPLES), dtype=torch.float32, device=device)
        eager_buf[0, 0, :16_000].copy_(wav_1s)
        expected_1s, expected_n = encoder(eager_buf, torch.tensor([16_000], dtype=torch.int32, device=device))

    torch.cuda.synchronize(device)
    with torch.cuda.stream(stream):
        audio_inputs.audio_tensor.zero_()
        audio_inputs.audio_tensor[0, 0, :16_000].copy_(wav_1s)
        audio_inputs.audio_length.fill_(16_000)
        audio_inputs.audio_feature_slot.fill_(0)
        audio_inputs.audio_slot.fill_(0)
        audio_inputs.audio_generation.fill_(11)
        sequence.fill_(1)
        graph.replay()
    stream.synchronize()

    assert int(audio_state.feature_count[0].item()) == int(expected_n.item()) == 25
    assert int(audio_state.feature_owner_slot[0].item()) == 0
    assert int(audio_state.feature_owner_generation[0].item()) == 11
    assert int(audio_state.feature_start_pos[0].item()) == -1
    assert int(requests.status[0].item()) == RUNNING
    assert torch.equal(audio_state.arena[0], expected_1s)
    # Completion record layout: [0]=generation, [1]=sequence, [5]=status, [6]=error_code.
    rec0 = completion.records[0, 0].cpu().tolist()
    assert rec0[0] == 11 and rec0[1] == 1 and rec0[5] == RUNNING and rec0[6] == 0

    # 2. Inactive slot (-1) and stale generation perform ZERO state mutation.
    snap_arena = audio_state.arena[0].clone()
    with torch.cuda.stream(stream):
        audio_inputs.audio_slot.fill_(-1)
        audio_inputs.audio_feature_slot.fill_(0)
        audio_inputs.audio_length.fill_(1_600)
        sequence.fill_(2)
        graph.replay()
    stream.synchronize()
    assert torch.equal(audio_state.arena[0], snap_arena)
    assert int(audio_state.feature_count[0].item()) == 25
    rec0_inactive = completion.records[0, 0].cpu().tolist()
    assert rec0_inactive[0] == 0 and rec0_inactive[1] == 0 and rec0_inactive[5] == 0 and rec0_inactive[6] == 0

    with torch.cuda.stream(stream):
        audio_inputs.audio_slot.fill_(0)
        audio_inputs.audio_generation.fill_(999)  # stale generation
        sequence.fill_(3)
        graph.replay()
    stream.synchronize()
    assert torch.equal(audio_state.arena[0], snap_arena)
    assert int(requests.status[0].item()) == RUNNING
    rec0_stale = completion.records[0, 0].cpu().tolist()
    assert rec0_stale[0] == 0 and rec0_stale[1] == 0 and rec0_stale[5] == 0 and rec0_stale[6] == 0

    # 3. Non-finite PCM on an active slot transitions that slot to ERROR without corrupting arena.
    requests.admit(1, RequestAdmission(generation=22, seed=2, max_new_tokens=32), [1, 2, 3])
    torch.cuda.synchronize(device)
    with torch.cuda.stream(stream):
        audio_state.arena[1].fill_(3.0)
        snap_slot1 = audio_state.arena[1].clone()
        audio_inputs.audio_tensor.zero_()
        audio_inputs.audio_tensor[0, 0, 10] = float("nan")
        audio_inputs.audio_length.fill_(16_000)
        audio_inputs.audio_feature_slot.fill_(1)
        audio_inputs.audio_slot.fill_(1)
        audio_inputs.audio_generation.fill_(22)
        sequence.fill_(4)
        graph.replay()
    stream.synchronize()
    assert int(requests.status[1].item()) == ERROR
    assert int(requests.error_code[1].item()) == 129
    assert torch.equal(audio_state.arena[1], snap_slot1)
    rec1 = completion.records[0, 1].cpu().tolist()
    assert rec1[0] == 22 and rec1[1] == 4 and rec1[5] == ERROR and rec1[6] == 129

    # 4. Zero-soft-token clips (audio_length = 0 and 160) produce finite outputs and RUNNING status.
    requests.admit(2, RequestAdmission(generation=33, seed=3, max_new_tokens=32), [1, 2, 3])
    torch.cuda.synchronize(device)
    for seq_num, short_len in ((5, 0), (6, 160)):
        with torch.cuda.stream(stream):
            audio_inputs.audio_tensor.zero_()
            audio_inputs.audio_length.fill_(short_len)
            audio_inputs.audio_feature_slot.fill_(2)
            audio_inputs.audio_slot.fill_(2)
            audio_inputs.audio_generation.fill_(33)
            sequence.fill_(seq_num)
            graph.replay()
        stream.synchronize()
        assert int(audio_state.feature_count[2].item()) == 0
        assert int(requests.status[2].item()) == RUNNING
        assert torch.isfinite(audio_state.arena[2]).all()
        rec2 = completion.records[0, 2].cpu().tolist()
        assert rec2[0] == 33 and rec2[1] == seq_num and rec2[5] == RUNNING and rec2[6] == 0
