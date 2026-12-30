# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, planning, log-mel parity, and SM120 CUDA graph tests for MiniCPM-o 5.5 Whisper audio."""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace
import wave

from google.protobuf.json_format import ParseDict
import jinja2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes import recipes as official_recipes, resolve
from hyperflare_recipes.recipes.minicpmo import contract as minicpmo_contract
from hyperflare_recipes.recipes.minicpmo.audio import (
    AudioWeights,
    MiniCPMOAudioFrontend,
    PreparedAudioEncoder,
    matches_supported_audio_contract,
    supports_audio_config,
)
from hyperflare_recipes.recipes.minicpmo.audio_state import (
    AudioInputs,
    AudioState,
    PrefillAudioInputs,
    PreparedAudioEncode,
)
from hyperflare_recipes.recipes.minicpmo.config import (
    ARCHITECTURE,
    AUDIO_APM_BYTES,
    AUDIO_CHANNELS,
    AUDIO_CHUNK_LENGTH_S,
    AUDIO_D_MODEL,
    AUDIO_FFN_DIM,
    AUDIO_HEADS,
    AUDIO_HOP_LENGTH,
    AUDIO_LAYERS,
    AUDIO_MAX_CNN_FRAMES,
    AUDIO_MAX_MEL_FRAMES,
    AUDIO_MAX_SAMPLES,
    AUDIO_MAX_TOKENS,
    AUDIO_N_FFT,
    AUDIO_NUM_MEL_BINS,
    AUDIO_POOL_STEP,
    AUDIO_SAMPLE_RATE,
    AUDIO_TOKEN_ID,
    AUDIO_UPLOAD_BYTES,
    ModelConfig,
    PAGE_TOKENS,
    audio_projector_bytes,
    audio_token_count,
    audio_tower_bytes,
)
from hyperflare_recipes.recipes.minicpmo.weights import should_load_audio
from ignition import planning
from ignition.components.capacity import request_capacity
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING, RequestAdmission
from ignition.components.state import StateLayout
from ignition.preparation import runtime_core_pb2 as wire
from ignition.preparation.execution import GraphSignature

REPO_ROOT = Path(__file__).resolve().parents[2]
FLARE_CACHE_HUB = Path.home() / ".cache/huggingface/hub"


def _audio_config_dict() -> dict:
    return {
        "model_type": "whisper",
        "architectures": ["MiniCPMWhisperEncoder"],
        "d_model": AUDIO_D_MODEL,
        "encoder_attention_heads": AUDIO_HEADS,
        "encoder_ffn_dim": AUDIO_FFN_DIM,
        "encoder_layers": AUDIO_LAYERS,
        "num_hidden_layers": AUDIO_LAYERS,
        "num_mel_bins": AUDIO_NUM_MEL_BINS,
        "max_source_positions": AUDIO_MAX_CNN_FRAMES,
        "activation_function": "gelu",
        "scale_embedding": False,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "activation_dropout": 0.0,
    }


def _raw_with_audio() -> dict:
    from .test_minicpmo import _synthetic_raw_config

    raw = _synthetic_raw_config()
    raw["init_audio"] = True
    raw["audio_pool_step"] = AUDIO_POOL_STEP
    raw["audio_chunk_length"] = AUDIO_CHUNK_LENGTH_S
    raw["audio_config"] = _audio_config_dict()
    return raw


def test_minicpmo_audio_config_and_support_detection():
    from .test_minicpmo import _synthetic_raw_config

    cfg_audio = ModelConfig.from_dict(_raw_with_audio())
    assert supports_audio_config(cfg_audio)
    assert cfg_audio.audio_token_id == AUDIO_TOKEN_ID
    assert audio_projector_bytes(2048) == 12_591_104
    assert audio_tower_bytes(2048) == AUDIO_APM_BYTES + 12_591_104 == 627_023_872

    cfg_text_only = ModelConfig.from_dict(_synthetic_raw_config())
    assert not supports_audio_config(cfg_text_only)
    assert not should_load_audio(cfg_text_only, {"apm.conv1.weight"})

    assert should_load_audio(cfg_audio, {"apm.conv1.weight"}, include_audio=True)
    assert not should_load_audio(cfg_audio, {"apm.conv1.weight"}, include_audio=False)
    assert should_load_audio(cfg_audio, {}, include_audio=True)

    # Cached real snapshot check when available.
    hub = Path(os.environ.get("HF_HUB_CACHE", str(FLARE_CACHE_HUB)))
    snap = resolve("minicpm-o-5.5").snapshot(hub)
    if (snap / "config.json").is_file():
        from ignition.preparation.checkpoint import inspect_indexed_checkpoint

        real_cfg = ModelConfig.load(snap)
        assert supports_audio_config(real_cfg)
        manifest = inspect_indexed_checkpoint(snap)
        apm_bytes = sum(t.nbytes for n, t in manifest.tensors.items() if n.startswith("apm."))
        proj_bytes = sum(t.nbytes for n, t in manifest.tensors.items() if n.startswith("audio_projection_layer."))
        assert apm_bytes == AUDIO_APM_BYTES
        assert proj_bytes == audio_projector_bytes(2048)
        assert apm_bytes + proj_bytes == audio_tower_bytes(2048)

    assert not matches_supported_audio_contract({**_audio_config_dict(), "encoder_layers": 12})
    assert not matches_supported_audio_contract({**_audio_config_dict(), "d_model": 768})
    assert not matches_supported_audio_contract({**_audio_config_dict(), "scale_embedding": True})
    assert not matches_supported_audio_contract(_audio_config_dict(), pool_step=4)
    assert not matches_supported_audio_contract(_audio_config_dict(), chunk_length=2.0)
    assert not matches_supported_audio_contract(_audio_config_dict(), chunk_length=True)

    with pytest.raises(ValueError, match="audio_config must be a JSON object"):
        ModelConfig.from_dict({**_raw_with_audio(), "audio_config": "invalid"})
    with pytest.raises(ValueError, match="init_audio must be a boolean"):
        ModelConfig.from_dict({**_raw_with_audio(), "init_audio": 1})
    with pytest.raises(ValueError, match="audio_token_id"):
        ModelConfig.from_dict({**_raw_with_audio(), "vocab_size": 32_768})


def test_audio_token_count_matches_minicpmo_processor_and_jinja_templates():
    env = jinja2.Environment(keep_trailing_newline=True)
    t_transcribe = env.from_string(minicpmo_contract.MINICPMO_TRANSCRIPTION_TEMPLATE)
    t_translate = env.from_string(minicpmo_contract.MINICPMO_TRANSLATION_TEMPLATE)

    def ref_processor_tokens(audio_lens: int) -> int:
        if audio_lens <= 0:
            return 0
        mel = min(math.ceil(audio_lens / AUDIO_HOP_LENGTH), AUDIO_MAX_MEL_FRAMES)
        cnn = (mel - 1) // 2 + 1
        return max(0, (cnn - AUDIO_POOL_STEP) // AUDIO_POOL_STEP + 1)

    for n_samples in (0, 1, 160, 161, 1_280, 1_281, 1_600, 16_000, 96_256, 232_931, 480_000, 600_000):
        expected = ref_processor_tokens(n_samples)
        assert audio_token_count(n_samples) == expected, f"mismatch at n_samples={n_samples}"

        tr_default = t_transcribe.render(audio_samples=n_samples, language=None, prompt=None)
        tr_en = t_transcribe.render(audio_samples=n_samples, language="en", prompt="Hyperflare")
        tr_zh = t_transcribe.render(audio_samples=n_samples, language="zh", prompt="面壁智能")
        tl = t_translate.render(audio_samples=n_samples, language="Chinese", prompt="ModelBest")

        for rendered in (tr_default, tr_en, tr_zh, tl):
            assert rendered.count("<|audio_pad|>") == expected
            assert rendered.endswith(
                "<|audio_end|><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>"
            )

        assert tr_default.startswith(
            "<|im_start|>user\nPlease listen to the audio snippet carefully and transcribe the content.\n<|audio_start|>"
        )
        assert "transcribe the content in en. Context: Hyperflare\n<|audio_start|>" in tr_en
        assert "请仔细听这段音频片段，并将其内容逐字记录。 上下文：面壁智能\n<|audio_start|>" in tr_zh
        assert "translate the speech from Chinese into English. Context: ModelBest\n<|audio_start|>" in tl


def test_minicpmo_audio_contract_validates_protobuf_and_native_heliopause():
    import flare_heliopause
    from ignition.components.sampling import AdmissionBuffers
    from ignition.components.state_transfer import StateCommands
    from ignition.preparation import contract as c
    from ignition.preparation.execution import PreparedExecution

    capacity = 4
    vocab = minicpmo_contract.VOCABULARY
    layout = StateLayout.from_specs(
        [
            ("layer3.key", (PAGE_TOKENS * 512,), torch.uint8),
            ("layer3.value", (PAGE_TOKENS * 512,), torch.uint8),
            ("last_hidden", (2048,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        ]
    )
    pages = {
        "layer3.key": torch.zeros((4, PAGE_TOKENS * 512), dtype=torch.uint8),
        "layer3.value": torch.zeros((4, PAGE_TOKENS * 512), dtype=torch.uint8),
    }
    pool = SimpleNamespace(layout=layout, pages=pages, kv_cache_dtype="fp8")

    from hyperflare_recipes.components.paged_batch import BatchInputs

    inputs = BatchInputs.allocate(512, 8, "cpu", capacity=capacity)
    buffers = inputs.buffers()
    admission = AdmissionBuffers.allocate("cpu", vocab_size=vocab, capacity=capacity)
    buffers.update({name: getattr(admission, name) for name in admission.__dataclass_fields__})
    buffers.update(StateCommands.allocate("cpu", capacity=capacity).buffers())
    buffers.update(
        state_pool=torch.zeros((capacity * 2 + 1, layout.row_bytes), dtype=torch.uint8),
        memory_capacity=torch.tensor([capacity * 2 + 1, 4], dtype=torch.int64),
        request_pending_token=torch.zeros(capacity, dtype=torch.int64),
        sampling_grammar_mask=torch.zeros((capacity, (vocab + 31) // 32), dtype=torch.int32),
        frame_index=torch.zeros(1, dtype=torch.int32),
        submission_sequence=torch.zeros(1, dtype=torch.int64),
    )
    buffers.update(CompletionOutputs.allocate((2, capacity, 17), device="cpu").buffers())
    buffers.update(AudioInputs.allocate(torch.device("cpu")).buffers())
    buffers.update(PrefillAudioInputs.allocate(capacity, torch.device("cpu")).buffers())

    signatures = {
        "audio_encode": GraphSignature(
            "audio_encode",
            1,
            1,
            ("audio_tensor", "audio_length", "audio_feature_slot", "audio_slot", "audio_generation"),
            speculation_enabled=None,
        ),
    }
    strip = ("prefill_positions", "vision_token_indices", "vision_feature_slot", "vision_left", "vision_right", "language_indices")
    for kind in ("init", "restore", "snapshot", "resume", "decode"):
        fields = [f for f in c.text_inputs(kind) if f in buffers and f not in (*strip, "audio_feature_slots")]
        if kind == "decode":
            fields = [f for f in fields if f != "token_ids"]
        signatures[f"{kind}1"] = GraphSignature(kind, 1, 1, tuple(fields), speculation_enabled=None)
    prefill_fields = tuple(f for f in c.text_inputs("prefill") if f in buffers and f not in strip)
    signatures["prefill512"] = GraphSignature("prefill", 1, 512, prefill_fields, speculation_enabled=None)
    signatures["terminal_prefill512"] = GraphSignature("terminal_prefill", 1, 512, prefill_fields, speculation_enabled=None)

    raw_contract = minicpmo_contract.prepare(
        signatures,
        buffers,
        pool,
        vocabulary=vocab,
        audio=True,
        audio_slots=capacity,
    )
    parsed = ParseDict(raw_contract, wire.ModelContract())
    assert parsed.audio_input.sample_rate == AUDIO_SAMPLE_RATE
    assert parsed.audio_input.channels == AUDIO_CHANNELS
    assert parsed.audio_input.max_samples == AUDIO_MAX_SAMPLES
    assert parsed.audio_input.feature_slots == capacity
    assert parsed.frontend.tools.kind == wire.QWEN_CODER
    assert parsed.frontend.reasoning.kind == wire.THINK_TAGS
    assert parsed.frontend.HasField("transcription")
    assert "<|audio_pad|>" in parsed.frontend.transcription.prompt_template
    assert "<|audio_pad|>" in parsed.frontend.transcription.translation_prompt_template

    by_name = {g.graph: g for g in parsed.graphs}
    ae = by_name["audio_encode"]
    assert ae.kind == wire.AUDIO_ENCODE
    assert {inp.buffer: inp.source for inp in ae.inputs} == {
        "audio_tensor": wire.AUDIO_TENSOR,
        "audio_length": wire.AUDIO_LENGTH,
        "audio_feature_slot": wire.AUDIO_FEATURE_SLOT,
        "audio_slot": wire.REQUEST_SLOT,
        "audio_generation": wire.REQUEST_GENERATION,
    }
    assert {inp.buffer: inp.source for inp in by_name["prefill512"].inputs}["audio_feature_slots"] == wire.AUDIO_FEATURE_SLOT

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
        validator(manifest, json.dumps(raw_contract))

    with pytest.raises(ValueError, match="audio_encode graph signature"):
        minicpmo_contract.prepare(
            {"prefill512": signatures["prefill512"]},
            buffers,
            pool,
            vocabulary=vocab,
            audio=True,
            audio_slots=capacity,
        )


def test_minicpmo_audio_parameters_cli_planning_and_replacement_checkpoints(tmp_path):
    from hyperflare_recipes.recipes.minicpmo.recipe import MiniCPMOCheckpoint, _inspect_replacement
    from ignition.cli import parse_args, preparation
    from ignition.parameters import ParameterContext, ParameterScope

    from .test_minicpmo import _synthetic_raw_config

    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    all_recipes = official_recipes()
    model = resolve("minicpm-o-5.5")

    args_on = parse_args(["export", "minicpm-o-5.5", "--gpus", "0"], recipes=all_recipes)
    params_on = preparation.resolve_parameters(model, args_on)
    assert params_on.audio.enabled is True

    args_off = parse_args(["export", "minicpm-o-5.5", "--gpus", "0", "--no-audio"], recipes=all_recipes)
    params_off = preparation.resolve_parameters(model, args_off)
    assert params_off.audio.enabled is False

    plan_on = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params_on, reserve_bytes=0)
    plan_off = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params_off, reserve_bytes=0)
    slots = request_capacity(params_on.max_concurrency)
    expected_delta = audio_tower_bytes(2048) + AUDIO_UPLOAD_BYTES + slots * AUDIO_MAX_TOKENS * 2048 * 2
    assert plan_on.costs.graph_bytes - plan_off.costs.graph_bytes == expected_delta
    assert plan_on.costs.state_row_bytes == plan_off.costs.state_row_bytes
    assert plan_on.costs.page_bytes == plan_off.costs.page_bytes

    ctx = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint)
    manifest_map = {k: (scope, val) for k, val_tuple in [(x[0], (x[1], x[2])) for x in params_on.manifest_parameters(ctx)] for scope, val in [val_tuple]}
    assert manifest_map["audio_encoder"] == (ParameterScope.COMBINE, True)
    assert "--no-audio" in params_on.audio.capacity_relief_options(ctx)
    assert "--no-audio" in params_off.reproduction_args(ctx)
    assert model.recipe.parameters.from_manifest({"audio_encoder": False}).audio.enabled is False

    # Replacement checkpoint with audio tower preserves audio_hidden across pickle.
    audio_dir = tmp_path / "local_audio"
    audio_dir.mkdir()
    (audio_dir / "config.json").write_text(json.dumps(_raw_with_audio()), encoding="utf-8")
    base_cp = replace(model.checkpoint, repository=str(audio_dir), revision="local", stored_bytes=71_889_658_276)
    inspected_audio = _inspect_replacement(audio_dir, base_cp)
    resolved_audio_cp = model.checkpoint if inspected_audio is None else inspected_audio
    resolved_audio_cp = pickle.loads(pickle.dumps(resolved_audio_cp))
    assert isinstance(resolved_audio_cp, MiniCPMOCheckpoint)
    assert resolved_audio_cp.audio_hidden == 2048

    # Text-only replacement checkpoint clears audio_hidden and charges zero audio bytes.
    text_dir = tmp_path / "local_text_only"
    text_dir.mkdir()
    (text_dir / "config.json").write_text(json.dumps(_synthetic_raw_config()), encoding="utf-8")
    inspected_text = _inspect_replacement(text_dir, base_cp)
    assert isinstance(inspected_text, MiniCPMOCheckpoint)
    inspected_text = pickle.loads(pickle.dumps(inspected_text))
    assert inspected_text.audio_hidden is None
    p_text = preparation.resolve_parameters(
        replace(model, checkpoint=inspected_text),
        parse_args(["export", "minicpm-o-5.5", "--gpus", "0"], recipes=all_recipes),
    )
    assert p_text.audio.enabled is False
    plan_text = planning.fit(model.recipe, inspected_text, (gpu,), parameters=p_text, reserve_bytes=0)
    assert plan_text.to_dict()["audio_encoder"] is False


def test_prepare_fails_closed_without_audio_tower_or_small_prefill_chunk(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from hyperflare_recipes.recipes.minicpmo import bootstrap, recipe as minicpmo_recipe

    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", lambda snapshot: SimpleNamespace(shards=()))
    monkeypatch.setattr(bootstrap, "validate_max_position_embeddings", lambda *args, **kwargs: None)
    monkeypatch.setattr(bootstrap.ModelConfig, "load", lambda snapshot, **kwargs: SimpleNamespace(text={"max_position_embeddings": 8192}))
    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        lambda *args, **kwargs: SimpleNamespace(audio=None, config=SimpleNamespace(text={"max_position_embeddings": 8192})),
    )
    fake_storage = SimpleNamespace(transient=nullcontext)

    with pytest.raises(ValueError, match="24-layer 1024-dim Whisper-medium audio tower"):
        bootstrap.prepare(tmp_path, bootstrap.PreparationConfig(), core_storage=fake_storage)

    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        lambda *args, **kwargs: SimpleNamespace(audio=object(), config=SimpleNamespace(text={"max_position_embeddings": 8192})),
    )
    small_chunk_cfg = bootstrap.PreparationConfig(
        parameters=replace(bootstrap.RECIPE.parameters, prefill_chunk=256),
    )
    with pytest.raises(ValueError, match=f"prefill chunk of at least {AUDIO_MAX_TOKENS}"):
        bootstrap.prepare(tmp_path, small_chunk_cfg, core_storage=fake_storage)

    # Benchmark selection disables audio automatically in RECIPE.prepare.
    from ignition.preparation.selection import BenchmarkSelection

    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    model = resolve("minicpm-o-5.5")
    plan = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=model.recipe.parameters, reserve_bytes=0)
    plan_bench = replace(plan, benchmark_selection=BenchmarkSelection(batches=(1,), contexts=(4096,), prefill_chunk=4096))
    captured = {}
    monkeypatch.setattr(bootstrap, "prepare", lambda snapshot, cfg, **kwargs: captured.setdefault("config", cfg))
    minicpmo_recipe.prepare(tmp_path, plan_bench, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert captured["config"].audio_enabled is False


def test_minicpmo_audio_frontend_cpu_parity_with_whisper_feature_extractor():
    from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor

    frontend = MiniCPMOAudioFrontend(torch.device("cpu"))
    fe = WhisperFeatureExtractor(
        feature_size=AUDIO_NUM_MEL_BINS,
        sampling_rate=AUDIO_SAMPLE_RATE,
        hop_length=AUDIO_HOP_LENGTH,
        chunk_length=30,
        n_fft=AUDIO_N_FFT,
    )
    rng = np.random.default_rng(20261230)
    for length in (160, 1_600, 16_001, 54_321):
        wav = (rng.standard_normal(length) * 0.15).astype(np.float32)
        ref = fe(wav, sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="pt", padding="max_length", return_attention_mask=True)
        actual_len = int(ref["attention_mask"].sum(dim=1).item())
        ref_mel = ref["input_features"][0, :, :actual_len].to(torch.bfloat16)

        pcm = torch.zeros((1, 1, AUDIO_MAX_SAMPLES), dtype=torch.float32)
        pcm[0, 0, :length] = torch.from_numpy(wav)
        got_mel, got_mask, got_frames = frontend(pcm, torch.tensor([length], dtype=torch.int32))
        assert got_mel.shape == (1, AUDIO_NUM_MEL_BINS, AUDIO_MAX_MEL_FRAMES)
        assert got_mel.dtype == torch.bfloat16
        assert int(got_frames.item()) == actual_len == int(got_mask.sum().item())
        torch.testing.assert_close(got_mel[0, :, :actual_len], ref_mel, atol=1e-2, rtol=1e-2)
        assert torch.all(got_mel[0, :, actual_len:] == 0)


def test_audio_weights_loader_loads_371_tensors_and_rejects_bad_dtype_shape_or_nan():
    from transformers.models.whisper.configuration_whisper import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder
    from ignition.preparation.rebuild_manifest import declare_weights, rebuild_weights_metadata

    wcfg = WhisperConfig.from_dict(_audio_config_dict())
    with torch.device("meta"):
        meta_mod = WhisperEncoder(wcfg)

    store = {f"apm.{k}": torch.zeros(v.shape, dtype=torch.bfloat16) for k, v in meta_mod.named_parameters()}
    store["audio_projection_layer.linear1.weight"] = torch.zeros((2048, AUDIO_D_MODEL), dtype=torch.bfloat16)
    store["audio_projection_layer.linear1.bias"] = torch.zeros((2048,), dtype=torch.bfloat16)
    store["audio_projection_layer.linear2.weight"] = torch.zeros((2048, 2048), dtype=torch.bfloat16)
    store["audio_projection_layer.linear2.bias"] = torch.zeros((2048,), dtype=torch.bfloat16)
    assert len(store) == 371

    class _FakeLoader:
        def __init__(self, tensors):
            self._tensors = tensors
            self.calls = 0

        def load_tensors(self, names):
            self.calls += 1
            return tuple(self._tensors[name] for name in names)

    loader = _FakeLoader(store)
    loaded = AudioWeights.from_checkpoint(loader, _audio_config_dict(), 2048)
    assert loader.calls == 1
    assert len(loaded.apm_parameters) == 367
    assert loaded.proj_w2.shape == (2048, 2048)

    decl = declare_weights({"audio": loaded}, components={"audio": "audio"}, layers=(), aliases=())
    catalog = rebuild_weights_metadata(decl)
    assert catalog["unavailable"] == []
    assert len(catalog["tensors"]) == 371

    bad_dtype = dict(store)
    bad_dtype["apm.conv1.weight"] = torch.zeros((1024, 80, 3), dtype=torch.float32)
    with pytest.raises(ValueError, match="BF16"):
        AudioWeights.from_checkpoint(_FakeLoader(bad_dtype), _audio_config_dict(), 2048)

    bad_shape = dict(store)
    bad_shape["audio_projection_layer.linear2.weight"] = torch.zeros((1024, 2048), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="audio_projection_layer.linear2.weight"):
        AudioWeights.from_checkpoint(_FakeLoader(bad_shape), _audio_config_dict(), 2048)

    bad_nan = dict(store)
    bad_nan["apm.layer_norm.weight"] = torch.full((1024,), float("nan"), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="non-finite"):
        AudioWeights.from_checkpoint(_FakeLoader(bad_nan), _audio_config_dict(), 2048)


def test_audio_state_owner_binding_multi_chunk_restore_and_torch_compile_fullgraph():
    capacity, hidden = 4, 16
    inputs = SimpleNamespace(
        token_ids=torch.zeros(12, dtype=torch.int32),
        row_slot_ids=torch.tensor([1, -1, -1, -1], dtype=torch.int32),
        row_generations=torch.tensor([7, 0, 0, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
    )
    requests = SimpleNamespace(
        capacity=capacity,
        vocab_size=248_168,
        status=torch.tensor([RUNNING, RUNNING, 0, 0], dtype=torch.int32),
        generation=torch.tensor([5, 7, 0, 0], dtype=torch.int64),
        consumed_tokens=torch.zeros(capacity, dtype=torch.int64),
    )
    prefill = PrefillAudioInputs.allocate(capacity, torch.device("cpu"))
    state = AudioState(inputs, prefill, requests, audio_token_id=AUDIO_TOKEN_ID, hidden=hidden, feature_slots=capacity)

    state.feature_owner_slot[0] = 0
    state.feature_owner_generation[0] = 5
    state.feature_count[0] = 3
    for idx in range(3):
        state.arena[0, idx].fill_(float(idx + 100))

    state.feature_owner_slot[2] = 1
    state.feature_owner_generation[2] = 7
    state.feature_count[2] = 5
    for idx in range(5):
        state.arena[2, idx].fill_(float(idx + 10))

    tokens_c1 = torch.tensor([10, 20, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID], dtype=torch.int32)
    lengths_c1 = torch.tensor([5], dtype=torch.int32)
    pos_c1 = torch.arange(6, dtype=torch.int64)

    # Cross-slot mismatch must fail closed and leave hidden states untouched.
    prefill.audio_feature_slots[0] = 0
    assert not bool(state.validate_prefill(tokens_c1, lengths_c1))
    hidden_bad = torch.full((6, hidden), -9.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c1, lengths=lengths_c1, positions=pos_c1), hidden_bad)
    assert torch.all(hidden_bad == -9.0)

    # Owner-matched chunk 1 (positions 2,3,4 -> features 0,1,2) and chunk 2 (positions 5,6 -> features 3,4).
    prefill.audio_feature_slots[0] = 2
    assert bool(state.validate_prefill(tokens_c1, lengths_c1))
    hidden_c1 = torch.full((6, hidden), -1.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c1, lengths=lengths_c1, positions=pos_c1), hidden_c1)
    assert torch.all(hidden_c1[2] == 10.0) and torch.all(hidden_c1[4] == 12.0) and torch.all(hidden_c1[5] == -1.0)
    assert int(state.feature_start_pos[2]) == 2

    requests.consumed_tokens[1] = 5
    tokens_c2 = torch.tensor([AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 30, 40], dtype=torch.int32)
    lengths_c2 = torch.tensor([4], dtype=torch.int32)
    pos_c2 = torch.arange(5, 9, dtype=torch.int64)
    assert bool(state.validate_prefill(tokens_c2, lengths_c2))
    hidden_c2 = torch.full((4, hidden), -2.0, dtype=torch.bfloat16)
    state.inject(SimpleNamespace(token_ids=tokens_c2, lengths=lengths_c2, positions=pos_c2), hidden_c2)
    assert torch.all(hidden_c2[0] == 13.0) and torch.all(hidden_c2[1] == 14.0)

    # Cross-generation mid-clip restore after re-encoding (feature_start_pos == -1) fails closed.
    state.feature_start_pos[2] = -1
    assert not bool(state.validate_prefill(tokens_c2, lengths_c2))

    # Fullgraph torch.compile check on validate_prefill + inject.
    state.feature_start_pos[2] = -1
    requests.consumed_tokens[1] = 0
    compiled_validate = torch.compile(state.validate_prefill, backend="eager", fullgraph=True)
    assert bool(compiled_validate(tokens_c1, lengths_c1))


_RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


def _load_wav_mono_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch, sw, sr, nf = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw_bytes = wf.readframes(nf)
    assert sw == 2, f"expected 16-bit PCM WAV at {path}, got sampwidth={sw}"
    arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if sr != AUDIO_SAMPLE_RATE:
        new_len = int(round(len(arr) * float(AUDIO_SAMPLE_RATE) / float(sr)))
        arr = np.interp(np.linspace(0, len(arr) - 1, new_len), np.arange(len(arr)), arr).astype(np.float32)
    return arr[:AUDIO_MAX_SAMPLES]


@pytest.mark.skipif(not _RUN_CUDA, reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host to run GPU audio parity tests")
@torch.no_grad()
def test_minicpmo_audio_encoder_cuda_graph_capture_and_real_checkpoint_wav_parity():
    from safetensors import safe_open
    from transformers.models.whisper.configuration_whisper import WhisperConfig
    from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    hub = Path(os.environ.get("HF_HUB_CACHE", str(FLARE_CACHE_HUB)))
    snap = resolve("minicpm-o-5.5").snapshot(hub)
    wcfg = WhisperConfig.from_dict(_audio_config_dict())
    wcfg._attn_implementation = "sdpa"

    if (snap / "model.safetensors.index.json").is_file():
        weight_map = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        shards = {}

        def _get(name: str) -> torch.Tensor:
            sf_name = weight_map[name]
            if sf_name not in shards:
                shards[sf_name] = safe_open(str(snap / sf_name), framework="pt", device="cuda:0")
            return shards[sf_name].get_tensor(name)

        with torch.device("meta"):
            meta_enc = WhisperEncoder(wcfg)
        apm_params = {path: _get(f"apm.{path}") for path, _ in meta_enc.named_parameters()}
        weights = AudioWeights(
            apm_parameters=apm_params,
            proj_w1=_get("audio_projection_layer.linear1.weight"),
            proj_b1=_get("audio_projection_layer.linear1.bias"),
            proj_w2=_get("audio_projection_layer.linear2.weight"),
            proj_b2=_get("audio_projection_layer.linear2.bias"),
        )
        shards.clear()
        wav_cases = [
            _load_wav_mono_16k(snap / rel)
            for rel in (
                "assets/user_audio.wav",
                "assets/ref_audio_zh.wav",
                "assets/ref_audio_en.wav",
                "assets/example_case/data/audio_16k.wav",
            )
            if (snap / rel).is_file()
        ]
    else:
        torch.manual_seed(1234)
        synth = WhisperEncoder(wcfg).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        weights = AudioWeights(
            apm_parameters={k: v.detach().clone() for k, v in synth.named_parameters()},
            proj_w1=(torch.randn((2048, AUDIO_D_MODEL), device=device, dtype=torch.bfloat16) * 0.02),
            proj_b1=torch.zeros((2048,), device=device, dtype=torch.bfloat16),
            proj_w2=(torch.randn((2048, 2048), device=device, dtype=torch.bfloat16) * 0.02),
            proj_b2=torch.zeros((2048,), device=device, dtype=torch.bfloat16),
        )
        rng = np.random.default_rng(7)
        wav_cases = [(rng.standard_normal(n) * 0.2).astype(np.float32) for n in (16_000, 96_256, 480_000)]

    ref_enc = WhisperEncoder(wcfg).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    for path, tensor in weights.apm_parameters.items():
        parent, _, attr = path.rpartition(".")
        target = ref_enc.get_submodule(parent) if parent else ref_enc
        setattr(target, attr, torch.nn.Parameter(tensor.detach().clone(), requires_grad=False))

    with torch.device("meta"):
        our_mod = WhisperEncoder(wcfg)
    our_mod.eval().requires_grad_(False)
    encoder = PreparedAudioEncoder(our_mod, weights, device=device)

    fe = WhisperFeatureExtractor(
        feature_size=AUDIO_NUM_MEL_BINS,
        sampling_rate=AUDIO_SAMPLE_RATE,
        hop_length=AUDIO_HOP_LENGTH,
        chunk_length=30,
        n_fft=AUDIO_N_FFT,
    )
    for wav_np in wav_cases:
        n_samples = len(wav_np)
        ai = fe(wav_np, sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="pt", padding="max_length", return_attention_mask=True)
        mel_len = int(ai["attention_mask"].sum(dim=1).item())
        ref_feat = ai["input_features"][:, :, :mel_len].to(device=device, dtype=torch.bfloat16)
        max_seq = (mel_len - 1) // 2 + 1
        chunk_mask = torch.zeros((max_seq, max_seq), device=device, dtype=torch.bool)
        for i in range(max_seq):
            chunk_mask[i, 0 : min((i // 50 + 1) * 50, max_seq)] = True
        amask = torch.zeros((1, 1, max_seq, max_seq), device=device, dtype=torch.bfloat16)
        amask.masked_fill_(~chunk_mask[None, None], float("-inf"))
        hs = F.gelu(ref_enc.conv2(F.gelu(ref_enc.conv1(ref_feat)))).permute(0, 2, 1)
        hs = hs + ref_enc.embed_positions.weight[: hs.shape[1], :]
        for layer in ref_enc.layers:
            hs = layer(hs, attention_mask=amask)
        hs = ref_enc.layer_norm(hs)
        ref_proj = F.linear(F.relu(F.linear(hs, weights.proj_w1, weights.proj_b1)), weights.proj_w2, weights.proj_b2)
        ref_pooled = F.avg_pool1d(ref_proj.transpose(1, 2), kernel_size=5, stride=5).transpose(1, 2)[0]
        ref_valid = (max_seq - 5) // 5 + 1

        pcm_buf = torch.zeros((1, 1, AUDIO_MAX_SAMPLES), dtype=torch.float32, device=device)
        pcm_buf[0, 0, :n_samples].copy_(torch.from_numpy(wav_np))
        got_feats, got_valid = encoder(pcm_buf, torch.tensor([n_samples], dtype=torch.int32, device=device))

        assert int(got_valid.item()) == ref_valid == audio_token_count(n_samples)
        cos = F.cosine_similarity(
            got_feats[:ref_valid].float().reshape(-1),
            ref_pooled[:ref_valid].float().reshape(-1),
            dim=0,
        ).item()
        max_diff = (got_feats[:ref_valid].float() - ref_pooled[:ref_valid].float()).abs().max().item()
        assert cos > 0.9998, f"n_samples={n_samples}: cos={cos}"
        assert max_diff <= 0.04, f"n_samples={n_samples}: max_diff={max_diff}"
        if ref_valid < AUDIO_MAX_TOKENS:
            assert torch.all(got_feats[ref_valid:] == 0)

    # Full CUDA graph capture, replay determinism, inactive/stale isolation, NaN rejection, and short-clip safety.
    slots = 4
    requests = DeviceRequestState.allocate(device, vocab_size=1024, capacity=slots)
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    dummy_batch_inputs = SimpleNamespace(
        token_ids=torch.zeros(512, dtype=torch.int32, device=device),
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
        hidden=2048,
        feature_slots=slots,
    )
    runner = PreparedAudioEncode(encoder, audio_inputs, audio_state, completion, frame, sequence)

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

    requests.admit(0, RequestAdmission(generation=11, seed=1, max_new_tokens=32), [1, 2, 3])
    wav_1s = torch.from_numpy((np.random.default_rng(7).standard_normal(16_000) * 0.2).astype(np.float32)).to(device)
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

    assert int(audio_state.feature_count[0].item()) == int(expected_n.item()) == 10
    assert int(audio_state.feature_owner_slot[0].item()) == 0
    assert int(audio_state.feature_owner_generation[0].item()) == 11
    assert int(requests.status[0].item()) == RUNNING
    assert torch.equal(audio_state.arena[0], expected_1s)
    rec0 = completion.records[0, 0].cpu().tolist()
    assert rec0[0] == 11 and rec0[1] == 1 and rec0[5] == RUNNING and rec0[6] == 0

    # Inactive slot (-1) and stale generation perform zero state mutation.
    snap_arena = audio_state.arena[0].clone()
    with torch.cuda.stream(stream):
        audio_inputs.audio_slot.fill_(-1)
        audio_inputs.audio_feature_slot.fill_(0)
        audio_inputs.audio_length.fill_(1_600)
        sequence.fill_(2)
        graph.replay()
    stream.synchronize()
    assert torch.equal(audio_state.arena[0], snap_arena)

    with torch.cuda.stream(stream):
        audio_inputs.audio_slot.fill_(0)
        audio_inputs.audio_generation.fill_(999)
        sequence.fill_(3)
        graph.replay()
    stream.synchronize()
    assert torch.equal(audio_state.arena[0], snap_arena)

    # Non-finite PCM transitions active slot to ERROR (129) without corrupting arena.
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

    # Zero-soft-token short clips (0 and 160 samples) remain finite and RUNNING.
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
