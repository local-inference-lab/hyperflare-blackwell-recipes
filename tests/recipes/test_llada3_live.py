# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU declaration checks and <4 GiB SM120 GPU CoreStorage / parity tests for LLaDA3.0-Live.

Covers both dual-core recipes:
- ``hyperflare_recipes.recipes.llada3_live`` (``llada3.0-live``, Thinker)
- ``hyperflare_recipes.recipes.llada3_live_talker`` (``llada3.0-live-talker``, Talker)
"""

from __future__ import annotations

import gc
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.llada3_live.config import (
    AUDIO_TOKENS_PER_CHUNK,
    LLaDA3LiveConfig,
    audio_tokens_for_samples,
)
from hyperflare_recipes.recipes.llada3_live.recipe import (
    RECIPE as THINKER_RECIPE,
    continuation_row_bytes_for_geometry,
)
from hyperflare_recipes.recipes.llada3_live_talker.config import (
    LANGUAGES as TALKER_LANGUAGES,
    LLaDA3LiveTalkerConfig,
    SAMPLES_PER_STEP,
)
from hyperflare_recipes.recipes.llada3_live_talker.recipe import RECIPE as TALKER_RECIPE

REPO_ROOT = Path(__file__).resolve().parents[2]
HUB_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
SNAPSHOT = (
    HUB_CACHE
    / "models--inclusionAI--LLaDA3.0-Live"
    / "snapshots"
    / "b7a2ee167b7ef057a8708a5daf357c5baaa76d3f"
)

_MAX_TEST_VRAM_BYTES = 4 * (1 << 30)  # Strict < 4 GiB ceiling across all pytest runs


def _cuda_enabled() -> bool:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        return False
    import torch

    return torch.cuda.is_available()


requires_cuda = pytest.mark.skipif(
    not _cuda_enabled(),
    reason="GPU tests require FLARE_RUN_CUDA_TESTS=1 on a CUDA device",
)

def _snapshot_cached() -> bool:
    return (
        resolve("llada3.0-live", HUB_CACHE).cached(HUB_CACHE)
        and resolve("llada3.0-live-talker", HUB_CACHE).cached(HUB_CACHE)
        and (SNAPSHOT / "thinker" / "config.json").is_file()
        and (SNAPSHOT / "talker" / "tokenizer.json").is_file()
    )


requires_snapshot = pytest.mark.skipif(
    not _snapshot_cached(),
    reason="Complete cached inclusionAI/LLaDA3.0-Live snapshot is required",
)


def _load_snapshot_package_module(pkg_name: str, pkg_dir: Path, mod_stem: str):
    """Import a snapshot Python module inside a synthetic package so relative imports succeed."""
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg
    return importlib.import_module(f"{pkg_name}.{mod_stem}")


def _run_isolated_cuda_subprocess(script: str, *extra_args: str) -> None:
    """Execute a CoreStorage test in a fresh process (native CoreStorage allocator is process-singleton)."""
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing}" if existing else str(REPO_ROOT)
    res = subprocess.run(
        [sys.executable, "-c", script, *extra_args],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


# =============================================================================
# 1. Offline CPU Declaration, Resolution, Tokenizer & Contract Tests
# =============================================================================


def test_offline_declarations_import_without_heavy_dependencies(tmp_path: Path) -> None:
    snippet = (
        "import sys; "
        "from hyperflare_recipes.recipes.llada3_live import config as tc, recipe as tr; "
        "from hyperflare_recipes.recipes.llada3_live_talker import config as sc, recipe as sr; "
        "assert tc.DEFAULT_AUDIO_TOKEN_ID == 157168 and sc.SAMPLES_PER_STEP == 1920; "
        "forbidden = {'torch', 'transformers', 'b12x', 'triton', 'flare_heliopause', 'safetensors'}; "
        "assert not (forbidden & set(sys.modules)), forbidden & set(sys.modules); "
        "from hyperflare_recipes.recipes import aliases, resolve, recipes; "
        "assert 'llada3.0-live' in aliases() and 'llada3.0-live-talker' in aliases(); "
        "m1 = resolve('llada3.0-live'); m2 = resolve('llada3.0-live-talker'); "
        "assert m1.recipe is tr.RECIPE and m2.recipe is sr.RECIPE; "
        "from ignition.cli import parse_args; "
        "args_m = parse_args(['export', 'llada3.0-live', '--quantization', 'mxfp8', '--max-audio-chunks', '4', '--max-compute-sms', '62'], recipes=recipes()); "
        "assert args_m.max_compute_sms == 62; "
        "args_t = parse_args(['export', 'llada3.0-live-talker', '--quantization', 'mxfp8', '--max-concurrency', '4'], recipes=recipes()); "
        "assert args_t.max_concurrency == 4; "
        "assert not ({'torch', 'transformers', 'b12x', 'flare_heliopause', 'safetensors'} & set(sys.modules))"
    )
    res = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr

    # Verify Thinker & Talker RankCosts, SamplingDefaults, and CLI flag declarations offline.
    from dataclasses import replace as dc_replace
    from hyperflare_recipes.parameters import NativeDenseActivationsParameters
    from hyperflare_recipes.recipes.llada3_live_talker.bootstrap import PreparationConfig as TalkerPrepCfg
    from hyperflare_recipes.recipes.llada3_live_talker.recipe import graph_bytes_for_concurrency

    assert THINKER_RECIPE.ranks[1].state_row_bytes == continuation_row_bytes_for_geometry()
    assert THINKER_RECIPE.ranks[1].page_bytes == 6 * 64 * 576 * 2
    assert THINKER_RECIPE.ranks[1].page_tokens == 64
    assert TALKER_RECIPE.parameters.max_concurrency == 4
    assert TALKER_RECIPE.parameters.max_concurrency_limit == 8
    assert TALKER_RECIPE.ranks[1].state_row_bytes == 512
    assert TALKER_RECIPE.ranks[1].page_bytes == 1024
    assert TALKER_RECIPE.ranks[1].graph_bytes == graph_bytes_for_concurrency(4) == 4428 << 20
    assert TALKER_RECIPE.ranks[1].page_tokens == 64
    assert TALKER_RECIPE.parameters.native_dense_activations.enabled is False
    t_prep = TalkerPrepCfg(
        parameters=dc_replace(
            TALKER_RECIPE.parameters,
            native_dense_activations=NativeDenseActivationsParameters(enabled=True),
        )
    )
    assert t_prep.native_dense_activations is True
    assert t_prep.max_active == 4
    assert TalkerPrepCfg(parameters=dc_replace(TALKER_RECIPE.parameters, max_concurrency=8)).max_active == 8
    with pytest.raises(ValueError, match=r"max_active in \[1, 8\]"):
        TalkerPrepCfg(parameters=dc_replace(TALKER_RECIPE.parameters, max_concurrency=9))

    # Talker multi-slot concurrency validation (1..8) and per-slot dense KV budget check.
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    for valid_mc in (1, 4, 8):
        dc_replace(TALKER_RECIPE.parameters, max_concurrency=valid_mc).validate(
            ParameterContext(
                recipe=TALKER_RECIPE,
                checkpoint=TALKER_RECIPE.checkpoints[0],
                world_size=1,
            )
        )
    with pytest.raises(UsageError, match="must be 1 through 8"):
        dc_replace(TALKER_RECIPE.parameters, max_concurrency=9).validate(
            ParameterContext(
                recipe=TALKER_RECIPE,
                checkpoint=TALKER_RECIPE.checkpoints[0],
                world_size=1,
            )
        )
    dense_8k_kv_bytes = 28 * 2 * 8 * 8192 * 128 * 2
    assert TALKER_RECIPE.ranks[1].graph_bytes > 4 * dense_8k_kv_bytes
    assert graph_bytes_for_concurrency(8) > 8 * dense_8k_kv_bytes

    # Thinker unaligned MoE replacement rejects --quantization mxfp8 instead of falling back to BF16.
    unaligned_dir = tmp_path / "unaligned_thinker"
    unaligned_dir.mkdir(parents=True, exist_ok=True)
    unaligned_cfg = {
        "thinker_config": {
            "audio_token_id": 3902,
            "audio_config": {
                "d_model": 256,
                "encoder_layers": 2,
                "encoder_attention_heads": 4,
                "encoder_ffn_dim": 512,
                "downsample_hidden_size": 128,
                "adapter_hidden_dim": 256,
                "adapter_output_dim": 256,
                "output_dim": 256,
                "num_mel_bins": 128,
                "max_source_positions": 1500,
                "n_window": 50,
                "n_window_infer": 800,
            },
            "text_config": {
                "vocab_size": 4096,
                "hidden_size": 256,
                "intermediate_size": 512,
                "moe_intermediate_size": 192,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "n_group": 2,
                "topk_group": 1,
                "num_shared_experts": 1,
                "first_k_dense_replace": 1,
                "q_lora_rank": 128,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "max_position_embeddings": 2048,
            },
        }
    }
    (unaligned_dir / "config.json").write_text(json.dumps(unaligned_cfg), encoding="utf-8")
    inspected = THINKER_RECIPE.inspect_replacement(unaligned_dir, THINKER_RECIPE.checkpoints[0])
    assert inspected is not None and "mxfp8" not in inspected.online_quantized_device_bytes
    with pytest.raises(UsageError, match="128-aligned"):
        dc_replace(THINKER_RECIPE.parameters, quantization="mxfp8", prefill_chunk=1024).validate(
            ParameterContext(
                recipe=THINKER_RECIPE,
                checkpoint=inspected,
                world_size=1,
            )
        )

    from ignition.parameters import ParameterScope

    p_ctx = ParameterContext(
        recipe=THINKER_RECIPE,
        checkpoint=THINKER_RECIPE.checkpoints[0],
        world_size=1,
    )
    valid_sm_cap = dc_replace(THINKER_RECIPE.parameters, quantization="mxfp8", max_compute_sms=62)
    valid_sm_cap.validate(p_ctx)
    assert valid_sm_cap.max_compute_sms == 62
    assert ("max_compute_sms", ParameterScope.DEPLOYMENT, 62) in valid_sm_cap.manifest_parameters(p_ctx)
    repro_capped = valid_sm_cap.reproduction_args(p_ctx)
    assert "--max-compute-sms" in repro_capped
    idx_flag = repro_capped.index("--max-compute-sms")
    assert repro_capped[idx_flag + 1] == "62"
    assert all(
        k != "max_compute_sms"
        for k, _, _ in THINKER_RECIPE.parameters.manifest_parameters(p_ctx)
    )
    assert "--max-compute-sms" not in THINKER_RECIPE.parameters.reproduction_args(p_ctx)

    for invalid_sms in (8, 513, True):
        with pytest.raises(UsageError, match="--max-compute-sms"):
            dc_replace(THINKER_RECIPE.parameters, max_compute_sms=invalid_sms).validate(  # type: ignore[arg-type]
                ParameterContext(
                    recipe=THINKER_RECIPE,
                    checkpoint=THINKER_RECIPE.checkpoints[0],
                    world_size=1,
                )
            )
    from hyperflare_recipes.recipes.llada3_live.bootstrap import PreparationConfig as ThinkerPrepCfg

    with pytest.raises(ValueError, match="max_compute_sms"):
        ThinkerPrepCfg(parameters=dc_replace(THINKER_RECIPE.parameters, max_compute_sms=8))

    assert THINKER_RECIPE.sampling_defaults.as_dict() == {
        "seed": 0,
        "temperature": 0.3,
        "top_p": 0.9,
        "top_k": 10,
        "min_p": 0.0,
        "repetition_penalty": 1.05,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "ranges": {
            "temperature": {"min": 0.01, "max": 2.0},
            "top_p": {"min": 0.01, "max": 1.0},
            "top_k": {"min": -1, "max": 128},
            "repetition_penalty": {"min": 1.0, "max": 2.0},
        },
    }
    assert TALKER_RECIPE.sampling_defaults.as_dict() == {
        "seed": 0,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 30,
        "min_p": 0.0,
        "repetition_penalty": 1.05,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "ranges": {
            "temperature": {"min": 0.01, "max": 2.0},
            "top_p": {"min": 0.01, "max": 1.0},
            "top_k": {"min": -1, "max": 2048},
            "min_p": {"min": 0.0, "max": 1.0},
            "repetition_penalty": {"min": 1.0, "max": 2.0},
        },
    }


def test_thinker_prepare_binds_active_sm_budget_and_separates_session_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager
    from dataclasses import replace as dc_replace
    from types import SimpleNamespace
    import hashlib
    import torch

    from hyperflare_recipes.recipes.llada3_live import bootstrap as tb

    thinker_dir = tmp_path / "thinker"
    thinker_dir.mkdir(parents=True, exist_ok=True)
    cfg_bytes = json.dumps({"model_type": "llada3_live_thinker"}, sort_keys=True).encode("utf-8")
    (thinker_dir / "config.json").write_bytes(cfg_bytes)
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()

    fake_cfg = SimpleNamespace(
        max_position_embeddings=2048,
        layer_types=("kda", "kda", "kda", "mla"),
        num_attention_heads=2,
        head_dim=128,
        short_conv_kernel_size=4,
        hidden_size=256,
        vocab_size=4096,
    )
    fake_weights = SimpleNamespace(config=fake_cfg, shard=None)

    class _StopAfterSessionInit(RuntimeError):
        pass

    active_scope: list[tuple[object, object]] = []
    bind_calls: list[tuple[object, object]] = []
    observed_load_scopes: list[list[tuple[object, object]]] = []
    observed_sessions: list[tuple[str, list[tuple[object, object]]]] = []
    codec_budget_sentinel = SimpleNamespace(codec_sms=8)

    @contextmanager
    def fake_bind_active_sm_budget(device: object, budget: object):
        entry = (device, budget)
        bind_calls.append(entry)
        active_scope.append(entry)
        try:
            yield
        finally:
            active_scope.pop()

    def fake_load(_dir: Path, _device: object, *, quantization: str, progress: object = None):
        del quantization, progress
        observed_load_scopes.append(list(active_scope))
        return fake_weights

    def fake_session(**kwargs: object):
        observed_sessions.append((str(kwargs["checkpoint"]), list(active_scope)))
        raise _StopAfterSessionInit("session captured")

    monkeypatch.setattr(tb.torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(tb.torch.cuda, "mem_get_info", lambda _dev=None: (16 << 30, 32 << 30))
    monkeypatch.setattr(tb, "release_unused", lambda: None)
    monkeypatch.setattr(tb, "active_codec_sm_budget", lambda _dev: codec_budget_sentinel)
    monkeypatch.setattr(tb, "bind_active_sm_budget", fake_bind_active_sm_budget)
    monkeypatch.setattr(tb.LLaDA3LiveWeights, "load", staticmethod(fake_load))
    monkeypatch.setattr(tb.LLaDA3LivePool, "allocate", staticmethod(lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(tb.DeviceRequestState, "allocate", staticmethod(lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(tb.BatchInputs, "allocate", staticmethod(lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(tb.AdmissionBuffers, "allocate", staticmethod(lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(tb.StateCommands, "allocate", staticmethod(lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(tb.CompletionOutputs, "allocate", staticmethod(lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(tb, "attach_recipe_grammar_delivery", lambda *a, **kw: None)
    monkeypatch.setattr(
        tb.torch,
        "zeros",
        lambda shape, dtype=None, device=None: torch.empty(shape, dtype=dtype, device="cpu"),
    )
    monkeypatch.setattr(tb, "RecordedPreparationSession", fake_session)

    uncapped_cfg = tb.PreparationConfig(
        parameters=dc_replace(THINKER_RECIPE.parameters, quantization="mxfp8", max_audio_chunks=1, prefill_chunk=512),
        device=0,
        context=1024,
    )
    with pytest.raises(_StopAfterSessionInit):
        tb.prepare(tmp_path, uncapped_cfg)
    assert bind_calls == []
    assert observed_load_scopes == [[]]
    assert len(observed_sessions) == 1
    uncapped_digest, uncapped_scope = observed_sessions[0]
    assert uncapped_scope == []

    capped_cfg = tb.PreparationConfig(
        parameters=dc_replace(
            THINKER_RECIPE.parameters,
            quantization="mxfp8",
            max_audio_chunks=1,
            prefill_chunk=512,
            max_compute_sms=62,
        ),
        device=0,
        context=1024,
    )
    with pytest.raises(_StopAfterSessionInit):
        tb.prepare(tmp_path, capped_cfg)
    expected_entry = (torch.device("cuda", 0), (codec_budget_sentinel, 62))
    assert bind_calls == [expected_entry]
    assert active_scope == []
    assert observed_load_scopes[-1] == [expected_entry]
    capped_digest, capped_scope = observed_sessions[-1]
    assert capped_scope == [expected_entry]
    assert capped_digest != uncapped_digest
    expected_payload = {
        "config_sha256": cfg_sha,
        "quantization": "mxfp8",
        "max_audio_chunks": 1,
        "context": 1024,
        "prefill_chunk_size": 512,
        "max_active": THINKER_RECIPE.parameters.max_concurrency,
        "contract": "llada3_live.thinker.v1",
        "max_compute_sms": 62,
    }
    assert capped_digest == hashlib.sha256(json.dumps(expected_payload, sort_keys=True).encode()).hexdigest()


@requires_snapshot
def test_cached_snapshot_resolution_and_geometry() -> None:
    thinker = resolve("llada3.0-live", HUB_CACHE)
    talker = resolve("llada3.0-live-talker", HUB_CACHE)
    assert thinker.cached(HUB_CACHE)
    assert talker.cached(HUB_CACHE)
    thinker.verify(HUB_CACHE)
    talker.verify(HUB_CACHE)

    assert resolve(str(SNAPSHOT / "thinker")).recipe is THINKER_RECIPE
    assert resolve(str(SNAPSHOT / "talker")).recipe is TALKER_RECIPE

    t_mx = thinker.checkpoint.online_quantized_device_bytes["mxfp8"]
    s_mx = talker.checkpoint.online_quantized_device_bytes["mxfp8"]
    assert t_mx + s_mx < 12 * (1 << 30)

    assert audio_tokens_for_samples(0) == 0
    assert audio_tokens_for_samples(6_400) == 5
    assert audio_tokens_for_samples(480_000) == AUDIO_TOKENS_PER_CHUNK == 390

    t_cfg = LLaDA3LiveConfig.load(SNAPSHOT)
    assert len(t_cfg.kda_layer_indices) == 18
    assert len(t_cfg.mla_layer_indices) == 6
    assert t_cfg.mla_layer_indices == (3, 7, 11, 15, 19, 23)
    assert t_cfg.audio_token_id == 157_168

    s_cfg = LLaDA3LiveTalkerConfig.from_snapshot(SNAPSHOT)
    assert s_cfg.talker.num_hidden_layers == 28
    assert s_cfg.mtp.shared_layers == 4
    assert s_cfg.mtp.num_residual == 15
    assert s_cfg.samples_per_frame == SAMPLES_PER_STEP == 1_920
    assert s_cfg.default_speaker_id == 3011


def test_thinker_and_talker_frontend_contracts_and_isolated_newline_tokenizer(tmp_path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    from hyperflare_recipes.recipes.llada3_live.contract import (
        checkpoint_encoding,
        frontend_contract,
        transcription_frontend,
    )
    from hyperflare_recipes.recipes.llada3_live.pool import continuation_layout
    from hyperflare_recipes.recipes.llada3_live_talker.bootstrap import (
        build_isolated_newline_tokenizer_json,
    )
    from ignition.preparation.contract import CodecEncoding

    layer_types = tuple("mla" if idx % 4 == 3 else "kda" for idx in range(24))
    layout = continuation_layout(
        layer_types,
        num_heads=16,
        head_dim=128,
        conv_kernel=4,
        hidden_size=1536,
    )
    assert layout.row_bytes == continuation_row_bytes_for_geometry()

    assert checkpoint_encoding("cache.layer3.latent", "torch.uint8", (73_728,)) == CodecEncoding.LATENT_576
    assert (
        checkpoint_encoding("layer0.recurrent", "torch.float32", (16, 128, 128))
        == CodecEncoding.FLOAT32_MATRIX_128
    )

    tf = transcription_frontend()
    assert "<|audio_start|>{{ '<|audio_pad|>' * n }}<|audio_end|>" in tf["prompt_template"]
    assert "English" in tf["translation_prompt_template"]
    fc = frontend_contract(rejected_tokens=[157166])
    assert fc["transcription"] == tf
    assert fc["reasoning"]["open"] == "<think>"
    assert fc["tools"] is not None

    if (SNAPSHOT / "talker" / "tokenizer.json").is_file():
        tok_path = SNAPSHOT / "talker" / "tokenizer.json"
        nl_id = 198
    else:
        vocab = {"<unk>": 0, "\n": 198, ".\n": 199}
        for i, ch in enumerate("Speak cheerfully.Ho!WcmtoLAiv ", start=1):
            if ch not in vocab:
                vocab[ch] = i
        synth = Tokenizer(models.BPE(vocab=vocab, merges=[(".", "\n")], unk_token="<unk>"))
        synth.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.CharDelimiterSplit(" ")])
        tok_path = tmp_path / "tokenizer.json"
        synth.save(str(tok_path))
        nl_id = 198

    orig_tok = Tokenizer.from_file(str(tok_path))
    mod_tok = Tokenizer.from_str(build_isolated_newline_tokenizer_json(tok_path))
    for ins, body in (
        ("Speak cheerfully.", "Hello! Welcome to LLaDA Live."),
    ):
        assert mod_tok.encode(ins, add_special_tokens=True).ids == orig_tok.encode(ins, add_special_tokens=True).ids
        assert mod_tok.encode(body, add_special_tokens=True).ids == orig_tok.encode(body, add_special_tokens=True).ids
        joined = mod_tok.encode(f"{ins}\n{body}", add_special_tokens=True).ids
        expected = (
            orig_tok.encode(ins, add_special_tokens=True).ids
            + [nl_id]
            + orig_tok.encode(body, add_special_tokens=True).ids
        )
        assert joined == expected

    assert len(TALKER_LANGUAGES) == 10
    assert set(TALKER_LANGUAGES) == {
        "chinese",
        "english",
        "french",
        "german",
        "italian",
        "japanese",
        "korean",
        "portuguese",
        "russian",
        "spanish",
    }


def test_talker_session_identity_mxfp8_activation_mode_and_thinker_replacement_scaling(tmp_path: Path) -> None:
    from dataclasses import replace as dc_replace

    import torch

    from hyperflare_recipes.parameters import NativeDenseActivationsParameters
    from hyperflare_recipes.recipes import resolve
    from hyperflare_recipes.recipes.llada3_live.recipe import (
        RECIPE as THINKER_RECIPE,
        _DEVICE_BYTES_MXFP8,
        _audio_buffer_bytes,
    )
    from hyperflare_recipes.recipes.llada3_live_talker.bootstrap import (
        PreparationConfig as TalkerPrepCfg,
        _session_identity,
    )
    from hyperflare_recipes.recipes.llada3_live_talker.model import TalkerMxfp8Linear
    from ignition.parameters import ParameterContext

    # _session_identity and TalkerMxfp8Linear must track native_dense_activations and max_active.
    cfg_dir = tmp_path / "talker_id"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.json").write_text("{}", encoding="utf-8")
    p_off = TalkerPrepCfg(parameters=dc_replace(TALKER_RECIPE.parameters, quantization="mxfp8"))
    p_on = TalkerPrepCfg(
        parameters=dc_replace(
            TALKER_RECIPE.parameters,
            quantization="mxfp8",
            native_dense_activations=NativeDenseActivationsParameters(enabled=True),
        )
    )
    assert _session_identity(cfg_dir, p_off) != _session_identity(cfg_dir, p_on)

    lin_a8 = TalkerMxfp8Linear(
        torch.zeros((32, 32), dtype=torch.float8_e4m3fn),
        torch.zeros((32, 1), dtype=torch.uint8),
        in_features=32,
        padded_in_features=32,
        out_features=32,
        native_dense_activations=True,
    )
    assert lin_a8.native_dense_activations is True

    # Thinker _inspect_replacement rescales MXFP8 bytes and preserves miniature hidden_size for audio buffers.
    mini_thinker = write_miniature_thinker_checkpoint(tmp_path / "mini_thinker_scale")
    resolved_mini = resolve(str(mini_thinker))
    assert resolved_mini.recipe is THINKER_RECIPE
    mini_mx = resolved_mini.checkpoint.online_quantized_device_bytes["mxfp8"]
    assert 0 < mini_mx <= resolved_mini.checkpoint.device_bytes < _DEVICE_BYTES_MXFP8
    assert getattr(resolved_mini.checkpoint, "text_hidden", None) == 256
    pctx = ParameterContext(recipe=THINKER_RECIPE, checkpoint=resolved_mini.checkpoint, defaults=THINKER_RECIPE.parameters)
    base_rc = resolved_mini.checkpoint.ranks[1]
    adj_rc = THINKER_RECIPE.parameters.adjust_rank_costs(base_rc, pctx)
    assert adj_rc.graph_bytes - base_rc.graph_bytes == _audio_buffer_bytes(
        256,
        THINKER_RECIPE.parameters.max_audio_chunks,
        THINKER_RECIPE.parameters.max_concurrency,
    )


def test_talker_memory_planning_fits_32gib_mxfp8_and_96gib_bf16() -> None:
    from dataclasses import replace as dc_replace

    from hyperflare_recipes.recipes import recipes
    from hyperflare_recipes.recipes.llada3_live_talker.recipe import graph_bytes_for_concurrency
    from ignition import planning

    ckpt = TALKER_RECIPE.checkpoints[0]
    gpu_32g = (
        planning.Gpu(
            index=0,
            name="NVIDIA GeForce RTX 5090",
            uuid="GPU-32G-SM120",
            total_bytes=32 << 30,
            free_bytes=30 << 30,
            capability=(12, 0),
        ),
    )
    gpu_96g = (
        planning.Gpu(
            index=0,
            name="NVIDIA RTX PRO 6000 Blackwell",
            uuid="GPU-96G-SM120",
            total_bytes=96 << 30,
            free_bytes=95 << 30,
            capability=(12, 0),
        ),
    )

    mxfp8_plan = planning.fit(
        TALKER_RECIPE,
        ckpt,
        gpu_32g,
        parameters=dc_replace(TALKER_RECIPE.parameters, quantization="mxfp8", max_concurrency=4),
        reserve_bytes=2 << 30,
    )
    assert mxfp8_plan.fits is True
    assert mxfp8_plan.concurrency == 4
    assert mxfp8_plan.context == 8_192
    assert mxfp8_plan.guaranteed_tokens == 8_192
    assert mxfp8_plan.weights_bytes == 3_190_497_540
    assert mxfp8_plan.graph_bytes == graph_bytes_for_concurrency(4)

    bf16_plan = planning.fit(
        TALKER_RECIPE,
        ckpt,
        gpu_96g,
        parameters=dc_replace(TALKER_RECIPE.parameters, quantization="bf16", max_concurrency=4),
        reserve_bytes=2 << 30,
    )
    assert bf16_plan.fits is True
    assert bf16_plan.concurrency == 4
    assert bf16_plan.context == 8_192
    assert bf16_plan.guaranteed_tokens == 8_192
    assert bf16_plan.weights_bytes == 4_971_208_964
    assert bf16_plan.graph_bytes == graph_bytes_for_concurrency(4)

    # Max concurrency limit (8) also scales graph_bytes and fits on both targets.
    mxfp8_max_plan = planning.fit(
        TALKER_RECIPE,
        ckpt,
        gpu_32g,
        parameters=dc_replace(TALKER_RECIPE.parameters, quantization="mxfp8", max_concurrency=8),
        reserve_bytes=2 << 30,
    )
    assert mxfp8_max_plan.fits is True
    assert mxfp8_max_plan.graph_bytes == graph_bytes_for_concurrency(8)

    # CLI help for llada3.0-live-talker exposes --max-concurrency with default 4 and max 8.
    help_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from hyperflare_recipes.recipes import recipes\n"
                "from ignition.cli import parse_args\n"
                "parse_args(['export', 'llada3.0-live-talker', '--help'], recipes=recipes())\n"
            ),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--max-concurrency" in help_proc.stdout
    assert len(recipes()) > 0


# =============================================================================
# 2. Miniature Synthetic Checkpoint Builders (Real Tokenizers, < 400 MiB Weights)
# =============================================================================


def _write_synthetic_bpe_tokenizer(
    dst: Path,
    *,
    vocab_size: int,
    special_map: dict[int, str],
) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab: dict[str, int] = {"<unk>": 0}
    for tid, content in sorted(special_map.items()):
        if tid < vocab_size and content not in vocab:
            vocab[content] = tid
    idx = 1
    while len(vocab) < min(vocab_size, 512):
        tok = f"t{idx}"
        if idx not in special_map and tok not in vocab:
            vocab[tok] = idx
        idx += 1
    tok_obj = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tok_obj.save(str(dst / "tokenizer.json"))
    added_decoder = {
        str(tid): {"content": content, "special": not content.isspace()}
        for tid, content in sorted(special_map.items())
        if tid < vocab_size
    }
    tcfg = {
        "eos_token": special_map.get(max(special_map), "<|endoftext|>"),
        "added_tokens_decoder": added_decoder,
    }
    (dst / "tokenizer_config.json").write_text(json.dumps(tcfg), encoding="utf-8")


def write_miniature_thinker_checkpoint(dst: Path) -> Path:
    import torch
    from safetensors.torch import save_file

    dst.mkdir(parents=True, exist_ok=True)
    if (SNAPSHOT / "thinker" / "config.json").is_file() and (SNAPSHOT / "thinker" / "tokenizer.json").is_file():
        for asset in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            src = SNAPSHOT / "thinker" / asset
            if src.is_file():
                (dst / asset).symlink_to(src)
        raw_cfg = json.loads((SNAPSHOT / "thinker" / "config.json").read_text(encoding="utf-8"))
        vocab_size = int(raw_cfg["thinker_config"]["text_config"]["vocab_size"])
    else:
        vocab_size = 4096
        _write_synthetic_bpe_tokenizer(
            dst,
            vocab_size=vocab_size,
            special_map={
                198: "\n",
                872: "user",
                3900: "<|im_start|>",
                3901: "<|im_end|>",
                3902: "<|audio_pad|>",
                3903: "<|audio_start|>",
                3904: "<|audio_end|>",
                3905: "<think>",
                3906: "</think>",
                3907: "assistant",
            },
        )
        raw_cfg = {
            "audio_token_id": 3902,
            "thinker_config": {
                "audio_token_id": 3902,
                "audio_config": {
                    "num_mel_bins": 128,
                    "max_source_positions": 1500,
                    "n_window": 50,
                    "n_window_infer": 800,
                },
                "text_config": {
                    "vocab_size": vocab_size,
                    "bos_token_id": 3900,
                    "eos_token_id": [3901],
                    "pad_token_id": 0,
                    "mask_token_id": 3899,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 6_000_000.0,
                    "rope_interleave": True,
                    "no_kda_lora": True,
                    "kda_safe_gate": True,
                    "short_conv_kernel_size": 4,
                    "kda_lower_bound": -5.0,
                    "score_function": "sigmoid",
                    "routed_scaling_factor": 2.5,
                    "norm_topk_prob": True,
                    "layer_group_size": 4,
                    "self_spec_config": {"valid_vocab_size": 4080},
                },
            },
        }
    ac = raw_cfg["thinker_config"]["audio_config"]
    ac.update(
        d_model=256,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=512,
        downsample_hidden_size=128,
        adapter_hidden_dim=256,
        adapter_output_dim=256,
        output_dim=256,
    )
    tc = raw_cfg["thinker_config"]["text_config"]
    tc.update(
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        num_experts=8,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        num_shared_experts=1,
        first_k_dense_replace=1,
        q_lora_rank=128,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        max_position_embeddings=2048,
    )
    raw_cfg["architectures"] = ["LLaDA3LiveForConditionalGeneration"]
    (dst / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

    gen = torch.Generator(device="cpu").manual_seed(1234)

    def r_bf16(shape, scale: float = 0.02):
        return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {}
    tensors["thinker.audio_encoder.conv1.weight"] = r_bf16((128, 1, 3, 3))
    tensors["thinker.audio_encoder.conv1.bias"] = torch.zeros(128, dtype=torch.bfloat16)
    tensors["thinker.audio_encoder.conv2.weight"] = r_bf16((128, 128, 3, 3))
    tensors["thinker.audio_encoder.conv2.bias"] = torch.zeros(128, dtype=torch.bfloat16)
    tensors["thinker.audio_encoder.conv3.weight"] = r_bf16((128, 128, 3, 3))
    tensors["thinker.audio_encoder.conv3.bias"] = torch.zeros(128, dtype=torch.bfloat16)
    tensors["thinker.audio_encoder.conv_out.weight"] = r_bf16((256, 2048))
    tensors["thinker.audio_encoder.layer_norm.weight"] = torch.ones(256, dtype=torch.bfloat16)
    tensors["thinker.audio_encoder.layer_norm.bias"] = torch.zeros(256, dtype=torch.bfloat16)
    for i in range(2):
        p = f"thinker.audio_encoder.layers.{i}"
        tensors[f"{p}.self_attn_layer_norm.weight"] = torch.ones(256, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn_layer_norm.bias"] = torch.zeros(256, dtype=torch.bfloat16)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            tensors[f"{p}.self_attn.{proj}.weight"] = r_bf16((256, 256))
            tensors[f"{p}.self_attn.{proj}.bias"] = torch.zeros(256, dtype=torch.bfloat16)
        tensors[f"{p}.final_layer_norm.weight"] = torch.ones(256, dtype=torch.bfloat16)
        tensors[f"{p}.final_layer_norm.bias"] = torch.zeros(256, dtype=torch.bfloat16)
        tensors[f"{p}.fc1.weight"] = r_bf16((512, 256))
        tensors[f"{p}.fc1.bias"] = torch.zeros(512, dtype=torch.bfloat16)
        tensors[f"{p}.fc2.weight"] = r_bf16((256, 512))
        tensors[f"{p}.fc2.bias"] = torch.zeros(256, dtype=torch.bfloat16)

    tensors["thinker.multi_modal_projector.projector.0.weight"] = r_bf16((256, 256))
    tensors["thinker.multi_modal_projector.projector.0.bias"] = torch.zeros(256, dtype=torch.bfloat16)
    tensors["thinker.multi_modal_projector.projector.2.weight"] = r_bf16((256, 256))
    tensors["thinker.multi_modal_projector.projector.2.bias"] = torch.zeros(256, dtype=torch.bfloat16)

    vocab_size = int(tc["vocab_size"])
    tensors["thinker.language_model.model.word_embeddings.weight"] = r_bf16((vocab_size, 256))
    tensors["thinker.language_model.model.norm.weight"] = torch.ones(256, dtype=torch.bfloat16)
    tensors["thinker.language_model.lm_head.weight"] = r_bf16((vocab_size, 256))

    for idx in range(4):
        lp = f"thinker.language_model.model.layers.{idx}"
        tensors[f"{lp}.input_layernorm.weight"] = torch.ones(256, dtype=torch.bfloat16)
        tensors[f"{lp}.post_attention_layernorm.weight"] = torch.ones(256, dtype=torch.bfloat16)
        ap = f"{lp}.attention"
        if idx % 4 != 3:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "f_proj", "g_proj"):
                tensors[f"{ap}.{name}.weight"] = r_bf16((256, 256))
            for cname in ("q_conv1d", "k_conv1d", "v_conv1d"):
                tensors[f"{ap}.{cname}.weight"] = r_bf16((256, 1, 4))
            tensors[f"{ap}.b_proj.weight"] = r_bf16((2, 256))
            tensors[f"{ap}.A_log"] = torch.zeros(2, dtype=torch.float32)
            tensors[f"{ap}.dt_bias"] = torch.zeros(256, dtype=torch.float32)
            tensors[f"{ap}.o_norm.weight"] = torch.ones(128, dtype=torch.bfloat16)
        else:
            tensors[f"{ap}.q_a_proj.weight"] = r_bf16((128, 256))
            tensors[f"{ap}.q_a_layernorm.weight"] = torch.ones(128, dtype=torch.bfloat16)
            tensors[f"{ap}.q_b_proj.weight"] = r_bf16((2 * (128 + 64), 128))
            tensors[f"{ap}.kv_a_proj_with_mqa.weight"] = r_bf16((576, 256))
            tensors[f"{ap}.kv_a_layernorm.weight"] = torch.ones(512, dtype=torch.bfloat16)
            tensors[f"{ap}.kv_b_proj.weight"] = r_bf16((2 * (128 + 128), 512))
            tensors[f"{ap}.g_proj.weight"] = r_bf16((2, 256))
            tensors[f"{ap}.dense.weight"] = r_bf16((256, 256))

        mp = f"{lp}.mlp"
        if idx == 0:
            tensors[f"{mp}.gate_proj.weight"] = r_bf16((512, 256))
            tensors[f"{mp}.up_proj.weight"] = r_bf16((512, 256))
            tensors[f"{mp}.down_proj.weight"] = r_bf16((256, 512))
        else:
            tensors[f"{mp}.gate.weight"] = torch.randn((8, 256), generator=gen, dtype=torch.float32) * 0.02
            tensors[f"{mp}.gate.expert_bias"] = torch.zeros(8, dtype=torch.float32)
            tensors[f"{mp}.shared_experts.gate_proj.weight"] = r_bf16((128, 256))
            tensors[f"{mp}.shared_experts.up_proj.weight"] = r_bf16((128, 256))
            tensors[f"{mp}.shared_experts.down_proj.weight"] = r_bf16((256, 128))
            for e in range(8):
                tensors[f"{mp}.experts.{e}.gate_proj.weight"] = r_bf16((128, 256))
                tensors[f"{mp}.experts.{e}.up_proj.weight"] = r_bf16((128, 256))
                tensors[f"{mp}.experts.{e}.down_proj.weight"] = r_bf16((256, 128))

    save_file(tensors, str(dst / "model.safetensors"))
    return dst


def write_miniature_talker_checkpoint(dst: Path) -> Path:
    import torch
    from safetensors.torch import save_file

    from hyperflare_recipes.recipes.llada3_live_talker.config import LLaDA3LiveTalkerConfig
    from hyperflare_recipes.recipes.llada3_live_talker.model import PreparedLLaDA3LiveTalker

    dst.mkdir(parents=True, exist_ok=True)
    if (SNAPSHOT / "talker" / "config.json").is_file() and (SNAPSHOT / "talker" / "tokenizer.json").is_file():
        for asset in ("tokenizer.json", "tokenizer_config.json"):
            src = SNAPSHOT / "talker" / asset
            if src.is_file():
                (dst / asset).symlink_to(src)
        raw_cfg = json.loads((SNAPSHOT / "talker" / "config.json").read_text(encoding="utf-8"))
    else:
        text_vocab = 4096
        _write_synthetic_bpe_tokenizer(
            dst,
            vocab_size=text_vocab,
            special_map={
                198: "\n",
                872: "user",
                3800: "<|im_start|>",
                3801: "<|im_end|>",
                3802: "<|tts_pad|>",
                3803: "<|tts_bos|>",
                3804: "<|tts_eos|>",
                3805: "assistant",
            },
        )
        raw_cfg = {
            "sample_rate": 24000,
            "samples_per_frame": 1920,
            "feedback_codebooks": 16,
            "default_speaker": "llada_female",
            "speakers": {"default": {"id": 3011}, "llada_female": {"id": 3011}},
            "im_start_token_id": 3800,
            "im_end_token_id": 3801,
            "tts_pad_token_id": 3802,
            "tts_bos_token_id": 3803,
            "tts_eos_token_id": 3804,
            "seg_text_eos_token_id": 3806,
            "default_mtp_top_k": 50,
            "default_pad_after": 4,
            "talker_config": {
                "vocab_size": 3072,
                "text_vocab_size": text_vocab,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1_000_000.0,
                "attention_bias": False,
                "num_code_groups": 16,
                "codec_pad_id": 2148,
                "codec_bos_id": 2149,
                "codec_eos_token_id": 2150,
                "codec_seg_eos_id": 2158,
                "codec_think_id": 2154,
                "codec_nothink_id": 2155,
                "codec_think_bos_id": 2156,
                "codec_think_eos_id": 2157,
                "codec_language_id": {
                    "chinese": 2055,
                    "english": 2050,
                    "french": 2061,
                    "german": 2053,
                    "italian": 2070,
                    "japanese": 2058,
                    "korean": 2064,
                    "portuguese": 2071,
                    "russian": 2069,
                    "spanish": 2054,
                },
            },
            "mtp_config": {
                "num_codebooks": 16,
                "vocab_size": 2048,
                "norm_eps": 1e-6,
                "rope_theta": 1_000_000.0,
                "attention_gate": True,
                "residual_stream": True,
            },
            "decoder_config": {
                "codebook_size": 2048,
                "num_quantizers": 16,
                "num_semantic_quantizers": 1,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10_000.0,
                "attention_bias": False,
                "upsampling_ratios": [2, 2],
                "upsample_rates": [8, 5, 4, 3],
            },
        }
    raw_cfg["default_mtp_keep_recent_frames"] = 4
    raw_cfg["default_sliding_seen"] = 8
    tc = raw_cfg["talker_config"]
    tc.update(
        hidden_size=256,
        text_hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
    )
    mc = raw_cfg["mtp_config"]
    mc.update(
        backbone_dim=256,
        dim=128,
        intermediate_size=256,
        num_heads=2,
        num_kv_heads=1,
        head_dim=64,
        shared_layers=2,
    )
    dc = raw_cfg["decoder_config"]
    dc.update(
        codebook_dim=128,
        latent_dim=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        sliding_window=8,
        decoder_dim=256,
    )
    raw_cfg["architectures"] = ["LLaDA3LiveTalkerForConditionalGeneration"]
    (dst / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

    cfg = LLaDA3LiveTalkerConfig.from_dict(raw_cfg)
    torch.manual_seed(4321)
    cpu_model = PreparedLLaDA3LiveTalker(cfg)
    tensors: dict[str, torch.Tensor] = {}
    for name, param in cpu_model.named_parameters():
        if name.startswith("speech_decoder.rvq_"):
            continue
        dt = torch.float32 if name.startswith("speech_decoder.") else torch.bfloat16
        t = (torch.randn_like(param.data, dtype=torch.float32) * 0.02).to(dt)
        if "norm.weight" in name or "layernorm.weight" in name:
            t = torch.ones_like(param.data, dtype=dt)
        tensors[name] = t

    vq_dim = cfg.decoder.codebook_dim // 2
    tensors["speech_decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage"] = torch.ones(
        cfg.decoder.codebook_size, dtype=torch.float32
    )
    tensors["speech_decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"] = (
        torch.randn((cfg.decoder.codebook_size, vq_dim), dtype=torch.float32) * 0.02
    )
    tensors["speech_decoder.quantizer.rvq_first.output_proj.weight"] = (
        torch.randn((cfg.decoder.codebook_dim, vq_dim, 1), dtype=torch.float32) * 0.02
    )
    tensors["speech_decoder.quantizer.rvq_rest.output_proj.weight"] = (
        torch.randn((cfg.decoder.codebook_dim, vq_dim, 1), dtype=torch.float32) * 0.02
    )
    for q_idx in range(cfg.decoder.num_quantizers - 1):
        tensors[f"speech_decoder.quantizer.rvq_rest.vq.layers.{q_idx}._codebook.cluster_usage"] = torch.ones(
            cfg.decoder.codebook_size, dtype=torch.float32
        )
        tensors[f"speech_decoder.quantizer.rvq_rest.vq.layers.{q_idx}._codebook.embedding_sum"] = (
            torch.randn((cfg.decoder.codebook_size, vq_dim), dtype=torch.float32) * 0.02
        )

    save_file(tensors, str(dst / "model.safetensors"))
    return dst


# =============================================================================
# 2b. CPU Multi-Slot Parity, Inactive-Row Isolation & Helios Audio PCM Contract
# =============================================================================


class _CpuPreparedAdmission:
    """CPU reference matching ``PreparedAdmission`` validation and slot scatter rules."""

    def __init__(self, state, buffers, completion, frame_index, submission_sequence, *, capacity: int) -> None:
        import torch

        self.state = state
        self.buffers = buffers
        self.completion = completion
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.capacity = capacity
        self.errors = torch.zeros(state.capacity, dtype=torch.int32, device=state.generation.device)

    def validate(self):
        import torch

        b = self.buffers
        s = self.state
        slots_cap = s.capacity
        vocab = s.vocab_size
        self.errors.zero_()
        count = int(b.admission_count[0].item())
        limit = min(max(count, 0), slots_cap)
        for row in range(limit):
            slot = int(b.admission_slots[row].item())
            epoch = int(b.admission_generations[row].item())
            slot_valid = 0 <= slot < slots_cap
            valid = slot_valid and (count <= self.capacity) and (epoch > 0)
            if slot_valid:
                valid = valid and (epoch > int(s.generation[slot].item()))
            params = b.admission_parameters[row]
            valid = valid and bool(torch.isfinite(params).all().item())
            temp, top_p, min_p, rep = (float(params[i].item()) for i in range(4))
            tiny = torch.finfo(torch.float32).tiny
            valid = valid and temp >= tiny and top_p >= tiny and top_p <= 1.0
            valid = valid and 0.0 <= min_p <= 1.0 and rep >= tiny
            k = int(b.admission_top_k[row].item())
            budget = int(b.admission_max_new_tokens[row].item())
            valid = valid and (-1 <= k <= vocab) and (0 <= budget <= 2_147_483_647)
            eos_cnt = int(b.admission_eos_count[row].item())
            valid = valid and (0 <= eos_cnt <= 8)
            if valid and eos_cnt > 0:
                eos_vals = b.admission_eos_token_ids[row, :eos_cnt]
                valid = valid and bool(((eos_vals >= 0) & (eos_vals < vocab)).all().item())
            gen_en = int(b.admission_grammar_enabled[row].item())
            valid = valid and gen_en in (0, 1)
            valid = valid and bool((b.admission_histogram[row] >= 0).all().item())
            dup_cnt = sum(
                1
                for r2 in range(min(count, self.capacity))
                if int(b.admission_slots[r2].item()) == slot
            )
            err = (0 if valid else 1) | (2 if dup_cnt > 1 else 0)
            self.errors[row] = err
        return self.errors

    def apply(self) -> None:
        b = self.buffers
        s = self.state
        slots_cap = s.capacity
        count = int(b.admission_count[0].item())
        frame = int((self.frame_index[0] & 1).item())
        seq = int(self.submission_sequence[0].item())
        rec_plane = self.completion.records[frame]
        rec_plane.zero_()
        rec_plane[:, 4] = -1
        rec_plane[:, 12] = -1
        rec_plane[:, 15] = 1
        rec_plane[:, 16:] = -1

        for slot in range(slots_cap):
            matches = [
                r
                for r in range(min(max(count, 0), self.capacity))
                if int(b.admission_slots[r].item()) == slot
            ]
            if not matches:
                continue
            row = matches[0]
            epoch = int(b.admission_generations[row].item())
            err = int(self.errors[row].item())
            consumed = int(s.consumed_tokens[slot].item())
            if err == 0:
                s.histogram[slot].copy_(b.admission_histogram[row])
                s.grammar_mask[slot].copy_(b.admission_grammar_mask[row])
                s.parameters[slot].copy_(b.admission_parameters[row])
                s.eos_token_ids[slot].copy_(b.admission_eos_token_ids[row])
                s.eos_count[slot] = b.admission_eos_count[row]
                s.generation[slot] = epoch
                s.seed[slot : slot + 1].copy_(b.admission_seed_bits[row : row + 1].view(s.seed.dtype))
                s.rng_counter[slot] = 0
                s.top_k[slot] = b.admission_top_k[row]
                budget = int(b.admission_max_new_tokens[row].item())
                s.max_new_tokens[slot] = budget
                s.grammar_enabled[slot] = b.admission_grammar_enabled[row]
                s.generated_tokens[slot] = 0
                s.pending_token[slot] = -1
                status = 1 if budget > 0 else 2
                s.status[slot] = status
                s.error_code[slot] = 0
                code = 0
            else:
                status = 3
                code = 4 if (err & 2) != 0 else 5
            rec_plane[slot, 0] = epoch
            rec_plane[slot, 1] = seq
            rec_plane[slot, 2] = consumed
            rec_plane[slot, 3] = 0
            rec_plane[slot, 4] = -1
            rec_plane[slot, 5] = status
            rec_plane[slot, 6] = code
            rec_plane[slot, 7] = 0
            rec_plane[slot, 13] = max(consumed - 1, 0)


class _CpuPreparedSampling:
    """Slot-invariant CPU Philox4x32-10 reference matching ``PreparedSampling``."""

    def __init__(
        self,
        logits,
        state,
        row_slot_ids,
        row_generations,
        live_rows,
        completion,
        frame_index,
        submission_sequence,
        *,
        sample_enabled,
    ) -> None:
        self.logits = logits
        self.state = state
        self.slots = row_slot_ids
        self.generations = row_generations
        self.live_rows = live_rows
        self.completion = completion
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.sample_enabled = sample_enabled

    def __call__(self) -> None:
        import torch
        from ignition.components.sampling import philox4x32_reference

        s = self.state
        rows, vocab = self.logits.shape
        live = int(self.live_rows[0].item())
        frame = int((self.frame_index[0] & 1).item())
        seq = int(self.submission_sequence[0].item())
        rec_plane = self.completion.records[frame]
        rec_plane.zero_()
        rec_plane[:, 4] = -1
        rec_plane[:, 12] = -1
        rec_plane[:, 15] = 1
        rec_plane[:, 16:] = -1

        for slot in range(s.capacity):
            epoch = int(s.generation[slot].item())
            matches = [
                r
                for r in range(min(rows, max(live, 0)))
                if int(self.slots[r].item()) == slot and int(self.generations[r].item()) == epoch
            ]
            state_val = int(s.status[slot].item())
            code_val = int(s.error_code[slot].item())
            token = -1
            generated = int(s.generated_tokens[slot].item())

            if len(matches) > 1:
                state_val, code_val = 3, 4
                s.status[slot] = state_val
                s.error_code[slot] = code_val
            elif len(matches) == 1:
                row = matches[0]
                if state_val == 1 and int(self.sample_enabled[row].item()) != 0:
                    if int(s.pending_token[slot].item()) >= 0:
                        state_val, code_val = 3, 2
                    elif generated >= int(s.max_new_tokens[slot].item()):
                        state_val = 2
                    else:
                        x = self.logits[row].float().clone()
                        temp, top_p, min_p, rep, pres, freq = (
                            float(s.parameters[slot, i].item()) for i in range(6)
                        )
                        if not (rep == 1.0 and pres == 0.0 and freq == 0.0):
                            counts = s.histogram[slot].float()
                            seen = counts > 0
                            penalized = torch.where(x > 0.0, x / rep, x * rep) - pres
                            x = torch.where(seen, penalized, x) - freq * counts
                        x = x / temp
                        top_k = int(s.top_k[slot].item())
                        if 0 < top_k < vocab:
                            kth = torch.topk(x, top_k).values[-1]
                            x = torch.where(x >= kth, x, torch.full_like(x, float("-inf")))
                        probs = torch.softmax(x, dim=-1)
                        if top_p < 1.0:
                            sorted_p, _ = torch.sort(probs, descending=True)
                            cum = torch.cumsum(sorted_p, dim=-1)
                            cutoff_mask = (cum - sorted_p) >= top_p
                            cutoff_mask[0] = False
                            kept_thresh = sorted_p[~cutoff_mask][-1]
                            probs = torch.where(probs >= kept_thresh, probs, torch.zeros_like(probs))
                        if min_p > 0.0:
                            p_max = probs.max()
                            probs = torch.where(probs >= min_p * p_max, probs, torch.zeros_like(probs))
                        probs = probs / probs.sum()

                        seed_u64 = int(s.seed[slot].item())
                        ctr_u64 = int(s.rng_counter[slot].item())
                        w0, _, _, _ = philox4x32_reference(seed_u64, ctr_u64)
                        u = (w0 + 0.5) / 4294967296.0
                        cdf = torch.cumsum(probs, dim=-1)
                        token = int(torch.searchsorted(cdf, torch.tensor(u, dtype=torch.float32)).clamp(0, vocab - 1).item())
                        generated += 1
                        s.pending_token[slot] = token
                        s.generated_tokens[slot] = generated
                        s.rng_counter[slot] = ctr_u64 + 1
                        s.histogram[slot, token] += 1
                        eos_cnt = int(s.eos_count[slot].item())
                        eos_hit = eos_cnt > 0 and bool((s.eos_token_ids[slot, :eos_cnt] == token).any().item())
                        state_val = 2 if (eos_hit or generated >= int(s.max_new_tokens[slot].item())) else 1
                    s.status[slot] = state_val
                    s.error_code[slot] = code_val

            consumed = int(s.consumed_tokens[slot].item())
            active = len(matches) > 0
            if active:
                rec_plane[slot, 0] = epoch
                rec_plane[slot, 1] = seq
                rec_plane[slot, 2] = consumed
                rec_plane[slot, 3] = generated
                rec_plane[slot, 4] = token
                rec_plane[slot, 5] = state_val
                rec_plane[slot, 6] = code_val
                rec_plane[slot, 7] = 0
                rec_plane[slot, 8] = 1 if token >= 0 else 0
                rec_plane[slot, 13] = max(consumed - 1, 0)
                rec_plane[slot, 16] = token


def _build_cpu_talker_harness(mini_dir: Path, *, max_concurrency: int, fp32_backbone: bool = True):
    import torch

    from hyperflare_recipes.recipes.llada3_live_talker.bootstrap import (
        PreparationConfig,
        build_talker_runtime,
    )
    from hyperflare_recipes.recipes.llada3_live_talker.config import (
        PAGE_TOKENS,
        LLaDA3LiveTalkerConfig,
    )
    from hyperflare_recipes.recipes.llada3_live_talker.model import PreparedLLaDA3LiveTalker
    from hyperflare_recipes.recipes.llada3_live_talker.recipe import LLaDA3LiveTalkerParameters
    from ignition.components.capacity import request_capacity
    from ignition.components.completion import CompletionOutputs
    from ignition.components.sampling import AdmissionBuffers, DeviceRequestState

    device = torch.device("cpu")
    cfg = LLaDA3LiveTalkerConfig.from_snapshot(mini_dir)
    params = LLaDA3LiveTalkerParameters(
        quantization="bf16",
        max_concurrency=max_concurrency,
        prefill_chunk=64,
        autotune_effort="off",
    )
    prep_cfg = PreparationConfig(parameters=params, device=0, context=256)
    slots = request_capacity(prep_cfg.max_active)
    total_pages = slots * (prep_cfg.max_context // PAGE_TOKENS)

    model = PreparedLLaDA3LiveTalker.empty_on_meta(cfg)
    model.load_from_safetensors(mini_dir / "model.safetensors", device=device, quantization="bf16")
    if fp32_backbone:
        # Promote Talker & MTP weights to FP32 so M=1 vs M=4 CPU GEMMs match within FP32 precision.
        model.to(dtype=torch.float32)

    state_pool = torch.zeros((slots + 1, 512), device=device, dtype=torch.uint8)
    kv_pages = torch.zeros((total_pages, 1024), device=device, dtype=torch.uint8)

    # Wire CPU admission & sampling shims to a runtime bundle by binding its buffers after creation.
    # Build dummy shims first, then rebind to the runtime's allocated tensors.
    dummy_state = DeviceRequestState.allocate(device, vocab_size=cfg.talker.vocab_size, capacity=slots)
    dummy_admit = AdmissionBuffers.allocate(device, vocab_size=cfg.talker.vocab_size, capacity=slots)
    dummy_comp = CompletionOutputs.allocate((2, slots, 24), device=device)
    dummy_i32 = torch.zeros(1, dtype=torch.int32)
    dummy_i64 = torch.zeros(1, dtype=torch.int64)
    dummy_logits = torch.zeros((slots, cfg.talker.vocab_size), dtype=torch.float32)

    adm = _CpuPreparedAdmission(dummy_state, dummy_admit, dummy_comp, dummy_i32, dummy_i64, capacity=slots)
    samp_pre = _CpuPreparedSampling(
        dummy_logits[:1], dummy_state, dummy_i32, dummy_i64, dummy_i32, dummy_comp, dummy_i32, dummy_i64, sample_enabled=dummy_i32
    )
    samp_dec = _CpuPreparedSampling(
        dummy_logits, dummy_state, dummy_i32, dummy_i64, dummy_i32, dummy_comp, dummy_i32, dummy_i64, sample_enabled=dummy_i32
    )
    samp_res = _CpuPreparedSampling(
        dummy_logits, dummy_state, dummy_i32, dummy_i64, dummy_i32, dummy_comp, dummy_i32, dummy_i64, sample_enabled=dummy_i32
    )

    rt = build_talker_runtime(
        model,
        cfg,
        mini_dir,
        prep_cfg,
        device=device,
        state_pool=state_pool,
        kv_pages=kv_pages,
        prepared_admission=adm,
        prepared_prefill_sampling=samp_pre,
        prepared_sampling=samp_dec,
        prepared_resume_sampling=samp_res,
    )

    b = rt.buffers
    adm.state = rt.req_state
    adm.buffers = rt.admit_bufs
    adm.completion = rt.completion
    adm.frame_index = b["frame_index"]
    adm.submission_sequence = b["submission_sequence"]

    for s_obj, l_buf, r_slots, r_gens, s_en in (
        (samp_pre, rt.prefill_logits_buf, b["row_slot_ids"][:1], b["row_generations"][:1], b["sample_enabled"][:1]),
        (samp_dec, rt.logits_buf, b["row_slot_ids"], b["row_generations"], b["sample_enabled"]),
        (samp_res, rt.logits_buf, b["row_slot_ids"], b["row_generations"], rt.resume_sample_enabled),
    ):
        s_obj.logits = l_buf
        s_obj.state = rt.req_state
        s_obj.slots = r_slots
        s_obj.generations = r_gens
        s_obj.live_rows = b["live_rows"]
        s_obj.completion = rt.completion
        s_obj.frame_index = b["frame_index"]
        s_obj.submission_sequence = b["submission_sequence"]
        s_obj.sample_enabled = s_en

    return rt


def test_cpu_talker_multislot_parity_inactive_row_isolation_and_audio_pcm_contract(
    tmp_path: Path,
) -> None:
    import torch
    from ignition.components.sampling import RequestAdmission

    mini_dir = write_miniature_talker_checkpoint(tmp_path / "mini_talker_cpu_multislot")

    # 1. Verify BF16 multi-slot graph signatures, buffer geometry, kv_pages scaling, and contracts.
    rt_bf16 = _build_cpu_talker_harness(mini_dir, max_concurrency=4, fp32_backbone=False)
    assert rt_bf16.max_active == 4
    assert rt_bf16.total_pages == 4 * (256 // 64) == 16
    assert tuple(rt_bf16.buffers["kv_pages"].shape) == (16, 1024)
    assert rt_bf16.buffers["memory_capacity"].tolist() == [5, 16]
    assert tuple(rt_bf16.buffers["audio_pcm"].shape) == (4, 1, SAMPLES_PER_STEP)
    assert tuple(rt_bf16.buffers["audio_pcm_prefill"].shape) == (1, 1, SAMPLES_PER_STEP)
    assert rt_bf16.signatures["prefill_64"].batch_capacity == 1
    assert rt_bf16.signatures["prefill_64"].output_bindings[0].buffer_name == "audio_pcm_prefill"
    for batched_graph in ("init", "restore", "snapshot", "resume", "decode_1"):
        assert rt_bf16.signatures[batched_graph].batch_capacity == 4
    assert rt_bf16.signatures["decode_1"].output_bindings[0].buffer_name == "audio_pcm"
    assert rt_bf16.signatures["resume"].output_bindings[0].buffer_name == "audio_pcm"

    # Exercise BF16 multi-slot init -> prefill -> decode -> fail-closed snapshot/restore -> invalid resume (error 33).
    b_bf16 = rt_bf16.buffers
    rt_bf16.admit_bufs.admission_slots.fill_(-1)
    rt_bf16.admit_bufs.stage(0, 1, RequestAdmission(generation=1, seed=7, temperature=0.7, top_p=0.9), [1])
    rt_bf16.admit_bufs.stage(1, 3, RequestAdmission(generation=2, seed=9, temperature=0.7, top_p=0.9), [1])
    rt_bf16.admit_bufs.admission_count.fill_(2)
    b_bf16["frame_index"].fill_(0)
    b_bf16["submission_sequence"].fill_(1)
    rt_bf16.forwards["init"]()
    assert rt_bf16.talker_kv_k.dtype == torch.bfloat16 and rt_bf16.mtp_kv_k.dtype == torch.bfloat16

    for bf_slot, bf_gen in ((1, 1), (3, 2)):
        b_bf16["row_slot_ids"].fill_(-1)
        b_bf16["row_slot_ids"][0] = bf_slot
        b_bf16["row_generations"].fill_(bf_gen)
        b_bf16["live_rows"].fill_(1)
        b_bf16["query_lengths"].fill_(5)
        b_bf16["sample_enabled"].fill_(1)
        b_bf16["token_ids"].zero_()
        b_bf16["token_ids"][:5].copy_(torch.tensor([11, 12, 13, 14, 15], dtype=torch.int32))
        b_bf16["frame_index"].fill_(1)
        b_bf16["submission_sequence"].fill_(2 + bf_slot)
        rt_bf16.forwards["prefill_64"]()
        assert torch.isfinite(b_bf16["audio_pcm_prefill"]).all()

    b_bf16["row_slot_ids"].copy_(torch.tensor([3, 1, 0, -1], dtype=torch.int32))
    b_bf16["row_generations"].copy_(torch.tensor([2, 1, 0, 0], dtype=torch.int64))
    b_bf16["live_rows"].fill_(2)
    b_bf16["query_lengths"].fill_(1)
    b_bf16["sample_enabled"].fill_(1)
    b_bf16["frame_index"].fill_(0)
    b_bf16["submission_sequence"].fill_(10)
    rt_bf16.forwards["decode_1"]()
    assert torch.isfinite(b_bf16["audio_pcm"][:2]).all()
    assert int(b_bf16["completion_records"][0, 1, 7].item()) == SAMPLES_PER_STEP
    assert int(b_bf16["completion_records"][0, 3, 7].item()) == SAMPLES_PER_STEP
    assert int(b_bf16["completion_records"][0, 0, 7].item()) == 0
    assert int(b_bf16["completion_records"][0, 2, 7].item()) == 0

    # Fail-closed multi-slot snapshot and restore emit ERROR=3, INVALID_ADMISSION=5 on targeted slots only.
    b_bf16["frame_index"].fill_(1)
    b_bf16["submission_sequence"].fill_(11)
    rt_bf16.forwards["snapshot"]()
    assert int(b_bf16["completion_records"][1, 1, 5].item()) == 3
    assert int(b_bf16["completion_records"][1, 1, 6].item()) == 5
    assert int(b_bf16["completion_records"][1, 3, 5].item()) == 3
    assert int(b_bf16["completion_records"][1, 3, 6].item()) == 5
    assert int(b_bf16["completion_records"][1, 0, 5].item()) == 0
    assert int(rt_bf16.req_state.status[1].item()) == 1 and int(rt_bf16.req_state.status[3].item()) == 1

    b_bf16["frame_index"].fill_(0)
    b_bf16["submission_sequence"].fill_(12)
    rt_bf16.forwards["restore"]()
    assert int(b_bf16["completion_records"][0, 1, 5].item()) == 3
    assert int(b_bf16["completion_records"][0, 3, 5].item()) == 3
    assert int(rt_bf16.req_state.status[1].item()) == 1 and int(rt_bf16.req_state.status[3].item()) == 1

    # Invalid resume on slot 3 (pending_token >= 0) rejects slot 3 with error 33 without mutating slot 1!
    b_bf16["row_slot_ids"].copy_(torch.tensor([3, 0, 0, 0], dtype=torch.int32))
    b_bf16["row_generations"].copy_(torch.tensor([2, 0, 0, 0], dtype=torch.int64))
    b_bf16["live_rows"].fill_(1)
    b_bf16["frame_index"].fill_(1)
    b_bf16["submission_sequence"].fill_(13)
    rt_bf16.forwards["resume"]()
    assert int(b_bf16["completion_records"][1, 3, 5].item()) == 3
    assert int(b_bf16["completion_records"][1, 3, 6].item()) == 33
    assert int(b_bf16["completion_records"][1, 3, 7].item()) == 0
    assert int(rt_bf16.req_state.status[1].item()) == 1
    del rt_bf16

    # 2. Run 3 independent single-slot (max_concurrency=1) reference trajectories across 10 decode
    #    frames (crossing both mtp_keep_recent_frames=4 compaction and sliding_seen=8 eviction).
    slot_specs = {
        0: {
            "admission": RequestAdmission(
                generation=1,
                seed=101,
                max_new_tokens=32,
                temperature=0.7,
                top_k=30,
                top_p=0.9,
                repetition_penalty=1.15,
            ),
            "chunks": [[11, 12, 13, 14, 15, 16]],
            "lang": -1,
        },
        2: {
            "admission": RequestAdmission(
                generation=3,
                seed=202,
                max_new_tokens=32,
                temperature=0.8,
                top_k=25,
                top_p=0.95,
                repetition_penalty=1.10,
            ),
            "chunks": [[10, 198, 21, 22, 23, 24, 25]],  # Instruction prefix -> distinct mtp_plen
            "lang": 1,
        },
        3: {
            "admission": RequestAdmission(
                generation=5,
                seed=305,
                max_new_tokens=32,
                temperature=0.6,
                top_k=20,
                top_p=0.85,
                repetition_penalty=1.05,
            ),
            "chunks": [[31, 32, 33], [34, 35, 36, 37]],  # 2-chunk prefill (sample_enabled=0 -> 1)
            "lang": 0,
        },
    }
    num_decode_steps = 10
    ref_tokens: dict[int, list[int]] = {}
    ref_pcms: dict[int, list[torch.Tensor]] = {}
    ref_final_state: dict[int, dict[str, torch.Tensor]] = {}

    for slot_id, spec in slot_specs.items():
        rt1 = _build_cpu_talker_harness(mini_dir, max_concurrency=1, fp32_backbone=True)
        b1 = rt1.buffers
        rt1.admit_bufs.admission_slots.fill_(-1)
        rt1.admit_bufs.stage(0, 0, spec["admission"], [1])
        rt1.admit_bufs.admission_count.fill_(1)
        b1["frame_index"].fill_(0)
        b1["submission_sequence"].fill_(1)
        rt1.forwards["init"]()

        seq_no = 2
        toks: list[int] = []
        pcms: list[torch.Tensor] = []
        chunks = spec["chunks"]
        for c_idx, chunk in enumerate(chunks):
            is_last = c_idx == len(chunks) - 1
            b1["row_slot_ids"].fill_(0)
            b1["row_generations"].fill_(spec["admission"].generation)
            b1["live_rows"].fill_(1)
            b1["query_lengths"].fill_(len(chunk))
            b1["sample_enabled"].fill_(1 if is_last else 0)
            b1["language_indices"].fill_(spec["lang"])
            b1["token_ids"].zero_()
            b1["token_ids"][: len(chunk)].copy_(torch.tensor(chunk, dtype=torch.int32))
            f_idx = seq_no & 1
            b1["frame_index"].fill_(f_idx)
            b1["submission_sequence"].fill_(seq_no)
            seq_no += 1
            rt1.forwards["prefill_64"]()
            if is_last:
                toks.append(int(b1["request_pending_token"][0].item()))
                assert int(b1["completion_records"][f_idx, 0, 7].item()) == SAMPLES_PER_STEP
                pcms.append(b1["audio_pcm"][0].clone())
            else:
                assert int(b1["completion_records"][f_idx, 0, 7].item()) == 0

        for step_idx in range(num_decode_steps):
            b1["row_slot_ids"].fill_(0)
            b1["row_generations"].fill_(spec["admission"].generation)
            b1["live_rows"].fill_(1)
            b1["query_lengths"].fill_(1)
            # Exercise deferred decode(sample_enabled=0) -> resume on step 4 for every reference run.
            if step_idx == 4:
                b1["sample_enabled"].fill_(0)
                f_idx = seq_no & 1
                b1["frame_index"].fill_(f_idx)
                b1["submission_sequence"].fill_(seq_no)
                seq_no += 1
                rt1.forwards["decode_1"]()
                assert int(b1["completion_records"][f_idx, 0, 7].item()) == 0
                f_idx = seq_no & 1
                b1["frame_index"].fill_(f_idx)
                b1["submission_sequence"].fill_(seq_no)
                seq_no += 1
                rt1.forwards["resume"]()
            else:
                b1["sample_enabled"].fill_(1)
                f_idx = seq_no & 1
                b1["frame_index"].fill_(f_idx)
                b1["submission_sequence"].fill_(seq_no)
                seq_no += 1
                rt1.forwards["decode_1"]()
            toks.append(int(b1["request_pending_token"][0].item()))
            assert int(b1["completion_records"][f_idx, 0, 7].item()) == SAMPLES_PER_STEP
            pcms.append(b1["audio_pcm"][0].clone())

        ref_tokens[slot_id] = toks
        ref_pcms[slot_id] = pcms
        ref_final_state[slot_id] = {
            "talker_kv_k": rt1.talker_kv_k[:, 0].clone(),
            "talker_kv_v": rt1.talker_kv_v[:, 0].clone(),
            "mtp_kv_k": rt1.mtp_kv_k[:, 0].clone(),
            "mtp_kv_v": rt1.mtp_kv_v[:, 0].clone(),
            "mtp_plen": rt1.mtp_plen[0].clone(),
            "mtp_len": rt1.mtp_len[0].clone(),
            "c2w_kv_k": rt1.c2w_state.kv_k[:, 0].clone(),
            "c2w_kv_v": rt1.c2w_state.kv_v[:, 0].clone(),
            "c2w_conv0": rt1.c2w_state.conv_states[0][0].clone(),
            "c2w_trans0": rt1.c2w_state.transconv_states[0][0].clone(),
            "c2w_frame": rt1.c2w_state.frame_index[0].clone(),
            "seen_ring": rt1.seen_ring[0].clone(),
            "histogram": rt1.req_state.histogram[0].clone(),
            "pos_cursor": rt1.pos_cursor[0].clone(),
            "frame_step": rt1.frame_step[0].clone(),
        }

    # 3. Execute multi-slot (max_concurrency=4) interleaved prefill, batched decode, permuted rows,
    #    deferred resume, inactive padding rows with row_slot_ids=0, and mid-stream run_init.
    rt4 = _build_cpu_talker_harness(mini_dir, max_concurrency=4, fp32_backbone=True)
    b4 = rt4.buffers
    seq4 = 1

    # Admit slots 0 and 2 together in one packed init batch; leave unused rows pointing at slot 0
    # to verify run_init's admission_count bound never clobbers admitted slot 0.
    rt4.admit_bufs.admission_slots.fill_(0)
    rt4.admit_bufs.stage(0, 0, slot_specs[0]["admission"], [1])
    rt4.admit_bufs.stage(1, 2, slot_specs[2]["admission"], [1])
    rt4.admit_bufs.admission_count.fill_(2)
    b4["frame_index"].fill_(seq4 & 1)
    b4["submission_sequence"].fill_(seq4)
    seq4 += 1
    rt4.forwards["init"]()
    assert int(rt4.req_state.status[0].item()) == 1
    assert int(rt4.req_state.status[1].item()) == 0
    assert int(rt4.req_state.status[2].item()) == 1

    got_tokens: dict[int, list[int]] = {0: [], 2: [], 3: []}
    got_pcms: dict[int, list[torch.Tensor]] = {0: [], 2: [], 3: []}

    # Prefill slot 0 and slot 2 (with inactive trailing rows set to slot 0!).
    for s_id in (0, 2):
        chunk = slot_specs[s_id]["chunks"][0]
        b4["row_slot_ids"].fill_(0)
        b4["row_slot_ids"][0] = s_id
        b4["row_generations"].fill_(slot_specs[0]["admission"].generation)
        b4["row_generations"][0] = slot_specs[s_id]["admission"].generation
        b4["live_rows"].fill_(1)
        b4["query_lengths"].fill_(1)
        b4["query_lengths"][0] = len(chunk)
        b4["sample_enabled"].fill_(1)
        b4["language_indices"].fill_(-1)
        b4["language_indices"][0] = slot_specs[s_id]["lang"]
        b4["token_ids"].zero_()
        b4["token_ids"][: len(chunk)].copy_(torch.tensor(chunk, dtype=torch.int32))
        f_idx = seq4 & 1
        b4["frame_index"].fill_(f_idx)
        b4["submission_sequence"].fill_(seq4)
        seq4 += 1
        rt4.forwards["prefill_64"]()
        got_tokens[s_id].append(int(b4["request_pending_token"][s_id].item()))
        got_pcms[s_id].append(b4["audio_pcm_prefill"][0].clone())
        assert int(b4["completion_records"][f_idx, s_id, 7].item()) == SAMPLES_PER_STEP
        for other_s in range(4):
            if other_s != s_id:
                assert int(b4["completion_records"][f_idx, other_s, 7].item()) == 0

    def _snapshot_slot0() -> dict[str, torch.Tensor]:
        return {
            "talker_kv_k": rt4.talker_kv_k[:, 0].clone(),
            "talker_kv_v": rt4.talker_kv_v[:, 0].clone(),
            "mtp_kv_k": rt4.mtp_kv_k[:, 0].clone(),
            "mtp_kv_v": rt4.mtp_kv_v[:, 0].clone(),
            "mtp_plen": rt4.mtp_plen[0].clone(),
            "mtp_len": rt4.mtp_len[0].clone(),
            "c2w_kv_k": rt4.c2w_state.kv_k[:, 0].clone(),
            "c2w_kv_v": rt4.c2w_state.kv_v[:, 0].clone(),
            "c2w_conv": tuple(t[0].clone() for t in rt4.c2w_state.conv_states),
            "c2w_trans": tuple(t[0].clone() for t in rt4.c2w_state.transconv_states),
            "c2w_frame": rt4.c2w_state.frame_index[0].clone(),
            "staged_tokens": rt4.staged_tokens[0].clone(),
            "staged_len": rt4.staged_len[0].clone(),
            "body_tokens": rt4.body_tokens[0].clone(),
            "body_len": rt4.body_len[0].clone(),
            "pos_cursor": rt4.pos_cursor[0].clone(),
            "frame_step": rt4.frame_step[0].clone(),
            "last_feedback": rt4.last_feedback[0].clone(),
            "last_detail": rt4.last_detail[0].clone(),
            "seen_ring": rt4.seen_ring[0].clone(),
            "pending": rt4.req_state.pending_token[0].clone(),
            "consumed": rt4.req_state.consumed_tokens[0].clone(),
            "generated": rt4.req_state.generated_tokens[0].clone(),
            "histogram": rt4.req_state.histogram[0].clone(),
        }

    def _assert_slot0_unchanged(before: dict[str, torch.Tensor]) -> None:
        after = _snapshot_slot0()
        for key, prev_val in before.items():
            cur_val = after[key]
            if isinstance(prev_val, tuple):
                for p_sub, c_sub in zip(prev_val, cur_val, strict=True):
                    assert torch.equal(p_sub, c_sub), f"Slot 0 {key} mutated by inactive row!"
            else:
                assert torch.equal(prev_val, cur_val), f"Slot 0 {key} mutated by inactive row!"

    # 4. Dedicated Helios OutputReadback contract check:
    #    row=0 serves slot=2 (live_rows=1), while inactive rows 1..3 carry row_slot_ids=0 and
    #    slot 0's active generation. Verify audio_pcm[0] receives slot 2's PCM, completion word 7
    #    is set on slot 2 (and 0 on slot 0, 1, 3), and slot 0 experiences ZERO state mutation!
    slot0_before = _snapshot_slot0()
    b4["row_slot_ids"].copy_(torch.tensor([2, 0, 0, 0], dtype=torch.int32))
    b4["row_generations"].copy_(
        torch.tensor(
            [
                slot_specs[2]["admission"].generation,
                slot_specs[0]["admission"].generation,
                slot_specs[0]["admission"].generation,
                slot_specs[0]["admission"].generation,
            ],
            dtype=torch.int64,
        )
    )
    b4["live_rows"].fill_(1)
    b4["query_lengths"].fill_(1)
    b4["sample_enabled"].fill_(1)
    f_idx = seq4 & 1
    b4["frame_index"].fill_(f_idx)
    b4["submission_sequence"].fill_(seq4)
    seq4 += 1
    rt4.forwards["decode_1"]()

    _assert_slot0_unchanged(slot0_before)
    assert int(b4["completion_records"][f_idx, 2, 7].item()) == SAMPLES_PER_STEP
    assert int(b4["completion_records"][f_idx, 0, 7].item()) == 0
    assert int(b4["completion_records"][f_idx, 1, 7].item()) == 0
    assert int(b4["completion_records"][f_idx, 3, 7].item()) == 0
    assert torch.allclose(b4["audio_pcm"][0], ref_pcms[2][1], atol=1e-5)
    assert float(b4["audio_pcm"][1:].abs().max().item()) == 0.0
    got_tokens[2].append(int(b4["request_pending_token"][2].item()))
    got_pcms[2].append(b4["audio_pcm"][0].clone())

    # 5. Mid-stream admission of slot 3 (plus rejected duplicate admission on slot 0) while slots 0
    #    and 2 are active: slot 0 must remain bit-identical!
    slot0_before_init = _snapshot_slot0()
    rt4.admit_bufs.admission_slots.copy_(torch.tensor([3, 0, 0, 0], dtype=torch.int32))
    rt4.admit_bufs.stage(0, 3, slot_specs[3]["admission"], [1])
    rt4.admit_bufs.admission_count.fill_(1)
    b4["frame_index"].fill_(seq4 & 1)
    b4["submission_sequence"].fill_(seq4)
    seq4 += 1
    rt4.forwards["init"]()
    _assert_slot0_unchanged(slot0_before_init)
    assert int(rt4.req_state.status[3].item()) == 1

    # Duplicate-slot admission targeting slot 0 must fail validation without resetting slot 0!
    rt4.admit_bufs.stage(
        0, 0, RequestAdmission(generation=99, seed=1, temperature=0.7, top_p=0.9), [1]
    )
    rt4.admit_bufs.stage(
        1, 0, RequestAdmission(generation=100, seed=2, temperature=0.7, top_p=0.9), [1]
    )
    rt4.admit_bufs.admission_count.fill_(2)
    f_idx = seq4 & 1
    b4["frame_index"].fill_(f_idx)
    b4["submission_sequence"].fill_(seq4)
    seq4 += 1
    rt4.forwards["init"]()
    _assert_slot0_unchanged(slot0_before_init)
    assert int(b4["completion_records"][f_idx, 0, 5].item()) == 3
    assert int(b4["completion_records"][f_idx, 0, 6].item()) == 4

    # 2-chunk prefill of slot 3 while slots 0 and 2 remain active.
    for c_idx, chunk in enumerate(slot_specs[3]["chunks"]):
        is_last = c_idx == len(slot_specs[3]["chunks"]) - 1
        b4["row_slot_ids"].copy_(torch.tensor([3, 0, 0, 0], dtype=torch.int32))
        b4["row_generations"].fill_(slot_specs[3]["admission"].generation)
        b4["live_rows"].fill_(1)
        b4["query_lengths"].fill_(len(chunk))
        b4["sample_enabled"].fill_(1 if is_last else 0)
        b4["language_indices"].fill_(slot_specs[3]["lang"])
        b4["token_ids"].zero_()
        b4["token_ids"][: len(chunk)].copy_(torch.tensor(chunk, dtype=torch.int32))
        f_idx = seq4 & 1
        b4["frame_index"].fill_(f_idx)
        b4["submission_sequence"].fill_(seq4)
        seq4 += 1
        rt4.forwards["prefill_64"]()
        _assert_slot0_unchanged(slot0_before_init)
        if is_last:
            got_tokens[3].append(int(b4["request_pending_token"][3].item()))
            got_pcms[3].append(b4["audio_pcm_prefill"][0].clone())
            assert int(b4["completion_records"][f_idx, 3, 7].item()) == SAMPLES_PER_STEP
            assert int(b4["completion_records"][f_idx, 0, 7].item()) == 0

    # First decode step for slots 0 and 3 together (so all 3 slots reach decode step 1), with
    # row 0 -> slot 3, row 1 -> slot 0, and inactive rows 2, 3 -> slot 0!
    b4["row_slot_ids"].copy_(torch.tensor([3, 0, 0, 0], dtype=torch.int32))
    b4["row_generations"].copy_(
        torch.tensor(
            [
                slot_specs[3]["admission"].generation,
                slot_specs[0]["admission"].generation,
                slot_specs[0]["admission"].generation,
                0,
            ],
            dtype=torch.int64,
        )
    )
    b4["live_rows"].fill_(2)
    b4["query_lengths"].fill_(1)
    b4["sample_enabled"].fill_(1)
    f_idx = seq4 & 1
    b4["frame_index"].fill_(f_idx)
    b4["submission_sequence"].fill_(seq4)
    seq4 += 1
    rt4.forwards["decode_1"]()
    assert int(b4["completion_records"][f_idx, 3, 7].item()) == SAMPLES_PER_STEP
    assert int(b4["completion_records"][f_idx, 0, 7].item()) == SAMPLES_PER_STEP
    assert int(b4["completion_records"][f_idx, 1, 7].item()) == 0
    assert int(b4["completion_records"][f_idx, 2, 7].item()) == 0
    got_tokens[3].append(int(b4["request_pending_token"][3].item()))
    got_pcms[3].append(b4["audio_pcm"][0].clone())  # row 0 served slot 3!
    got_tokens[0].append(int(b4["request_pending_token"][0].item()))
    got_pcms[0].append(b4["audio_pcm"][1].clone())  # row 1 served slot 0!

    # Remaining decode steps 1..9 across all 3 active slots {0, 2, 3} simultaneously with permuted
    # row orderings and inactive row 3 carrying row_slot_ids=0; step 4 uses deferred sample -> resume
    # on a DIFFERENT row permutation!
    permutations = [
        [0, 2, 3],
        [2, 3, 0],
        [3, 0, 2],
        [2, 0, 3],
    ]
    for step_idx in range(1, num_decode_steps):
        order = permutations[step_idx % len(permutations)]
        b4["row_slot_ids"].copy_(torch.tensor([*order, 0], dtype=torch.int32))
        b4["row_generations"].copy_(
            torch.tensor(
                [*(slot_specs[s]["admission"].generation for s in order), slot_specs[0]["admission"].generation],
                dtype=torch.int64,
            )
        )
        b4["live_rows"].fill_(3)
        b4["query_lengths"].fill_(1)
        if step_idx == 4:
            b4["sample_enabled"].fill_(0)
            f_idx = seq4 & 1
            b4["frame_index"].fill_(f_idx)
            b4["submission_sequence"].fill_(seq4)
            seq4 += 1
            rt4.forwards["decode_1"]()
            for s in range(4):
                assert int(b4["completion_records"][f_idx, s, 7].item()) == 0

            # Resume in REVERSED row order to verify per-slot deferred state routing!
            res_order = list(reversed(order))
            b4["row_slot_ids"].copy_(torch.tensor([*res_order, 0], dtype=torch.int32))
            b4["row_generations"].copy_(
                torch.tensor(
                    [*(slot_specs[s]["admission"].generation for s in res_order), slot_specs[0]["admission"].generation],
                    dtype=torch.int64,
                )
            )
            b4["live_rows"].fill_(3)
            f_idx = seq4 & 1
            b4["frame_index"].fill_(f_idx)
            b4["submission_sequence"].fill_(seq4)
            seq4 += 1
            rt4.forwards["resume"]()
            emit_order = res_order
        else:
            b4["sample_enabled"].fill_(1)
            f_idx = seq4 & 1
            b4["frame_index"].fill_(f_idx)
            b4["submission_sequence"].fill_(seq4)
            seq4 += 1
            rt4.forwards["decode_1"]()
            emit_order = order

        assert int(b4["completion_records"][f_idx, 1, 7].item()) == 0
        assert float(b4["audio_pcm"][3].abs().max().item()) == 0.0
        for row_idx, s_id in enumerate(emit_order):
            assert int(b4["completion_records"][f_idx, s_id, 7].item()) == SAMPLES_PER_STEP
            got_tokens[s_id].append(int(b4["request_pending_token"][s_id].item()))
            got_pcms[s_id].append(b4["audio_pcm"][row_idx].clone())

    # 6. Assert exact parity across all 3 concurrent slots against independent single-slot runs!
    for s_id in (0, 2, 3):
        assert got_tokens[s_id] == ref_tokens[s_id], (
            f"Slot {s_id} codec_0 mismatch: {got_tokens[s_id]} != {ref_tokens[s_id]}"
        )
        assert len(got_pcms[s_id]) == len(ref_pcms[s_id]) == 1 + num_decode_steps
        for frame_i, (got_w, ref_w) in enumerate(zip(got_pcms[s_id], ref_pcms[s_id], strict=True)):
            max_diff = float((got_w - ref_w).abs().max().item())
            assert max_diff <= 1e-5, f"Slot {s_id} frame {frame_i} PCM max_diff={max_diff} > 1e-5"

        ref_st = ref_final_state[s_id]
        assert torch.equal(rt4.mtp_plen[s_id], ref_st["mtp_plen"])
        assert torch.equal(rt4.mtp_len[s_id], ref_st["mtp_len"])
        assert torch.equal(rt4.c2w_state.frame_index[s_id], ref_st["c2w_frame"])
        assert torch.equal(rt4.seen_ring[s_id], ref_st["seen_ring"])
        assert torch.equal(rt4.req_state.histogram[s_id], ref_st["histogram"])
        assert torch.equal(rt4.pos_cursor[s_id], ref_st["pos_cursor"])
        assert torch.equal(rt4.frame_step[s_id], ref_st["frame_step"])
        assert torch.allclose(rt4.talker_kv_k[:, s_id], ref_st["talker_kv_k"], atol=1e-5)
        assert torch.allclose(rt4.talker_kv_v[:, s_id], ref_st["talker_kv_v"], atol=1e-5)
        assert torch.allclose(rt4.mtp_kv_k[:, s_id], ref_st["mtp_kv_k"], atol=1e-5)
        assert torch.allclose(rt4.mtp_kv_v[:, s_id], ref_st["mtp_kv_v"], atol=1e-5)
        assert torch.allclose(rt4.c2w_state.kv_k[:, s_id], ref_st["c2w_kv_k"], atol=1e-5)
        assert torch.allclose(rt4.c2w_state.kv_v[:, s_id], ref_st["c2w_kv_v"], atol=1e-5)
        assert torch.allclose(rt4.c2w_state.conv_states[0][s_id], ref_st["c2w_conv0"], atol=1e-5)
        assert torch.allclose(rt4.c2w_state.transconv_states[0][s_id], ref_st["c2w_trans0"], atol=1e-5)

    # Unused slot 1 must remain completely untouched (all zeros / idle).
    assert int(rt4.req_state.status[1].item()) == 0
    assert float(rt4.talker_kv_k[:, 1].abs().max().item()) == 0.0
    assert float(rt4.mtp_kv_k[:, 1].abs().max().item()) == 0.0
    assert int(rt4.c2w_state.frame_index[1].item()) == 0


def _assert_under_4gib_and_cleanup() -> None:
    import torch

    peak = torch.cuda.max_memory_allocated(0)
    assert peak < _MAX_TEST_VRAM_BYTES, (
        f"Peak CUDA memory {peak / (1 << 30):.3f} GiB exceeded strict 4.000 GiB limit"
    )
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)


# =============================================================================
# 3. < 4 GiB GPU CoreStorage, Export, Graph Replay & Inactive-Row Tests
# =============================================================================


@requires_cuda
@pytest.mark.parametrize(
    ("quantization", "max_compute_sms"),
    [("bf16", None), ("mxfp8", None), ("mxfp8", 62)],
)
def test_miniature_thinker_core_storage_graphs_inactive_rows_and_export(
    tmp_path: Path,
    quantization: str,
    max_compute_sms: int | None,
) -> None:
    tag = f"{quantization}_sm{max_compute_sms or 'auto'}"
    mini_dir = write_miniature_thinker_checkpoint(tmp_path / f"mini_thinker_{tag}")
    script = """
import json
import sys
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import numpy as np
import torch

from hyperflare_recipes.recipes.llada3_live.bootstrap import PreparationConfig, prepare
from hyperflare_recipes.recipes.llada3_live.recipe import LLaDA3LiveParameters
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
from ignition.preparation.rebuild_manifest import rebuild_weights_metadata

mini_dir = Path(sys.argv[1])
work_dir = Path(sys.argv[2])
quantization = sys.argv[3]
max_compute_sms = None if sys.argv[4] == "none" else int(sys.argv[4])

torch.cuda.set_device(0)
torch.cuda.reset_peak_memory_stats(0)

params = LLaDA3LiveParameters(
    quantization=quantization,
    max_audio_chunks=1,
    max_compute_sms=max_compute_sms,
    max_concurrency=2,
    prefill_chunk=512,
    autotune_effort="off",
    compile_workers=2,
    compiled_forwards=False,
)
prep_cfg = PreparationConfig(
    parameters=params,
    device=0,
    context=1024,
    minimum_pages=16,
    snapshot_budget_bytes=16 << 20,
    headroom_bytes=128 << 20,
    retain_graphs=True,
    kernel_cache=work_dir / "kcache",
)

pub = Publisher(
    Ed25519PrivateKey.from_private_bytes(bytes([17]) * 32),
    "local-development",
    "local-development",
    development=True,
)
cache_dir = work_dir / "export_cache"
core_dir = work_dir / "exported_core"
staging_dir = work_dir / "staging"
staging_dir.mkdir(parents=True, exist_ok=True)

recorder = ModuleImages()
with export_options(cache_dir), recorder:
    storage = CoreStorage(world=1)
    with storage:
        prepared = prepare(mini_dir, prep_cfg, core_storage=storage)

    with prepared:
        assert prepared.rebuild_weights is not None
        wmeta = rebuild_weights_metadata(prepared.rebuild_weights)
        assert wmeta["unavailable"] == [], wmeta["unavailable"]
        assert len(wmeta["tensors"]) > 0
        assert "audio_encode" in prepared.graphs

        b = prepared.buffers
        b["request_state_rows"].zero_()
        b["request_state_rows"][0, 0] = 1
        b["request_state_rows"][1, 0] = 2
        b["state_source_slots"].fill_(-1)
        b["state_destination_slots"].fill_(-1)
        b["state_destination_slots"][0] = 1
        b["state_request_slots"].fill_(-1)
        b["state_request_slots"][0] = 0
        b["state_operation"].zero_()
        b["state_operation"][0] = 1
        b["state_expected_consumed"].fill_(-1)
        b["state_expected_consumed"][0] = 0
        b["state_num_ops"].fill_(1)

        b["admission_count"].fill_(1)
        b["admission_slots"].fill_(-1)
        b["admission_slots"][0] = 0
        b["admission_generations"].zero_()
        b["admission_generations"][0] = 1
        b["admission_seed_bits"].zero_()
        b["admission_parameters"].zero_()
        b["admission_parameters"][0, 0] = 0.3
        b["admission_parameters"][0, 1] = 0.9
        b["admission_parameters"][0, 3] = 1.05
        b["admission_top_k"].fill_(10)
        b["admission_max_new_tokens"].fill_(16)
        b["admission_eos_token_ids"].fill_(-1)
        cfg_obj = json.loads((mini_dir / "config.json").read_text())
        eos_raw = cfg_obj["thinker_config"]["text_config"]["eos_token_id"]
        eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
        audio_pad = cfg_obj["thinker_config"]["audio_token_id"]
        vocab_lim = int(cfg_obj["thinker_config"]["text_config"]["vocab_size"])
        b["admission_eos_token_ids"][0, 0] = eos_id
        b["admission_eos_count"].zero_()
        b["admission_eos_count"][0] = 1
        b["admission_histogram"].zero_()
        b["admission_grammar_mask"].fill_(-1)
        b["admission_grammar_enabled"].zero_()
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(1)

        init_graph = next(g for name, g in prepared.graphs.items() if name.startswith("init"))
        init_graph.replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][0, 0, 5].item()) == 1, b["completion_records"][0, 0].tolist()
        assert int(b["completion_records"][0, 0, 6].item()) == 0, b["completion_records"][0, 0].tolist()

        inactive_row_before = b["state_pool"][2].cpu().clone()

        t_axis = np.arange(6_400, dtype=np.float32) / 16_000.0
        sine = torch.from_numpy(0.25 * np.sin(2.0 * np.pi * 440.0 * t_axis))
        b["audio_slot"].fill_(0)
        b["audio_generation"].fill_(1)
        b["audio_feature_slot"].fill_(0)
        b["audio_length"].fill_(6_400)
        b["audio_tensor"].zero_()
        b["audio_tensor"].view(-1)[:6_400].copy_(sine)
        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(2)
        prepared.graphs["audio_encode"].replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][1, 0, 5].item()) == 1, b["completion_records"][1, 0].tolist()
        assert int(b["completion_records"][1, 0, 6].item()) == 0, b["completion_records"][1, 0].tolist()

        prompt = [10, 11, 198, 12, *([audio_pad] * 5), 13, eos_id, 198, 10, 14, 198]
        b["row_slot_ids"].fill_(-1)
        b["row_slot_ids"][0] = 0
        b["row_generations"].zero_()
        b["row_generations"][0] = 1
        b["live_rows"].fill_(1)
        b["query_lengths"].zero_()
        b["query_lengths"][0] = len(prompt)
        b["sample_enabled"].zero_()
        b["sample_enabled"][0] = 1
        b["token_ids"].zero_()
        b["token_ids"][: len(prompt)].copy_(torch.tensor(prompt, dtype=torch.int64))
        b["page_tables"].zero_()
        b["page_tables"][0, 0] = 1
        b["audio_feature_slots"].fill_(-1)
        b["audio_feature_slots"][0] = 0
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(3)

        sigs = prepared.signatures
        prefill_name = min(
            (name for name in prepared.graphs if name.startswith("prefill")),
            key=lambda n: sigs[n].token_capacity,
        )
        prepared.graphs[prefill_name].replay()
        torch.cuda.synchronize()

        sampled_0 = int(b["request_pending_token"][0].item())
        assert 0 <= sampled_0 < vocab_lim, (sampled_0, b["completion_records"][0, 0].tolist())

        b["query_lengths"].zero_()
        b["query_lengths"][0] = 1
        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(4)
        decode_name = max(
            (name for name in prepared.graphs if name.startswith("decode")),
            key=lambda n: sigs[n].batch_capacity,
        )
        assert "token_ids" not in sigs[decode_name].inputs
        assert "query_lengths" not in sigs[decode_name].inputs
        prepared.graphs[decode_name].replay()
        torch.cuda.synchronize()

        sampled_1 = int(b["request_pending_token"][0].item())
        assert 0 <= sampled_1 < vocab_lim
        assert torch.equal(b["state_pool"][2].cpu(), inactive_row_before)

        # Regression test for 64-token page_tokens on snapshot/restore at consumed_tokens=96 (partial page 2).
        b["request_state_rows"][0, 0] = 1
        b["state_source_slots"].fill_(-1)
        b["state_destination_slots"].fill_(-1)
        b["state_destination_slots"][0] = 1
        b["state_request_slots"].fill_(-1)
        b["state_request_slots"][0] = 0
        b["state_operation"].zero_()
        b["state_operation"][0] = 1
        b["state_expected_consumed"].fill_(-1)
        b["state_expected_consumed"][0] = 0
        b["state_num_ops"].fill_(1)
        b["admission_count"].fill_(1)
        b["admission_slots"][0] = 0
        b["admission_generations"][0] = 2
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(5)
        init_graph.replay()
        torch.cuda.synchronize()

        prompt_96 = [20 + (i % 50) for i in range(96)]
        b["row_slot_ids"][0] = 0
        b["row_generations"][0] = 2
        b["live_rows"].fill_(1)
        b["query_lengths"][0] = 96
        b["sample_enabled"][0] = 0
        b["token_ids"].zero_()
        b["token_ids"][:96].copy_(torch.tensor(prompt_96, dtype=torch.int64))
        b["page_tables"].zero_()
        b["page_tables"][0, 0] = 1
        b["page_tables"][0, 1] = 2
        b["audio_feature_slots"].fill_(-1)
        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(6)
        prepared.graphs[prefill_name].replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][1, 0, 5].item()) == 1, b["completion_records"][1, 0].tolist()

        partial_page_expected = b["cache.layer3.latent"][2, :32].cpu().clone()
        assert partial_page_expected.abs().sum().item() > 0

        snap_graph = next(g for name, g in prepared.graphs.items() if name.startswith("snapshot"))
        b["state_source_slots"][0] = 1
        b["state_destination_slots"][0] = 3
        b["state_request_slots"][0] = 0
        b["state_operation"][0] = 0
        b["state_expected_consumed"][0] = 96
        b["state_num_ops"].fill_(1)
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(7)
        snap_graph.replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][0, 0, 6].item()) == 0, b["completion_records"][0, 0].tolist()

        b["cache.layer3.latent"][2].zero_()
        assert b["cache.layer3.latent"][2, :32].float().abs().sum().item() == 0.0

        restore_graph = next(g for name, g in prepared.graphs.items() if name.startswith("restore"))
        b["state_source_slots"][0] = 3
        b["state_destination_slots"][0] = 1
        b["state_request_slots"][0] = 0
        b["state_operation"][0] = 0
        b["state_expected_consumed"][0] = 96
        b["state_num_ops"].fill_(1)
        b["admission_count"].fill_(1)
        b["admission_slots"][0] = 0
        b["admission_generations"][0] = 3
        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(8)
        restore_graph.replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][1, 0, 5].item()) == 1, b["completion_records"][1, 0].tolist()
        assert int(b["completion_records"][1, 0, 6].item()) == 0, b["completion_records"][1, 0].tolist()
        assert torch.equal(b["cache.layer3.latent"][2, :32].cpu(), partial_page_expected)

        from ignition.preparation.runtime_core import _graphs

        encoded_graphs = _graphs(prepared.graphs, recorder=recorder)
        graph_min_sms = {
            str(entry["name"]): int(entry.get("min_compute_sms", 0))
            for entry in encoded_graphs
        }
        assert len(graph_min_sms) == len(prepared.graphs) > 0
        max_recorded_sms = max(graph_min_sms.values())
        device_sms = torch.cuda.get_device_properties(0).multi_processor_count
        if quantization == "bf16":
            assert max_recorded_sms <= device_sms
        elif max_compute_sms is not None:
            assert 0 < graph_min_sms[prefill_name] <= max_compute_sms, (
                f"Expected prefill min_compute_sms in 1..{max_compute_sms}, "
                f"got {graph_min_sms[prefill_name]} ({graph_min_sms})"
            )
            assert 0 < max_recorded_sms <= max_compute_sms, (
                f"Expected max min_compute_sms in 1..{max_compute_sms}, "
                f"got {max_recorded_sms} ({graph_min_sms})"
            )
        else:
            assert max_recorded_sms > 0, f"Expected positive MXFP8 min_compute_sms, got {graph_min_sms}"
            if device_sms > 70:
                assert max_recorded_sms > 62, (
                    f"Expected uncapped MXFP8 miniature MoE core on {device_sms}-SM GPU to exceed 62 SMs, "
                    f"got {max_recorded_sms} ({graph_min_sms})"
                )

        export_core(
            prepared,
            recorder,
            storage,
            core_dir,
            options={
                "model_id": "mini-llada3-live-thinker",
                "served_names": ["LLaDA3.0-Live"],
                "reserve_bytes": 0,
                "queue_capacity": 8,
                "frontend_workers": 1,
                "max_body_bytes": 16 << 20,
                "context_hint": "miniature Thinker test core",
                "capacity_hint": "--max-concurrency sets the request limit",
            },
            publisher=pub,
            staging=staging_dir,
        )
        assert (core_dir / "model.safetensors").is_file()

        if quantization == "mxfp8":
            import pytest
            from hyperflare_recipes.recipes.llada3_live.weights import LLaDA3LiveWeights

            assert prepared.memory_report["max_compute_sms"] == max_compute_sms

            bad_dir = work_dir / "bad_unaligned"
            bad_dir.mkdir(parents=True, exist_ok=True)
            (bad_dir / "model.safetensors").symlink_to(mini_dir / "model.safetensors")
            bad_raw = json.loads((mini_dir / "config.json").read_text(encoding="utf-8"))
            bad_raw["thinker_config"]["text_config"]["moe_intermediate_size"] = 192
            (bad_dir / "config.json").write_text(json.dumps(bad_raw), encoding="utf-8")
            with pytest.raises(ValueError, match="128-aligned"):
                LLaDA3LiveWeights.load(bad_dir, torch.device("cuda:0"), quantization="mxfp8")

peak = torch.cuda.max_memory_allocated(0)
assert peak < 4 * (1 << 30), f"Peak VRAM {peak / (1 << 30):.3f} GiB >= 4 GiB"
"""
    _run_isolated_cuda_subprocess(
        script,
        str(mini_dir),
        str(tmp_path / f"work_thinker_{tag}"),
        quantization,
        "none" if max_compute_sms is None else str(max_compute_sms),
    )


@requires_cuda
@pytest.mark.parametrize(
    ("quantization", "native_dense_activations", "max_concurrency"),
    [
        ("bf16", False, 1),
        ("bf16", False, 4),
        ("mxfp8", False, 4),
        ("mxfp8", True, 4),
    ],
)
def test_miniature_talker_core_storage_graphs_instructions_inactive_rows_and_export(
    tmp_path: Path,
    quantization: str,
    native_dense_activations: bool,
    max_concurrency: int,
) -> None:
    tag = f"{quantization}_{'a8' if native_dense_activations else 'default'}_c{max_concurrency}"
    mini_dir = write_miniature_talker_checkpoint(tmp_path / f"mini_talker_{tag}")
    script = """
import json
import sys
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import torch

from hyperflare_recipes.parameters import NativeDenseActivationsParameters
from hyperflare_recipes.recipes.llada3_live_talker.bootstrap import PreparationConfig, prepare
from hyperflare_recipes.recipes.llada3_live_talker.config import LANGUAGES, SAMPLES_PER_STEP
from hyperflare_recipes.recipes.llada3_live_talker.recipe import LLaDA3LiveTalkerParameters
from ignition.components.sampling import DeviceRequestState
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
from ignition.preparation.rebuild_manifest import rebuild_weights_metadata

mini_dir = Path(sys.argv[1])
work_dir = Path(sys.argv[2])
quantization = sys.argv[3]
native_a8 = sys.argv[4] == "1"
max_conc = int(sys.argv[5])

torch.cuda.set_device(0)
torch.cuda.reset_peak_memory_stats(0)

params = LLaDA3LiveTalkerParameters(
    quantization=quantization,
    native_dense_activations=NativeDenseActivationsParameters(enabled=native_a8),
    max_concurrency=max_conc,
    prefill_chunk=64,
    autotune_effort="off",
    compile_workers=2,
)
prep_cfg = PreparationConfig(
    parameters=params,
    device=0,
    context=256,
    retain_graphs=True,
    kernel_cache=work_dir / "kcache",
)
assert prep_cfg.native_dense_activations is native_a8
assert prep_cfg.max_active == max_conc

pub = Publisher(
    Ed25519PrivateKey.from_private_bytes(bytes([29]) * 32),
    "local-development",
    "local-development",
    development=True,
)
cache_dir = work_dir / "export_cache"
core_dir = work_dir / "exported_core"
staging_dir = work_dir / "staging"
staging_dir.mkdir(parents=True, exist_ok=True)

recorder = ModuleImages()
with export_options(cache_dir), recorder:
    storage = CoreStorage(world=1)
    with storage:
        prepared = prepare(mini_dir, prep_cfg, core_storage=storage)

    with prepared:
        assert prepared.rebuild_weights is not None
        wmeta = rebuild_weights_metadata(prepared.rebuild_weights)
        assert wmeta["unavailable"] == [], wmeta["unavailable"]
        assert len(wmeta["tensors"]) > 0
        contract = prepared.server_config["model_contract"]
        assert contract.get("core_parameters", []) == []
        speech_contract = contract["frontend"]["speech"]
        assert speech_contract["supports_instructions"] is True
        assert tuple(speech_contract["languages"]) == LANGUAGES
        assert prepared.memory_report["kv_bytes"] > 0
        assert prepared.memory_report["state_bytes"] == (max_conc + 1) * 512

        graphs_by_name = {g["graph"]: g for g in contract["graphs"]}
        prefill_pcm_key = "audio_pcm" if max_conc == 1 else "audio_pcm_prefill"
        assert graphs_by_name["prefill_64"]["outputs"][0]["buffer"] == prefill_pcm_key
        assert graphs_by_name["decode_1"]["outputs"][0]["buffer"] == "audio_pcm"
        assert graphs_by_name["resume"]["outputs"][0]["buffer"] == "audio_pcm"

        # Verify _reset_all_state() leaves all slots idle and error-free after capture_forwards,
        # and PreparedModel.resources retains forwards, stream, graph_pool, and resume_* tensors.
        req_state = next(r for r in prepared.resources if isinstance(r, DeviceRequestState))
        assert int(req_state.status[:max_conc].abs().sum().item()) == 0
        assert int(req_state.error_code[:max_conc].abs().sum().item()) == 0
        assert int(req_state.generation[:max_conc].abs().sum().item()) == 0
        assert torch.all(req_state.pending_token[:max_conc] == -1)
        assert any(isinstance(r, dict) and "resume" in r for r in prepared.resources)
        assert any(isinstance(r, torch.cuda.Stream) for r in prepared.resources)
        vocab = int(contract["vocabulary"])
        f32_logit_bufs = [
            r for r in prepared.resources
            if isinstance(r, torch.Tensor) and r.dtype == torch.float32 and r.ndim == 2 and r.shape[1] == vocab
        ]
        bf16_hidden_bufs = [
            r for r in prepared.resources
            if isinstance(r, torch.Tensor) and r.dtype == torch.bfloat16 and tuple(r.shape) == (max_conc, 1, 256)
        ]
        kv_5d_bufs = [
            r for r in prepared.resources
            if isinstance(r, torch.Tensor) and r.dtype == torch.bfloat16 and r.ndim == 5
        ]
        assert len(f32_logit_bufs) >= 3
        assert len(bf16_hidden_bufs) >= 4  # last_feedback, last_detail, resume_h_step, resume_detail
        assert len(kv_5d_bufs) == 4  # talker_kv_k, talker_kv_v, mtp_kv_k, mtp_kv_v
        talker_kv_k, _, mtp_kv_k, _ = kv_5d_bufs
        assert talker_kv_k.shape[1] == max_conc and talker_kv_k.shape[2] == 2  # num_kv_heads == 2 (GQA 4:2)

        b = prepared.buffers
        assert tuple(b["audio_pcm"].shape) == (max_conc, 1, SAMPLES_PER_STEP)
        b["row_slot_ids"].zero_()
        b["row_generations"].zero_()
        b["row_generations"][0] = 1
        b["live_rows"].fill_(1)
        b["admission_count"].fill_(1)
        b["admission_slots"].fill_(-1)
        b["admission_slots"][0] = 0
        b["admission_generations"].zero_()
        b["admission_generations"][0] = 1
        b["admission_seed_bits"].fill_(43)
        b["admission_parameters"].zero_()
        b["admission_parameters"][0, 0] = 0.7
        b["admission_parameters"][0, 1] = 0.9
        b["admission_parameters"][0, 3] = 1.05
        b["admission_top_k"].fill_(30)
        b["admission_max_new_tokens"].fill_(32)
        b["admission_eos_token_ids"].fill_(-1)
        b["admission_eos_count"].fill_(0)
        b["admission_histogram"].zero_()
        b["admission_grammar_mask"].fill_(-1)
        b["admission_grammar_enabled"].zero_()
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(1)
        prepared.graphs["init"].replay()
        torch.cuda.synchronize()
        assert int(req_state.status[0].item()) == 1

        conditioned_ids = [10, 198, 11, 12, 13, 14, 15]
        b["query_lengths"].zero_()
        b["query_lengths"][0] = len(conditioned_ids)
        b["sample_enabled"].zero_()
        b["sample_enabled"][0] = 1
        b["language_indices"].fill_(-1)
        b["token_ids"].zero_()
        b["token_ids"][: len(conditioned_ids)].copy_(torch.tensor(conditioned_ids, dtype=torch.int32))
        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(2)
        prepared.graphs["prefill_64"].replay()
        torch.cuda.synchronize()

        pcm_0 = b[prefill_pcm_key].cpu()
        assert pcm_0.shape == (1, 1, SAMPLES_PER_STEP)
        assert torch.isfinite(pcm_0).all()
        assert int(b["completion_records"][1, 0, 7].item()) == SAMPLES_PER_STEP

        b["query_lengths"][0] = 1
        for step in range(2):
            f_idx = step & 1
            b["frame_index"].fill_(f_idx)
            b["submission_sequence"].fill_(step + 3)
            prepared.graphs["decode_1"].replay()
            torch.cuda.synchronize()
            assert int(b["completion_records"][f_idx, 0, 5].item()) == 1
            assert int(b["completion_records"][f_idx, 0, 7].item()) == SAMPLES_PER_STEP
            assert torch.isfinite(b["audio_pcm"][0].cpu()).all()
            if max_conc > 1:
                assert float(b["audio_pcm"][1:].abs().max().cpu().item()) == 0.0

        # Rejected admissions (stale generation=1 and invalid temperature=0.0) must leave active
        # Talker KV, MTP KV, consumed_tokens, pending_token, and RUNNING status untouched.
        kv_before = talker_kv_k.cpu().clone()
        mtp_before = mtp_kv_k.cpu().clone()
        pending_before = b["request_pending_token"].cpu().clone()
        consumed_before = int(req_state.consumed_tokens[0].item())

        b["admission_generations"].zero_()
        b["admission_generations"][0] = 1  # Rejected: epoch must increase on slot reuse
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(20)
        prepared.graphs["init"].replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][0, 0, 5].item()) == 3
        assert int(req_state.status[0].item()) == 1
        assert int(req_state.generation[0].item()) == 1
        assert int(req_state.consumed_tokens[0].item()) == consumed_before
        assert torch.equal(talker_kv_k.cpu(), kv_before)
        assert torch.equal(mtp_kv_k.cpu(), mtp_before)
        assert torch.equal(b["request_pending_token"].cpu(), pending_before)

        b["admission_generations"].zero_()
        b["admission_generations"][0] = 2
        b["admission_parameters"][0, 0] = 0.0  # Rejected: non-positive temperature
        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(21)
        prepared.graphs["init"].replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][1, 0, 5].item()) == 3
        assert int(req_state.status[0].item()) == 1
        assert int(req_state.generation[0].item()) == 1
        assert torch.equal(talker_kv_k.cpu(), kv_before)
        assert torch.equal(mtp_kv_k.cpu(), mtp_before)
        b["admission_parameters"][0, 0] = 0.7

        # Fail-closed snapshot and restore (snapshots=0) emit ERROR=3, INVALID_ADMISSION=5
        # without mutating resident req_state.status / generation or Talker state.
        b["row_generations"].zero_()
        b["row_generations"][0] = 1
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(22)
        prepared.graphs["snapshot"].replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][0, 0, 5].item()) == 3
        assert int(b["completion_records"][0, 0, 6].item()) == 5
        assert int(req_state.status[0].item()) == 1
        assert int(req_state.error_code[0].item()) == 0

        b["admission_count"].fill_(1)
        b["admission_slots"].fill_(-1)
        b["admission_slots"][0] = 0
        b["admission_generations"].zero_()
        b["admission_generations"][0] = 77
        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(23)
        prepared.graphs["restore"].replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][1, 0, 5].item()) == 3
        assert int(b["completion_records"][1, 0, 6].item()) == 5
        assert int(req_state.status[0].item()) == 1
        assert int(req_state.generation[0].item()) == 1

        # Valid deferred-sample decode_1(sample_enabled=0) -> resume samples once and emits PCM,
        # ignoring stale host sample_enabled=0 without desynchronizing subsequent decode_1 steps.
        b["sample_enabled"].fill_(0)
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(24)
        prepared.graphs["decode_1"].replay()
        torch.cuda.synchronize()
        assert int(b["request_pending_token"][0].item()) == -1
        assert int(b["completion_records"][0, 0, 7].item()) == 0

        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(25)
        prepared.graphs["resume"].replay()
        torch.cuda.synchronize()
        assert int(b["request_pending_token"][0].item()) >= 0
        assert int(b["completion_records"][1, 0, 5].item()) == 1
        assert int(b["completion_records"][1, 0, 7].item()) == SAMPLES_PER_STEP
        assert torch.isfinite(b["audio_pcm"].cpu()).all()

        b["sample_enabled"].zero_()
        b["sample_enabled"][0] = 1
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(26)
        prepared.graphs["decode_1"].replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][0, 0, 5].item()) == 1
        assert int(b["completion_records"][0, 0, 7].item()) == SAMPLES_PER_STEP

        # Inactive row (live_rows=0) and stale-generation row must not mutate request_pending_token or emit PCM.
        saved_pending = b["request_pending_token"].cpu().clone()
        b["live_rows"].fill_(0)
        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(27)
        prepared.graphs["decode_1"].replay()
        torch.cuda.synchronize()
        assert torch.equal(b["request_pending_token"].cpu(), saved_pending)
        assert int(b["completion_records"][1, 0, 7].item()) == 0

        b["live_rows"].fill_(1)
        b["row_generations"].zero_()
        b["row_generations"][0] = 999
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(28)
        prepared.graphs["decode_1"].replay()
        torch.cuda.synchronize()
        assert torch.equal(b["request_pending_token"].cpu(), saved_pending)
        assert int(b["completion_records"][0, 0, 7].item()) == 0

        # Invalid resume when pending_token >= 0 (already-emitted frame) must reject with error 33
        # without sampling or double-committing MTP/Code2Wav state.
        b["row_generations"].zero_()
        b["row_generations"][0] = 1
        mtp_after_decode = mtp_kv_k.cpu().clone()
        gen_count_before = int(req_state.generated_tokens[0].item())
        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(29)
        prepared.graphs["resume"].replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][1, 0, 5].item()) == 3
        assert int(b["completion_records"][1, 0, 6].item()) == 33
        assert int(b["completion_records"][1, 0, 7].item()) == 0
        assert torch.equal(b["request_pending_token"].cpu(), saved_pending)
        assert int(req_state.generated_tokens[0].item()) == gen_count_before
        assert torch.equal(mtp_kv_k.cpu(), mtp_after_decode)

        # Invalid resume after non-terminal prefill_64(sample_enabled=0) must also reject with error 33
        # instead of sampling uniformly over zero logits.
        b["admission_generations"].zero_()
        b["admission_generations"][0] = 2
        b["row_generations"].zero_()
        b["row_generations"][0] = 2
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(30)
        prepared.graphs["init"].replay()
        torch.cuda.synchronize()
        assert int(req_state.status[0].item()) == 1

        b["query_lengths"].zero_()
        b["query_lengths"][0] = len(conditioned_ids)
        b["sample_enabled"].zero_()
        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(31)
        prepared.graphs["prefill_64"].replay()
        torch.cuda.synchronize()
        assert int(b["request_pending_token"][0].item()) == -1

        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(32)
        prepared.graphs["resume"].replay()
        torch.cuda.synchronize()
        assert int(b["completion_records"][0, 0, 5].item()) == 3
        assert int(b["completion_records"][0, 0, 6].item()) == 33
        assert int(b["completion_records"][0, 0, 7].item()) == 0
        assert int(b["request_pending_token"][0].item()) == -1

        if max_conc >= 4:
            # Exercise concurrent multi-slot admission, prefill_64 -> audio_pcm_prefill, permuted
            # decode_1 -> batch-row audio_pcm + physical-slot completion word 7, and per-slot deferred resume.
            b["admission_count"].fill_(2)
            b["admission_slots"].fill_(-1)
            b["admission_slots"][0] = 0
            b["admission_slots"][1] = 2
            b["admission_generations"].zero_()
            b["admission_generations"][0] = 10
            b["admission_generations"][1] = 20
            b["admission_parameters"].zero_()
            for adm_r in range(2):
                b["admission_parameters"][adm_r, 0] = 0.7
                b["admission_parameters"][adm_r, 1] = 0.9
                b["admission_parameters"][adm_r, 3] = 1.05
            b["frame_index"].fill_(1)
            b["submission_sequence"].fill_(40)
            prepared.graphs["init"].replay()
            torch.cuda.synchronize()
            assert int(req_state.status[0].item()) == 1
            assert int(req_state.status[2].item()) == 1

            for p_idx, (s_id, s_gen, toks_p) in enumerate(((0, 10, [10, 198, 11, 12, 13]), (2, 20, [10, 198, 21, 22, 23, 24]))):
                b["live_rows"].fill_(1)
                b["row_slot_ids"].zero_()
                b["row_slot_ids"][0] = s_id
                b["row_generations"].zero_()
                b["row_generations"][0] = s_gen
                b["query_lengths"].zero_()
                b["query_lengths"][0] = len(toks_p)
                b["sample_enabled"].zero_()
                b["sample_enabled"][0] = 1
                b["token_ids"].zero_()
                b["token_ids"][: len(toks_p)].copy_(torch.tensor(toks_p, dtype=torch.int32))
                f_p = p_idx & 1
                b["frame_index"].fill_(f_p)
                b["submission_sequence"].fill_(41 + p_idx)
                prepared.graphs["prefill_64"].replay()
                torch.cuda.synchronize()
                assert torch.isfinite(b["audio_pcm_prefill"].cpu()).all()
                assert int(b["completion_records"][f_p, s_id, 7].item()) == SAMPLES_PER_STEP

            # Permuted decode_1: row 0 -> slot 2 (gen 20), row 1 -> slot 0 (gen 10), inactive rows 2..3 carry slot 0 / gen 10.
            b["live_rows"].fill_(2)
            b["row_slot_ids"].copy_(torch.tensor([2, 0, 0, 0], dtype=torch.int32))
            b["row_generations"].copy_(torch.tensor([20, 10, 10, 10], dtype=torch.int64))
            b["query_lengths"].fill_(1)
            b["sample_enabled"].copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32))
            b["frame_index"].fill_(0)
            b["submission_sequence"].fill_(43)
            prepared.graphs["decode_1"].replay()
            torch.cuda.synchronize()
            assert int(b["completion_records"][0, 2, 7].item()) == SAMPLES_PER_STEP
            assert int(b["completion_records"][0, 0, 7].item()) == SAMPLES_PER_STEP
            assert int(b["completion_records"][0, 1, 7].item()) == 0
            assert int(b["completion_records"][0, 3, 7].item()) == 0
            assert torch.isfinite(b["audio_pcm"][:2].cpu()).all()
            assert float(b["audio_pcm"][2:].abs().max().cpu().item()) == 0.0

            # Mixed deferred decode_1 (slot 2 deferred, slot 0 immediate) -> resume on slot 2.
            b["sample_enabled"].copy_(torch.tensor([0, 1, 0, 0], dtype=torch.int32))
            b["frame_index"].fill_(1)
            b["submission_sequence"].fill_(44)
            prepared.graphs["decode_1"].replay()
            torch.cuda.synchronize()
            assert int(b["completion_records"][1, 2, 7].item()) == 0
            assert int(b["completion_records"][1, 0, 7].item()) == SAMPLES_PER_STEP

            slot0_kv_snap = talker_kv_k[:, 0].cpu().clone()
            b["live_rows"].fill_(1)
            b["row_slot_ids"].copy_(torch.tensor([2, 0, 0, 0], dtype=torch.int32))
            b["row_generations"].copy_(torch.tensor([20, 10, 0, 0], dtype=torch.int64))
            b["frame_index"].fill_(0)
            b["submission_sequence"].fill_(45)
            prepared.graphs["resume"].replay()
            torch.cuda.synchronize()
            assert int(b["completion_records"][0, 2, 7].item()) == SAMPLES_PER_STEP
            assert int(b["completion_records"][0, 0, 7].item()) == 0
            assert torch.isfinite(b["audio_pcm"][0].cpu()).all()
            assert torch.equal(talker_kv_k[:, 0].cpu(), slot0_kv_snap)

        export_core(
            prepared,
            recorder,
            storage,
            core_dir,
            options={
                "model_id": "mini-llada3-live-talker",
                "served_names": ["LLaDA3.0-Live-Talker"],
                "reserve_bytes": 0,
                "queue_capacity": 8,
                "frontend_workers": 1,
                "max_body_bytes": 16 << 20,
                "context_hint": "miniature Talker test core",
                "capacity_hint": "--max-concurrency sets the request limit",
            },
            publisher=pub,
            staging=staging_dir,
        )
        assert (core_dir / "model.safetensors").is_file()

peak = torch.cuda.max_memory_allocated(0)
assert peak < 4 * (1 << 30), f"Peak VRAM {peak / (1 << 30):.3f} GiB >= 4 GiB"
"""
    _run_isolated_cuda_subprocess(
        script,
        str(mini_dir),
        str(tmp_path / f"work_talker_{tag}"),
        quantization,
        "1" if native_dense_activations else "0",
        str(max_concurrency),
    )


# =============================================================================
# 4. Real Cached Snapshot Numerical Parity Checks (One Component at a Time, < 3 GiB)
# =============================================================================


@requires_cuda
@requires_snapshot
def test_real_thinker_audio_encoder_and_projector_parity_under_4gib() -> None:
    from safetensors import safe_open
    import torch
    from transformers import WhisperFeatureExtractor

    from hyperflare_recipes.recipes.llada3_live.audio import PreparedLLaDA3LiveAudioEncoder
    from hyperflare_recipes.recipes.llada3_live.config import LLaDA3LiveConfig
    from hyperflare_recipes.recipes.llada3_live.weights import (
        AudioEncoderLayerWeights,
        AudioEncoderWeights,
    )

    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    device = torch.device("cuda:0")

    ref_mod = _load_snapshot_package_module(
        "_llada_thinker_pkg",
        SNAPSHOT / "thinker",
        "modeling_llada_live",
    )
    cfg_mod = _load_snapshot_package_module(
        "_llada_thinker_pkg",
        SNAPSHOT / "thinker",
        "configuration_llada_live",
    )
    raw_cfg = json.loads((SNAPSHOT / "thinker" / "config.json").read_text(encoding="utf-8"))
    cfg = LLaDA3LiveConfig.from_dict(raw_cfg)

    thinker_hf_cfg = cfg_mod.LLaDA3LiveThinkerConfig(**raw_cfg["thinker_config"])
    ref_enc = ref_mod.LLaDA3LiveAudioEncoder(thinker_hf_cfg.audio_config).to(device=device, dtype=torch.bfloat16).eval()
    ref_proj = ref_mod.LLaDA3LiveMultiModalProjector(thinker_hf_cfg.audio_config).to(device=device, dtype=torch.bfloat16).eval()

    enc_sd: dict[str, torch.Tensor] = {}
    proj_sd: dict[str, torch.Tensor] = {}
    with safe_open(str(SNAPSHOT / "thinker" / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("thinker.audio_encoder."):
                enc_sd[k.removeprefix("thinker.audio_encoder.")] = f.get_tensor(k).to(torch.bfloat16)
            elif k.startswith("thinker.multi_modal_projector."):
                proj_sd[k.removeprefix("thinker.multi_modal_projector.")] = f.get_tensor(k).to(torch.bfloat16)

    ref_enc.load_state_dict(enc_sd, strict=True)
    ref_proj.load_state_dict(proj_sd, strict=True)

    layers = tuple(
        AudioEncoderLayerWeights(
            self_attn_layer_norm_weight=enc_sd[f"layers.{i}.self_attn_layer_norm.weight"].to(device),
            self_attn_layer_norm_bias=enc_sd[f"layers.{i}.self_attn_layer_norm.bias"].to(device),
            q_proj_weight=enc_sd[f"layers.{i}.self_attn.q_proj.weight"].to(device),
            q_proj_bias=enc_sd[f"layers.{i}.self_attn.q_proj.bias"].to(device),
            k_proj_weight=enc_sd[f"layers.{i}.self_attn.k_proj.weight"].to(device),
            k_proj_bias=enc_sd[f"layers.{i}.self_attn.k_proj.bias"].to(device),
            v_proj_weight=enc_sd[f"layers.{i}.self_attn.v_proj.weight"].to(device),
            v_proj_bias=enc_sd[f"layers.{i}.self_attn.v_proj.bias"].to(device),
            out_proj_weight=enc_sd[f"layers.{i}.self_attn.out_proj.weight"].to(device),
            out_proj_bias=enc_sd[f"layers.{i}.self_attn.out_proj.bias"].to(device),
            final_layer_norm_weight=enc_sd[f"layers.{i}.final_layer_norm.weight"].to(device),
            final_layer_norm_bias=enc_sd[f"layers.{i}.final_layer_norm.bias"].to(device),
            fc1_weight=enc_sd[f"layers.{i}.fc1.weight"].to(device),
            fc1_bias=enc_sd[f"layers.{i}.fc1.bias"].to(device),
            fc2_weight=enc_sd[f"layers.{i}.fc2.weight"].to(device),
            fc2_bias=enc_sd[f"layers.{i}.fc2.bias"].to(device),
        )
        for i in range(cfg.audio.encoder_layers)
    )
    aw = AudioEncoderWeights(
        conv1_weight=enc_sd["conv1.weight"].to(device),
        conv1_bias=enc_sd["conv1.bias"].to(device),
        conv2_weight=enc_sd["conv2.weight"].to(device),
        conv2_bias=enc_sd["conv2.bias"].to(device),
        conv3_weight=enc_sd["conv3.weight"].to(device),
        conv3_bias=enc_sd["conv3.bias"].to(device),
        conv_out_weight=enc_sd["conv_out.weight"].to(device),
        layers=layers,
        layer_norm_weight=enc_sd["layer_norm.weight"].to(device),
        layer_norm_bias=enc_sd["layer_norm.bias"].to(device),
        projector_0_weight=proj_sd["projector.0.weight"].to(device),
        projector_0_bias=proj_sd["projector.0.bias"].to(device),
        projector_2_weight=proj_sd["projector.2.weight"].to(device),
        projector_2_bias=proj_sd["projector.2.bias"].to(device),
    )
    del enc_sd, proj_sd

    prepared_enc = PreparedLLaDA3LiveAudioEncoder(aw, cfg, max_chunks=1, device=device)
    extractor = WhisperFeatureExtractor.from_dict(dict(raw_cfg["duplex"]["feature_extractor"]))

    rng = np.random.default_rng(2026)
    for n_samples, expected_tokens in ((6_400, 5), (19_200, 16)):
        wave = (
            0.2 * np.sin(np.linspace(0.0, 40.0, n_samples, dtype=np.float32))
            + 0.05 * rng.standard_normal(n_samples)
        ).astype(np.float32)
        mel_ref = extractor(
            wave,
            sampling_rate=16_000,
            padding=False,
            truncation=False,
            return_tensors="pt",
        ).input_features.to(device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            ref_hidden = ref_enc(mel_ref[0], int(mel_ref.shape[-1]))
            ref_out = ref_proj(ref_hidden)

            buf = torch.zeros(480_000, device=device, dtype=torch.float32)
            buf[:n_samples].copy_(torch.from_numpy(wave))
            length_t = torch.tensor([n_samples], device=device, dtype=torch.int32)
            got_full, got_valid = prepared_enc(buf, length_t)
            got_out = got_full[: int(got_valid.item())]

        assert int(got_valid.item()) == expected_tokens == ref_out.shape[0]
        cos = torch.nn.functional.cosine_similarity(
            ref_out.float().flatten(),
            got_out.float().flatten(),
            dim=0,
        ).item()
        assert cos > 0.9995, f"Audio encoder cosine similarity {cos} < 0.9995 for {n_samples} samples"

    del prepared_enc, aw, layers, ref_enc, ref_proj
    _assert_under_4gib_and_cleanup()


@requires_cuda
@requires_snapshot
def test_real_talker_code2wav_and_layer_parity_under_4gib() -> None:
    from safetensors import safe_open
    import torch

    from hyperflare_recipes.recipes.llada3_live_talker.config import LLaDA3LiveTalkerConfig
    from hyperflare_recipes.recipes.llada3_live_talker.model import (
        PreparedCode2WavDecoder,
        TalkerDecoderLayer,
        _materialize_tensor,
    )

    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    device = torch.device("cuda:0")

    c2w_mod = _load_snapshot_package_module(
        "_llada_talker_pkg",
        SNAPSHOT / "talker",
        "modeling_code2wav_decoder",
    )
    talker_mod = _load_snapshot_package_module(
        "_llada_talker_pkg",
        SNAPSHOT / "talker",
        "modeling_llada3_live_talker",
    )
    raw_cfg = json.loads((SNAPSHOT / "talker" / "config.json").read_text(encoding="utf-8"))
    cfg = LLaDA3LiveTalkerConfig.from_dict(raw_cfg)

    # 1. Exact FP32 1-frame causal Code2Wav streaming parity across 5 consecutive 80 ms frames (~430 MiB FP32).
    ref_c2w_cfg = c2w_mod.LLaDA3LiveCode2WavDecoderConfig(**raw_cfg["decoder_config"])
    ref_c2w = c2w_mod.LLaDA3LiveCode2WavDecoder(ref_c2w_cfg).to(device=device, dtype=torch.float32).eval()
    our_c2w = PreparedCode2WavDecoder(cfg.decoder).to(device=device, dtype=torch.float32).eval()

    with safe_open(str(SNAPSHOT / "talker" / "model.safetensors"), framework="pt", device="cpu") as f:
        c2w_sd = {
            k.removeprefix("speech_decoder."): f.get_tensor(k).float()
            for k in f.keys()
            if k.startswith("speech_decoder.")
        }
        talker_l0_sd = {
            k.removeprefix("talker.model.layers.0."): f.get_tensor(k).to(torch.bfloat16)
            for k in f.keys()
            if k.startswith("talker.model.layers.0.")
        }

    ref_c2w.load_state_dict(c2w_sd, strict=True)

    u0 = c2w_sd["quantizer.rvq_first.vq.layers.0._codebook.cluster_usage"].clamp(min=1e-5)
    e0 = c2w_sd["quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"]
    our_c2w.rvq_first_codebook.data.copy_(
        _materialize_tensor(e0 / u0[:, None], dtype=torch.float32, device=device, allocate=None)
    )
    our_c2w.rvq_first_out.weight.data.copy_(c2w_sd["quantizer.rvq_first.output_proj.weight"].to(device))
    rest = []
    for q_idx in range(cfg.decoder.num_quantizers - 1):
        ui = c2w_sd[f"quantizer.rvq_rest.vq.layers.{q_idx}._codebook.cluster_usage"].clamp(min=1e-5)
        ei = c2w_sd[f"quantizer.rvq_rest.vq.layers.{q_idx}._codebook.embedding_sum"]
        rest.append(ei / ui[:, None])
    our_c2w.rvq_rest_codebooks.data.copy_(torch.stack(rest, dim=0).to(device))
    our_c2w.rvq_rest_out.weight.data.copy_(c2w_sd["quantizer.rvq_rest.output_proj.weight"].to(device))
    non_q_sd = {k: v for k, v in c2w_sd.items() if not k.startswith("quantizer.")}
    missing, unexpected = our_c2w.load_state_dict(non_q_sd, strict=False)
    assert not [m for m in missing if not m.startswith("rvq_")] and not unexpected
    del c2w_sd, non_q_sd

    ref_state = c2w_mod.init_code2wav_stream_state(ref_c2w, device, torch.float32, batch_size=1)
    our_state = our_c2w.allocate_state(device)
    c2w_inv_freq = 1.0 / (
        cfg.decoder.rope_theta
        ** (torch.arange(0, cfg.decoder.head_dim, 2, device=device, dtype=torch.float32) / cfg.decoder.head_dim)
    )
    commit_true = torch.ones(1, device=device, dtype=torch.bool)

    gen = torch.Generator(device="cpu").manual_seed(99)
    test_codes = torch.randint(0, cfg.decoder.codebook_size, (5, 1, 16), generator=gen).to(device)
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=False):
        for frame_idx in range(5):
            step_codes = test_codes[frame_idx]
            ref_wav, ref_state = c2w_mod.decode_code2wav_step(
                ref_c2w,
                step_codes.unsqueeze(-1),
                ref_state,
            )
            our_wav = our_c2w.decode_frame(step_codes, our_state, c2w_inv_freq, commit_true)
            max_diff = (ref_wav.view(-1) - our_wav.view(-1)).abs().max().item()
            assert max_diff < 1e-5, f"Code2Wav frame {frame_idx} ATen FP32 max_diff={max_diff} >= 1e-5"

    del ref_c2w, our_c2w, ref_state, our_state
    torch.cuda.empty_cache()

    # 2. Real Talker Layer 0 prefill + 1-step decode parity against upstream TalkerDecoderLayer.
    ref_l0 = talker_mod.TalkerDecoderLayer(raw_cfg["talker_config"]).to(device=device, dtype=torch.bfloat16).eval()
    our_l0 = TalkerDecoderLayer(cfg.talker).to(device=device, dtype=torch.bfloat16).eval()
    ref_l0.load_state_dict(talker_l0_sd, strict=True)
    our_l0.load_state_dict(talker_l0_sd, strict=True)
    del talker_l0_sd

    t_inv = 1.0 / (
        cfg.talker.rope_theta
        ** (torch.arange(0, cfg.talker.head_dim, 2, device=device, dtype=torch.float32) / cfg.talker.head_dim)
    )
    x_pre = torch.randn((1, 9, cfg.talker.hidden_size), device=device, dtype=torch.bfloat16) * 0.1
    pos_pre = torch.arange(9, device=device, dtype=torch.long).unsqueeze(0)
    idx9 = torch.arange(9, device=device)
    causal9 = (idx9.unsqueeze(0) <= idx9.unsqueeze(1)).view(1, 1, 9, 9)

    with torch.no_grad():
        ref_out_pre, ref_kv = ref_l0(x_pre, pos_pre, None)
        attn_pre, k_pre, v_pre = our_l0.self_attn.prefill(
            our_l0.input_layernorm(x_pre),
            pos_pre,
            t_inv,
            causal9,
        )
        our_out_pre = x_pre + attn_pre
        our_out_pre = our_out_pre + our_l0.mlp(our_l0.post_attention_layernorm(our_out_pre))
        assert (ref_out_pre - our_out_pre).abs().max().item() <= 1e-2

        k_cache = torch.zeros(
            (1, cfg.talker.num_key_value_heads, 16, cfg.talker.head_dim),
            device=device,
            dtype=torch.bfloat16,
        )
        v_cache = torch.zeros_like(k_cache)
        k_cache[:, :, :9, :].copy_(k_pre)
        v_cache[:, :, :9, :].copy_(v_pre)
        x_dec = torch.randn((1, 1, cfg.talker.hidden_size), device=device, dtype=torch.bfloat16) * 0.1
        pos_dec = torch.tensor([9], device=device, dtype=torch.long)
        ref_out_dec, _ = ref_l0(x_dec, pos_dec.view(1, 1), ref_kv)
        mask16 = (torch.arange(16, device=device) <= 9).view(1, 1, 1, 16)
        attn_dec = our_l0.self_attn.decode_one(
            our_l0.input_layernorm(x_dec),
            pos_dec,
            t_inv,
            k_cache,
            v_cache,
            mask16,
            commit_true,
        )
        our_out_dec = x_dec + attn_dec
        our_out_dec = our_out_dec + our_l0.mlp(our_l0.post_attention_layernorm(our_out_dec))
        assert (ref_out_dec - our_out_dec).abs().max().item() <= 1e-2

    del ref_l0, our_l0
    _assert_under_4gib_and_cleanup()


@requires_cuda
@requires_snapshot
def test_real_thinker_moe_bf16_and_mxfp8_parity_under_4gib() -> None:
    from b12x.moe import fused_moe as b12x_moe
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
    from safetensors import safe_open
    import torch

    from hyperflare_recipes.components.weights import prepare_experts_weights
    from hyperflare_recipes.recipes.llada3_live.config import LLaDA3LiveConfig
    from hyperflare_recipes.recipes.llada3_live.moe import (
        BF16RoutedExpertsWeights,
        DenseMLPWeights,
        MoELayerWeights,
        PreparedLLaDA3LiveMoE,
    )
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    device = torch.device("cuda:0")

    ref_mod = _load_snapshot_package_module(
        "_llada_thinker_pkg",
        SNAPSHOT / "thinker",
        "modeling_llada_live",
    )
    cfg_mod = _load_snapshot_package_module(
        "_llada_thinker_pkg",
        SNAPSHOT / "thinker",
        "configuration_llada_live",
    )
    raw_cfg = json.loads((SNAPSHOT / "thinker" / "config.json").read_text(encoding="utf-8"))
    cfg = LLaDA3LiveConfig.from_dict(raw_cfg)
    thinker_hf_cfg = cfg_mod.LLaDA3LiveThinkerConfig(**raw_cfg["thinker_config"])

    # Load real Thinker Layer 1 MoE (~600 MiB BF16) and verify grouped sigmoid routing + BF16 & MXFP8 experts.
    ref_moe = ref_mod.LLaDA3LiveMoE(thinker_hf_cfg.text_config).to(device=device, dtype=torch.bfloat16).eval()
    prefix = "thinker.language_model.model.layers.1.mlp."
    moe_sd: dict[str, torch.Tensor] = {}
    with safe_open(str(SNAPSHOT / "thinker" / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith(prefix):
                sub = k.removeprefix(prefix)
                dt = torch.float32 if sub in ("gate.weight", "gate.expert_bias") else torch.bfloat16
                moe_sd[sub] = f.get_tensor(k).to(dt)
    ref_moe.load_state_dict(moe_sd, strict=True)
    ref_moe.gate.weight.data = moe_sd["gate.weight"].to(device=device, dtype=torch.float32)
    ref_moe.gate.expert_bias.data = moe_sd["gate.expert_bias"].to(device=device, dtype=torch.float32)

    num_e = cfg.num_experts
    hidden = cfg.hidden_size
    inter = cfg.moe_intermediate_size
    w13_bf16 = torch.empty((num_e, 2 * inter, hidden), device=device, dtype=torch.bfloat16)
    w2_bf16 = torch.empty((num_e, hidden, inter), device=device, dtype=torch.bfloat16)
    for e in range(num_e):
        g_w = moe_sd[f"experts.{e}.gate_proj.weight"].to(device)
        u_w = moe_sd[f"experts.{e}.up_proj.weight"].to(device)
        w13_bf16[e] = torch.cat((g_w, u_w), dim=0)
        w2_bf16[e] = moe_sd[f"experts.{e}.down_proj.weight"].to(device)

    gate_w = moe_sd["gate.weight"].to(device=device, dtype=torch.float32)
    gate_bias = moe_sd["gate.expert_bias"].to(device=device, dtype=torch.float32)
    sh_gu = torch.cat(
        (
            moe_sd["shared_experts.gate_proj.weight"].to(device),
            moe_sd["shared_experts.up_proj.weight"].to(device),
        ),
        dim=0,
    )
    sh_down = moe_sd["shared_experts.down_proj.weight"].to(device)
    del moe_sd

    x = (torch.randn((6, hidden), device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    live_tokens = torch.tensor([6], device=device, dtype=torch.int32)
    with torch.no_grad():
        ref_out = ref_moe(x, verify=True)

        shared_w = DenseMLPWeights(gate_up_proj=sh_gu, down_proj=sh_down)
        bf16_moe_w = MoELayerWeights(
            router_weight=gate_w,
            expert_bias=gate_bias,
            experts=BF16RoutedExpertsWeights(gate_up_proj=w13_bf16, down_proj=w2_bf16),
            shared_expert=shared_w,
        )
        with RecordedPreparationSession(
            compile_workers=1,
            autotune_effort="off",
            device=device,
            checkpoint="test-llada3-l1-bf16",
            workload_schema="llada3_live_test",
            numerical_policy="default",
        ) as sess:
            arena = ScratchArena(device)
            sess.register_scratch(arena)
            prepared_bf16 = PreparedLLaDA3LiveMoE(
                bf16_moe_w,
                x,
                live_tokens,
                num_experts_per_tok=cfg.num_experts_per_tok,
                n_group=cfg.n_group,
                topk_group=cfg.topk_group,
                routed_scaling_factor=cfg.routed_scaling_factor,
                norm_topk_prob=cfg.norm_topk_prob,
                session=sess,
                name="l1_moe_bf16",
                workspace=arena,
            )
            sess.tune(show_progress=False)
            got_bf16 = prepared_bf16(x, live_tokens)
        assert (ref_out - got_bf16).abs().max().item() < 1e-2
        del prepared_bf16, bf16_moe_w

        # Online b12x MXFP8 MoE parity
        w13_fp8 = torch.empty((num_e, 2 * inter, hidden), device=device, dtype=torch.float8_e4m3fn)
        w2_fp8 = torch.empty((num_e, hidden, inter), device=device, dtype=torch.float8_e4m3fn)
        s13 = torch.empty((num_e, 2 * inter, hidden // 32), device=device, dtype=torch.uint8)
        s2 = torch.empty((num_e, hidden, inter // 32), device=device, dtype=torch.uint8)
        for e in range(num_e):
            g_half, u_half = w13_bf16[e].chunk(2, dim=0)
            q13 = quantize_mxfp8_rows_torch(torch.cat((u_half, g_half), dim=0), retain_scale_rows=True)
            w13_fp8[e].copy_(q13.values)
            s13[e].copy_(q13.scale_rows.view(torch.uint8).reshape(2 * inter, -1))
            q2 = quantize_mxfp8_rows_torch(w2_bf16[e], retain_scale_rows=True)
            w2_fp8[e].copy_(q2.values)
            s2[e].copy_(q2.scale_rows.view(torch.uint8).reshape(hidden, -1))
        del w13_bf16, w2_bf16

        ones = torch.ones(num_e, dtype=torch.float32, device=device)
        plan = b12x_moe.plan_weights(
            source=b12x_moe.PackedSource(format="mxfp8_e8m0_k32", w13_layout="w13"),
            activation=b12x_moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
            geometry=b12x_moe.MoEGeometry(num_experts=num_e, hidden_size=hidden, intermediate_size=inter),
        )
        packed = prepare_experts_weights(
            plan=plan,
            weights=b12x_moe.PackedWeights(
                w13=w13_fp8,
                w2=w2_fp8,
                w13_block_scales=s13,
                w2_block_scales=s2,
                w13_global_scales=ones,
                w2_global_scales=ones,
            ),
        )
        del s13, s2
        mx_moe_w = MoELayerWeights(
            router_weight=gate_w,
            expert_bias=gate_bias,
            experts=packed,
            shared_expert=shared_w,
        )
        with RecordedPreparationSession(
            compile_workers=1,
            autotune_effort="off",
            device=device,
            checkpoint="test-llada3-l1-mxfp8",
            workload_schema="llada3_live_test",
            numerical_policy="default",
        ) as sess_mx:
            arena_mx = ScratchArena(device)
            sess_mx.register_scratch(arena_mx)
            prepared_mx = PreparedLLaDA3LiveMoE(
                mx_moe_w,
                x,
                live_tokens,
                num_experts_per_tok=cfg.num_experts_per_tok,
                n_group=cfg.n_group,
                topk_group=cfg.topk_group,
                routed_scaling_factor=cfg.routed_scaling_factor,
                norm_topk_prob=cfg.norm_topk_prob,
                session=sess_mx,
                name="l1_moe_mxfp8",
                workspace=arena_mx,
            )
            sess_mx.tune(show_progress=False)
            got_mx = prepared_mx(x, live_tokens)
        cos_mx = torch.nn.functional.cosine_similarity(ref_out.float().flatten(), got_mx.float().flatten(), dim=0).item()
        assert cos_mx > 0.995, f"MXFP8 MoE cosine similarity {cos_mx} <= 0.995"

    del ref_moe, prepared_mx, mx_moe_w, packed, w13_fp8, w2_fp8
    _assert_under_4gib_and_cleanup()


@requires_cuda
@requires_snapshot
def test_real_thinker_kda_and_mla_prefill_and_decode_parity_under_4gib() -> None:
    from safetensors import safe_open
    import torch

    from hyperflare_recipes.components.recurrent import DeltaState
    from hyperflare_recipes.recipes.llada3_live.config import LATENT_DIM, PAGE_TOKENS, LLaDA3LiveConfig
    from hyperflare_recipes.recipes.llada3_live.kda import (
        KDALayerWeights,
        KDAMetadata,
        PreparedLLaDA3LiveKDA,
    )
    from hyperflare_recipes.recipes.llada3_live.mla import (
        MLALayerWeights,
        PreparedLLaDA3LiveMLA,
    )
    from hyperflare_recipes.recipes.llada3_live.rotary import LLaDA3LiveRotary
    from hyperflare_recipes.recipes.llada3_live.state import MLAState, StepMetadata
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    device = torch.device("cuda:0")

    ref_mod = _load_snapshot_package_module(
        "_llada_thinker_pkg",
        SNAPSHOT / "thinker",
        "modeling_llada_live",
    )
    cfg_mod = _load_snapshot_package_module(
        "_llada_thinker_pkg",
        SNAPSHOT / "thinker",
        "configuration_llada_live",
    )
    raw_cfg = json.loads((SNAPSHOT / "thinker" / "config.json").read_text(encoding="utf-8"))
    cfg = LLaDA3LiveConfig.from_dict(raw_cfg)
    thinker_hf_cfg = cfg_mod.LLaDA3LiveThinkerConfig(**raw_cfg["thinker_config"])

    kda_prefix = "thinker.language_model.model.layers.0.attention."
    mla_prefix = "thinker.language_model.model.layers.3.attention."
    kda_sd: dict[str, torch.Tensor] = {}
    mla_sd: dict[str, torch.Tensor] = {}
    with safe_open(str(SNAPSHOT / "thinker" / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith(kda_prefix):
                sub = k.removeprefix(kda_prefix)
                dt = torch.float32 if sub in ("A_log", "dt_bias") else torch.bfloat16
                kda_sd[sub] = f.get_tensor(k).to(dt)
            elif k.startswith(mla_prefix):
                sub = k.removeprefix(mla_prefix)
                mla_sd[sub] = f.get_tensor(k).to(torch.bfloat16)

    # 1. Real Layer 0 KDA prefill (12 tokens) + 1-step decode continuation parity.
    ref_kda = ref_mod.LLaDA3LiveKDA(thinker_hf_cfg.text_config).to(device=device, dtype=torch.bfloat16).eval()
    ref_kda.load_state_dict(kda_sd, strict=True)
    ref_kda.A_log.data = kda_sd["A_log"].to(device=device, dtype=torch.float32)
    ref_kda.dt_bias.data = kda_sd["dt_bias"].to(device=device, dtype=torch.float32)

    qkv_w = torch.cat(
        (
            kda_sd["q_proj.weight"].to(device),
            kda_sd["k_proj.weight"].to(device),
            kda_sd["v_proj.weight"].to(device),
        ),
        dim=0,
    )
    conv_w = torch.cat(
        (
            kda_sd["q_conv1d.weight"].squeeze(1).to(device),
            kda_sd["k_conv1d.weight"].squeeze(1).to(device),
            kda_sd["v_conv1d.weight"].squeeze(1).to(device),
        ),
        dim=0,
    )
    kda_weights = KDALayerWeights(
        qkv_proj=qkv_w,
        f_proj=kda_sd["f_proj.weight"].to(device),
        g_proj=kda_sd["g_proj.weight"].to(device),
        b_proj=kda_sd["b_proj.weight"].to(device),
        o_proj=kda_sd["o_proj.weight"].to(device),
        convolution=conv_w,
        A_log=kda_sd["A_log"].to(device=device, dtype=torch.float32),
        dt_bias=kda_sd["dt_bias"].to(device=device, dtype=torch.float32),
        o_norm=kda_sd["o_norm.weight"].to(device),
    )
    del kda_sd

    width = cfg.num_attention_heads * cfg.head_dim
    delta_state = DeltaState(
        convolution=torch.zeros((2, 3 * width, 3), dtype=torch.bfloat16, device=device),
        recurrent=torch.zeros((2, cfg.num_attention_heads, cfg.head_dim, cfg.head_dim), dtype=torch.float32, device=device),
    )
    kda_pre_meta = KDAMetadata.allocate(1, device)
    kda_pre_meta.query_start_loc.copy_(torch.tensor([0, 12], dtype=torch.int32, device=device))
    kda_pre_meta.convolution_slots.fill_(1)
    kda_pre_meta.fresh.fill_(True)
    kda_pre_meta.initial_state_indices.fill_(0)
    kda_pre_meta.final_state_indices.fill_(1)
    kda_pre_meta.num_seqs.fill_(1)
    kda_pre_meta.num_tokens.fill_(12)

    kda_dec_meta = KDAMetadata.allocate(1, device)
    kda_dec_meta.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
    kda_dec_meta.convolution_slots.fill_(1)
    kda_dec_meta.fresh.fill_(False)
    kda_dec_meta.state_indices.fill_(1)
    kda_dec_meta.num_seqs.fill_(1)
    kda_dec_meta.num_tokens.fill_(1)

    x_pre = (torch.randn((12, cfg.hidden_size), device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    x_dec = (torch.randn((1, cfg.hidden_size), device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)

    with torch.no_grad():
        ref_pre, ref_snaps = ref_kda(x_pre, torch.arange(12, device=device), None, False, False)
        ref_dec, _ = ref_kda(x_dec, torch.tensor([12], device=device), ref_snaps[-1], False, False)

        with RecordedPreparationSession(
            compile_workers=1,
            autotune_effort="off",
            device=device,
            checkpoint="test-llada3-l0-kda",
            workload_schema="llada3_live_test",
            numerical_policy="default",
        ) as sess_kda:
            arena_kda = ScratchArena(device)
            sess_kda.register_scratch(arena_kda)
            prep_kda_pre = PreparedLLaDA3LiveKDA(
                kda_weights,
                x_pre,
                delta_state,
                kda_pre_meta,
                mode="prefill",
                eps=cfg.rms_norm_eps,
                lower_bound=cfg.kda_lower_bound,
                session=sess_kda,
                name="l0_kda_pre",
                workspace=arena_kda,
            )
            prep_kda_dec = PreparedLLaDA3LiveKDA(
                kda_weights,
                x_dec,
                delta_state,
                kda_dec_meta,
                mode="decode",
                eps=cfg.rms_norm_eps,
                lower_bound=cfg.kda_lower_bound,
                session=sess_kda,
                name="l0_kda_dec",
                workspace=arena_kda,
            )
            sess_kda.tune(show_progress=False)
            delta_state.convolution.zero_()
            delta_state.recurrent.zero_()
            got_pre = prep_kda_pre(x_pre, kda_pre_meta)
            got_dec = prep_kda_dec(x_dec, kda_dec_meta)

        cos_kda_pre = torch.nn.functional.cosine_similarity(ref_pre.float().flatten(), got_pre.float().flatten(), dim=0).item()
        cos_kda_dec = torch.nn.functional.cosine_similarity(ref_dec.float().flatten(), got_dec.float().flatten(), dim=0).item()
        assert cos_kda_pre > 0.9995, f"KDA prefill cosine similarity {cos_kda_pre} <= 0.9995"
        assert cos_kda_dec > 0.9995, f"KDA decode cosine similarity {cos_kda_dec} <= 0.9995"

    del ref_kda, prep_kda_pre, prep_kda_dec, kda_weights, delta_state

    # 2. Real Layer 3 MLA prefill (12 tokens) + 1-step decode continuation parity over LATENT_576 paged KV.
    ref_mla = ref_mod.LLaDA3LiveMLA(thinker_hf_cfg.text_config).to(device=device, dtype=torch.bfloat16).eval()
    ref_mla.load_state_dict(mla_sd, strict=True)

    kv_b = mla_sd["kv_b_proj.weight"].to(device).view(
        cfg.num_attention_heads,
        cfg.qk_nope_head_dim + cfg.v_head_dim,
        cfg.kv_lora_rank,
    )
    w_kc, w_vc_t = kv_b.split((cfg.qk_nope_head_dim, cfg.v_head_dim), dim=1)
    mla_weights = MLALayerWeights(
        q_a_proj=mla_sd["q_a_proj.weight"].to(device),
        q_a_layernorm=mla_sd["q_a_layernorm.weight"].to(device),
        q_b_proj=mla_sd["q_b_proj.weight"].to(device),
        kv_a_proj=mla_sd["kv_a_proj_with_mqa.weight"].to(device),
        kv_a_layernorm=mla_sd["kv_a_layernorm.weight"].to(device),
        w_kc=w_kc.contiguous(),
        w_vc=w_vc_t.transpose(1, 2).contiguous(),
        g_proj=mla_sd["g_proj.weight"].to(device),
        dense=mla_sd["dense.weight"].to(device),
    )
    del mla_sd

    mla_state = MLAState(cache=torch.zeros((4, PAGE_TOKENS, LATENT_DIM), dtype=torch.bfloat16, device=device))
    rotary = LLaDA3LiveRotary(cfg.qk_rope_head_dim, cfg.rope_theta, device)

    mla_pre_meta = StepMetadata.allocate(12, 1, 2, device)
    mla_pre_meta.positions.copy_(torch.arange(12, dtype=torch.int64, device=device))
    mla_pre_meta.lengths.fill_(12)
    mla_pre_meta.query_start_loc.copy_(torch.tensor([0, 12], dtype=torch.int32, device=device))
    mla_pre_meta.page_table[0, 0] = 1
    mla_pre_meta.token_page_table[:, 0] = 1
    mla_pre_meta.live_tokens.fill_(12)
    mla_pre_meta.live_sequences.fill_(1)

    mla_dec_meta = StepMetadata.allocate(1, 1, 2, device)
    mla_dec_meta.positions.fill_(12)
    mla_dec_meta.lengths.fill_(13)
    mla_dec_meta.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
    mla_dec_meta.page_table[0, 0] = 1
    mla_dec_meta.token_page_table[:, 0] = 1
    mla_dec_meta.live_tokens.fill_(1)
    mla_dec_meta.live_sequences.fill_(1)

    with torch.no_grad():
        ref_mla_pre, ref_mla_snaps = ref_mla(x_pre, torch.arange(12, device=device), None, False, False)
        ref_mla_dec, _ = ref_mla(x_dec, torch.tensor([12], device=device), ref_mla_snaps[-1], False, False)

        with RecordedPreparationSession(
            compile_workers=1,
            autotune_effort="off",
            device=device,
            checkpoint="test-llada3-l3-mla",
            workload_schema="llada3_live_test",
            numerical_policy="default",
        ) as sess_mla:
            arena_mla = ScratchArena(device)
            sess_mla.register_scratch(arena_mla)
            prep_mla_pre = PreparedLLaDA3LiveMLA(
                mla_weights,
                x_pre,
                mla_state,
                mla_pre_meta,
                rotary,
                mode="prefill",
                qk_nope_head_dim=cfg.qk_nope_head_dim,
                qk_rope_head_dim=cfg.qk_rope_head_dim,
                v_head_dim=cfg.v_head_dim,
                kv_lora_rank=cfg.kv_lora_rank,
                eps=cfg.rms_norm_eps,
                session=sess_mla,
                name="l3_mla_pre",
                workspace=arena_mla,
            )
            prep_mla_dec = PreparedLLaDA3LiveMLA(
                mla_weights,
                x_dec,
                mla_state,
                mla_dec_meta,
                rotary,
                mode="decode",
                qk_nope_head_dim=cfg.qk_nope_head_dim,
                qk_rope_head_dim=cfg.qk_rope_head_dim,
                v_head_dim=cfg.v_head_dim,
                kv_lora_rank=cfg.kv_lora_rank,
                eps=cfg.rms_norm_eps,
                session=sess_mla,
                name="l3_mla_dec",
                workspace=arena_mla,
            )
            sess_mla.tune(show_progress=False)
            mla_state.cache.zero_()
            got_mla_pre = prep_mla_pre(x_pre, mla_pre_meta)
            got_mla_dec = prep_mla_dec(x_dec, mla_dec_meta)

        cos_mla_pre = torch.nn.functional.cosine_similarity(ref_mla_pre.float().flatten(), got_mla_pre.float().flatten(), dim=0).item()
        cos_mla_dec = torch.nn.functional.cosine_similarity(ref_mla_dec.float().flatten(), got_mla_dec.float().flatten(), dim=0).item()
        assert cos_mla_pre > 0.9995, f"MLA prefill cosine similarity {cos_mla_pre} <= 0.9995"
        assert cos_mla_dec > 0.9995, f"MLA decode cosine similarity {cos_mla_dec} <= 0.9995"

    del ref_mla, prep_mla_pre, prep_mla_dec, mla_weights, mla_state, rotary
    _assert_under_4gib_and_cleanup()
