# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 image preparation settings, contract wiring, and vision loading gates."""

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from hyperflare_recipes.components.image_specs import gemma4_image_spec
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.gemma4.config import ModelConfig
from hyperflare_recipes.recipes.gemma4.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.gemma4.recipe import RECIPE
from hyperflare_recipes.recipes.gemma4.weights import should_load_vision
from ignition import planning
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import image_settings, prepare_frontend


ROOT = Path(__file__).resolve().parents[2]


def snapshot():
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    for alias in ("gemma-4-31b", "gemma-4-31b-nvfp4"):
        checkpoint = next(c for c in RECIPE.checkpoints if c.alias == alias)
        path = (
            hub
            / ("models--" + checkpoint.repository.replace("/", "--"))
            / "snapshots"
            / checkpoint.revision
        )
        if all((path / name).is_file() for name in ("config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")):
            return path
    pytest.skip("Gemma 4 31B checkpoint assets are not cached")


def _write_synthetic_snapshot(root: Path):
    vocab = {
        "<unk>": 0,
        "<eos>": 1,
        "<|image>": 255999,
        "<|image|>": 258880,
        "<image|>": 258882,
    }
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(root / "tokenizer.json"))

    processor = {
        "processor_class": "Gemma4Processor",
        "image_processor": {
            "image_processor_type": "Gemma4ImageProcessor",
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "max_soft_tokens": 280,
            "do_resize": True,
            "do_rescale": True,
            "do_normalize": False,
            "do_convert_rgb": True,
            "resample": 3,
            "rescale_factor": 1 / 255,
            "image_mean": [0.0, 0.0, 0.0],
            "image_std": [1.0, 1.0, 1.0],
        },
    }
    model = {
        "model_type": "gemma4",
        "image_token_id": 258880,
        "boi_token_id": 255999,
        "eoi_token_id": 258882,
        "vision_config": {
            "model_type": "gemma4_vision",
            "patch_size": 16,
            "pooling_kernel_size": 3,
        },
    }
    tokenizer_config = {
        "eos_token": "<eos>",
        "image_token": "<|image|>",
        "boi_token": "<|image>",
        "eoi_token": "<image|>",
    }
    (root / "processor_config.json").write_text(json.dumps(processor))
    (root / "config.json").write_text(json.dumps(model))
    (root / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))
    return processor, model


def _minimal_model_raw(*, architecture="Gemma4ForConditionalGeneration", model_type="gemma4_text", vision_config=None):
    return {
        "architectures": [architecture],
        "text_config": {
            "model_type": model_type,
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 5376,
            "intermediate_size": 21504,
            "vocab_size": 262144,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "num_global_key_value_heads": 4,
            "attention_k_eq_v": True,
            "sliding_window": 1024,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
            },
        },
        "vision_config": vision_config,
    }


def test_prepared_image_settings_follow_the_checkpoint_processor():
    path = snapshot()
    settings = prepare_frontend(path, eos_token_ids=[1], image_spec=gemma4_image_spec(path))["image"]
    assert settings == {"area_budget": {
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "max_soft_tokens": 280,
    }}


def test_image_tokens_are_atomic_and_distinct():
    from tokenizers import Tokenizer

    path = snapshot()
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    assert tokenizer.token_to_id("<|image>") == 255999
    assert tokenizer.token_to_id("<|image|>") == 258880
    assert tokenizer.token_to_id("<image|>") == 258882
    for token in ("<|image>", "<|image|>", "<image|>"):
        assert tokenizer.encode(token, add_special_tokens=False).ids == [
            tokenizer.token_to_id(token)]


def test_image_settings_reject_a_changed_processor():
    path = snapshot()
    spec = gemma4_image_spec(path)
    config = json.loads((path / "processor_config.json").read_text())
    model = json.loads((path / "config.json").read_text())
    with pytest.raises(ValueError):
        image_settings({**config, "image_processor": {
            **config["image_processor"], "patch_size": 14}}, model, spec)
    with pytest.raises(ValueError):
        image_settings({**config, "image_processor": {
            **config["image_processor"], "max_soft_tokens": 300}}, model, spec)
    with pytest.raises(ValueError, match="model_type"):
        image_settings(config, {**model, "model_type": "gemma4_unified"}, spec)


def test_synthetic_gemma4_image_spec_validates_and_rejects_unified(tmp_path):
    processor, model = _write_synthetic_snapshot(tmp_path)
    spec = gemma4_image_spec(tmp_path)

    prepared = prepare_frontend(tmp_path, eos_token_ids=[1], image_spec=spec)
    assert prepared["image"] == {
        "area_budget": {
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "max_soft_tokens": 280,
        }
    }

    with pytest.raises(ValueError, match="model_type"):
        image_settings(processor, {**model, "model_type": "gemma4_unified"}, spec)

    bad_patch = copy.deepcopy(processor)
    bad_patch["image_processor"]["patch_size"] = 14
    with pytest.raises(ValueError, match="patch_size"):
        image_settings(bad_patch, model, spec)

    bad_soft = copy.deepcopy(processor)
    bad_soft["image_processor"]["max_soft_tokens"] = 300
    with pytest.raises(ValueError, match="max_soft_tokens"):
        image_settings(bad_soft, model, spec)

    bool_soft = copy.deepcopy(processor)
    bool_soft["image_processor"]["max_soft_tokens"] = True
    with pytest.raises(ValueError, match="max_soft_tokens"):
        image_settings(bool_soft, model, spec)

    with pytest.raises(ValueError, match="image_token_id"):
        image_settings(processor, {**model, "image_token_id": 999999}, spec)

    bad_tok_dir = tmp_path / "mismatched_tok_id"
    bad_tok_dir.mkdir()
    _, tok_model = _write_synthetic_snapshot(bad_tok_dir)
    drifted_tok = Tokenizer(
        models.WordLevel(
            vocab={
                "<unk>": 0,
                "<eos>": 1,
                "<|image>": 255999,
                "<|image|>": 258881,
                "<image|>": 258882,
            },
            unk_token="<unk>",
        )
    )
    drifted_tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    drifted_tok.save(str(bad_tok_dir / "tokenizer.json"))
    tok_model["image_token_id"] = 258881
    (bad_tok_dir / "config.json").write_text(json.dumps(tok_model))
    with pytest.raises(ValueError, match="contract token ID"):
        image_settings(processor, tok_model, gemma4_image_spec(bad_tok_dir))


def test_prepare_contract_with_vision_emits_patch_features_and_bracketed_spans():
    signatures = {
        "vision2520": SimpleNamespace(
            kind="vision",
            inputs=("vision_pixel_values", "vision_position_ids", "vision_cu_seqlens", "vision_num_patches", "vision_feature_slot"),
            speculation_enabled=False,
        ),
        "prefill4096": SimpleNamespace(
            kind="prefill",
            inputs=("token_ids", "prefill_positions", "vision_token_indices", "vision_feature_slot"),
            speculation_enabled=False,
        ),
    }
    pool = SimpleNamespace(
        layout=SimpleNamespace(row_bytes=4096, region=lambda name: SimpleNamespace(offset=16, nbytes=4)),
        pages={},
    )
    with_vision = prepare_contract(signatures, {}, pool, vocabulary=262144, vision=True, image_slots=2)
    assert with_vision["vision"] == {
        "features_per_request": 4480,
        "max_images": 4,
        "patches_per_feature": 9,
        "patch_features": 768,
        "patch_capacities": [630, 1260, 2520, 5040, 10080],
        "feature_slots": 2,
    }
    assert with_vision["frontend"]["image_preparation"] == p.AREA_BUDGET_IMAGE_PREPARATION
    assert with_vision["frontend"]["image_layout"] == p.BRACKETED_IMAGE_LAYOUT
    assert with_vision["frontend"]["image_tokens"]["span"]["max_tokens"] == 1122
    assert {g["kind"] for g in with_vision["graphs"]} == {p.VISION, p.PREFILL}

    text_only = prepare_contract(signatures, {}, pool, vocabulary=262144, vision=False)
    assert text_only["vision"]["patch_features"] == 0
    assert text_only["vision"]["feature_slots"] == 0
    assert text_only["frontend"]["image_tokens"] is None


def test_unsupported_vision_configs_are_gated_for_e2b_and_12b():
    tensors = {"model.vision_tower.patch_embedder.input_proj.weight"}
    supported_vision = {
        "model_type": "gemma4_vision",
        "hidden_size": 1152,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 72,
        "intermediate_size": 4304,
        "num_hidden_layers": 27,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "standardize": True,
        "use_clipped_linears": False,
    }
    e2b_vision = {
        "model_type": "gemma4_vision",
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_key_value_heads": 12,
        "head_dim": 64,
        "intermediate_size": 3072,
        "num_hidden_layers": 16,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "standardize": False,
        "use_clipped_linears": True,
    }

    cfg_31b = ModelConfig.from_dict(_minimal_model_raw(vision_config=supported_vision))
    cfg_e2b = ModelConfig.from_dict(_minimal_model_raw(vision_config=e2b_vision))
    cfg_12b = ModelConfig.from_dict(
        _minimal_model_raw(
            architecture="Gemma4UnifiedForConditionalGeneration",
            model_type="gemma4_unified_text",
            vision_config={**supported_vision, "model_type": "gemma4_unified_vision"},
        )
    )

    assert should_load_vision(cfg_31b, tensors)
    assert not should_load_vision(cfg_31b, tensors, language_model_only=True)
    assert not should_load_vision(cfg_e2b, tensors)
    assert not should_load_vision(cfg_12b, tensors)


@pytest.mark.parametrize("alias", ("gemma-4-e2b", "gemma-4-e4b", "gemma-4-e4b-nvfp4", "gemma-4-12b", "gemma-4-12b-nvfp4"))
def test_unsupported_vision_checkpoints_resolve_as_text_only_and_reject_image_concurrency(alias):
    model = resolve(alias)
    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))

    args = parse_args(["export", alias], recipes=(RECIPE,))
    params = resolve_parameters(model, args)
    assert params.vision is not None and params.vision.language_model_only is True
    plan = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params, reserve_bytes=0)
    assert plan.language_model_only is True
    assert plan.image_concurrency == 0
    assert plan.max_images == 0

    ctx = plan.parameter_context
    status = params.status_parts(ctx)
    repro = params.reproduction_args(ctx)
    manifest = dict((k, v) for k, _, v in params.manifest_parameters(ctx))
    assert "images 0" in status and "language model only" in status
    if alias.startswith(("gemma-4-e2b", "gemma-4-e4b")):
        assert "--language-model-only" not in repro and "--image-concurrency" not in repro
    else:
        assert "--language-model-only" in repro and "--image-concurrency" not in repro
    assert manifest["image_concurrency"] == 0 and manifest["language_model_only"] is True

    raw_ctx = ParameterContext(recipe=RECIPE, checkpoint=model.checkpoint, root=RECIPE.parameters, defaults=RECIPE.parameters)
    assert "images 0" in RECIPE.parameters.status_parts(raw_ctx)
    assert "language model only" in RECIPE.parameters.status_parts(raw_ctx)

    bad_args = parse_args(["export", alias, "--image-concurrency", "2"], recipes=(RECIPE,))
    with pytest.raises(UsageError, match="vision tower is not parameterized"):
        resolve_parameters(model, bad_args)


@pytest.mark.parametrize("alias", ("gemma-4-26b-a4b", "gemma-4-31b-nvfp4"))
def test_supported_vision_checkpoints_keep_vision_plan_and_concurrency(alias):
    model = resolve(alias)
    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    args = parse_args(["export", alias, "--max-concurrency", "4"], recipes=(RECIPE,))
    params = resolve_parameters(model, args)
    assert params.vision is not None and params.vision.language_model_only is False
    plan = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params, reserve_bytes=0)
    assert plan.language_model_only is False
    assert plan.image_concurrency == 4
    assert plan.max_images == 4
    status = params.status_parts(plan.parameter_context)
    repro = params.reproduction_args(plan.parameter_context)
    assert "images 4" in status and "language model only" not in status
    assert "--image-concurrency" in repro and "--language-model-only" not in repro
    assert all(cost.vision_bytes > 0 and cost.vision_slot_bytes > 0 for cost in model.checkpoint.ranks.values())


def test_structural_rank_costs_gate_vision_without_alias_substrings():
    for cp in RECIPE.checkpoints:
        has_vision = any(cost.vision_bytes > 0 for cost in cp.ranks.values())
        if cp.alias.startswith(("gemma-4-26b", "gemma-4-31b")):
            assert has_vision
        else:
            assert not has_vision


def test_vision_generation_uses_functional_metadata_and_bounds_positions():
    import torch

    from hyperflare_recipes.recipes.gemma4.config import VISION_FEATURES, VISION_PATCH_FEATURES
    from hyperflare_recipes.recipes.gemma4.vision import VisionMetadata
    from hyperflare_recipes.recipes.gemma4.vision_state import PreparedVisionGeneration, VisionInputs

    capacity = 630
    seen = []

    class FakeEncoder:
        def __init__(self):
            self.capacity = capacity
            self.scratch = None
            self.metadata = None

        def __call__(self, pixels, metadata: VisionMetadata):
            seen.append((pixels.clone(), metadata))
            return torch.ones((capacity // 9, 16), dtype=torch.bfloat16)

    inputs = VisionInputs.allocate(torch.device("cpu"))
    inputs.vision_slot.fill_(0)
    inputs.vision_generation.fill_(1)
    inputs.vision_num_patches.fill_(9)
    inputs.vision_cu_seqlens[1] = 9
    inputs.vision_position_ids[:9] = 0
    inputs.vision_pixel_values[:9] = 0.25

    requests = SimpleNamespace(
        capacity=1,
        generation=torch.tensor([1], dtype=torch.int64),
        status=torch.tensor([1], dtype=torch.int32),
    )
    state = SimpleNamespace(
        requests=requests,
        arena=torch.zeros((1, VISION_FEATURES, 16), dtype=torch.bfloat16),
        generation=torch.zeros(1, dtype=torch.int64),
        count=torch.zeros(1, dtype=torch.int32),
        feature_slot=torch.zeros(1, dtype=torch.int32),
    )
    completion = SimpleNamespace(
        records=torch.zeros((2, 1, 20), dtype=torch.int64),
        frame=torch.zeros(1, dtype=torch.int64),
        sequence=torch.zeros(1, dtype=torch.int64),
    )
    published = []
    gen = PreparedVisionGeneration(FakeEncoder(), inputs, state, completion, torch.zeros(1), torch.zeros(1))
    gen.publish = lambda output, count, errors: published.append((output.shape, int(count.item()), int(errors.item())))

    gen()
    assert len(seen) == 1
    assert seen[0][0].shape == (capacity, VISION_PATCH_FEATURES)
    assert isinstance(seen[0][1], VisionMetadata)
    assert published[-1] == ((70, 16), 1, 0)

    # Exceeding position_ids < min(capacity, 10240) must set non-zero error and zero num_patches.
    inputs.vision_position_ids[0, 0] = capacity
    gen()
    assert published[-1][1] == 0 and published[-1][2] != 0


def test_prepare_rank_fails_closed_when_vision_requested_without_tower(monkeypatch, tmp_path):
    import torch

    from hyperflare_recipes.recipes.gemma4 import bootstrap

    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", lambda snapshot: SimpleNamespace(shard_paths=()))
    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        lambda *args, **kwargs: SimpleNamespace(
            vision=None,
            draft=None,
            config=SimpleNamespace(text={"max_position_embeddings": 8192}),
        ),
    )

    with pytest.raises(ValueError, match="27-layer 1152-dim standardized vision tower"):
        bootstrap.prepare_rank(tmp_path, bootstrap.PreparationConfig(draft_checkpoint=None))


def test_unregistered_gemma4_checkpoints_inspect_geometry_vision_and_context(tmp_path):
    from safetensors.torch import save_file
    import torch

    from hyperflare_recipes.recipes.gemma4.recipe import _31B_RANKS, _26B_RANKS, _E4B_RANKS
    from tests.recipes.test_gemma4 import _dense_31b_raw, _e4b_raw, _moe_26b_raw

    supported_vision = {
        "model_type": "gemma4_vision",
        "hidden_size": 1152,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 72,
        "intermediate_size": 4304,
        "num_hidden_layers": 27,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "attention_bias": False,
        "hidden_activation": "gelu_pytorch_tanh",
        "standardize": True,
        "use_clipped_linears": False,
    }
    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))

    def write_checkpoint(name: str, raw: dict) -> Path:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(raw))
        save_file({"w": torch.zeros(1)}, str(directory / "model.safetensors"))
        return directory

    def fit_plan(directory: Path, model):
        return planning.fit(
            model.recipe,
            model.checkpoint,
            (gpu,),
            parameters=resolve_parameters(model, parse_args(["export", str(directory)], recipes=(RECIPE,))),
            reserve_bytes=0,
        )

    # Unregistered 31B with supported vision must not inherit E2B's text-only ranks.
    raw_31b = _dense_31b_raw()
    raw_31b["vision_config"] = supported_vision
    dir_31b = write_checkpoint("custom-31b", raw_31b)
    model_31b = resolve(str(dir_31b))
    assert model_31b.checkpoint.ranks == _31B_RANKS
    assert model_31b.checkpoint.context is None
    assert model_31b.checkpoint.draft_bytes == 939_037_192
    params_31b = resolve_parameters(model_31b, parse_args(["export", str(dir_31b)], recipes=(RECIPE,)))
    assert params_31b.vision is not None and params_31b.vision.language_model_only is False

    # Unregistered 26B without vision keeps 26B KV page costs and defaults to text-only.
    dir_26b = write_checkpoint("custom-26b-text", _moe_26b_raw())
    model_26b = resolve(str(dir_26b))
    assert model_26b.checkpoint.ranks[1].state_row_bytes == _26B_RANKS[1].state_row_bytes
    assert model_26b.checkpoint.ranks[1].page_bytes == _26B_RANKS[1].page_bytes
    assert model_26b.checkpoint.ranks[1].vision_bytes == 0
    assert model_26b.checkpoint.draft_bytes == 839_422_472
    params_26b = resolve_parameters(model_26b, parse_args(["export", str(dir_26b)], recipes=(RECIPE,)))
    assert params_26b.vision is not None and params_26b.vision.language_model_only is True

    # Unregistered E4B preserves max_position_embeddings=131072 context override and E4B ranks.
    dir_e4b = write_checkpoint("custom-e4b", _e4b_raw())
    model_e4b = resolve(str(dir_e4b))
    assert model_e4b.checkpoint.ranks == _E4B_RANKS
    assert model_e4b.checkpoint.context == 131072
    plan_e4b = fit_plan(dir_e4b, model_e4b)
    assert plan_e4b.context == 131072
    assert plan_e4b.language_model_only is True

    # Oversized max_position_embeddings caps to RECIPE.context (262144 -> None override).
    raw_oversized = _e4b_raw()
    raw_oversized["text_config"]["max_position_embeddings"] = 524288
    dir_oversized = write_checkpoint("custom-e4b-oversized", raw_oversized)
    model_oversized = resolve(str(dir_oversized))
    assert model_oversized.checkpoint.context is None
    assert fit_plan(dir_oversized, model_oversized).context == RECIPE.context

    # Unaligned max_position_embeddings floors to a 128-token page boundary.
    raw_unaligned = _e4b_raw()
    raw_unaligned["text_config"]["max_position_embeddings"] = 100000
    dir_unaligned = write_checkpoint("custom-e4b-unaligned", raw_unaligned)
    model_unaligned = resolve(str(dir_unaligned))
    assert model_unaligned.checkpoint.context == 99968
    assert fit_plan(dir_unaligned, model_unaligned).context == 99968

    # Context shorter than one 128-token page is rejected during checkpoint inspection.
    raw_short = _e4b_raw()
    raw_short["text_config"]["max_position_embeddings"] = 64
    dir_short = write_checkpoint("custom-e4b-short", raw_short)
    with pytest.raises(UsageError, match="max_position_embeddings must be at least 128"):
        resolve(str(dir_short))

    # Transformers >= 5.24 per_layer_config normalizes cleanly in RECIPE.inspect_replacement with vision.
    raw_pl = _dense_31b_raw()
    raw_pl["vision_config"] = supported_vision
    text_pl = dict(raw_pl["text_config"])
    text_pl.pop("global_head_dim")
    text_pl.pop("num_global_key_value_heads")
    text_pl["per_layer_config"] = {
        str(idx): {"head_dim": 512, "num_key_value_heads": 4}
        for idx, kind in enumerate(text_pl["layer_types"])
        if kind == "full_attention"
    }
    raw_pl["text_config"] = text_pl
    dir_pl = write_checkpoint("custom-31b-per-layer", raw_pl)
    model_pl = resolve(str(dir_pl))
    assert model_pl.checkpoint.ranks == _31B_RANKS
    params_pl = resolve_parameters(model_pl, parse_args(["export", str(dir_pl)], recipes=(RECIPE,)))
    assert params_pl.vision is not None and params_pl.vision.language_model_only is False

    # Gemma4UnifiedForConditionalGeneration cannot load the vision tower cleanly and resolves as text-only.
    raw_unified = _dense_31b_raw()
    raw_unified["architectures"] = ["Gemma4UnifiedForConditionalGeneration"]
    raw_unified["text_config"] = {**raw_unified["text_config"], "model_type": "gemma4_unified_text"}
    raw_unified["vision_config"] = supported_vision
    dir_unified = write_checkpoint("custom-31b-unified", raw_unified)
    model_unified = resolve(str(dir_unified))
    assert all(cost.vision_bytes == 0 for cost in model_unified.checkpoint.ranks.values())
    params_unified = resolve_parameters(model_unified, parse_args(["export", str(dir_unified)], recipes=(RECIPE,)))
    assert params_unified.vision is not None and params_unified.vision.language_model_only is True


def test_gemma4_vision_planning_accounting_and_replacement_device_bytes(tmp_path):
    from dataclasses import replace

    from hyperflare_recipes.recipes.gemma4.config import (
        VISION_FEATURES,
        VISION_TOWER_BYTES,
        VISION_UPLOAD_BYTES,
        vision_tower_bytes,
    )
    from hyperflare_recipes.recipes.gemma4.recipe import _26B_RANKS, _31B_RANKS
    from hyperflare_recipes.recipes.gemma4.vision_state import VisionInputs
    from tests.recipes.test_gemma4 import _dense_31b_raw

    assert VISION_TOWER_BYTES == 1_139_100_768
    assert VISION_UPLOAD_BYTES >= sum(t.nbytes for t in VisionInputs.allocate("meta").buffers().values())
    for ranks, hidden in ((_26B_RANKS, 2816), (_31B_RANKS, 5376)):
        expected_vision = vision_tower_bytes(hidden) + VISION_UPLOAD_BYTES
        expected_slot = VISION_FEATURES * hidden * 2
        for cost in ranks.values():
            assert cost.vision_bytes == expected_vision
            assert cost.vision_slot_bytes == expected_slot

    def plan_for(alias: str, extra_args: list[str], *, world_size: int = 1):
        model = resolve(alias)
        args = parse_args(["export", model.checkpoint.alias, *extra_args], recipes=(RECIPE,))
        gpus = tuple(
            planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0))
            for i in range(world_size)
        )
        return planning.plan(
            RECIPE,
            model.checkpoint,
            gpus,
            selected=tuple(range(world_size)),
            parameters=resolve_parameters(model, args),
            reserve_bytes=0,
        )

    for alias, world_size, hidden in (
        ("gemma-4-31b-nvfp4", 1, 5376),
        ("gemma-4-31b-nvfp4", 2, 5376),
        ("gemma-4-26b-a4b-nvfp4", 1, 2816),
    ):
        lm_plan = plan_for(alias, ["--language-model-only"], world_size=world_size)
        one_plan = plan_for(alias, ["--image-concurrency", "1"], world_size=world_size)
        vision_plan = plan_for(alias, [], world_size=world_size)
        assert lm_plan.fits and one_plan.fits and vision_plan.fits
        assert (lm_plan.image_concurrency, one_plan.image_concurrency, vision_plan.image_concurrency) == (0, 1, 4)
        assert lm_plan.weights_bytes == one_plan.weights_bytes == vision_plan.weights_bytes
        expected_vision = vision_tower_bytes(hidden) + VISION_UPLOAD_BYTES
        expected_slot = VISION_FEATURES * hidden * 2
        assert one_plan.graph_bytes == lm_plan.graph_bytes + expected_vision + expected_slot
        assert vision_plan.graph_bytes == lm_plan.graph_bytes + expected_vision + 4 * expected_slot
        assert lm_plan.pages > one_plan.pages > vision_plan.pages

    # BF16 KV cache preserves vision_bytes and vision_slot_bytes alongside doubled KV page_bytes.
    bf16_plan = plan_for("gemma-4-31b-nvfp4", ["--kv-cache-dtype", "bf16"], world_size=1)
    assert bf16_plan.fits and bf16_plan.image_concurrency == 4
    expected_31b_vision = vision_tower_bytes(5376) + VISION_UPLOAD_BYTES
    expected_31b_slot = VISION_FEATURES * 5376 * 2
    assert bf16_plan.graph_bytes == (4 << 30) + expected_31b_vision + 4 * expected_31b_slot
    bf16_costs = bf16_plan.parameters.adjust_rank_costs(
        bf16_plan.recipe.costs(1, bf16_plan.parameters.speculation, bf16_plan.checkpoint),
        bf16_plan.parameter_context,
    )
    assert bf16_costs.page_bytes == 10_485_760
    assert bf16_costs.vision_bytes == expected_31b_vision
    assert bf16_costs.vision_slot_bytes == expected_31b_slot

    # Unregistered vision replacements strip the BF16 tower once from device_bytes to match registered checkpoints.
    meta_dir = tmp_path / "meta-31b-vision"
    meta_dir.mkdir()
    raw_31b = _dense_31b_raw(nvfp4=True)
    raw_31b["vision_config"] = {
        "model_type": "gemma4_vision",
        "hidden_size": 1152,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 72,
        "intermediate_size": 4304,
        "num_hidden_layers": 27,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "attention_bias": False,
        "hidden_activation": "gelu_pytorch_tanh",
        "standardize": True,
        "use_clipped_linears": False,
    }
    (meta_dir / "config.json").write_text(json.dumps(raw_31b))
    registered_31b = next(cp for cp in RECIPE.checkpoints if cp.alias == "gemma-4-31b-nvfp4")
    inspected = RECIPE.inspect_replacement(
        meta_dir,
        replace(registered_31b, stored_bytes=32_633_255_032, device_bytes=1),
    )
    assert inspected is not None
    assert inspected.device_bytes == (32_633_255_032 - vision_tower_bytes(5376)) + 939_037_192 == 32_420_805_152
