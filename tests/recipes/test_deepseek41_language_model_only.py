# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for DeepSeek V4.1 --language-model-only separable vision."""

from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch


def test_language_model_only_parameter_validation_and_weights_skip(monkeypatch):
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, ParameterScope, VisionParameters
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import weights as ds_weights
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, _default_parameters
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    assert RECIPE.parameters.vision.separable_encoder is True
    assert _default_parameters().vision.separable_encoder is True

    ctx = ParameterContext(world_size=4, recipe=RECIPE)
    lm_only = replace(
        RECIPE.parameters,
        vision=VisionParameters(separable_encoder=True, language_model_only=True),
    )
    lm_only.validate(ctx)
    cfg = PreparationConfig(parameters=lm_only, devices=(0, 1, 2, 3))
    assert cfg.language_model_only is True
    assert cfg.image_concurrency == 0
    manifest_keys = {(k, s): v for k, s, v in lm_only.manifest_parameters(ctx)}
    assert manifest_keys[("language_model_only", ParameterScope.COMBINE)] is True
    assert manifest_keys[("image_concurrency", ParameterScope.DEPLOYMENT)] == 0

    bad = replace(
        RECIPE.parameters,
        vision=VisionParameters(separable_encoder=True, language_model_only=True, image_concurrency=2),
    )
    with pytest.raises(UsageError, match="--image-concurrency"):
        bad.validate(ctx)

    with pytest.raises(TypeError, match="language_model_only"):
        PreparationConfig(
            parameters=replace(
                RECIPE.parameters,
                vision=VisionParameters(separable_encoder=True, language_model_only=1),  # type: ignore[arg-type]
            ),
            devices=(0, 1, 2, 3),
        )
    with pytest.raises(ValueError, match="--image-concurrency"):
        PreparationConfig(parameters=bad, devices=(0, 1, 2, 3))

    loaded_vision_names = []
    loader_kwargs_seen = []

    class DummyLoader:
        _sources = {
            "embed.weight": None,
            "norm.weight": None,
            "head.weight": None,
            "vision.encoder.weight": None,
            "aligner.proj.weight": None,
            "image_start": None,
        }

        def __init__(self, *args, **kwargs):
            loader_kwargs_seen.append(dict(kwargs))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_tensors(self, names):
            return tuple(torch.zeros((1, 1), dtype=torch.bfloat16) for _ in names)

        def load_padded_tensor(self, name, *, rows):
            return torch.zeros((1, 1), dtype=torch.bfloat16)

        def load_tensor(self, name, *args, **kwargs):
            if name.startswith(("vision.", "aligner.", "image_")):
                loaded_vision_names.append(name)
            return torch.zeros(1, dtype=torch.bfloat16)

    monkeypatch.setattr(
        ds_weights,
        "ModelConfig",
        SimpleNamespace(
            load=lambda *a, **k: SimpleNamespace(
                vision={"hidden_size": 1152},
                layers=0,
                text={"num_hidden_layers": 0, "hidden_size": 5120, "vocab_size": 129280},
                draft=None,
                quantization=None,
            )
        ),
    )
    monkeypatch.setattr(ds_weights, "DeepSeekWeightLoader", DummyLoader)
    dummy_manifest = SimpleNamespace(metadata_path="unused")
    shard = TensorParallelShard(0, 1)

    loaded_lm = ds_weights.ModelWeights.load(
        dummy_manifest, torch.device("cpu"), shard=shard, dspark=False, language_model_only=True,
    )
    assert loaded_lm.vision is None
    assert loaded_vision_names == []
    assert loader_kwargs_seen[-1]["language_model_only"] is True

    loaded_vlm = ds_weights.ModelWeights.load(
        dummy_manifest, torch.device("cpu"), shard=shard, dspark=False, language_model_only=False,
    )
    assert loaded_vlm.vision is not None
    assert sorted(loaded_vision_names) == ["aligner.proj.weight", "image_start", "vision.encoder.weight"]
    assert loader_kwargs_seen[-1]["language_model_only"] is False


def test_deepseek_weight_loader_init_and_selection_skips_vision_and_bias_vl(monkeypatch):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import weights as ds_weights

    all_names = {
        "embed.weight",
        "norm.weight",
        "head.weight",
        "layers.0.attn.wq_a.weight",
        "layers.0.ffn.gate.weight",
        "layers.0.ffn.gate.bias",
        "layers.0.ffn.gate.bias_vl",
        "mtp.0.ffn.gate.bias_vl",
        "vision.encoder.weight",
        "aligner.proj.weight",
        "image_start",
    }
    selected_during_super_init = {}

    def fake_super_init(self, manifest, device, *, progress=None, prefixes=None, **_kw):
        self.manifest = manifest
        self.device = device
        self.prefixes = prefixes
        selected_during_super_init[self.language_model_only] = self._selected_names()

    monkeypatch.setattr(ds_weights.BlockFP8WeightLoader, "__init__", fake_super_init)
    monkeypatch.setattr(ds_weights.BlockFP8WeightLoader, "_selected_names", lambda self: set(self.manifest.tensors))
    monkeypatch.setattr(
        ds_weights,
        "ModelConfig",
        SimpleNamespace(load=lambda _p: SimpleNamespace(text={}, vision={"hidden_size": 1152})),
    )

    manifest = SimpleNamespace(tensors=all_names, metadata_path="unused")
    shard = TensorParallelShard(0, 1)

    lm_loader = ds_weights.DeepSeekWeightLoader(
        manifest,
        torch.device("cpu"),
        shard=shard,
        dspark=True,
        trellismx_source=None,
        language_model_only=True,
    )
    assert lm_loader.language_model_only is True
    lm_selected = selected_during_super_init[True]
    assert "vision.encoder.weight" not in lm_selected
    assert "aligner.proj.weight" not in lm_selected
    assert "image_start" not in lm_selected
    assert "layers.0.ffn.gate.bias_vl" not in lm_selected
    assert "mtp.0.ffn.gate.bias_vl" not in lm_selected
    assert "layers.0.ffn.gate.bias" in lm_selected

    vlm_loader = ds_weights.DeepSeekWeightLoader(
        manifest,
        torch.device("cpu"),
        shard=shard,
        dspark=True,
        trellismx_source=None,
        language_model_only=False,
    )
    assert vlm_loader.language_model_only is False
    vlm_selected = selected_during_super_init[False]
    assert {
        "vision.encoder.weight",
        "aligner.proj.weight",
        "image_start",
        "layers.0.ffn.gate.bias_vl",
        "mtp.0.ffn.gate.bias_vl",
    } <= vlm_selected


def test_deepseek_weight_loader_load_layer_omits_image_bias_in_lm_only():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import weights as ds_weights

    def run_load_layer(language_model_only: bool):
        loaded_tensors = []
        loader = object.__new__(ds_weights.DeepSeekWeightLoader)
        loader.dspark = False
        loader.language_model_only = language_model_only
        loader.trellismx_source = None
        loader.tiered_packer = None
        loader.share_expert_slabs = False
        loader.expert_scale_compression = None
        loader.lcm_shards = None
        loader.engram_full_projection = False
        loader.shard = TensorParallelShard(0, 1)
        loader.device = torch.device("cpu")
        loader.config = SimpleNamespace(
            vision={"hidden_size": 1152},
            text={
                "num_attention_heads": 64,
                "head_dim": 512,
                "o_groups": 8,
                "o_lora_rank": 1024,
                "moe_intermediate_size": 2048,
                "n_routed_experts": 2,
                "engram_layer_ids": (),
                "first_k_dense_replace": 0,
                "yoco_layer_ids": (),
                "kv_source_layer_ids": (),
                "index_source_layer_ids": (),
                "index_layer_ids": (),
                "compressed_layer_ids": (),
                "candidate_source_layer_id": 99,
            },
            has_index=lambda _i: False,
            compression_ratio=lambda _i: 0,
            shared_kv_source=lambda _i: None,
        )
        loader._sources = {}
        loader.load_linear_group = lambda *a, **kw: torch.zeros((1, 1))
        loader.load_attention_output = lambda *a, **kw: torch.zeros((1, 1))
        loader.load_padded_tensor = lambda *a, **kw: torch.zeros((1,))
        loader.load_experts = lambda *a, **kw: torch.zeros((1,))
        loader.load_linear = lambda *a, **kw: torch.zeros((1, 1))

        def record_tensor(name, *args, **kwargs):
            loaded_tensors.append(name)
            return torch.zeros((1,))

        loader.load_tensor = record_tensor
        layer = loader.load_layer(0)
        return layer, loaded_tensors

    lm_layer, lm_names = run_load_layer(True)
    assert lm_layer.experts.vision_correction is None
    assert "layers.0.ffn.gate.bias_vl" not in lm_names

    vlm_layer, vlm_names = run_load_layer(False)
    assert vlm_layer.experts.vision_correction is not None
    assert "layers.0.ffn.gate.bias_vl" in vlm_names


def test_dfly2_weights_load_skips_bias_vl_in_lm_only(monkeypatch):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import dfly2_weights as ds_dfly2

    def run_load(language_model_only: bool):
        loaded_names = []

        class FakeDirectLoader:
            def __init__(self, manifest, device, **_kw):
                self._sources = {"model.layers.0.ffn.gate.bias_vl": object()}
                self.device = device

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def load_tensor(self, name, *args, **kwargs):
                loaded_names.append(name)
                if name.endswith(("w1.weight", "w2.weight", "w3.weight", "wq_a.weight", "wkv.weight", "wq_b.weight", "wo_a.weight", "wo_b.weight", "eh_proj.weight")):
                    return torch.zeros((4, 4), dtype=torch.bfloat16)
                return torch.zeros((4,), dtype=torch.bfloat16)

            def load_mxfp4_experts(self, *args, **kwargs):
                return SimpleNamespace(tag="experts")

        monkeypatch.setattr(ds_dfly2, "inspect_indexed_checkpoint", lambda _s: SimpleNamespace())
        monkeypatch.setattr(ds_dfly2, "DirectWeightLoader", FakeDirectLoader)
        monkeypatch.setattr(ds_dfly2, "_slice_padded_2d", lambda _l, _n, **_kw: torch.zeros((4, 4), dtype=torch.bfloat16))
        monkeypatch.setattr(ds_dfly2, "_slice_padded_2d_f32", lambda _l, _n, **_kw: torch.zeros((4, 4), dtype=torch.float32))
        monkeypatch.setattr(ds_dfly2, "_slice_padded_1d", lambda _l, _n, **_kw: torch.zeros((4,), dtype=torch.bfloat16))
        monkeypatch.setattr(ds_dfly2, "allocated_tensor_bytes", lambda _d: 0)
        monkeypatch.setattr(ds_dfly2, "persistent_empty", lambda shape, dtype, device: torch.zeros(shape, dtype=dtype, device=device))

        cfg = SimpleNamespace(
            vision={"hidden_size": 1152},
            text={
                "hidden_size": 64,
                "o_groups": 1,
                "num_attention_heads": 4,
                "head_dim": 16,
                "o_lora_rank": 16,
                "q_lora_rank": 16,
                "moe_intermediate_size": 32,
                "swiglu_limit": 7.0,
            },
            draft=SimpleNamespace(layers=1, experts=2, correction_intermediate=128),
        )
        loaded = ds_dfly2.DFly2Weights.load(
            "unused",
            cfg,
            torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            target_head=torch.zeros((4, 4), dtype=torch.bfloat16),
            language_model_only=language_model_only,
        )
        return loaded, loaded_names

    lm_weights, lm_names = run_load(True)
    assert lm_weights.layers[0].experts.vision_correction is None
    assert "model.layers.0.ffn.gate.bias_vl" not in lm_names

    vlm_weights, vlm_names = run_load(False)
    assert vlm_weights.layers[0].experts.vision_correction is not None
    assert "model.layers.0.ffn.gate.bias_vl" in vlm_names


def test_language_model_only_sm103_single_gpu_rejected_and_multi_gpu_allowed():
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, VisionParameters
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from hyperflare_recipes.recipes.deepseek41.sm103 import SM103Config

    lm_only = replace(
        RECIPE.parameters,
        vision=VisionParameters(separable_encoder=True, language_model_only=True),
        expert_scale_compression=replace(RECIPE.parameters.expert_scale_compression, encoding=None),
    )
    sm103_gpu = SimpleNamespace(capability=(10, 3), memory_bytes=200 << 30, name="SM103")

    # Single-GPU SM103 reference preparation is rejected fail-closed.
    sm103_tp1_ctx = ParameterContext(world_size=1, recipe=RECIPE, gpus=(sm103_gpu,))
    with pytest.raises(UsageError, match="SM103.*--language-model-only"):
        lm_only.validate(sm103_tp1_ctx)

    sm103_cfg = object.__new__(SM103Config)
    with pytest.raises(ValueError, match="SM103.*--language-model-only"):
        ds_bootstrap.PreparationConfig(
            parameters=lm_only,
            devices=(0,),
            sm103=sm103_cfg,
            kernel_cache="/tmp/unused",
        )

    # Multi-GPU SM103 Flash TP preparation (config.sm103 is None) is admitted.
    sm103_tp4_ctx = ParameterContext(world_size=4, recipe=RECIPE, gpus=(sm103_gpu,) * 4)
    lm_only.validate(sm103_tp4_ctx)
    tp4_cfg = ds_bootstrap.PreparationConfig(parameters=lm_only, devices=(0, 1, 2, 3))
    assert tp4_cfg.sm103 is None
    assert tp4_cfg.language_model_only is True


def test_prepare_rank_wiring_helpers_and_forwarding(tmp_path, monkeypatch):
    from ignition.parameters import VisionParameters
    from ignition.preparation.rebuild_manifest import rebuild_weights_metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.deepseek41 import dfly2_weights as ds_dfly2
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from hyperflare_recipes.recipes.deepseek41.weights import ModelWeights

    # 1. Production _weight_declaration_components + declare_weights omits vision views when None.
    base_weights = ModelWeights(
        config=SimpleNamespace(),
        shard=TensorParallelShard(0, 1),
        embedding=torch.zeros((2, 2), dtype=torch.bfloat16),
        norm=torch.zeros((2,), dtype=torch.bfloat16),
        head=torch.zeros((2, 2), dtype=torch.bfloat16),
        layers=(),
        draft=None,
        allocated_bytes=0,
        vision=None,
    )
    lm_components = ds_bootstrap._weight_declaration_components(base_weights)
    assert "vision" not in lm_components
    lm_catalog = rebuild_weights_metadata(ds_bootstrap.declare_weights(base_weights, components=lm_components))
    assert not lm_catalog["unavailable"]
    assert not any("vision" in entry["name"] for entry in lm_catalog["tensors"])

    vlm_weights = replace(base_weights, vision={"vision.encoder.weight": torch.zeros((2, 2), dtype=torch.bfloat16)})
    vlm_components = ds_bootstrap._weight_declaration_components(vlm_weights)
    assert "vision" in vlm_components
    vlm_catalog = rebuild_weights_metadata(ds_bootstrap.declare_weights(vlm_weights, components=vlm_components))
    assert not vlm_catalog["unavailable"]
    assert any("vision.encoder.weight" in entry["name"] for entry in vlm_catalog["tensors"])

    # 2. Production _build_tuning_payload separates language_model_only identities.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    manifest = SimpleNamespace(
        metadata_path=tmp_path,
        snapshot=tmp_path,
        shards=(SimpleNamespace(header_sha256="abc123"),),
    )
    shard = TensorParallelShard(0, 4)
    lm_params = replace(RECIPE.parameters, vision=VisionParameters(separable_encoder=True, language_model_only=True))
    lm_cfg = ds_bootstrap.PreparationConfig(parameters=lm_params, devices=(0, 1, 2, 3))
    vlm_cfg = ds_bootstrap.PreparationConfig(parameters=RECIPE.parameters, devices=(0, 1, 2, 3))

    lm_payload = ds_bootstrap._build_tuning_payload(tmp_path, manifest, shard, lm_cfg)
    vlm_payload = ds_bootstrap._build_tuning_payload(tmp_path, manifest, shard, vlm_cfg)
    assert lm_payload["language_model_only"] is True
    assert "language_model_only" not in vlm_payload
    assert (
        hashlib.sha256(json.dumps(lm_payload, sort_keys=True).encode()).hexdigest()
        != hashlib.sha256(json.dumps(vlm_payload, sort_keys=True).encode()).hexdigest()
    )

    # 3. Production prepare_rank forwards config.language_model_only to ModelWeights.load & DFly2Weights.load.
    class _StopAfterLoads(RuntimeError):
        pass

    seen_model_kwargs = {}
    seen_dfly_kwargs = {}

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _FakeModelCfg:
        text: dict
        draft_override: object = None

    def fake_model_load(*args, **kwargs):
        seen_model_kwargs.update(kwargs)
        return SimpleNamespace(
            config=_FakeModelCfg(text={"hidden_size": 5120}),
            head=torch.zeros((2, 2), dtype=torch.bfloat16),
            vision=None,
            replicated_attention=None,
        )

    def fake_dfly_load(*args, **kwargs):
        seen_dfly_kwargs.update(kwargs)
        raise _StopAfterLoads()

    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(ds_bootstrap, "inspect_indexed_checkpoint", lambda _p: manifest)
    monkeypatch.setattr(
        "hyperflare_recipes.components.model.validate_max_position_embeddings",
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.deepseek41.trellismx.resolve_trellismx_source",
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        "hyperflare_recipes.components.tiered_moe_offload.TieredMoeAttachment.configure",
        lambda *a, **kw: SimpleNamespace(packer=None, shares_resident_slabs=False),
    )
    monkeypatch.setattr(ds_bootstrap.ModelWeights, "load", staticmethod(fake_model_load))
    monkeypatch.setattr(
        "hyperflare_recipes.components.draft_snapshot.resolve_draft_snapshot",
        lambda *a, **kw: tmp_path,
    )
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.deepseek41.config.DFly2Config.load",
        staticmethod(lambda *a, **kw: SimpleNamespace(layers=1)),
    )
    monkeypatch.setattr(ds_dfly2.DFly2Weights, "load", staticmethod(fake_dfly_load))

    dfly_params = replace(
        lm_params,
        speculation=replace(RECIPE.parameters.speculation, method="dfly2", draft_tokens=5),
        vocabulary_parallel_sampling=True,
        draft_quantization=replace(RECIPE.parameters.draft_quantization, markov_head_quantization=None),
    )
    dfly_cfg = ds_bootstrap.PreparationConfig(
        parameters=dfly_params,
        devices=(0, 1, 2, 3),
        draft_checkpoint=str(tmp_path),
    )
    fake_storage = SimpleNamespace(transient=lambda: nullcontext())
    with pytest.raises(_StopAfterLoads):
        ds_bootstrap.prepare_rank(tmp_path, dfly_cfg, rank=0, group=None, core_storage=fake_storage)

    assert seen_model_kwargs["language_model_only"] is True
    assert seen_dfly_kwargs["language_model_only"] is True
