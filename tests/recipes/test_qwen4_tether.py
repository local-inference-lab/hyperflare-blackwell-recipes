# SPDX-License-Identifier: Apache-2.0

"""Qwen4 Tether planning, snapshot layout, and checkpoint compatibility."""

from dataclasses import replace

import pytest

from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.registry import ResolvedModel
from hyperflare_recipes.components.tether_geometry import TetherConfig
from hyperflare_recipes.recipes import recipes
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY as G
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE as RECIPE
from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout


def config(**overrides):
    raw = dict(model_type="qwen4_tether", tether_version=4, hidden_size=2048, hc_count=4,
               vocab_size=248320, d_draft=2048, intermediate_size=4096, num_draft_layers=5,
               self_num_heads=16, self_head_dim=128, use_gdn_state_readout=True,
               target_kv_layer_ids=[11, 19, 27, 35, 39], target_gdn_layer_ids=[10, 18, 26, 34, 38],
               use_trilinear_selector=True, use_dynamic_conv=True, use_ple_ngram=True)
    raw.update(overrides)
    return TetherConfig.from_dict(raw, target_hidden=G.hidden_size, target_vocabulary=G.vocab_size,
        target_hc_count=G.hc_count, target_qsa_layers=G.qsa_layers, target_gdn_layers=G.gdn_layers,
        target_kv_heads=G.num_key_value_heads, target_head_dim=G.head_dim,
        target_gdn_k_heads=G.linear_num_key_heads, target_gdn_v_heads=G.linear_num_value_heads)


def test_tether_layout():
    layout = HybridStateLayout.build(speculative_tokens=7, world_size=1, draft_config=config(), geometry=G)
    assert layout.row_bytes == RECIPE.speculative_methods["tether"].ranks[1].state_row_bytes
    assert layout.region("target_residual").nbytes == 16384
    assert all(r.name != "target_residual_position" for r in layout.regions)
    assert layout.rotary_region == "rope_delta"
    assert G.valid_vocab_size == 248077 < G.vocab_size
    assert layout.draft_ring_capacity == 0
    assert not any(r.name.startswith("draft") for r in layout.regions)


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_tether_vision_costs_match_target(world_size):
    tether = RECIPE.speculative_methods["tether"].ranks[world_size]
    target = RECIPE.plain_ranks[world_size]
    assert tether.vision_bytes == target.vision_bytes
    assert tether.vision_slot_bytes == target.vision_slot_bytes


@pytest.mark.parametrize("bad", [
    dict(hc_count=1), dict(vocab_size=248077), dict(target_kv_layer_ids=[10, 19, 27, 35, 39]),
    dict(target_gdn_layer_ids=[11, 18, 26, 34, 38]), dict(conv_kernel_size=3),
    dict(target_gdn_num_v_heads=16), dict(target_num_kv_heads=1), dict(kv_sink_tokens=1024),
    dict(use_trilinear_selector=False), dict(rotary_dim=63), dict(use_anchor_residual=True),
])
def test_tether_incompatible_checkpoint(bad):
    with pytest.raises(ValueError):
        config(**bad)


@pytest.mark.parametrize("option, module", [
    ("use_gdn_state_readout", "gdn_attn"),
    ("use_dynamic_conv", "attention_conv"),
    ("use_dynamic_conv", "mlp_conv"),
])
def test_tether_rejects_weights_for_disabled_layers(option, module):
    from types import SimpleNamespace

    from hyperflare_recipes.components.tether_weights import validate_tether_metadata

    manifest = SimpleNamespace(tensors={f"layers.1.{module}.weight": None})
    with pytest.raises(ValueError, match=option):
        validate_tether_metadata(manifest, config(**{option: False}))


def test_tether_ple_lookup_planes():
    import torch

    from hyperflare_recipes.recipes.qwen38.tether import _tether_lookup_planes

    weight = torch.empty(16, 128, dtype=torch.uint8)
    scales = torch.empty(16, 16, dtype=torch.uint8)
    scale = torch.ones(1)
    fp8, nvfp4 = "fp8_e4m3_per_tensor", "nvfp4_group16"
    w, s, s2 = _tether_lookup_planes(fp8, weight, None, scale)
    assert w.dtype == torch.float8_e4m3fn and w.data_ptr() == weight.data_ptr()
    assert s is scale and s2 is None
    w, s, s2 = _tether_lookup_planes(nvfp4, weight, scales, scale)
    assert w is weight and s2 is scale
    assert s.dtype == torch.float8_e4m3fn and s.data_ptr() == scales.data_ptr()
    for mode, group, gain in ((fp8, scales, scale), (fp8, None, None),
                              (nvfp4, None, scale), (nvfp4, scales, None), ("unknown", None, scale)):
        with pytest.raises(ValueError, match="lookup planes"):
            _tether_lookup_planes(mode, weight, group, gain)


def test_tether_cli(tmp_path):
    import torch
    from safetensors.torch import save_file

    (tmp_path / "config.json").write_text("{}")
    save_file({"enorm.weight": torch.zeros(2048, dtype=torch.bfloat16)}, tmp_path / "model.safetensors")
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0], None)
    args = parse_args(["export", "qwen4-35b-a3b", "--speculative-method", "tether",
                       "--draft-checkpoint", str(tmp_path), "--tether-ple", "--draft-projection-quantization",
                       "nvfp4", "--draft-head-quantization", "nvfp4", "--native-dense-activations",
                       "--prompt-logprobs"],
                      recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    ctx = ParameterContext(recipe=RECIPE, checkpoint=model.checkpoint, root=params, defaults=RECIPE.parameters)
    assert params.filter_world_sizes((1, 2, 4), ctx) == (1,)
    assert params.native_dense_activations.enabled
    assert params.tether_ple and params.draft_projection_quantization == "nvfp4"
    assert params.speculation.method == "tether"
    assert "--tether-ple" in params.reproduction_args(ctx)
    with pytest.raises(UsageError, match="draft-checkpoint"):
        replace(params, draft_checkpoint=None).validate(ctx)
    with pytest.raises(UsageError, match="one GPU"):
        params.validate(replace(ctx, world_size=2))
    with pytest.raises(UsageError, match="Tether draft options"):
        replace(params, speculation=replace(params.speculation, method="dflash2")).validate(ctx)


def test_tether_kv_split_schedule():
    from hyperflare_recipes.components.tether import _tether_kv_splits

    batches = (1, 2, 4, 6, 8, 16)
    assert [_tether_kv_splits(b, 1024, 7, (12, 1)) for b in batches] == [16, 16, 8, 8, 8, 1]
    assert [_tether_kv_splits(b, 1024, 7, (12, 0)) for b in batches] == [4, 4, 4, 1, 1, 1]
    assert _tether_kv_splits(1, 1024, 3, (12, 1)) == 4
    for window in range(32, 2049, 32):
        for b in batches:
            assert window % (32 * _tether_kv_splits(b, window, 7, (12, 1))) == 0


def test_tether_identity_tracks_checkpoint_bytes_and_ple(tmp_path):
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file

    from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity, _tether_identity

    manifest = SimpleNamespace(geometry=G, headers_sha256="target", metadata_sha256={"config.json": "config"})
    draft = config()
    params = replace(RECIPE.parameters, draft_checkpoint=str(tmp_path),
                     speculation=replace(RECIPE.parameters.speculation, method="tether"))
    cfg = PreparationConfig(parameters=params, geometry=G, draft_snapshot=tmp_path, snapshot_budget_bytes=256 << 20)
    weights = tmp_path / "model.safetensors"
    save_file({"enorm.weight": torch.zeros(2048, dtype=torch.bfloat16)}, weights)
    before = _identity(manifest, config=cfg, draft_config=draft)
    assert before == _identity(manifest, config=cfg, draft_config=draft)
    with_ple = replace(cfg, parameters=replace(params, tether_ple=True))
    projection = replace(cfg, parameters=replace(params, draft_projection_quantization="nvfp4"))
    namespace = _tether_identity(cfg, draft)
    assert namespace == _tether_identity(cfg, draft)
    for variant in (with_ple, projection):
        assert before != _identity(manifest, config=variant, draft_config=draft)
        assert namespace != _tether_identity(variant, draft)
    assert namespace != _tether_identity(cfg, config(use_ple_ngram=False))
    save_file({"enorm.weight": torch.ones(2048, dtype=torch.bfloat16)}, weights)
    assert before != _identity(manifest, config=cfg, draft_config=draft)
    assert namespace != _tether_identity(cfg, draft)


def test_tether_native_head_accounting_and_incomplete_snapshot(tmp_path):
    checkpoint = replace(RECIPE.checkpoints[0], mxfp8_lm_head=True)
    shared = replace(RECIPE.parameters, draft_checkpoint=str(tmp_path),
                     speculation=replace(RECIPE.parameters.speculation, method="tether"))
    separate = replace(shared, draft_quantization=replace(shared.draft_quantization, draft_head_quantization="nvfp4"))
    ctx = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, root=separate, defaults=RECIPE.parameters,
                           gpus=(), world_size=1)
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(UsageError, match="model.safetensors"):
        separate.validate(ctx)
    (tmp_path / "model.safetensors").touch()
    separate.validate(ctx)
    assert RECIPE.weights_bytes(checkpoint, 1, separate) == RECIPE.weights_bytes(checkpoint, 1, shared) + 286_064_644
    with pytest.raises(UsageError, match="choose one Tether projection"):
        replace(separate, draft_projection_quantization="nvfp4",
                online_mxfp8=replace(separate.online_mxfp8, enabled=True)).validate(ctx)


@pytest.mark.parametrize("fp8, bytes_per_token", [(False, 1280), (True, 2176)])
@pytest.mark.parametrize("slots, chunk, packed, rows", [
    (32, 4096, True, 4096),
    (2, 64, True, 64),
    (32, 64, True, 128),
    (32, 64, False, 128),
])
def test_tether_ple_staging_cost(tmp_path, fp8, bytes_per_token, slots, chunk, packed, rows):
    from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig

    checkpoint = replace(RECIPE.checkpoints[0], fp8_ple=fp8)
    base = RECIPE.parameters
    spec = replace(base.speculation, method="tether", draft_tokens=7, packed_verification=packed)
    off = replace(base, max_concurrency=slots, prefill_chunk=chunk, speculation=spec)
    on = replace(off, tether_ple=True)
    config = PreparationConfig(parameters=on, geometry=G, draft_snapshot=tmp_path)
    assert config.token_capacity == rows
    expected = rows * bytes_per_token
    assert RECIPE.weights_bytes(checkpoint, 1, on) - RECIPE.weights_bytes(checkpoint, 1, off) == expected


def test_tether_projection_precision():
    import torch
    from b12x.gemm.blockscaled import NVFP4LinearWeight
    from hyperflare_recipes.components.tether import _tether_activation_mode

    weight = NVFP4LinearWeight(torch.zeros((128, 128), dtype=torch.uint8),
        torch.zeros(2048, dtype=torch.float8_e4m3fn), torch.ones(1), "multiplier", 256, 128)
    calibrated = replace(weight, activation_global_scale=torch.ones(1))
    assert _tether_activation_mode(weight) == "a16"
    assert _tether_activation_mode(calibrated, weight) == "a16"
    assert _tether_activation_mode(weight, calibrated) == "a16"
    assert _tether_activation_mode(calibrated) == "auto"
    assert _tether_activation_mode(torch.empty((128, 256), dtype=torch.bfloat16)) == "auto"


def test_qwen4_dflash2_preparation(tmp_path):
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
    from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.qwen38.draft_config import QWEN4_35B_EXPECTED

    raw = dict(model_type="qwen3", architectures=["DFlash2DraftModel"], hidden_act="silu",
               dtype="bfloat16", attention_bias=False, attention_dropout=0., tie_word_embeddings=False,
               use_sliding_window=True, layer_types=["sliding_attention"] * 5) | QWEN4_35B_EXPECTED
    dflash = DFlash2Config.from_dict(raw, target_hidden=G.hidden_size, target_vocabulary=G.vocab_size,
                                    target_layers=G.num_hidden_layers, expected=QWEN4_35B_EXPECTED)
    layout = HybridStateLayout.build(speculative_tokens=7, world_size=1, draft_config=dflash, geometry=G)
    assert layout.row_bytes == RECIPE.speculative_methods["dflash2"].ranks[1].state_row_bytes == 74_087_168
    assert all(r.name != "target_residual" for r in layout.regions)
    base = RECIPE.parameters
    params = replace(base, speculation=replace(base.speculation, method="dflash2"))
    config = PreparationConfig(parameters=params, geometry=G, draft_snapshot=tmp_path,
                               snapshot_budget_bytes=layout.row_bytes)
    assert config.speculative_method == "dflash2"
    with pytest.raises(ValueError, match="at least one state row"):
        replace(config, snapshot_budget_bytes=layout.row_bytes - 1)

    native = replace(RECIPE.checkpoints[0], mxfp8_lm_head=True)
    ctx = ParameterContext(recipe=RECIPE, checkpoint=native, root=params, defaults=base, gpus=(), world_size=1)
    params.validate(ctx)
    separate_nvfp4 = replace(params, draft_quantization=replace(params.draft_quantization, draft_head_quantization="nvfp4"))
    separate_nvfp4.validate(replace(ctx, root=separate_nvfp4))
    assert RECIPE.weights_bytes(native, 1, separate_nvfp4) == RECIPE.weights_bytes(native, 1, params) + 286_064_644
    separate_mxfp8 = replace(params, draft_quantization=replace(params.draft_quantization, draft_head_quantization="mxfp8"))
    with pytest.raises(UsageError, match="already MXFP8"):
        separate_mxfp8.validate(replace(ctx, root=separate_mxfp8))
