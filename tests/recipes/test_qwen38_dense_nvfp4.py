# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dense Qwen target KV budgets, checkpoint bytes and b12x reader admission."""

from dataclasses import replace
import json

import pytest
import torch
from b12x.attention import paged_kv_write
from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.preparation.contract import CodecEncoding

from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.qwen38_dense import bootstrap, contract, draft_config
from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig
from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool, page_bytes
from hyperflare_recipes.recipes.qwen38_dense.recipe import RECIPE
from tests.recipes.test_qwen38_dense_dflash import DRAFT_CONFIG
from tests.recipes.test_qwen38_dense_text_only import RECORDED_IDENTITY_INPUTS


@pytest.fixture
def model():
    text = dict(hidden_size=5120, vocab_size=248320, num_hidden_layers=64,
                num_attention_heads=24, num_key_value_heads=4, head_dim=256,
                layer_types=["linear_attention"] * 3 + ["full_attention"])
    text["layer_types"] *= 16
    target = ModelConfig(text, {})
    return replace(target, draft=draft_config.from_dict(DRAFT_CONFIG, target))


def _plan(alias, *flags, capability=(12, 0)):
    resolved = resolve(alias)
    args = parse_args(["export", alias, "--gpus", "0", *flags], recipes=recipes())
    parameters = preparation.resolve_parameters(resolved, args)
    gpu = planning.Gpu(0, "GPU", "GPU-0", 96 << 30, 95 << 30, capability)
    return planning.plan(RECIPE, resolved.checkpoint, (gpu,), selected=(0,), parameters=parameters)


@pytest.mark.parametrize("alias", ["qwen3.8-27b", "qwen3.8-27b-qad"])
@pytest.mark.parametrize("drafting", [False, True])
@pytest.mark.parametrize("vision", [False, True])
def test_export_budget_matches_target_planes_and_saved_row(model, alias, drafting, vision):
    flags = [] if drafting else ["--no-mtp"]
    if not vision:
        flags.append("--language-model-only")
    plain = _plan(alias, *flags)
    packed = _plan(alias, *flags, "--kv-cache-dtype", "nvfp4")
    assert plain.costs.page_bytes == page_bytes(model) == 4_194_304
    assert packed.weights_bytes == plain.weights_bytes
    assert packed.pages == (packed.supply_bytes - packed.fixed_bytes) // packed.costs.page_bytes
    assert packed.pages > plain.pages
    # The planner reserves the maximum verification width even at a smaller draft depth.
    for width in (8, 16) if drafting else (1,):
        options = dict(mtp=drafting, verification_width=width, rotary_offset=vision)
        fp8_pool = ContinuationPool.for_model(model, 2, 2, "meta", **options)
        target = replace(model, kv_cache_dtype="nvfp4")
        pool = ContinuationPool.for_model(target, 2, 2, "meta", **options)
        payload = sum(page[0].nbytes for page in pool.pages.values())
        assert payload == packed.costs.page_bytes == page_bytes(target) == 4_194_304 * 9 // 16
        assert fp8_pool.layout.row_bytes - pool.layout.row_bytes == plain.costs.state_row_bytes - packed.costs.state_row_bytes == 1_835_008
        if width != 8:
            assert packed.costs.state_row_bytes == pool.layout.row_bytes
        assert pool.layout.rotary_region == fp8_pool.layout.rotary_region
        for field in fp8_pool.layout.regions:
            if field.name not in fp8_pool.pages:
                saved = pool.layout.region(field.name)
                assert (saved.shape, saved.dtype) == (field.shape, field.dtype)
        if drafting:
            assert pool.region("draft0.key").dtype == torch.float8_e4m3fn


def test_only_packed_precision_changes_reproduction_manifest_and_tuning_identity():
    plain, explicit, packed = (_plan("qwen3.8-27b", *flags) for flags in (
        (), ("--kv-cache-dtype", "fp8"), ("--kv-cache-dtype", "nvfp4")))
    defaults = plain.parameters.manifest_parameters(plain.parameter_context)
    assert explicit.parameters.manifest_parameters(explicit.parameter_context) == defaults
    assert all(key != "kv_cache_dtype" for key, _, _ in defaults)
    assert "--kv-cache-dtype" not in explicit.parameters.reproduction_args(explicit.parameter_context)
    args = packed.parameters.reproduction_args(packed.parameter_context)
    assert args[args.index("--kv-cache-dtype") + 1] == "nvfp4"
    manifest = packed.parameters.manifest_parameters(packed.parameter_context)
    assert [(scope.value, value) for key, scope, value in manifest if key == "kv_cache_dtype"] == [
        ("PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "nvfp4")]
    assert [item for item in manifest if item[0] != "kv_cache_dtype"] == defaults
    identity = bootstrap.session_identity(**RECORDED_IDENTITY_INPUTS)
    assert bootstrap.session_identity(**RECORDED_IDENTITY_INPUTS, kv_cache_dtype="fp8") == identity
    assert bootstrap.session_identity(**RECORDED_IDENTITY_INPUTS, kv_cache_dtype="nvfp4") != identity


def test_packed_pages_and_partial_pages_use_the_same_opaque_bytes(model):
    target = replace(model, text={**model.text, "layer_types": ["full_attention"]}, kv_cache_dtype="nvfp4")
    pool = ContinuationPool.for_model(target, 2, 3, "cpu")
    buffers = {}
    cache = contract.prepare({}, buffers, pool, vocabulary=target.vocabulary)["cache"]
    fields = cache["codec_layout"]["fields"]
    pages = {f["buffer"]: f for f in fields if f["buffer"].startswith("cache.")}
    tails = {f["offset"]: f for f in fields if f["buffer"] == "state_pool"}
    views = pool.attention(0, target)
    assert len({view.data_ptr() for view in views}) == 4
    for (name, storage), view, width in zip(pool.partial_pages(), views, (128, 16, 128, 16), strict=True):
        region = pool.layout.region(name)
        full, tail = pages["cache." + name], tails[region.offset]
        assert full["encoding"] == tail["encoding"] == CodecEncoding.BYTES
        assert full["length"] == tail["length"] == region.nbytes == 128 * 4 * width
        assert view.shape == (3, 128, 4, width) and view.dtype == torch.uint8
        assert view.data_ptr() == storage.data_ptr() == buffers["cache." + name].data_ptr()
        paged_kv_write.check_layout(name, view, device=view.device, rank=4, align=8)
        # Cross the 128-channel tile boundary inside a head, not into its neighbour.
        view[1, 3, 2, width // 2 - 1:width // 2 + 1] = 17
        offset = (3 * 4 + 2) * width + width // 2
        assert storage[1, offset - 2:offset + 2].tolist() == [0, 17, 17, 0]
        view[1, 127, 3, -1] = 255
        assert storage[1, -1] == 255 and storage[2, 0] == 0


def test_checkpoint_precision_disambiguates_equal_width_fields():
    encode = contract.checkpoint_encoding
    for prefix in ("layer3", "cache.layer3"):
        for field in ("key", "value"):
            name = f"{prefix}.{field}"
            assert encode(name, torch.uint8, (65_536,)) == CodecEncoding.FP8_PAGE_512
            assert encode(name, torch.uint8, (65_536,), kv_cache_dtype="nvfp4") == CodecEncoding.BYTES
    assert encode("layer0.recurrent", torch.float32, (48, 128, 128), kv_cache_dtype="nvfp4") == CodecEncoding.FLOAT32_MATRIX_128
    assert encode("draft0.key", torch.float8_e4m3fn, (2048, 8, 128), kv_cache_dtype="nvfp4") == CodecEncoding.BYTES
    with pytest.raises(ValueError, match="unsupported kv_cache_dtype"):
        encode("layer3.key", torch.uint8, (65_536,), kv_cache_dtype="int4")


@pytest.mark.parametrize("dtype,dim,heads,error", [
    ("int4", 256, 4, "unsupported kv_cache_dtype"),
    ("fp8", 256, 4, "precision"),
    ("nvfp4", 128, 4, "head_dim=256"),
    ("nvfp4", 256, 2, "head count"),
])
def test_attention_rejects_incompatible_page_views(model, dtype, dim, heads, error):
    target = replace(model, kv_cache_dtype="nvfp4")
    pool = ContinuationPool.for_model(target, 2, 3, "meta")
    other = replace(target, kv_cache_dtype=dtype, text=dict(target.text, head_dim=dim, num_key_value_heads=heads))
    with pytest.raises(ValueError, match=error):
        pool.attention(3, other)
    if dim != 256 or dtype == "int4":
        with pytest.raises(ValueError, match=error):
            page_bytes(other)


def test_online_mxfp8_mixed_and_packed_catalogs_admit_nvfp4_readers(model):
    plan = _plan("qwen3.8-27b-qad", "--kv-cache-dtype", "nvfp4", "--online-mxfp8",
                 "--language-model-only", "--no-mtp", "--mixed-prefill", "--packed-prefill")
    config = bootstrap.PreparationConfig(parameters=plan.parameters)
    assert config.online_mxfp8 and config.kv_cache_dtype == "nvfp4"
    assert config.mixed_shapes and config.packed_prefill_shapes
    for capacity in (config.prefill_chunk_size, config.mixed_max_tokens, config.packed_prefill_max_tokens):
        bootstrap.validate_nvfp4_readers(model, prefill_tokens=capacity, widths=(1,))
    assert page_bytes(replace(model, kv_cache_dtype=config.kv_cache_dtype)) == plan.costs.page_bytes


def test_reader_admission_checks_prefill_and_each_verification_width(model):
    bootstrap.validate_nvfp4_readers(model, prefill_tokens=4096, widths=(1, 8, 16))
    with pytest.raises(ValueError, match="decode/verify reads for width=17"):
        bootstrap.validate_nvfp4_readers(model, prefill_tokens=4096, widths=(1, 17, 8))
    bad = replace(model, text={**model.text, "head_dim": 192})
    with pytest.raises(ValueError, match="prefill/extend"):
        bootstrap.validate_nvfp4_readers(bad, prefill_tokens=4096, widths=(1,))


@pytest.mark.parametrize("heads, layers, error", [(52, 64, "decode/verify"), (24, 60, "page budget")])
def test_unsupported_checkpoint_stops_before_device_and_weight_loading(tmp_path, model, heads, layers, error):
    # Thirteen queries per KV head cannot split across the D=256 reader's four consumer warps at width 8.
    text = dict(model.text, num_attention_heads=heads, num_hidden_layers=layers,
                layer_types=model.layers[:layers], model_type="qwen3_5_text", hidden_act="silu",
                attention_bias=False, intermediate_size=17408, linear_conv_kernel_dim=4,
                linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=16,
                linear_num_value_heads=48, tie_word_embeddings=False, max_position_embeddings=262144,
                rms_norm_eps=1e-6, rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=.25))
    raw = dict(architectures=["Qwen3_5ForConditionalGeneration"], text_config=text,
               quantization_config=dict(quant_method="modelopt", quant_algo="MIXED_PRECISION", quantized_layers={}))
    (tmp_path / "config.json").write_text(json.dumps(raw))
    params = replace(RECIPE.parameters, vision=None, kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="nvfp4"))
    config = bootstrap.PreparationConfig(parameters=params, draft_snapshot=tmp_path)
    with pytest.raises(ValueError, match=error):
        bootstrap.prepare(tmp_path, config, core_storage=None)


@pytest.mark.parametrize("alias", ["qwen3.8-27b", "qwen3.8-27b-qad"])
def test_dense_help_requires_sm120_or_sm121_for_nvfp4(alias, capsys):
    with pytest.raises(SystemExit) as help_exit:
        parse_args(["export", alias, "--help"], recipes=recipes())
    assert help_exit.value.code == 0
    assert "nvfp4 requires SM120 or SM121" in " ".join(capsys.readouterr().out.split())


def test_unsupported_architecture_and_precision_fail_closed(capsys):
    from dataclasses import fields
    from ignition.parameters import ParameterScope

    dtype_field = next(f for f in fields(RECIPE.parameters.kv_cache_dtype) if f.name == "dtype")
    spec = dtype_field.metadata["ignition_param_spec"]
    assert spec.scope is ParameterScope.DEPLOYMENT
    assert spec.default_label == "fp8"

    for alias in ("qwen3.8-27b", "qwen3.8-27b-qad"):
        sm121_plan = _plan(alias, "--kv-cache-dtype", "nvfp4", capability=(12, 1))
        assert sm121_plan.parameters.kv_cache_dtype.dtype == "nvfp4"
        assert sm121_plan.costs.page_bytes == 4_194_304 * 9 // 16
        with pytest.raises(UsageError, match="Qwen dense --kv-cache-dtype nvfp4 requires SM120 or SM121"):
            _plan(alias, "--kv-cache-dtype", "nvfp4", capability=(10, 3))
    with pytest.raises(SystemExit) as failure:
        _plan("qwen3.8-27b", "--kv-cache-dtype", "int4")
    assert failure.value.code == 2 and "--kv-cache-dtype" in capsys.readouterr().err
    with pytest.raises(ValueError, match="unsupported kv_cache_dtype"):
        bootstrap.PreparationConfig(parameters=replace(
            RECIPE.parameters, kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="int4")))


def test_bootstrap_rejects_sm103_and_allows_sm121_for_nvfp4(tmp_path, model, monkeypatch):
    text = dict(model.text, num_attention_heads=24, num_hidden_layers=64,
                layer_types=model.layers[:64], model_type="qwen3_5_text", hidden_act="silu",
                attention_bias=False, intermediate_size=17408, linear_conv_kernel_dim=4,
                linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=16,
                linear_num_value_heads=48, tie_word_embeddings=False, max_position_embeddings=262144,
                rms_norm_eps=1e-6, rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=.25))
    raw = dict(architectures=["Qwen3_5ForConditionalGeneration"], text_config=text,
               quantization_config=dict(quant_method="modelopt", quant_algo="MIXED_PRECISION", quantized_layers={}))
    (tmp_path / "config.json").write_text(json.dumps(raw))
    params = replace(RECIPE.parameters, vision=None, kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="nvfp4"))
    config = bootstrap.PreparationConfig(parameters=params, draft_snapshot=tmp_path)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    with pytest.raises(ValueError, match="Qwen dense --kv-cache-dtype nvfp4 requires SM120 or SM121"):
        bootstrap.prepare(tmp_path, config, core_storage=None)

    # SM121 passes the capability gate and proceeds into weight/manifest inspection.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1))
    with pytest.raises(Exception) as exc_info:
        bootstrap.prepare(tmp_path, config, core_storage=None)
    assert "requires SM120" not in str(exc_info.value)


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_sm12x_prefill_query_dtype_stays_bfloat16_for_nvfp4(monkeypatch, capability):
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.qwen38_dense.decoder import _attention_query_dtype

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    source = torch.empty((128, 5120), dtype=torch.bfloat16)
    metadata = SimpleNamespace(page_table=torch.zeros((1, 4), dtype=torch.int32))
    assert _attention_query_dtype(source, metadata, "prefill", 256) == torch.float8_e4m3fn
    assert _attention_query_dtype(source, metadata, "prefill", 256, "fp8") == torch.float8_e4m3fn
    assert _attention_query_dtype(source, metadata, "prefill", 256, "nvfp4") == torch.bfloat16


@pytest.mark.parametrize(
    ("alias", "expected_page_bytes"),
    [
        ("qwen3.5-0.8b", 786_432),
        ("qwen3.5-2b", 786_432),
        ("qwen3.5-4b", 2_097_152),
        ("qwen3.5-9b", 3_407_872),
    ],
)
def test_qwen35_dense_recipes_do_not_expose_nvfp4_kv_cache_dtype(alias, expected_page_bytes):
    resolved = resolve(alias)
    assert resolved.recipe.parameters.kv_cache_dtype is None
    with pytest.raises(UsageError, match=f"--kv-cache-dtype is not supported by {alias}"):
        parse_args(["export", alias, "--gpus", "0", "--kv-cache-dtype", "nvfp4"], recipes=recipes())
    args = parse_args(["export", alias, "--gpus", "0"], recipes=recipes())
    parameters = preparation.resolve_parameters(resolved, args)
    gpu = planning.Gpu(0, "GPU", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    planned = planning.plan(resolved.recipe, resolved.checkpoint, (gpu,), selected=(0,), parameters=parameters)
    assert planned.costs.page_bytes == expected_page_bytes
    assert bootstrap.PreparationConfig(parameters=replace(parameters, speculation=None)).kv_cache_dtype == "fp8"
    forced_nvfp4 = replace(
        parameters,
        kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="nvfp4"),
    )
    with pytest.raises(UsageError, match="--kv-cache-dtype nvfp4 requires a Qwen3.8-27B compatible checkpoint"):
        planning.plan(resolved.recipe, resolved.checkpoint, (gpu,), selected=(0,), parameters=forced_nvfp4)


def test_non_27b_replacement_rejects_nvfp4_kv_cache_dtype(tmp_path):
    from hyperflare_recipes.recipes.qwen38_dense.recipe import _inspect_replacement

    text = dict(
        hidden_size=2560, vocab_size=248320, num_hidden_layers=32,
        num_attention_heads=16, num_key_value_heads=4, head_dim=256,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
        model_type="qwen3_5_text", hidden_act="silu", attention_bias=False,
        intermediate_size=9216, linear_conv_kernel_dim=4,
        linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_key_heads=16, linear_num_value_heads=32,
        tie_word_embeddings=True, max_position_embeddings=262144,
        rms_norm_eps=1e-6, rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=.25),
    )
    (tmp_path / "config.json").write_text(json.dumps(dict(
        architectures=["Qwen3_5ForConditionalGeneration"], text_config=text,
    )))
    resolved = resolve("qwen3.8-27b")
    replacement = _inspect_replacement(tmp_path, resolved.checkpoint)
    assert replacement is not None and replacement.ranks[1].page_bytes != 4_194_304
    rebound = replace(resolved, checkpoint=replacement)
    args = parse_args(["export", "qwen3.8-27b", "--gpus", "0", "--no-mtp", "--language-model-only", "--kv-cache-dtype", "nvfp4"], recipes=recipes())
    with pytest.raises(UsageError, match="--kv-cache-dtype nvfp4 requires a Qwen3.8-27B compatible checkpoint"):
        preparation.resolve_parameters(rebound, args)
    plain_args = parse_args(["export", "qwen3.8-27b", "--gpus", "0", "--no-mtp", "--language-model-only"], recipes=recipes())
    plain_params = preparation.resolve_parameters(rebound, plain_args)
    assert plain_params.kv_cache_dtype is None
    gpu = planning.Gpu(0, "GPU", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    planned = planning.plan(RECIPE, replacement, (gpu,), selected=(0,), parameters=plain_params)
    assert planned.costs.page_bytes == replacement.ranks[1].page_bytes
