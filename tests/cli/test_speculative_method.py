# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Learned proposal selection, configuration precedence and physical planning."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from google.protobuf import json_format

from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.cli.config import Configuration
from ignition.errors import CapacityError, UsageError
from ignition.parameters import EXPLICIT_FLAGS_ATTR, MixedPrefillParameters, ParameterContext
from hyperflare_recipes.parameters import OnlineMXFP8Parameters
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, RECIPE as QWEN38_RECIPE
from ignition.preparation import rebuild_manifest, runtime_core_pb2 as proto


def selected(*flags, model="qwen3.8-flash", configuration=None):
    args = parse_args(["export", model, *flags], recipes=recipes())
    return preparation.resolve_parameters(resolve(model), args, configuration).speculation


def test_flash_default_mtp_and_explicit_dflash_preserve_requested_capacities():
    default = selected()
    assert default.method == "mtp" and default.draft_tokens == 5
    dflash = selected("--speculative-method", "dflash2", "--mtp-draft-tokens", "7",
                      "--speculative-token-capacity", "128")
    assert dflash.method == "dflash2"
    assert dflash.widths == tuple(range(1, 9)) and dflash.token_capacity == 128
    assert selected("--speculative-method", "mtp") == default
    assert selected("--speculative-method", "dflash2", "--mtp-draft-tokens", "0").widths == (1,)


def test_method_explicit_flags_and_rejection(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[defaults]\nspeculative_method = "dflash2"\n')
    with pytest.raises(UsageError, match="unknown key"):
        Configuration.load(path)
    assert selected("--speculative-method", "dflash2").method == "dflash2"
    assert selected("--speculative-method", "mtp").method == "mtp"
    assert selected("--no-mtp") is None
    with pytest.raises(UsageError, match="cannot accompany"):
        selected("--no-mtp", "--speculative-method", "dflash2")
    with pytest.raises(SystemExit) as error:
        selected("--speculative-method", "mtp", model="qwen3.8-27b")
    assert error.value.code == 2


def test_method_costs_and_rebuild_metadata(monkeypatch):
    model = resolve("qwen3.8-flash")
    gpu = planning.Gpu(0, "GB10", "GPU-test", 128 << 30, 127 << 30, (12, 1))
    def plan(method):
        params = replace(model.recipe.parameters, max_concurrency=4,
                         speculation=selected("--speculative-method", method))
        return planning.plan(model.recipe, model.checkpoint, (gpu,), selected=(0,),
                             parameters=params, reserve_bytes=0)
    mtp, dflash = plan("mtp"), plan("dflash2")
    assert dflash.costs.state_row_bytes == 142_821_120
    assert dflash.costs.page_bytes == 12 * 69_632
    assert mtp.costs.page_bytes == 13 * 69_632
    draft_bytes = model.recipe.speculative_methods["dflash2"].draft_bytes
    assert dflash.weights_bytes - mtp.weights_bytes == draft_bytes - model.checkpoint.draft_bytes
    assert replace(dflash, parameters=replace(dflash.parameters, force_moe_decode_a16=True)).parameters.force_moe_decode_a16
    assert dflash.to_dict()["speculation"]["method"] == "dflash2"
    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "test-source")
    manifest = rebuild_manifest.from_plan(SimpleNamespace(directory=None), dflash, compiled_forwards=True)
    encoded = json_format.ParseDict(manifest, proto.PreparationManifest())
    decoded = proto.PreparationManifest.FromString(encoded.SerializeToString())
    values = {p.key: p.value for p in decoded.parameters}
    assert values["speculation.method"].string_value == "dflash2"
    assert values["speculation.draft_tokens"].uint_value == 5
    assert values["speculation.token_capacity"].uint_value == 128
    with pytest.raises(UsageError, match="separate prefill"):
        planning.plan(model.recipe, model.checkpoint, (gpu,), selected=(0,),
                      parameters=replace(dflash.parameters, mixed_prefill=MixedPrefillParameters(enabled=True)),
                      reserve_bytes=0)


@pytest.mark.parametrize("recipe", [QWEN38_RECIPE, QWEN4_35B_RECIPE], ids=["qwen38", "qwen4_35b"])
def test_dflash2_online_mxfp8_shortfall_reports_capacity_error(recipe):
    checkpoint = recipe.checkpoints[0]
    params = replace(
        recipe.parameters,
        max_concurrency=16,
        prefill_chunk=8192,
        speculation=replace(
            recipe.parameters.speculation,
            method="dflash2",
            draft_tokens=7,
            token_capacity=256,
            mtp_only=True,
        ),
        online_mxfp8=replace(recipe.parameters.online_mxfp8, enabled=True),
        draft_quantization=replace(recipe.parameters.draft_quantization, draft_head_quantization="mxfp8"),
    )
    occupied = planning.Gpu(0, "NVIDIA RTX PRO 6000", "GPU-0", 96 << 30, 100 << 20, (12, 0))
    with pytest.raises(CapacityError, match=f"No setting makes {checkpoint.alias} fit on GPU 0"):
        planning.plan(recipe, checkpoint, (occupied,), selected=(0,), parameters=params, reserve_bytes=0)

    without_spec = params.without_speculation()
    assert without_spec.speculation is None
    assert not without_spec.online_mxfp8.enabled
    assert without_spec.draft_quantization.draft_head_quantization is None

    # A GPU sized between plain and DFlash2 requirements surfaces a CapacityError offering --no-mtp.
    ample = planning.Gpu(0, "NVIDIA RTX PRO 6000", "GPU-0", 128 << 30, 127 << 30, (12, 0))
    dflash_fit = planning.fit(recipe, checkpoint, (ample,), parameters=params, reserve_bytes=0)
    plain_fit = planning.fit(recipe, checkpoint, (ample,), parameters=without_spec, reserve_bytes=0)
    dflash_need = dflash_fit.fixed_bytes + dflash_fit.minimum_pages * dflash_fit.costs.page_bytes + dflash_fit.headroom_bytes
    plain_need = plain_fit.fixed_bytes + plain_fit.minimum_pages * plain_fit.costs.page_bytes + plain_fit.headroom_bytes
    assert plain_need < dflash_need
    borderline_free = (plain_need + dflash_need) // 2
    borderline = planning.Gpu(0, "NVIDIA RTX PRO 6000", "GPU-0", 128 << 30, borderline_free, (12, 0))
    with pytest.raises(CapacityError, match="--no-mtp"):
        planning.plan(recipe, checkpoint, (borderline,), selected=(0,), parameters=params, reserve_bytes=0)


def test_qwen38_online_mxfp8_requires_speculation_and_preserves_target_recipes():
    model = resolve("qwen3.8-flash")
    args = parse_args(["export", "qwen3.8-flash", "--no-mtp", "--online-mxfp8"], recipes=recipes())
    with pytest.raises(UsageError, match="--no-mtp disables speculation; --online-mxfp8 cannot accompany it"):
        preparation.resolve_parameters(model, args)

    mtp_args = parse_args(["export", "qwen3.8-flash", "--online-mxfp8"], recipes=recipes())
    with pytest.raises(UsageError, match="require --speculative-method dflash2"):
        preparation.resolve_parameters(model, mtp_args)

    invalid_no_spec = replace(
        model.recipe.parameters,
        speculation=None,
        online_mxfp8=replace(model.recipe.parameters.online_mxfp8, enabled=True),
    )
    with pytest.raises(UsageError, match="--online-mxfp8: qwen3.8-flash requires speculation"):
        invalid_no_spec.validate(ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint, root=invalid_no_spec))

    # Target-weight online MXFP8 recipes continue to accept --no-mtp --online-mxfp8 and preserve it.
    dense = resolve("qwen3.8-27b")
    dense_args = parse_args(["export", "qwen3.8-27b", "--no-mtp", "--online-mxfp8"], recipes=recipes())
    dense_params = preparation.resolve_parameters(dense, dense_args)
    assert dense_params.speculation is None and dense_params.online_mxfp8.enabled

    scoped = OnlineMXFP8Parameters(
        enabled=True,
        scope="kda-input",
        default_scope="all",
        supported_scopes=("all", "kda-input"),
        requires_speculation=True,
    )
    ctx = ParameterContext()
    recorded_args = SimpleNamespace(**{EXPLICIT_FLAGS_ATTR: {"online_mxfp8": "--online-mxfp8", "online_mxfp8_scope": "--online-mxfp8-scope"}})
    assert scoped.explicit_speculation_flags(recorded_args, ctx) == ["--online-mxfp8", "--online-mxfp8-scope"]
    plain_args = SimpleNamespace(online_mxfp8=True, online_mxfp8_scope="kda-input")
    assert scoped.explicit_speculation_flags(plain_args, ctx) == ["--online-mxfp8", "--online-mxfp8-scope"]
    reset = scoped.reset_speculation_fields()
    assert not reset.enabled and reset.scope is None and reset.requires_speculation
