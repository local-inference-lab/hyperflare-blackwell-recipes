# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling checkpoint resolution and declared preparation capacities."""

from dataclasses import replace
import json

import pytest

from ignition.cli import parse_args, preparation
from hyperflare_recipes.parameters import DraftQuantizationParameters
from hyperflare_recipes.recipes import ResolvedModel, recipes, resolve
from hyperflare_recipes.recipes.inkling2.recipe import RECIPE, MINI_RECIPE
from tests.cli.test_planning import derive, gpu


def test_mini_directory_resolves_loop_architecture(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop"}))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": MINI_RECIPE.checkpoints[0].stored_bytes}}))
    model = resolve(str(tmp_path))
    assert model.recipe is MINI_RECIPE
    assert model.recipe.tensor_parallel == (1,)
    assert model.recipe.speculation.draft_tokens == 7
    assert model.recipe.max_images == 4
    assert (model.recipe.concurrency, model.recipe.max_concurrency, model.recipe.prefill_chunk,
            model.recipe.speculation.token_capacity) == (8, 32, 8192, 64)


def test_varloop_alias_and_repository_share_mini_recipe():
    mini = resolve("inkling-2-mini")
    varloop = resolve("tml-d24-varloop-research")
    assert varloop.recipe is MINI_RECIPE
    assert resolve(varloop.checkpoint.repository).checkpoint is varloop.checkpoint
    assert resolve(f"{varloop.checkpoint.repository}@{varloop.checkpoint.revision}").checkpoint is varloop.checkpoint
    assert MINI_RECIPE.served_name(mini.checkpoint) == "inkling-2-mini"
    assert MINI_RECIPE.served_name(varloop.checkpoint) == "TML-d24-varloop-research"


def test_small_directory_retains_its_recipe(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["Inkling2ForConditionalGeneration"], "model_type": "inkling2"}))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": RECIPE.checkpoints[0].stored_bytes}}))
    assert resolve(str(tmp_path)).recipe is RECIPE


def test_inkling_defaults_cover_tp4_seven_drafts_and_vision():
    assert RECIPE.tensor_parallel == (4,)
    assert (RECIPE.context, RECIPE.concurrency, RECIPE.prefill_chunk) == (1048576, 8, 4096)
    assert RECIPE.max_concurrency == 32
    assert (RECIPE.max_images, RECIPE.image_bytes) == (4, 32 << 20)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    args = parse_args(["export", model.checkpoint.alias], recipes=recipes())
    speculation = preparation.resolve_parameters(model, args).speculation
    assert (speculation.draft_tokens, speculation.token_capacity, speculation.graph_budget) == (7, 128, 64)
    assert speculation.packed_verification
    assert speculation.widths == tuple(range(1, 9))


def test_inkling_adapter_preserves_uncompiled_untuned_qualification(monkeypatch, tmp_path):
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    devices = tuple(gpu(i, 95) for i in range(4))
    plan = derive(model=RECIPE, gpus=devices, selected=(0, 1, 2, 3),
                  parameters=replace(RECIPE.parameters, max_concurrency=8, autotune_effort="off"))
    captured = []
    configuration = bootstrap.PreparationConfig

    class ConfigurationCaptured(Exception):
        pass

    def capture_config(**kwargs):
        captured.append(configuration(**kwargs))
        raise ConfigurationCaptured

    monkeypatch.setattr(bootstrap, "PreparationConfig", capture_config)
    with pytest.raises(ConfigurationCaptured):
        RECIPE.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None)
    config = captured.pop()
    assert config.devices == (0, 1, 2, 3)
    assert config.autotune_effort == "off"
    assert not config.compile_decoder
    assert config.context == 1048576
    assert config.max_active == 8
    assert config.drafting and config.vision
    assert config.speculative_widths == tuple(range(1, 9))
    assert config.speculative_token_capacity == 128
    assert config.speculative_graph_budget == 64


@pytest.mark.parametrize("draft_head", [None, "nvfp4", "mxfp8"])
@pytest.mark.parametrize("markov_head", [None, "nvfp4"])
def test_mini_proposal_head_quantization_plans_and_prepares(monkeypatch, tmp_path, draft_head, markov_head):
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    model = ResolvedModel(MINI_RECIPE, MINI_RECIPE.checkpoints[0])
    argv = ["export", model.checkpoint.alias]
    if draft_head is not None:
        argv += ["--draft-head-quantization", draft_head]
    if markov_head is not None:
        argv += ["--markov-head-quantization", markov_head]
    args = parse_args(argv, recipes=recipes())
    params = replace(preparation.resolve_parameters(model, args), max_concurrency=8)
    plan = derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=params)
    assert plan.parameters.draft_quantization.draft_head_quantization == draft_head
    assert plan.parameters.draft_quantization.markov_head_quantization == markov_head

    captured = []
    configuration = bootstrap.PreparationConfig

    class ConfigurationCaptured(Exception):
        pass

    def capture_config(**kwargs):
        captured.append(configuration(**kwargs))
        raise ConfigurationCaptured

    monkeypatch.setattr(bootstrap, "PreparationConfig", capture_config)
    with pytest.raises(ConfigurationCaptured):
        MINI_RECIPE.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None)
    config = captured.pop()
    assert config.draft_head_quantization == draft_head
    assert config.markov_head_quantization == markov_head


def test_mini_rejects_undeclared_proposal_head_quantization():
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.inkling2.bootstrap import PreparationConfig

    bad_markov = replace(
        MINI_RECIPE.parameters,
        max_concurrency=8,
        draft_quantization=replace(MINI_RECIPE.parameters.draft_quantization, markov_head_quantization="int4"),
    )
    with pytest.raises(UsageError, match="markov-head-quantization"):
        derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=bad_markov)
    bad_small = replace(
        RECIPE.parameters,
        max_concurrency=8,
        draft_quantization=replace(RECIPE.parameters.draft_quantization, draft_head_quantization="int4"),
    )
    with pytest.raises(UsageError, match="draft-head-quantization"):
        derive(model=RECIPE, gpus=tuple(gpu(i, 95) for i in range(4)), selected=(0, 1, 2, 3), parameters=bad_small)
    with pytest.raises(ValueError, match="requires drafting"):
        PreparationConfig(
            devices=(0,),
            parameters=replace(
                MINI_RECIPE.parameters,
                speculation=None,
                draft_quantization=DraftQuantizationParameters(
                    draft_head_quantization="nvfp4",
                    draft_head_choices=("nvfp4", "mxfp8"),
                    markov_head_choices=("nvfp4",),
                ),
            ),
        )
    with pytest.raises(ValueError, match="requires drafting"):
        PreparationConfig(
            devices=(0,),
            parameters=replace(
                MINI_RECIPE.parameters,
                speculation=None,
                draft_quantization=DraftQuantizationParameters(
                    markov_head_quantization="nvfp4",
                    draft_head_choices=("nvfp4", "mxfp8"),
                    markov_head_choices=("nvfp4",),
                ),
            ),
        )


@pytest.mark.parametrize("chunk,expected", [
    (128, ()),
    (256, ()),
    (512, (512,)),
    (4096, (512, 1024, 2048, 3072, 4096)),
    (8192, (512, 1024, 2048, 4096, 6144, 8192)),
])
def test_inkling_terminal_prefill_catalog_split(chunk, expected):
    from hyperflare_recipes.recipes.inkling2.bootstrap import _terminal_prefill_capacities
    from ignition.components.capacity import prefill_capacities

    caps = prefill_capacities(chunk)
    assert _terminal_prefill_capacities(caps, has_terminal_op=False) == ()
    terminal = _terminal_prefill_capacities(caps, has_terminal_op=True)
    assert terminal == expected
    if terminal:
        assert max(c for c in caps if c not in terminal) == 256


def _mini_text_config():
    from hyperflare_recipes.recipes.inkling2.config import LoopConfig, MiniTextConfig

    return MiniTextConfig(
        hidden=2304, layers=24, vocabulary=201024, valid_vocabulary=200058, heads=24, kv_heads=8, head_dim=128,
        relative_width=16, relative_extent=1024, window=1024,
        local_layers=frozenset(i for i in range(24) if i % 6 != 5),
        eps=1e-6, qk_clip=22.627416997969522, relative_clip=8.0, log_scaling_floor=8192, log_scaling_alpha=0.1,
        convolution_width=4, softcap=30.0, residual_block=6, experts=128, experts_per_token=8, intermediate=1152,
        gate_softcap=4.0, up_softcap=25.0, route_scale=8.0, max_positions=1048576, eos_token=200006,
        loop=LoopConfig(core_start=6, core_end=18, num_passes=3, gate_rank=64),
    )


def _mini_dflash2_config(text):
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
    from hyperflare_recipes.recipes.inkling2 import dflash

    # Explicit literal config matching incoai/Inkling-2-Mini-DFlash2.
    dflash_text = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": False,
        "layer_types": ["sliding_attention"] * 5,
        "hidden_size": 2304,
        "intermediate_size": 6912,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 201024,
        "num_target_layers": 48,
        "rms_norm_eps": 1e-6,
        "sliding_window": 2048,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "dflash_config": {
            "block_size": 8,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "mask_token_id": 200056,
            "final_logit_softcapping": 30.0,
            "selector_softcap_mode": "after_correction",
            "target_layer_ids": [5, 23, 41, 48],
        },
    }
    return DFlash2Config.from_dict(
        dflash_text, target_hidden=text.hidden, target_vocabulary=text.vocabulary,
        target_layers=len(text.visits), expected=dflash.EXPECTED, allow_final_norm_tap=True,
    )


def test_mini_dflash2_planning_and_rank_costs():
    from ignition.parameters import ParameterScope
    from hyperflare_recipes.recipes.inkling2 import dflash, pool

    model = ResolvedModel(MINI_RECIPE, MINI_RECIPE.checkpoints[0])
    args = parse_args([
        "export", model.checkpoint.alias,
        "--speculative-method", "dflash2",
        "--draft-body-quantization", "mxfp8",
        "--draft-head-quantization", "nvfp4",
    ], recipes=recipes())
    params = replace(preparation.resolve_parameters(model, args), max_concurrency=8)
    plan = derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=params)
    assert plan.speculation.method == "dflash2"
    assert plan.parameters.draft_quantization.draft_body_quantization == "mxfp8"
    assert plan.parameters.draft_quantization.draft_head_quantization == "nvfp4"
    manifest_entries = {
        key: (scope, value)
        for key, scope, value in plan.parameters.manifest_parameters(plan.parameter_context)
    }
    assert manifest_entries["speculation.draft_body_quantization"] == (ParameterScope.DRAFT_WEIGHT, "mxfp8")
    assert manifest_entries["online_mxfp8"] == (ParameterScope.TARGET_WEIGHT, False)
    assert tuple(MINI_RECIPE.speculative_methods) == ("dflash2",)
    assert MINI_RECIPE.costs(1, replace(MINI_RECIPE.speculation, method="dspark")) == MINI_RECIPE.ranks[1]
    assert MINI_RECIPE.speculative_methods["dflash2"].draft_bytes == dflash.WEIGHT_BYTES

    # Verify RankCosts match continuation_layout and page_specs down to the byte.
    text = _mini_text_config()
    dflash_cfg = _mini_dflash2_config(text)
    cache_text = text.cache_config
    geom = pool.RankGeometry.of(cache_text, 1)
    layout = pool.continuation_layout(cache_text, geom, dflash_cfg)
    pbytes = sum(shape[0] for _, shape in pool.page_specs(cache_text, geom, dflash_cfg))
    declared = MINI_RECIPE.speculative_methods["dflash2"].ranks[1]
    assert layout.row_bytes == declared.state_row_bytes, (layout.row_bytes, declared.state_row_bytes)
    assert pbytes == declared.page_bytes, (pbytes, declared.page_bytes)


def test_mini_dflash2_rejects_varloop_and_invalid_options(tmp_path):
    from ignition import planning
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.inkling2.bootstrap import PreparationConfig

    varloop = resolve("tml-d24-varloop-research")
    args = parse_args(["export", varloop.checkpoint.alias, "--speculative-method", "dflash2"], recipes=recipes())
    with pytest.raises(UsageError, match="tml-d24-varloop-research"):
        preparation.resolve_parameters(varloop, args)
    params = replace(
        MINI_RECIPE.parameters,
        max_concurrency=8,
        speculation=replace(MINI_RECIPE.parameters.speculation, method="dflash2"),
    )
    with pytest.raises(UsageError, match="tml-d24-varloop-research"):
        planning.plan(MINI_RECIPE, varloop.checkpoint, (gpu(0, 95),), selected=(0,), parameters=params, reserve_bytes=0)

    # --draft-body-quantization requires positive learned draft depth (rejected under --no-mtp).
    no_mtp_body = replace(
        MINI_RECIPE.parameters,
        max_concurrency=8,
        speculation=None,
        draft_quantization=replace(MINI_RECIPE.parameters.draft_quantization, draft_body_quantization="mxfp8"),
    )
    with pytest.raises(UsageError, match="draft body quantization requires positive learned draft depth"):
        derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=no_mtp_body)
    with pytest.raises(ValueError, match="requires drafting"):
        PreparationConfig(devices=(0,), parameters=no_mtp_body)

    # --markov-head-quantization is rejected under DFlash2.
    bad_markov = replace(
        MINI_RECIPE.parameters,
        max_concurrency=8,
        speculation=replace(MINI_RECIPE.parameters.speculation, method="dflash2"),
        draft_quantization=replace(MINI_RECIPE.parameters.draft_quantization, markov_head_quantization="nvfp4"),
    )
    with pytest.raises(UsageError, match="Markov head"):
        derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=bad_markov)
    with pytest.raises(ValueError, match="Markov head"):
        PreparationConfig(devices=(0,), parameters=bad_markov, draft_snapshot=tmp_path)


def test_inkling2_dflash2_speculative_preparation_rejects_tp_gt_one_and_missing_draft():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.inkling2.dflash import SpeculativePreparation

    weights = SimpleNamespace(shard=SimpleNamespace(world_size=2))
    with pytest.raises(ValueError, match="single-GPU"):
        SpeculativePreparation(
            weights, None, None, None, None,
            decoder=None, completion=None, frame=None, sequence=None,
            session=None, workspace=None, collectives={},
        )
    missing_draft = SimpleNamespace(shard=SimpleNamespace(world_size=1), config=SimpleNamespace(draft=None))
    with pytest.raises(ValueError, match="validated DFlash2 draft config"):
        SpeculativePreparation(
            missing_draft, None, None, None, None,
            decoder=None, completion=None, frame=None, sequence=None,
            session=None, workspace=None, collectives={},
        )


def test_mini_dflash2_codec_layout_covers_fp8_draft_rings():
    from types import SimpleNamespace
    import torch
    from google.protobuf.json_format import ParseDict
    from ignition.preparation import contract as c
    from ignition.preparation import runtime_core_pb2 as wire
    from hyperflare_recipes.recipes.inkling2 import contract as inkling2_contract, pool

    text = _mini_text_config()
    dflash_cfg = _mini_dflash2_config(text)
    cache_text = text.cache_config
    geom = pool.RankGeometry.of(cache_text, 1)
    layout = pool.continuation_layout(cache_text, geom, dflash_cfg)
    pages = {
        name: torch.zeros((2, *shape), dtype=torch.uint8)
        for name, shape in pool.page_specs(cache_text, geom, dflash_cfg)
    }
    assert not any(name.startswith("draft") for name in pages)
    assert len(pages) == 16

    fake_pool = SimpleNamespace(layout=layout, pages=pages)
    buffers = {"state_pool": torch.zeros((2, layout.row_bytes), dtype=torch.uint8)}
    contract_dict = inkling2_contract.prepare(
        {}, buffers, fake_pool, vocabulary=text.valid_vocabulary, vision=False, drafting=True,
    )
    parsed = ParseDict(contract_dict, wire.ModelContract())
    assert parsed.cache.HasField("codec_layout")

    fields_by_buf = {}
    for field in parsed.cache.codec_layout.fields:
        fields_by_buf.setdefault(field.buffer, []).append(field)
    assert not any(buf.startswith("cache.draft") for buf in fields_by_buf)
    assert len([buf for buf in fields_by_buf if buf.startswith("cache.layer")]) == 16

    state_fields = fields_by_buf["state_pool"]
    prev_end = 0
    for field in state_fields:
        enc = c.CodecEncoding(field.encoding)
        assert field.length > 0
        assert field.offset >= prev_end
        assert field.offset + field.length <= layout.row_bytes
        assert field.length % enc.block_bytes == 0
        assert field.offset % enc.offset_alignment == 0
        prev_end = field.offset + field.length

    by_offset = {f.offset: f for f in state_fields}
    for layer in range(5):
        for kind in ("key", "value"):
            region = layout.region(f"draft{layer}.{kind}")
            assert region.dtype == torch.float8_e4m3fn
            assert region.shape == (2048, 8, 128)
            entry = by_offset[region.offset]
            assert entry.length == region.nbytes == 2048 * 8 * 128
            assert entry.encoding == c.CodecEncoding.BYTES


def test_mini_vision_memory_accounting_and_planning():
    from ignition import planning
    from hyperflare_recipes.recipes.inkling2 import dflash
    from hyperflare_recipes.recipes.inkling2.recipe import (
        MINI_VISION_BYTES,
        MINI_VISION_INPUT_BYTES,
        MINI_VISION_SLOT_BYTES,
        MINI_VISION_TOWER_BYTES,
    )
    from hyperflare_recipes.recipes.inkling2.vision_state import VisionInputs

    assert MINI_VISION_SLOT_BYTES == 16_384 * 2_304 * 2 == 75_497_472
    assert MINI_VISION_INPUT_BYTES == sum(t.nbytes for t in VisionInputs.allocate("meta").buffers().values())
    assert MINI_VISION_INPUT_BYTES == 318_767_152
    assert MINI_VISION_TOWER_BYTES == 637_200_384
    assert MINI_VISION_BYTES == MINI_VISION_TOWER_BYTES + MINI_VISION_INPUT_BYTES

    assert MINI_RECIPE.ranks[1].graph_bytes == 3 << 30
    assert MINI_RECIPE.plain_ranks[1].graph_bytes == 2 << 30
    assert MINI_RECIPE.speculative_methods["dflash2"].ranks[1].graph_bytes == 4 << 30
    for costs in (
        MINI_RECIPE.ranks[1],
        MINI_RECIPE.plain_ranks[1],
        MINI_RECIPE.speculative_methods["dflash2"].ranks[1],
    ):
        assert costs.vision_bytes == MINI_VISION_BYTES
        assert costs.vision_slot_bytes == MINI_VISION_SLOT_BYTES

    # Both Inkling-2-Mini and sibling TML-d24-varloop-research use vision-exclusive weights.
    plain_weights = 18_935_550_976
    dspark_weights = 19_678_212_096
    dspark_draft = 742_661_120
    assert dspark_weights - dspark_draft == plain_weights
    for checkpoint in MINI_RECIPE.checkpoints:
        assert checkpoint.device_bytes == dspark_weights
        assert checkpoint.draft_bytes == dspark_draft

    def plan_for(alias: str, extra_args: list[str], *, gpus_gib: int = 31):
        model = resolve(alias)
        args = parse_args(["export", model.checkpoint.alias, *extra_args], recipes=recipes())
        return planning.plan(
            MINI_RECIPE,
            model.checkpoint,
            (gpu(0, gpus_gib),),
            selected=(0,),
            parameters=preparation.resolve_parameters(model, args),
            reserve_bytes=0,
        )

    # Plain (--no-mtp) across both checkpoints: 2 GiB base graph reserve, vision credit, and slot scaling.
    for alias in ("inkling-2-mini", "tml-d24-varloop-research"):
        lm_plan = plan_for(alias, ["--no-mtp", "--language-model-only"])
        one_plan = plan_for(alias, ["--no-mtp", "--image-concurrency", "1"])
        vision_plan = plan_for(alias, ["--no-mtp"])
        assert lm_plan.fits and one_plan.fits and vision_plan.fits
        assert (lm_plan.image_concurrency, one_plan.image_concurrency, vision_plan.image_concurrency) == (0, 1, 4)
        assert lm_plan.weights_bytes == one_plan.weights_bytes == vision_plan.weights_bytes == plain_weights
        assert lm_plan.graph_bytes == 2 << 30
        assert one_plan.graph_bytes == (2 << 30) + MINI_VISION_BYTES + MINI_VISION_SLOT_BYTES
        assert vision_plan.graph_bytes == (2 << 30) + MINI_VISION_BYTES + 4 * MINI_VISION_SLOT_BYTES
        assert vision_plan.graph_bytes - one_plan.graph_bytes == 3 * MINI_VISION_SLOT_BYTES
        assert lm_plan.pages > one_plan.pages > vision_plan.pages

    # DSpark (default) across both checkpoints: 3 GiB base graph reserve and explicit vision accounting.
    for alias in ("inkling-2-mini", "tml-d24-varloop-research"):
        lm_plan = plan_for(alias, ["--language-model-only"], gpus_gib=48)
        one_plan = plan_for(alias, ["--image-concurrency", "1"], gpus_gib=48)
        vision_plan = plan_for(alias, [], gpus_gib=48)
        assert lm_plan.fits and one_plan.fits and vision_plan.fits
        assert lm_plan.weights_bytes == one_plan.weights_bytes == vision_plan.weights_bytes == dspark_weights
        assert lm_plan.graph_bytes == 3 << 30
        assert one_plan.graph_bytes == (3 << 30) + MINI_VISION_BYTES + MINI_VISION_SLOT_BYTES
        assert vision_plan.graph_bytes == (3 << 30) + MINI_VISION_BYTES + 4 * MINI_VISION_SLOT_BYTES
        assert lm_plan.pages > one_plan.pages > vision_plan.pages

    # DFlash2 on inkling-2-mini: 4 GiB base graph reserve and explicit vision accounting.
    dflash_weights = plain_weights + dflash.WEIGHT_BYTES
    dflash_lm = plan_for("inkling-2-mini", ["--speculative-method", "dflash2", "--language-model-only"], gpus_gib=48)
    dflash_one = plan_for("inkling-2-mini", ["--speculative-method", "dflash2", "--image-concurrency", "1"], gpus_gib=48)
    dflash_vis = plan_for("inkling-2-mini", ["--speculative-method", "dflash2"], gpus_gib=48)
    assert dflash_lm.fits and dflash_one.fits and dflash_vis.fits
    assert dflash_lm.weights_bytes == dflash_one.weights_bytes == dflash_vis.weights_bytes == dflash_weights
    assert dflash_lm.graph_bytes == 4 << 30
    assert dflash_one.graph_bytes == (4 << 30) + MINI_VISION_BYTES + MINI_VISION_SLOT_BYTES
    assert dflash_vis.graph_bytes == (4 << 30) + MINI_VISION_BYTES + 4 * MINI_VISION_SLOT_BYTES
    assert dflash_lm.pages > dflash_one.pages > dflash_vis.pages


def test_mini_expert_scale_compression_csf_plans_and_prepares(monkeypatch, tmp_path):
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    model = ResolvedModel(MINI_RECIPE, MINI_RECIPE.checkpoints[0])
    native_args = parse_args(["export", model.checkpoint.alias, "--no-mtp"], recipes=recipes())
    csf_args = parse_args(["export", model.checkpoint.alias, "--no-mtp", "--expert-scale-compression", "csf"], recipes=recipes())
    native_plan = derive(model=MINI_RECIPE, gpus=(gpu(0, 31),), selected=(0,),
                         parameters=preparation.resolve_parameters(model, native_args))
    csf_plan = derive(model=MINI_RECIPE, gpus=(gpu(0, 31),), selected=(0,),
                      parameters=preparation.resolve_parameters(model, csf_args))
    assert csf_plan.weights_bytes < native_plan.weights_bytes
    assert native_plan.weights_bytes - csf_plan.weights_bytes == 19_678_212_096 - 19_068_838_224
    assert csf_plan.pages > native_plan.pages

    captured = []
    configuration = bootstrap.PreparationConfig
    class ConfigurationCaptured(Exception):
        pass
    def capture_config(**kwargs):
        captured.append(configuration(**kwargs))
        raise ConfigurationCaptured
    monkeypatch.setattr(bootstrap, "PreparationConfig", capture_config)
    with pytest.raises(ConfigurationCaptured):
        MINI_RECIPE.prepare(tmp_path, csf_plan, compile_forwards=False, kernel_cache=None, progress=None)
    assert captured.pop().expert_scale_compression == "csf"


def test_mini_expert_scale_compression_csf_validation_gates(monkeypatch):
    from b12x.moe import situ_moe
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    csf_params = replace(
        MINI_RECIPE.parameters,
        expert_scale_compression=replace(MINI_RECIPE.parameters.expert_scale_compression, encoding="csf"),
    )

    # Reject non-SM120/SM121 devices.
    with pytest.raises(UsageError, match="SM120/121"):
        derive(model=MINI_RECIPE, gpus=(gpu(0, 95, capability=(10, 3)),), selected=(0,), parameters=csf_params)

    # Record every max_tokens capacity probed during Mini CSF validation.
    seen_tokens = []
    real_supports = situ_moe.supports

    def tracking_supports(**kwargs):
        seen_tokens.append(kwargs["max_tokens"])
        return real_supports(**kwargs)

    monkeypatch.setattr(situ_moe, "supports", tracking_supports)
    derive(model=MINI_RECIPE, gpus=(gpu(0, 31),), selected=(0,), parameters=csf_params)
    assert 1 in seen_tokens and csf_params.prefill_chunk in seen_tokens

    # Also dispatch to Mini CSF validation when checkpoint is None but recipe is MINI_RECIPE.
    seen_tokens.clear()
    csf_params.validate(ParameterContext(recipe=MINI_RECIPE, gpus=(gpu(0, 31),)))
    assert 1 in seen_tokens and csf_params.prefill_chunk in seen_tokens

    # Reject when decode capacity is unsupported.
    monkeypatch.setattr(situ_moe, "supports", lambda **kwargs: False)
    with pytest.raises(UsageError, match="Inkling 2 Mini inline NVFP4 SiTU CSF"):
        derive(model=MINI_RECIPE, gpus=(gpu(0, 31),), selected=(0,), parameters=csf_params)

    # Reject when decode is supported but the planned prefill chunk capacity is not.
    monkeypatch.setattr(situ_moe, "supports", lambda **kwargs: kwargs["max_tokens"] <= 1)
    with pytest.raises(UsageError, match=f"max_tokens={csf_params.prefill_chunk}"):
        derive(model=MINI_RECIPE, gpus=(gpu(0, 31),), selected=(0,), parameters=csf_params)
