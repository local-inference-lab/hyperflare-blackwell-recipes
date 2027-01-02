# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, planning, pool layout, and codec-layout tests for paged NVFP4 (nvfp4_4o6k) KV caches."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import json
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.paged_state import (
    NVFP4_HEAD_DIM,
    NVFP4_PAGE_TOKENS,
    PagedStateStorage,
    nvfp4_kv_page_specs,
    validate_kv_cache_dtype,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import KvCacheDtypeParameters
from hyperflare_recipes.recipes import ResolvedModel, recipes as official_recipes
from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.components.state import StateLayout
from ignition.declaration import RankCosts
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

GIB = 1 << 30
_FIXTURES = Path(__file__).resolve().parent.parent / "recipes" / "fixtures"


def _gpu(index: int, free_gib: int = 96, capability: tuple[int, int] = (12, 0)) -> planning.Gpu:
    return planning.Gpu(index, f"GPU-{capability[0]}{capability[1]}", f"UUID-{index}", free_gib * GIB, free_gib * GIB, capability)


def _lookup_alias(alias: str) -> ResolvedModel:
    for recipe in official_recipes():
        for checkpoint in recipe.checkpoints:
            if checkpoint.alias == alias:
                return ResolvedModel(recipe, checkpoint)
    raise AssertionError(f"unknown alias: {alias}")


def test_nvfp4_kv_page_specs_and_views():
    specs = list(nvfp4_kv_page_specs("layer5", page_tokens=128, kv_heads=8, head_dim=128))
    assert specs == [
        ("layer5.key", (128 * 8 * 64,)),
        ("layer5.key_scales", (128 * 8 * 8,)),
        ("layer5.value", (128 * 8 * 64,)),
        ("layer5.value_scales", (128 * 8 * 8,)),
    ]
    nvfp4_bytes = sum(shape[0] for _, shape in specs)
    fp8_bytes = 2 * 128 * 8 * 128
    assert fp8_bytes == 256 * 1024
    assert nvfp4_bytes == 144 * 1024  # -43.75%, +77.8% capacity (8 layers: 2.0 MiB -> 1.125 MiB)
    assert nvfp4_bytes * 16 == fp8_bytes * 9

    layout = StateLayout.from_specs([
        *[(name, shape, torch.uint8) for name, shape in specs],
        ("consumed_tokens", (1,), torch.int64),
    ])
    storage = PagedStateStorage.allocate(layout, specs, slots=2, pages=3, device="cpu")
    k_cache, k_scales, v_cache, v_scales = storage.nvfp4_kv_views(
        "layer5", page_tokens=NVFP4_PAGE_TOKENS, kv_heads=8, head_dim=NVFP4_HEAD_DIM
    )
    assert k_cache.shape == (3, 128, 8, 64) and k_cache.dtype == torch.uint8
    assert k_scales.shape == (3, 128, 8, 8) and k_scales.dtype == torch.uint8
    assert v_cache.shape == (3, 128, 8, 64) and v_cache.dtype == torch.uint8
    assert v_scales.shape == (3, 128, 8, 8) and v_scales.dtype == torch.uint8
    assert k_cache.data_ptr() == storage.pages["layer5.key"].data_ptr()
    assert k_scales.data_ptr() == storage.pages["layer5.key_scales"].data_ptr()
    assert v_cache.data_ptr() == storage.pages["layer5.value"].data_ptr()
    assert v_scales.data_ptr() == storage.pages["layer5.value_scales"].data_ptr()


def test_nvfp4_state_validation_rejects_invalid_inputs():
    assert validate_kv_cache_dtype("fp8") == "fp8"
    assert validate_kv_cache_dtype("nvfp4") == "nvfp4"
    with pytest.raises(ValueError, match="unsupported kv_cache_dtype"):
        validate_kv_cache_dtype("int4")
    with pytest.raises(ValueError, match="page_tokens=128"):
        list(nvfp4_kv_page_specs("layer0", page_tokens=64, kv_heads=8, head_dim=128))
    for head_dim in (128, 512):
        specs = list(nvfp4_kv_page_specs("layer0", page_tokens=128, kv_heads=2, head_dim=head_dim))
        assert [shape[0] for _, shape in specs] == [
            128 * 2 * (head_dim // 2),
            128 * 2 * (head_dim // 16),
            128 * 2 * (head_dim // 2),
            128 * 2 * (head_dim // 16),
        ]
    for bad_dim in (192, 256):
        with pytest.raises(ValueError, match="head_dim in"):
            list(nvfp4_kv_page_specs("layer0", page_tokens=128, kv_heads=8, head_dim=bad_dim))
    with pytest.raises(ValueError, match="kv_heads"):
        list(nvfp4_kv_page_specs("layer0", page_tokens=128, kv_heads=0, head_dim=128))


def test_prepared_paged_attention_and_writer_reject_invalid_nvfp4_combinations():
    q = torch.empty((4, 8, 128), dtype=torch.bfloat16)
    k = torch.empty((4, 2, 128), dtype=torch.bfloat16)
    v = torch.empty((4, 2, 128), dtype=torch.bfloat16)
    out = torch.empty((4, 8, 128), dtype=torch.bfloat16)
    k_cache = torch.empty((2, 128, 2, 64), dtype=torch.uint8)
    v_cache = torch.empty((2, 128, 2, 64), dtype=torch.uint8)
    k_scales = torch.empty((2, 128, 2, 8), dtype=torch.uint8)
    v_scales = torch.empty((2, 128, 2, 8), dtype=torch.uint8)
    pages = torch.zeros((2, 2), dtype=torch.int32)
    lengths = torch.zeros((2,), dtype=torch.int32)
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    slots = torch.zeros((4,), dtype=torch.int64)
    unit = torch.ones((1,), dtype=torch.float32)

    with pytest.raises(ValueError, match="both k_scales and v_scales"):
        PreparedPagedAttention(
            q, k_cache, v_cache, pages, lengths, cu, out,
            mode="decode", k_scales=k_scales, session=None, workspace=None, name="a",
        )
    with pytest.raises(ValueError, match="k_descale/v_descale"):
        PreparedPagedAttention(
            q, k_cache, v_cache, pages, lengths, cu, out,
            mode="decode", k_scales=k_scales, v_scales=v_scales, k_descale=unit,
            session=None, workspace=None, name="a",
        )
    with pytest.raises(ValueError, match="selected blocks"):
        PreparedPagedAttention(
            q, k_cache, v_cache, pages, lengths, cu, out,
            mode="decode", k_scales=k_scales, v_scales=v_scales,
            selected_blocks=torch.zeros((2, 4, 8), dtype=torch.int32),
            session=None, workspace=None, name="a",
        )
    with pytest.raises(ValueError, match="private tail pages"):
        PreparedPagedAttention(
            q, k_cache, v_cache, pages, lengths, cu, out,
            mode="verify", k_scales=k_scales, v_scales=v_scales,
            tail_key=torch.empty((2, 128, 2, 128), dtype=torch.float8_e4m3fn),
            tail_value=torch.empty((2, 128, 2, 128), dtype=torch.float8_e4m3fn),
            session=None, workspace=None, name="a",
        )
    with pytest.raises(ValueError, match="causal"):
        PreparedPagedAttention(
            q, k_cache, v_cache, pages, lengths, cu, out,
            mode="decode", causal=False, k_scales=k_scales, v_scales=v_scales,
            session=None, workspace=None, name="a",
        )
    with pytest.raises(ValueError, match="output gating"):
        PreparedPagedAttention(
            q, k_cache, v_cache, pages, lengths, cu, out,
            mode="prefill", k_scales=k_scales, v_scales=v_scales,
            output_gate=torch.empty((4, 8, 128), dtype=torch.bfloat16),
            session=None, workspace=None, name="a",
        )
    with pytest.raises(ValueError, match="external prefill schedules"):
        PreparedPagedAttention(
            q, k_cache, v_cache, pages, lengths, cu, out,
            mode="prefill", k_scales=k_scales, v_scales=v_scales,
            schedules=object(), session=None, workspace=None, name="a",
        )
    with pytest.raises(ValueError, match="inner dimensions"):
        PreparedPagedAttention(
            q, torch.empty((2, 128, 2, 128), dtype=torch.uint8), v_cache, pages, lengths, cu, out,
            mode="decode", k_scales=k_scales, v_scales=v_scales,
            session=None, workspace=None, name="a",
        )
    with pytest.raises(ValueError, match="both k_scales and v_scales"):
        PreparedPagedKVWriter(k, v, k_cache, v_cache, slots, k_scales=k_scales, session=None, name="w")
    with pytest.raises(ValueError, match="per-tensor k_scale/v_scale"):
        PreparedPagedKVWriter(
            k, v, k_cache, v_cache, slots, k_scales=k_scales, v_scales=v_scales, k_scale=unit, session=None, name="w"
        )


@pytest.mark.parametrize(
    "alias,world,spec_flags,expected_fp8_page,expected_nvfp4_page,expected_saved",
    [
        ("nemotron-bolt-24gb", 1, (), 524_288, 294_912, 229_376),
        ("nemotron-3.5-super-vl-nvfp4", 1, (), 524_288, 294_912, 229_376),
        ("nemotron-3.5-super-vl-nvfp4", 2, (), 262_144, 147_456, 114_688),
        ("ergo", 4, ("--no-mtp",), 1_048_576, 589_824, 458_752),
        ("ergo", 4, (), 1_703_936, 1_245_184, 458_752),
        ("ergo", 8, ("--no-mtp",), 524_288, 294_912, 229_376),
        ("ergo", 8, (), 851_968, 622_592, 229_376),
        ("ergo-mxfp8", 16, ("--no-mtp",), 524_288, 294_912, 229_376),
        ("inkling-2-small-nvfp4", 4, ("--no-mtp",), 524_288, 294_912, 229_376),
        ("inkling-2-small-nvfp4", 4, (), 589_824, 360_448, 229_376),
        ("inkling-2-mini", 1, ("--no-mtp",), 2_097_152, 1_179_648, 917_504),
        ("inkling-2-mini", 1, (), 2_359_296, 1_441_792, 917_504),
        ("inkling-2-mini", 1, ("--speculative-method", "dflash2"), 2_097_152, 1_179_648, 917_504),
        ("tml-d24-varloop-research", 1, ("--no-mtp",), 2_097_152, 1_179_648, 917_504),
    ],
)
def test_cli_planning_kv_cache_dtype_adjusts_costs_and_metadata(
    alias, world, spec_flags, expected_fp8_page, expected_nvfp4_page, expected_saved
):
    resolved = _lookup_alias(alias)
    recipe, checkpoint = resolved.recipe, resolved.checkpoint
    gpus = tuple(_gpu(i, free_gib=256, capability=(12, 0)) for i in range(world))
    gpu_ids = ",".join(str(i) for i in range(world))

    fp8_args = parse_args(
        ["export", alias, "--gpus", gpu_ids, *spec_flags],
        recipes=official_recipes(),
    )
    nvfp4_args = parse_args(
        ["export", alias, "--gpus", gpu_ids, *spec_flags, "--kv-cache-dtype", "nvfp4"],
        recipes=official_recipes(),
    )
    fp8_params = preparation.resolve_parameters(resolved, fp8_args)
    nvfp4_params = preparation.resolve_parameters(resolved, nvfp4_args)
    fp8_plan = planning.plan(recipe, checkpoint, gpus, selected=tuple(range(world)), parameters=fp8_params)
    nvfp4_plan = planning.plan(recipe, checkpoint, gpus, selected=tuple(range(world)), parameters=nvfp4_params)

    assert fp8_plan.costs.page_bytes == expected_fp8_page
    assert nvfp4_plan.costs.page_bytes == expected_nvfp4_page
    assert fp8_plan.costs.page_bytes - nvfp4_plan.costs.page_bytes == expected_saved
    assert fp8_plan.costs.state_row_bytes - nvfp4_plan.costs.state_row_bytes == expected_saved
    assert nvfp4_plan.pages > fp8_plan.pages

    # Plain global-KV recipes achieve exact +77.8% (16/9x) KV page capacity on the same budget.
    if expected_nvfp4_page * 16 == expected_fp8_page * 9:
        ratio = nvfp4_plan.pages / fp8_plan.pages
        assert ratio >= 1.77, f"{alias} TP{world} page ratio {ratio:.4f}"

    ctx_fp8 = ParameterContext(
        recipe=recipe, checkpoint=checkpoint, defaults=recipe.parameters, world_size=world, gpus=gpus,
        root=fp8_plan.parameters,
    )
    ctx_nvfp4 = ParameterContext(
        recipe=recipe, checkpoint=checkpoint, defaults=recipe.parameters, world_size=world, gpus=gpus,
        root=nvfp4_plan.parameters,
    )
    assert "--kv-cache-dtype" not in fp8_plan.parameters.reproduction_args(ctx_fp8)
    repro = nvfp4_plan.parameters.reproduction_args(ctx_nvfp4)
    assert repro[repro.index("--kv-cache-dtype") + 1] == "nvfp4"
    assert fp8_plan.parameters.to_dict(ctx_fp8)["kv_cache_dtype"] == "fp8"
    assert nvfp4_plan.parameters.to_dict(ctx_nvfp4)["kv_cache_dtype"] == "nvfp4"
    manifest_nvfp4 = {k: v for k, _, v in nvfp4_plan.parameters.manifest_parameters(ctx_nvfp4)}
    assert manifest_nvfp4["kv_cache_dtype"] == "nvfp4"
    assert any("KV cache NVFP4" in part for part in nvfp4_plan.parameters.status_parts(ctx_nvfp4))


@pytest.mark.parametrize("alias,world", [
    ("nemotron-bolt-24gb", 1),
    ("ergo", 4),
    ("inkling-2-mini", 1),
    ("inkling-2-small-nvfp4", 4),
    ("minimax-m3-1-flash", 4),
])
def test_kv_cache_dtype_nvfp4_accepts_sm121_and_rejects_sm103(alias, world):
    resolved = _lookup_alias(alias)
    recipe, checkpoint = resolved.recipe, resolved.checkpoint
    gpu_ids = ",".join(str(i) for i in range(world))
    args = parse_args(
        ["export", alias, "--gpus", gpu_ids, "--no-mtp", "--kv-cache-dtype", "nvfp4"],
        recipes=official_recipes(),
    )
    params = preparation.resolve_parameters(resolved, args)

    sm121_gpus = tuple(_gpu(i, free_gib=256, capability=(12, 1)) for i in range(world))
    plan_sm121 = planning.plan(recipe, checkpoint, sm121_gpus, selected=tuple(range(world)), parameters=params)
    assert plan_sm121.parameters.kv_cache_dtype.dtype == "nvfp4"

    sm103_gpus = tuple(_gpu(i, free_gib=256, capability=(10, 3)) for i in range(world))
    with pytest.raises(UsageError, match="SM120 or SM121"):
        planning.plan(recipe, checkpoint, sm103_gpus, selected=tuple(range(world)), parameters=params)


def test_inkling_parallax_does_not_expose_kv_cache_dtype():
    with pytest.raises(UsageError, match="--kv-cache-dtype is not supported"):
        parse_args(["export", "inkling-2-small-parallax", "--kv-cache-dtype", "nvfp4"], recipes=official_recipes())


def test_kv_cache_dtype_parameters_fail_closed_for_unconfigured_world_size():
    with pytest.raises(ValueError, match="duplicate nvfp4_global_page_bytes"):
        KvCacheDtypeParameters(nvfp4_global_page_bytes=((1, 524_288), (1, 524_288)))

    costs = RankCosts(state_row_bytes=4_000_000, page_bytes=524_288, graph_bytes=1 << 30)
    sm120 = (_gpu(0, free_gib=96, capability=(12, 0)), _gpu(1, free_gib=96, capability=(12, 0)))

    # Default fp8 leaves costs unchanged even without nvfp4_global_page_bytes entries.
    fp8_only = KvCacheDtypeParameters(dtype="fp8")
    ctx_tp2 = ParameterContext(world_size=2, gpus=sm120)
    fp8_only.validate(ctx_tp2)
    assert fp8_only.adjust_rank_costs(costs, ctx_tp2) == costs

    # NVFP4 with missing or empty table fails closed in both validate() and adjust_rank_costs().
    for params in (
        KvCacheDtypeParameters(dtype="nvfp4"),
        KvCacheDtypeParameters(dtype="nvfp4", nvfp4_global_page_bytes=((1, 524_288),)),
    ):
        with pytest.raises(UsageError, match="no declared global KV page byte count.*TP=2"):
            params.validate(ctx_tp2)
        with pytest.raises(UsageError, match="no declared global KV page byte count.*TP=2"):
            params.adjust_rank_costs(costs, ctx_tp2)

    # Pre-topology contexts without a world_size do not fail on the world-size table lookup.
    ctx_no_world = ParameterContext(gpus=(sm120[0],))
    nvfp4_empty = KvCacheDtypeParameters(dtype="nvfp4")
    nvfp4_empty.validate(ctx_no_world)
    assert nvfp4_empty.adjust_rank_costs(costs, ctx_no_world) == costs


def test_nemotron_h_nvfp4_pool_matches_declared_costs_and_codec_layout():
    from hyperflare_recipes.recipes.nemotron_h.bootstrap import PreparationConfig as NemotronPrepConfig
    from hyperflare_recipes.recipes.nemotron_h.config import ModelConfig as NemotronConfig, PAGE_TOKENS
    from hyperflare_recipes.recipes.nemotron_h.contract import checkpoint_encoding
    from hyperflare_recipes.recipes.nemotron_h.pool import ContinuationPool, continuation_layout, page_specs
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE as NEMOTRON_RECIPE

    raw = {
        "model_type": "nemotron_h_omni",
        "architectures": ["NemotronH_Omni_Reasoning_V3"],
        "vision_config": {},
        "img_context_token_id": 18,
        "eos_token_id": [2],
        "llm_config": {
            "model_type": "nemotron_h_puzzle",
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "layers_block_type": (["mamba", "moe"] * 4 + ["attention"]) * 8,
            "mamba_num_heads": 128,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "conv_kernel": 4,
            "n_groups": 8,
            "mamba_hidden_act": "silu",
            "mlp_hidden_act": "relu2",
            "use_bias": False,
            "mlp_bias": False,
            "attention_bias": False,
            "use_conv_bias": True,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "residual_in_fp32": False,
            "tie_word_embeddings": False,
            "sliding_window": None,
            "layer_norm_epsilon": 1e-5,
            "vocab_size": 131072,
            "max_position_embeddings": 262144,
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "moe_latent_size": 1024,
            "moe_intermediate_size": 1920,
            "moe_shared_expert_intermediate_size": 3712,
            "routed_scaling_factor": 2.5,
        },
    }
    config = NemotronConfig.from_dict(raw)
    attention_layers = [i for i, kind in enumerate(config.layers) if kind == "attention"]
    assert len(attention_layers) == 8

    for world in (1, 2):
        shard = TensorParallelShard(0, world)
        fp8_layout = continuation_layout(config, shard, kv_cache_dtype="fp8")
        nvfp4_layout = continuation_layout(config, shard, kv_cache_dtype="nvfp4")
        fp8_page = sum(shape[0] for _, shape in page_specs(config, shard, kv_cache_dtype="fp8"))
        nvfp4_page = sum(shape[0] for _, shape in page_specs(config, shard, kv_cache_dtype="nvfp4"))
        saved = fp8_page * 7 // 16
        assert nvfp4_page == fp8_page - saved
        assert nvfp4_layout.row_bytes == fp8_layout.row_bytes - saved
        assert fp8_page == NEMOTRON_RECIPE.ranks[world].page_bytes

    # Collision check at H_kv=8, D=128 where nvfp4 data plane size == PAGE_TOKENS * 512.
    assert checkpoint_encoding("cache.layer7.key", torch.uint8, (PAGE_TOKENS * 512,), kv_cache_dtype="fp8") == c.CodecEncoding.FP8_PAGE_512
    assert checkpoint_encoding("cache.layer7.key", torch.uint8, (PAGE_TOKENS * 512,), kv_cache_dtype="nvfp4") == c.CodecEncoding.BYTES
    assert checkpoint_encoding("cache.layer7.key_scales", torch.uint8, (PAGE_TOKENS * 64,), kv_cache_dtype="nvfp4") == c.CodecEncoding.BYTES

    shard1 = TensorParallelShard(0, 1)
    pool = ContinuationPool.for_model(config, slots=2, pages=2, device="cpu", shard=shard1, kv_cache_dtype="nvfp4")
    assert len(pool.pages) == 8 * 4
    k, v = pool.attention(attention_layers[0], config, shard1)
    ks, vs = pool.attention_scales(attention_layers[0], config, shard1)
    assert k.shape == (2, 128, 2, 64) and v.shape == (2, 128, 2, 64)
    assert ks.shape == (2, 128, 2, 8) and vs.shape == (2, 128, 2, 8)
    buffers = {"state_pool": pool.backing}
    regions = [
        dict(kind=p.CONTINUATION_STATE, storage=c.state_view("state_pool", pool.layout.row_bytes), tokens_per_record=1, window_tokens=0),
        *[c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE) for name, tensor in pool.pages.items()],
    ]
    layout_desc = c.codec_layout(
        pool, regions, buffers, field_encoding=partial(checkpoint_encoding, kv_cache_dtype="nvfp4")
    )
    paged_fields = [f for f in layout_desc["fields"] if f["buffer"].startswith("cache.layer")]
    assert len(paged_fields) == 32
    assert all(f["encoding"] == c.CodecEncoding.BYTES for f in paged_fields)

    with pytest.raises(ValueError, match="unsupported kv_cache_dtype"):
        NemotronPrepConfig(
            parameters=replace(NEMOTRON_RECIPE.parameters, kv_cache_dtype=KvCacheDtypeParameters(dtype="int4"))
        )


def test_nemotron_h_prepare_rank_rejects_non_sm12x_before_checkpoint_load(monkeypatch, tmp_path):
    from hyperflare_recipes.recipes.nemotron_h import bootstrap as nemotron_bootstrap
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE as NEMOTRON_RECIPE

    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (10, 3))
    config = nemotron_bootstrap.PreparationConfig(
        parameters=replace(
            NEMOTRON_RECIPE.parameters,
            speculation=None,
            kv_cache_dtype=replace(NEMOTRON_RECIPE.parameters.kv_cache_dtype, dtype="nvfp4"),
        ),
    )
    with pytest.raises(ValueError, match="requires SM120 or SM121 GPUs"):
        nemotron_bootstrap.prepare_rank(
            tmp_path / "nonexistent-checkpoint",
            config,
            rank=0,
            group=None,
            core_storage=None,
        )


def test_ergo_nvfp4_pool_matches_declared_costs_and_codec_layout():
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig as ErgoPrepConfig
    from hyperflare_recipes.recipes.ergo.config import ModelConfig as ErgoConfig
    from hyperflare_recipes.recipes.ergo.contract import checkpoint_encoding
    from hyperflare_recipes.recipes.ergo.dspark_config import DSparkConfig
    from hyperflare_recipes.recipes.ergo.pool import ContinuationPool, PAGE_TOKENS, continuation_layout, page_bytes
    from hyperflare_recipes.recipes.ergo.recipe import RECIPE as ERGO_RECIPE, _ERGO_DSPARK_RANKS, _ERGO_PLAIN_RANKS

    raw = {
        "model_type": "ergo",
        "architectures": ["ErgoForCausalLM"],
        "hidden_size": 8192,
        "num_hidden_layers": 64,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_dense_blocks": 2,
        "first_dense_intermediate_size": 16384,
        "moe_intermediate_size": 1024,
        "shared_intermediate_size": 4096,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_routed_scaling_factor": 1.0,
        "moe_routing_method": "sigmoid_topk",
        "moe_expert_output_rms_norm": True,
        "tie_word_embeddings": False,
        "local_attention_window": 512,
        "global_attention_every_n_layers": 4,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 1048576,
        "vocab_size": 131072,
    }
    plain_cfg = ErgoConfig.from_dict(raw)
    draft_cfg = DSparkConfig.from_dict(
        {
            "architectures": ["DSparkDraftModel"],
            "model_type": "qwen3",
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "hidden_size": 8192,
            "intermediate_size": 16384,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 131072,
            "draft_vocab_size": 131072,
            "num_target_layers": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "sliding_window": 512,
            "use_sliding_window": True,
            "layer_types": ["sliding_attention"] * 5,
            "markov_rank": 128,
            "markov_head_type": "vanilla",
            "dflash_config": {
                "attention_mode": "gqa",
                "projector_type": "dspark",
                "markov_head_type": "vanilla",
                "markov_rank": 128,
                "mask_token_id": 1,
                "target_layer_ids": [0, 31, 63],
            },
            "block_size": 9,
        },
        plain_cfg,
    )
    dspark_cfg = replace(plain_cfg, draft=draft_cfg)

    for cfg, base_ranks in ((plain_cfg, _ERGO_PLAIN_RANKS), (dspark_cfg, _ERGO_DSPARK_RANKS)):
        for world in (4, 8, 16):
            shard = TensorParallelShard(0, world)
            fp8_page = page_bytes(cfg, shard, kv_cache_dtype="fp8")
            nvfp4_page = page_bytes(cfg, shard, kv_cache_dtype="nvfp4")
            fp8_layout = continuation_layout(cfg, shard, kv_cache_dtype="fp8")
            nvfp4_layout = continuation_layout(cfg, shard, kv_cache_dtype="nvfp4")
            saved = dict(ERGO_RECIPE.parameters.kv_cache_dtype.nvfp4_global_page_bytes)[world] * 7 // 16
            assert fp8_page == base_ranks[world].page_bytes
            assert fp8_layout.row_bytes == base_ranks[world].state_row_bytes
            assert nvfp4_page == fp8_page - saved
            assert nvfp4_layout.row_bytes == fp8_layout.row_bytes - saved

    # Codec collision check: global NVFP4 -> BYTES, local FP8 ring -> FP8_PAGE_512, DSpark draft -> BFLOAT16.
    assert checkpoint_encoding("cache.layer3.key", torch.uint8, (PAGE_TOKENS * 512,), kv_cache_dtype="fp8") == c.CodecEncoding.FP8_PAGE_512
    assert checkpoint_encoding("cache.layer3.key", torch.uint8, (PAGE_TOKENS * 512,), kv_cache_dtype="nvfp4") == c.CodecEncoding.BYTES
    assert checkpoint_encoding("cache.layer3.key_scales", torch.uint8, (PAGE_TOKENS * 64,), kv_cache_dtype="nvfp4") == c.CodecEncoding.BYTES
    assert checkpoint_encoding("layer0.key", torch.float8_e4m3fn, (512, 4, 128), kv_cache_dtype="nvfp4") == c.CodecEncoding.FP8_PAGE_512
    assert checkpoint_encoding("cache.draft0.key", torch.uint8, (PAGE_TOKENS * 2 * 128 * 2,), kv_cache_dtype="nvfp4") == c.CodecEncoding.BFLOAT16

    pool = ContinuationPool.allocate(dspark_cfg, TensorParallelShard(0, 4), slots=2, pages=2, device="cpu", kv_cache_dtype="nvfp4")
    for kind in ("key", "value"):
        assert pool.cache(3, kind).shape == (2, 128, 2, 64) and pool.cache(3, kind).dtype == torch.uint8
        assert pool.cache_scales(3, kind).shape == (2, 128, 2, 8) and pool.cache_scales(3, kind).dtype == torch.uint8
    assert pool.cache(3, "key").data_ptr() == pool.pages["layer3.key"].data_ptr()
    assert pool.cache(3, "value").data_ptr() == pool.pages["layer3.value"].data_ptr()
    assert pool.cache_scales(3, "key").data_ptr() == pool.pages["layer3.key_scales"].data_ptr()
    assert pool.cache_scales(3, "value").data_ptr() == pool.pages["layer3.value_scales"].data_ptr()
    with pytest.raises(ValueError, match="unsupported KV plane kind"):
        pool.cache(3, "invalid")
    with pytest.raises(ValueError, match="unsupported KV plane kind"):
        pool.cache_scales(3, "invalid")
    assert pool.cache(0, "key").dtype == torch.float8_e4m3fn and pool.cache_scales(0, "key") is None
    assert pool.draft_cache(0, "key").dtype == torch.bfloat16
    buffers = {"state_pool": pool.backing}
    regions = [
        dict(kind=p.CONTINUATION_STATE, storage=c.state_view("state_pool", pool.layout.row_bytes), tokens_per_record=1, window_tokens=0),
        *[c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE) for name, tensor in pool.pages.items()],
    ]
    layout_desc = c.codec_layout(
        pool, regions, buffers, field_encoding=partial(checkpoint_encoding, kv_cache_dtype="nvfp4")
    )
    by_buf = {f["buffer"]: f["encoding"] for f in layout_desc["fields"] if f["buffer"].startswith("cache.")}
    assert all(enc == c.CodecEncoding.BYTES for buf, enc in by_buf.items() if buf.startswith("cache.layer"))
    assert all(enc == c.CodecEncoding.BFLOAT16 for buf, enc in by_buf.items() if buf.startswith("cache.draft"))

    with pytest.raises(ValueError, match="unsupported kv_cache_dtype"):
        ErgoPrepConfig(
            parameters=replace(ERGO_RECIPE.parameters, kv_cache_dtype=KvCacheDtypeParameters(dtype="int4"))
        )


def test_inkling2_small_and_mini_nvfp4_pool_identity_and_codec_layout():
    from hyperflare_recipes.recipes.inkling2.bootstrap import (
        PreparationConfig as InklingPrepConfig,
        preparation_identity,
        preparation_identity_payload,
    )
    from hyperflare_recipes.recipes.inkling2.config import ModelConfig as InklingConfig
    from hyperflare_recipes.recipes.inkling2.contract import checkpoint_encoding
    from hyperflare_recipes.recipes.inkling2.pool import (
        ContinuationPool,
        PAGE_TOKENS,
        RankGeometry,
        continuation_layout,
        page_specs,
    )
    from hyperflare_recipes.recipes.inkling2.recipe import MINI_RECIPE, RECIPE as INKLING_RECIPE

    # Small (TP4)
    small_raw = json.loads((_FIXTURES / "inkling2_small_nvfp4_config.json").read_text())
    small_cfg = InklingConfig.from_dict(small_raw)
    small_geom = RankGeometry.of(small_cfg.text, 4)
    for draft, base_costs in ((None, INKLING_RECIPE.plain_ranks[4]), (small_cfg.draft, INKLING_RECIPE.ranks[4])):
        fp8_page = sum(s[0] for _, s in page_specs(small_cfg.text, small_geom, draft, kv_cache_dtype="fp8"))
        nvfp4_page = sum(s[0] for _, s in page_specs(small_cfg.text, small_geom, draft, kv_cache_dtype="nvfp4"))
        fp8_layout = continuation_layout(small_cfg.text, small_geom, draft, kv_cache_dtype="fp8")
        nvfp4_layout = continuation_layout(small_cfg.text, small_geom, draft, kv_cache_dtype="nvfp4")
        assert fp8_page == base_costs.page_bytes
        assert fp8_layout.row_bytes == base_costs.state_row_bytes
        assert nvfp4_page == fp8_page - 229_376
        assert nvfp4_layout.row_bytes == fp8_layout.row_bytes - 229_376

    # Mini (TP1)
    mini_raw = json.loads((_FIXTURES / "inkling2_mini_config.json").read_text())
    mini_raw["quantization_config"] = json.loads((_FIXTURES / "inkling2_mini_quant_config.json").read_text())
    mini_cfg = InklingConfig.from_dict(mini_raw)
    mini_cache = mini_cfg.text.cache_config
    mini_geom = RankGeometry.of(mini_cache, 1)
    for draft, base_costs in ((None, MINI_RECIPE.plain_ranks[1]), (mini_cfg.draft, MINI_RECIPE.ranks[1])):
        fp8_page = sum(s[0] for _, s in page_specs(mini_cache, mini_geom, draft, kv_cache_dtype="fp8"))
        nvfp4_page = sum(s[0] for _, s in page_specs(mini_cache, mini_geom, draft, kv_cache_dtype="nvfp4"))
        fp8_layout = continuation_layout(mini_cache, mini_geom, draft, kv_cache_dtype="fp8")
        nvfp4_layout = continuation_layout(mini_cache, mini_geom, draft, kv_cache_dtype="nvfp4")
        assert fp8_page == base_costs.page_bytes
        assert fp8_layout.row_bytes == base_costs.state_row_bytes
        assert nvfp4_page == fp8_page - 917_504
        assert nvfp4_layout.row_bytes == fp8_layout.row_bytes - 917_504

    # Collision check: Mini has H_kv=8, D=128 -> NVFP4 data plane is 128*8*64 == PAGE_TOKENS * 512.
    assert checkpoint_encoding("cache.layer5.key", torch.uint8, (PAGE_TOKENS * 512,), kv_cache_dtype="fp8") == c.CodecEncoding.FP8_PAGE_512
    assert checkpoint_encoding("cache.layer5.key", torch.uint8, (PAGE_TOKENS * 512,), kv_cache_dtype="nvfp4") == c.CodecEncoding.BYTES
    assert checkpoint_encoding("cache.layer5.key_scales", torch.uint8, (PAGE_TOKENS * 64,), kv_cache_dtype="nvfp4") == c.CodecEncoding.BYTES
    assert checkpoint_encoding("cache.draft2.key", torch.uint8, (PAGE_TOKENS * 512,), kv_cache_dtype="nvfp4") == c.CodecEncoding.FP8_PAGE_512
    assert checkpoint_encoding("layer0.key", torch.float8_e4m3fn, (1152, 4, 128), kv_cache_dtype="nvfp4") == c.CodecEncoding.FP8_PAGE_512

    pool = ContinuationPool.allocate(mini_cache, mini_geom, slots=2, pages=2, device="cpu", draft=mini_cfg.draft, kv_cache_dtype="nvfp4")
    for kind in ("key", "value"):
        assert pool.cache(5, kind).shape == (2, 128, 8, 64) and pool.cache(5, kind).dtype == torch.uint8
        assert pool.cache_scales(5, kind).shape == (2, 128, 8, 8) and pool.cache_scales(5, kind).dtype == torch.uint8
    assert pool.cache(5, "key").data_ptr() == pool.pages["layer5.key"].data_ptr()
    assert pool.cache(5, "value").data_ptr() == pool.pages["layer5.value"].data_ptr()
    assert pool.cache_scales(5, "key").data_ptr() == pool.pages["layer5.key_scales"].data_ptr()
    assert pool.cache_scales(5, "value").data_ptr() == pool.pages["layer5.value_scales"].data_ptr()
    with pytest.raises(ValueError, match="unsupported KV plane kind"):
        pool.cache(5, "invalid")
    with pytest.raises(ValueError, match="unsupported KV plane kind"):
        pool.cache_scales(5, "invalid")
    assert pool.key(1, draft=True).dtype == torch.float8_e4m3fn
    buffers = {"state_pool": pool.backing}
    regions = [
        dict(kind=p.CONTINUATION_STATE, storage=c.state_view("state_pool", pool.layout.row_bytes), tokens_per_record=1, window_tokens=0),
        *[c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE) for name, tensor in pool.pages.items()],
    ]
    layout_desc = c.codec_layout(
        pool, regions, buffers, field_encoding=partial(checkpoint_encoding, kv_cache_dtype="nvfp4")
    )
    by_buf = {f["buffer"]: f["encoding"] for f in layout_desc["fields"] if f["buffer"].startswith("cache.")}
    assert sum(1 for buf in by_buf if buf.startswith("cache.layer")) == 8 * 4
    assert all(enc == c.CodecEncoding.BYTES for buf, enc in by_buf.items() if buf.startswith("cache.layer"))
    # Draft global layer (draft1) stays FP8.
    assert "cache.draft1.key" in by_buf and "cache.draft1.value" in by_buf

    # Preparation identity preserves legacy FP8 hash and distinguishes NVFP4.
    fp8_payload = preparation_identity_payload(mini_cfg, ["h0"], world_size=1, decoder_layers=24)
    assert "kv_cache_dtype" not in fp8_payload
    nvfp4_payload = preparation_identity_payload(mini_cfg, ["h0"], world_size=1, decoder_layers=24, kv_cache_dtype="nvfp4")
    assert nvfp4_payload["kv_cache_dtype"] == "nvfp4"
    assert preparation_identity(mini_cfg, ["h0"], world_size=1, decoder_layers=24) != preparation_identity(
        mini_cfg, ["h0"], world_size=1, decoder_layers=24, kv_cache_dtype="nvfp4"
    )

    with pytest.raises(ValueError, match="unsupported kv_cache_dtype"):
        InklingPrepConfig(
            devices=(0,),
            parameters=replace(MINI_RECIPE.parameters, kv_cache_dtype=KvCacheDtypeParameters(dtype="int4")),
        )


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("softmax_scale", [None, 1.0])
def test_nvfp4_softmax_scale_forwarding_omits_none_and_forwards_explicit(monkeypatch, decode, softmax_scale):
    from types import SimpleNamespace
    import hyperflare_recipes.components.paged_attention as pa

    bound_kwargs = []
    fake_plan = SimpleNamespace(handle=123, workspace_bytes=0, scratch_specs=lambda: [])

    class _FakeBackend:
        def supports(self, **kwargs):
            return True

        def bind(self, plan, **kwargs):
            bound_kwargs.append(dict(kwargs))
            return ("bound", plan, kwargs)

        def run(self, bound):
            return None

    fake_backend = _FakeBackend()
    monkeypatch.setattr(pa, "paged_decode", fake_backend)
    monkeypatch.setattr(pa, "paged_nvfp4", fake_backend)
    monkeypatch.setattr(pa, "plan_from_handle", lambda handle: fake_plan)

    q = torch.empty((2, 8, 128), dtype=torch.bfloat16)
    key = torch.empty((2, 128, 2, 64), dtype=torch.uint8)
    val = torch.empty((2, 128, 2, 64), dtype=torch.uint8)
    ks = torch.empty((2, 128, 2, 8), dtype=torch.uint8)
    vs = torch.empty((2, 128, 2, 8), dtype=torch.uint8)
    pages = torch.zeros((2, 2), dtype=torch.int32)
    lengths = torch.ones((2,), dtype=torch.int32)
    cu = torch.tensor([0, 1, 2], dtype=torch.int32)
    out = torch.empty_like(q)

    pa._attend_nvfp4(
        q, key, ks, val, vs, pages, lengths, cu, None, out, [],
        123, decode, None, None, None, softmax_scale,
    )
    assert len(bound_kwargs) == 1
    if softmax_scale is None:
        assert "softmax_scale" not in bound_kwargs[0]
    else:
        assert bound_kwargs[0]["softmax_scale"] == softmax_scale
