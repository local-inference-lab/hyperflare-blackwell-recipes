# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Declared recipe costs against the layouts and checkpoints they describe."""

import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ignition import planning
from ignition.parameters import SpeculationParameters
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters, StreamOverlapParameters
from hyperflare_recipes.recipes import recipes, resolve

HUB = Path.home() / ".cache/huggingface/hub"
QWEN = resolve("qwen3.8-flash")
GLM = resolve("glm-5.3-flash")


@pytest.mark.parametrize("alias,drafts,graphs", [
    ("glm-5.3-flash", 5, 27),
    ("step5-preview-nvfp4", 3, 21),
])
def test_rectangular_recipe_defaults_prepare_bounded_speculative_coverage(alias, drafts, graphs):
    from importlib import import_module

    recipe = resolve(alias).recipe
    selected = recipe.speculation
    config = import_module(f"hyperflare_recipes.recipes.{recipe.name}.bootstrap").PreparationConfig(
        parameters=recipe.parameters,
    )
    assert config.max_active == 32 and config.speculative_token_capacity == 128
    assert selected.draft_tokens == drafts and not selected.packed_verification
    shapes = set(config.speculative_shapes)
    assert len(shapes) == graphs
    assert {(batch, 1) for batch in (1, 2, 4, 8, 16, 32)} <= shapes
    assert {(batch, drafts + 1) for batch in (1, 2, 4, 8, 16)} <= shapes
    assert {(32, width) for width in config.speculative_widths if 32 * width <= 128} <= shapes
    assert all(batch * width <= 128 for batch, width in shapes)


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_qwen_state_rows_and_pages_match_the_prepared_layouts(world_size):
    import torch
    from b12x.attention import qsa

    from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout

    recipe = QWEN.recipe
    assert recipe.speculation == SpeculationParameters(
        draft_tokens=5, max_draft_tokens=7, token_capacity=128, packed_verification=True, graph_budget=64,
        method="mtp", supported_methods=("mtp", "dflash2"),
    ) and recipe.max_draft_tokens == 7
    assert recipe.speculation.adaptive

    def layer(speculative_tokens):
        geometry = qsa.cache_requirements(main_page_size=recipe.page_tokens, position_axes=3,
                                          kv_heads=max(1, 2 // world_size),
                                          max_speculative_tokens=speculative_tokens, kv_dtype=torch.float8_e4m3fn)
        return sum(math.prod(shape) * dtype.itemsize for shape, dtype in (
            (geometry.main_k_page_shape, geometry.kv_dtype), (geometry.main_v_page_shape, geometry.kv_dtype),
            (geometry.compressed_page_shape, torch.bfloat16)))

    # Layers 3, 7, ..., 47 each own one page pool; learned drafts add the draft layer's.
    target = len(range(3, 48, 4))
    for speculation, tokens, layers in ((recipe.speculation, 7, target + 1), (None, 0, target)):
        costs = recipe.costs(world_size, speculation)
        assert costs.state_row_bytes == HybridStateLayout.build(
            speculative_tokens=tokens, world_size=world_size).row_bytes
        assert costs.page_bytes == layers * layer(tokens)


@pytest.mark.parametrize("alias,world_size", [("qwen3.8-27b", 1), ("kimi-k3", 16),
    ("mimo-v2.6-pro-mopd", 2), ("mimo-v2.6-pro-mopd", 4), ("mimo-v2.6-pro-mopd", 8),
    ("mimo-v2.6-flash-mopd", 2), ("mimo-v2.6-flash-mopd", 4),
    ("mimo-v2.6-flash-rl", 2), ("mimo-v2.6-flash-rl", 4), ("nemotron-bolt-24gb", 1)])
@pytest.mark.parametrize("drafting", [False, True])
def test_fp8_cache_views_and_planned_bytes(alias, world_size, drafting):
    from dataclasses import replace
    from importlib import import_module

    import torch
    from hyperflare_recipes.components.parallel import TensorParallelShard

    model = resolve(alias)
    if drafting and model.recipe.speculation is None:
        pytest.skip("recipe has no learned draft")
    snapshot = model.snapshot(HUB)
    if not (snapshot / "config.json").is_file():
        pytest.skip("checkpoint metadata is not installed")
    prefix = f"hyperflare_recipes.recipes.{model.recipe.name}"
    config = import_module(prefix + ".config").ModelConfig.load(snapshot)
    if drafting and model.recipe.name == "kimi3":
        from .test_kimi3 import DRAFT
        from hyperflare_recipes.recipes.kimi3.config import DSparkConfig

        if not (DRAFT / "config.json").is_file():
            pytest.skip("Red Hat DSpark checkpoint metadata is not installed")
        config = replace(config, draft=DSparkConfig.load(DRAFT, config))
    if drafting and model.recipe.name in ("nemotron_h", "qwen38_dense"):
        draft = import_module(prefix + ".draft_config")
        draft_snapshot = HUB / f"models--{draft.REPOSITORY.replace('/', '--')}" / "snapshots" / draft.REVISION
        if not (draft_snapshot / "config.json").is_file():
            pytest.skip("draft checkpoint metadata is not installed")
        config = replace(config, draft=draft.DraftConfig.load(draft_snapshot, config))
    module = import_module(prefix + ".pool")
    if model.recipe.name == "mimo_v2":
        shard = TensorParallelShard(0, world_size)
        pool = module.ContinuationPool.allocate(config, shard, 2, 3, "meta", dflash=drafting)
        caches = [pool.cache(layer, kind) for layer in range(config.layers) for kind in ("key", "value")]
    elif model.recipe.name == "kimi3":
        # Decode context parallelism spreads each page's positions over every rank, as preparation lays it out.
        pool = module.ContinuationPool.for_model(config, world_size, 2, 3, "meta",
            speculative_tokens=model.recipe.speculation.draft_tokens if drafting else 0)
        caches = [pool.attention(layer) for layer, kind in enumerate(config.layers) if kind == "mla"]
    elif model.recipe.name == "qwen38_dense":
        pool = module.ContinuationPool.for_model(config, 2, 3, "meta", mtp=drafting)
        layers = [i for i, kind in enumerate(config.layers) if kind == "full_attention"]
        caches = [cache for layer in layers
                  for cache in pool.attention(layer, config)]
    else:
        pool = module.ContinuationPool.for_model(config, 2, 3, "meta")
        caches = [cache for layer, kind in enumerate(config.layers) if kind in ("attention", "full_attention")
                  for cache in pool.attention(layer, config)]
    draft_caches = [pool.reserved_region(region.name) for region in pool.layout.regions
                    if region.name.startswith("draft") and region.name.endswith((".key", ".value"))]
    if model.recipe.name == "kimi3":
        assert len(draft_caches) == (2 * config.draft.layers if drafting else 0)
        assert all(cache.dtype == torch.bfloat16 for cache in draft_caches)
    else:
        caches.extend(draft_caches)
    assert caches and all(cache.dtype == torch.float8_e4m3fn for cache in caches)
    costs = model.recipe.costs(world_size, model.recipe.speculation if drafting else None, model.checkpoint)
    assert pool.layout.row_bytes == costs.state_row_bytes
    assert sum(page[0].nbytes for page in pool.pages.values()) == costs.page_bytes


@pytest.mark.parametrize("world_size", [2, 4])
def test_glm_state_rows_and_pages_match_the_continuation_pool(world_size):
    from hyperflare_recipes.recipes.glm53.pool import continuation_layout

    recipe = GLM.recipe
    assert recipe.speculation == SpeculationParameters(
        draft_tokens=5, max_draft_tokens=7, token_capacity=128, method="mtp", supported_methods=("mtp", "dflash2"),
    ) and recipe.max_draft_tokens == 7
    assert recipe.page_tokens == 256
    layer_types = tuple("indexed_attention" if index % 4 == 3 else "linear_attention" for index in range(45))
    target = layer_types.count("indexed_attention")
    # Learned drafts add the draft layer's latent and index pages to the target's.
    for speculation, layers in ((recipe.speculation, target + 1), (None, target)):
        costs = recipe.costs(world_size, speculation)
        assert costs.state_row_bytes == continuation_layout(
            layer_types, world_size, mtp=speculation is not None).row_bytes
        assert costs.page_bytes == layers * (4 * 64 * 528 + 64 * 132)
        # Context parallelism places 256 records of each page on every rank.
        assert costs.page_tokens == 256 * world_size


@pytest.mark.parametrize("model", [QWEN, GLM])
def test_weights_exclude_the_draft_model_unless_drafts_are_learned(model):
    recipe, checkpoint = model.recipe, model.checkpoint
    world = recipe.tensor_parallel[0]
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY

    learned = recipe.weights_bytes(checkpoint, world, recipe.parameters)
    loaded = checkpoint.device_bytes + checkpoint.expansion_bytes
    router_pad = (
        QWEN38_GEOMETRY.num_hidden_layers * 15 * QWEN38_GEOMETRY.hidden_size * 2
        if model is QWEN and QWEN38_GEOMETRY.num_experts % 16 == 0
        else 0
    )
    assert learned == -(-loaded // world) + router_pad and 0 < checkpoint.draft_bytes < checkpoint.device_bytes
    for speculation in (None,):
        assert recipe.weights_bytes(checkpoint, world, replace(recipe.parameters, speculation=speculation)) == -(
            -(loaded - checkpoint.draft_bytes) // world) + router_pad
    # Both recipes commit verified tokens into one live recurrent row.
    assert recipe.live_rows(4, recipe.speculation) == 1 + 4
    assert recipe.live_rows(4, None) == 1 + 4


@pytest.mark.parametrize("alias", ["glm-5.3-flash", "glm-5.3-flash-nvfp4"])
def test_glm_stored_bytes_match_the_cached_checkpoint(alias):
    model = resolve(alias)
    if not model.cached(HUB):
        pytest.skip("the pinned GLM revision is not in the hub cache")
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    tensors = inspect_indexed_checkpoint(model.snapshot(HUB)).tensors.values()
    checkpoint = model.checkpoint
    assert checkpoint.stored_bytes == sum(tensor.nbytes for tensor in tensors)
    assert checkpoint.device_bytes == sum(tensor.nbytes for tensor in tensors)
    assert checkpoint.mapped_host_bytes == 0
    assert checkpoint.draft_bytes == sum(
        tensor.nbytes for tensor in tensors if tensor.name.startswith("model.language_model.layers.45."))


_DEFAULT = object()


def fitted(model, gpus, *, concurrency=4, reserve_bytes=0, prefill_chunk=None,
           speculation=_DEFAULT, stream_overlap=None, expert_scale_compression=_DEFAULT):
    devices = tuple(planning.Gpu(index, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{index}", 96 << 30, 95 << 30, (12, 0))
                    for index in range(gpus))
    updates = {"max_concurrency": concurrency}
    if prefill_chunk is not None:
        updates["prefill_chunk"] = prefill_chunk
    if speculation is not _DEFAULT:
        updates["speculation"] = speculation
    if stream_overlap is not None:
        updates["stream_overlap"] = StreamOverlapParameters(enabled=stream_overlap)
    if expert_scale_compression is not _DEFAULT:
        encoding = None if expert_scale_compression == "native" else expert_scale_compression
        if expert_scale_compression is not None:
            updates["expert_scale_compression"] = ExpertScaleCompressionParameters(encoding=encoding)
    params = replace(model.recipe.parameters, **updates)
    return planning.fit(model.recipe, model.checkpoint, devices, parameters=params, reserve_bytes=reserve_bytes)


@pytest.mark.parametrize("alias", ["glm-5.3-flash", "glm-5.3-flash-nvfp4"])
@pytest.mark.parametrize("world_size", [2, 4])
def test_glm_plans_one_full_token_embedding_per_rank(alias, world_size):
    model = resolve(alias)
    plan = fitted(model, world_size)
    # The checkpoint stores one BF16 embedding, shared by target and draft on each rank.
    embedding = 154_880 * 4096 * 2
    loaded = model.checkpoint.device_bytes + model.checkpoint.expansion_bytes
    assert world_size * plan.weights_bytes == loaded + (world_size - 1) * embedding


def test_glm_tp2_rejects_a_budget_that_only_fits_sharded_embeddings():
    assert not fitted(GLM, 2, reserve_bytes=4 << 30).fits


@pytest.mark.parametrize("compile_forwards", [False, True])
@pytest.mark.parametrize("concurrency", [1, 5, 32, 64])
def test_qwen_adapter_configures_the_bootstrap_from_a_plan(monkeypatch, tmp_path, compile_forwards, concurrency):
    from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout

    seen = {}

    def prepare_model(snapshot, config, *, progress, compile_decoder):
        seen.update(snapshot=snapshot, config=config, compile_decoder=compile_decoder)
        return "prepared"

    monkeypatch.setattr("hyperflare_recipes.recipes.qwen38.bootstrap.prepare_model", prepare_model)
    plan = fitted(QWEN, 1, concurrency=concurrency, reserve_bytes=2 << 30)
    assert QWEN.recipe.prepare(tmp_path, plan, compile_forwards=compile_forwards, kernel_cache=tmp_path / "kernels",
                               progress=None) == "prepared"
    config = seen["config"]
    assert seen["compile_decoder"] is compile_forwards and config.compile_decoder is compile_forwards
    assert config.devices == (0,) and config.max_active == concurrency and config.mtp
    assert (config.speculative_widths, config.speculative_fixed_width) == ((1, 2, 3, 4, 5, 6), None)
    assert config.speculative_token_capacity == 128
    assert (min(config.request_capacity, 16), 6) in config.speculative_shapes
    if concurrency >= 32:
        assert (32, 6) in config.speculative_shapes
        assert (32, 6, 128) in config.speculative_round_shapes
    assert config.pages is None and config.context == plan.recipe.context
    assert config.preparation_pages == plan.prefill_chunk // 64 + 2 * config.request_capacity
    assert config.prefill_chunk_size == plan.prefill_chunk == 4096 and config.kernel_cache == tmp_path / "kernels"
    assert config.headroom_bytes == planning.HEADROOM_BYTES + (2 << 30)
    layout = HybridStateLayout.build(speculative_tokens=7, world_size=1)
    assert layout.snapshot_capacity(config.snapshot_budget_bytes) == plan.snapshots
    # The pool holds a null row, one live row per slot, and the snapshot rows.
    assert 1 + config.request_capacity + plan.snapshots == plan.live_rows + plan.cache_states


def test_qwen_adapter_passes_speculation_overrides(monkeypatch, tmp_path):
    from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout

    seen = []
    monkeypatch.setattr("hyperflare_recipes.recipes.qwen38.bootstrap.prepare_model",
                        lambda snapshot, config, *, progress, compile_decoder: seen.append(config))

    def configured(speculation):
        plan = fitted(QWEN, 1, speculation=speculation)
        QWEN.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None)
        return plan, seen.pop()

    plan, config = configured(SpeculationParameters(2, max_draft_tokens=7, adaptive=False, method="mtp",
                                                    supported_methods=("mtp", "dflash2")))
    assert config.mtp and (config.speculative_widths, config.speculative_fixed_width) == ((1, 2, 3), 3)
    assert config.speculative_shapes == tuple((b, w) for b in (1, 2, 4) for w in (3, 2, 1) if w == 1 or b * w <= 4)

    plan, config = configured(None)
    assert not config.mtp
    layout = HybridStateLayout.build(speculative_tokens=0, world_size=1)
    assert layout.row_bytes == plan.costs.state_row_bytes
    assert layout.snapshot_capacity(config.snapshot_budget_bytes) == plan.snapshots
    # Without speculation the pool holds a null row, one live row per slot, and the snapshot rows.
    assert 1 + config.request_capacity + plan.snapshots == plan.live_rows + plan.cache_states


GLM_TEMPLATE = {"text": "annotated template", "sha256": "0" * 64}


@pytest.fixture
def glm_template(monkeypatch):
    """Replace the GLM chat-template resolution that preparation performs before any rank starts."""
    calls = []
    monkeypatch.setattr("hyperflare_recipes.recipes.glm53.frontend.chat_template_asset",
                        lambda snapshot, *, cache_dir=None: calls.append((snapshot, cache_dir)) or GLM_TEMPLATE)
    return calls


def test_glm_template_failure_stops_preparation_before_a_rank_group_starts(monkeypatch, tmp_path):
    from ignition.errors import FetchError

    def offline(snapshot, *, cache_dir=None):
        raise FetchError("offline")

    monkeypatch.setattr("hyperflare_recipes.recipes.glm53.frontend.chat_template_asset", offline)
    monkeypatch.setattr("ignition.preparation.rank_group.prepare_group",
                        lambda *args, **options: pytest.fail("a rank group started"))
    for ranks in (1, 4):
        with pytest.raises(FetchError, match="offline"):
            GLM.recipe.prepare(tmp_path, fitted(GLM, ranks), compile_forwards=True, kernel_cache=None, progress=None)


@pytest.mark.parametrize("declaration,speculating,refused", [
    ({"group_size": 32, "quant_algo": "MXFP8"}, True, True),
    ({"group_size": 32, "quant_algo": "MXFP8"}, False, False),
    ({"group_size": 16, "quant_algo": "W4A16_NVFP4"}, True, False)])
def test_glm_sm103_refusal_of_mxfp8_draft_experts_precedes_any_rank(monkeypatch, tmp_path, glm_template,
                                                                  declaration, speculating, refused):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {"model.language_model.layers.45.mlp.experts": declaration}}}))
    started = []
    monkeypatch.setattr("ignition.preparation.rank_group.prepare_group",
                        lambda *args, **options: started.append(args) or "group")
    plan = fitted(GLM, 4, speculation=GLM.recipe.speculation if speculating else None)
    plan = replace(plan, gpus=tuple(replace(gpu, capability=(10, 3)) for gpu in plan.gpus))
    if refused:
        with pytest.raises(ValueError, match="draft layer stores MXFP8 experts.*--no-mtp"):
            GLM.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None)
        assert not started
    else:
        assert GLM.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None) == "group"


def test_tensor_parallel_adapters_prepare_a_rank_group(monkeypatch, tmp_path, glm_template):
    seen = []
    monkeypatch.setattr("ignition.preparation.rank_group.prepare_group",
                        lambda snapshot, config, prepare, *, progress, core_storage=None, ranks=None, checkpoint=None:
                        seen.append((config, prepare, ranks, checkpoint)) or "group")
    from hyperflare_recipes.recipes.glm53 import bootstrap as glm
    from hyperflare_recipes.recipes.qwen38 import bootstrap as qwen

    plan = fitted(QWEN, 2)
    assert QWEN.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None) == "group"
    config, prepare, ranks, _ = seen.pop()
    assert prepare is qwen.prepare_rank and config.devices == (0, 1) and config.pages is None
    assert config.hosts is None and ranks is None

    # Across hosts, each rank prepares on its own host's GPU 0 through rank zero's rendezvous.
    rendezvous = SimpleNamespace(hosts=("boot-a", "boot-b"))
    QWEN.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None, ranks=rendezvous)
    config, prepare, ranks, checkpoint = seen.pop()
    assert config.devices == (0, 0) and config.hosts == ("boot-a", "boot-b")
    assert ranks is rendezvous and checkpoint == plan.checkpoint

    plan = fitted(GLM, 4, concurrency=2, prefill_chunk=2048)
    assert GLM.recipe.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=tmp_path, progress=None) == "group"
    config, prepare, _, _ = seen.pop()
    assert prepare is glm.prepare_rank and config.devices == (0, 1, 2, 3)
    # The template is resolved once, in the calling process, and carried to every rank.
    assert glm_template == [(tmp_path.resolve(), plan.hub_cache)] and config.chat_template is GLM_TEMPLATE
    # Like Qwen, GLM pages fill the memory measured after graph capture, at least the plan's minimum.
    assert (config.max_active, config.pages, config.minimum_pages, config.context) == (
        2, None, plan.minimum_pages, plan.context)
    assert config.compile_decoder is False and config.kernel_cache == tmp_path and config.context_parallel
    assert config.page_tokens == plan.page_tokens == 1024 and config.context % config.page_tokens == 0
    assert config.page_capacity == plan.minimum_pages and config.prefill_chunk_size == 2048
    assert config.mtp and (config.speculative_widths, config.speculative_fixed_width) == ((1, 2, 4, 6), None)

    plan = fitted(GLM, 4, speculation=SpeculationParameters(2, max_draft_tokens=7, adaptive=False))
    GLM.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None)
    config, *_ = seen.pop()
    assert config.mtp and (config.speculative_widths, config.speculative_fixed_width) == ((1, 2, 3), 3)

    plan = fitted(GLM, 4, speculation=None)
    GLM.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None)
    config, *_ = seen.pop()
    assert config.mtp is False and config.page_capacity == plan.minimum_pages

    # MiMo ranks on separate hosts also prepare on GPU 0 and receive the planned checkpoint.
    from hyperflare_recipes.recipes.mimo_v2 import bootstrap as mimo

    flash = resolve("mimo-v2.6-flash-rl")
    plan = fitted(flash, 2, concurrency=8)
    assert flash.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None) == "group"
    config, prepare, ranks, checkpoint = seen.pop()
    assert prepare is mimo.prepare_rank and config.devices == (0, 1) and config.hosts is None
    assert ranks is None and checkpoint == plan.checkpoint and config.dflash
    flash.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None, ranks=rendezvous)
    config, prepare, ranks, checkpoint = seen.pop()
    assert config.devices == (0, 0) and config.hosts == ("boot-a", "boot-b")
    assert ranks is rendezvous and checkpoint == plan.checkpoint
    assert not config.roce_ring and not config.roce_chain


def test_flash_checkpoint_declares_the_sizes_its_shards_divide():
    from ignition.errors import CapacityError

    flash, pro = resolve("mimo-v2.6-flash-rl"), resolve("mimo-v2.6-pro-mopd")
    recipe = flash.recipe
    assert recipe.checkpoint_tensor_parallel(pro.checkpoint) == recipe.tensor_parallel == (2, 4, 8)
    assert recipe.checkpoint_tensor_parallel(flash.checkpoint) == (2, 4)
    assert recipe.served_name(pro.checkpoint) == "MiMo-V2.6-Pro-MOPD"
    assert recipe.served_name(flash.checkpoint) == "MiMo-V2.6-Flash-RL"
    for world in (2, 4):
        with_drafts, plain = recipe.costs(world, recipe.speculation, flash.checkpoint), recipe.costs(world, None, flash.checkpoint)
        assert with_drafts.page_bytes == plain.page_bytes and with_drafts.state_row_bytes > plain.state_row_bytes
        assert with_drafts.graph_bytes == recipe.costs(world, recipe.speculation).graph_bytes
    # Eight GPUs select a size the Flash checkpoint's four fused-QKV shards do not divide.
    gpus = tuple(planning.Gpu(index, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{index}", 96 << 30, 95 << 30, (12, 0))
                 for index in range(8))
    with pytest.raises(CapacityError, match="needs 2 or 4 GPUs; 8 selected"):
        planning.plan(recipe, flash.checkpoint, gpus, selected=tuple(range(8)),
                      parameters=replace(recipe.parameters, max_concurrency=4), reserve_bytes=0)
    planning.plan(recipe, pro.checkpoint, gpus, selected=tuple(range(8)),
                  parameters=replace(recipe.parameters, max_concurrency=4), reserve_bytes=0)


def test_checkpoint_costs_stay_within_the_recipe_sizes():
    from dataclasses import replace

    from ignition.declaration import RankCosts

    flash = resolve("mimo-v2.6-flash-rl")
    recipe, checkpoint = flash.recipe, flash.checkpoint
    costs = {world: RankCosts(1, 1, 1) for world in (2, 3)}
    with pytest.raises(ValueError, match="sizes its recipe does not serve"):
        replace(recipe, checkpoints=(replace(checkpoint, ranks=costs, plain_ranks=costs),))
    with pytest.raises(ValueError, match="with and without speculation for different sizes"):
        replace(recipe, checkpoints=(replace(checkpoint, plain_ranks={2: RankCosts(1, 1, 1)}),))
    with pytest.raises(ValueError, match="with and without speculation for different sizes"):
        replace(recipe, checkpoints=(replace(checkpoint, ranks=None),))


def test_recipes_declare_whether_they_overlap_branches():
    overlapping = {
        alias: getattr(resolve(alias).recipe.parameters, "stream_overlap", None) is not None
        for alias in (
            "qwen3.8-flash", "glm-5.3-flash", "deepseek-v4-flash", "deepseek-v4.1-flash", "mimo-v2.6-pro-mopd",
            "mimo-v2.6-flash-mopd", "mimo-v2.6-flash-rl",
        )
    }
    # MiMo composes every branch on the main stream; the others overlap shared experts or projection chains.
    assert overlapping == {"qwen3.8-flash": True, "glm-5.3-flash": True, "deepseek-v4-flash": True,
                           "deepseek-v4.1-flash": True, "mimo-v2.6-pro-mopd": False,
                           "mimo-v2.6-flash-mopd": False, "mimo-v2.6-flash-rl": False}


@pytest.mark.parametrize("alias", ["qwen3.8-flash", "glm-5.3-flash", "deepseek-v4-flash", "deepseek-v4.1-flash"])
def test_adapters_carry_stream_overlap_into_the_preparation_config(monkeypatch, tmp_path, alias, glm_template):
    seen = []
    monkeypatch.setattr("ignition.preparation.rank_group.prepare_group",
                        lambda snapshot, config, prepare, **options: seen.append(config) or "group")
    model = resolve(alias)
    for overlap in (True, False):
        plan = fitted(model, 4, stream_overlap=overlap)
        assert plan.parameters.stream_overlap.enabled is overlap
        assert model.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None) == "group"
        assert seen.pop().stream_overlap is overlap


@pytest.mark.parametrize("compression,expected", [(None, "csf"), ("csf", "csf"), ("native", None)])
@pytest.mark.parametrize("drafting", [False, True])
def test_deepseek41_native_checkpoint_and_scale_compression(monkeypatch, tmp_path, compression, expected, drafting):
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig

    model = resolve("deepseek-v4.1-flash")
    assert model.checkpoint.repository == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert resolve(model.checkpoint.repository).checkpoint is model.checkpoint
    assert model.recipe.sampling_defaults.as_dict() == {
        "temperature": 1., "top_p": 1., "top_k": -1, "seed": 0, "min_p": 0.,
        "repetition_penalty": 1., "presence_penalty": 0., "frequency_penalty": 0.,
        "ranges": {"temperature": {"min": 1e-4, "max": 2.},
                   "repetition_penalty": {"min": 1., "max": 1.1}}}
    speculation = model.recipe.speculation if drafting else None
    native = fitted(model, 4, speculation=speculation, expert_scale_compression="native")
    plan = fitted(model, 4, speculation=speculation, expert_scale_compression=compression)
    assert plan.max_images == 4 and plan.image_concurrency == min(4, plan.concurrency)
    assert plan.parameters.expert_scale_compression.encoding == expected
    assert (plan.weights_bytes < native.weights_bytes) == (expected == "csf")
    monkeypatch.setattr("ignition.preparation.rank_group.prepare_group",
                        lambda snapshot, config, prepare, **options: config)
    config = model.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert config.expert_scale_compression == expected and config.dspark == drafting
    assert config.image_concurrency == plan.image_concurrency
    with pytest.raises(ValueError, match="scale compression"):
        PreparationConfig(
            parameters=replace(
                model.recipe.parameters,
                expert_scale_compression=ExpertScaleCompressionParameters(encoding="zip"),
            )
        )


@pytest.mark.parametrize("flags,expected", [
    ([], (32, 4, 7, 128, 64, "bf16", "csf")),
    (["--max-concurrency", "8", "--image-concurrency", "2", "--mtp-draft-tokens", "3",
      "--speculative-token-capacity", "64", "--speculative-graph-budget", "32",
      "--mla-compute-mode", "auto", "--expert-scale-compression", "native"],
     (8, 2, 3, 64, 32, "auto", None)),
])
@pytest.mark.parametrize("command", ["export", "debug-serve"])
def test_deepseek41_recipe_defaults_and_adapter_preserve_packed_gpu_planning(monkeypatch, tmp_path, flags, expected, command):
    from ignition.cli import parse_args, preparation
    from ignition.cli.config import Configuration

    model = resolve("deepseek-v4.1-flash")
    assert (model.recipe.concurrency, model.recipe.max_concurrency, model.recipe.prefill_chunk) == (32, 64, 4096)
    assert model.recipe.speculation == SpeculationParameters(
        7, max_draft_tokens=7, token_capacity=128, packed_verification=True,
        draft_prefix_selection="gpu", graph_budget=64,
    )
    args = parse_args([command, model.checkpoint.alias, *flags], recipes=recipes())
    config_path = tmp_path / "flare.toml"
    config_path.write_text("")
    configuration = Configuration.load(config_path)
    params = preparation.resolve_parameters(model, args, configuration)
    devices = tuple(planning.Gpu(index, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{index}",
                                 96 << 30, 95 << 30, (12, 0)) for index in range(4))
    plan = preparation.derive(configuration, model, preparation.Host(devices, None), gpus="0,1,2,3", parameters=params)
    assert (plan.concurrency, plan.image_concurrency, plan.speculation.draft_tokens,
            plan.speculative_token_capacity, plan.speculation.graph_budget,
            plan.parameters.mla_compute_mode, plan.parameters.expert_scale_compression.encoding) == expected
    monkeypatch.setattr("ignition.preparation.rank_group.prepare_group",
                        lambda snapshot, config, prepare, **options: config)
    config = model.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert (config.max_active, config.image_concurrency, max(config.speculative_widths) - 1,
            config.speculative_token_capacity, config.speculative_graph_budget,
            config.mla_compute_mode, config.expert_scale_compression) == expected
    assert config.prefill_chunk_size == 4096
    assert config.dspark
    assert config.packed_verification and config.draft_prefix_selection == "gpu"


@pytest.mark.parametrize("alias,options", [
    ("deepseek-v4-flash", {}),
    ("mimo-v2.6-pro-mopd", {}),
    ("mimo-v2.6-flash-mopd", {}),
    ("mimo-v2.6-flash-rl", {}),
    ("kimi-k3", {"draft_checkpoint": Path("dspark")}),
    ("nemotron-bolt-24gb", {"draft_checkpoint": Path("lilicorr")}),
])
def test_parallel_recipe_defaults_capture_ragged_rows_at_declared_width(alias, options):
    from importlib import import_module

    recipe = resolve(alias).recipe
    selected = recipe.speculation
    config = import_module(f"hyperflare_recipes.recipes.{recipe.name}.bootstrap").PreparationConfig(
        parameters=recipe.parameters, **options,
    )
    assert selected.packed_verification and selected.graph_budget == 64
    shapes = set(config.speculative_round_shapes)
    assert {(batch, 1, batch) for batch in (1, 2, 4, 8, 16, 32)} <= shapes
    assert (32, selected.draft_tokens + 1, 128) in shapes
    assert any(batch * width > packed for batch, width, packed in shapes)
    assert all(batch <= packed <= min(128, batch * width) for batch, width, packed in shapes)
    assert config.decode_tokens == 128
    assert config.decode_samples == 32 * (selected.draft_tokens + 1)
