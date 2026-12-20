# SPDX-License-Identifier: Apache-2.0

"""Check Glimmer metadata and resource costs against the NVFP4 checkpoint."""

import json
import os
from pathlib import Path

import pytest

from hyperflare_recipes.recipes.muse_glimmer.config import ModelConfig
from hyperflare_recipes.recipes.muse_glimmer.recipe import RECIPE


@pytest.fixture
def checkpoint():
    path = os.environ.get("FLARE_MUSE_GLIMMER_SNAPSHOT")
    if not path:
        pytest.skip("requires the Glimmer 1.5 NVFP4 checkpoint")
    return Path(path)


def test_checkpoint(checkpoint):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.pool import continuation_layout, page_bytes

    model = ModelConfig.load(checkpoint)
    shard = TensorParallelShard(0, 1)
    assert sum(model.attention(i).window == 2048 for i in range(model.layers)) == 39
    assert sum(model.attention(i).rotary_dim == 0 for i in range(model.layers)) == 13
    assert page_bytes(model, shard, kv_dtype="bf16") == RECIPE.ranks[1].page_bytes
    layout = continuation_layout(model, shard, kv_dtype="bf16", dflash=False)
    assert layout.row_bytes == RECIPE.plain_ranks[1].state_row_bytes
    assert model.vocabulary_partition(shard) == (0, 202048, 202048)


@pytest.mark.parametrize("name,value", [
    ("num_key_value_heads", 0),
    ("head_dim", 64),
    ("hidden_size", 6656.0),
    ("sliding_window", 4096),
])
def test_reject_incompatible_target_geometry(checkpoint, name, value):
    raw = json.loads((checkpoint / "config.json").read_text())
    raw["text_config"][name] = value
    with pytest.raises(ValueError, match=name):
        ModelConfig.from_dict(raw)


@pytest.mark.parametrize("name", ["lm_head", "model.language_model.embed_tokens",
                                  "model.language_model.layers.0.self_attn.gate_proj",
                                  "model.language_model.layers.51.mlp.down_proj"])
def test_reject_wrong_activation_precision(checkpoint, name):
    raw = json.loads((checkpoint / "config.json").read_text())
    layer = raw["quantization_config"]["quantized_layers"][name]
    layer["quant_algo"] = "W4A16_NVFP4" if layer["quant_algo"] == "NVFP4" else "NVFP4"
    with pytest.raises(ValueError, match="requires ModelOpt"):
        ModelConfig.from_dict(raw)


@pytest.fixture
def assistant():
    path = os.environ.get("FLARE_MUSE_GLIMMER_ASSISTANT")
    if not path:
        pytest.skip("requires the Glimmer 1.5 NVFP4 assistant checkpoint")
    return Path(path)


def test_assistant_geometry_and_costs(checkpoint, assistant):
    from dataclasses import replace
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig
    from hyperflare_recipes.recipes.muse_glimmer.draft_weights import validate_metadata
    from hyperflare_recipes.recipes.muse_glimmer.pool import continuation_layout
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    target = ModelConfig.load(checkpoint)
    config = DraftConfig.load(assistant, target)
    manifest = inspect_indexed_checkpoint(assistant)
    validate_metadata(manifest, config)
    shard = TensorParallelShard(0, 1)
    full = replace(target, draft=config)
    layout = continuation_layout(full, shard, kv_dtype="bf16")
    assert layout.row_bytes == RECIPE.ranks[1].state_row_bytes
    context = RECIPE.declared_context(RECIPE.checkpoints[0])
    assert context == 262_144
    assert context <= min(target.text["max_position_embeddings"], config.text["max_position_embeddings"])
    params = PreparationConfig(draft_snapshot=assistant, context=context)
    pages = context // RECIPE.page_tokens
    assert pages == 2048 and pages * RECIPE.ranks[1].page_bytes * params.max_active == 13 << 30
    assert params.completion_token_capacity == config.block_size == 16
    assert (1, 16, 16) in params.speculative_round_shapes
    assert all((batch, 1, batch) in params.speculative_round_shapes for batch in (1, 2, 4))
    plain = replace(RECIPE.parameters, speculation=None)
    assert not PreparationConfig(parameters=plain).speculative_round_shapes
    cp = RECIPE.checkpoints[0]
    assert RECIPE.weights_bytes(cp, 1) - RECIPE.weights_bytes(cp, 1, plain) == cp.draft_bytes
    assert RECIPE.weights_bytes(cp, 1, plain) == 15_670_316_280 + cp.expansion_bytes


@pytest.mark.parametrize("field,value", [
    ("target_layer_ids", [0, 12, 24, 36, 48]),
    ("block_size", 8),
    ("mask_token_id", 201817),
    ("output_multiplier", 2.0),
])
def test_reject_incompatible_assistant(checkpoint, assistant, field, value):
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig

    target = ModelConfig.load(checkpoint)
    raw = json.loads((assistant / "config.json").read_text())
    raw["dflash_config"][field] = value
    with pytest.raises(ValueError, match="DFlash"):
        DraftConfig.from_dict(raw, target)


@pytest.mark.parametrize("rank", [0, 1])
def test_two_host_partitions(checkpoint, assistant, rank):
    from dataclasses import replace
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig
    from hyperflare_recipes.recipes.muse_glimmer.pool import continuation_layout, page_bytes

    shard = TensorParallelShard(rank, 2)
    target = ModelConfig.load(checkpoint)
    draft = DraftConfig.load(assistant, target)
    draft.validate_shard(shard)
    model = replace(target, draft=draft)
    assert model.attention(3).local(shard) == (16, 1)
    assert draft.attention.local(shard) == (16, 4)
    assert model.vocabulary_partition(shard) == (
        (0, 101056, 101056) if rank == 0 else (101056, 202048, 101056)
    )
    page = page_bytes(model, shard, kv_dtype="bf16")
    assert page == RECIPE.ranks[2].page_bytes == RECIPE.plain_ranks[2].page_bytes
    assert page * 4 * 2048 == 13 << 29
    for enabled, cost in ((True, RECIPE.ranks[2]), (False, RECIPE.plain_ranks[2])):
        assert continuation_layout(model, shard, kv_dtype="bf16", dflash=enabled).row_bytes == cost.state_row_bytes
    config = PreparationConfig(devices=(0, 0), hosts=("first", "second"), draft_snapshot=assistant)
    assert config.completion_token_capacity == 16
    with pytest.raises(ValueError, match="one GPU"):
        replace(config, hosts=None)
