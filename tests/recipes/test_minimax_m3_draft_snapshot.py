# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniMax M3.1 embedded draft discovery for local checkpoint exports."""

import json
from dataclasses import replace

import pytest

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.minimax_m3.config import ModelConfig
from hyperflare_recipes.recipes.minimax_m3.draft import DraftConfig
from hyperflare_recipes.recipes.minimax_m3.pool import continuation_layout

from .test_minimax_m3 import configuration


@pytest.mark.parametrize("directory", ["minimax", "dspark"])
def test_embedded_draft_layout_is_independent_of_target_directory_name(tmp_path, directory):
    root = tmp_path / directory
    draft = root / "dspark"
    draft.mkdir(parents=True)
    target = configuration()
    text = target["text_config"]
    text.update(hidden_size=6144, vocab_size=200064, num_hidden_layers=60, moe_layer_freq=[0] + [1] * 59)
    text["sparse_attention_config"].update(sparse_attention_freq=[1] * 60, sparse_disable_index_value=[1] * 60)
    (root / "config.json").write_text(json.dumps(target))
    draft_text = dict(text, num_hidden_layers=5, moe_layer_freq=[0] * 5, layer_types=["sliding_attention"] * 5,
        sliding_window=4096, dspark_block_size=7, dspark_markov_rank=256, dspark_markov_head_type="vanilla",
        dspark_aux_gemm_precision="bf16", dspark_use_dense_ffn=True, dspark_hybrid_context_fusion=False,
        enable_confidence_head=True, confidence_head_with_markov=True, dflash_config={"block_size": 7},
        dspark_target_layer_ids=[0, 12, 24, 36, 48])
    (draft / "config.json").write_text(json.dumps(dict(architectures=["DSparkMiniMaxDraftModel"],
        text_config=draft_text, quantization_config=target["quantization_config"])))

    model = resolve(str(root))
    snapshot = model.snapshot(tmp_path)
    config = ModelConfig.load(snapshot)
    embedded = DraftConfig.load(snapshot, config)
    assert embedded == DraftConfig.load(draft, config)
    layout = continuation_layout(replace(config, draft=embedded), TensorParallelShard(0, 4))
    assert layout.row_bytes == model.recipe.ranks[4].state_row_bytes
