# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8 Flash n-gram table layout from checkpoint metadata."""

import pytest
from b12x.sequence.ple_hash.reference import ple_multipliers, ple_table_geometry
from safetensors.torch import save_file
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointManifest, _validate_config
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import PLE_PREFIX
from hyperflare_recipes.recipes.qwen38.ple import table_layout
from tests.recipes.test_qwen38_compressed_tensors import _base_config


@pytest.mark.parametrize("options", [
    {},
    {"ngram_vocab_size_base": 20_000_001},
    {"make_ngram_vocab_size_divisible_by": 256},
])
def test_ple_layout_matches_transformers_with_optional_geometry(tmp_path, options):
    raw = _base_config(ple_embedding_dtype="nvfp4")
    raw["text_config"].update(eos_token_id=248044, **options)
    geometry = _validate_config(raw)
    text = Qwen4ExpTextConfig.from_dict(raw["text_config"])
    sizes, offsets = ple_table_geometry(
        base_size=text.ngram_vocab_size_base, dense_layer_ordinal=0,
        total_heads=(text.ngram_size - 1) * text.heads_per_ngram,
    )
    save_file({
        f"{PLE_PREFIX}.ngram_heads_vocab_sizes": sizes,
        f"{PLE_PREFIX}.ngram_heads_offsets": offsets,
        f"{PLE_PREFIX}.layer_multipliers": ple_multipliers(
            vocab_size=text.vocab_size, max_order=text.ngram_size, dense_layer_ordinal=0,
        ),
    }, tmp_path / "model.safetensors")
    index = inspect_indexed_checkpoint(tmp_path)
    manifest = CheckpointManifest(tmp_path, index.tensors, index.shards, {}, "", {}, geometry)

    # The indexed device name is a layout descriptor; only the three CPU tensors are read.
    _, layout = table_layout(manifest, "cuda:0", raw_config=raw, rank=1, world_size=2)
    assert layout.caps.base_table_size == text.ngram_vocab_size_base
    assert layout.caps.table_alignment == text.make_ngram_vocab_size_divisible_by
    assert (layout.shard_start, layout.shard_end) == (160_000_768, 320_001_536)
    assert layout.weight_shape == (160_000_768, 80)
    assert layout.weight_scale_shape == (160_000_768, 10)
