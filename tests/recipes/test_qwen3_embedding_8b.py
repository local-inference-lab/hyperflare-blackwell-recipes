# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stateless Qwen3 planning, packed offsets and completion frame isolation."""

from dataclasses import replace
import json

import pytest
import torch

from ignition import planning
from ignition.cli import parse_args
from ignition.components.completion import validate_completion_buffers
from ignition.errors import UsageError

from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.qwen3_embedding_8b.bootstrap import (
    CAPACITIES, PreparationConfig, buffers, signatures,
)
from hyperflare_recipes.recipes.qwen3_embedding_8b.model import complete, layout
from hyperflare_recipes.recipes.qwen3_embedding_8b.recipe import CONTEXT, MODEL, RECIPE, validate_config


@pytest.mark.parametrize("concurrency, slots", [(1, 1), (3, 4), (32, 32)])
def test_stateless_plan(concurrency, slots):
    model = resolve("qwen3-embedding-8b")
    assert resolve(MODEL) == model
    gpu = planning.Gpu(0, "Blackwell", "GPU-0", 96 << 30, 80 << 30, (12, 0))
    plan = planning.fit(model.recipe, model.checkpoint, (gpu,),
                        parameters=replace(RECIPE.parameters, max_concurrency=concurrency))
    assert plan.fits and plan.concurrency == concurrency
    assert plan.pages == plan.cache_states == plan.page_tokens == 0
    assert plan.declared_context == CONTEXT
    catalog = signatures(concurrency)
    assert tuple(sorted(sig.packed_token_capacity for sig in catalog.values())) == CAPACITIES
    assert all(sig.kind == "encode" and sig.batch_capacity == slots for sig in catalog.values())
    buf = buffers(concurrency, "cpu")
    assert validate_completion_buffers(buf, slots) == 1
    assert buf["query_lengths"].numel() == buf["embeddings"].size(0) == slots
    assert CAPACITIES[-1] == CONTEXT
    assert all(a < b <= a * 1.125 for a, b in zip(CAPACITIES, CAPACITIES[1:]) if a >= 512)


@pytest.mark.parametrize("chunk", [4096, 8192, CONTEXT])
def test_stateless_cli_rejects_prefill_chunk(chunk):
    with pytest.raises(UsageError, match="--prefill-chunk-size is not supported"):
        parse_args(["export", "qwen3-embedding-8b", "--prefill-chunk-size", str(chunk)], recipes=(RECIPE,))


def test_direct_capture_requires_declared_geometry():
    with pytest.raises(ValueError, match="context"):
        PreparationConfig(context=4096)
    with pytest.raises(ValueError, match="prefill"):
        PreparationConfig(parameters=replace(RECIPE.parameters, prefill_chunk=4096))
    for limit in (0, 33):
        with pytest.raises(ValueError, match="concurrency"):
            PreparationConfig(parameters=replace(RECIPE.parameters, max_concurrency=limit))


@pytest.mark.parametrize("positions", [None, True, "40960", CONTEXT - 1])
def test_reject_invalid_position_limit(tmp_path, positions):
    config = dict(model_type="qwen3", hidden_size=4096, num_hidden_layers=36, intermediate_size=12288,
                  num_attention_heads=32, num_key_value_heads=8, head_dim=128, vocab_size=151665,
                  attention_bias=False, hidden_act="silu", rms_norm_eps=1e-6, rope_theta=1000000,
                  max_position_embeddings=positions)
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(UsageError, match="max_position_embeddings"):
        validate_config(tmp_path)


def test_reject_other_qwen3_geometry(tmp_path):
    config = dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", hidden_size=2560,
                  max_position_embeddings=CONTEXT)
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(UsageError, match="hidden_size"):
        validate_config(tmp_path)


@pytest.mark.parametrize("sizes", [[8, 3, 0, 0], [1, 7, 2, 22], [0, 0, 0, 0]])
def test_packed_offsets_and_alternating_frames(sizes):
    buf = buffers(len(sizes), "cpu")
    lengths = torch.tensor(sizes, dtype=torch.int32)
    buf["query_lengths"].copy_(lengths)
    # Reused slots can retain generation numbers after a batch shrinks.
    buf["row_generations"].copy_(torch.arange(1, 5))
    for sequence, capacity in enumerate([32, CONTEXT, 64], 1):
        offsets, last = layout(lengths, capacity)
        assert offsets[0] == 0 and offsets[-1] == capacity
        assert offsets.diff()[:4].tolist() == sizes
        assert all(0 <= size <= 1024 for size in offsets.diff()[4:].tolist())
        assert last.tolist() == [max(0, sum(sizes[:i + 1]) - 1) for i in range(4)]

        frame = sequence % 2
        other = buf["completion_records"][1 - frame].clone()
        buf["frame_index"].fill_(frame)
        buf["submission_sequence"].fill_(sequence)
        complete(buf)
        records = buf["completion_records"][frame]
        assert torch.equal(buf["completion_records"][1 - frame], other)
        assert torch.equal(records[:, 0], buf["row_generations"] * (lengths > 0))
        assert torch.equal(records[:, 1], (lengths > 0) * sequence)
        assert torch.equal(records[:, 2], lengths)
        assert torch.equal(records[:, 5], (lengths > 0) * 2)
        assert (records[:, 4] == -1).all() and (records[:, 8] == 0).all()
