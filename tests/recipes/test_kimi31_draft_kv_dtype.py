# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for Kimi K3.1 full-context MLA draft history storage."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.contract import CodecEncoding

from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.kimi3.bootstrap import _draft_forward_fields, target_tuning_identity
from hyperflare_recipes.recipes.kimi3.config import DSAConfig, ModelConfig
from hyperflare_recipes.recipes.kimi3.contract import checkpoint_encoding
from hyperflare_recipes.recipes.kimi3.dcp import ContextShards
from hyperflare_recipes.recipes.kimi3.pool import ContinuationPool, page_bytes
from hyperflare_recipes.recipes.kimi31.dspark import accepted_slots, draft_attention_caps
from hyperflare_recipes.recipes.kimi31.dspark_config import DSparkConfig
from hyperflare_recipes.recipes.kimi31.recipe import RECIPE as KIMI


def _kimi_config(draft):
    full = (*range(4, 93, 4), 93)
    kda = dict(num_heads=96, kda_layers=[i for i in range(1, 94) if i not in full])
    return ModelConfig(dict(hidden_size=7168, num_hidden_layers=93, linear_attn_config=kda), {}, draft,
                       DSAConfig(32, 128, 2048, full))


@pytest.mark.parametrize("world", [8, 16])
@pytest.mark.parametrize("mode,dtype,size,codec", [
    (None, torch.bfloat16, 2_912_256, CodecEncoding.BFLOAT16),
    ("fp8", torch.float8_e4m3fn, 2_543_616, CodecEncoding.LATENT_576),
])
def test_draft_page_layout_and_native_mla_caps(world, mode, dtype, size, codec):
    model = resolve("kimi-k3.1-pro")
    flags = [] if mode is None else ["--draft-kv-dtype", mode]
    args = parse_args(["export", model.checkpoint.alias, *flags], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    draft = DSparkConfig(dict(num_hidden_layers=5, num_attention_heads=96))
    if params.draft_kv_dtype is not None:
        draft = replace(draft, kv_dtype=params.draft_kv_dtype)
    config = _kimi_config(draft)
    ctx = ParameterContext(recipe=KIMI, checkpoint=model.checkpoint, world_size=world, root=params)
    raw_costs = KIMI.costs(world, params.speculation)
    costs = params.adjust_rank_costs(raw_costs, ctx)
    with FakeTensorMode():
        pool = ContinuationPool.for_model(config, world, 2, 3, "cuda:0", speculative_tokens=7)
    assert costs.page_bytes == page_bytes(config) == size
    assert pool.layout.row_bytes == costs.state_row_bytes
    reproduction_args = params.reproduction_args(ctx)
    if mode is None:
        assert raw_costs.page_bytes == size
        assert raw_costs.state_row_bytes == pool.layout.row_bytes
        assert "--draft-kv-dtype" not in reproduction_args
    else:
        flag_index = reproduction_args.index("--draft-kv-dtype")
        assert reproduction_args[flag_index:flag_index + 2] == ["--draft-kv-dtype", mode]
    for layer in range(5):
        cache = pool.draft_attention(layer)
        assert cache.shape == (3, 128, 576) and cache.dtype == dtype
        caps = draft_attention_caps(cache, heads=96, tokens=7, page_width=2)
        assert caps.kv_dtype == dtype and caps.q_dtype == torch.bfloat16
        assert caps.max_cache_tokens == 256 and caps.num_cache_pages == 3
        name = f"draft{layer}.latent"
        partial = pool.layout.region(name)
        assert partial.nbytes == cache[0].nbytes
        assert checkpoint_encoding(name, partial.dtype, partial.shape) == codec
        assert checkpoint_encoding("cache." + name, torch.uint8, pool.pages[name].shape[1:]) == codec
    assert pool.attention(3).dtype == torch.float8_e4m3fn


@pytest.mark.parametrize("mode,fields", [
    (None, {}),
    ("bf16", {}),
    ("fp8", {"draft_kv_dtype": "fp8"}),
])
def test_draft_forward_identity_omits_default_bf16(mode, fields):
    draft = DSparkConfig(dict(num_hidden_layers=5, num_attention_heads=96))
    if mode is not None:
        draft = replace(draft, kv_dtype=mode)
    config = _kimi_config(draft)
    forward_fields = _draft_forward_fields(config, drafting=True)
    assert forward_fields == fields
    legacy_identity = target_tuning_identity(config, ["h0"], 16)
    identity = target_tuning_identity(config, ["h0"], 16, extra_fields=forward_fields)
    if mode == "fp8":
        assert identity != legacy_identity
    else:
        assert identity == legacy_identity


def test_draft_slots_exclude_inactive_rejected_and_foreign_tokens():
    metadata = SimpleNamespace(starts=torch.tensor([255]), positions=torch.tensor([255, 256, 257, -1]),
                               requests=torch.zeros(4, dtype=torch.long),
                               token_page_table=torch.tensor([[2, 1]]).expand(4, -1))
    counts = torch.tensor([2])
    assert accepted_slots(metadata, counts, ContextShards.on(0, 2, "cpu")).tolist() == [-1, 128, -1, -1]
    assert accepted_slots(metadata, counts, ContextShards.on(1, 2, "cpu")).tolist() == [383, -1, -1, -1]
    with pytest.raises(ValueError, match="fp8 or bf16"):
        DSparkConfig({}, kv_dtype="fp16")
    for method in ("dspark", "dflash2"):
        params = replace(KIMI.parameters, speculation=replace(KIMI.speculation, method=method), draft_kv_dtype="bf16")
        with pytest.raises(UsageError, match="full-context MLA"):
            params.validate(ParameterContext(recipe=KIMI, checkpoint=KIMI.checkpoints[0]))
