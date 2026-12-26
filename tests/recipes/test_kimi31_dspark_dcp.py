# SPDX-License-Identifier: Apache-2.0

"""Full-context DSpark exchanges only the query heads owned by its context group."""

from types import SimpleNamespace

import pytest
import torch

from ignition.components.sampling import DeviceRequestState
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.kimi3.config import ModelConfig
from hyperflare_recipes.recipes.kimi3.dcp import ContextShards
from hyperflare_recipes.recipes.kimi3.dspark import SpeculativePreparation
from hyperflare_recipes.recipes.kimi3.pool import ContinuationPool
from hyperflare_recipes.recipes.kimi31.dspark_config import DSparkConfig


@pytest.mark.parametrize("tp,dcp", [(16, 4), (16, 8), (16, 16), (8, 8)])
def test_mla_draft_scratch_matches_context_head_exchange(tp, dcp):
    shard = TensorParallelShard(tp - 1, tp)
    shards = ContextShards.on(shard.rank % dcp, dcp, "cpu")
    draft = DSparkConfig(dict(num_attention_heads=96, num_hidden_layers=5, intermediate_size=14336,
        q_lora_rank=1536, qk_head_dim=192, qk_rope_head_dim=64, v_head_dim=128,
        rope_parameters=dict(rope_theta=1_000_000., factor=32., original_max_position_embeddings=32768,
                             beta_fast=32, beta_slow=1)))
    config = ModelConfig(dict(hidden_size=7168, vocab_size=163840, num_hidden_layers=1,
        linear_attn_config=dict(num_heads=64, kda_layers=[1])), vision={}, draft=draft)
    attention = dict(A_log=torch.zeros(64 // tp), dt_bias=torch.zeros(64 // tp, 128))
    weights = SimpleNamespace(config=config, shard=shard, layers=({"attention": attention},))
    pool = ContinuationPool.for_model(config, tp, 2, 1, "cpu", speculative_tokens=7)
    requests = DeviceRequestState.allocate("cpu", vocab_size=config.vocabulary, capacity=1)
    collectives = dict(context=SimpleNamespace(shards=shards), latent_runtimes=(None,),
                       coordinator=None, runtime=None, vocabulary_runtime=None, embedding_runtime=None)
    preparation = SpeculativePreparation(weights, pool, requests, None, None, completion=None,
        frame=None, sequence=None, session=None, workspace=None, collectives=collectives,
        decoder_buffers=None, draft_tokens=7, context_runtime=None, page_tokens=shards.page_tokens,
        markov_runtime=None, examples={})

    scratch = preparation.draft_scratch
    buffers = scratch.attention
    local_heads = draft.heads // tp
    assert buffers["query"].shape == (7, local_heads, 576)
    assert buffers["gathered"].shape == (7, dcp * local_heads, 576)
    for partition in ("history", "current"):
        assert buffers[partition].shape == (7, dcp * local_heads, 512)
        assert buffers[partition + "_lse"].shape == (7, dcp * local_heads)
    assert scratch.projection["attended"].shape == (7, local_heads, 512)
