# SPDX-License-Identifier: Apache-2.0

"""Full-context DSpark exchanges only the query heads owned by its context group."""

import os
from types import SimpleNamespace

import pytest
import torch

from ignition.components.sampling import DeviceRequestState
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.kimi3.config import ModelConfig
from hyperflare_recipes.recipes.kimi3.dcp import ContextShards
from hyperflare_recipes.recipes.kimi3.dspark import SpeculativePreparation
from hyperflare_recipes.recipes.kimi3.pool import ContinuationPool
from hyperflare_recipes.recipes.kimi31 import dspark as kimi31_dspark
from hyperflare_recipes.recipes.kimi31.dspark_config import DSparkConfig


def _minimal_draft_config() -> DSparkConfig:
    return DSparkConfig(dict(
        num_attention_heads=96, num_hidden_layers=5, intermediate_size=14336,
        q_lora_rank=1536, qk_head_dim=192, qk_rope_head_dim=64, v_head_dim=128,
        rms_norm_eps=1e-5,
        rope_parameters=dict(
            rope_theta=1_000_000., factor=32., original_max_position_embeddings=32768,
            beta_fast=32, beta_slow=1, mscale=1.0, mscale_all_dim=0.0, attn_factor=0.7426255848312643,
        ),
    ))


def _minimal_model_config(draft: DSparkConfig) -> ModelConfig:
    return ModelConfig(
        dict(
            hidden_size=7168, vocab_size=163840, num_hidden_layers=1,
            num_attention_heads=96,
            linear_attn_config=dict(num_heads=64, kda_layers=[1]),
        ),
        vision={},
        draft=draft,
    )


@pytest.mark.parametrize("tp,dcp", [(16, 4), (16, 8), (16, 16), (8, 8)])
def test_mla_draft_scratch_matches_context_head_exchange(tp, dcp):
    shard = TensorParallelShard(tp - 1, tp)
    shards = ContextShards.on(shard.rank % dcp, dcp, "cpu")
    draft = _minimal_draft_config()
    config = _minimal_model_config(draft)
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


def test_mla_draft_scratch_requires_valid_context_size():
    config = _minimal_model_config(_minimal_draft_config())
    shard = TensorParallelShard(0, 16)
    with pytest.raises(TypeError):
        kimi31_dspark.DraftScratch.allocate(config, shard, 7, 7, "cpu")
    for bad in (None, 0, -4, 3, 32):
        with pytest.raises(ValueError, match="context_size"):
            kimi31_dspark.DraftScratch.allocate(config, shard, 7, 7, "cpu", context_size=bad)


@pytest.mark.parametrize("tp,dcp", [(16, 4), (16, 8), (16, 16), (8, 8)])
def test_draft_attention_sizes_history_and_current_caps_for_context_group(monkeypatch, tp, dcp):
    shard = TensorParallelShard(0, tp)
    shards = ContextShards.on(0, dcp, "cpu")
    draft = _minimal_draft_config()
    config = _minimal_model_config(draft)
    tokens = 7
    expected_heads = draft.heads * dcp // tp
    scratch = kimi31_dspark.DraftScratch.allocate(config, shard, tokens, 7, "cpu", context_size=dcp)

    caps_calls: list[dict] = []
    dense_mla_calls: list[dict] = []

    def spy_draft_attention_caps(cache, *, heads, tokens, page_width):
        caps_calls.append(dict(heads=heads, tokens=tokens, page_width=page_width, cache_pages=cache.shape[0]))
        return SimpleNamespace(num_q_heads=heads, max_total_q=tokens, max_page_table_width=page_width)

    class StubFunctional:
        def functional(self, **kwargs):
            return self

    class StubMLAProjection(StubFunctional):
        def __init__(self, *args, buffers, **kwargs):
            self.attended = buffers["attended"][:tokens]

    class StubAllGather(StubFunctional):
        def __init__(self, local, gathered, *, runtime, **kwargs):
            assert gathered.shape[1] == expected_heads * kimi31_dspark.RECORD_BYTES
            assert local.shape[1] == (draft.heads // tp) * kimi31_dspark.RECORD_BYTES
            assert runtime.total_heads == expected_heads

    class StubDenseMLA(StubFunctional):
        def __init__(self, gathered, cache, output, pages, lengths, starts, *, caps, lse, name, **kwargs):
            assert gathered.shape == (tokens, expected_heads, kimi31_dspark.RECORD_BYTES)
            assert output.shape == (tokens, expected_heads, 512)
            assert lse.shape == (tokens, expected_heads)
            assert caps.num_q_heads == expected_heads
            dense_mla_calls.append(dict(name=name, heads=caps.num_q_heads, lse_shape=tuple(lse.shape)))

    class StubLseReduceScatter(StubFunctional):
        def __init__(self, history, history_lse, attended, *, runtime, **kwargs):
            assert history.shape == (tokens, expected_heads, 512)
            assert history_lse.shape == (tokens, expected_heads)
            assert attended.shape == (tokens, draft.heads // tp, 512)
            assert runtime.total_heads == expected_heads

    class StubAllReduce(StubFunctional):
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(kimi31_dspark, "draft_attention_caps", spy_draft_attention_caps)
    monkeypatch.setattr(kimi31_dspark, "PreparedMLAProjection", StubMLAProjection)
    monkeypatch.setattr(kimi31_dspark, "PreparedAllGather", StubAllGather)
    monkeypatch.setattr(kimi31_dspark, "PreparedDenseMLA", StubDenseMLA)
    monkeypatch.setattr(kimi31_dspark, "PreparedLseReduceScatter", StubLseReduceScatter)
    monkeypatch.setattr(kimi31_dspark, "PreparedAllReduce", StubAllReduce)

    cache = torch.zeros((4, kimi31_dspark.PAGE_TOKENS, kimi31_dspark.RECORD_BYTES), dtype=torch.bfloat16)
    pool = SimpleNamespace(draft_attention=lambda index: cache)
    metadata = SimpleNamespace(
        positions=torch.zeros(tokens, dtype=torch.int32),
        starts=torch.zeros(1, dtype=torch.int32),
        page_table=torch.zeros((1, 2), dtype=torch.int32),
    )
    context = SimpleNamespace(shards=shards, heads=SimpleNamespace(total_heads=expected_heads))
    weights = SimpleNamespace(attention=object())

    kimi31_dspark.DraftAttention(
        0, weights, config, scratch, metadata, pool, 7,
        runtime=None, coordinator=None, session=None, name="layer0.draft",
        workspace=None, context=context, latents=None,
    )

    assert [call["heads"] for call in caps_calls] == [expected_heads, expected_heads]
    assert [call["page_width"] for call in caps_calls] == [2, 1]
    assert [(call["name"], call["heads"], call["lse_shape"]) for call in dense_mla_calls] == [
        ("layer0.draft.history", expected_heads, (tokens, expected_heads)),
        ("layer0.draft.block", expected_heads, (tokens, expected_heads)),
    ]


def test_dspark_config_rejects_mismatched_target_attention_heads():
    raw = dict(
        architectures=["K3DSparkModel"], model_type="k3_dspark",
        hidden_act="silu", hidden_size=7168, intermediate_size=14336,
        num_hidden_layers=5, num_attention_heads=96, num_key_value_heads=96,
        q_lora_rank=1536, kv_lora_rank=512, qk_nope_head_dim=128,
        qk_rope_head_dim=64, qk_head_dim=192, v_head_dim=128, head_dim=64,
        attention_bias=False, attention_dropout=0.0, rms_norm_eps=1e-5,
        rope_interleave=True, rope_theta=1_000_000.0,
        layer_types=["full_attention"] * 5, sliding_window=None,
        use_sliding_window=False, full_attention_causal=True,
        sliding_window_non_causal=False, sample_from_anchor=True,
        vocab_size=163840, draft_vocab_size=163840, mask_token_id=163839,
        markov_rank=512, markov_head_type="vanilla", block_size=7,
        num_target_layers=5, target_hidden_size=7168, target_num_hidden_layers=93,
        max_position_embeddings=1048576, tie_word_embeddings=False, torch_dtype="bfloat16",
        enable_confidence_head=True, confidence_head_with_markov=True,
        target_layer_ids=[75, 79, 83, 87, 91],
        dflash_config={"causal": True},
        rope_parameters=dict(
            rope_type="yarn", rope_theta=1_000_000.0, factor=32.0,
            original_max_position_embeddings=32768, beta_fast=32, beta_slow=1,
            mscale=1.0, mscale_all_dim=0.0, attn_factor=0.7426255848312643,
        ),
    )
    valid_target = dict(hidden_size=7168, vocab_size=163840, num_hidden_layers=93, num_attention_heads=96)
    cfg = DSparkConfig.from_dict(raw, valid_target)
    assert cfg.heads == 96

    bad_target = {**valid_target, "num_attention_heads": 64}
    with pytest.raises(ValueError, match="target geometry differs"):
        DSparkConfig.from_dict(raw, bad_target)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("heads", [24, 48], ids=["tp16-dcp4-24h", "tp16-dcp8-48h"])
def test_draft_attention_dense_mla_hybrid_dcp_heads_cuda(heads):
    """Exercise BF16-query page_size=128 lse_output=True dense_mla plans at hybrid DCP<TP head widths."""
    from hyperflare_recipes.components.dense_mla import PreparedDenseMLA
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda")
    tokens = 7
    page_tokens = kimi31_dspark.PAGE_TOKENS
    record_bytes = kimi31_dspark.RECORD_BYTES
    page_width = 2
    scale = 192 ** -0.5

    gen = torch.Generator(device=device).manual_seed(1700 + heads)
    gathered = torch.randn((tokens, heads, record_bytes), generator=gen, dtype=torch.bfloat16, device=device) * 0.25
    cache = torch.randn((4, page_tokens, record_bytes), generator=gen, dtype=torch.bfloat16, device=device) * 0.25
    output = torch.zeros((tokens, heads, 512), dtype=torch.bfloat16, device=device)
    lse = torch.zeros((tokens, heads), dtype=torch.float32, device=device)
    page_table = torch.tensor([[1, 2]] * tokens, dtype=torch.int32, device=device)
    lengths = torch.tensor([1, 5, 64, 128, 129, 180, 250], dtype=torch.int32, device=device)
    starts = torch.arange(tokens + 1, dtype=torch.int32, device=device)

    with RecordedPreparationSession(
        device=device, checkpoint="test-kimi31-dspark-dcp",
        workload_schema="test", numerical_policy="test",
        autotune_effort="off", compile_workers=1,
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        caps = kimi31_dspark.draft_attention_caps(cache, heads=heads, tokens=tokens, page_width=page_width)
        prepared = PreparedDenseMLA(
            gathered, cache, output, page_table, lengths, starts,
            caps=caps, scale=scale, session=session,
            name=f"draft.hybrid.{heads}h", workspace=arena, lse=lse,
        ).functional(session=session)
        session.tune(show_progress=False)

        eager_out, eager_lse = prepared(gathered, page_table=page_table, lengths=lengths, starts=starts)
        compiled = torch.compile(
            lambda q, pt, ln, st: prepared(q, page_table=pt, lengths=ln, starts=st),
            fullgraph=True,
        )
        comp_out, comp_lse = compiled(gathered, page_table, lengths, starts)

        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            compiled(gathered, page_table, lengths, starts)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph, stream=stream):
            graph_out, graph_lse = compiled(gathered, page_table, lengths, starts)
        session.freeze()
        graph.replay()
        torch.cuda.synchronize()
        graph.reset()

    torch.testing.assert_close(comp_out, eager_out, rtol=0, atol=0)
    torch.testing.assert_close(comp_lse, eager_lse, rtol=0, atol=0)
    torch.testing.assert_close(graph_out, comp_out, rtol=0, atol=0)
    torch.testing.assert_close(graph_lse, comp_lse, rtol=0, atol=0)

    # Verify against FP32 dense MLA reference for each token row and hybrid head width.
    kv_seq = torch.cat([cache[1], cache[2]], dim=0).float()
    ref_out = torch.empty((tokens, heads, 512), dtype=torch.float32, device=device)
    ref_lse = torch.empty((tokens, heads), dtype=torch.float32, device=device)
    for row in range(tokens):
        length = int(lengths[row].item())
        q_row = gathered[row].float()
        k_row = kv_seq[:length]
        v_row = k_row[:, :512]
        scores = (q_row @ k_row.T) * scale
        ref_lse[row] = torch.logsumexp(scores, dim=-1)
        ref_out[row] = torch.softmax(scores, dim=-1) @ v_row

    torch.testing.assert_close(eager_out.float(), ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(eager_lse, ref_lse, rtol=2e-2, atol=2e-2)
