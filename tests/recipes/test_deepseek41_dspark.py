# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DSpark capacity declarations and packed verification coordinates."""

from dataclasses import replace

import pytest
import torch

from ignition.parameters import SpeculationParameters
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.config import DSparkConfig
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE


def test_dspark_preparation_and_recipe_draft_defaults():
    base = PreparationConfig()
    config = replace(base, parameters=replace(base.parameters, max_concurrency=4))
    assert config.speculative_widths == (1, 2, 3, 4, 5, 6)
    assert config.draft_tokens == 5 and config.decode_tokens == 24
    assert config.packed_verification
    assert config.draft_prefix_selection == "gpu"
    assert RECIPE.speculation.draft_tokens == 7 and RECIPE.max_draft_tokens == 7
    assert RECIPE.speculation.adaptive
    plain = replace(base, parameters=replace(base.parameters, speculation=None))
    assert plain.speculative_shapes == ()
    assert plain.draft_tokens == 0
    with pytest.raises(ValueError):
        replace(
            base,
            parameters=replace(
                base.parameters,
                speculation=SpeculationParameters(draft_tokens=8, max_draft_tokens=8, token_capacity=128,
                                                  packed_verification=True, draft_prefix_selection="gpu", graph_budget=64),
            ),
        )


@pytest.mark.parametrize("draft,markov", [(None, None), ("nvfp4", None), (None, "nvfp4"), ("nvfp4", "nvfp4")])
def test_draft_precision_preserves_graph_capacities(draft, markov):
    from hyperflare_recipes.recipes.deepseek4.bootstrap import PreparationConfig as V4Config

    for configuration in (PreparationConfig, V4Config):
        base = configuration()
        control = replace(base, parameters=replace(base.parameters, max_concurrency=16))
        candidate = replace(
            control,
            parameters=replace(
                control.parameters,
                draft_quantization=replace(
                    control.parameters.draft_quantization,
                    draft_head_quantization=draft,
                    markov_head_quantization=markov,
                ),
            ),
        )
        if configuration is V4Config:
            assert candidate.speculative_round_shapes == control.speculative_round_shapes
        else:
            assert candidate.speculative_shapes == control.speculative_shapes
        assert candidate.prefill_capacities == control.prefill_capacities
        if draft or markov:
            with pytest.raises(ValueError, match="positive learned"):
                replace(candidate, parameters=replace(candidate.parameters, speculation=None))


def test_mxfp8_draft_head_preserves_deepseek41_capacities_and_markov_precision():
    from hyperflare_recipes.recipes.deepseek4.bootstrap import PreparationConfig as V4Config

    base = PreparationConfig()
    control = replace(base, parameters=replace(base.parameters, max_concurrency=16))
    candidate = replace(
        control,
        parameters=replace(
            control.parameters,
            draft_quantization=replace(control.parameters.draft_quantization, draft_head_quantization="mxfp8"),
        ),
    )
    assert candidate.speculative_shapes == control.speculative_shapes
    assert candidate.prefill_capacities == control.prefill_capacities
    assert candidate.markov_head_quantization is None
    v4_base = V4Config()
    with pytest.raises(ValueError, match="DeepSeek V4 draft head"):
        replace(
            v4_base,
            parameters=replace(
                v4_base.parameters,
                draft_quantization=replace(v4_base.parameters.draft_quantization, draft_head_quantization="mxfp8"),
            ),
        )


@pytest.mark.parametrize("width", range(1, 9))
def test_explicit_draft_limit_sizes_the_parallel_block(width):
    base = PreparationConfig()
    drafts = width - 1
    spec = SpeculationParameters(
        draft_tokens=drafts, max_draft_tokens=7, token_capacity=128,
        packed_verification=drafts > 0, draft_prefix_selection="gpu" if drafts > 0 else "cpu",
        graph_budget=64 if drafts > 0 else None,
    )
    config = replace(base, parameters=replace(base.parameters, max_concurrency=4, speculation=spec))
    assert config.draft_tokens == width - 1
    assert config.decode_tokens == 4 * width
    assert config.packed_verification == (width > 1)


def test_native_dspark_geometry():
    text = dict(num_nextn_predict_layers=3, dspark_block_size=5, dspark_noise_token_id=128799,
        dspark_target_layer_ids=[37, 38, 39], dspark_markov_rank=256, dspark_n_routed_experts=128,
        dspark_num_experts_per_tok=3, num_hidden_layers=40, vocab_size=129280, compress_ratios=[0] * 43)
    assert DSparkConfig.from_text(text).target_layers == (37, 38, 39)
    assert DSparkConfig.from_text({**text, "dspark_block_size": 7}).block_size == 7
    with pytest.raises(ValueError):
        DSparkConfig.from_text({**text, "dspark_target_layer_ids": [39, 37, 38]})


def test_verification_packs_partial_and_inactive_requests_without_crossing_sequences():
    metadata = Metadata.allocate(24, 4, 8, "cpu", samples=24)
    tokens = torch.arange(24).view(4, 6) + 100
    pages = torch.arange(32, dtype=torch.int32).view(4, 8)
    metadata.set(torch.tensor([127, 80, 200, 4]), torch.tensor([3, 0, 1, 5]),
        torch.tensor([3, 4, 5, 6]), pages, tokens, torch.tensor([4]))
    assert metadata.live_counts.tolist() == [9, 4]
    assert metadata.query_start_loc.tolist() == [0, 3, 3, 4, 9]
    assert metadata.token_ids[:9].tolist() == [100, 101, 102, 112, 118, 119, 120, 121, 122]
    assert metadata.positions[:9].tolist() == [127, 128, 129, 200, 4, 5, 6, 7, 8]
    assert metadata.positions[9:].eq(-1).all()
    assert metadata.state_rows.tolist() == [3, 0, 5, 6]
    assert metadata.sample_indices.view(4, 6)[:, 0].tolist() == [0, 3, 3, 4]


def test_single_token_verification_packs_page_tables_across_inactive_rows():
    metadata = Metadata.allocate(4, 4, 8, "cpu")
    pages = torch.arange(32, dtype=torch.int32).view(4, 8)
    metadata.set(torch.tensor([127, 80, 200, 4]), torch.tensor([1, 0, 1, 0]),
        torch.tensor([3, 4, 5, 6]), pages, torch.tensor([[10], [11], [12], [13]]), torch.tensor([4]))
    assert metadata.token_ids.tolist() == [10, 12, 0, 0]
    assert metadata.positions.tolist() == [127, 200, -1, -1]
    assert torch.equal(metadata.token_page_table[:2], pages[[0, 2]])
    assert torch.equal(metadata.page_table, pages)


@pytest.mark.parametrize("world", [1, 4])
def test_decode_page_tables_follow_packed_tokens_across_inactive_rows(world):
    from types import SimpleNamespace
    from hyperflare_recipes.components.paged_batch import BatchInputs, PreparedBatch

    inputs = BatchInputs.allocate(4, 8, "cpu", capacity=4)
    inputs.row_slot_ids.copy_(torch.tensor([3, 1, 0, 2]))
    inputs.live_rows.fill_(4)
    inputs.token_ids.copy_(torch.tensor([10, 11, 12, 13]))
    inputs.request_state_rows[:, 0].copy_(torch.tensor([1, 2, 3, 4]))
    inputs.page_tables.copy_(torch.arange(32).view(4, 8))
    batch = PreparedBatch.__new__(PreparedBatch)
    batch.inputs = inputs
    batch.requests = SimpleNamespace(capacity=4, status=torch.ones(4, dtype=torch.int32),
        error_code=torch.zeros(4, dtype=torch.int32), generation=torch.zeros(4, dtype=torch.int64))
    batch.metadata = None
    batch.token_state = SimpleNamespace(gather=lambda: (torch.tensor([20, 21, 22, 23]),
        torch.tensor([127, 80, 200, 4]), None, torch.tensor([1, 0, 1, 0])))
    batch.shard = SimpleNamespace(world_size=world)
    batch.rows, batch.tokens, batch.mode = 4, 4, "decode"
    batch.present = torch.ones(4, dtype=torch.bool)
    batch.sample_count, batch.max_query_tokens = 4, 1
    metadata = batch.begin(torch.tensor([[0, 0, 0, 0] + [batch.shard.world_size] * 4]), present=batch.present)
    assert metadata.token_ids.tolist() == [20, 22, 0, 0]
    assert metadata.positions.tolist() == [127, 200, -1, -1]
    assert torch.equal(metadata.token_page_table[:2], inputs.page_tables[[3, 0]])



def test_vocabulary_parallel_sampling_requires_exact_retained_proposal_formats():
    default = PreparationConfig()
    base = replace(
        default,
        parameters=replace(
            default.parameters,
            vocabulary_parallel_sampling=True,
            draft_quantization=replace(default.parameters.draft_quantization, markov_head_quantization="fp8"),
        ),
    )
    assert base.draft_tokens > 0
    assert replace(
        base,
        parameters=replace(
            base.parameters,
            draft_quantization=replace(base.parameters.draft_quantization, markov_head_quantization=None),
        ),
    ).vocabulary_parallel_sampling
    with pytest.raises(ValueError, match="BF16 or row-scaled FP8"):
        replace(
            base.parameters,
            draft_quantization=replace(base.parameters.draft_quantization, markov_head_quantization="nvfp4"),
        )
    with pytest.raises(ValueError, match="positive learned"):
        replace(base.parameters, speculation=None)


def test_draft_confidence_consumes_local_hidden_before_head_normalization():
    from types import SimpleNamespace

    from hyperflare_recipes.components.parallel_draft import DraftProposalState
    from hyperflare_recipes.components.split_draft import PreparedDraftConfidence
    from hyperflare_recipes.recipes.deepseek41.dspark import PreparedDraft

    embedding = torch.arange(32, dtype=torch.float32).view(8, 4).bfloat16() / 8
    norm = torch.tensor([1., 2., 3., 4.], dtype=torch.bfloat16)
    head = torch.arange(12, dtype=torch.float32).view(3, 4) / 16
    markov = torch.arange(16, dtype=torch.float32).view(8, 2) / 32
    confidence_weight = torch.arange(6, dtype=torch.float32).view(1, 6) / 16
    draft = object.__new__(PreparedDraft)
    draft.weights = SimpleNamespace(draft=SimpleNamespace(norm=norm),
        config=SimpleNamespace(text={"rms_norm_eps": 1e-5}))
    draft.embedding = lambda *, token_ids, num_rows: embedding[token_ids]
    draft.window_metadata = lambda metadata: None
    draft.layers = ()
    draft.head = lambda values: torch.nn.functional.linear(values.float(), head).bfloat16()
    confidence = object.__new__(PreparedDraftConfidence)
    confidence.batch, confidence.depth, confidence.offset = 2, 1, 1
    confidence.feature_dtype = torch.float32
    confidence.embedding = lambda *, token_ids: markov[token_ids]
    confidence.projection = lambda values: torch.nn.functional.linear(values, confidence_weight)

    def forward(metadata, candidates, active):
        logits, _, features = draft(metadata)
        proposal = DraftProposalState(torch.zeros(2, dtype=torch.int64), active,
            candidates, candidates[:, 1:], active[:, None], torch.zeros(2, dtype=torch.int64),
            metadata, features)
        return logits, features["head_hidden"], confidence(proposal)

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    previous = None
    for tokens in (torch.tensor([[1, 2], [3, 4]]), torch.tensor([[4, 5], [6, 7]])):
        metadata = Metadata.pack(torch.zeros(2, dtype=torch.int64), torch.full((2,), 2, dtype=torch.int32),
            torch.tensor([1, 2]), torch.zeros((2, 1), dtype=torch.int32), tokens,
            torch.tensor([2], dtype=torch.int32), token_capacity=4, sample_count=4)
        active = torch.tensor([True, False])
        logits, features, actual = compiled(metadata, tokens, active)
        expected_features = embedding[tokens]
        torch.testing.assert_close(features, expected_features, rtol=0, atol=0)
        hidden = expected_features.view(4, 4).float()
        normalized = (hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + 1e-5) * norm.float()).bfloat16()
        torch.testing.assert_close(logits, torch.nn.functional.linear(normalized.float(), head).bfloat16(), rtol=0, atol=0)
        preceding = torch.where(active, tokens[:, 0], 0)
        expected = torch.nn.functional.linear(
            torch.cat((expected_features[:, 1].float(), markov[preceding]), dim=1), confidence_weight).sigmoid()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if previous is not None:
            torch.testing.assert_close(previous, embedding[torch.tensor([[1, 2], [3, 4]])], rtol=0, atol=0)
        previous = features


def test_ratio_two_compressor_commit_updates_even_pending_rows_and_preserves_inactive():
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedCompressor
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool

    cfg = ModelConfig({
        "num_hidden_layers": 4,
        "hidden_size": 5120,
        "sliding_window": 128,
        "rms_norm_eps": 1e-6,
        "compress_ratios": [0, 0, 2, 2],
        "kv_source_layer_ids": [2],
        "index_source_layer_ids": [2],
    }, {})
    pool = ContinuationPool.allocate(cfg, 5, 2, "cpu")
    metadata = Metadata.allocate(12, 3, 2, "cpu", samples=12)
    metadata.query_start_loc.copy_(torch.tensor([0, 4, 8, 12], dtype=torch.int32))
    metadata.starts.copy_(torch.tensor([127, 8, 88], dtype=torch.int64))
    metadata.state_rows.copy_(torch.tensor([1, 2, 3], dtype=torch.int64))
    op = PreparedCompressor.__new__(PreparedCompressor)
    op.pool, op.layer, op.ratio = pool, 2, 2
    values = torch.arange(12 * 512, dtype=torch.float32).view(12, 512)
    gates = -values
    for name in ("pending_values", "pending_gates", "pending_position"):
        pool.region("layer2." + name).fill_(42)
    op.commit(torch.tensor([2, 2, 0], dtype=torch.int32), (values, gates), metadata)
    assert pool.region("layer2.pending_position")[:, 0].tolist() == [42, 128, -1, 42, 42]
    assert torch.equal(pool.region("layer2.pending_values")[1], values[1])
    assert torch.equal(pool.region("layer2.pending_gates")[1], gates[1])
    assert pool.region("layer2.pending_values")[2:].eq(42).all()


def test_packed_proposal_depth_across_batches_and_budgets():
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _packed_proposal_depth

    for max_drafts in (5, 7):
        for batch in (1, 2, 4, 6, 8, 12, 16, 24, 32):
            upper = min(128, batch * max_drafts + batch)
            for packed_tokens in range(batch + 1, upper + 1):
                depth = _packed_proposal_depth(batch, packed_tokens, max_drafts)
                assert depth == min(max_drafts, packed_tokens - 1)
    assert _packed_proposal_depth(1, 2, 5) == 1
    assert _packed_proposal_depth(1, 6, 5) == 5
    assert _packed_proposal_depth(4, 5, 5) == 4
    assert _packed_proposal_depth(4, 6, 5) == 5
    assert _packed_proposal_depth(4, 12, 5) == 5
    assert _packed_proposal_depth(32, 64, 5) == 5
    assert _packed_proposal_depth(32, 128, 7) == 7

    for bad_args in ((0, 2, 5), (-1, 4, 5), (4, 4, 5), (4, 3, 5), (4, 5, 0), (4, 5, -2)):
        with pytest.raises(ValueError, match="packed proposal depth"):
            _packed_proposal_depth(*bad_args)


def test_prepared_draft_logit_slice_reuses_backbone_and_matches_full_block(monkeypatch):
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.deepseek41 import dspark

    batch, block, hidden_dim, vocab = 2, 8, 4, 6
    embedding_table = (torch.arange(16 * hidden_dim, dtype=torch.float32).view(16, hidden_dim) + 1) / 16
    norm_weight = torch.tensor([1., 1.5, 2., 2.5], dtype=torch.bfloat16)
    head_weight = (torch.arange(vocab * hidden_dim, dtype=torch.float32).view(vocab, hidden_dim) - 8) / 16

    layer_builds = []
    link_calls = []
    window_func_calls = []
    head_calls = []

    class FakeEmbedding:
        def __init__(self, weight, token_ids, out, *, num_rows, session, name):
            self.weight = weight

        def functional(self, *, session, dynamic_inputs):
            return self

        def __call__(self, *, token_ids, num_rows):
            return self.weight[token_ids]

    class FakeWindowMetadata:
        def __init__(self, metadata, *, mode, tokens, page_size, width):
            self.metadata = metadata

        def functional(self):
            window_func_calls.append(True)
            return self

        def __call__(self, metadata):
            return "indices"

    class FakeLayer:
        def __init__(self, idx, *args, **kwargs):
            layer_builds.append(idx)

        def __call__(self, incoming, pre_mix, metadata, indices, selection):
            # Distinct per-token shift across all 8 block positions.
            shifted = (incoming[0].float() + 0.125).bfloat16()
            return (shifted,), pre_mix, None, selection

    class FakeHead:
        def __init__(self, source, weight, local_out, out, **kwargs):
            self.rows = source.shape[0]
            self.weight = weight
            self.name = kwargs["name"]

        def functional(self, *, session):
            return self

        def __call__(self, hidden):
            assert hidden.shape[0] == self.rows
            head_calls.append((self.name, hidden.shape[0]))
            return torch.nn.functional.linear(hidden.float(), self.weight.float()).bfloat16()

    monkeypatch.setattr(dspark, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(dspark, "Rotary", lambda cfg, dev: "rotary")
    monkeypatch.setattr(dspark, "AttentionIndices", FakeWindowMetadata)
    monkeypatch.setattr(dspark, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(dspark, "_link_fused_mhc_layers", lambda layers: link_calls.append(len(layers)))
    monkeypatch.setattr(dspark, "PreparedVocabularyProjection", FakeHead)
    monkeypatch.setattr(dspark, "register_finalizer", lambda session, fn: None)

    weights = SimpleNamespace(
        embedding=embedding_table.bfloat16(),
        head=head_weight.bfloat16(),
        shard=SimpleNamespace(rank=0, world_size=1),
        config=SimpleNamespace(text={"rms_norm_eps": 1e-5}),
        draft=SimpleNamespace(layers=[object(), object()], draft_head=None, norm=norm_weight),
    )
    scratch = SimpleNamespace(
        embedding=torch.empty((batch * block, hidden_dim), dtype=torch.bfloat16),
        hidden=torch.empty((batch * block, hidden_dim), dtype=torch.bfloat16),
        local_logits=torch.empty((batch * block, vocab), dtype=torch.bfloat16),
        logits=torch.empty((batch * block, vocab), dtype=torch.bfloat16),
    )
    metadata = Metadata.allocate(batch * block, batch, 4, "cpu", samples=batch * block)

    backbone = dspark.PreparedDraft(
        weights, scratch, metadata, pool=None, runtime=None, vocabulary_runtime=None,
        coordinator=None, session=None, name="proposal2x9.draft", workspace=None,
    )
    assert layer_builds == [0, 1]
    assert link_calls == [2]
    assert window_func_calls == [True]
    assert backbone.logit_pre_sliced is False
    assert backbone.logit_shape == (batch * block, vocab)

    sliced = dspark.PreparedDraft(
        weights, scratch, metadata, pool=None, runtime=None, vocabulary_runtime=None,
        coordinator=None, session=None, name="proposal2x4.draft", workspace=None,
        logit_slice=(1, 4), backbone=backbone,
    )
    assert layer_builds == [0, 1]
    assert link_calls == [2]
    assert window_func_calls == [True]
    assert sliced.embedding is backbone.embedding
    assert sliced.window_metadata is backbone.window_metadata
    assert sliced.layers is backbone.layers
    assert sliced.logit_pre_sliced is True
    assert sliced.head_hidden_shape == (batch * block, hidden_dim)
    assert sliced.logit_shape == (batch * 3, vocab)
    assert sliced.local_logit_shape == (batch * 3, vocab)

    tokens = torch.arange(batch * block, dtype=torch.int64).view(batch, block)
    run_meta = Metadata.pack(
        torch.zeros(batch, dtype=torch.int64),
        torch.full((batch,), block, dtype=torch.int32),
        torch.arange(batch, dtype=torch.int64),
        torch.zeros((batch, 4), dtype=torch.int32),
        tokens,
        torch.tensor([batch], dtype=torch.int32),
        token_capacity=batch * block,
        sample_count=batch * block,
    )
    full_logits, _, full_features = backbone(run_meta)
    slice_logits, _, slice_features = sliced(run_meta)
    assert slice_features["head_hidden"].shape == (batch, block, hidden_dim)
    assert torch.equal(slice_features["head_hidden"], full_features["head_hidden"])
    assert head_calls == [("proposal2x9.draft.head", batch * block), ("proposal2x4.draft.head", batch * 3)]
    assert torch.equal(slice_logits.view(batch, 3, vocab), full_logits.view(batch, block, vocab)[:, 1:4])

    for bad_slice in ((-1, 2), (3, 3), (2, block + 1), (True, 3), (0, True), [1, 3]):
        with pytest.raises(ValueError, match="logit_slice"):
            dspark.PreparedDraft(
                weights, scratch, metadata, pool=None, runtime=None, vocabulary_runtime=None,
                coordinator=None, session=None, name="bad.draft", workspace=None,
                logit_slice=bad_slice, backbone=backbone,
            )

    # Mismatched backbone shape, weights, or non-PreparedDraft must be rejected.
    bad_shape_scratch = SimpleNamespace(
        embedding=scratch.embedding,
        hidden=torch.empty((batch * block, hidden_dim + 2), dtype=torch.bfloat16),
        local_logits=scratch.local_logits,
        logits=scratch.logits,
    )
    with pytest.raises(ValueError, match="draft backbone geometry"):
        dspark.PreparedDraft(
            weights, bad_shape_scratch, metadata, pool=None, runtime=None, vocabulary_runtime=None,
            coordinator=None, session=None, name="bad.shape", workspace=None,
            logit_slice=(1, 4), backbone=backbone,
        )
    other_weights = SimpleNamespace(**vars(weights))
    with pytest.raises(ValueError, match="draft backbone geometry"):
        dspark.PreparedDraft(
            other_weights, scratch, metadata, pool=None, runtime=None, vocabulary_runtime=None,
            coordinator=None, session=None, name="bad.weights", workspace=None,
            logit_slice=(1, 4), backbone=backbone,
        )
    with pytest.raises(ValueError, match="draft backbone geometry"):
        dspark.PreparedDraft(
            weights, scratch, metadata, pool=None, runtime=None, vocabulary_runtime=None,
            coordinator=None, session=None, name="bad.type", workspace=None,
            logit_slice=(1, 4), backbone=SimpleNamespace(head_hidden_shape=backbone.head_hidden_shape, weights=weights),
        )

    # head_hidden_shape must survive release_outputs() so narrower proposals can still share backbone.
    backbone.release_outputs()
    assert backbone.head_hidden_shape == (batch * block, hidden_dim)
    after_release = dspark.PreparedDraft(
        weights, scratch, metadata, pool=None, runtime=None, vocabulary_runtime=None,
        coordinator=None, session=None, name="proposal2x3.draft", workspace=None,
        logit_slice=(1, 3), backbone=backbone,
    )
    assert after_release.layers is backbone.layers


def _make_parallel_draft_owner(batch: int, width: int, vocab: int, *, logit_offset: int, vocabulary_parallel: bool):
    from types import SimpleNamespace

    block = 8
    requests = SimpleNamespace(
        capacity=batch,
        vocab_size=vocab,
        histogram=torch.zeros((batch, vocab), dtype=torch.int32),
        consumed_tokens=torch.tensor([3 + i for i in range(batch)], dtype=torch.int64),
        pending_token=torch.tensor([1 + i for i in range(batch)], dtype=torch.int64),
        generation=torch.full((batch,), 4, dtype=torch.int64),
        seed=torch.arange(101, 101 + batch, dtype=torch.int64),
    )
    inputs = SimpleNamespace(
        row_slot_ids=torch.arange(batch, dtype=torch.int32),
        row_generations=torch.full((batch,), 4, dtype=torch.int64),
        query_lengths=torch.full((batch,), width, dtype=torch.int32),
        request_state_rows=torch.arange(batch, dtype=torch.int64)[:, None],
        page_tables=torch.zeros((batch, 4), dtype=torch.int32),
        live_rows=torch.tensor([batch], dtype=torch.int32),
    )
    weights = SimpleNamespace(
        shard=SimpleNamespace(rank=0, world_size=1),
        config=SimpleNamespace(draft=SimpleNamespace(noise_token=vocab - 1, markov_rank=256)),
        draft=SimpleNamespace(
            markov_embedding=torch.zeros((vocab, 256), dtype=torch.bfloat16),
            markov_head=torch.zeros((vocab, 256), dtype=torch.bfloat16),
            confidence_head=torch.zeros((1, 4), dtype=torch.float32),
        ),
    )
    return SimpleNamespace(
        requests=requests,
        inputs=inputs,
        pool=SimpleNamespace(backing=torch.empty(0)),
        weights=weights,
        scratch=SimpleNamespace(local_logits=torch.empty((batch * width, vocab), dtype=torch.bfloat16)),
        draft_scratch=SimpleNamespace(rows=lambda tokens, samples: SimpleNamespace()),
        collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None),
        session=None,
        workspace=None,
        page_tokens=128,
        block_size=block,
        logit_offset=logit_offset,
        markov_runtime=None,
        block_proposal_broadcast=True,
        vocabulary_parallel_sampling=vocabulary_parallel,
        sampling_runtime=None,
        logprob_runtime=None,
        result_runtime=None,
        generation=torch.full((batch,), 4, dtype=torch.int64),
        offset=torch.zeros(batch, dtype=torch.int64),
        forwards=SimpleNamespace(decoder=None, context=None, draft=None, markov=None),
    )


def _patch_cpu_prepare_batch(monkeypatch, batch: int):
    from types import SimpleNamespace

    from hyperflare_recipes.components import parallel_draft

    monkeypatch.setattr(
        parallel_draft,
        "prepare_batch",
        lambda *args, **kwargs: SimpleNamespace(
            validation_input=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
            validation_sum=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
            functional=lambda: None,
            validate=lambda: (torch.zeros((1, 2 * batch), dtype=torch.bfloat16), torch.ones(batch, dtype=torch.bool)),
            begin=lambda values, present=None: SimpleNamespace(lengths=torch.ones(batch, dtype=torch.int32)),
        ),
    )


def test_parallel_draft_rejects_pre_sliced_with_selectors_or_shortlists(monkeypatch):
    from types import SimpleNamespace

    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    batch, width, vocab = 2, 3, 6
    _patch_cpu_prepare_batch(monkeypatch, batch)
    for mode in ("selector", "shortlisted_selector", "shortlist_output"):
        owner = _make_parallel_draft_owner(batch, width, vocab, logit_offset=0, vocabulary_parallel=False)

        def make_draft(*args, logit_slice=None, **kwargs):
            selector = None
            if mode == "selector":
                selector = SimpleNamespace(apply=lambda *a: None)
            elif mode == "shortlisted_selector":
                selector = SimpleNamespace(prepare_shortlists=lambda *a, **kw: None, top_k=4)
            return SimpleNamespace(
                logit_pre_sliced=True,
                logit_shape=(batch * (width - 1), vocab),
                logit_dtype=torch.bfloat16,
                local_logit_shape=(batch * (width - 1), vocab),
                local_logit_dtype=torch.bfloat16,
                selector=selector,
                shortlist_output=(mode == "shortlist_output"),
                release_outputs=lambda: None,
            )

        owner.forwards = SimpleNamespace(decoder=None, context=None, draft=make_draft, markov=None)
        with pytest.raises(ValueError, match="pre-sliced draft logits"):
            PreparedParallelDraftRound(owner, batch, width, "bad.selector", proposal_only=True)


@pytest.mark.parametrize("logit_offset", [0, 1])
@pytest.mark.parametrize("with_recurrent", [False, True])
def test_parallel_draft_vocabulary_parallel_pre_sliced_prepare_and_propose(monkeypatch, logit_offset, with_recurrent):
    from types import SimpleNamespace

    from hyperflare_recipes.components import dspark as component_dspark
    from hyperflare_recipes.components import vocabulary_sampling
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    batch, width, vocab = 2, 4, 6
    _patch_cpu_prepare_batch(monkeypatch, batch)
    monkeypatch.setattr(
        component_dspark,
        "PreparedMarkovEmbedding",
        lambda weights, tokens, *, session, name: (lambda tokens: torch.zeros((tokens.numel(), 256), dtype=torch.bfloat16)),
    )
    owner = _make_parallel_draft_owner(batch, width, vocab, logit_offset=logit_offset, vocabulary_parallel=True)
    pre_sliced_logits = torch.arange(batch * (width - 1) * vocab, dtype=torch.bfloat16).view(batch, width - 1, vocab)
    hidden_full = torch.arange(batch * owner.block_size * 4, dtype=torch.bfloat16).view(batch, owner.block_size, 4)

    class FakeRecurrent:
        def begin(self, context):
            return context

        def step(self, state, markov_token, step_hidden, context, step_base):
            return state, step_base + 1

    seen_prepare = []
    seen_run = []
    seen_steps = []

    class FakeVocabSoftmax:
        def __init__(self, logits, probabilities, valid, *args, **kwargs):
            seen_prepare.append(logits.shape)
            self.step_gated = False
            self.active_steps = width - 1

        def prepare(self):
            pass

        def functional(self, *, session=None):
            return self

        def run(self, base, drafts, *, probabilities, valid, **kwargs):
            seen_run.append(base.clone())
            drafts.copy_(torch.arange(1, width, dtype=torch.int64)[None, :].expand(batch, -1))
            probabilities.fill_(0.25)
            valid.fill_(True)

        def run_step(self, index, scores, drafts, *, probabilities, valid, **kwargs):
            seen_steps.append((index, scores[:, index].clone()))
            drafts[:, index] = index + 1
            probabilities[:, index].fill_(0.25)
            valid[:, index].fill_(True)

    monkeypatch.setattr(vocabulary_sampling, "PreparedVocabularySoftmax", FakeVocabSoftmax)

    def make_draft(*args, logit_slice=None, **kwargs):
        assert logit_slice == (logit_offset, logit_offset + width - 1)

        class PreSlicedVPDraft:
            logit_pre_sliced = True
            logit_shape = (batch * (width - 1), vocab)
            logit_dtype = torch.bfloat16
            local_logit_shape = (batch * (width - 1), vocab)
            local_logit_dtype = torch.bfloat16
            recurrent = FakeRecurrent() if with_recurrent else None

            def release_outputs(self):
                pass

            def __call__(self, metadata):
                return (
                    pre_sliced_logits.view(batch * (width - 1), vocab),
                    None,
                    {"hidden": hidden_full.view(batch * owner.block_size, 4), "recurrent_context": "ctx"},
                )

        return PreSlicedVPDraft()

    owner.forwards = SimpleNamespace(decoder=None, context=None, draft=make_draft, markov=None)
    op = PreparedParallelDraftRound(owner, batch, width, "vp.sliced", proposal_only=True)
    op.prepare()
    assert seen_prepare == [(batch, width - 1, vocab)]

    probabilities = torch.empty((batch, width - 1, vocab), dtype=torch.float32)
    proposal = op.propose(probabilities=probabilities)
    assert proposal.drafts.shape == (batch, width - 1)
    if with_recurrent:
        assert len(seen_steps) == width - 1
        for index, step_scores in seen_steps:
            assert torch.equal(step_scores, pre_sliced_logits[:, index] + 1)
    else:
        assert len(seen_run) == 1
        assert torch.equal(seen_run[0], pre_sliced_logits)


@pytest.mark.parametrize("logit_offset", [0, 1])
def test_parallel_draft_fuse_markov_pre_sliced_prepare_and_propose(monkeypatch, logit_offset):
    from types import SimpleNamespace

    from hyperflare_recipes.components import markov_sampling, parallel_draft
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    batch, width, vocab = 2, 4, 6
    _patch_cpu_prepare_batch(monkeypatch, batch)
    owner = _make_parallel_draft_owner(batch, width, vocab, logit_offset=logit_offset, vocabulary_parallel=False)
    pre_sliced_logits = torch.arange(batch * (width - 1) * vocab, dtype=torch.bfloat16).view(batch, width - 1, vocab)

    seen_prepare = []
    seen_run = []

    class FakeMarkovProposals:
        def __init__(self, base, *args, proposal_capacity=None, **kwargs):
            seen_prepare.append((base.shape, proposal_capacity))

        def prepare(self):
            pass

        def functional(self, *, session=None):
            return self

        def run(self, base, pending, drafts, probabilities, valid, seed, base_offset):
            seen_run.append(base.clone())
            drafts.copy_(torch.arange(1, width, dtype=torch.int64)[None, :].expand(batch, -1))
            probabilities.fill_(0.25)
            valid.fill_(True)

    class FakeTokenBroadcast:
        def __init__(self, *args, **kwargs):
            pass

        def begin(self, device):
            return "state"

        def finish(self, drafts, valid, active, limits):
            return drafts, valid, drafts[:, -1]

    monkeypatch.setattr(markov_sampling, "PreparedMarkovProposals", FakeMarkovProposals)
    monkeypatch.setattr(markov_sampling, "PreparedDraftTokenBroadcast", FakeTokenBroadcast)
    monkeypatch.setattr(parallel_draft, "prepare_sampling_broadcasts", lambda *args, **kwargs: None)

    def make_draft(*args, logit_slice=None, **kwargs):
        assert logit_slice == (logit_offset, logit_offset + width - 1)

        class PreSlicedDraft:
            logit_pre_sliced = True
            logit_shape = (batch * (width - 1), vocab)
            logit_dtype = torch.bfloat16
            local_logit_shape = (batch * (width - 1), vocab)
            local_logit_dtype = torch.bfloat16

            def release_outputs(self):
                pass

            def __call__(self, metadata):
                return pre_sliced_logits.view(batch * (width - 1), vocab), None, {}

        return PreSlicedDraft()

    owner.forwards = SimpleNamespace(
        decoder=None,
        context=None,
        draft=make_draft,
        markov=lambda *args, **kwargs: object(),
    )
    op = PreparedParallelDraftRound(owner, batch, width, "markov.sliced", proposal_only=True)
    op.prepare()
    assert seen_prepare == [((batch, width - 1, vocab), width - 1)]

    probabilities = torch.empty((batch, width - 1, vocab), dtype=torch.float32)
    proposal = op.propose(probabilities=probabilities)
    assert len(seen_run) == 1
    assert torch.equal(seen_run[0], pre_sliced_logits)
    assert proposal.drafts.tolist() == [[1, 2, 3], [1, 2, 3]]


def test_packed_speculative_round_zero_pad_skips_proposal_and_probability_pad(monkeypatch):
    from types import SimpleNamespace

    from hyperflare_recipes.components import packed_speculation
    from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
    from hyperflare_recipes.components.parallel_draft import DraftProposalState

    batch, eff_width, max_drafts, vocab = 4, 5, 7, 8
    drafts_depth = eff_width - 1
    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=torch.arange(batch, dtype=torch.int32),
            row_generations=torch.zeros(batch, dtype=torch.int64),
            live_rows=torch.tensor([batch], dtype=torch.int32),
            query_lengths=torch.full((batch,), eff_width, dtype=torch.int32),
        ),
        requests=SimpleNamespace(
            capacity=batch,
            generation=torch.zeros(batch, dtype=torch.int64),
            status=torch.ones(batch, dtype=torch.int32),
        ),
        pool=SimpleNamespace(backing=torch.empty(0)),
        weights=SimpleNamespace(shard=SimpleNamespace(world_size=1), draft=SimpleNamespace(confidence_head=None)),
        collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None),
        session=None,
        frame=torch.tensor(0, dtype=torch.int32),
    )
    raw_candidates = torch.arange(batch * eff_width, dtype=torch.int64).view(batch, eff_width)
    raw_drafts = raw_candidates[:, 1:]
    raw_valid = torch.ones((batch, drafts_depth), dtype=torch.bool)
    raw_masses = torch.ones((batch, drafts_depth, 1), dtype=torch.float32)
    raw_confidence = torch.full((batch, drafts_depth), 0.5, dtype=torch.float32)
    proposal_state = DraftProposalState(
        before=torch.zeros(batch, dtype=torch.int64),
        active=torch.ones(batch, dtype=torch.bool),
        candidates=raw_candidates,
        drafts=raw_drafts,
        valid=raw_valid,
        base_offset=torch.zeros(batch, dtype=torch.int64),
        metadata=None,
        tile_masses=raw_masses,
        confidence=raw_confidence,
    )

    source = SimpleNamespace(
        batch=batch,
        width=eff_width,
        owner=owner,
        distribution_confidence=True,
        probability_shape=(batch, drafts_depth, vocab),
        propose=lambda *, advance_rng, probabilities: (probabilities.fill_(0.125), proposal_state)[1],
        commit_draft_rng=lambda *, proposal: None,
    )
    verified = {}
    target = SimpleNamespace(
        batch=batch,
        width=eff_width,
        owner=owner,
        target_token_capacity=5,
        verify=lambda admitted, *, probabilities, proposal: verified.update(
            admitted=admitted, probabilities=probabilities, proposal=proposal
        ) or ("verified", probabilities, proposal),
    )

    monkeypatch.setattr(
        packed_speculation,
        "PreparedCausalPrefixAllocation",
        lambda *args, **kwargs: SimpleNamespace(
            functional=lambda: (lambda confidence, slots, submitted, source_valid, prefix_limits, query_lengths: torch.ones(batch, dtype=torch.bool))
        ),
    )
    monkeypatch.setattr(
        packed_speculation,
        "PreparedAllReduce",
        lambda *args, **kwargs: SimpleNamespace(
            functional=lambda *, session=None: (lambda values: torch.ones_like(values))
        ),
    )

    prefix_limits = torch.full((batch,), eff_width, dtype=torch.int32)
    confidence_output = torch.zeros((2, batch, max_drafts), dtype=torch.float32)
    round_op = PreparedPackedSpeculativeRound(source, target, prefix_limits, confidence_output, name="packed.zero_pad")

    pad_shapes = []
    real_pad = torch.nn.functional.pad

    def spy_pad(tensor, pad_spec, *args, **kwargs):
        pad_shapes.append(tuple(tensor.shape))
        return real_pad(tensor, pad_spec, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "pad", spy_pad)
    result = round_op()
    assert result[0] == "verified"
    # Only confidence_output ring padding should call pad; probabilities/candidates/drafts/valid/tile_masses must not.
    assert pad_shapes == [(batch, drafts_depth)]
    assert verified["probabilities"].shape == (batch, drafts_depth, vocab)
    assert verified["proposal"].candidates is raw_candidates
    assert verified["proposal"].drafts is raw_drafts
    assert verified["proposal"].valid is raw_valid
    assert verified["proposal"].tile_masses is raw_masses


def test_parallel_draft_accepts_param_and_pre_sliced_logit_indexing():
    from functools import partial
    from types import SimpleNamespace

    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound, _draft_accepts_param
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _prepare_draft
    from hyperflare_recipes.recipes.deepseek41.dfly2 import PreparedDFly2Draft

    dspark_factory = partial(_prepare_draft, draft_vocabulary_runtime=None, mla_compute_mode="auto")
    assert _draft_accepts_param(dspark_factory, "logit_slice") is True
    assert _draft_accepts_param(dspark_factory, "backbone") is True
    assert _draft_accepts_param(PreparedDFly2Draft, "logit_slice") is False
    assert _draft_accepts_param(PreparedDFly2Draft, "backbone") is False

    # Verify non-vocab-parallel propose() uses i (not i + logit_offset) when logit_pre_sliced is True.
    requests = SimpleNamespace(
        capacity=2, vocab_size=5, histogram=torch.zeros(2, 5, dtype=torch.int32),
        consumed_tokens=torch.tensor([3, 7]), pending_token=torch.tensor([1, 2]),
        generation=torch.tensor([4, 5]), seed=torch.tensor([101, 102], dtype=torch.int64),
    )
    inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
        query_lengths=torch.tensor([3, 3], dtype=torch.int32),
        request_state_rows=torch.tensor([[1], [2]]),
        page_tables=torch.tensor([[0], [1]], dtype=torch.int32),
        live_rows=torch.tensor([2], dtype=torch.int32),
    )
    owner = SimpleNamespace(
        requests=requests, inputs=inputs, block_size=8, logit_offset=1,
        weights=SimpleNamespace(config=SimpleNamespace(draft=SimpleNamespace(noise_token=4))),
        generation=torch.tensor([4, 5]), offset=torch.tensor([0, 0]),
    )
    operation = object.__new__(PreparedParallelDraftRound)
    operation.owner, operation.batch, operation.width = owner, 2, 3
    operation.generate_proposals, operation.vocabulary_parallel = True, False
    operation.validator = SimpleNamespace(
        validate=lambda: (torch.zeros(1, 5), torch.tensor([True, True])),
        begin=lambda totals, present: SimpleNamespace(lengths=torch.tensor([1, 1])),
    )
    operation.validation = lambda values: values
    pre_sliced_logits = torch.arange(2 * 2 * 5, dtype=torch.bfloat16).view(2, 2, 5)

    class PreSlicedDraft:
        logit_pre_sliced = True

        def __call__(self, metadata):
            return pre_sliced_logits.view(4, 5), None, {"head_hidden": torch.zeros(2, 8, 4)}

    seen_source_logits = []

    class StepSampler:
        has_source_logits = True
        layout = {"probabilities": ((2, 1, 5), torch.float32), "valid": ((2, 1), torch.bool)}

        def __init__(self, idx):
            self.idx = idx

        def run(self, scratch, logits, *, source_logits, shortlist_ids, candidates, seed, offset, sampled):
            seen_source_logits.append((self.idx, source_logits.clone()))
            sampled.fill_(self.idx + 1)
            scratch["valid"].fill_(True)
            scratch["probabilities"].fill_(0.2)
            return scratch["probabilities"]

    operation.draft = PreSlicedDraft()
    operation.operations = None, (StepSampler(0), StepSampler(1)), None, None
    operation.shortlisted_selector = operation.selector = operation.markov = None
    operation.full_proposal = operation.proposal_block = None
    probabilities = torch.empty(2, 2, 5)
    operation.propose(probabilities=probabilities)
    assert len(seen_source_logits) == 2
    assert torch.equal(seen_source_logits[0][1], pre_sliced_logits[:, 0])
    assert torch.equal(seen_source_logits[1][1], pre_sliced_logits[:, 1])


def test_mean_four_streams_bf16_matches_aten_mean_bitwise():
    from hyperflare_recipes.recipes.deepseek41.decoder import _mean_four_streams_bf16

    g = torch.Generator().manual_seed(20261130)
    random_rows = torch.randn((25000, 4, 16), dtype=torch.bfloat16, generator=g) * 10.0
    all_bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    finite_vals = all_bits[torch.isfinite(all_bits)]
    edge_idx = torch.randint(0, finite_vals.numel(), (100000, 4), generator=g)
    edge_rows = finite_vals[edge_idx].view(100000, 4, 1)
    special_rows = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [-0.0, -0.0, -0.0, -0.0],
        [0.0, -0.0, 0.0, -0.0],
        [1e-38, 1e-38, 1e-38, 1e-38],
        [1e-40, 1e-40, 1e-40, 1e-40],
        [1e-44, 1e-44, 1e-44, 1e-44],
        [3.38e38, 3.38e38, 3.38e38, 3.38e38],
        [1.0, -1.0, 1e-4, 1e-4],
        [1.0, 1e-3, -1.0, 1e-3],
        [1.0, 2.0, 3.0, 4.0],
    ], dtype=torch.bfloat16).unsqueeze(-1)

    for case in (random_rows, edge_rows, special_rows):
        expected = case.float().mean(1).bfloat16()
        actual = _mean_four_streams_bf16(case)
        assert actual.dtype == torch.bfloat16
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_decoder_aux_layers_fuses_without_aten_mean_or_copy(monkeypatch):
    from types import SimpleNamespace
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder

    monkeypatch.setattr(ds_decoder, "normalize", lambda x, w, out, eps: out.copy_(x))

    class FakeTableRequests:
        def __call__(self, metadata):
            return None

        def commit(self, *args):
            return None

    tokens, hidden = 8, 5120
    dec = object.__new__(ds_decoder.PreparedDecoder)
    dec.encoder_only = False
    dec.dfly2_indices = False
    dec.aux_layers = (1, 2)
    dec.auxiliary_shape = (tokens, 2 * hidden)
    dec.auxiliary_dtype = torch.bfloat16
    dec.index_capture_layers = ()
    dec.engram_consumers = {}
    dec.engram_overlaps = {}
    dec.ffn_engram_overlaps = {}
    dec.engram_projects = {}
    dec.row_shard_dma = False
    dec.row_shard_roce = False
    dec.row_shard_roce_attn = False
    dec.row_shard_attention = False
    dec.staging_shape = None
    dec.compact_head = True
    dec.compact_logits = True
    dec.scoring = None
    dec.vision = None
    dec.mode = "decode"
    dec.window_metadata = lambda m: None
    dec.table_requests = FakeTableRequests()
    dec.weights = SimpleNamespace(
        config=SimpleNamespace(decoder_start=None, text={"rms_norm_eps": 1e-6}),
        norm=torch.ones(hidden, dtype=torch.bfloat16),
    )
    dec.head = lambda x, row_indices=None: x[:, :4]

    g = torch.Generator().manual_seed(7)
    deltas = [torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, generator=g) * 0.25 for _ in range(3)]
    emb = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g)
    dec.safe_tokens = torch.zeros(tokens, dtype=torch.int64)
    dec.embedding = lambda *, token_ids, num_rows: emb

    class FakeLayer:
        boundary = None
        has_image_mask = False

        def __init__(self, idx):
            self.idx = idx

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            return (incoming[0] + deltas[self.idx],), pre_mix, None, selection

    dec.layers = tuple(FakeLayer(i) for i in range(3))
    meta = SimpleNamespace(
        token_ids=dec.safe_tokens,
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
        lengths=torch.ones(1, dtype=torch.int32),
    )

    _, _, auxiliary, _ = dec(meta)
    r0 = emb[:, None, :].expand(-1, 4, -1).contiguous()
    r1 = r0 + deltas[0]
    r2 = r1 + deltas[1]
    expected_aux = torch.cat((r1.float().mean(1).bfloat16(), r2.float().mean(1).bfloat16()), dim=1)
    assert auxiliary.dtype == torch.bfloat16 and auxiliary.shape == (tokens, 2 * hidden)
    assert torch.equal(auxiliary.view(torch.int16), expected_aux.view(torch.int16))

    gm = make_fx(lambda res1, res2, live: torch.where(
        live[:, None],
        torch.cat((ds_decoder._mean_four_streams_bf16(res1), ds_decoder._mean_four_streams_bf16(res2)), dim=1),
        0,
    ))(r1, r2, torch.tensor([True, False] * 4))
    targets = {n.target for n in gm.graph.nodes if n.op == "call_function"}
    assert torch.ops.aten.mean.dim not in targets
    assert torch.ops.aten.copy_.default not in targets


def test_deepseek41_draft_head_activation_mode_wiring(monkeypatch):
    """MXFP8 proposal heads wire activation_mode='auto'; NVFP4/BF16 stay 'a16' across DSpark and DFly2."""
    from types import SimpleNamespace

    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.vocabulary import draft_head_activation_mode
    from hyperflare_recipes.recipes.deepseek41 import dfly2, dspark

    fake_mx = object.__new__(MXFP8LinearWeight)
    object.__setattr__(fake_mx, "out_features", 32)
    fake_nv = object.__new__(NVFP4LinearWeight)
    object.__setattr__(fake_nv, "out_features", 32)
    fake_bf16 = torch.zeros((16, 16), dtype=torch.bfloat16)

    assert draft_head_activation_mode(fake_mx) == "auto"
    assert draft_head_activation_mode(fake_nv) == "a16"
    assert draft_head_activation_mode(fake_bf16) == "a16"

    recorded = []

    class _RecordHead:
        def __init__(self, source, weight, local_out, out, **kwargs):
            recorded.append((kwargs["name"], kwargs.get("activation_mode")))

        def functional(self, *args, **kwargs):
            return self

    class _DummyOp:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *args, **kwargs):
            return self

    monkeypatch.setattr(dspark, "PreparedEmbedding", _DummyOp)
    monkeypatch.setattr(dspark, "Rotary", lambda cfg, dev: "rotary")
    monkeypatch.setattr(dspark, "AttentionIndices", _DummyOp)
    monkeypatch.setattr(dspark, "PreparedLayer", _DummyOp)
    monkeypatch.setattr(dspark, "_link_fused_mhc_layers", lambda layers: None)
    monkeypatch.setattr(dspark, "PreparedVocabularyProjection", _RecordHead)
    monkeypatch.setattr(dspark, "register_finalizer", lambda session, fn: None)

    for label, head_obj, expected_mode in (
        ("mx", fake_mx, "auto"),
        ("nv", fake_nv, "a16"),
        ("bf16", None, "a16"),
    ):
        recorded.clear()
        weights = SimpleNamespace(
            embedding=torch.zeros((32, 16), dtype=torch.bfloat16),
            head=fake_bf16,
            shard=SimpleNamespace(rank=0, world_size=1),
            config=SimpleNamespace(text={"rms_norm_eps": 1e-5}),
            draft=SimpleNamespace(layers=[object()], draft_head=head_obj, norm=torch.ones(16, dtype=torch.bfloat16)),
        )
        scratch = SimpleNamespace(
            embedding=torch.empty((8, 16), dtype=torch.bfloat16),
            hidden=torch.empty((8, 16), dtype=torch.bfloat16),
            local_logits=torch.empty((8, 16), dtype=torch.bfloat16),
            logits=torch.empty((8, 16), dtype=torch.bfloat16),
        )
        metadata = Metadata.allocate(8, 2, 4, "cpu", samples=8)
        dspark.PreparedDraft(
            weights, scratch, metadata, pool=None, runtime=None, vocabulary_runtime=None,
            coordinator=None, session=None, name=f"draft.{label}", workspace=None,
        )
        assert recorded == [(f"draft.{label}.head", expected_mode)]

    # Verify DFly2 PreparedDFly2Correction wires the identical draft_head_activation_mode contract.
    monkeypatch.setattr(dfly2, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(dfly2, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(dfly2, "PreparedEmbedding", _DummyOp)
    monkeypatch.setattr(dfly2, "PreparedRMSNorm", _DummyOp)
    monkeypatch.setattr(dfly2, "prepare_projection", lambda *a, **kw: _DummyOp())
    monkeypatch.setattr(dfly2, "PreparedCompressedMLA", _DummyOp)
    monkeypatch.setattr(dfly2, "PreparedBF16GroupedOutputProjection", _DummyOp)
    monkeypatch.setattr(dfly2, "PreparedAllReduce", _DummyOp)
    monkeypatch.setattr(dfly2, "PreparedVocabularyProjection", _RecordHead)
    monkeypatch.setattr("hyperflare_recipes.components.rotary.PreparedRotaryAngles", _DummyOp)

    for label, head_obj, expected_mode in (
        ("mx", fake_mx, "auto"),
        ("nv", fake_nv, "a16"),
        ("bf16", None, "a16"),
    ):
        recorded.clear()
        corr_weights = {
            "local_corr_inter": 16,
            "local_heads": 4,
            "fused_rows": 48,
            "embed_norm": torch.ones(16, dtype=torch.bfloat16),
            "q_norm": torch.ones(8, dtype=torch.bfloat16),
            "kv_norm": torch.ones(8, dtype=torch.bfloat16),
            "block_sink": torch.zeros(4, dtype=torch.float32),
            "block_rel_bias": torch.zeros((4, 4), dtype=torch.float32),
            "block_gate_bias": torch.zeros(4, dtype=torch.float32),
            "e_proj": torch.zeros((48, 16), dtype=torch.bfloat16),
            "down_proj": torch.zeros((16, 16), dtype=torch.bfloat16),
            "wq_b": torch.zeros((32, 8), dtype=torch.bfloat16),
            "attn_sink": torch.zeros(4, dtype=torch.float32),
            "output": {"wo_a": None, "wo_b": None},
        }
        weights = SimpleNamespace(
            embedding=torch.zeros((32, 16), dtype=torch.bfloat16),
            head=fake_bf16,
            config=SimpleNamespace(
                text={"rms_norm_eps": 1e-5, "hidden_size": 16, "q_lora_rank": 8, "head_dim": 8},
                draft=SimpleNamespace(index_topk=4, target_kv_layers=(0,)),
                source=lambda _l: SimpleNamespace(layer=0),
            ),
            draft=SimpleNamespace(correction=corr_weights, draft_head=head_obj),
        )
        pool = SimpleNamespace(
            window=lambda _l, draft=False: torch.zeros((2, 128 * 528), dtype=torch.uint8),
            pages={"layer0.latent_page": torch.zeros((2, 64), dtype=torch.uint8)},
        )
        rotary = SimpleNamespace(frequencies={True: torch.zeros((16, 32), dtype=torch.float32)})
        dfly2.PreparedDFly2Correction(
            weights, batch=4, blocks=2, pool=pool, rotary=rotary,
            runtime=None, coordinator=None, session=None,
            name=f"dfly2.{label}", workspace=None,
        )
        assert recorded == [(f"dfly2.{label}.head", expected_mode)]
