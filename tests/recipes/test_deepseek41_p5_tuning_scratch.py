# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for shared declaration examples and split-pool allocation."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import dspark, paged_resume, parallel_draft
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41 import bootstrap
from hyperflare_recipes.recipes.deepseek41.decoder import Scratch


class _FakeFunctional:
    def functional(self, *args, **kwargs):
        return self


def test_scratch_allocate_logits_row_overrides_and_validation():
    examples = {}
    first = Scratch.allocate(
        8,
        16,
        1,
        "cpu",
        local_logits_rows=4,
        full_logits_rows=0,
        examples=examples,
        include_engram=False,
    )
    assert first.local_logits.shape == (4, 129280)
    assert first.logits.data_ptr() == first.local_logits.data_ptr()
    assert first.logits.shape == first.local_logits.shape

    explicit_full = Scratch.allocate(
        8,
        16,
        4,
        "cpu",
        local_logits_rows=2,
        full_logits_rows=3,
        examples=examples,
        include_engram=False,
    )
    assert explicit_full.local_logits.shape == (2, 129280 // 4)
    assert explicit_full.logits.shape == (3, 129280)

    for kwargs in (
        {"local_logits_rows": -1},
        {"full_logits_rows": -1},
        {"local_logits_rows": True},
        {"full_logits_rows": False},
    ):
        with pytest.raises(ValueError, match="nonnegative integer"):
            Scratch.allocate(4, 4, 1, "cpu", include_engram=False, **kwargs)


def test_metadata_allocate_shares_page_tables_when_examples_given():
    examples = {}
    large = Metadata.allocate(16, 4, 8, "cpu", examples=examples)
    small = Metadata.allocate(8, 2, 8, "cpu", examples=examples)

    assert large.page_table.shape == (4, 8)
    assert small.page_table.shape == (2, 8)
    assert small.page_table.data_ptr() == large.page_table.data_ptr()
    assert torch.all(small.page_table == -1)

    assert large.token_page_table.shape == (16, 8)
    assert small.token_page_table.shape == (8, 8)
    assert small.token_page_table.data_ptr() == large.token_page_table.data_ptr()
    assert torch.all(small.token_page_table == -1)

    single_row = Metadata.allocate(8, 1, 8, "cpu", examples=examples)
    assert single_row.page_table.data_ptr() == large.page_table.data_ptr()
    assert single_row.token_page_table.shape == (8, 8)
    assert single_row.token_page_table.data_ptr() == single_row.page_table.data_ptr()


def test_speculative_preparation_max_batch_dp_ep_and_release():
    recorded = []

    class _FakeScratch:
        @staticmethod
        def allocate(tokens, samples, world, device, *, experts, top_k, full_logits_rows=None, candidate_tokens=None):
            recorded.append((tokens, samples, world, experts, top_k, full_logits_rows, candidate_tokens))
            return SimpleNamespace(tokens=tokens)

    weights = SimpleNamespace(
        shard=SimpleNamespace(rank=0, world_size=4),
        config=SimpleNamespace(draft=SimpleNamespace(experts=64, top_k=4)),
    )
    pool = SimpleNamespace(backing=torch.zeros(1, device="cpu"))
    requests = SimpleNamespace(capacity=128, generation=torch.zeros(128, dtype=torch.int64))
    forwards = SimpleNamespace(scratch=_FakeScratch)
    meta_examples = {"keep": torch.zeros(1)}

    prep = dspark.SpeculativePreparation(
        weights,
        tables=None,
        pool=pool,
        requests=requests,
        inputs=None,
        scratch=SimpleNamespace(),
        draft_tokens=7,
        completion=None,
        frame=None,
        sequence=None,
        session=None,
        workspace=None,
        runtime=None,
        vocabulary_runtime=None,
        markov_runtime=None,
        coordinator=None,
        forwards=forwards,
        metadata_examples=meta_examples,
        max_batch=8,
    )
    assert recorded == [(56, 56, 1, 64, 4, 0, 1)]
    dspark.SpeculativePreparation(
        weights,
        tables=None,
        pool=pool,
        requests=requests,
        inputs=None,
        scratch=SimpleNamespace(),
        draft_tokens=7,
        completion=None,
        frame=None,
        sequence=None,
        session=None,
        workspace=None,
        runtime=object(),
        vocabulary_runtime=None,
        markov_runtime=None,
        coordinator=None,
        forwards=forwards,
        max_batch=8,
    )
    assert recorded[-1] == (56, 56, 4, 64, 4, None, 1)
    assert prep.metadata_examples is meta_examples
    prep.release_examples()
    assert prep.scratch is None
    assert prep.draft_scratch is None
    assert prep.metadata_examples is None

    for bad in (0, -4, True, 2.5):
        with pytest.raises(ValueError, match="positive integer"):
            dspark.SpeculativePreparation(
                weights,
                tables=None,
                pool=pool,
                requests=requests,
                inputs=None,
                scratch=SimpleNamespace(),
                draft_tokens=7,
                completion=None,
                frame=None,
                sequence=None,
                session=None,
                workspace=None,
                runtime=None,
                vocabulary_runtime=None,
                markov_runtime=None,
                coordinator=None,
                forwards=forwards,
                max_batch=bad,
            )


def test_prepared_markov_and_resume_reuse_shared_examples(monkeypatch):
    markov_ptrs = []

    def _fake_embedding(weight, tokens, out, **kwargs):
        markov_ptrs.append(("embed", out.data_ptr(), tuple(out.shape)))
        return _FakeFunctional()

    def _fake_proj(embedding, head, projected, **kwargs):
        markov_ptrs.append(("proj", projected.data_ptr(), tuple(projected.shape)))
        return _FakeFunctional()

    monkeypatch.setattr(dspark, "PreparedEmbedding", _fake_embedding)
    monkeypatch.setattr(dspark, "QuantizedProjection", _fake_proj)
    monkeypatch.setattr(dspark, "UnquantizedProjection", _fake_proj)

    examples = {}
    weights = SimpleNamespace(
        shard=SimpleNamespace(rank=0, world_size=1),
        config=SimpleNamespace(draft=SimpleNamespace(markov_rank=16)),
        draft=SimpleNamespace(
            markov_embedding=torch.empty((1, 16), dtype=torch.bfloat16),
            markov_head=SimpleNamespace(out_features=129280),
        ),
        head=SimpleNamespace(out_features=129280),
    )
    dspark.PreparedMarkov(
        weights,
        torch.zeros(4, dtype=torch.int32),
        runtime=None,
        coordinator=None,
        session=None,
        name="m4",
        examples=examples,
    )
    dspark.PreparedMarkov(
        weights,
        torch.zeros(2, dtype=torch.int32),
        runtime=None,
        coordinator=None,
        session=None,
        name="m2",
        examples=examples,
    )
    assert markov_ptrs[0][1] == markov_ptrs[2][1]
    assert markov_ptrs[1][1] == markov_ptrs[3][1]
    assert "dspark.markov.projected" in {key[0] for key in examples}
    local_backing_ptr = examples[("scratch.local_logits", torch.float32, torch.device("cpu"))].data_ptr()

    resume_ptrs = []

    class _FakeResumeState(_FakeFunctional):
        def __init__(self, *args, **kwargs):
            self.hidden = torch.empty((2, 16), dtype=torch.bfloat16)
            self.validation_input = torch.empty(1)
            self.validation_sum = torch.empty(1)

    class _FakeSampling(_FakeFunctional):
        def __init__(self, logits, *args, **kwargs):
            pass

        def prepare(self):
            pass

    monkeypatch.setattr(paged_resume, "PreparedResumeState", _FakeResumeState)
    monkeypatch.setattr(paged_resume, "PreparedAllReduce", lambda *a, **kw: _FakeFunctional())
    monkeypatch.setattr(
        paged_resume,
        "PreparedVocabularyProjection",
        lambda hidden, head, local, logits, **kw: (resume_ptrs.append((local.data_ptr(), logits.data_ptr())), _FakeFunctional())[1],
    )
    monkeypatch.setattr(paged_resume, "PreparedSampling", _FakeSampling)

    pool = SimpleNamespace(backing=torch.zeros(1, device="cpu"), last_hidden=torch.empty((4, 16), dtype=torch.bfloat16))
    inputs = SimpleNamespace(
        row_slot_ids=torch.zeros(4, dtype=torch.int32),
        row_generations=torch.zeros(4, dtype=torch.int32),
        live_rows=torch.ones(1, dtype=torch.int32),
        request_state_rows=torch.zeros(4, dtype=torch.int32),
    )
    requests = SimpleNamespace(vocab_size=129280)
    paged_resume.PreparedResume(
        weights,
        requests,
        pool,
        inputs,
        None,
        None,
        None,
        rows=2,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="r2",
        logits_dtype=torch.float32,
        gather=False,
        examples=examples,
    )
    assert resume_ptrs == [(local_backing_ptr, local_backing_ptr)]


def test_prepare_speculation_catalogs_allocates_split_storage_inside_split_pool(monkeypatch):
    from hyperflare_recipes.components import packed_speculation

    events = []

    class _FakePool:
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append("exit")
            return False

    class _FakeRound:
        def __init__(self, owner, batch, width, name, **kwargs):
            self.probability_shape = (batch, width, 64)
            self.vocabulary_parallel = False
            self.validator = None

        def prepare(self):
            pass

    def _fake_allocate(*args, **kwargs):
        events.append("allocate")
        return SimpleNamespace(host_resources=())

    monkeypatch.setattr(parallel_draft, "PreparedParallelDraftRound", _FakeRound)
    monkeypatch.setattr(packed_speculation.SplitProposalStorage, "allocate", staticmethod(_fake_allocate))
    monkeypatch.setattr(packed_speculation, "PreparedSplitProposalRound", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(packed_speculation, "PreparedSplitVerifyRound", lambda *a, **kw: SimpleNamespace())

    config = SimpleNamespace(
        request_capacity=4,
        speculative_schedule="split",
        packed_grammar_mask=False,
        draft_tokens=1,
        is_dfly2=False,
        speculative_widths=(2,),
        speculative_shapes=(),
        packed_speculative_shapes=((4, 8),),
        narrow_speculative_shapes=(),
        narrow_packed_speculative_shapes=((2, 4),),
    )
    spec = SimpleNamespace(requests=SimpleNamespace(vocab_size=64))
    bootstrap._prepare_speculation_catalogs(
        config,
        spec,
        spec,
        add=lambda *a, **kw: None,
        buffers={},
        requests=spec.requests,
        forward_inputs=("query_lengths",),
        host_allocate=lambda _name, shape, dtype: SimpleNamespace(
            host_view=torch.zeros(shape, dtype=dtype),
            device_view=torch.zeros(shape, dtype=dtype),
        ),
        device=torch.device("cpu"),
        split_pool=_FakePool(),
    )
    assert events == ["enter", "allocate", "exit", "enter", "allocate", "exit"]
