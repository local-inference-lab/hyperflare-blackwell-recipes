# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4 replicates markov_head on every rank, removing the Markov gather channel."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.dspark import PreparedMarkov
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek4 import bootstrap, recipe, weights as ds4_weights
from ignition.preparation.rebuild_manifest import declare_weights


class _StubLoader:
    """Minimal loader recording exact load_tensor arguments without huge allocations."""

    def __init__(self, shard, *, vocab=256, rank=256, draft_layers=1):
        self.shard = shard
        self.vocab = vocab
        self.rank = rank
        self.config = SimpleNamespace(
            layers=1,
            draft=SimpleNamespace(layers=draft_layers, markov_rank=rank),
        )
        self._sources = {}
        self.tensor_calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def load_layer(self, i, *, draft=False):
        return f"layer:{i}:draft={draft}"

    def load_linear(self, name, **kwargs):
        return f"linear:{name}"

    def load_linear_group(self, names, **kwargs):
        return f"group:{names}"

    def load_head_mix(self, prefix):
        return {"prefix": prefix}

    def load_tensors(self, names):
        return tuple(self.load_tensor(n) for n in names)

    def load_tensor(self, name, *, extent=None, temporary=False):
        self.tensor_calls.append((name, extent, temporary))
        if name == "head.weight":
            # Keep target head small in CPU unit tests; extent is asserted separately.
            return torch.zeros((4, 16), dtype=torch.bfloat16)
        if name.endswith("markov_w2.weight"):
            rows = self.vocab if extent is None else (extent.stop - extent.start)
            return torch.zeros((rows, self.rank), dtype=torch.bfloat16)
        if name.endswith("markov_w1.weight"):
            return torch.zeros((self.vocab, self.rank), dtype=torch.bfloat16)
        return torch.zeros((4,), dtype=torch.bfloat16)


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("markov_q", [None, "nvfp4"])
def test_deepseek4_loads_replicated_markov_head_and_declares_weights(monkeypatch, world, markov_q):
    shard = TensorParallelShard(rank=world - 1, world_size=world)
    created_loaders = []

    def fake_loader(manifest, device, *, shard, progress=None, dspark=True):
        loader = _StubLoader(shard, vocab=256, rank=256)
        created_loaders.append(loader)
        return loader

    nvfp4_calls = []

    def fake_nvfp4(tensor):
        nvfp4_calls.append(tuple(tensor.shape))
        return SimpleNamespace(
            kind="nvfp4",
            out_features=tensor.shape[0],
            in_features=tensor.shape[1],
            weight=torch.zeros((tensor.shape[0], tensor.shape[1] // 2), dtype=torch.uint8),
        )

    monkeypatch.setattr(ds4_weights, "DeepSeekWeightLoader", fake_loader)
    monkeypatch.setattr(ds4_weights.ModelConfig, "load", classmethod(lambda cls, path: SimpleNamespace(layers=1)))
    monkeypatch.setattr(ds4_weights, "allocated_tensor_bytes", lambda device: 0)
    monkeypatch.setattr("hyperflare_recipes.components.vocabulary.nvfp4_draft_head", fake_nvfp4)

    manifest = SimpleNamespace(metadata_path="unused")
    loaded = ds4_weights.ModelWeights.load(
        manifest,
        "cpu",
        shard=shard,
        dspark=True,
        markov_head_quantization=markov_q,
    )
    loader = created_loaders[-1]
    calls_by_name = {name: (extent, temp) for name, extent, temp in loader.tensor_calls}

    # Output head stays vocabulary-sharded; Markov head is replicated across all ranks.
    assert calls_by_name["head.weight"] == (slice(*shard.partition(129280, alignment=64)), False)
    assert calls_by_name["mtp.0.markov_head.markov_w2.weight"] == (None, markov_q == "nvfp4")

    if markov_q is None:
        assert isinstance(loaded.draft.markov_head, torch.Tensor)
        assert loaded.draft.markov_head.shape == (256, 256)
        assert not nvfp4_calls
        declared = declare_weights(loaded, components=("embedding", "norm", "head", "head_mix", "draft", "vision"))
        assert ("draft", "draft") in declared.components
        assert declared.roots["weights"].draft.markov_head is loaded.draft.markov_head
    else:
        assert loaded.draft.markov_head.kind == "nvfp4"
        assert nvfp4_calls == [(256, 256)]


def test_markov_head_quantization_rejects_unsupported_fp8():
    """Unsupported fp8 markov_head_quantization must fail fast in config and weight loaders."""
    with pytest.raises(ValueError, match="omitted or nvfp4"):
        bootstrap.PreparationConfig(
            devices=(0, 1),
            parameters=replace(
                recipe.RECIPE.parameters,
                max_concurrency=16,
                draft_quantization=replace(
                    recipe.RECIPE.parameters.draft_quantization,
                    markov_head_quantization="fp8",
                ),
            ),
        )
    with pytest.raises(ValueError, match="omitted or nvfp4"):
        ds4_weights.DSparkWeights.load(SimpleNamespace(), markov_head_quantization="fp8")
    with pytest.raises(ValueError, match="omitted or nvfp4"):
        ds4_weights.ModelWeights.load(
            SimpleNamespace(), torch.device("cpu"), shard=TensorParallelShard(0, 2), markov_head_quantization="fp8"
        )


def test_prepare_rank_wires_replicated_markov_and_block_proposal_broadcast(monkeypatch, tmp_path):
    """prepare_rank must pass markov_runtime=None and block_proposal_broadcast=True to SpeculativePreparation."""
    captured = {}

    class StopAfterSpeculation(Exception):
        pass

    def fake_speculation(*args, **kwargs):
        captured.update(kwargs)
        raise StopAfterSpeculation()

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def register_benchmark_resource(self, *args, **kwargs):
            pass

        def register_scratch(self, *args, **kwargs):
            pass

    class FakeStorage:
        peer_storage = object()

        def transient(self):
            return nullcontext()

        def allocate(self, *args, **kwargs):
            return torch.empty((1,), dtype=torch.uint8)

    fake_pool = SimpleNamespace(backing=torch.empty((1,), dtype=torch.uint8),
                                memory_capacity=torch.empty((1,), dtype=torch.int64),
                                clear_for_preparation=lambda: None)
    fake_weights = SimpleNamespace(
        config=SimpleNamespace(draft=SimpleNamespace(layers=1, markov_rank=256)),
        vision={},
        allocated_bytes=0,
    )
    (tmp_path / "config.json").write_text("{}")
    fake_manifest = SimpleNamespace(metadata_path=tmp_path, shards=(), shard_paths=())
    cfg = bootstrap.PreparationConfig(
        devices=(0, 1),
        parameters=replace(recipe.RECIPE.parameters, max_concurrency=16),
    )
    vocab_rt = object()
    coll_rt = object()
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", lambda snap: fake_manifest)
    monkeypatch.setattr("hyperflare_recipes.components.model.validate_max_position_embeddings", lambda *a, **kw: None)
    monkeypatch.setattr(bootstrap, "CollectivePreparation", lambda g: SimpleNamespace(spans_hosts=False))
    monkeypatch.setattr(bootstrap.ModelWeights, "load", classmethod(lambda cls, *a, **kw: fake_weights))
    monkeypatch.setattr(bootstrap, "release_unused", lambda: None)
    monkeypatch.setattr(bootstrap, "continuation_layout",
                        lambda *a, **kw: SimpleNamespace(row_bytes=16, snapshot_capacity=lambda b: 4))
    monkeypatch.setattr(bootstrap, "page_bytes", lambda *a, **kw: 16)
    monkeypatch.setattr(bootstrap, "virtual_device_memory", lambda *a, **kw: 1024)
    monkeypatch.setattr(bootstrap.ContinuationPool, "allocate", classmethod(lambda cls, *a, **kw: fake_pool))
    monkeypatch.setattr(bootstrap.DeviceRequestState, "allocate",
                        classmethod(lambda cls, *a, **kw: SimpleNamespace(grammar_mask=torch.zeros(1), grammar_enabled=torch.zeros(1))))
    monkeypatch.setattr(bootstrap.BatchInputs, "allocate",
                        classmethod(lambda cls, *a, **kw: SimpleNamespace(buffers=lambda: {})))
    monkeypatch.setattr(bootstrap.AdmissionBuffers, "allocate",
                        classmethod(lambda cls, *a, **kw: SimpleNamespace(__dataclass_fields__={})))
    monkeypatch.setattr(bootstrap.StateCommands, "allocate",
                        classmethod(lambda cls, *a, **kw: SimpleNamespace(buffers=lambda: {})))
    monkeypatch.setattr(bootstrap.CompletionOutputs, "allocate",
                        classmethod(lambda cls, *a, **kw: SimpleNamespace(buffers=lambda: {})))
    monkeypatch.setattr(bootstrap, "attach_recipe_grammar_delivery", lambda *a, **kw: None)
    monkeypatch.setattr(bootstrap, "_collective_runtimes", lambda *a, **kw: (coll_rt, coll_rt, vocab_rt))
    monkeypatch.setattr(bootstrap, "RecordedPreparationSession", FakeSession)
    monkeypatch.setattr(bootstrap, "ScratchArena", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap.Scratch, "allocate", classmethod(lambda cls, *a, **kw: object()))
    monkeypatch.setattr(bootstrap.VisionInputs, "allocate", classmethod(lambda cls, *a, **kw: SimpleNamespace(buffers=lambda: {})))
    monkeypatch.setattr(bootstrap.PrefillVisionInputs, "allocate", classmethod(lambda cls, *a, **kw: SimpleNamespace(buffers=lambda: {})))
    monkeypatch.setattr(bootstrap, "VisionState", lambda *a, **kw: object())
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: torch.empty(a[0] if isinstance(a[0], tuple) else a, dtype=kw.get("dtype", torch.float32)))
    monkeypatch.setattr("hyperflare_recipes.components.dspark.SpeculativePreparation", fake_speculation)

    with pytest.raises(StopAfterSpeculation):
        bootstrap.prepare_rank(
            tmp_path, cfg, rank=0, group=None, core_storage=FakeStorage(),
        )
    assert captured["markov_runtime"] is None
    assert captured["block_proposal_broadcast"] is True
    assert captured["runtime"] is coll_rt
    assert captured["vocabulary_runtime"] is vocab_rt


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("kind", ["bf16", "nvfp4"])
def test_prepared_markov_accepts_replicated_and_rejects_sharded_without_runtime(monkeypatch, world, kind):
    import hyperflare_recipes.components.dspark as dspark_mod

    class FakeOp:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(dspark_mod, "PreparedEmbedding", FakeOp)
    monkeypatch.setattr(dspark_mod, "UnquantizedProjection", FakeOp)
    monkeypatch.setattr(dspark_mod, "QuantizedProjection", FakeOp)
    monkeypatch.setattr(dspark_mod, "PreparedAllGather",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("replicated markov must not gather")))

    vocab, rank = 129280, 64
    if kind == "bf16":
        head = torch.empty((vocab, rank), dtype=torch.bfloat16)
        sharded_head = torch.empty((vocab // world, rank), dtype=torch.bfloat16)
    else:
        head = SimpleNamespace(out_features=vocab)
        sharded_head = SimpleNamespace(out_features=vocab // world)

    weights = SimpleNamespace(
        config=SimpleNamespace(draft=SimpleNamespace(markov_rank=rank)),
        shard=TensorParallelShard(0, world),
        draft=SimpleNamespace(markov_embedding=torch.empty((vocab, rank), dtype=torch.bfloat16), markov_head=head),
    )
    op = PreparedMarkov(weights, torch.zeros(4, dtype=torch.int64), runtime=None, coordinator=None,
                        session=None, name="m")
    assert op.gather is None

    bad_weights = SimpleNamespace(
        config=weights.config,
        shard=weights.shard,
        draft=SimpleNamespace(markov_embedding=weights.draft.markov_embedding, markov_head=sharded_head),
    )
    with pytest.raises(ValueError, match="vocabulary partition must match"):
        PreparedMarkov(bad_weights, torch.zeros(4, dtype=torch.int64), runtime=None, coordinator=None,
                       session=None, name="bad")


@pytest.mark.parametrize("batch,width,head_kind,expect_route", [
    (1, 6, "bf16", "fused_token"),
    (2, 6, "bf16", "fused_token"),
    (4, 6, "bf16", "fused_token"),
    (6, 6, "bf16", "block_broadcast"),
    (8, 6, "bf16", "fused_token"),
    (12, 6, "bf16", "block_broadcast"),
    (8, 6, "nvfp4", "block_broadcast"),
    (4, 1, "bf16", "none"),
])
def test_parallel_draft_round_prepare_selects_expected_proposal_route(
    monkeypatch, batch, width, head_kind, expect_route
):
    """Exercise production PreparedParallelDraftRound.prepare() for DeepSeek V4 shapes."""
    from hyperflare_recipes.components import markov_sampling, parallel_draft
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    vocab, rank = 128, 64
    block = max(1, width - 1)
    requests = SimpleNamespace(
        vocab_size=vocab,
        capacity=batch,
        histogram=torch.zeros((batch, 1), dtype=torch.int32),
    )
    inputs = SimpleNamespace(
        row_slot_ids=torch.arange(batch, dtype=torch.int32),
        row_generations=torch.zeros(batch, dtype=torch.int64),
        live_rows=torch.tensor([batch], dtype=torch.int32),
        query_lengths=torch.full((batch,), width, dtype=torch.int32),
        request_state_rows=torch.arange(batch, dtype=torch.int64)[:, None],
        page_tables=torch.zeros((batch, 4), dtype=torch.int32),
    )
    head = (torch.zeros((vocab, rank), dtype=torch.bfloat16) if head_kind == "bf16"
            else SimpleNamespace(out_features=vocab))
    weights = SimpleNamespace(
        shard=TensorParallelShard(0, 2),
        config=SimpleNamespace(draft=SimpleNamespace(noise_token=vocab - 1, markov_rank=rank)),
        draft=SimpleNamespace(
            markov_embedding=torch.zeros((vocab, rank), dtype=torch.bfloat16),
            markov_head=head,
        ),
    )

    def make_draft(*args, **kwargs):
        return SimpleNamespace(
            logit_pre_sliced=False,
            logit_shape=(batch * block, vocab),
            logit_dtype=torch.bfloat16,
            local_logit_shape=(batch * block, vocab // 2),
            local_logit_dtype=torch.bfloat16,
            selector=None,
            release_outputs=lambda: None,
        )

    owner = SimpleNamespace(
        requests=requests,
        inputs=inputs,
        pool=SimpleNamespace(backing=torch.empty(0)),
        weights=weights,
        scratch=SimpleNamespace(local_logits=torch.empty((batch * width, vocab // 2), dtype=torch.bfloat16)),
        draft_scratch=SimpleNamespace(rows=lambda tokens, samples: SimpleNamespace()),
        collectives=dict(runtime=None, vocabulary_runtime="vocab_rt", coordinator=None),
        session=None,
        workspace=None,
        page_tokens=256,
        block_size=block,
        logit_offset=0,
        markov_runtime=None,
        block_proposal_broadcast=True,
        vocabulary_parallel_sampling=False,
        sampling_runtime=None,
        logprob_runtime=None,
        result_runtime=None,
        generation=torch.zeros(batch, dtype=torch.int64),
        offset=torch.zeros(batch, dtype=torch.int64),
        forwards=SimpleNamespace(
            decoder=None,
            context=None,
            draft=make_draft,
            markov=lambda *a, **kw: SimpleNamespace(logit_dtype=torch.float32),
        ),
    )

    class FakePreparedMarkovProposals:
        def __init__(self, *args, **kwargs):
            self.prepared = False

        def prepare(self):
            self.prepared = True

        def functional(self, **kwargs):
            return self

    class FakeTokenBroadcast:
        def __init__(self, *args, runtime, **kwargs):
            self.runtime = runtime

    class FakeDraftDistribution:
        def __init__(self, *args, **kwargs):
            self.prepared = False

        def bind_logits(self, *args, **kwargs):
            pass

        def prepare(self):
            self.prepared = True

        def functional(self, **kwargs):
            return self

    class FakeBlockBroadcast:
        def __init__(self, proposals, *args, runtime, **kwargs):
            self.proposals = proposals
            self.runtime = runtime

    monkeypatch.setattr(
        parallel_draft,
        "prepare_batch",
        lambda *args, **kwargs: SimpleNamespace(
            validation_input=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
            validation_sum=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
            functional=lambda: None,
        ),
    )
    monkeypatch.setattr(parallel_draft, "PreparedAllReduce",
                        lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(parallel_draft, "PreparedDraftDistribution", FakeDraftDistribution)
    monkeypatch.setattr(parallel_draft, "PreparedDraftBlockBroadcast", FakeBlockBroadcast)
    monkeypatch.setattr(parallel_draft, "prepare_sampling_broadcasts", lambda *a, **kw: None)
    monkeypatch.setattr(markov_sampling, "PreparedMarkovProposals", FakePreparedMarkovProposals)
    monkeypatch.setattr(markov_sampling, "PreparedDraftTokenBroadcast", FakeTokenBroadcast)

    op = PreparedParallelDraftRound(owner, batch, width, f"ds4.b{batch}.w{width}", proposal_only=True)
    op.prepare()
    _, proposals, _, _ = op.operations

    if expect_route == "fused_token":
        assert isinstance(op.full_proposal, FakePreparedMarkovProposals) and op.full_proposal.prepared
        assert isinstance(op.proposal_block, FakeTokenBroadcast) and op.proposal_block.runtime == "vocab_rt"
        assert proposals == ()
    elif expect_route == "block_broadcast":
        assert op.full_proposal is None
        assert isinstance(op.proposal_block, FakeBlockBroadcast) and op.proposal_block.runtime == "vocab_rt"
        assert len(proposals) == width - 1
    else:
        assert op.full_proposal is None
        assert op.proposal_block is None
        assert proposals == ()

    # Non-replicated markov_runtime must still be rejected by block_proposal_broadcast.
    if expect_route == "block_broadcast":
        owner.markov_runtime = object()
        bad = PreparedParallelDraftRound(owner, batch, width, "ds4.bad", proposal_only=True)
        with pytest.raises(ValueError, match="block proposal broadcast requires replicated proposal work"):
            bad.prepare()
