# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for TerminalPrefill catalog split and non-sampling prefill decoders across functional recipes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import BatchInputs
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.prompt_logprobs import (
    prefill_graph_count,
    prefill_variants,
    terminal_prefill_capacities,
)
from hyperflare_recipes.recipes.deepseek4 import contract as deepseek4_contract
from hyperflare_recipes.recipes.deepseek4.decoder import PreparedDecoder as DeepSeek4Decoder
from hyperflare_recipes.recipes.ergo import contract as ergo_contract
from hyperflare_recipes.recipes.ergo.decoder import PreparedDecoder as ErgoDecoder
from hyperflare_recipes.recipes.gemma4 import contract as gemma4_contract
from hyperflare_recipes.recipes.gemma4.decoder import PreparedDecoder as Gemma4Decoder
from hyperflare_recipes.recipes.glm53 import contract as glm53_contract
from hyperflare_recipes.recipes.glm53.generation import PreparedGeneration as Glm53Generation
from hyperflare_recipes.recipes.glm53.stack import PreparedDecoder as Glm53Decoder
from hyperflare_recipes.recipes.kimi3 import contract as kimi3_contract
from hyperflare_recipes.recipes.kimi3.decoder import PreparedDecoder as Kimi3Decoder
from hyperflare_recipes.recipes.minimax_m3 import contract as minimax_m3_contract
from hyperflare_recipes.recipes.minimax_m3.decoder import PreparedDecoder as MiniMaxM3Decoder
from hyperflare_recipes.recipes.minimax_m3.frontend import FRONTEND as MINIMAX_M3_FRONTEND
from hyperflare_recipes.recipes.nemotron_h import contract as nemotron_h_contract
from hyperflare_recipes.recipes.nemotron_h.decoder import PreparedDecoder as NemotronHDecoder
from ignition.components.capacity import prefill_capacities
from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import AdmissionBuffers
from ignition.components.state_transfer import StateCommands
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature


@pytest.mark.parametrize("chunk", [256, 512, 4096, 8192])
def test_prefill_variants_and_graph_count_bound_terminal_window_to_256(chunk):
    prefills = prefill_capacities(chunk)
    terminal = set(terminal_prefill_capacities(prefills, has_terminal_op=True))
    assert terminal == {c for c in prefills if c > 256}
    inferred_window = max(c for c in prefills if c not in terminal)
    assert inferred_window == 256

    expanded = [
        (capacity, variant)
        for capacity in prefills
        for variant in prefill_variants("prefill", capacity, terminal)
    ]
    assert (256, ("prefill", True)) in expanded
    assert (256, ("terminal_prefill", True)) not in expanded
    for capacity in terminal:
        assert (capacity, ("prefill", False)) in expanded
        assert (capacity, ("terminal_prefill", True)) in expanded

    assert prefill_variants("scored_prefill", chunk, terminal) == (("scored_prefill", True),)
    assert prefill_variants("decode", 4, terminal) == (("decode", True),)
    assert prefill_graph_count(prefills, None, terminal=terminal) == len(prefills) + len(terminal)
    assert prefill_graph_count(prefills, None) == len(prefills)


@pytest.mark.parametrize("mode", ["decode", "verify"])
def test_all_functional_decoders_reject_non_sampling_outside_prefill(mode):
    with pytest.raises(ValueError, match="non-sampling decoder requires prefill"):
        ErgoDecoder(
            None, None, None, None, mode=mode, runtime=None, route_runtime=None,
            embedding_runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="bad", workspace=None, sample=False,
        )
    with pytest.raises(ValueError, match="non-sampling decoder requires prefill"):
        Gemma4Decoder(
            None, None, None, None, mode=mode, session=None, name="bad",
            workspace=None, examples={}, sample=False,
        )
    with pytest.raises(ValueError, match="non-sampling decoder requires prefill"):
        MiniMaxM3Decoder(
            None, None, None, None, mode=mode, runtime=None, embedding_runtime=None,
            vocabulary_runtime=None, coordinator=None, session=None, name="bad",
            workspace=None, sample=False,
        )
    with pytest.raises(ValueError, match="non-sampling decoder requires prefill"):
        NemotronHDecoder(
            None, None, None, None, mode=mode, session=None, name="bad",
            workspace=None, sample=False,
        )
    with pytest.raises(ValueError, match="non-sampling decoder requires prefill"):
        Kimi3Decoder(
            None, None, None, None, mode=mode, runtime=None, vocabulary_runtime=None,
            embedding_runtime=None, router_runtime=None, vision_state=None,
            coordinator=None, session=None, name="bad", workspace=None,
            buffers=None, kda_records=object() if mode == "verify" else None, sample=False,
        )
    with pytest.raises(ValueError, match="non-sampling decoder requires prefill"):
        DeepSeek4Decoder(
            None, None, None, None, None, mode=mode, runtime=None,
            vocabulary_runtime=None, coordinator=None, session=None,
            name="bad", workspace=None, sample=False,
        )
    with pytest.raises(ValueError, match="non-sampling decoder requires prefill"):
        Glm53Decoder(
            None, None, None, None, mode=mode, runtime=None,
            vocabulary_runtime=None, coordinator=None, session=None,
            name="bad", workspace=None, sample=False,
        )


def _dummy_pool_and_buffers(*, capacity=2, prefill=128, vocab=256):
    layout = SimpleNamespace(
        row_bytes=64,
        region=lambda name: SimpleNamespace(offset=0, nbytes=8, dtype=torch.int64, shape=(1,)),
        fields=(),
    )
    pool = SimpleNamespace(
        backing=torch.zeros((capacity + 1, 64), dtype=torch.uint8),
        memory_capacity=torch.tensor([capacity + 1, 2], dtype=torch.int64),
        layout=layout,
        pages={},
        config=SimpleNamespace(text={"compress_ratios": [1]}),
    )
    inputs = BatchInputs.allocate(prefill, 2, "cpu", capacity=capacity)
    admission = AdmissionBuffers.allocate("cpu", vocab_size=vocab, capacity=capacity)
    buffers = dict(
        inputs.buffers(),
        **StateCommands.allocate("cpu", capacity=capacity).buffers(),
        **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
        **CompletionOutputs.allocate((2, capacity, 24), device="cpu").buffers(),
        state_pool=pool.backing,
        memory_capacity=pool.memory_capacity,
        request_pending_token=torch.zeros(capacity, dtype=torch.int64),
        sampling_grammar_mask=torch.zeros((capacity, (vocab + 31) // 32), dtype=torch.int32),
        vision_left=torch.zeros(prefill, dtype=torch.int32),
        vision_right=torch.zeros(prefill, dtype=torch.int32),
        vision_token_indices=torch.zeros(prefill, dtype=torch.int32),
        vision_feature_slot=torch.zeros(1, dtype=torch.int32),
        prompt_target_tokens=torch.zeros(prefill, dtype=torch.int32),
    )
    fields = (*inputs.buffers(), "sampling_grammar_mask")
    return pool, buffers, fields


@pytest.mark.parametrize("recipe_name", [
    "ergo",
    "gemma4",
    "minimax_m3",
    "nemotron_h",
    "kimi3",
    "deepseek4",
    "glm53",
])
def test_functional_recipe_contracts_emit_terminal_prefill(recipe_name):
    if not hasattr(p, "TERMINAL_PREFILL"):
        pytest.skip("requires TERMINAL_PREFILL protobuf operation")
    pool, buffers, base_fields = _dummy_pool_and_buffers()
    fields = (
        (*base_fields, "vision_left", "vision_right", "vision_token_indices", "vision_feature_slot")
        if recipe_name == "deepseek4"
        else base_fields
    )
    signatures = {
        "prefill4096": GraphSignature("prefill", 1, 4096, fields, speculation_enabled=False),
        "terminal_prefill4096": GraphSignature("terminal_prefill", 1, 4096, fields, speculation_enabled=False),
    }
    if recipe_name == "deepseek4":
        signatures["scored_prefill4096"] = GraphSignature(
            "scored_prefill", 1, 4096, (*fields, "prompt_target_tokens"), speculation_enabled=False
        )

    if recipe_name == "ergo":
        doc = ergo_contract.prepare(signatures, buffers, pool, vocabulary=256)
    elif recipe_name == "gemma4":
        doc = gemma4_contract.prepare(signatures, buffers, pool, vocabulary=256)
    elif recipe_name == "minimax_m3":
        doc = minimax_m3_contract.prepare(signatures, buffers, pool, vocabulary=256, frontend=MINIMAX_M3_FRONTEND)
    elif recipe_name == "nemotron_h":
        doc = nemotron_h_contract.prepare(signatures, buffers, pool, vocabulary=256)
    elif recipe_name == "kimi3":
        doc = kimi3_contract.prepare(signatures, buffers, pool, vocabulary=256, vision=False)
    elif recipe_name == "deepseek4":
        doc = deepseek4_contract.prepare(signatures, buffers, pool, page_tokens=64, draft_lag=None)
    elif recipe_name == "glm53":
        doc = glm53_contract.prepare(signatures, buffers, pool, page_tokens=64, draft_lag=None)
    else:
        raise AssertionError(recipe_name)

    by_name = {graph["graph"]: graph for graph in doc["graphs"]}
    assert by_name["prefill4096"]["kind"] == p.PREFILL
    assert by_name["terminal_prefill4096"]["kind"] == p.TERMINAL_PREFILL
    assert {entry["source"] for entry in by_name["terminal_prefill4096"]["inputs"]} == {
        entry["source"] for entry in by_name["prefill4096"]["inputs"]
    }
    if recipe_name == "deepseek4":
        for name in ("prefill4096", "terminal_prefill4096", "scored_prefill4096"):
            sources = {entry["source"] for entry in by_name[name]["inputs"]}
            assert p.IMAGE_LEFT_CONTEXT in sources
            assert p.IMAGE_RIGHT_CONTEXT in sources
        assert by_name["scored_prefill4096"]["kind"] == p.SCORED_PREFILL


def test_paged_generation_non_terminal_preserves_draft_context_when_absorb_context_enabled(monkeypatch):
    """PreparedGeneration(sample=False, absorb_context=True) skips sampling while running draft context."""
    from hyperflare_recipes.components import paged_generation as pg

    events = []

    class DummyAllReduce:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, value):
            return value

    class DummySampling:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

        def run(self, logits):
            events.append(("sample_run", logits))

        def record_completion(self):
            events.append(("record_completion",))

    class DummyContext:
        def __init__(self, *args, **kwargs):
            events.append(("context_init",))

        def functional(self):
            return self

        def __call__(self, auxiliary, lengths, metadata):
            events.append(("context_run", auxiliary))

    monkeypatch.setattr(pg, "PreparedAllReduce", DummyAllReduce)
    monkeypatch.setattr(pg, "PreparedSampling", DummySampling)
    monkeypatch.setattr(pg, "prepare_sampling_broadcast", lambda *a, **k: events.append(("sampling_broadcast",)))
    monkeypatch.setattr(pg, "save_hidden", lambda *a, **k: events.append(("save_hidden",)))

    metadata = SimpleNamespace(
        state_rows=torch.tensor([1], dtype=torch.int64),
        lengths=torch.tensor([4], dtype=torch.int32),
        live_counts=torch.tensor([4, 1], dtype=torch.int32),
        starts=torch.tensor([0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        token_ids=torch.zeros(4, dtype=torch.int64),
        positions=torch.arange(4, dtype=torch.int32),
    )

    class DummyBatch:
        def __init__(self):
            self.rows = 1
            self.validation_input = torch.zeros(1)
            self.validation_sum = torch.zeros(1)
            self.requests = object()
            self.inputs = SimpleNamespace(
                row_slot_ids=torch.zeros(1, dtype=torch.int32),
                row_generations=torch.zeros(1, dtype=torch.int64),
                live_rows=torch.ones(1, dtype=torch.int32),
                sample_enabled=torch.ones(1, dtype=torch.bool),
            )
            self.metadata = metadata

        def functional(self):
            return self

        def validate(self):
            return torch.zeros(1), torch.ones(1, dtype=torch.bool)

        def begin(self, validation, *, present):
            return metadata

        def finish(self, meta):
            events.append(("batch_finish",))

    class DummyDecoder:
        weights = SimpleNamespace(draft=object())
        scratch = SimpleNamespace(logits=torch.zeros((1, 8)))
        auxiliary = torch.zeros((4, 8))
        pool = SimpleNamespace(last_hidden=torch.zeros((2, 8)))
        head = None

        def release_outputs(self):
            pass

        def __call__(self, meta):
            return None, None, self.auxiliary, ()

    gen = PreparedGeneration(
        DummyDecoder(),
        DummyBatch(),
        object(),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64),
        runtime=None,
        coordinator=None,
        session=None,
        name="prefill4096.generation",
        workspace=None,
        context_factory=DummyContext,
        sample=False,
        absorb_context=True,
    )
    assert gen.compilation_variant == "record_context"
    gen()
    assert ("context_init",) in events
    assert ("sampling_broadcast",) not in events
    assert ("save_hidden",) not in events
    assert ("batch_finish",) in events
    assert ("record_completion",) in events
    assert any(event[0] == "context_run" for event in events)


@pytest.mark.parametrize("full_feedback", [False, True])
def test_glm53_generation_non_terminal_saves_hidden_only_for_mtp_feedback(monkeypatch, full_feedback):
    """GLM 5.3 non-terminal prefill skips sampling while preserving pool.last_hidden for MTP."""
    from hyperflare_recipes.recipes.glm53 import generation as glm_gen

    events = []

    class DummyAllReduce:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, value):
            return value

    class DummySampling:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

        def run(self, logits):
            events.append(("sample_run", logits))

        def record_completion(self):
            events.append(("record_completion",))

    monkeypatch.setattr(glm_gen, "PreparedAllReduce", DummyAllReduce)
    monkeypatch.setattr(glm_gen, "PreparedSampling", DummySampling)
    monkeypatch.setattr(glm_gen, "save_hidden", lambda *a, **k: events.append(("save_hidden",)))

    metadata = SimpleNamespace(
        token_ids=torch.zeros(4, dtype=torch.int64),
        recurrent=SimpleNamespace(convolution_slots=torch.tensor([1], dtype=torch.int64)),
    )
    decoder_state = object()
    pool = SimpleNamespace(decoder=decoder_state, last_hidden=torch.zeros((2, 8)))
    hidden_value = torch.ones((1, 8)) if full_feedback else None
    feedback_value = torch.ones((4, 8)) if full_feedback else None

    class DummyDecoder:
        def __init__(self):
            self.metadata = metadata
            self.weights = SimpleNamespace(shard=0)
            self.state = decoder_state
            self.scratch = SimpleNamespace(logits=torch.zeros((1, 8)))
            self.full_feedback = full_feedback
            self.lm_head = None

        def functional(self, **kwargs):
            return self

        def __call__(self, meta):
            return hidden_value, None, feedback_value, None

    class DummyBatch:
        def __init__(self):
            self.metadata = metadata
            self.shard = 0
            self.capacity = 1
            self.rows = 1
            self.requests = object()
            self.inputs = SimpleNamespace(
                row_slot_ids=torch.zeros(1, dtype=torch.int32),
                row_generations=torch.zeros(1, dtype=torch.int64),
                live_rows=torch.ones(1, dtype=torch.int32),
                sample_enabled=torch.ones(1, dtype=torch.bool),
            )

        def functional(self):
            return self

        def validate(self):
            return torch.zeros((1, 8), dtype=torch.bfloat16), torch.ones(1, dtype=torch.bool)

        def begin(self, validation, present):
            return metadata

        def finish(self, meta):
            events.append(("batch_finish",))

    gen = Glm53Generation(
        DummyDecoder(),
        DummyBatch(),
        object(),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64),
        pool=pool,
        runtime=None,
        coordinator=None,
        session=None,
        name="prefill4096.generation",
        sample=False,
    )
    assert gen.compilation_variant == ("record_feedback" if full_feedback else "record")
    out = gen.forward()
    assert out.logits is None
    assert (out.hidden is not None) is full_feedback
    assert (("save_hidden",) in events) is full_feedback
    assert ("batch_finish",) in events
    assert ("record_completion",) in events
    assert not any(event[0] == "sample_run" for event in events)


def test_functional_non_sampling_decoders_skip_head_during_forward():
    """Calling non-sampling decoders executes the prefill backbone path and returns None logits without a head."""
    from hyperflare_recipes.components.paged_batch import Metadata

    m = Metadata.pack(
        torch.tensor([0]),
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([1]),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.tensor([[1, 2]]),
        torch.tensor([1], dtype=torch.int32),
        token_capacity=2,
        sample_count=1,
    )

    # Gemma 4 non-sampling prefill skips final norm and head.
    gemma = Gemma4Decoder.__new__(Gemma4Decoder)
    gemma.sample = False
    gemma.sliding_inv_freq = gemma.full_inv_freq = torch.ones(1)
    gemma.embedding = lambda *, token_ids, num_rows: token_ids[:, None].expand(-1, 4).to(torch.bfloat16)
    gemma.embed_scale = torch.tensor(1, dtype=torch.bfloat16)
    gemma.ple_embedding = None
    gemma.vision = None
    gemma.layers = []
    gemma.weights = SimpleNamespace(norm=None)
    gemma.eps, gemma.softcap = 1e-6, 0.5
    gemma.scoring = None
    gemma.head = None
    assert gemma(m) == (None, None, None, None)

    # Ergo non-sampling prefill skips head while preserving records/auxiliary shape.
    ergo = ErgoDecoder.__new__(ErgoDecoder)
    ergo.sample = False
    ergo.mode = "prefill"
    ergo.compact_logits = False
    ergo.auxiliary_layers = ()
    ergo.embedding = lambda *, token_ids, num_rows: token_ids[:, None].expand(-1, 4).to(torch.float32)
    ergo.initial_norm = lambda residual: residual.to(torch.bfloat16)
    ergo.layers = []
    ergo.scoring = None
    ergo.head = None
    assert ergo(m) == (None, None, None, ())

    # MiniMax M3 non-sampling prefill skips final norm and head.
    m3 = MiniMaxM3Decoder.__new__(MiniMaxM3Decoder)
    m3.sample = False
    m3.mode = "prefill"
    m3.fused = False
    m3.vision = None
    m3.taps = {}
    m3.schedules = lambda lengths, qsl: None
    m3.embedding = SimpleNamespace(
        lookup=lambda *, token_ids, num_rows: token_ids[:, None].expand(-1, 4).to(torch.bfloat16),
        gather=lambda local: local,
    )
    m3.layers = []
    m3.norm = m3.head = None
    assert m3(m) == (None, None, None, None)

    # Nemotron-H non-sampling prefill skips head while keeping final residual norm.
    nem = NemotronHDecoder.__new__(NemotronHDecoder)
    nem.sample = False
    nem.mode = "prefill"
    nem.replay = None
    nem.context_capture = None
    nem.vision_state = None
    nem.attn_token_rows = None
    nem.target_layers = ()
    nem.embedding = lambda *, token_ids, num_rows: token_ids[:, None].expand(-1, 4).to(torch.bfloat16)
    nem.layers = []
    nem.final = lambda residual, output: residual
    nem.scoring = None
    nem.head = None
    assert nem(m) == (None, None, None, {})

    # DeepSeek V4 non-sampling prefill skips collapse, norm, and head.
    ds4 = DeepSeek4Decoder.__new__(DeepSeek4Decoder)
    ds4.sample = False
    ds4.mode = "prefill"
    ds4.vision = None
    ds4.feedback = None
    ds4.aux_layers = ()
    ds4.embedding = lambda *, token_ids, num_rows: token_ids[:, None].expand(-1, 4).to(torch.bfloat16)
    ds4.indices = lambda meta, visible=None: None
    ds4.layers = [lambda incoming, meta, indices: (incoming[0], None)]
    ds4.scoring = ds4.collapse = ds4.norm = ds4.head = None
    hidden, logits, aux, records = ds4(m)
    assert (hidden, logits, aux) == (None, None, None)
    assert records == (None,)

    # Kimi 3 non-sampling prefill skips final residual mix and head.
    kimi = Kimi3Decoder.__new__(Kimi3Decoder)
    kimi.sample = False
    kimi.mode = "prefill"
    kimi.sequences = 1
    kimi.verification_columns = 1
    kimi.tokens = 2
    kimi.hidden = 4
    kimi.residual_blocks = 1
    kimi.shared_index_type = None
    kimi.replay = None
    kimi.vision_state = None
    kimi.row_shard_prefill = False
    kimi.pipeline_chunk = None
    kimi.auxiliary_layers = ()
    kimi.weights = SimpleNamespace(config=SimpleNamespace(text={"attn_res_block_size": 1, "rms_norm_eps": 1e-6}))
    kimi.embedding = SimpleNamespace(
        lookup=lambda token_ids, num_rows: token_ids[:, None].expand(-1, 4).to(torch.bfloat16),
        gather=lambda local: local,
    )
    kimi.layers = []
    kimi.scoring = None
    kimi.head = None
    kimi.compact_head = False
    hidden, logits, aux, (records, _) = kimi(m)
    assert (hidden, logits, aux, records) == (None, None, None, None)

    # GLM 5.3 non-sampling prefill without feedback skips final norm and lm_head completely.
    glm = Glm53Decoder.__new__(Glm53Decoder)
    glm._tiered_moe = None
    glm.mode = "prefill"
    glm.sample = False
    glm.need_final_norm = False
    glm.full_feedback = False
    glm.pipelined = False
    glm.shard_rows = None
    glm.sharded_final_norm = False
    glm.weight_gather = None
    glm.vision = None
    glm.scoring = None
    glm.lm_head = None
    glm.device = torch.device("cpu")
    glm.weights = SimpleNamespace(tree=SimpleNamespace(model=SimpleNamespace(language_model=None)))
    glm.embedding = lambda *, token_ids, num_rows: token_ids[:, None].expand(-1, 4).to(torch.bfloat16)
    glm.layers = []
    glm_meta = SimpleNamespace(
        token_ids=torch.tensor([1, 2]),
        recurrent=SimpleNamespace(num_tokens=torch.tensor([2], dtype=torch.int32)),
        indexed=None,
        sample_indices=torch.tensor([1]),
    )
    assert glm(glm_meta) == (None, None, None, None)

