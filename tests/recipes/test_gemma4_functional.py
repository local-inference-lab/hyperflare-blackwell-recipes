"""CPU dataflow checks for Gemma's runtime metadata and local outputs."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.gemma4.attention import PreparedAttention, cache_bindings, declaration_tensor, rms_norm
from hyperflare_recipes.recipes.gemma4.decoder import PreparedDecoder, Scratch, SoftcappedResume
from hyperflare_recipes.recipes.gemma4.speculative import PreparedAssistant


def test_declaration_examples_share_shapes_without_aliasing_operator_roles():
    examples = {}
    config = SimpleNamespace(hidden=16, vocabulary=32, vocabulary_partition=lambda shard: (0, 32, 32))
    first = Scratch.allocate(128, 1, config, device="cpu", examples=examples)
    second = Scratch.allocate(128, 1, config, device="cpu", examples=examples)
    assert first.activations is second.activations
    assert first.local_logits is second.local_logits
    assert first.logits is not first.local_logits
    left = declaration_tensor(examples, "layer.gate", (128, 64), torch.bfloat16, "cpu")
    right = declaration_tensor(examples, "layer.up", (128, 64), torch.bfloat16, "cpu")
    assert left is declaration_tensor(examples, "layer.gate", (128, 64), torch.bfloat16, "cpu")
    assert left is not right


@pytest.mark.parametrize("route", ["sliding", "wide_decode", "split_prefill"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("prefill_query_scale", [None, 2.0])
def test_attention_passes_local_queries_and_runtime_cache_operands(monkeypatch, route, shared, prefill_query_scale):
    from hyperflare_recipes.recipes.gemma4 import attention as attention_module

    sliding = route == "sliding"
    attention = PreparedAttention.__new__(PreparedAttention)
    attention.heads, attention.kv_heads, attention.dim = 2, 1, 4
    attention.shared_kv, attention.is_sliding = shared, sliding
    attention.mode, attention.window = "decode", 4
    attention.frozen_kv = attention.is_sliding_donor = False
    attention.prefill_query_scale = prefill_query_scale
    attention.eps = 1e-6
    attention.q_norm = attention.k_norm = torch.ones(4)
    attention.q_proj = lambda source: source.clone()
    attention.k_proj = lambda source: source[:, :4].clone()
    attention.v_proj = None
    attention.o_proj = lambda source: source
    attention.reduce = lambda source: source
    attention.history_key = torch.zeros((2, 4, 1, 4), dtype=torch.float8_e4m3fn)
    attention.history_value = torch.zeros((2, 4, 1, 4), dtype=torch.float8_e4m3fn)
    attention.staged_pages = torch.tensor([[0]])
    written, queries, committed = [], [], []

    def writer(key, value, slots):
        written.append((key.clone(), value.clone(), slots.clone()))

    def fake_commit(key, value, hk, hv, m, counts):
        committed.append((key.clone(), value.clone(), counts.clone()))

    monkeypatch.setattr(attention_module, "commit_circular_kv", fake_commit)
    attention.writer_v = attention.writer_k = writer
    metadata = SimpleNamespace(
        page_table=torch.tensor([[3, 4]]),
        query_start_loc=torch.tensor([0, 2]),
        lengths=torch.tensor([2], dtype=torch.int32),
        starts=torch.tensor([0], dtype=torch.int64),
    )
    bindings = SimpleNamespace(slots=torch.tensor([384, 385]), lengths=torch.tensor([2]))

    def attend(query, *args, **kwargs):
        if sliding:
            assert args[2] is metadata
        else:
            assert kwargs["page_table"] is metadata.page_table
            assert kwargs["cache_seqlens"] is bindings.lengths
            assert kwargs["cu_seqlens_q"] is metadata.query_start_loc
        queries.append(query.clone())
        return query

    if route == "split_prefill":
        attention.attention = None
        attention.attention_lo = lambda query, **kwargs: attend(query, **kwargs)[..., :2]
        attention.attention_hi = lambda query, **kwargs: attend(query, **kwargs)[..., 2:]
    else:
        attention.attention = attend
        attention.attention_lo = attention.attention_hi = None
    source = torch.arange(16).reshape(2, 8).to(torch.bfloat16)
    output = attention(
        source,
        torch.ones(2, 4),
        torch.zeros(2, 4),
        metadata=metadata,
        cache_metadata=bindings,
        sliding_donor=[torch.zeros(2, 1, 4), torch.zeros(2, 1, 4)] if shared else None,
    )
    expected = rms_norm(source.view(2, 2, 4), attention.q_norm, attention.eps)
    expected_global_query = (
        expected * prefill_query_scale
        if route == "split_prefill" and prefill_query_scale is not None
        else expected
    )
    assert torch.equal(output, expected_global_query.flatten(1))
    assert len(written) == (0 if sliding or shared else 2)
    assert len(committed) == (1 if sliding and not shared else 0)
    assert all(torch.equal(row[2], bindings.slots) for row in written)
    expected_calls = 2 if route == "split_prefill" else 1
    assert len(queries) == expected_calls
    assert all(torch.equal(query, expected_global_query) for query in queries)


@pytest.mark.parametrize("prefill_query_scale", [None, 2.0])
def test_circular_sliding_attention_prefill_stages_and_commits(monkeypatch, prefill_query_scale):
    from hyperflare_recipes.recipes.gemma4 import attention as attention_module

    attention = PreparedAttention.__new__(PreparedAttention)
    attention.heads, attention.kv_heads, attention.dim, attention.q_cap = 2, 1, 4, 4
    attention.shared_kv, attention.is_sliding = False, True
    attention.mode, attention.window = "prefill", 4
    attention.frozen_kv = attention.is_sliding_donor = False
    attention.prefill_query_scale = prefill_query_scale
    attention.image_attention = None
    attention.eps = 1e-6
    attention.q_norm = attention.k_norm = torch.ones(4)
    attention.q_proj = lambda source: source.clone()
    attention.k_proj = lambda source: source[:, :4].clone()
    attention.v_proj = None
    attention.o_proj = lambda source: source
    attention.reduce = lambda source: source
    attention.history_key = torch.zeros((2, 4, 1, 4), dtype=torch.bfloat16 if prefill_query_scale else torch.float8_e4m3fn)
    attention.history_value = torch.zeros((2, 4, 1, 4), dtype=torch.bfloat16 if prefill_query_scale else torch.float8_e4m3fn)
    attention.staged_pages = torch.tensor([[0]])
    staged_k = torch.zeros((1, 4, 1, 4), dtype=attention.history_key.dtype)
    staged_v = torch.zeros((1, 4, 1, 4), dtype=attention.history_key.dtype)
    attention.staging = lambda key, value, *, metadata: (staged_k, staged_v)
    seen, committed = [], []

    def fake_attend(query, *, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q):
        seen.append((query.clone(), k_cache, v_cache, page_table, cache_seqlens.clone(), cu_seqlens_q))
        return query

    monkeypatch.setattr(attention_module, "commit_circular_kv", lambda *a: committed.append(a))
    attention.attention = fake_attend
    metadata = SimpleNamespace(
        page_table=torch.tensor([[3, 4]]),
        query_start_loc=torch.tensor([0, 2]),
        lengths=torch.tensor([2], dtype=torch.int32),
        starts=torch.tensor([5], dtype=torch.int64),
    )
    bindings = SimpleNamespace(slots=torch.tensor([384, 385]), lengths=torch.tensor([2]))
    source = torch.arange(16).reshape(2, 8).to(torch.bfloat16)
    attention(source, torch.ones(2, 4), torch.zeros(2, 4), metadata=metadata, cache_metadata=bindings)
    expected_q = rms_norm(source.view(2, 2, 4), attention.q_norm, attention.eps)
    if prefill_query_scale is not None:
        expected_q = expected_q * prefill_query_scale
    assert len(seen) == 1 and torch.equal(seen[0][0], expected_q)
    assert seen[0][1] is staged_k and seen[0][2] is staged_v
    assert seen[0][3] is attention.staged_pages and torch.equal(seen[0][4], torch.tensor([6], dtype=torch.int32))
    assert len(committed) == 1


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_cache_bindings_follow_runtime_lengths_and_pages(batch):
    starts = torch.arange(batch, dtype=torch.int64) * 128 + 127
    lengths = torch.ones(batch, dtype=torch.int32)
    states = torch.arange(1, batch + 1, dtype=torch.int64)
    pages = torch.arange(batch * 4, dtype=torch.int32).view(batch, 4)
    tokens = torch.ones(batch, 1, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    first = Metadata.pack(starts, lengths, states, pages, tokens, live,
                          token_capacity=batch, sample_count=batch)
    pack_cache = torch.compile(cache_bindings, backend="eager", fullgraph=True)
    bindings = pack_cache(first)
    assert torch.equal(bindings.lengths, (starts + 1).int())
    expected_pages = pages.gather(1, (starts // 128)[:, None]).flatten()
    assert torch.equal(bindings.slots, expected_pages.long() * 128 + 127)
    lengths[-1] = 0
    second = Metadata.pack(starts + 1, lengths, states, pages.flip(0), tokens, live,
                           token_capacity=batch, sample_count=batch)
    updated = pack_cache(second)
    assert updated.slots[-1] == -1
    assert updated.lengths[-1] == 0
    assert bindings.lengths[-1] > 0


def test_decoder_uses_runtime_ids_and_softcaps_prompt_and_completion_logits():
    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.sliding_inv_freq = decoder.full_inv_freq = torch.ones(1)
    decoder.embedding = lambda *, token_ids, num_rows: token_ids[:, None].expand(-1, 4).to(torch.bfloat16)
    decoder.embed_scale = torch.tensor(1, dtype=torch.bfloat16)
    decoder.ple_embedding = None
    decoder.vision = None
    decoder.layers = []
    decoder.weights = SimpleNamespace(norm=torch.ones(4))
    decoder.eps, decoder.softcap = 1e-6, 0.5
    decoder.head = lambda source: source.clone()
    prompt_logits = []
    decoder.scoring = SimpleNamespace(parts=((0, 2, lambda source: source.clone(), prompt_logits.append),))
    for ids in (torch.tensor([1, 2]), torch.tensor([3, 5])):
        m = Metadata.pack(torch.tensor([0]), torch.tensor([2], dtype=torch.int32), torch.tensor([1]),
                          torch.zeros((1, 1), dtype=torch.int32), ids[None], torch.tensor([1], dtype=torch.int32),
                          token_capacity=2, sample_count=1)
        hidden, logits, auxiliary, records = decoder(m)
        expected = rms_norm(ids[:, None].expand(-1, 4).to(torch.bfloat16), torch.ones(4), decoder.eps)
        capped = (torch.tanh(expected.float() / .5) * .5).to(expected.dtype)
        assert torch.equal(hidden, expected[-1:])
        assert torch.equal(logits, capped[-1:])
        assert torch.equal(prompt_logits[-1], capped)
        assert auxiliary is None and records is None


@pytest.mark.parametrize("ordered", [False, True])
def test_assistant_returns_recurrent_projection_and_runtime_logits(ordered):
    assistant = PreparedAssistant.__new__(PreparedAssistant)
    assistant.batch = 2
    assistant.target_config = SimpleNamespace(vocabulary=8)
    assistant.draft_config = SimpleNamespace(hidden=4)
    assistant.weights = SimpleNamespace(draft=SimpleNamespace(norm=torch.ones(4)))
    assistant.sliding_inv_freq = assistant.full_inv_freq = torch.ones(1)
    assistant.embedding = lambda *, token_ids, num_rows: token_ids[:, None].expand(-1, 4).to(torch.bfloat16)
    assistant.embed_scale = torch.tensor(1, dtype=torch.bfloat16)
    assistant.pre_projection = lambda source: source[:, :4] + source[:, 4:]
    assistant.post_projection = lambda source: source * 2
    assistant.layers = []
    assistant.eps, assistant.softcap = 1e-6, None
    if ordered:
        assistant.head = None
        assistant.centroid_proj = lambda source: source[:, :2]
        assistant.top_k, assistant.vocab_per_centroid = 1, 4
        assistant.canonical_table = torch.arange(8).view(2, 4)
        assistant.head_weight = torch.arange(32).view(8, 4).to(torch.bfloat16)
    else:
        assistant.head = lambda source: source.repeat(1, 2)
    previous = torch.arange(8).view(2, 4).to(torch.bfloat16)
    args = (torch.tensor([3, 4]), previous, torch.tensor([129, 130]), torch.tensor([1, 2]),
            torch.zeros((2, 4), dtype=torch.int32), torch.tensor([2], dtype=torch.int32), torch.ones(2, dtype=torch.bool))
    logits, projected = assistant.step(0, *args)
    normalized = rms_norm(args[0][:, None].to(torch.bfloat16) + previous, torch.ones(4), assistant.eps)
    assert torch.equal(projected, normalized * 2)
    assert logits.shape == (2, 8)
    assert torch.isfinite(logits).all()
    _, changed = assistant.step(1, args[0] + 1, projected, *args[2:])
    assert not torch.equal(changed, projected)


def test_resume_softcaps_runtime_projection(monkeypatch):
    from hyperflare_recipes.components.paged_resume import PreparedResume

    observed = []

    def fake_init(self, *args, **kwargs):
        self.state = SimpleNamespace(
            validate=lambda: (torch.ones(1), torch.ones(1, dtype=torch.bool)),
            gather=lambda totals, *, present: totals.reshape(1, 1),
        )
        self.validation = lambda source: source
        self.projection = lambda hidden: hidden * 100
        self.completion = SimpleNamespace(run=observed.append)
        self.grammar_delivery = None

    monkeypatch.setattr(PreparedResume, "__init__", fake_init)
    resume = SoftcappedResume(softcap=2)
    resume()
    assert torch.equal(observed[0], torch.tensor([[2.]]))


def test_verify_mode_defers_sliding_commit_and_width_one_round_uses_verify_mode(monkeypatch):
    from hyperflare_recipes.recipes.gemma4 import attention as attention_module
    from hyperflare_recipes.recipes.gemma4 import decoder as decoder_module
    from hyperflare_recipes.recipes.gemma4 import speculative as speculative_module

    # 1. PreparedAttention in verify mode appends to deferred_sliding and defers commit_circular_kv.
    attention = PreparedAttention.__new__(PreparedAttention)
    attention.heads, attention.kv_heads, attention.dim, attention.q_cap = 2, 1, 4, 4
    attention.shared_kv, attention.is_sliding = False, True
    attention.mode, attention.window = "verify", 4
    attention.frozen_kv = attention.is_sliding_donor = False
    attention.eps = 1e-6
    attention.q_norm = attention.k_norm = torch.ones(4)
    attention.q_proj = lambda source: source.clone()
    attention.k_proj = lambda source: source[:, :4].clone()
    attention.v_proj = None
    attention.o_proj = lambda source: source
    attention.reduce = lambda source: source
    attention.history_key = torch.zeros((2, 4, 1, 4), dtype=torch.float8_e4m3fn)
    attention.history_value = torch.zeros((2, 4, 1, 4), dtype=torch.float8_e4m3fn)
    attention.attention = lambda query, key, value, m: query
    inline_commits = []
    monkeypatch.setattr(attention_module, "commit_circular_kv", lambda *a: inline_commits.append(a))

    metadata = SimpleNamespace(
        page_table=torch.tensor([[0]]),
        query_start_loc=torch.tensor([0, 1]),
        lengths=torch.tensor([1], dtype=torch.int32),
        starts=torch.tensor([5], dtype=torch.int64),
    )
    bindings = SimpleNamespace(slots=torch.tensor([5]), lengths=torch.tensor([6]))
    source = torch.arange(8).reshape(1, 8).to(torch.bfloat16)
    deferred = []
    attention(
        source,
        torch.ones(1, 4),
        torch.zeros(1, 4),
        metadata=metadata,
        cache_metadata=bindings,
        deferred_sliding=deferred,
    )
    assert inline_commits == []
    assert len(deferred) == 1
    assert deferred[0][0] is attention.history_key and deferred[0][1] is attention.history_value

    decoder_commits = []
    monkeypatch.setattr(decoder_module, "commit_circular_kv", lambda *a: decoder_commits.append(a))
    emitted_zero = torch.tensor([0], dtype=torch.int32)
    PreparedDecoder.commit_sliding(deferred, metadata, emitted_zero)
    assert len(decoder_commits) == 1
    assert decoder_commits[0][4] is metadata and decoder_commits[0][5] is emitted_zero

    # 2. Width-1 PreparedRound constructs PreparedDecoder with mode="verify".
    decoder_modes = []
    monkeypatch.setattr(
        speculative_module,
        "PreparedBatch",
        lambda *a, **kw: SimpleNamespace(validation_input=torch.zeros(1), validation_sum=torch.zeros(1)),
    )
    monkeypatch.setattr(speculative_module, "PreparedAllReduce", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(speculative_module.Scratch, "allocate", staticmethod(lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(
        speculative_module,
        "PreparedDecoder",
        lambda *a, **kw: decoder_modes.append(kw["mode"]) or SimpleNamespace(),
    )
    owner = SimpleNamespace(
        collectives={"runtime": None, "coordinator": None},
        session=SimpleNamespace(register_example=lambda *a: None),
        inputs=SimpleNamespace(page_tables=torch.zeros((1, 1), dtype=torch.int32)),
        requests=SimpleNamespace(vocab_size=8),
        pool=SimpleNamespace(backing=torch.zeros(1)),
        completion=None,
        frame=None,
        sequence=None,
        rng=None,
        offset=None,
        generation=None,
        weights=SimpleNamespace(config=SimpleNamespace(hidden=4), shard=None),
        workspace=None,
        examples={},
    )
    speculative_module.PreparedRound(owner, batch=1, width=1, name="round1")
    assert decoder_modes == ["verify"]

    # 3. Width-1 PreparedRound.__call__ passes committed.emitted_count (including 0) to commit_sliding.
    round_op = speculative_module.PreparedRound.__new__(speculative_module.PreparedRound)
    round_op.batch, round_op.width, round_op.hidden = 1, 1, 4
    round_op.inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0], dtype=torch.int32),
        query_lengths=torch.tensor([1], dtype=torch.int32),
        request_state_rows=torch.tensor([[1]], dtype=torch.int64),
        page_tables=torch.zeros((1, 1), dtype=torch.int32),
        live_rows=torch.tensor([1], dtype=torch.int32),
    )
    round_op.requests = SimpleNamespace(
        capacity=1,
        vocab_size=8,
        consumed_tokens=torch.tensor([5], dtype=torch.int64),
        pending_token=torch.tensor([7], dtype=torch.int64),
        generation=torch.tensor([1], dtype=torch.int64),
        seed=torch.tensor([0], dtype=torch.int64),
    )
    round_op.draft_generation = torch.tensor([1], dtype=torch.int64)
    round_op.draft_offset = torch.tensor([0], dtype=torch.int64)
    round_op.validator = SimpleNamespace(
        validate=lambda: (None, True),
        begin=lambda *a, **kw: SimpleNamespace(lengths=torch.tensor([1], dtype=torch.int32)),
    )
    round_op.validation = lambda x: x
    sentinel_deferred = [(attention.history_key, attention.history_value, torch.zeros((1, 1, 4)), torch.zeros((1, 1, 4)))]
    commit_calls = []

    class _FakeDecoder:
        def __call__(self, m):
            return torch.zeros((1, 4)), torch.zeros((1, 8)), sentinel_deferred, None

        def commit_sliding(self, ds, m, c):
            commit_calls.append((ds, m, c.clone()))

    round_op.decoder = _FakeDecoder()
    round_op.pool = SimpleNamespace(last_hidden=torch.zeros((2, 4)))
    saved_hidden = []
    monkeypatch.setattr(speculative_module, "save_hidden", lambda *a: saved_hidden.append(a[3].clone()))
    round_op.operations = (
        SimpleNamespace(layout={}, run=lambda s, *a, **kw: s.update({"probabilities": torch.zeros((1, 1, 8)), "valid": torch.zeros((1, 1), dtype=torch.bool)})),
        (),
        SimpleNamespace(layout={}, run=lambda *a, **kw: None),
        lambda *a, **kw: SimpleNamespace(emitted_count=torch.tensor([0], dtype=torch.int32)),
    )
    round_op()
    assert len(commit_calls) == 1
    assert commit_calls[0][0] is sentinel_deferred
    assert commit_calls[0][2].tolist() == [0]
    assert saved_hidden[0].tolist() == [False]


def test_commit_circular_kv_validates_counts_and_bounds_grid_by_max_query_tokens(monkeypatch):
    from hyperflare_recipes.components import window_attention

    captured = []

    class _StubKernel:
        def __getitem__(self, grid):
            return lambda *args: captured.append((grid, args))

    monkeypatch.setattr(window_attention.torch.library, "wrap_triton", lambda kernel: _StubKernel())
    hk = torch.zeros((9, 16, 1, 4), dtype=torch.bfloat16)
    hv = torch.zeros_like(hk)
    k = torch.zeros((8, 1, 4), dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    valid_meta = SimpleNamespace(
        starts=torch.zeros(8, dtype=torch.int64),
        state_rows=torch.arange(1, 9, dtype=torch.int64),
        query_start_loc=torch.arange(9, dtype=torch.int32),
        lengths=torch.ones(8, dtype=torch.int32),
        max_query_tokens=1,
    )
    window_attention.commit_circular_kv(k, v, hk, hv, valid_meta, torch.ones(8, dtype=torch.int32))
    assert len(captured) == 1 and captured[0][0] == (8, 1, 1)

    with pytest.raises(ValueError, match="row lengths must match"):
        window_attention.commit_circular_kv(k, v, hk, hv, valid_meta, torch.ones((8, 1), dtype=torch.int32))
    with pytest.raises(ValueError, match="row lengths must match"):
        window_attention.commit_circular_kv(k, v, hk, hv, valid_meta, torch.ones(4, dtype=torch.int32))
    bad_state_rows = SimpleNamespace(**{**valid_meta.__dict__, "state_rows": torch.ones(4, dtype=torch.int64)})
    with pytest.raises(ValueError, match="row lengths must match"):
        window_attention.commit_circular_kv(k, v, hk, hv, bad_state_rows, torch.ones(8, dtype=torch.int32))
    bad_qsl = SimpleNamespace(**{**valid_meta.__dict__, "query_start_loc": torch.arange(8, dtype=torch.int32)})
    with pytest.raises(ValueError, match="row lengths must match"):
        window_attention.commit_circular_kv(k, v, hk, hv, bad_qsl, torch.ones(8, dtype=torch.int32))


def test_prepared_sliding_attention_rejects_extend_mode(monkeypatch):
    from hyperflare_recipes.recipes.gemma4 import attention as attention_module

    monkeypatch.setattr(attention_module, "prepare_projection", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(attention_module, "PreparedAllReduce", lambda *a, **kw: SimpleNamespace())
    config = SimpleNamespace(
        rms_norm_eps=1e-6,
        hidden=8,
        sliding_window=4,
        sliding_donor_layer=0,
        is_sliding=lambda layer: True,
        is_kv_shared=lambda layer: False,
        local_heads=lambda shard: 2,
        local_kv_heads=lambda layer, shard: 1,
        layer_head_dim=lambda layer: 4,
    )
    weights = {
        "q_norm": torch.ones(4),
        "k_norm": torch.ones(4),
        "q_proj": SimpleNamespace(),
        "k_proj": SimpleNamespace(),
        "o_proj": SimpleNamespace(),
    }
    pool = SimpleNamespace(
        kv_dtype=torch.float8_e4m3fn,
        attention=lambda layer, cfg, shard=None: (torch.zeros(2, 4, 1, 4), torch.zeros(2, 4, 1, 4)),
    )
    metadata = SimpleNamespace(lengths=torch.ones(1, dtype=torch.int32))
    with pytest.raises(ValueError, match="does not support mode='extend'"):
        PreparedAttention(
            0,
            weights,
            config,
            torch.zeros(2, 8, dtype=torch.bfloat16),
            metadata,
            pool,
            mode="extend",
            session=None,
            runtime=None,
            coordinator=None,
            workspace=None,
            name="layer0",
            examples={},
            cache_metadata=SimpleNamespace(),
            unit_scale=torch.ones(1),
            k_descale=torch.ones(1),
        )


def test_prepared_global_bf16_attention_constructor_wires_wide_decode_and_split_prefill(monkeypatch):
    import math
    from hyperflare_recipes.recipes.gemma4 import attention as attention_module

    monkeypatch.setattr(attention_module, "prepare_projection", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(attention_module, "PreparedAllReduce", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(attention_module, "declaration_tensor", lambda ex, role, shape, dtype, dev: torch.zeros(shape, dtype=dtype, device=dev))
    monkeypatch.setattr(attention_module, "PreparedPagedKVWriter", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None, kw=kw))

    wide_calls, paged_calls = [], []

    class _FakeOp:
        def __init__(self, sink, *args, **kwargs):
            sink.append(kwargs)

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(attention_module, "PreparedWidePagedDecode", lambda *a, **kw: _FakeOp(wide_calls, *a, **kw))
    monkeypatch.setattr(attention_module, "PreparedPagedAttention", lambda *a, **kw: _FakeOp(paged_calls, *a, **kw))

    config = SimpleNamespace(
        rms_norm_eps=1e-6,
        hidden=8,
        sliding_window=4,
        sliding_donor_layer=0,
        is_sliding=lambda layer: False,
        is_kv_shared=lambda layer: False,
        local_heads=lambda shard: 2,
        local_kv_heads=lambda layer, shard: 1,
        layer_head_dim=lambda layer: 8,
    )
    weights = {
        "q_norm": torch.ones(8),
        "k_norm": torch.ones(8),
        "q_proj": SimpleNamespace(),
        "k_proj": SimpleNamespace(),
        "v_proj": SimpleNamespace(),
        "o_proj": SimpleNamespace(),
    }
    pool = SimpleNamespace(
        kv_dtype=torch.bfloat16,
        has_packed_kv=lambda layer, config: False,
        memory_capacity=torch.tensor([0, 4]),
        attention=lambda layer, cfg, shard=None: (
            torch.zeros(4, 16, 1, 8, dtype=torch.bfloat16),
            torch.zeros(4, 16, 1, 4, dtype=torch.bfloat16),
            torch.zeros(4, 16, 1, 4, dtype=torch.bfloat16),
        ),
    )
    metadata = SimpleNamespace(page_table=torch.zeros((1, 4), dtype=torch.int32), lengths=torch.ones(1, dtype=torch.int32), query_start_loc=torch.arange(2, dtype=torch.int32))
    cache_metadata = SimpleNamespace(slots=torch.zeros(2, dtype=torch.int64), lengths=torch.ones(1, dtype=torch.int32))

    dec = PreparedAttention(
        5, weights, config, torch.zeros(2, 8, dtype=torch.bfloat16), metadata, pool, mode="decode",
        session=None, runtime=None, coordinator=None, workspace=None, name="layer5", examples={},
        cache_metadata=cache_metadata, unit_scale=torch.ones(1), k_descale=torch.ones(1),
    )
    assert len(wide_calls) == 1
    assert wide_calls[0]["k_descale"] is None
    assert wide_calls[0]["v_descale"] is None
    assert wide_calls[0]["softmax_scale"] == 1.0
    assert dec.prefill_query_scale == pytest.approx(math.sqrt(8))

    pre = PreparedAttention(
        5, weights, config, torch.zeros(2, 8, dtype=torch.bfloat16), metadata, pool, mode="prefill",
        session=None, runtime=None, coordinator=None, workspace=None, name="layer5", examples={},
        cache_metadata=cache_metadata, unit_scale=torch.ones(1), k_descale=torch.ones(1),
    )
    assert len(paged_calls) == 2
    assert all(call["k_descale"] is None and call["v_descale"] is None for call in paged_calls)
    assert pre.prefill_query_scale == pytest.approx(math.sqrt(8))


def test_prefill_decoder_injects_vision_features_and_rebases_staged_spans():
    from hyperflare_recipes.components.paged_batch import BatchInputs
    from hyperflare_recipes.recipes.gemma4.decoder import staged_image_sliding_spans
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.vision_state import PrefillVisionInputs, VisionState

    tokens, hidden_dim, img_tok = 6, 4, 99
    inputs = BatchInputs.allocate(tokens, 1, torch.device("cpu"), capacity=2)
    prefill = PrefillVisionInputs.allocate(tokens, torch.device("cpu"))
    requests = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=128, capacity=2)
    vision_state = VisionState(
        inputs, prefill, requests, image_token=img_tok, features=4, hidden=hidden_dim, image_slots=1
    )
    prefill.vision_feature_slot.fill_(0)
    vision_state.arena[0, 0] = torch.tensor([11.0, 12.0, 13.0, 14.0], dtype=torch.bfloat16)
    vision_state.arena[0, 1] = torch.tensor([21.0, 22.0, 23.0, 24.0], dtype=torch.bfloat16)
    vision_state.arena[0, 2] = torch.tensor([31.0, 32.0, 33.0, 34.0], dtype=torch.bfloat16)

    captured = []

    class _RecordingLayer:
        is_sliding = True

        def __call__(
            self,
            hidden_states,
            cos,
            sin,
            ple_layer=None,
            *,
            metadata,
            cache_metadata,
            sliding_donor,
            deferred_sliding,
            staged_positions,
            image_span_end,
            row_request,
        ):
            captured.append((hidden_states, staged_positions, image_span_end, row_request, ple_layer))
            return hidden_states

    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.sliding_inv_freq = decoder.full_inv_freq = torch.ones(1)
    decoder.embedding = lambda *, token_ids, num_rows: torch.ones((token_ids.numel(), hidden_dim), dtype=torch.bfloat16)
    decoder.embed_scale = torch.tensor(1, dtype=torch.bfloat16)
    decoder.ple_embedding = None
    decoder.vision = vision_state
    decoder.config = SimpleNamespace(sliding_window=4, text={"use_bidirectional_attention": "vision"})
    decoder.mode = "prefill"
    decoder.sample = False
    decoder.scoring = None
    decoder.layers = [_RecordingLayer()]
    decoder.weights = SimpleNamespace(norm=torch.ones(hidden_dim))
    decoder.eps = 1e-6

    # Case 1: pre-wrap (start=0, window=4 -> row_first=0).
    token_ids_1 = torch.tensor([[10, img_tok, img_tok, 11, 0, 0]], dtype=torch.int64)
    prefill.vision_token_indices.copy_(torch.tensor([-1, 0, 1, -1, -1, -1], dtype=torch.int32))
    m1 = Metadata.pack(
        torch.tensor([0]),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([1]),
        torch.zeros((1, 1), dtype=torch.int32),
        token_ids_1,
        torch.tensor([1], dtype=torch.int32),
        token_capacity=tokens,
        sample_count=1,
    )
    decoder(m1)
    hidden_1, pos_1, span_1, req_1, _ = captured[-1]
    assert torch.equal(hidden_1[0], torch.ones(hidden_dim, dtype=torch.bfloat16))
    assert torch.equal(hidden_1[1], vision_state.arena[0, 0])
    assert torch.equal(hidden_1[2], vision_state.arena[0, 1])
    assert torch.equal(hidden_1[3], torch.ones(hidden_dim, dtype=torch.bfloat16))
    assert torch.equal(pos_1, torch.tensor([0, 1, 2, 3, -1, -1], dtype=torch.int64))
    assert torch.equal(span_1, torch.tensor([-1, 3, 3, -1, -1, -1], dtype=torch.int32))
    assert torch.equal(req_1, torch.tensor([0, 0, 0, 0, -1, -1], dtype=torch.int32))

    # Case 2: post-wrap (start=10 > sliding_window=4 -> row_first=6 rebased spans).
    token_ids_2 = torch.tensor([[10, img_tok, img_tok, img_tok, 11, 0]], dtype=torch.int64)
    prefill.vision_token_indices.copy_(torch.tensor([-1, 0, 1, 2, -1, -1], dtype=torch.int32))
    m2 = Metadata.pack(
        torch.tensor([10]),
        torch.tensor([5], dtype=torch.int32),
        torch.tensor([1]),
        torch.zeros((1, 1), dtype=torch.int32),
        token_ids_2,
        torch.tensor([1], dtype=torch.int32),
        token_capacity=tokens,
        sample_count=1,
    )
    decoder(m2)
    hidden_2, pos_2, span_2, req_2, _ = captured[-1]
    exp_pos, exp_span, exp_req = staged_image_sliding_spans(
        m2.token_ids, m2.positions, m2.starts, m2.query_start_loc, img_tok, 4
    )
    assert torch.equal(hidden_2[1:4], vision_state.arena[0, :3])
    assert torch.equal(hidden_2[0], torch.ones(hidden_dim, dtype=torch.bfloat16))
    assert torch.equal(hidden_2[4], torch.ones(hidden_dim, dtype=torch.bfloat16))
    assert torch.equal(pos_2, torch.tensor([4, 5, 6, 7, 8, -1], dtype=torch.int64))
    assert torch.equal(span_2, torch.tensor([-1, 8, 8, 8, -1, -1], dtype=torch.int32))
    assert torch.equal(pos_2, exp_pos)
    assert torch.equal(span_2, exp_span)
    assert torch.equal(req_2, exp_req)

    # E2B and E4B keep causal attention across images and combine two different PLE inputs.
    decoder.config = SimpleNamespace(
        text={"use_bidirectional_attention": None, "pad_token_id": 7},
        ple_vocabulary=128, num_layers=1, ple_dim=hidden_dim,
    )
    decoder.ple_embedding = lambda *, token_ids, num_rows: token_ids[:, None].expand(-1, hidden_dim).bfloat16()
    decoder.ple_model_proj = torch.nn.Identity()
    decoder.ple_input_scale = decoder.ple_embed_scale = decoder.ple_combine_scale = 1.0
    decoder.weights.ple = SimpleNamespace(norm=torch.ones(hidden_dim))
    decoder(m2)
    hidden, positions, span, request, ple = captured[-1]
    assert positions is span is request is None
    assert torch.equal(hidden[:5], hidden_2[:5])
    identity = torch.tensor([10, 7, 7, 7, 11], dtype=torch.bfloat16)[:, None]
    assert torch.equal(ple[:5], rms_norm(hidden_2[:5], decoder.weights.ple.norm, decoder.eps) + identity)

    # Explicit null and out-of-range pad_token_id clamp safely to 0 before PLE lookup.
    for pad_value in (None, -1, 128):
        decoder.config = SimpleNamespace(
            text={"use_bidirectional_attention": None, "pad_token_id": pad_value},
            ple_vocabulary=128, num_layers=1, ple_dim=hidden_dim,
        )
        decoder(m2)
        _, _, _, _, ple_clamped = captured[-1]
        clamped_identity = torch.tensor([10, 0, 0, 0, 11], dtype=torch.bfloat16)[:, None]
        assert torch.equal(
            ple_clamped[:5],
            rms_norm(hidden_2[:5], decoder.weights.ple.norm, decoder.eps) + clamped_identity,
        )


def test_prepared_sliding_bf16_attention_wires_image_sliding_and_query_scales(monkeypatch):
    import math
    from hyperflare_recipes.recipes.gemma4 import attention as attention_module

    monkeypatch.setattr(attention_module, "prepare_projection", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(attention_module, "PreparedAllReduce", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(
        attention_module,
        "declaration_tensor",
        lambda ex, role, shape, dtype, dev: torch.zeros(shape, dtype=dtype, device=dev),
    )
    monkeypatch.setattr(
        attention_module,
        "PreparedWindowStaging",
        lambda *a, **kw: SimpleNamespace(
            functional=lambda **k: (
                lambda key, value, *, metadata: (
                    torch.zeros_like(a[4]),
                    torch.zeros_like(a[5]),
                )
            )
        ),
    )
    monkeypatch.setattr(attention_module, "commit_circular_kv", lambda *a, **kw: None)

    paged_inits, img_inits, paged_queries, img_queries = [], [], [], []

    class _FakePaged:
        def __init__(self, *args, **kwargs):
            paged_inits.append((args, kwargs))

        def functional(self, **kwargs):
            return self

        def __call__(self, query, **kwargs):
            paged_queries.append(query.clone())
            return query

    class _FakeImageSliding:
        def __init__(self, *args, **kwargs):
            img_inits.append((args, kwargs))

        def functional(self, **kwargs):
            return self

        def __call__(self, query, attended, **kwargs):
            img_queries.append(query.clone())
            return attended

    monkeypatch.setattr(attention_module, "PreparedPagedAttention", _FakePaged)
    monkeypatch.setattr(attention_module, "PreparedImageSlidingAttention", _FakeImageSliding)

    head_dim = 8
    config = SimpleNamespace(
        rms_norm_eps=1e-6,
        hidden=8,
        sliding_window=4,
        sliding_donor_layer=0,
        is_sliding=lambda layer: True,
        is_kv_shared=lambda layer: False,
        local_heads=lambda shard: 2,
        local_kv_heads=lambda layer, shard: 1,
        layer_head_dim=lambda layer: head_dim,
    )
    weights = {
        "q_norm": torch.ones(head_dim),
        "k_norm": torch.ones(head_dim),
        "q_proj": SimpleNamespace(),
        "k_proj": SimpleNamespace(),
        "v_proj": SimpleNamespace(),
        "o_proj": SimpleNamespace(),
    }
    pool = SimpleNamespace(
        kv_dtype=torch.bfloat16,
        memory_capacity=torch.tensor([0, 4]),
        attention=lambda layer, cfg, shard=None: (
            torch.zeros(2, 4, 1, head_dim, dtype=torch.bfloat16),
            torch.zeros(2, 4, 1, head_dim, dtype=torch.bfloat16),
        ),
    )
    tokens = 2
    metadata = SimpleNamespace(
        page_table=torch.zeros((1, 4), dtype=torch.int32),
        starts=torch.zeros(1, dtype=torch.int32),
        lengths=torch.full((1,), tokens, dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        positions=torch.arange(tokens, dtype=torch.int64),
    )
    pre = PreparedAttention(
        0,
        weights,
        config,
        torch.zeros(tokens, 8, dtype=torch.bfloat16),
        metadata,
        pool,
        mode="prefill",
        session=None,
        runtime=None,
        coordinator=None,
        workspace=None,
        name="layer0",
        examples={},
        cache_metadata=SimpleNamespace(slots=torch.zeros(tokens, dtype=torch.int64), lengths=torch.ones(1, dtype=torch.int32)),
        unit_scale=torch.ones(1),
        k_descale=torch.ones(1),
        image_token=258880,
    )
    assert len(paged_inits) == 1 and len(img_inits) == 1
    assert paged_inits[0][0][1].dtype == torch.bfloat16
    assert paged_inits[0][1]["k_descale"] is None and paged_inits[0][1]["v_descale"] is None
    assert img_inits[0][0][1].dtype == torch.bfloat16
    assert img_inits[0][1]["k_descale"] is None and img_inits[0][1]["v_descale"] is None
    assert img_inits[0][1]["softmax_scale"] == 1.0

    pre.q_proj = lambda source: torch.ones((tokens, 2 * head_dim), dtype=torch.bfloat16)
    pre.k_proj = lambda source: torch.ones((tokens, head_dim), dtype=torch.bfloat16)
    pre.v_proj = None
    pre.o_proj = lambda source: source
    pre.reduce = lambda source: source
    pre(
        torch.ones((tokens, 8), dtype=torch.bfloat16),
        torch.ones((tokens, head_dim)),
        torch.zeros((tokens, head_dim)),
        metadata=metadata,
        cache_metadata=SimpleNamespace(),
        staged_positions=metadata.positions,
        image_span_end=torch.full((tokens,), -1, dtype=torch.int32),
        row_request=torch.zeros((tokens,), dtype=torch.int32),
    )
    assert len(paged_queries) == 1 and len(img_queries) == 1
    torch.testing.assert_close(paged_queries[0].float(), img_queries[0].float() * math.sqrt(head_dim), rtol=1e-2, atol=1e-2)
