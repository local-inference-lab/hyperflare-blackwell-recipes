# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Decoder suffix metadata preserves live positions, cache pages, and replay bounds."""

import pytest
import torch
from types import SimpleNamespace

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix


@pytest.mark.parametrize("capacity", [256, 512, 4096])
@pytest.mark.parametrize("start", [0, 127, 4095])
def test_decoder_suffix_alternates_full_partial_and_inactive_chunks(capacity, start):
    source = Metadata.allocate(capacity, 1, 40, "cpu")
    packing = PreparedDecoderSuffix(source).functional()
    values = torch.arange(capacity * 12).reshape(capacity, 3, 4)
    output = torch.empty((128, 3, 4), dtype=values.dtype)
    pages = torch.arange(40).flip(0).view(1, -1)
    source.page_table.copy_(pages)
    source.starts.fill_(start)
    source.query_start_loc[0].zero_()
    source.token_ids.copy_(torch.arange(capacity) + 1000)
    for count in (capacity, 129, 128, 1, 127, 0, capacity - 1):
        source.lengths.fill_(count)
        source.query_start_loc[1] = count
        source.state_rows.fill_(7 if count else 0)
        source.live_counts.copy_(torch.tensor([count, 1 if count else 0]))
        source.sample_indices.fill_(max(0, count - 1))
        source.positions.fill_(-1)
        source.positions[:count] = torch.arange(start, start + count)
        output.fill_(-999)
        packed = packing.begin(source)
        output.copy_(packed.gather(values))
        target = packed.metadata
        retained = list(range(max(0, count - 128), count))
        kept = len(retained)
        assert target.positions.tolist() == [start + index for index in retained] + [-1] * (128 - kept)
        assert target.token_ids.tolist() == [1000 + index for index in retained] + [0] * (128 - kept)
        assert target.starts.item() == start + max(0, count - 128)
        assert target.lengths.item() == kept
        assert target.query_start_loc.tolist() == [0, kept]
        assert target.sample_indices.item() == max(0, kept - 1)
        assert target.state_rows.item() == (7 if count else 0)
        assert target.live_counts.tolist() == [kept, 1 if count else 0]
        assert target.requests.eq(0).all()
        assert torch.equal(target.page_table, pages)
        assert torch.equal(target.token_page_table, pages.expand(128, -1))
        expected = torch.zeros_like(output)
        if retained:
            expected[:kept] = values[retained]
        assert torch.equal(output, expected)
        assert packed.replay_start.item() == (start + retained[0] if count > 128 else 0)


@pytest.mark.parametrize(
    "rows,tokens,max_q,match",
    [
        (1, 128, 128, "prefill chunk larger than its window"),
        (2, 256, 128, "max_query_tokens larger than its window"),
    ],
)
def test_decoder_suffix_rejects_unsupported_packing_geometry(rows, tokens, max_q, match):
    with pytest.raises(ValueError, match=match):
        PreparedDecoderSuffix(Metadata.allocate(tokens, rows, 2, "cpu", max_query_tokens=max_q))


@pytest.mark.parametrize(
    "batch,max_q,packed_cap,lengths,starts",
    [
        (2, 1024, 2048, [1024, 17], [0, 300]),
        (4, 512, 2048, [512, 0, 129, 128], [0, 99, 50, 4096]),
        (8, 256, 2048, [256, 1, 0, 128, 129, 255, 64, 199], [0, 10, 0, 17, 127, 500, 1024, 2048]),
    ],
)
def test_decoder_suffix_multi_request_matches_solo_per_request(batch, max_q, packed_cap, lengths, starts):
    from hyperflare_recipes.components.window_indices import PreparedWindowIndices

    blocks = 32
    source = Metadata.allocate(packed_cap, batch, blocks, "cpu", max_query_tokens=max_q, steering=True)
    packing = PreparedDecoderSuffix(source, window=128)
    expected_cap = min(packed_cap, batch * 128)
    assert packing.capacity == expected_cap
    assert packing.metadata.positions.numel() == expected_cap
    assert packing.metadata.max_query_tokens == 128
    packing = packing.functional()

    pages = torch.arange(batch * blocks, dtype=torch.int32).view(batch, blocks)
    source.page_table.copy_(pages)
    source.starts.copy_(torch.tensor(starts, dtype=torch.int64))
    source.lengths.copy_(torch.tensor(lengths, dtype=torch.int32))
    ends = source.lengths.cumsum(0, dtype=torch.int32)
    source.query_start_loc[0] = 0
    source.query_start_loc[1:].copy_(ends)
    source.state_rows.copy_(torch.arange(batch, dtype=torch.int64) + 3)
    total_src = int(ends[-1].item())
    source.live_counts.copy_(torch.tensor([total_src, sum(1 for x in lengths if x > 0)], dtype=torch.int32))
    source.sample_indices.copy_((ends - 1).clamp(0, packed_cap - 1).to(torch.int64))
    source.token_ids.zero_()
    source.positions.fill_(-1)
    source.steering_scale.zero_()
    values = torch.arange(packed_cap * 6, dtype=torch.int64).reshape(packed_cap, 2, 3)

    cur = 0
    for r, (ql, st) in enumerate(zip(lengths, starts)):
        if ql > 0:
            source.token_ids[cur : cur + ql] = torch.arange(ql) + 10000 * (r + 1)
            source.positions[cur : cur + ql] = torch.arange(st, st + ql)
            source.steering_scale[cur : cur + ql, 0] = 0.1 * (r + 1)
        cur += ql

    packed = packing.begin(source)
    gathered = packed.gather(values)
    target = packed.metadata

    expected_kept = [min(ql, 128) for ql in lengths]
    expected_skipped = [ql - k for ql, k in zip(lengths, expected_kept)]
    expected_total = sum(expected_kept)
    assert target.lengths.tolist() == expected_kept
    assert target.starts.tolist() == [st + sk for st, sk in zip(starts, expected_skipped)]
    assert target.live_counts.tolist() == [expected_total, sum(1 for x in lengths if x > 0)]
    assert packed.replay_start.tolist() == [
        (st + sk if sk > 0 else 0) for st, sk in zip(starts, expected_skipped)
    ]

    # Compare every active request slice against solo PreparedDecoderSuffix + PreparedWindowIndices.
    solo_meta = Metadata.allocate(max_q, 1, blocks, "cpu", max_query_tokens=max_q, steering=True)
    solo_pack = PreparedDecoderSuffix(solo_meta, window=128).functional()
    packed_win = PreparedWindowIndices(
        Metadata.allocate(expected_cap, batch, blocks, "cpu", max_query_tokens=128),
        mode="prefill", tokens=expected_cap, page_size=256, width=128,
    ).functional()(target, replay_start=packed.replay_start)
    solo_win_op = PreparedWindowIndices(
        Metadata.allocate(128, 1, blocks, "cpu", max_query_tokens=128),
        mode="prefill", tokens=128, page_size=256, width=128,
    ).functional()

    src_cur = 0
    out_cur = 0
    for r, (ql, st) in enumerate(zip(lengths, starts)):
        k = expected_kept[r]
        assert int(target.query_start_loc[r].item()) == out_cur
        assert int(target.query_start_loc[r + 1].item()) == out_cur + k
        if k > 0:
            assert int(target.sample_indices[r].item()) == out_cur + k - 1
            solo_meta.page_table.copy_(pages[r : r + 1])
            solo_meta.starts.fill_(st)
            solo_meta.lengths.fill_(ql)
            solo_meta.query_start_loc.copy_(torch.tensor([0, ql], dtype=torch.int32))
            solo_meta.state_rows.fill_(r + 3)
            solo_meta.live_counts.copy_(torch.tensor([ql, 1], dtype=torch.int32))
            solo_meta.sample_indices.fill_(ql - 1)
            solo_meta.token_ids.zero_()
            solo_meta.token_ids[:ql] = source.token_ids[src_cur : src_cur + ql]
            solo_meta.positions.fill_(-1)
            solo_meta.positions[:ql] = source.positions[src_cur : src_cur + ql]
            solo_meta.steering_scale.zero_()
            solo_meta.steering_scale[:ql] = source.steering_scale[src_cur : src_cur + ql]
            solo_vals = torch.zeros((max_q, 2, 3), dtype=values.dtype)
            solo_vals[:ql] = values[src_cur : src_cur + ql]

            solo_res = solo_pack.begin(solo_meta)
            solo_gathered = solo_res.gather(solo_vals)
            sl = slice(out_cur, out_cur + k)
            assert torch.equal(target.positions[sl], solo_res.metadata.positions[:k])
            assert torch.equal(target.token_ids[sl], solo_res.metadata.token_ids[:k])
            assert torch.equal(target.token_page_table[sl], pages[r : r + 1].expand(k, -1))
            assert torch.equal(target.steering_scale[sl], solo_res.metadata.steering_scale[:k])
            assert torch.equal(gathered[sl], solo_gathered[:k])
            assert packed.replay_start[r].item() == solo_res.replay_start.item()

            solo_win = solo_win_op(solo_res.metadata, replay_start=solo_res.replay_start)
            assert torch.equal(packed_win.window_lengths[sl], solo_win.window_lengths[:k])
            expected_slots = solo_win.window_slots[:k] + r * 256
            expected_indices = torch.where(
                solo_win.window_indices[:k] >= 0, solo_win.window_indices[:k] + r * 256, -1
            )
            assert torch.equal(packed_win.window_slots[sl], expected_slots)
            assert torch.equal(packed_win.window_indices[sl], expected_indices)
        src_cur += ql
        out_cur += k

    # Trailing padded rows must be cleanly inactive/zeroed.
    assert torch.all(target.positions[expected_total:] == -1)
    assert torch.all(target.token_ids[expected_total:] == 0)
    assert torch.all(gathered[expected_total:] == 0)
    assert torch.all(target.steering_scale[expected_total:] == 0)


def test_decoder_feedback_at_replay_boundary_is_rejected_before_component_construction(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import decoder

    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder.Scratch, "allocate", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "PreparedEmbedding",
                        lambda *args, **kwargs: pytest.fail("unsupported feedback reached component construction"))
    weights = SimpleNamespace(config=SimpleNamespace(decoder_start=20,
        sources=(SimpleNamespace(layer=20),), draft=SimpleNamespace(target_layers=(20,))),
        draft=object(), layers=tuple(SimpleNamespace(engram=None) for _ in range(40)),
        shard=SimpleNamespace(world_size=4), embedding=None)
    scratch = SimpleNamespace(embedding=torch.zeros(1), hidden=torch.zeros((1, 5120)),
        local_logits=torch.zeros((1, 1)), logits=torch.zeros((1, 1)))
    with pytest.raises(ValueError, match="draft target layers after"):
        decoder.PreparedDecoder(weights, None, scratch, Metadata.allocate(256, 1, 2, "cpu"), None,
            mode="prefill", runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="boundary", workspace=None)


def test_encoder_only_decoder_skips_decoder_layers_and_head(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import decoder

    built_layers = []
    boundary_calls = []
    committed = []

    class FakeTableRequests:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, metadata):
            return "raw-history"

        def commit(self, lengths, raw_history, metadata):
            committed.append((lengths.tolist(), raw_history))

    class FakeEmbedding:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, *, token_ids, num_rows):
            return torch.zeros((token_ids.numel(), 5120), dtype=torch.bfloat16)

    class FakeIndices:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, metadata):
            return "indices"

    class FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.has_image_mask = False
            self.pipelined_ffn = False
            self.pipelined_attn = None
            self.boundary = None
            self.engram = None
            built_layers.append((index, kwargs["carry"], kwargs["defer_post"]))

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            return incoming, pre_mix, f"rec{self.index}", selection

    class FakeBoundary:
        def __init__(self, index, layer, source, target, packing, pool, rotary, **kwargs):
            self.index = index
            self.packing = packing
            self.carry = kwargs["carry"]

        def __call__(self, incoming, pre_mix, metadata, indices, indexer=None):
            boundary_calls.append((self.index, self.packing, self.carry, indexer))
            return None, None, None

    monkeypatch.setattr(decoder, "PreparedTableRequests", FakeTableRequests)
    monkeypatch.setattr(decoder, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(decoder, "Rotary", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "AttentionIndices", FakeIndices)
    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", FakeBoundary)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder.PreparedDecoder, "_prepare_head",
                        lambda *args, **kwargs: pytest.fail("encoder-only decoder must not build LM head"))

    layers = tuple(SimpleNamespace(engram=None, attention={}) for _ in range(40))
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20,
            sources=(SimpleNamespace(layer=2), SimpleNamespace(layer=20)),
            text={"compress_ratios": [0, 0, *([2] * 18), *([1] * 20)]},
            draft=SimpleNamespace(target_layers=(35,)),
        ),
        draft=object(),
        layers=layers,
        shard=SimpleNamespace(world_size=4),
        embedding=torch.zeros((16, 5120)),
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((256, 5120)),
        attention=SimpleNamespace(output=torch.zeros((256, 5120))),
        hidden=torch.zeros((1, 5120)),
        local_logits=torch.zeros((1, 1), dtype=torch.float32),
        logits=torch.zeros((1, 1), dtype=torch.float32),
    )
    metadata = Metadata.allocate(256, 1, 2, "cpu")
    metadata.lengths.fill_(256)

    dec = decoder.PreparedDecoder(
        weights, None, scratch, metadata, None,
        mode="prefill", runtime=None, vocabulary_runtime=None, coordinator=None,
        session=None, name="prefill256", workspace=None, encoder_only=True,
    )
    assert dec.encoder_only is True
    assert len(dec.layers) == 20
    assert [idx for idx, _, _ in built_layers] == list(range(20))
    assert dec.packing is None
    assert dec.suffix_window_metadata is None
    assert dec.auxiliary is None
    assert dec.head is None
    assert dec.encoder_boundary is not None
    assert dec.encoder_boundary.index == 20
    assert dec.encoder_boundary.packing is None
    assert dec.encoder_boundary.carry is True

    hidden, logits, auxiliary, state = dec(metadata)
    assert (hidden, logits, auxiliary) == (None, None, None)
    assert boundary_calls == [(20, None, True, None)]
    assert committed == [([256], "raw-history")]
    assert len(state[1]) == 20

    with pytest.raises(ValueError, match="encoder-only prefill requires"):
        decoder.PreparedDecoder(
            weights, None, scratch, metadata, None,
            mode="decode", runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="bad", workspace=None, encoder_only=True,
        )


def test_prepared_generation_record_only_skips_sampling_and_context(monkeypatch):
    from hyperflare_recipes.components import paged_generation as pg

    events = []

    class FakeAllReduce:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, value):
            events.append("validate_reduce")
            return value

    class FakeSampling:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            events.append("sampling_prepare")

        def attach_broadcast(self, broadcast):
            pytest.fail("record-only generation must not prepare sampling broadcast")

        def functional(self, **kwargs):
            events.append("sampling_functional")

        def run(self, logits):
            pytest.fail("record-only generation must not run sampling")

        def record_completion(self):
            events.append("record_completion")

    monkeypatch.setattr(pg, "PreparedAllReduce", FakeAllReduce)
    monkeypatch.setattr(pg, "PreparedSampling", FakeSampling)
    monkeypatch.setattr(pg, "prepare_sampling_broadcast",
                        lambda *args, **kwargs: pytest.fail("record-only generation must not prepare sampling broadcast"))
    monkeypatch.setattr(pg, "save_hidden",
                        lambda *args, **kwargs: pytest.fail("record-only generation must not save hidden"))

    meta = Metadata.allocate(256, 1, 2, "cpu")
    class FakeDecoder:
        def __init__(self):
            self.scratch = SimpleNamespace(logits=torch.zeros((1, 16), dtype=torch.float32))
            self.weights = SimpleNamespace(draft=object())
            self.auxiliary = None
            self.pool = None

        def release_outputs(self):
            events.append("release_outputs")

        def __call__(self, m):
            events.append("decoder")
            return None, None, None, ()

    class FakeBatch:
        rows = 1
        validation_input = torch.zeros(1)
        validation_sum = torch.zeros(1)
        requests = object()
        metadata = meta
        inputs = SimpleNamespace(
            row_slot_ids=torch.zeros(1, dtype=torch.int32),
            row_generations=torch.zeros(1, dtype=torch.int64),
            live_rows=torch.ones(1, dtype=torch.int32),
            sample_enabled=torch.zeros(1, dtype=torch.int32),
        )

        def functional(self):
            events.append("batch_functional")

        def validate(self):
            events.append("batch_validate")
            return torch.zeros(1), True

        def begin(self, reduced, *, present):
            events.append("batch_begin")
            return meta

        def finish(self, m):
            events.append("batch_finish")

    gen = pg.PreparedGeneration(
        FakeDecoder(), FakeBatch(), None, None, None,
        runtime=None, coordinator=None, session=None, name="prefill256.generation",
        workspace=None,
        context_factory=lambda *args, **kwargs: pytest.fail("record-only generation must not build draft context"),
        sample=False,
    )
    assert gen.sample is False
    assert gen.compilation_variant == "record"
    assert gen.context is None
    gen()
    assert events == [
        "sampling_prepare", "sampling_functional", "release_outputs", "batch_functional",
        "batch_validate", "validate_reduce", "batch_begin", "decoder", "batch_finish", "record_completion",
    ]


def test_decoder_suffix_clamps_sample_indices_per_request_and_validates_cardinality():
    """Remapped sample_indices stay within each request's window and enforce one sample per request."""
    with pytest.raises(ValueError, match="one sample index per request"):
        PreparedDecoderSuffix(
            Metadata.allocate(512, 2, 4, "cpu", samples=4, max_query_tokens=256), window=128
        )

    source = Metadata.allocate(512, 2, 4, "cpu", max_query_tokens=256)
    packing = PreparedDecoderSuffix(source, window=128).functional()
    source.starts.copy_(torch.tensor([0, 100], dtype=torch.int64))
    source.lengths.copy_(torch.tensor([200, 150], dtype=torch.int32))
    source.query_start_loc.copy_(torch.tensor([0, 200, 350], dtype=torch.int32))
    source.state_rows.copy_(torch.tensor([1, 2], dtype=torch.int64))
    source.live_counts.copy_(torch.tensor([350, 2], dtype=torch.int32))
    source.positions.fill_(-1)
    source.positions[:200] = torch.arange(0, 200)
    source.positions[200:350] = torch.arange(100, 250)
    source.token_ids[:350] = torch.arange(350)

    # Case 1: Valid in-window sample_indices remap cleanly within each request's trailing window
    # (Req 0: src_begins=72..199 -> out 0..127; Req 1: src_begins=222..349 -> out 128..255).
    source.sample_indices.copy_(torch.tensor([72, 349], dtype=torch.int64))
    packed = packing.begin(source)
    assert packed.metadata.sample_indices.tolist() == [0, 255]

    source.sample_indices.copy_(torch.tensor([199, 222], dtype=torch.int64))
    packed = packing.begin(source)
    assert packed.metadata.sample_indices.tolist() == [127, 128]

    # Case 2: Mismatched sample_indices count is rejected without host-syncing device values.
    bad_meta = Metadata.allocate(512, 2, 4, "cpu", samples=3, max_query_tokens=256)
    with pytest.raises(ValueError, match="one sample index per request"):
        packing.begin(bad_meta)

    # Case 3: an empty request (`kept == 0`) with a non-zero/previous-request
    # dummy sample_index must remap to canonical 0 rather than clamping into the next request's out_begins.
    source3 = Metadata.allocate(512, 3, 4, "cpu", max_query_tokens=256)
    packing3 = PreparedDecoderSuffix(source3, window=128).functional()
    source3.starts.copy_(torch.tensor([0, 0, 100], dtype=torch.int64))
    source3.lengths.copy_(torch.tensor([200, 0, 150], dtype=torch.int32))
    source3.query_start_loc.copy_(torch.tensor([0, 200, 200, 350], dtype=torch.int32))
    source3.state_rows.copy_(torch.tensor([1, 2, 3], dtype=torch.int64))
    source3.live_counts.copy_(torch.tensor([350, 2], dtype=torch.int32))
    source3.positions.fill_(-1)
    source3.positions[:200] = torch.arange(0, 200)
    source3.positions[200:350] = torch.arange(100, 250)
    source3.token_ids[:350] = torch.arange(350)
    # Req 1 is empty (out_begins=128 == Req 2's first slot!), carrying a bogus index 199.
    source3.sample_indices.copy_(torch.tensor([199, 199, 349], dtype=torch.int64))
    packed3 = packing3.begin(source3)
    assert packed3.metadata.sample_indices.tolist() == [127, 0, 255]
