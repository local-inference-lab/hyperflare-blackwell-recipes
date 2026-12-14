# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120 CUDA wiring tests for DeepSeek V4.1 MXFP4 indexer dispatch."""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import mxfp4_indexer
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.fixtures import mxfp4_indexer as mxfp4_fixture
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention

_RUN_CUDA_TESTS = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"


def test_supports_mxfp4_request_ids_requires_public_dsa_bind(monkeypatch):
    # Live check must match public dsa.bind signature exactly (False on fi-main, True on fi-167).
    expected_live = "request_ids" in inspect.signature(mxfp4_indexer.dsa.bind).parameters
    assert mxfp4_indexer.supports_mxfp4_request_ids() is expected_live
    assert mxfp4_indexer.supports_wide_mxfp4_indexer() is expected_live

    def public_bind_without_req(plan, *, scratch, page_table):
        return None

    def public_bind_with_req(plan, *, scratch, page_table, request_ids=None):
        return None

    class _PrivateStateWithReq:
        @staticmethod
        def bind(*, scratch, page_table, request_ids=None):
            return None

    # Even if private MXFP4PreparedState.bind accepts request_ids, public dsa.bind gates activation.
    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", public_bind_without_req)
    monkeypatch.setattr(mxfp4_indexer.dsa, "MXFP4PreparedState", _PrivateStateWithReq, raising=False)
    assert mxfp4_indexer.supports_mxfp4_request_ids() is False
    assert mxfp4_indexer.supports_wide_mxfp4_indexer() is False

    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", public_bind_with_req)
    assert mxfp4_indexer.supports_mxfp4_request_ids() is True
    assert mxfp4_indexer.supports_wide_mxfp4_indexer() is True


def test_mxfp4_select_binds_request_ids_for_multiquery_and_expands_fallback(monkeypatch):
    rows, num_requests, blocks = 8, 2, 16
    query = torch.zeros((rows, 32, 64), dtype=torch.uint8)
    scales = torch.full((rows, 32, 4), 127, dtype=torch.uint8)
    weights = torch.ones((rows, 32), dtype=torch.float32)
    cache = torch.zeros((blocks, 64 * 68), dtype=torch.uint8)
    pages = torch.arange(num_requests * blocks, dtype=torch.int32).view(num_requests, blocks)
    lengths = torch.full((rows,), 640, dtype=torch.int32)
    active = torch.tensor([640], dtype=torch.int32)
    output = torch.empty((rows, 512), dtype=torch.int32)
    scratch = torch.empty(16, dtype=torch.uint8)
    request_ids = torch.tensor([1, 1, 0, 1, 0, 0, 1, 0], dtype=torch.int32)

    fake_plan = object()
    monkeypatch.setattr(mxfp4_indexer, "plan_from_handle", lambda handle: fake_plan)

    # Case 1: multiquery state + dsa.bind accepts request_ids.
    calls: list[tuple[str, dict]] = []
    mq_state = SimpleNamespace(multiquery_dense=object(), multiquery_hierarchical=None)
    monkeypatch.setattr(mxfp4_indexer, "require_prepared", lambda plan, name, dev: mq_state)

    def bind_with_req(
        plan, *, scratch, q_mxfp4, q_scales, query_weights, index_k_cache, page_table,
        cache_lengths, active_width, output_indices, candidate_indices=None,
        candidate_lengths=None, candidate_output=None, candidate_output_lengths=None,
        request_ids=None,
    ):
        calls.append(("dsa.bind", dict(page_table=page_table, request_ids=request_ids)))
        return "binding-dsa"

    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", bind_with_req)
    monkeypatch.setattr(mxfp4_indexer.dsa, "run", lambda binding: calls.append(("dsa.run", dict(binding=binding))))

    mxfp4_indexer._select(
        query, scales, weights, cache, pages, lengths, active, output, scratch,
        None, None, None, None, request_ids, 1,
    )
    assert [c[0] for c in calls] == ["dsa.bind", "dsa.run"]
    assert calls[0][1]["page_table"] is pages
    assert calls[0][1]["request_ids"] is request_ids

    # Case 2: public dsa.bind lacks request_ids -> raises ValueError, never calls private state.bind/state.run.
    calls.clear()

    def bind_without_req(
        plan, *, scratch, q_mxfp4, q_scales, query_weights, index_k_cache, page_table,
        cache_lengths, active_width, output_indices, candidate_indices=None,
        candidate_lengths=None, candidate_output=None, candidate_output_lengths=None,
    ):
        calls.append(("dsa.bind", dict(page_table=page_table)))
        return "binding-dsa"

    def state_bind(**kwargs):
        calls.append(("state.bind", kwargs))
        return "binding-state"

    mq_state_direct = SimpleNamespace(
        multiquery_dense=None,
        multiquery_hierarchical=object(),
        bind=state_bind,
        run=lambda b: calls.append(("state.run", dict(binding=b))),
    )
    monkeypatch.setattr(mxfp4_indexer, "require_prepared", lambda plan, name, dev: mq_state_direct)
    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", bind_without_req)

    with pytest.raises(ValueError, match="public b12x dsa.bind request_ids support"):
        mxfp4_indexer._select(
            query, scales, weights, cache, pages, lengths, active, output, scratch,
            None, None, None, None, request_ids, 1,
        )
    assert calls == []

    # Case 3: non-multiquery state must reject request_ids inside _select instead of allocating dynamically.
    calls.clear()
    plain_state = SimpleNamespace(multiquery_dense=None, multiquery_hierarchical=None)
    monkeypatch.setattr(mxfp4_indexer, "require_prepared", lambda plan, name, dev: plain_state)
    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", bind_with_req)

    with pytest.raises(RuntimeError, match="multiquery MXFP4 indexer state"):
        mxfp4_indexer._select(
            query, scales, weights, cache, pages, lengths, active, output, scratch,
            None, None, None, None, request_ids, 1,
        )
    assert calls == []

    # Case 4: non-multiquery state with request_ids=None binds caller-owned per-token pages directly.
    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", bind_without_req)
    token_pages = pages[request_ids.long()].contiguous()
    mxfp4_indexer._select(
        query, scales, weights, cache, token_pages, lengths, active, output, scratch,
        None, None, None, None, None, 1,
    )
    assert [c[0] for c in calls] == ["dsa.bind", "dsa.run"]
    assert calls[0][1]["page_table"] is token_pages


def test_mxfp4_indexer_validates_request_ids_and_fixture_bind_arguments(monkeypatch):
    rows, num_requests, blocks = 8, 2, 16
    query = torch.zeros((rows, 32, 128), dtype=torch.bfloat16)
    weights = torch.ones((rows, 32), dtype=torch.float32)
    cache = torch.zeros((blocks, 64 * 68), dtype=torch.uint8)
    pages = torch.zeros((num_requests, blocks), dtype=torch.int32)
    lengths = torch.full((rows,), 640, dtype=torch.int32)
    active = torch.tensor([640], dtype=torch.int32)
    output = torch.empty((rows, 512), dtype=torch.int32)

    monkeypatch.setattr(mxfp4_indexer, "supports_mxfp4_request_ids", lambda: False)
    with pytest.raises(ValueError, match="request_ids support"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            query, weights, cache, pages, lengths, active, output,
            page_size=64, session=object(), name="idx", workspace=object(),
            request_ids=torch.zeros(rows, dtype=torch.int32),
        )

    monkeypatch.setattr(mxfp4_indexer, "supports_mxfp4_request_ids", lambda: True)
    with pytest.raises(ValueError, match="non-empty 2D page_table"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            query, weights, cache, torch.zeros((0, blocks), dtype=torch.int32), lengths, active, output,
            page_size=64, session=object(), name="idx", workspace=object(),
            request_ids=torch.zeros(rows, dtype=torch.int32),
        )
    for bad_req_ids in (
        torch.zeros(rows, dtype=torch.int64),
        torch.zeros((rows, 1), dtype=torch.int32),
        torch.zeros(rows - 1, dtype=torch.int32),
        torch.arange(rows * 2, dtype=torch.int32)[::2],
    ):
        with pytest.raises(ValueError, match="contiguous int32"):
            mxfp4_indexer.PreparedMXFP4Indexer(
                query, weights, cache, pages, lengths, active, output,
                page_size=64, session=object(), name="idx", workspace=object(),
                request_ids=bad_req_ids,
            )

    # Functional PreparedMXFP4Indexer enforces matching request_ids contract and non-multiquery token_pages routing.
    indexer = object.__new__(mxfp4_indexer.PreparedMXFP4Indexer)
    indexer.arguments = None
    indexer.has_request_ids = True
    indexer.uses_multiquery = True
    with pytest.raises(ValueError, match="prepared contract"):
        indexer(query, weights, pages, lengths, active, request_ids=None)
    indexer.has_request_ids = False
    indexer.uses_multiquery = False
    with pytest.raises(ValueError, match="prepared contract"):
        indexer(query, weights, pages, lengths, active, request_ids=torch.zeros(rows, dtype=torch.int32))
    # Finalized non-multiquery plan rejects request_ids with multi-row pages unless caller provides token_pages.
    indexer.has_request_ids = True
    indexer.uses_multiquery = False
    with pytest.raises(ValueError, match="caller-owned per-token pages"):
        indexer(query, weights, pages, lengths, active, request_ids=torch.zeros(rows, dtype=torch.int32))

    # Verify fixtures/mxfp4_indexer.Inputs assigns distinct physical pages across requests (uncapped & capped).
    written_slots: list[torch.Tensor] = []
    fake_state = SimpleNamespace(
        caps=SimpleNamespace(max_page_table_width=blocks, page_size=64),
        quantize_query=lambda q, q_mxfp4, q_scales: None,
        write_index_keys=lambda k, index_k_cache, slot_mapping: written_slots.append(slot_mapping.clone()),
    )
    req_count = 4
    original = dict(
        q_mxfp4=torch.empty((rows, 32, 64), dtype=torch.uint8),
        q_scales=torch.empty((rows, 32, 4), dtype=torch.uint8),
        query_weights=torch.empty((rows, 32), dtype=torch.float32),
        index_k_cache=cache,
        page_table=torch.empty((req_count, blocks), dtype=torch.int32),
        cache_lengths=torch.empty((rows,), dtype=torch.int32),
        active_width=torch.empty((1,), dtype=torch.int32),
        output_indices=torch.empty((rows, 512), dtype=torch.int32),
        candidate_indices=None,
        candidate_lengths=None,
        candidate_output=None,
        candidate_output_lengths=None,
        request_ids=torch.full((rows,), -999, dtype=torch.int32),
    )
    inputs = mxfp4_fixture.Inputs(fake_state, original)
    assert inputs.arguments["request_ids"].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    pt = inputs.arguments["page_table"]
    assert inputs.arguments["index_k_cache"].shape[0] == req_count * blocks
    assert torch.cat(written_slots).numel() == req_count * blocks * 64
    expected_pt = torch.arange(req_count * blocks, dtype=torch.int32).view(req_count, blocks)
    torch.testing.assert_close(pt, expected_pt, rtol=0, atol=0)
    assert inputs.expanded_page_table is not None
    assert inputs.expanded_page_table.shape == (rows, blocks)
    torch.testing.assert_close(inputs.expanded_page_table, pt[inputs.arguments["request_ids"].long()], rtol=0, atol=0)

    mq_args = inputs.bind_arguments(SimpleNamespace(multiquery_dense=object(), multiquery_hierarchical=None))
    assert "request_ids" in mq_args
    assert mq_args["page_table"].shape == (req_count, blocks)

    plain_args = inputs.bind_arguments(SimpleNamespace(multiquery_dense=None, multiquery_hierarchical=None))
    assert "request_ids" not in plain_args
    assert plain_args["page_table"] is inputs.expanded_page_table
    assert plain_args["page_table"].shape == (rows, blocks)

    # Capped cache budget still guarantees zero cross-request page collisions at every column.
    monkeypatch.setattr(mxfp4_fixture, "_MAX_BENCHMARK_CACHE_BYTES", blocks * 64 * 68)
    capped_inputs = mxfp4_fixture.Inputs(fake_state, original)
    cpt = capped_inputs.arguments["page_table"]
    pool_pages = capped_inputs.arguments["index_k_cache"].shape[0]
    assert pool_pages == blocks
    assert int(cpt.min()) >= 0 and int(cpt.max()) < pool_pages
    for col in range(blocks):
        assert len(set(cpt[:, col].tolist())) == req_count
    for r in range(req_count):
        assert len(set(cpt[r].tolist())) == blocks

    # Without request_ids, single-request / intra-request page sharing is preserved.
    shared_orig = {k: v for k, v in original.items() if k != "request_ids"}
    shared_orig["page_table"] = torch.empty((rows, blocks), dtype=torch.int32)
    shared_inputs = mxfp4_fixture.Inputs(fake_state, shared_orig)
    assert shared_inputs.arguments["index_k_cache"].shape[0] == blocks
    torch.testing.assert_close(
        shared_inputs.arguments["page_table"],
        torch.arange(blocks, dtype=torch.int32)[None].expand(rows, -1),
        rtol=0, atol=0,
    )


def test_layer_indexer_query_rows_dense_2048_hierarchical_512_and_attention_wiring(monkeypatch):
    assert ds_attention.HIERARCHICAL_INDEXER_QUERY_ROWS == 512
    assert ds_attention.PreparedAttention.use_request_page_table is False

    monkeypatch.setattr(ds_attention, "supports_wide_mxfp4_indexer", lambda: True)
    for dense_layer in (2, 8, 14):
        assert ds_attention.indexer_query_rows_for_layer(dense_layer, 20) == 2048
    for hier_layer in (20, 26, 32, 38):
        assert ds_attention.indexer_query_rows_for_layer(hier_layer, 20) == 512

    monkeypatch.setattr(ds_attention, "supports_wide_mxfp4_indexer", lambda: False)
    for dense_layer in (2, 8, 14):
        assert ds_attention.indexer_query_rows_for_layer(dense_layer, 20) == 512
    for hier_layer in (20, 26, 32, 38):
        assert ds_attention.indexer_query_rows_for_layer(hier_layer, 20) == 512

    # Verify PreparedAttention creates 2048-row selectors on Layer 2 when wide is supported
    # and ALWAYS caps hierarchical Layers 20 & 26 at 512 rows (zero 4x scratch bloat on Layer 20).
    selector_decls: list[tuple[int, tuple[int, ...], tuple[int, ...] | None, tuple[int, ...] | None]] = []

    class _FakeProj:
        encoded_layout = None
        encoded = None
        quantizer_plan = None
        plan = SimpleNamespace(handle=1)

        def __init__(self, x, w, out, **kw):
            self.output = out

        def functional(self, **kw):
            return self

    class _FakeNorm:
        plan = SimpleNamespace(handle=2)

        def __init__(self, *a, **kw):
            pass

        def functional(self, **kw):
            return self

    class _FakeWriter:
        plan = SimpleNamespace(handle=3)

        def __init__(self, *a, **kw):
            pass

        def functional(self, **kw):
            return self

    class _FakeSelector:
        plan = SimpleNamespace(handle=4)

        def __init__(self, iq, iw, cache, pages, lengths, active, out, **kw):
            c_in = kw.get("candidates")
            c_out = kw.get("candidates_out")
            selector_decls.append((
                iq.shape[0],
                tuple(pages.shape),
                None if c_in is None else tuple(c_in.shape),
                None if c_out is None else tuple(c_out.shape),
            ))
            self.uses_multiquery = False

        def functional(self, **kw):
            return self

    class _FakeMLA:
        plan = SimpleNamespace(handle=5)

        def __init__(self, *a, **kw):
            pass

        def functional(self, **kw):
            return self

    class _FakeWo:
        plan = SimpleNamespace(handle=6)

        def __init__(self, *a, **kw):
            pass

        def functional(self, **kw):
            return self

    monkeypatch.setattr(ds_attention.sm103_projection, "is_sm103", lambda dev: False)
    monkeypatch.setattr(ds_attention.mla_norm_mxfp8, "is_supported", lambda dev: False)
    monkeypatch.setattr(ds_attention, "QuantizedProjection", _FakeProj)
    monkeypatch.setattr(ds_attention, "UnquantizedProjection", _FakeProj)
    monkeypatch.setattr(ds_attention, "PreparedRMSNorm", _FakeNorm)
    monkeypatch.setattr(ds_attention, "PreparedCompressedCacheWriter", _FakeWriter)
    monkeypatch.setattr(ds_attention, "PreparedMXFP4Indexer", _FakeSelector)
    monkeypatch.setattr(ds_attention, "PreparedCompressedMLA", _FakeMLA)
    monkeypatch.setattr(ds_attention, "PreparedGroupedOutputProjection", _FakeWo)
    monkeypatch.setattr(ds_attention, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(ds_attention, "register_finalizer", lambda *a, **kw: None)

    tokens = 4096
    cfg = SimpleNamespace(
        text={
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
            "rms_norm_eps": 1e-20,
            "candidate_source_layer_id": 20,
        },
        source=lambda layer: SimpleNamespace(layer=2 if layer < 20 else 20),
    )
    pool = SimpleNamespace(
        config=cfg,
        window=lambda layer, draft=False: torch.zeros((2, 128 * 528), dtype=torch.uint8),
        pages={
            "layer2.index_page": torch.zeros((4, 64 * 68), dtype=torch.uint8),
            "layer2.latent_page": torch.zeros((4, 64 * 528), dtype=torch.uint8),
            "layer20.index_page": torch.zeros((4, 128 * 68), dtype=torch.uint8),
            "layer20.latent_page": torch.zeros((4, 128 * 528), dtype=torch.uint8),
        },
    )
    rotary = SimpleNamespace(frequencies={False: torch.zeros((4096, 64)), True: torch.zeros((4096, 64))})
    meta = Metadata.allocate(tokens, 1, 16, "cpu", max_query_tokens=tokens)
    scr = ds_attention.AttentionScratch.allocate(tokens, 4, "cpu", candidate_tokens=tokens)
    wm = ds_attention.AttentionIndices(meta, mode="prefill", tokens=tokens, page_size=128 + tokens, width=128, ratios=(1, 2))
    src = torch.zeros((tokens, 5120), dtype=torch.bfloat16)
    weights = {
        "qkv_a": torch.zeros((1792, 5120), dtype=torch.bfloat16),
        "q_b": torch.zeros((16 * 512, 1280), dtype=torch.bfloat16),
        "output": SimpleNamespace(groups=2),
        "sink": torch.zeros(16, dtype=torch.float32),
        "q_norm": torch.ones(1280, dtype=torch.bfloat16),
        "kv_norm": torch.ones(512, dtype=torch.bfloat16),
        "index_q": torch.zeros((32 * 128, 1280), dtype=torch.bfloat16),
        "index_weights": torch.zeros((32, 5120), dtype=torch.bfloat16),
    }

    monkeypatch.setattr(ds_attention, "supports_wide_mxfp4_indexer", lambda: True)
    for layer, expected_rows, has_cin, has_cout in (
        (2, [2048, 2048], False, False),
        (20, [512] * 8, False, True),
        (26, [512] * 8, True, False),
    ):
        selector_decls.clear()
        attn = ds_attention.PreparedAttention(
            layer, weights, src, scr, meta, pool, rotary, mode="prefill", world=4,
            session=None, name=f"l{layer}", workspace=None, window_metadata=wm, examples={},
        )
        assert attn.indexer_query_rows == expected_rows[0]
        assert [d[0] for d in selector_decls] == expected_rows
        assert all((d[2] is not None) == has_cin for d in selector_decls)
        assert all((d[3] is not None) == has_cout for d in selector_decls)

    monkeypatch.setattr(ds_attention, "supports_wide_mxfp4_indexer", lambda: False)
    for layer in (2, 20, 26):
        selector_decls.clear()
        attn = ds_attention.PreparedAttention(
            layer, weights, src, scr, meta, pool, rotary, mode="prefill", world=4,
            session=None, name=f"l{layer}_narrow", workspace=None, window_metadata=wm, examples={},
        )
        assert attn.indexer_query_rows == 512
        assert [d[0] for d in selector_decls] == [512] * 8


def test_attention_request_page_table_gating_and_sentinel_clamping(monkeypatch):
    assert ds_attention.INDEXER_QUERY_ROWS == ds_attention.indexer_query_rows()
    monkeypatch.setattr(ds_attention, "supports_wide_mxfp4_indexer", lambda: False)
    assert ds_attention.indexer_query_rows() == 512
    monkeypatch.setattr(ds_attention, "supports_wide_mxfp4_indexer", lambda: True)
    assert ds_attention.indexer_query_rows() == 2048
    monkeypatch.setattr(ds_attention, "supports_mxfp4_request_ids", lambda: True)

    base = dict(
        mode="verify",
        row_shard_attention=False,
        layer=2,
        candidate_source=20,
        idx_tokens=16,
        num_requests=2,
        width_cap=1024,
    )
    assert ds_attention._should_use_request_page_table(**base) is True
    assert ds_attention._should_use_request_page_table(**{**base, "mode": "decode", "num_requests": 2}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "mode": "draft", "layer": 20}) is True
    assert ds_attention._should_use_request_page_table(**{**base, "layer": 2, "idx_tokens": 2048}) is True
    assert ds_attention._should_use_request_page_table(**{**base, "layer": 20, "idx_tokens": 512}) is True
    assert ds_attention._should_use_request_page_table(**{**base, "layer": 20, "idx_tokens": 513}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "layer": 20, "idx_tokens": 2048}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "page_table_stride0": 0}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "mode": "prefill"}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "row_shard_attention": True}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "layer": 26}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "idx_tokens": 8, "num_requests": 1}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "idx_tokens": 15}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "num_requests": 1}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "num_requests": 16}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "width_cap": 512}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "layer": 20, "width_cap": 32769 * 8}) is False

    monkeypatch.setattr(ds_attention, "supports_mxfp4_request_ids", lambda: False)
    assert ds_attention._should_use_request_page_table(**base) is False

    # Drive PreparedAttention._run with negative and out-of-range request_ids sentinels.
    tokens, num_requests, blocks = 4, 2, 16
    selector_calls: list[dict] = []
    events: list[str] = []

    class _Selector:
        cache = torch.zeros(1)
        uses_multiquery = True

        def __call__(self, iq, iw, pages, lengths, active, **kwargs):
            events.append("selector")
            selector_calls.append(dict(pages=pages, request_ids=kwargs.get("request_ids")))
            return torch.zeros((tokens, 512), dtype=torch.int32)

    selector = _Selector()
    attn = object.__new__(ds_attention.PreparedAttention)
    attn.owns_window_metadata = False
    attn.mode = "verify"
    attn.dfly_indexed = False
    attn.use_compressed_rope = True
    attn.window_page_size = 128
    attn.window = torch.zeros((2, 128 * 528), dtype=torch.uint8)
    qkv_fn = lambda src, encoded_bases=None: torch.zeros((tokens, 1792), dtype=torch.bfloat16)  # noqa: E731
    qkv_fn.encoded_layout = None
    attn.projections = {"qkv_a": qkv_fn}
    attn.fused_qkv_norm_rope = False
    attn.norm_quant = None
    attn.norm_quant_fused_kv_rope = False
    attn.query_norm = lambda x: x
    attn.window_norm = lambda x: x
    attn.angles = SimpleNamespace(apply=lambda wv, ang: None)
    attn.concurrent_query = None
    attn._project_q_b_with_rope = lambda *args, **kwargs: torch.zeros((tokens, 4, 4))
    attn._project_index_q_with_rope = lambda *args: torch.zeros((tokens, 32, 128))
    attn.index_weight = lambda source: torch.ones((tokens, 32))
    attn.window_writer = lambda wv, slots, history_rows=None, cache=None: events.append("window_writer")
    attn.ratio = 2
    attn.layer = 2
    attn.candidate_source = 20
    attn.global_kv = lambda src, sel0, m, geom, angles=None: events.append("global_kv") or "records"
    attn.selectors = [selector]
    attn.query_shape = (tokens, 4, 4)
    attn.token_offsets = torch.arange(tokens, dtype=torch.int32)
    attn.attention = lambda q, wi, wl, **kw: events.append("attention") or q
    attn.output_projection = lambda att, **kw: events.append("output_projection") or att

    page_table = torch.arange(num_requests * blocks, dtype=torch.int32).view(num_requests, blocks)
    token_page_table = torch.arange(tokens * blocks, dtype=torch.int32).view(tokens, blocks)
    metadata = SimpleNamespace(
        starts=torch.zeros(num_requests, dtype=torch.int64),
        state_rows=torch.arange(num_requests, dtype=torch.int64),
        page_table=page_table,
        token_page_table=token_page_table,
        requests=torch.tensor([0, 1, -1, 99], dtype=torch.int64),
    )
    geometry = SimpleNamespace(
        lengths=torch.full((tokens,), 640, dtype=torch.int32),
        active_width=torch.tensor([640], dtype=torch.int32),
        index_lengths=torch.full((tokens,), 512, dtype=torch.int32),
    )
    indices = SimpleNamespace(
        position=torch.arange(tokens, dtype=torch.int64),
        angles={(True, 0): torch.zeros((tokens, 64)), (True, 2): torch.zeros((tokens, 64))},
        window_slots=torch.arange(tokens, dtype=torch.int64),
        window_indices=torch.zeros((tokens, 4), dtype=torch.int32),
        window_lengths=torch.ones(tokens, dtype=torch.int32),
        compressed=lambda ratio: geometry,
    )

    # object.__new__(PreparedAttention) without setting use_request_page_table defaults cleanly to False (#81 compat).
    attn._run(torch.zeros((tokens, 16), dtype=torch.bfloat16), metadata, (None, None, None), indices=indices)
    torch.testing.assert_close(selector_calls[0]["pages"], token_page_table, rtol=0, atol=0)
    assert selector_calls[0]["request_ids"] is None

    # Enabling use_request_page_table with multiquery selector binds page_table and clamped request_ids.
    selector_calls.clear()
    events.clear()
    attn.use_request_page_table = True
    attn._run(torch.zeros((tokens, 16), dtype=torch.bfloat16), metadata, (None, None, None), indices=indices)
    assert events == [
        "window_writer",
        "global_kv",
        "selector",
        "attention",
        "output_projection",
    ]
    assert len(selector_calls) == 1
    assert selector_calls[0]["pages"] is page_table
    req_ids = selector_calls[0]["request_ids"]
    assert req_ids.dtype == torch.int32 and req_ids.is_contiguous()
    assert req_ids.tolist() == [0, 1, 0, 1]

    # When tuning selects a non-multiquery plan, PreparedAttention binds token_page_table with request_ids=None.
    selector_calls.clear()
    events.clear()
    selector.uses_multiquery = False
    attn._run(torch.zeros((tokens, 16), dtype=torch.bfloat16), metadata, (None, None, None), indices=indices)
    assert selector_calls[0]["pages"].data_ptr() == token_page_table.data_ptr()
    torch.testing.assert_close(selector_calls[0]["pages"], token_page_table, rtol=0, atol=0)
    assert selector_calls[0]["request_ids"] is None

    # Disabling use_request_page_table falls back to token_page_table and request_ids=None.
    selector_calls.clear()
    events.clear()
    selector.uses_multiquery = True
    attn.use_request_page_table = False
    attn._run(torch.zeros((tokens, 16), dtype=torch.bfloat16), metadata, (None, None, None), indices=indices)
    torch.testing.assert_close(selector_calls[0]["pages"], token_page_table, rtol=0, atol=0)
    assert selector_calls[0]["request_ids"] is None


def _quantized_mxfp4_values(value: torch.Tensor) -> torch.Tensor:
    groups = value.float().reshape(*value.shape[:-1], 4, 32)
    maximum = groups.abs().amax(-1).clamp_min(6 * 2.0**-126)
    bits = (maximum / 6).contiguous().view(torch.int32)
    scale_bytes = ((bits >> 23) + ((bits & 0x7FFFFF) != 0)).to(torch.uint8)
    scale = (scale_bytes.int() << 23).view(torch.float32)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=value.device)
    even_first = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=value.device)
    nearest = ((groups / scale[..., None]).abs()[..., None] - levels[even_first]).abs().argmin(-1)
    magnitude = levels[even_first[nearest]] * scale[..., None]
    return torch.where(torch.signbit(groups), -magnitude, magnitude).bfloat16().reshape_as(value)


def _mxfp4_reference_scores(query: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    q, k = _quantized_mxfp4_values(query), _quantized_mxfp4_values(keys)
    reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        dot = torch.einsum("rhd,kd->rhk", q, k)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduction
    products = (dot.relu() * weights[..., None]).float()
    total = torch.zeros_like(products[:, 0])
    for head in range(products.shape[1]):
        total.add_(products[:, head])
    return total.bfloat16().float()


def _assert_topk_exact(indices: torch.Tensor, scores: torch.Tensor) -> None:
    valid = indices >= 0
    assert ((indices[:, 1:] > indices[:, :-1]) | ~valid[:, 1:]).all()
    assert torch.equal(valid.sum(1), (~torch.isneginf(scores)).sum(1).clamp(max=indices.shape[1]))
    chosen = indices.clamp_min(0).long()
    actual = scores.gather(1, chosen).masked_fill(~valid, -torch.inf)
    k = min(indices.shape[1], scores.shape[1])
    expected = scores.topk(k, dim=1).values
    if k < indices.shape[1]:
        pad = torch.full((scores.shape[0], indices.shape[1] - k), -torch.inf, dtype=expected.dtype, device=expected.device)
        expected = torch.cat((expected, pad), dim=1)
    torch.testing.assert_close(actual.sort(dim=1).values, expected.sort(dim=1).values, rtol=0, atol=0)


def _assert_above_cutoff_identical(a: torch.Tensor, b: torch.Tensor, scores: torch.Tensor) -> None:
    """Every index strictly above the top-k cutoff score must match identically."""
    k = min(a.shape[1], scores.shape[1])
    cutoff = scores.topk(k, dim=1).values[:, -1:] if a.shape[1] <= scores.shape[1] else torch.full(
        (scores.shape[0], 1), -torch.inf, dtype=scores.dtype, device=scores.device
    )
    sc_a = scores.gather(1, a.clamp_min(0).long()).masked_fill(a < 0, -torch.inf)
    sc_b = scores.gather(1, b.clamp_min(0).long()).masked_fill(b < 0, -torch.inf)
    above_a = torch.where(sc_a > cutoff, a, -1).sort(dim=1).values
    above_b = torch.where(sc_b > cutoff, b, -1).sort(dim=1).values
    torch.testing.assert_close(above_a, above_b, rtol=0, atol=0)


@pytest.mark.skipif(
    not _RUN_CUDA_TESTS or not torch.cuda.is_available(),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@torch.no_grad()
def test_mxfp4_select_zero_alloc_error_and_fallback_cuda():
    from b12x.preparation import autotune_effort as b12x_autotune_effort
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    rows, num_requests, page_size, blocks = 16, 4, 64, 8  # width=512 -> guaranteed non-MultiQuery
    query = torch.randn((rows, 32, 128), dtype=torch.bfloat16, device=device) * 0.2
    weights = torch.randn((rows, 32), dtype=torch.bfloat16, device=device) / 32.0
    cache = torch.zeros((num_requests * blocks, page_size * 68), dtype=torch.uint8, device=device)
    compact_pt = torch.arange(num_requests * blocks, dtype=torch.int32, device=device).view(num_requests, blocks)
    req_ids = torch.tensor([0, 2, 1, 3, 3, 1, 2, 0, 1, 0, 3, 2, 2, 3, 0, 1], dtype=torch.int32, device=device)
    token_pt = compact_pt[req_ids.long()].contiguous()
    lengths = torch.full((rows,), blocks * page_size, dtype=torch.int32, device=device)
    active = torch.tensor([blocks * page_size], dtype=torch.int32, device=device)
    output = torch.empty((rows, 512), dtype=torch.int32, device=device)

    with b12x_autotune_effort("off"), RecordedPreparationSession(
        device=device, checkpoint="test-zero-alloc-fallback",
        workload_schema="zero-alloc", numerical_policy="mxfp4", autotune_effort="off",
    ) as session:
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)
        selector = mxfp4_indexer.PreparedMXFP4Indexer(
            query, weights, cache, token_pt, lengths, active, output,
            page_size=page_size, session=session, name="non_mq", workspace=arena, mode="decode",
        ).functional(session=session)
        session.tune(show_progress=False)

        assert selector.uses_multiquery is False

        packed = torch.empty((rows, 32, 64), dtype=torch.uint8, device=device)
        scales = torch.empty((rows, 32, 4), dtype=torch.uint8, device=device)
        mxfp4_indexer._quantize(query, packed, scales, selector.plan.handle)
        scratch, = (torch.empty(shape, dtype=dtype, device=device) for shape, dtype in selector.scratch_layout)

        # Warm up steady-state non-MultiQuery _select once.
        mxfp4_indexer._select(
            packed, scales, weights, cache, token_pt, lengths, active, output, scratch,
            None, None, None, None, None, selector.plan.handle,
        )
        torch.cuda.synchronize()

        # Steady-state non-MultiQuery fallback with token_page_table + request_ids=None: ZERO GPU allocations.
        before_alloc = torch.cuda.memory_allocated(device)
        before_stats = torch.cuda.memory_stats(device)
        mxfp4_indexer._select(
            packed, scales, weights, cache, token_pt, lengths, active, output, scratch,
            None, None, None, None, None, selector.plan.handle,
        )
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == before_alloc
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before_stats["allocation.all.allocated"]

        # Passing request_ids to a non-MultiQuery state rejects with ZERO GPU allocations.
        expected_err = RuntimeError if mxfp4_indexer.supports_mxfp4_request_ids() else ValueError
        before_err_alloc = torch.cuda.memory_allocated(device)
        before_err_stats = torch.cuda.memory_stats(device)
        with pytest.raises(expected_err):
            mxfp4_indexer._select(
                packed, scales, weights, cache, compact_pt, lengths, active, output, scratch,
                None, None, None, None, req_ids, selector.plan.handle,
            )
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == before_err_alloc
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before_err_stats["allocation.all.allocated"]


@pytest.mark.skipif(
    not _RUN_CUDA_TESTS or not torch.cuda.is_available(),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@torch.no_grad()
def test_mxfp4_sm120_parity_and_scratch_accounting_cuda():
    from b12x.preparation import autotune_effort as b12x_autotune_effort
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device).manual_seed(20261129)

    with b12x_autotune_effort("off"), RecordedPreparationSession(
        device=device, checkpoint="test-sm120-parity-scratch",
        workload_schema="sm120-parity", numerical_policy="mxfp4", autotune_effort="off",
    ) as session:
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)

        # Dense encoder indexer at active INDEXER_QUERY_ROWS (2048 on fi-167, 512 on fi-main) at 256K compressed.
        dense_rows, dense_pages, dense_ps = ds_attention.INDEXER_QUERY_ROWS, 2048, 64
        dense_q = (torch.randn((dense_rows, 32, 128), dtype=torch.bfloat16, device=device, generator=gen) * 0.2).contiguous()
        dense_w = (torch.randn((dense_rows, 32), dtype=torch.bfloat16, device=device, generator=gen) / 32.0).contiguous()
        dense_vis_pages = 32  # 2048 active keys for exact reference verification
        dense_cache = torch.zeros((dense_vis_pages, dense_ps * 68), dtype=torch.uint8, device=device)
        dense_pt = (torch.arange(dense_pages, dtype=torch.int32, device=device) % dense_vis_pages)[None].expand(dense_rows, -1).contiguous()
        dense_len = torch.full((dense_rows,), dense_vis_pages * dense_ps, dtype=torch.int32, device=device)
        dense_len[0] = 0
        dense_len[1] = 127
        dense_len[-3:] = 0
        dense_act = dense_len.amax().view(1)
        dense_out = torch.empty((dense_rows, 512), dtype=torch.int32, device=device)
        dense_sel = mxfp4_indexer.PreparedMXFP4Indexer(
            dense_q, dense_w, dense_cache, dense_pt, dense_len, dense_act, dense_out,
            page_size=dense_ps, session=session, name=f"dense_{dense_rows}", workspace=arena, mode="prefill",
        ).functional(session=session)

        # Hierarchical Layer 20 M=512 at 256K (2048 pages * 128 = 262144) — stays capped at 512 rows!
        h_rows, h_pages_256k, h_ps = ds_attention.HIERARCHICAL_INDEXER_QUERY_ROWS, 2048, 128
        h_q = (torch.randn((h_rows, 32, 128), dtype=torch.bfloat16, device=device, generator=gen) * 0.2).contiguous()
        h_w = (torch.randn((h_rows, 32), dtype=torch.bfloat16, device=device, generator=gen) / 32.0).contiguous()
        h_vis_pages = 16  # 2048 active keys
        h_cache = torch.zeros((h_vis_pages, h_ps * 68), dtype=torch.uint8, device=device)
        h_pt_256k = (torch.arange(h_pages_256k, dtype=torch.int32, device=device) % h_vis_pages)[None].expand(h_rows, -1).contiguous()
        h_len = torch.full((h_rows,), h_vis_pages * h_ps, dtype=torch.int32, device=device)
        h_len[0] = 0
        h_len[1] = 63
        h_act = h_len.amax().view(1)
        h_out = torch.empty((h_rows, 512), dtype=torch.int32, device=device)
        h_cand = torch.empty((h_rows, 16384), dtype=torch.int32, device=device)
        h_cnt = torch.empty((h_rows,), dtype=torch.int32, device=device)
        h256_sel = mxfp4_indexer.PreparedMXFP4Indexer(
            h_q, h_w, h_cache, h_pt_256k, h_len, h_act, h_out,
            page_size=h_ps, session=session, name="hier_512_256k", workspace=arena, mode="prefill",
            candidates_out=h_cand, counts_out=h_cnt,
        ).functional(session=session)

        # Hierarchical Layer 20 M=512 at 1M (8192 pages * 128 = 1048576).
        h_pt_1m = (torch.arange(8192, dtype=torch.int32, device=device) % h_vis_pages)[None].expand(h_rows, -1).contiguous()
        h1m_sel = mxfp4_indexer.PreparedMXFP4Indexer(
            h_q, h_w, h_cache, h_pt_1m, h_len, h_act, h_out,
            page_size=h_ps, session=session, name="hier_512_1m", workspace=arena, mode="prefill",
            candidates_out=h_cand, counts_out=h_cnt,
        ).functional(session=session)

        # B1_W8 (pt_rows == 1, rows == 8) with request_ids=None.
        b1_rows = 8
        b1_q = (torch.randn((b1_rows, 32, 128), dtype=torch.bfloat16, device=device, generator=gen) * 0.2).contiguous()
        b1_w = (torch.randn((b1_rows, 32), dtype=torch.bfloat16, device=device, generator=gen) / 32.0).contiguous()
        b1_pt = torch.arange(dense_vis_pages, dtype=torch.int32, device=device)[None, :].contiguous()
        b1_len = torch.tensor([2048, 2000, 1500, 1024, 512, 127, 1, 0], dtype=torch.int32, device=device)
        b1_act = b1_len.amax().view(1)
        b1_out = torch.empty((b1_rows, 512), dtype=torch.int32, device=device)
        b1_sel = mxfp4_indexer.PreparedMXFP4Indexer(
            b1_q, b1_w, dense_cache, b1_pt, b1_len, b1_act, b1_out,
            page_size=dense_ps, session=session, name="b1_w8", workspace=arena, mode="decode",
        ).functional(session=session)

        # Compact request_ids (B=4, rows=32) for BOTH dense and hierarchical producer (fi-167 only).
        has_req_ids = mxfp4_indexer.supports_mxfp4_request_ids()
        mq_b, mq_rows, mq_ps, mq_pages = 4, 32, 64, 32
        mq_pool_pages = mq_b * mq_pages
        mq_q = (torch.randn((mq_rows, 32, 128), dtype=torch.bfloat16, device=device, generator=gen) * 0.2).contiguous()
        mq_w = (torch.randn((mq_rows, 32), dtype=torch.bfloat16, device=device, generator=gen) / 32.0).contiguous()
        mq_cache = torch.zeros((mq_pool_pages, mq_ps * 68), dtype=torch.uint8, device=device)
        mq_perm = torch.randperm(mq_pool_pages, dtype=torch.int32, device=device)
        mq_compact_pt = mq_perm.view(mq_b, mq_pages).contiguous()
        mq_req_ids = torch.tensor(
            [0, 1, 2, 3, 3, 2, 1, 0, 0, 0, 1, 1, 2, 2, 3, 3,
             2, 0, 3, 1, 1, 3, 0, 2, 3, 3, 3, 1, 2, 0, 0, 1],
            dtype=torch.int32, device=device,
        )
        mq_token_pt = mq_compact_pt[mq_req_ids.long()].contiguous()
        mq_len = torch.full((mq_rows,), mq_pages * mq_ps, dtype=torch.int32, device=device)
        mq_len[0] = 0
        mq_len[5] = 257
        mq_len[19] = 1024
        mq_len[-1] = 0
        mq_act = mq_len.amax().view(1)
        mq_out = torch.empty((mq_rows, 512), dtype=torch.int32, device=device)
        mq_cand = torch.empty((mq_rows, 16384), dtype=torch.int32, device=device)
        mq_cnt = torch.empty((mq_rows,), dtype=torch.int32, device=device)

        mq_dense_sel = mq_dense_tok_sel = mq_hier_sel = mq_hier_tok_sel = None
        if has_req_ids:
            mq_dense_sel = mxfp4_indexer.PreparedMXFP4Indexer(
                mq_q, mq_w, mq_cache, mq_compact_pt, mq_len, mq_act, mq_out,
                page_size=mq_ps, session=session, name="mq_dense_b4_r32", workspace=arena,
                mode="decode", request_ids=mq_req_ids, token_pages=mq_token_pt,
            ).functional(session=session)
            mq_dense_tok_sel = mxfp4_indexer.PreparedMXFP4Indexer(
                mq_q, mq_w, mq_cache, mq_token_pt, mq_len, mq_act, mq_out,
                page_size=mq_ps, session=session, name="mq_dense_b4_r32_tok", workspace=arena,
                mode="decode",
            ).functional(session=session)
            mq_hier_sel = mxfp4_indexer.PreparedMXFP4Indexer(
                mq_q, mq_w, mq_cache, mq_compact_pt, mq_len, mq_act, mq_out,
                page_size=mq_ps, session=session, name="mq_hier_b4_r32", workspace=arena,
                mode="decode", request_ids=mq_req_ids, token_pages=mq_token_pt,
                candidates_out=mq_cand, counts_out=mq_cnt,
            ).functional(session=session)
            mq_hier_tok_sel = mxfp4_indexer.PreparedMXFP4Indexer(
                mq_q, mq_w, mq_cache, mq_token_pt, mq_len, mq_act, mq_out,
                page_size=mq_ps, session=session, name="mq_hier_b4_r32_tok", workspace=arena,
                mode="decode", candidates_out=mq_cand, counts_out=mq_cnt,
            ).functional(session=session)

        session.tune(show_progress=False)

        # Verify permanent scratch bytes (no 4x bloat on Layer 20!).
        dense_bytes = dense_sel.plan.memory_requirements().scratch_nbytes
        hier_512_256k_bytes = h256_sel.plan.memory_requirements().scratch_nbytes
        hier_512_1m_bytes = h1m_sel.plan.memory_requirements().scratch_nbytes
        assert dense_bytes <= 20 * 1024 * 1024, f"dense M={dense_rows} scratch too large: {dense_bytes}"
        assert hier_512_256k_bytes <= 40 * 1024 * 1024, f"hier M=512 256K scratch bloated: {hier_512_256k_bytes}"
        assert hier_512_1m_bytes <= 16 * 1024 * 1024, f"hier M=512 1M scratch bloated: {hier_512_1m_bytes}"

        # Populate caches and verify parity for dense, hier M=512 (256K & 1M), and B1_W8.
        dense_keys = (torch.randn((dense_vis_pages * dense_ps, 128), dtype=torch.bfloat16, device=device, generator=gen) * 0.2).contiguous()
        dense_sel.write_keys(dense_keys, torch.arange(dense_keys.shape[0], dtype=torch.int64, device=device))

        dense_selected = dense_sel(dense_q, dense_w, dense_pt, dense_len, dense_act)
        sample_idx = sorted({0, 1, 2, 127, dense_rows // 2 - 1, dense_rows // 2, dense_rows - 4, dense_rows - 3, dense_rows - 1})
        sample = torch.tensor(sample_idx, device=device)
        dense_ref = _mxfp4_reference_scores(dense_q[sample], dense_keys, dense_w[sample]).masked_fill(
            torch.arange(dense_keys.shape[0], device=device)[None] >= dense_len[sample, None], -torch.inf
        )
        _assert_topk_exact(dense_selected[sample], dense_ref)

        b1_selected = b1_sel(b1_q, b1_w, b1_pt, b1_len, b1_act)
        b1_ref = _mxfp4_reference_scores(b1_q, dense_keys, b1_w).masked_fill(
            torch.arange(dense_keys.shape[0], device=device)[None] >= b1_len[:, None], -torch.inf
        )
        _assert_topk_exact(b1_selected, b1_ref)

        h_keys = (torch.randn((h_vis_pages * h_ps, 128), dtype=torch.bfloat16, device=device, generator=gen) * 0.2).contiguous()
        h256_sel.write_keys(h_keys, torch.arange(h_keys.shape[0], dtype=torch.int64, device=device))
        h_sample = torch.tensor([0, 1, 2, 127, 255, 256, 510, 511], device=device)
        h_ref = _mxfp4_reference_scores(h_q[h_sample], h_keys, h_w[h_sample]).masked_fill(
            torch.arange(h_keys.shape[0], device=device)[None] >= h_len[h_sample, None], -torch.inf
        )
        for h_sel in (h256_sel, h1m_sel):
            h_sel_out, h_cand_out, h_cnt_out = h_sel(h_q, h_w, h_pt_256k if h_sel is h256_sel else h_pt_1m, h_len, h_act)
            _assert_topk_exact(h_sel_out[h_sample], h_ref)
            assert torch.equal(h_cnt_out.long(), (h_cand_out >= 0).sum(1))

        # Verify compact request_ids B=4, rows=32 on fi-167 (dense + hierarchical + compiled + zero-alloc).
        if has_req_ids:
            assert mq_dense_sel.uses_multiquery is True
            assert mq_hier_sel.uses_multiquery is True

            mq_keys = (torch.randn((mq_pool_pages * mq_ps, 128), dtype=torch.bfloat16, device=device, generator=gen) * 0.2).contiguous()
            mq_dense_sel.write_keys(mq_keys, torch.arange(mq_keys.shape[0], dtype=torch.int64, device=device))

            row_phys_pages = mq_compact_pt[mq_req_ids.long()].long()
            logical_slots = (row_phys_pages[:, :, None] * mq_ps + torch.arange(mq_ps, device=device)).reshape(mq_rows, -1)
            mq_ref = _mxfp4_reference_scores(mq_q, mq_keys, mq_w).gather(1, logical_slots).masked_fill(
                torch.arange(logical_slots.shape[1], device=device)[None] >= mq_len[:, None], -torch.inf
            )

            compiled_dense = compile_forward(
                lambda: mq_dense_sel(mq_q, mq_w, mq_compact_pt, mq_len, mq_act, request_ids=mq_req_ids)
            )
            dense_mq_out = compiled_dense()
            dense_tok_out = mq_dense_tok_sel(mq_q, mq_w, mq_token_pt, mq_len, mq_act)
            _assert_topk_exact(dense_mq_out, mq_ref)
            _assert_topk_exact(dense_tok_out, mq_ref)
            _assert_above_cutoff_identical(dense_mq_out, dense_tok_out, mq_ref)

            shifted_req_ids = ((mq_req_ids + 1) % mq_b).to(torch.int32).contiguous()
            shifted_out = mq_dense_sel(mq_q, mq_w, mq_compact_pt, mq_len, mq_act, request_ids=shifted_req_ids)
            assert not torch.equal(shifted_out, dense_mq_out)

            hier_mq_out, hier_mq_cand, hier_mq_cnt = mq_hier_sel(
                mq_q, mq_w, mq_compact_pt, mq_len, mq_act, request_ids=mq_req_ids
            )
            hier_tok_out, hier_tok_cand, hier_tok_cnt = mq_hier_tok_sel(
                mq_q, mq_w, mq_token_pt, mq_len, mq_act
            )
            _assert_topk_exact(hier_mq_out, mq_ref)
            _assert_topk_exact(hier_tok_out, mq_ref)
            _assert_above_cutoff_identical(hier_mq_out, hier_tok_out, mq_ref)
            torch.testing.assert_close(hier_mq_cnt, hier_tok_cnt, rtol=0, atol=0)
            assert torch.equal(hier_mq_cnt.long(), (hier_mq_cand >= 0).sum(1))
            block_ids = hier_mq_cand[:, ::8] // 8
            block_scores = mq_ref.reshape(mq_rows, -1, 8).amax(2)
            newest = ((mq_len.long() - 1) // 8).clamp_min(0)
            block_scores.scatter_(
                1, newest[:, None], torch.where(mq_len > 0, torch.inf, -torch.inf)[:, None]
            )
            _assert_topk_exact(block_ids, block_scores)
            _assert_above_cutoff_identical(block_ids, hier_tok_cand[:, ::8] // 8, block_scores)

            # Steady-state _select with compact request_ids performs ZERO GPU allocations.
            packed = torch.empty((mq_rows, 32, 64), dtype=torch.uint8, device=device)
            scales = torch.empty((mq_rows, 32, 4), dtype=torch.uint8, device=device)
            mxfp4_indexer._quantize(mq_q, packed, scales, mq_dense_sel.plan.handle)
            scratch, = (torch.empty(shape, dtype=dtype, device=device) for shape, dtype in mq_dense_sel.scratch_layout)
            mxfp4_indexer._select(
                packed, scales, mq_w, mq_cache, mq_compact_pt, mq_len, mq_act, mq_out, scratch,
                None, None, None, None, mq_req_ids, mq_dense_sel.plan.handle,
            )
            torch.cuda.synchronize()
            before_alloc = torch.cuda.memory_allocated(device)
            before_stats = torch.cuda.memory_stats(device)
            mxfp4_indexer._select(
                packed, scales, mq_w, mq_cache, mq_compact_pt, mq_len, mq_act, mq_out, scratch,
                None, None, None, None, mq_req_ids, mq_dense_sel.plan.handle,
            )
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(device) == before_alloc
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before_stats["allocation.all.allocated"]


def test_should_use_query_start_loc_and_fixture_qstart_wiring(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn

    monkeypatch.setattr(ds_attn, "supports_mxfp4_query_start_loc", lambda: True)
    monkeypatch.setattr(ds_attn, "indexer_query_rows_for_layer", lambda layer, cand: 2048)

    # Packed multi-request prefill activates CSR query_start_loc.
    assert ds_attn._should_use_query_start_loc(
        mode="prefill",
        row_shard_attention=False,
        layer=2,
        candidate_source=20,
        idx_tokens=2048,
        num_requests=8,
        width_cap=32768,
        page_table_stride0=512,
    ) is True
    # Single-request prefill, verify/draft, row-sharded attention, and post-candidate layers stay off.
    assert ds_attn._should_use_query_start_loc(
        mode="prefill", row_shard_attention=False, layer=2, candidate_source=20,
        idx_tokens=2048, num_requests=1, width_cap=32768, page_table_stride0=512,
    ) is False
    assert ds_attn._should_use_query_start_loc(
        mode="verify", row_shard_attention=False, layer=2, candidate_source=20,
        idx_tokens=512, num_requests=64, width_cap=32768, page_table_stride0=512,
    ) is False
    assert ds_attn._should_use_query_start_loc(
        mode="prefill", row_shard_attention=True, layer=2, candidate_source=20,
        idx_tokens=2048, num_requests=8, width_cap=32768, page_table_stride0=512,
    ) is False
    assert ds_attn._should_use_query_start_loc(
        mode="prefill", row_shard_attention=False, layer=21, candidate_source=20,
        idx_tokens=512, num_requests=8, width_cap=32768, page_table_stride0=512,
    ) is False

    # Fixtures/mxfp4_indexer.Inputs populates query_start_loc and drops it for non-multiquery fallback.
    rows, blocks, req_count = 16, 16, 4
    cache = torch.empty((blocks, 64 * 68), dtype=torch.uint8)
    fake_state = SimpleNamespace(
        caps=SimpleNamespace(max_page_table_width=blocks, page_size=64),
        quantize_query=lambda q, q_mxfp4, q_scales: None,
        write_index_keys=lambda k, index_k_cache, slot_mapping: None,
    )
    original = dict(
        q_mxfp4=torch.empty((rows, 32, 64), dtype=torch.uint8),
        q_scales=torch.empty((rows, 32, 4), dtype=torch.uint8),
        query_weights=torch.empty((rows, 32), dtype=torch.float32),
        index_k_cache=cache,
        page_table=torch.empty((req_count, blocks), dtype=torch.int32),
        cache_lengths=torch.empty((rows,), dtype=torch.int32),
        active_width=torch.empty((1,), dtype=torch.int32),
        output_indices=torch.empty((rows, 512), dtype=torch.int32),
        candidate_indices=None,
        candidate_lengths=None,
        candidate_output=None,
        candidate_output_lengths=None,
        query_start_loc=torch.full((req_count + 1,), -999, dtype=torch.int32),
    )
    inputs = mxfp4_fixture.Inputs(fake_state, original)
    assert inputs.arguments["query_start_loc"].tolist() == [0, 4, 8, 12, 16]
    mq_args = inputs.bind_arguments(SimpleNamespace(multiquery_dense=object(), multiquery_hierarchical=None))
    assert "query_start_loc" in mq_args
    assert mq_args["page_table"].shape == (req_count, blocks)
    plain_args = inputs.bind_arguments(SimpleNamespace(multiquery_dense=None, multiquery_hierarchical=None))
    assert "query_start_loc" not in plain_args
    assert plain_args["page_table"].shape == (rows, blocks)


def test_run_prefix_binds_query_start_loc_for_multiquery_packed_prefill():
    """The pipelined prefix path must honour the selector's declared query_start_loc contract.

    A packed multi-request prefill selector declared with query_start_loc and tuned to a multiquery state raises
    "indexer query_start_loc must match the prepared contract" if run_prefix calls it without the CSR offsets.
    """
    assert ds_attention.PreparedAttention.use_query_start_loc is False

    tokens, num_requests, blocks = 4, 2, 16
    calls: list[dict] = []

    class _Selector:
        cache = torch.zeros(1)
        uses_multiquery = True

        def __call__(self, iq, iw, pages, lengths, active, **kwargs):
            calls.append(dict(pages=pages, request_ids=kwargs.get("request_ids"),
                              query_start_loc=kwargs.get("query_start_loc")))
            return torch.zeros((tokens, 512), dtype=torch.int32)

    selector = _Selector()
    attn = object.__new__(ds_attention.PreparedAttention)
    attn.mode = "prefill"
    qkv_fn = lambda src, encoded_bases=None: torch.zeros((tokens, 1792), dtype=torch.bfloat16)  # noqa: E731
    qkv_fn.encoded_layout = None
    attn.projections = {"qkv_a": qkv_fn}
    attn.fused_qkv_norm_rope = False
    attn.norm_quant = None
    attn.query_norm = lambda x: x
    attn.window_norm = lambda x: x
    attn.angles = SimpleNamespace(apply=lambda wv, ang: None)
    attn._project_q_b_with_rope = lambda *args, **kwargs: torch.zeros((tokens, 4, 4))
    attn._project_index_q_with_rope = lambda *args: torch.zeros((tokens, 32, 128))
    attn.index_weight = lambda source: torch.ones((tokens, 32))
    attn.window_writer = lambda wv, slots, cache=None: None
    attn.ratio = 2
    attn.layer = 2
    attn.candidate_source = 20
    attn.global_kv = lambda src, sel0, m, geom, angles=None: "records"
    attn.selectors = [selector]

    page_table = torch.arange(num_requests * blocks, dtype=torch.int32).view(num_requests, blocks)
    token_page_table = torch.arange(tokens * blocks, dtype=torch.int32).view(tokens, blocks)
    metadata = SimpleNamespace(
        page_table=page_table,
        token_page_table=token_page_table,
        requests=torch.tensor([0, -1, 1, 99], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int64),
    )
    geometry = SimpleNamespace(lengths=torch.full((tokens,), 640, dtype=torch.int32),
                               active_width=torch.tensor([640], dtype=torch.int32))
    indices = SimpleNamespace(
        angles={(False, 0): torch.zeros((tokens, 64)), (True, 0): torch.zeros((tokens, 64)),
                (True, 2): torch.zeros((tokens, 64))},
        window_slots=torch.arange(tokens, dtype=torch.int64),
        compressed=lambda ratio: geometry,
    )

    def run():
        calls.clear()
        attn.run_prefix(torch.zeros((tokens, 16), dtype=torch.bfloat16), metadata, (None, None, None),
                        indices=indices, window_cache=torch.empty(0))
        assert len(calls) == 1
        return calls[0]

    # Unconfigured PreparedAttention defaults to per-token pages without CSR offsets or request_ids.
    call = run()
    torch.testing.assert_close(call["pages"], token_page_table, rtol=0, atol=0)
    assert call["query_start_loc"] is None and call["request_ids"] is None

    # Declared query_start_loc + multiquery state: compact [requests, blocks] table and int32 CSR offsets.
    attn.use_query_start_loc = True
    call = run()
    assert call["pages"] is page_table
    assert call["request_ids"] is None
    assert call["query_start_loc"].dtype == torch.int32 and call["query_start_loc"].is_contiguous()
    assert call["query_start_loc"].tolist() == [0, 2, 4]

    # Non-multiquery tuned state: per-token pages without CSR offsets or request_ids.
    selector.uses_multiquery = False
    call = run()
    torch.testing.assert_close(call["pages"], token_page_table, rtol=0, atol=0)
    assert call["query_start_loc"] is None and call["request_ids"] is None

    # Declared request_ids (verify/draft) + multiquery state: compact table and clamped int32 request_ids.
    selector.uses_multiquery = True
    attn.use_query_start_loc = False
    attn.use_request_page_table = True
    call = run()
    assert call["pages"] is page_table
    assert call["query_start_loc"] is None
    assert call["request_ids"].dtype == torch.int32 and call["request_ids"].is_contiguous()
    assert call["request_ids"].tolist() == [0, 0, 1, 1]


def test_fixture_inputs_wraps_page_table_modulo_pool_pages_when_capped(monkeypatch):
    from hyperflare_recipes.fixtures import mxfp4_indexer as fix

    monkeypatch.setattr(fix, "_MAX_BENCHMARK_CACHE_BYTES", 64 * 68 * 4)  # budget_pages = 4
    pages, page_size = 16, 64  # pages=16 > budget_pages=4
    state = SimpleNamespace(
        caps=SimpleNamespace(max_page_table_width=pages, page_size=page_size),
        quantize_query=lambda q, q_mxfp4, q_scales: None,
        write_index_keys=lambda keys, index_k_cache, slot_mapping: None,
    )
    original = {
        "q_mxfp4": torch.zeros((4, 32, 64), dtype=torch.uint8),
        "q_scales": torch.zeros((4, 32, 4), dtype=torch.uint8),
        "query_weights": torch.zeros((4, 32), dtype=torch.float32),
        "index_k_cache": torch.zeros((pages, page_size * 68), dtype=torch.uint8),
        "page_table": torch.zeros((1, pages), dtype=torch.int32),
        "cache_lengths": torch.zeros((4,), dtype=torch.int32),
        "active_width": torch.zeros((1,), dtype=torch.int32),
        "output_indices": torch.zeros((4, 128), dtype=torch.int32),
        "candidate_indices": None,
        "candidate_lengths": None,
        "candidate_output": None,
        "candidate_output_lengths": None,
        "request_ids": None,
        "query_start_loc": None,
    }
    inputs = fix.Inputs(state, original)
    pool_pages = inputs.arguments["index_k_cache"].shape[0]
    assert pool_pages == 4
    pt = inputs.arguments["page_table"]
    assert int(pt.min().item()) == 0
    assert int(pt.max().item()) < pool_pages
    assert pt[0].tolist() == [i % 4 for i in range(pages)]


def test_mxfp4_indexer_component_query_start_loc_validation_and_fake_op(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components import mxfp4_indexer as comp

    def _bind_with_qsl(plan, *, query_start_loc=None, request_ids=None):
        pass

    def _bind_without_qsl(plan, *, request_ids=None):
        pass

    def _inv_with_qsl(caps, *, query_start_loc=None, request_ids=None, **_kw):
        return object()

    def _inv_with_var_kwargs(caps, **tensors):
        return object()

    def _inv_without_qsl(caps, *, request_ids=None):
        return object()

    monkeypatch.setattr(comp.dsa, "bind", _bind_with_qsl)
    monkeypatch.setattr(comp.dsa, "invocation_from_tensors", _inv_with_qsl)
    assert comp.supports_mxfp4_query_start_loc() is True
    # Real b12x dsa.invocation_from_tensors(caps, **tensors) uses VAR_KEYWORD and must be accepted.
    monkeypatch.setattr(comp.dsa, "invocation_from_tensors", _inv_with_var_kwargs)
    assert comp.supports_mxfp4_query_start_loc() is True
    # Missing query_start_loc (and no **kwargs) on invocation_from_tensors disables support.
    monkeypatch.setattr(comp.dsa, "invocation_from_tensors", _inv_without_qsl)
    assert comp.supports_mxfp4_query_start_loc() is False
    monkeypatch.setattr(comp.dsa, "bind", _bind_without_qsl)
    monkeypatch.setattr(comp.dsa, "invocation_from_tensors", _inv_with_var_kwargs)
    assert comp.supports_mxfp4_query_start_loc() is False

    # Passing both request_ids and query_start_loc to _select raises ValueError.
    monkeypatch.setattr(comp, "plan_from_handle", lambda _h: object())
    z = torch.zeros((2,), dtype=torch.int32)
    with pytest.raises(ValueError, match="mutually exclusive"):
        comp._select(z, z, z, z, z, z, z, z, z, None, None, None, None, z, 0, z)

    # Passing query_start_loc without b12x support fails closed.
    with pytest.raises(ValueError, match="query_start_loc requires public b12x"):
        comp._select(z, z, z, z, z, z, z, z, z, None, None, None, None, None, 0, z)

    # PreparedMXFP4Indexer.__init__ and __call__ enforce query_start_loc shape/dtype/contiguity.
    monkeypatch.setattr(comp.dsa, "bind", _bind_with_qsl)
    monkeypatch.setattr(comp.dsa, "invocation_from_tensors", _inv_with_qsl)
    monkeypatch.setattr(comp.dsa, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(comp.dsa, "plan", lambda caps, invocation: SimpleNamespace(handle=0, request=lambda **kw: kw))
    monkeypatch.setattr(comp, "declare", lambda session, reqs: None)
    monkeypatch.setattr(comp, "register_finalizer", lambda session, fn, **_kw: None)

    q_cpu = torch.zeros((4, 32, 128), dtype=torch.bfloat16)
    qw_cpu = torch.zeros((4, 32), dtype=torch.float32)
    cache_cpu = torch.zeros((8, 64 * 68), dtype=torch.uint8)
    pages_req = torch.zeros((2, 8), dtype=torch.int32)
    pages_tok = torch.zeros((4, 8), dtype=torch.int32)
    lengths_cpu = torch.zeros((4,), dtype=torch.int32)
    active_cpu = torch.zeros((1,), dtype=torch.int32)
    out_cpu = torch.zeros((4, 512), dtype=torch.int32)
    qsl_good = torch.tensor([0, 2, 4], dtype=torch.int32)

    for bad_pages, bad_qsl in (
        (torch.zeros((0, 8), dtype=torch.int32), torch.zeros((1,), dtype=torch.int32)),
        (pages_req, torch.zeros((2,), dtype=torch.int32)),
        (pages_req, torch.zeros((3,), dtype=torch.int64)),
        (pages_req, torch.zeros((6,), dtype=torch.int32)[::2]),
    ):
        with pytest.raises(ValueError, match="query_start_loc"):
            comp.PreparedMXFP4Indexer(
                q_cpu, qw_cpu, cache_cpu, bad_pages, lengths_cpu, active_cpu, out_cpu,
                page_size=64, session=object(), name="bad", workspace=None,
                query_start_loc=bad_qsl, mode="prefill",
            )

    idx = comp.PreparedMXFP4Indexer(
        q_cpu, qw_cpu, cache_cpu, pages_req, lengths_cpu, active_cpu, out_cpu,
        page_size=64, session=object(), name="good", workspace=None,
        query_start_loc=qsl_good, mode="prefill",
    )
    idx.arguments = None
    idx.uses_multiquery = True
    idx.layouts = {
        "q_mxfp4": ((4, 32, 64), (2048, 64, 1), torch.uint8),
        "q_scales": ((4, 32, 4), (128, 4, 1), torch.uint8),
        "output_indices": ((4, 512), (512, 1), torch.int32),
        "candidate_output": None,
        "candidate_output_lengths": None,
    }
    idx.scratch_layout = ()
    # Passing per-token page_table [4, 8] with query_start_loc [3] fails closed in __call__.
    with pytest.raises(ValueError, match="query_start_loc"):
        idx(q_cpu, qw_cpu, pages_tok, lengths_cpu, active_cpu, query_start_loc=qsl_good)
    with pytest.raises(ValueError, match="query_start_loc"):
        idx(q_cpu, qw_cpu, pages_req, lengths_cpu, active_cpu, query_start_loc=qsl_good.to(torch.int64))
    with pytest.raises(ValueError, match="query_start_loc"):
        idx(q_cpu, qw_cpu, pages_req, lengths_cpu, active_cpu, query_start_loc=torch.zeros((6,), dtype=torch.int32)[::2])
    with pytest.raises(ValueError, match="query_start_loc must match"):
        idx(q_cpu, qw_cpu, pages_req, lengths_cpu, active_cpu, query_start_loc=None)

    # FakeTensorMode tracing accepts optional query_start_loc on flare::mxfp4_index.
    with FakeTensorMode():
        q = torch.empty((4, 32, 64), dtype=torch.uint8, device="cuda")
        qs = torch.empty((4, 32, 4), dtype=torch.uint8, device="cuda")
        qw = torch.empty((4, 32), dtype=torch.float32, device="cuda")
        cache = torch.empty((8, 64 * 68), dtype=torch.uint8, device="cuda")
        pages = torch.empty((2, 8), dtype=torch.int32, device="cuda")
        lengths = torch.empty((4,), dtype=torch.int32, device="cuda")
        active = torch.empty((1,), dtype=torch.int32, device="cuda")
        out = torch.empty((4, 128), dtype=torch.int32, device="cuda")
        scratch = torch.empty((1024,), dtype=torch.uint8, device="cuda")
        qsl = torch.empty((3,), dtype=torch.int32, device="cuda")
        res = torch.ops.flare.mxfp4_index(
            q, qs, qw, cache, pages, lengths, active, out, scratch,
            None, None, None, None, None, 0, qsl,
        )
        assert res is None


@pytest.mark.parametrize(("rows", "num_requests"), [(10, 3), (2048, 3), (17, 5)])
def test_fixture_inputs_csr_starts_matches_row_reqs_for_non_divisible_rows(rows, num_requests):
    from hyperflare_recipes.fixtures import mxfp4_indexer as fix

    pages, page_size = 8, 64
    state = SimpleNamespace(
        caps=SimpleNamespace(max_page_table_width=pages, page_size=page_size),
        quantize_query=lambda q, q_mxfp4, q_scales: None,
        write_index_keys=lambda keys, index_k_cache, slot_mapping: None,
    )
    original = {
        "q_mxfp4": torch.zeros((rows, 32, 64), dtype=torch.uint8),
        "q_scales": torch.zeros((rows, 32, 4), dtype=torch.uint8),
        "query_weights": torch.zeros((rows, 32), dtype=torch.float32),
        "index_k_cache": torch.zeros((pages, page_size * 68), dtype=torch.uint8),
        "page_table": torch.zeros((num_requests, pages), dtype=torch.int32),
        "cache_lengths": torch.zeros((rows,), dtype=torch.int32),
        "active_width": torch.zeros((1,), dtype=torch.int32),
        "output_indices": torch.zeros((rows, 128), dtype=torch.int32),
        "candidate_indices": None,
        "candidate_lengths": None,
        "candidate_output": None,
        "candidate_output_lengths": None,
        "request_ids": None,
        "query_start_loc": torch.zeros((num_requests + 1,), dtype=torch.int32),
    }
    inputs = fix.Inputs(state, original)
    starts = inputs.arguments["query_start_loc"].tolist()
    assert starts[0] == 0 and starts[-1] == rows
    req_pt = inputs.arguments["page_table"]
    exp_pt = inputs.expanded_page_table
    assert exp_pt is not None and exp_pt.shape == (rows, pages)
    for req_id in range(num_requests):
        for r in range(starts[req_id], starts[req_id + 1]):
            assert torch.equal(exp_pt[r], req_pt[req_id]), f"boundary mismatch at row {r}, req {req_id}"
