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
    cap_bytes = blocks * 64 * 68
    capped_inputs = mxfp4_fixture.Inputs(fake_state, original, max_cache_bytes=cap_bytes)
    assert mxfp4_fixture.resolve_benchmark_cache_bytes(
        SimpleNamespace(indexer_bench_cap_bytes=cap_bytes)
    ) == cap_bytes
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
    shared_orig["force_newest_rows"] = torch.zeros((rows,), dtype=torch.int32)
    shared_inputs = mxfp4_fixture.Inputs(fake_state, shared_orig)
    assert shared_inputs.arguments["index_k_cache"].shape[0] == blocks
    assert int(shared_inputs.arguments["force_newest_rows"].min()) == 1
    torch.testing.assert_close(
        shared_inputs.arguments["page_table"],
        torch.arange(blocks, dtype=torch.int32)[None].expand(rows, -1),
        rtol=0, atol=0,
    )

    # Single-request benchmark fixtures also enforce max_cache_bytes by wrapping page_table modulo pool_pages.
    small_cap = 3 * 64 * 68
    capped_shared = mxfp4_fixture.Inputs(fake_state, shared_orig, max_cache_bytes=small_cap)
    assert capped_shared.arguments["index_k_cache"].shape[0] == 3
    torch.testing.assert_close(
        capped_shared.arguments["page_table"],
        (torch.arange(blocks, dtype=torch.int32)[None] % 3).expand(rows, -1),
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
            None, selector.merge_state,
        )
        torch.cuda.synchronize()

        # Steady-state non-MultiQuery fallback with token_page_table + request_ids=None: ZERO GPU allocations.
        before_alloc = torch.cuda.memory_allocated(device)
        before_stats = torch.cuda.memory_stats(device)
        mxfp4_indexer._select(
            packed, scales, weights, cache, token_pt, lengths, active, output, scratch,
            None, None, None, None, None, selector.plan.handle,
            None, selector.merge_state,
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
                None, selector.merge_state,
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
        # Direct multi-query hierarchical 1M path uses bounded <=128 MiB uint16 block-max scratch
        # (+ metadata, <=140 MiB total); streaming fallback stays <=16 MiB.
        h1m_direct_mq = getattr(getattr(getattr(h1m_sel.plan, "_prepared", None), "state", None), "multiquery_hierarchical", None) is not None
        h1m_limit = (140 if h1m_direct_mq else 16) * 1024 * 1024
        assert hier_512_1m_bytes <= h1m_limit, f"hier M=512 1M scratch bloated: {hier_512_1m_bytes}"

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
                None, mq_dense_sel.merge_state,
            )
            torch.cuda.synchronize()
            before_alloc = torch.cuda.memory_allocated(device)
            before_stats = torch.cuda.memory_stats(device)
            mxfp4_indexer._select(
                packed, scales, mq_w, mq_cache, mq_compact_pt, mq_len, mq_act, mq_out, scratch,
                None, None, None, None, mq_req_ids, mq_dense_sel.plan.handle,
                None, mq_dense_sel.merge_state,
            )
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(device) == before_alloc
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before_stats["allocation.all.allocated"]


def test_compressed_mla_indexed_override_functional_and_bound(monkeypatch):
    """PreparedCompressedMLA supports optional indexed= override across attend, mxfp8, mxfp8_wo, and functional()."""
    from types import SimpleNamespace
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components import compressed_mla

    calls = []
    monkeypatch.setattr(
        compressed_mla,
        "_attend",
        lambda *args: calls.append(("attend", args[4], len(args))),
    )
    monkeypatch.setattr(
        compressed_mla,
        "_attend_mxfp8",
        lambda *args: calls.append(("attend_mxfp8", args[4], len(args))),
    )
    monkeypatch.setattr(
        compressed_mla,
        "_attend_mxfp8_wo",
        lambda *args: calls.append(("attend_mxfp8_wo", args[4], len(args))),
    )
    monkeypatch.setattr(compressed_mla, "register_finalizer", lambda session, fn: None)

    default_idx = torch.zeros((2, 64), dtype=torch.uint8)
    override_idx = torch.ones((2, 64), dtype=torch.uint8)
    rebound_idx = torch.full((2, 64), 2, dtype=torch.uint8)
    q = torch.zeros((2, 4, 8), dtype=torch.bfloat16)
    win = torch.zeros((2, 16), dtype=torch.uint8)
    idx = torch.zeros((2, 4), dtype=torch.int32)
    lens = torch.ones((2,), dtype=torch.int32)
    out = torch.zeros((2, 4, 8), dtype=torch.bfloat16)
    scratch = torch.zeros((16,), dtype=torch.uint8)
    wo_scratch = torch.zeros((2, 4, 8), dtype=torch.bfloat16)
    inv_rope = torch.zeros((2, 4), dtype=torch.float32)
    positions = torch.zeros((2,), dtype=torch.int32)
    cos_sin = torch.zeros((2, 8), dtype=torch.float32)
    mxfp8_bases = (
        torch.zeros((2, 4), dtype=torch.uint8),
        torch.zeros((2, 2), dtype=torch.uint8),
        torch.zeros((2, 2), dtype=torch.uint8),
    )

    # Bound mode forwards indexed= override across _attend, _attend_mxfp8, and _attend_mxfp8_wo.
    mla = object.__new__(compressed_mla.PreparedCompressedMLA)
    mla.inputs = {
        "swa_indices": idx,
        "swa_lengths": lens,
        "indexed_indices": idx,
        "indexed_lengths": lens,
        "indexed_page_table": None,
    }
    mla.query = q
    mla.window = win
    mla.indexed = default_idx
    mla.sink = None
    mla.output = out
    mla.scratch = scratch
    mla.scale = 1.0
    mla.plan = SimpleNamespace(handle=7)
    mla.fused_mxfp8_wo = False
    mla.swa_history_present = False
    mla.positions = positions
    mla.cos_sin_cache = cos_sin
    mla.mxfp8_wo_bases = mxfp8_bases

    mla()
    mla(indexed=override_idx)
    assert calls[-2][:2] == ("attend", default_idx)
    assert calls[-1][:2] == ("attend", override_idx)

    mla(wo_scratch=wo_scratch, wo_handle=13, inv_rope_angles=inv_rope)
    mla(indexed=override_idx, wo_scratch=wo_scratch, wo_handle=13, inv_rope_angles=inv_rope)
    assert calls[-2][:2] == ("attend_mxfp8", default_idx)
    assert calls[-1][:2] == ("attend_mxfp8", override_idx)

    mla.fused_mxfp8_wo = True
    mla()
    mla(indexed=override_idx)
    assert calls[-2][:2] == ("attend_mxfp8_wo", default_idx)
    assert calls[-1][:2] == ("attend_mxfp8_wo", override_idx)

    # PreparedCompressedMLA.functional(..., indexed=...) updates self.indexed when provided and preserves when omitted.
    mla.fused_mxfp8_wo = False
    mla.functional(session=None)
    assert mla.indexed is default_idx
    mla.functional(session=None, indexed=rebound_idx)
    assert mla.indexed is rebound_idx

    # Functional mode with FakeTensorMode traces default and override indexed= across all three branches.
    mla.inputs = None
    mla.output_layout = ((2, 4, 8), (32, 8, 1), torch.bfloat16)
    mla.mxfp8_bases_layout = tuple((tuple(t.shape), t.dtype) for t in mxfp8_bases)
    mla.scratch_layout = (((16,), torch.uint8),)
    with FakeTensorMode():
        fq = torch.empty((2, 4, 8), dtype=torch.bfloat16)
        fidx = torch.empty((2, 4), dtype=torch.int32)
        flens = torch.empty((2,), dtype=torch.int32)
        fwin = torch.empty((2, 16), dtype=torch.uint8)
        fdef = torch.empty((2, 64), dtype=torch.uint8)
        fovr = torch.empty((2, 64), dtype=torch.uint8)
        fwo = torch.empty((2, 4, 8), dtype=torch.bfloat16)
        frope = torch.empty((2, 4), dtype=torch.float32)
        fpos = torch.empty((2,), dtype=torch.int32)
        fcs = torch.empty((2, 8), dtype=torch.float32)
        mla.indexed = fdef
        mla(fq, fidx, flens, window=fwin)
        mla(fq, fidx, flens, window=fwin, indexed=fovr)
        assert calls[-2][:2] == ("attend", fdef)
        assert calls[-1][:2] == ("attend", fovr)

        mla(fq, fidx, flens, window=fwin, wo_scratch=fwo, wo_handle=13, inv_rope_angles=frope)
        mla(fq, fidx, flens, window=fwin, indexed=fovr, wo_scratch=fwo, wo_handle=13, inv_rope_angles=frope)
        assert calls[-2][:2] == ("attend_mxfp8", fdef)
        assert calls[-1][:2] == ("attend_mxfp8", fovr)

        mla.fused_mxfp8_wo = True
        mla(fq, fidx, flens, window=fwin, positions=fpos, cos_sin_cache=fcs)
        mla(fq, fidx, flens, window=fwin, indexed=fovr, positions=fpos, cos_sin_cache=fcs)
        assert calls[-2][:2] == ("attend_mxfp8_wo", fdef)
        assert calls[-1][:2] == ("attend_mxfp8_wo", fovr)


def test_mxfp4_indexer_dcp_passthrough_guards_and_fake_tracing(monkeypatch):
    """PreparedMXFP4Indexer plumbs optional DCP kwargs, guards select_cache/dynamic_force_newest/older FlashInfer."""
    from types import SimpleNamespace
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components import mxfp4_indexer

    # 1. _bind_mxfp4_plan raises clear RuntimeError when installed dsa.bind lacks DCP kwargs.
    def _legacy_bind(
        plan, *, scratch, q_mxfp4, q_scales, query_weights, index_k_cache,
        page_table, cache_lengths, active_width, output_indices,
        candidate_indices, candidate_lengths, candidate_output, candidate_output_lengths,
    ):
        return SimpleNamespace(plan=plan)

    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", _legacy_bind)
    t_u8 = torch.zeros((2, 32, 64), dtype=torch.uint8)
    t_s = torch.zeros((2, 32, 4), dtype=torch.uint8)
    t_w = torch.zeros((2, 32), dtype=torch.bfloat16)
    t_c = torch.zeros((4, 68), dtype=torch.uint8)
    t_pt = torch.zeros((2, 4), dtype=torch.int32)
    t_l = torch.ones((2,), dtype=torch.int32)
    t_a = torch.ones((1,), dtype=torch.int32)
    t_o = torch.zeros((2, 512), dtype=torch.int32)

    # Non-DCP bind succeeds unchanged on legacy bind.
    bind_kw = dict(
        scratch=t_u8,
        q_mxfp4=t_u8,
        q_scales=t_s,
        query_weights=t_w,
        index_k_cache=t_c,
        page_table=t_pt,
        cache_lengths=t_l,
        active_width=t_a,
        output_indices=t_o,
        candidate_indices=None,
        candidate_lengths=None,
        candidate_output=None,
        candidate_output_lengths=None,
    )
    assert mxfp4_indexer._bind_mxfp4_plan(object(), **bind_kw) is not None
    # Passing DCP kwargs on legacy bind fails with crisp RuntimeError.
    with pytest.raises(RuntimeError, match="force_newest_rows"):
        mxfp4_indexer._bind_mxfp4_plan(
            object(), **bind_kw, force_newest_rows=torch.ones((2,), dtype=torch.int32)
        )
    # Missing Caps field raises crisp RuntimeError specifically naming dsa.Caps.emit_block_outputs
    # even when dsa.bind accepts the block kwargs.
    def _bind_with_blocks(plan, *, scratch, output_block_indices=None, output_block_scores=None):
        return None

    class _LegacyCaps:
        def __init__(self, *, device=None, num_q_heads=32, max_q_rows=2):
            pass

    with monkeypatch.context() as mp:
        mp.setattr(mxfp4_indexer.dsa, "bind", _bind_with_blocks)
        mp.setattr(mxfp4_indexer.dsa, "Caps", _LegacyCaps)
        with pytest.raises(RuntimeError, match=r"dsa\.Caps\.emit_block_outputs"):
            mxfp4_indexer._require_dsa_dcp_extension(
                "emit_block_outputs=True",
                "emit_block_outputs",
                ("output_block_indices", "output_block_scores"),
            )

    # 2. Functional mode enforces explicit cache= when distinct select_cache was prepared,
    #    and enforces force_newest_rows when dynamic_force_newest=True.
    select_calls = []
    monkeypatch.setattr(mxfp4_indexer, "_quantize", lambda *args: None)
    monkeypatch.setattr(mxfp4_indexer, "_select", lambda *args: select_calls.append(args))

    base_cache = torch.zeros((4, 68), dtype=torch.uint8)
    alt_cache = torch.ones((4, 68), dtype=torch.uint8)
    idxr = object.__new__(mxfp4_indexer.PreparedMXFP4Indexer)
    idxr.arguments = None
    idxr.cache = base_cache
    idxr.select_cache = None
    idxr._requires_explicit_cache = True
    idxr.uses_multiquery = False
    idxr.has_request_mapping = False
    idxr.has_output_scores = True
    idxr.emit_block_outputs = True
    idxr.dynamic_force_newest = True
    idxr.merge_state = None
    idxr.plan = SimpleNamespace(handle=11)
    idxr.scratch_layout = (((32,), torch.uint8),)
    idxr.layouts = {
        "q_mxfp4": ((2, 32, 64), (2048, 64, 1), torch.uint8),
        "q_scales": ((2, 32, 4), (128, 4, 1), torch.uint8),
        "output_indices": ((2, 512), (512, 1), torch.int32),
        "output_scores": ((2, 512), (512, 1), torch.float32),
        "candidate_output": ((2, 16), (16, 1), torch.int32),
        "candidate_output_lengths": ((2,), (1,), torch.int32),
        "output_block_indices": ((2, 8), (8, 1), torch.int32),
        "output_block_scores": ((2, 8), (8, 1), torch.float32),
    }

    with pytest.raises(ValueError, match="distinct select_cache requires explicit cache="):
        idxr(
            torch.zeros((2, 32, 128), dtype=torch.bfloat16), t_w, t_pt, t_l, t_a,
            force_newest_rows=torch.ones((2,), dtype=torch.int32),
        )

    with pytest.raises(ValueError, match="dynamic_force_newest=True requires force_newest_rows"):
        idxr(
            torch.zeros((2, 32, 128), dtype=torch.bfloat16), t_w, t_pt, t_l, t_a,
            cache=alt_cache,
        )

    # Valid functional call with FakeTensorMode traces cleanly and returns all 6 DCP outputs.
    with FakeTensorMode():
        fq = torch.empty((2, 32, 128), dtype=torch.bfloat16)
        fw = torch.empty((2, 32), dtype=torch.bfloat16)
        fpt = torch.empty((2, 4), dtype=torch.int32)
        fl = torch.empty((2,), dtype=torch.int32)
        fa = torch.empty((1,), dtype=torch.int32)
        fcache = torch.empty((4, 68), dtype=torch.uint8)
        ffnr = torch.empty((2,), dtype=torch.int32)
        res = idxr(fq, fw, fpt, fl, fa, force_newest_rows=ffnr, cache=fcache)
    assert len(res) == 6
    assert len(select_calls) == 1
    assert select_calls[0][3] is fcache
    assert select_calls[0][-1] is ffnr

    # 3. Eager mode returns the same 6-tuple contract when emit_block_outputs=True,
    #    and legacy single tensor output when non-DCP.
    idxr.query = torch.zeros((2, 32, 128), dtype=torch.bfloat16)
    idxr.packed = t_u8
    idxr.scales = t_s
    idxr.output = t_o
    idxr.scratch = torch.zeros((32,), dtype=torch.uint8)
    idxr.select_cache = alt_cache
    idxr._requires_explicit_cache = False
    scores = torch.zeros((2, 512), dtype=torch.float32)
    blk_i = torch.zeros((2, 8), dtype=torch.int32)
    blk_s = torch.zeros((2, 8), dtype=torch.float32)
    cand_o = torch.zeros((2, 16), dtype=torch.int32)
    cnt_o = torch.zeros((2,), dtype=torch.int32)
    idxr.arguments = {
        "query_weights": t_w,
        "page_table": t_pt,
        "cache_lengths": t_l,
        "active_width": t_a,
        "candidate_indices": None,
        "candidate_lengths": None,
        "candidate_output": cand_o,
        "candidate_output_lengths": cnt_o,
        "output_scores": scores,
        "output_block_indices": blk_i,
        "output_block_scores": blk_s,
        "force_newest_rows": torch.ones((2,), dtype=torch.int32),
    }
    eager_dcp = idxr()
    assert eager_dcp == (t_o, scores, cand_o, cnt_o, blk_i, blk_s)

    # Non-DCP eager invariance
    idxr.emit_block_outputs = False
    idxr.has_output_scores = False
    idxr.dynamic_force_newest = False
    for k in ("output_scores", "output_block_indices", "output_block_scores", "force_newest_rows"):
        idxr.arguments.pop(k)
    assert idxr() is t_o


def test_mxfp4_indexer_real_init_select_cache_and_functional_finalizer(monkeypatch):
    """Real PreparedMXFP4Indexer(..., select_cache=alt_cache) -> .functional(session=None) sets
    _requires_explicit_cache=True, clears select_cache, and rejects functional calls omitting cache=."""
    import hyperflare_recipes.components.mxfp4_indexer as mxfp4_indexer

    captured_invocations = []
    select_calls = []

    fake_plan = SimpleNamespace(
        handle=17,
        request=lambda **kw: SimpleNamespace(**kw),
    )
    monkeypatch.setattr(mxfp4_indexer.dsa, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        mxfp4_indexer.dsa,
        "invocation_from_tensors",
        lambda caps, **kw: captured_invocations.append(kw) or SimpleNamespace(args=kw),
    )
    monkeypatch.setattr(mxfp4_indexer.dsa, "plan", lambda caps, invocation=None: fake_plan)
    monkeypatch.setattr(mxfp4_indexer, "declare", lambda session, requests: None)
    monkeypatch.setattr(
        mxfp4_indexer,
        "_indexer_scratch_specs",
        lambda plan, persistent_merge_state=False: (SimpleNamespace(shape=(32,), dtype=torch.uint8),),
    )
    monkeypatch.setattr(
        mxfp4_indexer,
        "planned_scratch",
        lambda specs, workspace: torch.zeros((32,), dtype=torch.uint8),
    )
    monkeypatch.setattr(mxfp4_indexer, "_quantize", lambda *args: None)
    monkeypatch.setattr(mxfp4_indexer, "_select", lambda *args: select_calls.append(args))

    q = torch.zeros((2, 32, 128), dtype=torch.bfloat16)
    w = torch.zeros((2, 32), dtype=torch.bfloat16)
    base_cache = torch.zeros((4, 68), dtype=torch.uint8)
    alt_cache = torch.ones((4, 68), dtype=torch.uint8)
    pt = torch.zeros((2, 4), dtype=torch.int32)
    lengths = torch.ones((2,), dtype=torch.int32)
    active = torch.ones((1,), dtype=torch.int32)
    out = torch.zeros((2, 512), dtype=torch.int32)

    idxr = mxfp4_indexer.PreparedMXFP4Indexer(
        q,
        w,
        base_cache,
        pt,
        lengths,
        active,
        out,
        page_size=128,
        session=None,
        name="test_select_cache",
        workspace=None,
        select_cache=alt_cache,
    )
    assert idxr._requires_explicit_cache is True
    assert idxr.cache is base_cache
    assert idxr.select_cache is alt_cache
    assert captured_invocations[-1]["index_k_cache"] is alt_cache

    idxr.functional(session=None)
    assert idxr._requires_explicit_cache is True
    assert idxr.cache is base_cache
    assert idxr.select_cache is None
    assert idxr.arguments is None

    with pytest.raises(ValueError, match="distinct select_cache requires explicit cache="):
        idxr(q, w, pt, lengths, active)

    res = idxr(q, w, pt, lengths, active, cache=alt_cache)
    assert res.shape == (2, 512)
    assert select_calls[-1][3] is alt_cache

    # Same-cache preparation does not require explicit cache= in functional mode.
    same_idxr = mxfp4_indexer.PreparedMXFP4Indexer(
        q,
        w,
        base_cache,
        pt,
        lengths,
        active,
        out,
        page_size=128,
        session=None,
        name="test_same_cache",
        workspace=None,
    ).functional(session=None)
    assert same_idxr._requires_explicit_cache is False
    assert same_idxr.select_cache is base_cache
    same_idxr(q, w, pt, lengths, active)
    assert select_calls[-1][3] is base_cache


def test_mxfp4_indexer_bidirectional_dcp_validation_and_invocation_guards(monkeypatch):
    """PreparedMXFP4Indexer enforces bidirectional DCP flag/operand validation and probes invocation_from_tensors."""
    q = torch.zeros((2, 32, 128), dtype=torch.bfloat16)
    w = torch.zeros((2, 32), dtype=torch.bfloat16)
    cache = torch.zeros((4, 68), dtype=torch.uint8)
    pt = torch.zeros((2, 4), dtype=torch.int32)
    lengths = torch.ones((2,), dtype=torch.int32)
    active = torch.ones((1,), dtype=torch.int32)
    out = torch.zeros((2, 512), dtype=torch.int32)
    blk_i = torch.zeros((2, 8), dtype=torch.int32)
    blk_s = torch.zeros((2, 8), dtype=torch.float32)
    fnr = torch.ones((2,), dtype=torch.int32)

    base_kw = dict(page_size=128, session=None, name="dcp_val", workspace=None)

    # Flag enabled without operand(s) -> ValueError.
    with pytest.raises(ValueError, match="emit_block_outputs=True requires"):
        mxfp4_indexer.PreparedMXFP4Indexer(q, w, cache, pt, lengths, active, out, emit_block_outputs=True, **base_kw)
    with pytest.raises(ValueError, match="emit_block_outputs=True requires"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            q, w, cache, pt, lengths, active, out, emit_block_outputs=True, output_block_indices=blk_i, **base_kw
        )
    with pytest.raises(ValueError, match="dynamic_force_newest=True requires"):
        mxfp4_indexer.PreparedMXFP4Indexer(q, w, cache, pt, lengths, active, out, dynamic_force_newest=True, **base_kw)

    # Operand(s) supplied with flag=False -> ValueError (bidirectional).
    with pytest.raises(ValueError, match="require emit_block_outputs=True"):
        mxfp4_indexer.PreparedMXFP4Indexer(q, w, cache, pt, lengths, active, out, output_block_indices=blk_i, **base_kw)
    with pytest.raises(ValueError, match="require emit_block_outputs=True"):
        mxfp4_indexer.PreparedMXFP4Indexer(q, w, cache, pt, lengths, active, out, output_block_scores=blk_s, **base_kw)
    with pytest.raises(ValueError, match="require emit_block_outputs=True"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            q, w, cache, pt, lengths, active, out, output_block_indices=blk_i, output_block_scores=blk_s, **base_kw
        )
    with pytest.raises(ValueError, match="requires dynamic_force_newest=True"):
        mxfp4_indexer.PreparedMXFP4Indexer(q, w, cache, pt, lengths, active, out, force_newest_rows=fnr, **base_kw)

    # __call__ also rejects unexpected DCP operands when flags are False (both functional and eager).
    idxr = object.__new__(mxfp4_indexer.PreparedMXFP4Indexer)
    idxr.arguments = None
    idxr.emit_block_outputs = False
    idxr.dynamic_force_newest = False
    with pytest.raises(ValueError, match="require emit_block_outputs=True"):
        idxr(q, w, pt, lengths, active, output_block_indices=blk_i)
    with pytest.raises(ValueError, match="require emit_block_outputs=True"):
        idxr(q, w, pt, lengths, active, output_block_scores=blk_s)
    with pytest.raises(ValueError, match="requires dynamic_force_newest=True"):
        idxr(q, w, pt, lengths, active, force_newest_rows=fnr)
    idxr.arguments = {"page_table": pt}
    with pytest.raises(ValueError, match="require emit_block_outputs=True"):
        idxr(output_block_indices=blk_i)
    with pytest.raises(ValueError, match="requires dynamic_force_newest=True"):
        idxr(force_newest_rows=fnr)

    # _bind_mxfp4_plan state.bind fallback rejects legacy **_ignored stubs and accepts explicit DCP params.
    t_u8 = torch.zeros((2, 32, 64), dtype=torch.uint8)
    t_s = torch.zeros((2, 32, 4), dtype=torch.uint8)
    qsl = torch.tensor([0, 1, 2], dtype=torch.int32)
    monkeypatch.setattr(mxfp4_indexer, "_dsa_bind_supports_request_mapping", lambda: False)
    legacy_state = SimpleNamespace(
        multiquery_dense=object(),
        multiquery_hierarchical=None,
        bind=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(mxfp4_indexer, "require_prepared", lambda plan, name, dev: legacy_state)
    base_bind_kw = dict(
        scratch=t_u8,
        q_mxfp4=t_u8,
        q_scales=t_s,
        query_weights=w,
        index_k_cache=cache,
        page_table=pt,
        cache_lengths=lengths,
        active_width=active,
        output_indices=out,
        candidate_indices=None,
        candidate_lengths=None,
        candidate_output=None,
        candidate_output_lengths=None,
        query_start_loc=qsl,
        force_newest_rows=fnr,
    )
    with pytest.raises(RuntimeError, match="force_newest_rows"):
        mxfp4_indexer._bind_mxfp4_plan(object(), **base_bind_kw)

    def _dcp_state_bind(*, force_newest_rows=None, **kwargs):
        return SimpleNamespace(force_newest_rows=force_newest_rows, **kwargs)

    dcp_state = SimpleNamespace(multiquery_dense=object(), multiquery_hierarchical=None, bind=_dcp_state_bind)
    monkeypatch.setattr(mxfp4_indexer, "require_prepared", lambda plan, name, dev: dcp_state)
    bound = mxfp4_indexer._bind_mxfp4_plan(object(), **base_bind_kw)
    assert bound.runtime.force_newest_rows is fnr

    # _require_dsa_dcp_extension rejects **kwargs-only bind stubs (allow_var_keyword=False on bind)
    # and probes dsa.invocation_from_tensors when check_invocation=True.
    def _caps_with_dcp(*, emit_block_outputs=False, dynamic_force_newest=False, **kw):
        return SimpleNamespace(emit_block_outputs=emit_block_outputs, dynamic_force_newest=dynamic_force_newest, **kw)

    def _bind_var_kw_only(plan, **kwargs):
        return SimpleNamespace(plan=plan)

    def _bind_with_dcp(
        plan,
        *,
        scratch,
        q_mxfp4,
        q_scales,
        query_weights,
        index_k_cache,
        page_table,
        cache_lengths,
        active_width,
        output_indices,
        output_block_indices=None,
        output_block_scores=None,
        force_newest_rows=None,
        **_rest,
    ):
        return SimpleNamespace(plan=plan)

    def _inv_without_dcp(caps, *, q_mxfp4, q_scales):
        return {"operands": {}}

    monkeypatch.setattr(mxfp4_indexer.dsa, "Caps", _caps_with_dcp)
    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", _bind_var_kw_only)
    with pytest.raises(RuntimeError, match="force_newest_rows"):
        mxfp4_indexer._require_dsa_dcp_extension("dynamic_force_newest=True", "dynamic_force_newest", ("force_newest_rows",))

    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", _bind_with_dcp)
    monkeypatch.setattr(mxfp4_indexer.dsa, "invocation_from_tensors", _inv_without_dcp)
    with pytest.raises(RuntimeError, match="invocation_from_tensors"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            q,
            w,
            cache,
            pt,
            lengths,
            active,
            out,
            dynamic_force_newest=True,
            force_newest_rows=fnr,
            **base_kw,
        )

    # Even if invocation_from_tensors takes **tensors (like real b12x), silently dropping DCP operands
    # from invocation["operands"] fails closed with RuntimeError.
    monkeypatch.setattr(
        mxfp4_indexer.dsa,
        "invocation_from_tensors",
        lambda caps, **tensors: {"operands": {"q_mxfp4": {"shape": (2, 32, 64)}}},
    )
    monkeypatch.setattr(mxfp4_indexer.dsa, "plan", lambda caps, invocation=None: SimpleNamespace(handle=1, request=lambda **kw: kw))
    monkeypatch.setattr(mxfp4_indexer, "declare", lambda session, reqs: None)
    monkeypatch.setattr(mxfp4_indexer, "register_finalizer", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="invocation_from_tensors support for force_newest_rows"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            q,
            w,
            cache,
            pt,
            lengths,
            active,
            out,
            dynamic_force_newest=True,
            force_newest_rows=fnr,
            **base_kw,
        )

    # Non-Mapping invocation lacking .operands or Mapping with missing/non-Mapping "operands"
    # must fail closed with RuntimeError instead of silently skipping operand validation.
    for bad_inv in (
        object(),
        SimpleNamespace(operands=None),
        SimpleNamespace(operands=["force_newest_rows"]),
        {},
        {"operands": None},
        {"operands": ("force_newest_rows",)},
    ):
        monkeypatch.setattr(mxfp4_indexer.dsa, "invocation_from_tensors", lambda caps, _ret=bad_inv, **tensors: _ret)
        with pytest.raises(RuntimeError, match="operands mapping containing force_newest_rows"):
            mxfp4_indexer.PreparedMXFP4Indexer(
                q,
                w,
                cache,
                pt,
                lengths,
                active,
                out,
                dynamic_force_newest=True,
                force_newest_rows=fnr,
                **base_kw,
            )

    # Non-Mapping invocation exposing a Mapping at .operands still validates dropped DCP operands.
    monkeypatch.setattr(
        mxfp4_indexer.dsa,
        "invocation_from_tensors",
        lambda caps, **tensors: SimpleNamespace(operands={"q_mxfp4": {"shape": (2, 32, 64)}}),
    )
    with pytest.raises(RuntimeError, match="invocation_from_tensors support for force_newest_rows"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            q,
            w,
            cache,
            pt,
            lengths,
            active,
            out,
            dynamic_force_newest=True,
            force_newest_rows=fnr,
            **base_kw,
        )

    # When invocation["operands"] preserves the DCP operand descriptors, __init__ succeeds.
    monkeypatch.setattr(
        mxfp4_indexer.dsa,
        "invocation_from_tensors",
        lambda caps, **tensors: {"operands": {k: {"shape": tuple(v.shape)} for k, v in tensors.items() if v is not None}},
    )
    ok_idxr = mxfp4_indexer.PreparedMXFP4Indexer(
        q,
        w,
        cache,
        pt,
        lengths,
        active,
        out,
        emit_block_outputs=True,
        output_block_indices=blk_i,
        output_block_scores=blk_s,
        dynamic_force_newest=True,
        force_newest_rows=fnr,
        **base_kw,
    )
    assert ok_idxr.emit_block_outputs is True
    assert ok_idxr.dynamic_force_newest is True


def test_mxfp4_index_custom_op_fake_tensor_tracing_unmocked():
    """Real 21-arg flare::mxfp4_index custom op and _select_fake trace cleanly under FakeTensorMode without mocks."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    idxr = object.__new__(mxfp4_indexer.PreparedMXFP4Indexer)
    idxr.arguments = None
    idxr.cache = None
    idxr.select_cache = None
    idxr._requires_explicit_cache = True
    idxr.uses_multiquery = False
    idxr.has_request_mapping = False
    idxr.has_output_scores = True
    idxr.emit_block_outputs = True
    idxr.dynamic_force_newest = True
    idxr.merge_state = None
    idxr.plan = SimpleNamespace(handle=23)
    idxr.scratch_layout = (((64,), torch.uint8),)
    idxr.layouts = {
        "q_mxfp4": ((2, 32, 64), (2048, 64, 1), torch.uint8),
        "q_scales": ((2, 32, 4), (128, 4, 1), torch.uint8),
        "output_indices": ((2, 512), (512, 1), torch.int32),
        "output_scores": ((2, 512), (512, 1), torch.float32),
        "candidate_output": ((2, 16), (16, 1), torch.int32),
        "candidate_output_lengths": ((2,), (1,), torch.int32),
        "output_block_indices": ((2, 8), (8, 1), torch.int32),
        "output_block_scores": ((2, 8), (8, 1), torch.float32),
    }

    with FakeTensorMode():
        fq = torch.empty((2, 32, 128), dtype=torch.bfloat16)
        fw = torch.empty((2, 32), dtype=torch.float32)
        fpt = torch.empty((2, 4), dtype=torch.int32)
        fl = torch.empty((2,), dtype=torch.int32)
        fa = torch.empty((1,), dtype=torch.int32)
        fcache = torch.empty((4, 68), dtype=torch.uint8)
        ffnr = torch.empty((2,), dtype=torch.int32)

        # Full 21-arg functional call invoking real flare::index_quantize and flare::mxfp4_index custom ops.
        out_i, out_s, cand_o, cnt_o, blk_i, blk_s = idxr(fq, fw, fpt, fl, fa, force_newest_rows=ffnr, cache=fcache)
        assert tuple(out_i.shape) == (2, 512) and out_i.dtype == torch.int32
        assert tuple(out_s.shape) == (2, 512) and out_s.dtype == torch.float32
        assert tuple(cand_o.shape) == (2, 16) and cand_o.dtype == torch.int32
        assert tuple(cnt_o.shape) == (2,) and cnt_o.dtype == torch.int32
        assert tuple(blk_i.shape) == (2, 8) and blk_i.dtype == torch.int32
        assert tuple(blk_s.shape) == (2, 8) and blk_s.dtype == torch.float32

        # Direct 21-arg flare::mxfp4_index calls with both None and FakeTensor DCP trailing operands.
        fpacked = torch.empty((2, 32, 64), dtype=torch.uint8)
        fscales = torch.empty((2, 32, 4), dtype=torch.uint8)
        fscratch = torch.empty((64,), dtype=torch.uint8)
        mxfp4_indexer._select(
            fpacked, fscales, fw, fcache, fpt, fl, fa, out_i, fscratch,
            None, None, None, None, None, 23,
            None, None, None, None, None, None,
        )
        mxfp4_indexer._select(
            fpacked, fscales, fw, fcache, fpt, fl, fa, out_i, fscratch,
            None, None, cand_o, cnt_o, None, 23,
            None, None, out_s, blk_i, blk_s, ffnr,
        )

        # Functional call with output_scores only (21-arg dispatch with None block/force_newest trailing args).
        idxr.emit_block_outputs = False
        idxr.dynamic_force_newest = False
        idxr.has_output_scores = True
        res_scores = idxr(fq, fw, fpt, fl, fa, cache=fcache)
        assert len(res_scores) == 4
        assert tuple(res_scores[1].shape) == (2, 512) and res_scores[1].dtype == torch.float32

        # Functional legacy call (15-arg dispatch without DCP extras).
        idxr.has_output_scores = False
        res_legacy = idxr(fq, fw, fpt, fl, fa, cache=fcache)
        assert len(res_legacy) == 3
        assert tuple(res_legacy[0].shape) == (2, 512) and res_legacy[0].dtype == torch.int32


def test_mxfp4_indexer_fixture_seeds_force_newest_rows():
    """fixtures/mxfp4_indexer.Inputs fills force_newest_rows with 1 when present."""
    rows, blocks = 8, 4
    fake_state = SimpleNamespace(
        caps=SimpleNamespace(max_page_table_width=blocks, page_size=64),
        quantize_query=lambda q, q_mxfp4, q_scales: None,
        write_index_keys=lambda k, index_k_cache, slot_mapping: None,
    )
    original = dict(
        q_mxfp4=torch.empty((rows, 32, 64), dtype=torch.uint8),
        q_scales=torch.empty((rows, 32, 4), dtype=torch.uint8),
        query_weights=torch.empty((rows, 32), dtype=torch.float32),
        index_k_cache=torch.empty((blocks, 64 * 68), dtype=torch.uint8),
        page_table=torch.empty((rows, blocks), dtype=torch.int32),
        cache_lengths=torch.empty((rows,), dtype=torch.int32),
        active_width=torch.empty((1,), dtype=torch.int32),
        output_indices=torch.empty((rows, 512), dtype=torch.int32),
        candidate_indices=None,
        candidate_lengths=None,
        candidate_output=None,
        candidate_output_lengths=None,
        force_newest_rows=torch.zeros((rows,), dtype=torch.int32),
    )
    inputs = mxfp4_fixture.Inputs(fake_state, original)
    torch.testing.assert_close(
        inputs.arguments["force_newest_rows"],
        torch.ones((rows,), dtype=torch.int32),
        rtol=0,
        atol=0,
    )


def test_callable_accepts_kwargs_bounded_cache_and_unhashable_fallback():
    """_callable_accepts_kwargs caches on unbound functions without retaining bound instances or failing on unhashable callables."""
    import gc
    import weakref

    class _StateObj:
        def bind(self, *, scratch, force_newest_rows=None):
            return scratch

    mxfp4_indexer._cached_callable_accepts_kwargs.cache_clear()
    inst1 = _StateObj()
    inst2 = _StateObj()
    ref1 = weakref.ref(inst1)
    assert mxfp4_indexer._callable_accepts_kwargs(inst1.bind, ("force_newest_rows",)) is True
    assert mxfp4_indexer._callable_accepts_kwargs(inst2.bind, ("force_newest_rows",)) is True
    info = mxfp4_indexer._cached_callable_accepts_kwargs.cache_info()
    assert info.misses == 1 and info.hits >= 1
    del inst1, inst2
    gc.collect()
    assert ref1() is None

    # Unhashable callable instance falls back to uncached inspection cleanly.
    class _UnhashableCallable:
        __hash__ = None

        def __call__(self, *, output_block_indices=None, output_block_scores=None):
            return None

    unhashable = _UnhashableCallable()
    assert mxfp4_indexer._callable_accepts_kwargs(
        unhashable, ("output_block_indices", "output_block_scores")
    ) is True
    assert mxfp4_indexer._callable_accepts_kwargs(unhashable, ("force_newest_rows",)) is False


def test_live_dsa_dcp_extension_probe_matches_installed_b12x():
    """Unmocked probe verifying live b12x dsa.Caps / dsa.bind / dsa.invocation_from_tensors DCP parameter alignment."""
    has_emit_caps = mxfp4_indexer._dsa_caps_supports_field("emit_block_outputs")
    has_dyn_caps = mxfp4_indexer._dsa_caps_supports_field("dynamic_force_newest")
    bind_params = inspect.signature(mxfp4_indexer.dsa.bind).parameters
    has_block_bind = "output_block_indices" in bind_params and "output_block_scores" in bind_params
    has_dyn_bind = "force_newest_rows" in bind_params

    assert has_emit_caps == has_block_bind
    assert has_dyn_caps == has_dyn_bind
    if has_emit_caps:
        mxfp4_indexer._require_dsa_dcp_extension(
            "emit_block_outputs=True",
            "emit_block_outputs",
            ("output_block_indices", "output_block_scores"),
            check_invocation=True,
        )
    if has_dyn_caps:
        mxfp4_indexer._require_dsa_dcp_extension(
            "dynamic_force_newest=True",
            "dynamic_force_newest",
            ("force_newest_rows",),
            check_invocation=True,
        )


def _b12x_supports_dcp_indexer_hooks() -> bool:
    return (
        mxfp4_indexer._dsa_caps_supports_field("emit_block_outputs")
        and mxfp4_indexer._dsa_caps_supports_field("dynamic_force_newest")
        and mxfp4_indexer._callable_accepts_kwargs(
            mxfp4_indexer.dsa.bind,
            ("output_block_indices", "output_block_scores", "force_newest_rows"),
        )
    )


@pytest.mark.skipif(
    not _RUN_CUDA_TESTS or not torch.cuda.is_available() or not _b12x_supports_dcp_indexer_hooks(),
    reason="requires FLARE_RUN_CUDA_TESTS=1, a CUDA device, and b12x MXFP4 DCP hooks (flashinfer#586)",
)
@torch.no_grad()
def test_mxfp4_dcp_hooks_and_compressed_mla_indexed_override_cuda():
    """End-to-end SM120 GPU verification of MXFP4 DCP hooks and PreparedCompressedMLA indexed= override against real b12x."""
    from b12x.attention._shared.mla.compressed_reference import pack_deepseek_v41_cache_reference
    from hyperflare_recipes.components import compressed_mla
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device).manual_seed(20261217)

    # 1. Real PreparedMXFP4Indexer with emit_block_outputs, dynamic_force_newest, output_scores,
    #    and distinct select_cache through real RecordedPreparationSession.tune() (autotune_effort="default").
    rows, heads, page_size, num_pages = 4, 32, 128, 132
    total_k = num_pages * page_size
    page_bytes = page_size * 68
    query = (torch.randn((rows, heads, 128), dtype=torch.bfloat16, device=device, generator=gen) * 0.2).contiguous()
    weights = (torch.rand((rows, heads), dtype=torch.bfloat16, device=device, generator=gen) + 0.1).contiguous()
    write_cache = torch.zeros((num_pages, page_bytes), dtype=torch.uint8, device=device)
    select_cache = torch.zeros((num_pages, page_bytes), dtype=torch.uint8, device=device)
    override_cache = torch.zeros((num_pages, page_bytes), dtype=torch.uint8, device=device)
    pages = torch.arange(num_pages, dtype=torch.int32, device=device)[None].expand(rows, -1).contiguous()
    lengths = torch.tensor([total_k, 0, total_k - 37, 256], dtype=torch.int32, device=device)
    active = torch.tensor([total_k], dtype=torch.int32, device=device)
    output = torch.empty((rows, 512), dtype=torch.int32, device=device)
    output_scores = torch.empty((rows, 512), dtype=torch.float32, device=device)
    cand_out = torch.empty((rows, 16384), dtype=torch.int32, device=device)
    counts_out = torch.empty((rows,), dtype=torch.int32, device=device)
    blk_idx = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    blk_scores = torch.empty((rows, 2048), dtype=torch.float32, device=device)
    force_newest_rows = torch.tensor([1, 0, 0, 1], dtype=torch.int32, device=device)

    direct_out = torch.empty_like(output)
    direct_scores = torch.empty_like(output_scores)
    direct_cand = torch.empty_like(cand_out)
    direct_cnt = torch.empty_like(counts_out)
    direct_blk_idx = torch.empty_like(blk_idx)
    direct_blk_scores = torch.empty_like(blk_scores)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test-mxfp4-dcp-hooks",
        workload_schema="mxfp4-dcp-hooks",
        numerical_policy="mxfp4",
        autotune_effort="default",
        compile_workers=2,
    ) as session:
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)
        selector_func = mxfp4_indexer.PreparedMXFP4Indexer(
            query,
            weights,
            write_cache,
            pages,
            lengths,
            active,
            output,
            page_size=page_size,
            session=session,
            name="dcp_hier_func",
            workspace=arena,
            mode="decode",
            candidates_out=cand_out,
            counts_out=counts_out,
            select_cache=select_cache,
            output_scores=output_scores,
            emit_block_outputs=True,
            output_block_indices=blk_idx,
            output_block_scores=blk_scores,
            dynamic_force_newest=True,
            force_newest_rows=force_newest_rows,
        ).functional(session=session)
        selector_direct = mxfp4_indexer.PreparedMXFP4Indexer(
            query,
            weights,
            write_cache,
            pages,
            lengths,
            active,
            direct_out,
            page_size=page_size,
            session=session,
            name="dcp_hier_direct",
            workspace=arena,
            mode="decode",
            candidates_out=direct_cand,
            counts_out=direct_cnt,
            select_cache=select_cache,
            output_scores=direct_scores,
            emit_block_outputs=True,
            output_block_indices=direct_blk_idx,
            output_block_scores=direct_blk_scores,
            dynamic_force_newest=True,
            force_newest_rows=force_newest_rows,
        )
        session.tune(show_progress=False)

        assert selector_func.cache is write_cache
        assert selector_func.select_cache is None

        # Populate two distinct MXFP4 key caches via write_keys (writing to write_cache).
        slots = torch.arange(total_k, dtype=torch.int64, device=device)
        keys_a = (torch.randn((total_k, 128), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        keys_b = (torch.randn((total_k, 128), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        selector_func.write_keys(keys_a, slots)
        select_cache.copy_(write_cache)
        selector_func.write_keys(keys_b, slots)
        override_cache.copy_(write_cache)

        # Functional mode with distinct select_cache requires explicit cache= and force_newest_rows=.
        with pytest.raises(ValueError, match="explicit cache="):
            selector_func(query, weights, pages, lengths, active, force_newest_rows=force_newest_rows)

        # Functional 21-arg dispatch against select_cache vs override_cache produces distinct valid outputs.
        out_i_a, out_s_a, c_out_a, c_cnt_a, b_idx_a, b_sc_a = selector_func(
            query,
            weights,
            pages,
            lengths,
            active,
            force_newest_rows=force_newest_rows,
            cache=select_cache,
        )
        out_i_b, out_s_b, _c_out_b, _c_cnt_b, b_idx_b, b_sc_b = selector_func(
            query,
            weights,
            pages,
            lengths,
            active,
            force_newest_rows=force_newest_rows,
            cache=override_cache,
        )
        torch.cuda.synchronize(device)
        assert tuple(out_i_a.shape) == (rows, 512) and out_i_a.dtype == torch.int32
        assert tuple(out_s_a.shape) == (rows, 512) and out_s_a.dtype == torch.float32
        assert tuple(c_out_a.shape) == (rows, 16384) and tuple(c_cnt_a.shape) == (rows,)
        assert tuple(b_idx_a.shape) == (rows, 2048) and b_idx_a.dtype == torch.int32
        assert tuple(b_sc_a.shape) == (rows, 2048) and b_sc_a.dtype == torch.float32
        # Row 1 (length=0) emits all -1 / -inf; active rows emit strictly ascending nonnegative
        # block IDs with +inf newest-block promotion ONLY on rows where force_newest_rows == 1.
        assert bool((b_idx_a[1] == -1).all().item())
        assert bool(torch.isneginf(b_sc_a[1]).all().item())
        assert int(c_cnt_a[1].item()) == 0
        for active_row, expect_newest_posinf in ((0, True), (2, False), (3, True)):
            valid_mask = b_idx_a[active_row] >= 0
            valid_ids = b_idx_a[active_row][valid_mask]
            valid_scores = b_sc_a[active_row][valid_mask]
            assert valid_ids.numel() > 0
            assert bool((valid_ids[1:] > valid_ids[:-1]).all().item())
            if expect_newest_posinf:
                assert bool(torch.isposinf(valid_scores[-1]).item())
                assert bool(torch.isfinite(valid_scores[:-1]).all().item())
            else:
                assert bool(torch.isfinite(valid_scores).all().item())
        assert not torch.equal(b_sc_a[0], b_sc_b[0])

        # Eager (direct) call matches functional call on select_cache across all written outputs.
        _d_out_i, _d_out_s, dc, dcnt, d_blk_idx, d_blk_sc = selector_direct()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(dc, c_out_a, rtol=0, atol=0)
        torch.testing.assert_close(dcnt, c_cnt_a, rtol=0, atol=0)
        torch.testing.assert_close(d_blk_idx, b_idx_a, rtol=0, atol=0)
        torch.testing.assert_close(d_blk_sc, b_sc_a, rtol=0, atol=0)

        # Direct 21-arg flare::mxfp4_index steady-state call allocates ZERO GPU memory.
        packed = torch.empty((rows, heads, 64), dtype=torch.uint8, device=device)
        scales = torch.empty((rows, heads, 4), dtype=torch.uint8, device=device)
        mxfp4_indexer._quantize(query, packed, scales, selector_func.plan.handle)
        (scratch,) = (torch.empty(shape, dtype=dtype, device=device) for shape, dtype in selector_func.scratch_layout)
        mxfp4_indexer._select(
            packed,
            scales,
            weights,
            select_cache,
            pages,
            lengths,
            active,
            output,
            scratch,
            None,
            None,
            cand_out,
            counts_out,
            None,
            selector_func.plan.handle,
            None,
            selector_func.merge_state,
            output_scores,
            blk_idx,
            blk_scores,
            force_newest_rows,
        )
        torch.cuda.synchronize(device)
        before_alloc = torch.cuda.memory_allocated(device)
        before_count = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        mxfp4_indexer._select(
            packed,
            scales,
            weights,
            select_cache,
            pages,
            lengths,
            active,
            output,
            scratch,
            None,
            None,
            cand_out,
            counts_out,
            None,
            selector_func.plan.handle,
            None,
            selector_func.merge_state,
            output_scores,
            blk_idx,
            blk_scores,
            force_newest_rows,
        )
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == before_alloc
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before_count
        torch.testing.assert_close(blk_idx, b_idx_a, rtol=0, atol=0)
        torch.testing.assert_close(blk_scores, b_sc_a, rtol=0, atol=0)

    # 2. Real PreparedCompressedMLA indexed= override (both bound/direct and functional(indexed=None))
    #    running through real b12x mla.run.
    mla_tokens, mla_heads = 4, 24
    win_ps, idx_ps, idx_width, mla_pages = 128, 128, 512, 5
    mla_q = (torch.randn((mla_tokens, mla_heads, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.2).contiguous()
    mla_sink = torch.zeros((mla_heads,), dtype=torch.float32, device=device)
    win_vals = torch.randn((win_ps, 512), device=device, generator=gen).bfloat16()
    mla_window = pack_deepseek_v41_cache_reference(win_vals, page_size=win_ps, cache_kind="swa").contiguous()
    win_indices = torch.arange(win_ps, dtype=torch.int32, device=device)[None].expand(mla_tokens, -1).contiguous()
    win_lengths = torch.full((mla_tokens,), win_ps, dtype=torch.int32, device=device)
    idx_vals_a = torch.randn((mla_pages * idx_ps, 512), device=device, generator=gen).bfloat16()
    idx_vals_b = torch.randn((mla_pages * idx_ps, 512), device=device, generator=gen).bfloat16()
    indexed_a = pack_deepseek_v41_cache_reference(idx_vals_a, page_size=idx_ps, cache_kind="indexed").contiguous()
    indexed_b = pack_deepseek_v41_cache_reference(idx_vals_b, page_size=idx_ps, cache_kind="indexed").contiguous()
    idx_indices = torch.arange(idx_width, dtype=torch.int32, device=device)[None].expand(mla_tokens, -1).contiguous()
    idx_lengths = torch.full((mla_tokens,), 256, dtype=torch.int32, device=device)
    mla_pt = torch.tensor([[1, 2, 3, 4]] * mla_tokens, dtype=torch.int32, device=device)
    mla_out_direct = torch.empty_like(mla_q)
    mla_out_func = torch.empty_like(mla_q)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test-mla-indexed-override",
        workload_schema="mla-indexed-override",
        numerical_policy="checkpoint",
        autotune_effort="off",
        compile_workers=1,
    ) as mla_session:
        mla_arena = ScratchArena(device, overlap=False)
        mla_session.register_scratch(mla_arena)
        mla_direct = compressed_mla.PreparedCompressedMLA(
            mla_q,
            mla_window,
            win_indices,
            win_lengths,
            mla_sink,
            mla_out_direct,
            window_page_size=win_ps,
            mode="decode",
            decode_row_capacity=mla_tokens,
            session=mla_session,
            name="mla_indexed_direct",
            workspace=mla_arena,
            compute_mode="bf16",
            swa_history_present=False,
            indexed=indexed_a,
            indexed_indices=idx_indices,
            indexed_lengths=idx_lengths,
            page_table=mla_pt,
            indexed_page_size=idx_ps,
        )
        mla_func = compressed_mla.PreparedCompressedMLA(
            mla_q,
            mla_window,
            win_indices,
            win_lengths,
            mla_sink,
            mla_out_func,
            window_page_size=win_ps,
            mode="decode",
            decode_row_capacity=mla_tokens,
            session=mla_session,
            name="mla_indexed_func",
            workspace=mla_arena,
            compute_mode="bf16",
            swa_history_present=False,
            indexed=indexed_a,
            indexed_indices=idx_indices,
            indexed_lengths=idx_lengths,
            page_table=mla_pt,
            indexed_page_size=idx_ps,
        ).functional(session=mla_session, indexed=None)
        mla_session.tune(show_progress=False)

        assert mla_direct.indexed is indexed_a
        assert mla_func.indexed is None

        out_direct_a = mla_direct().clone()
        out_direct_b = mla_direct(indexed=indexed_b).clone()
        assert mla_direct.indexed is indexed_a
        out_direct_a_again = mla_direct().clone()
        out_func_a = mla_func(
            mla_q,
            win_indices,
            win_lengths,
            indexed=indexed_a,
            indexed_indices=idx_indices,
            indexed_lengths=idx_lengths,
            page_table=mla_pt,
        )
        out_func_b = mla_func(
            mla_q,
            win_indices,
            win_lengths,
            indexed=indexed_b,
            indexed_indices=idx_indices,
            indexed_lengths=idx_lengths,
            page_table=mla_pt,
        )
        torch.cuda.synchronize(device)
        assert not torch.equal(out_direct_a, out_direct_b)
        torch.testing.assert_close(out_direct_a_again, out_direct_a, rtol=0, atol=0)
        torch.testing.assert_close(out_func_a, out_direct_a, rtol=0, atol=0)
        torch.testing.assert_close(out_func_b, out_direct_b, rtol=0, atol=0)



