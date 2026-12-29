# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for grouped planar-FP8 decode request_ids support in sparse indexers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from b12x.attention import dsa_indexer
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components import indexer as indexer_mod
from hyperflare_recipes.components.indexer import PreparedSparseIndexer, supports_fp8_request_ids
from hyperflare_recipes.fixtures import indexer as indexer_fixtures
from hyperflare_recipes.recipes.mistral5 import attention as mistral5_attn
from hyperflare_recipes.recipes.mistral5.attention import (
    DSAIndexerScratch,
    PreparedDSAIndexer,
    SparseMQAMetadata,
)
from hyperflare_recipes.recipes.mistral5.config import DSAConfig
from hyperflare_recipes.recipes.mistral5.weights import DSAIndexerWeights


def _reference_grouped_predicate(
    *,
    num_heads: int,
    head_dim: int,
    page_size: int,
    topk: int,
    has_request_ids: bool,
    score_mode: str = "dsa",
    output_physical_slots: bool = False,
    k_cache_row_stride: int | None = None,
    k_cache_alignment: int | None = None,
    q_fp8_alignment: int | None = None,
) -> bool:
    if k_cache_row_stride is not None and int(k_cache_row_stride) % 16 != 0:
        return False
    if k_cache_alignment is not None and int(k_cache_alignment) < 16:
        return False
    if q_fp8_alignment is not None and int(q_fp8_alignment) < 16:
        return False
    return (
        bool(has_request_ids)
        and str(score_mode) == "dsa"
        and not bool(output_physical_slots)
        and int(head_dim) == 128
        and int(page_size) == 64
        and 0 < int(num_heads) <= 14
        and 0 < int(topk) <= 2048
    )


def test_supports_fp8_request_ids_eligibility_matrix(monkeypatch) -> None:
    valid_caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=32,
        max_page_table_width=64,
        topk=2048,
        mode="decode",
        page_size=64,
        cache_format="fp8",
    )
    h32_caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=32,
        max_page_table_width=64,
        topk=2048,
        mode="decode",
        page_size=64,
        cache_format="fp8",
    )
    prefill_caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=32,
        max_page_table_width=64,
        topk=2048,
        mode="prefill",
        page_size=64,
        cache_format="fp8",
    )
    physical_caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=32,
        max_page_table_width=64,
        topk=2048,
        mode="decode",
        page_size=64,
        output_index_space="physical",
        cache_format="fp8",
    )
    fused_caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=32,
        max_page_table_width=64,
        topk=2048,
        mode="decode",
        page_size=64,
        route="paged_fused",
        cache_format="fp8",
    )

    q = torch.empty((32, 4, 128), dtype=torch.float8_e4m3fn)
    k_cache = torch.empty((8, 64 * 128 + 64 * 4), dtype=torch.uint8)

    # Unmocked probe against the installed b12x package.
    installed_available = indexer_mod._b12x_fp8_grouped_decode_predicate() is not None
    assert supports_fp8_request_ids(valid_caps, query=q, cache=k_cache) is installed_available
    assert supports_fp8_request_ids(h32_caps, query=q, cache=k_cache) is False
    assert supports_fp8_request_ids(prefill_caps, query=q, cache=k_cache) is False
    assert supports_fp8_request_ids(physical_caps, query=q, cache=k_cache) is False
    assert supports_fp8_request_ids(valid_caps, query=q, cache=k_cache, shared_page_table=True) is False

    # When b12x lacks fp8_grouped_decode, every plan returns False.
    monkeypatch.setattr(indexer_mod, "_b12x_fp8_grouped_decode_predicate", lambda: None)
    assert supports_fp8_request_ids(valid_caps, query=q, cache=k_cache) is False

    # With grouped decode support present, check every caps/ABI boundary.
    monkeypatch.setattr(indexer_mod, "_b12x_fp8_grouped_decode_predicate", lambda: _reference_grouped_predicate)
    assert supports_fp8_request_ids(valid_caps, query=q, cache=k_cache) is True
    assert supports_fp8_request_ids(valid_caps, query=q, cache=k_cache, shared_page_table=True) is False
    assert supports_fp8_request_ids(h32_caps, query=q, cache=k_cache) is False
    assert supports_fp8_request_ids(prefill_caps, query=q, cache=k_cache) is False
    assert supports_fp8_request_ids(physical_caps, query=q, cache=k_cache) is False
    assert supports_fp8_request_ids(fused_caps, query=q, cache=k_cache) is False

    # Misaligned K-cache row stride (not divisible by 16) must be rejected.
    odd_k = torch.empty((8, 64 * 128 + 64 * 4 + 4), dtype=torch.uint8)
    assert supports_fp8_request_ids(valid_caps, query=q, cache=odd_k) is False

    # Caps stubs omitting optional attributes (route, output_index_space, score_mode,
    # cache_format, mode) must resolve defensive defaults cleanly.
    minimal_caps = SimpleNamespace(num_q_heads=4, page_size=64, topk=2048)
    assert supports_fp8_request_ids(minimal_caps, query=q, cache=k_cache) is True
    bad_space_caps = SimpleNamespace(
        num_q_heads=4, page_size=64, topk=2048, output_index_space="physical"
    )
    assert supports_fp8_request_ids(bad_space_caps, query=q, cache=k_cache) is False
    bad_score_caps = SimpleNamespace(
        num_q_heads=4, page_size=64, topk=2048, score_mode="unsupported"
    )
    assert supports_fp8_request_ids(bad_score_caps, query=q, cache=k_cache) is False


def test_prepared_sparse_indexer_fails_fast_when_b12x_lacks_fp8_request_ids(monkeypatch) -> None:
    monkeypatch.setattr(indexer_mod, "_b12x_fp8_grouped_decode_predicate", lambda: None)
    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=8,
        max_page_table_width=16,
        topk=512,
        mode="decode",
        page_size=64,
        cache_format="fp8",
    )
    with pytest.raises(RuntimeError, match="grouped planar-FP8 decode"):
        PreparedSparseIndexer(
            torch.empty((8, 4, 128), dtype=torch.float8_e4m3fn),
            torch.empty((8, 4), dtype=torch.float32),
            torch.empty((4, 64 * 128 + 64 * 4), dtype=torch.uint8),
            torch.zeros((2, 16), dtype=torch.int32),
            torch.zeros((8,), dtype=torch.int32),
            None,
            torch.empty((8, 512), dtype=torch.int32),
            caps=caps,
            session=SimpleNamespace(),
            name="test.select",
            workspace=None,
            request_ids=torch.zeros((8,), dtype=torch.int32),
        )


def test_prepared_sparse_indexer_validates_request_ids_and_caps_before_planning(monkeypatch) -> None:
    monkeypatch.setattr(indexer_mod, "_b12x_fp8_grouped_decode_predicate", lambda: _reference_grouped_predicate)
    plan_called = False

    def _fail_if_called(*args, **kwargs):
        nonlocal plan_called
        plan_called = True
        raise AssertionError("dsa_indexer.plan should not be called on invalid request_ids inputs")

    monkeypatch.setattr(indexer_mod.dsa_indexer, "plan", _fail_if_called)
    monkeypatch.setattr(indexer_mod.dsa_indexer, "invocation_from_tensors", _fail_if_called)

    valid_caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=8,
        max_page_table_width=16,
        topk=512,
        mode="decode",
        page_size=64,
        cache_format="fp8",
    )
    query = torch.empty((8, 4, 128), dtype=torch.float8_e4m3fn)
    weights = torch.empty((8, 4), dtype=torch.float32)
    cache = torch.empty((4, 64 * 128 + 64 * 4), dtype=torch.uint8)
    page_table = torch.zeros((2, 16), dtype=torch.int32)
    lengths = torch.zeros((8,), dtype=torch.int32)
    output = torch.empty((8, 512), dtype=torch.int32)
    valid_req_ids = torch.zeros((8,), dtype=torch.int32)

    # Non-2D page_table rejected.
    with pytest.raises(ValueError, match="non-empty 2D page_table"):
        PreparedSparseIndexer(
            query, weights, cache, torch.zeros((16,), dtype=torch.int32), lengths, None, output,
            caps=valid_caps, session=SimpleNamespace(), name="bad_pt", workspace=None, request_ids=valid_req_ids,
        )

    # Non-1D, wrong-length, wrong-dtype, and non-contiguous request_ids rejected.
    bad_req_ids_cases = (
        torch.zeros((2, 4), dtype=torch.int32),
        torch.zeros((4,), dtype=torch.int32),
        torch.zeros((8,), dtype=torch.int64),
        torch.zeros((16,), dtype=torch.int32)[::2],
    )
    for bad_req_ids in bad_req_ids_cases:
        with pytest.raises(ValueError, match="contiguous int32"):
            PreparedSparseIndexer(
                query, weights, cache, page_table, lengths, None, output,
                caps=valid_caps, session=SimpleNamespace(), name="bad_rid", workspace=None, request_ids=bad_req_ids,
            )

    # Broadcast shared page_table (stride(0) == 0) rejected on FP8 request_ids.
    shared_pt = torch.zeros((1, 16), dtype=torch.int32).expand(8, 16)
    with pytest.raises(ValueError, match="eligible FP8 grouped decode plan"):
        PreparedSparseIndexer(
            query, weights, cache, shared_pt, lengths, None, output,
            caps=valid_caps, session=SimpleNamespace(), name="shared_pt", workspace=None, request_ids=valid_req_ids,
        )

    # Ineligible FP8 caps (prefill, >14 heads, physical index space, pinned route) rejected.
    for bad_caps in (
        dsa_indexer.Caps(device="cpu", num_q_heads=4, max_q_rows=8, max_page_table_width=16, topk=512, mode="prefill", page_size=64, cache_format="fp8"),
        dsa_indexer.Caps(device="cpu", num_q_heads=32, max_q_rows=8, max_page_table_width=16, topk=512, mode="decode", page_size=64, cache_format="fp8"),
        dsa_indexer.Caps(device="cpu", num_q_heads=4, max_q_rows=8, max_page_table_width=16, topk=512, mode="decode", page_size=64, output_index_space="physical", cache_format="fp8"),
        dsa_indexer.Caps(device="cpu", num_q_heads=4, max_q_rows=8, max_page_table_width=16, topk=512, mode="decode", page_size=64, route="paged_fused", cache_format="fp8"),
    ):
        with pytest.raises(ValueError, match="eligible FP8 grouped decode plan"):
            PreparedSparseIndexer(
                query, weights, cache, page_table, lengths, None, output,
                caps=bad_caps, session=SimpleNamespace(), name="bad_caps", workspace=None, request_ids=valid_req_ids,
            )

    assert plan_called is False


def test_prepared_sparse_indexer_request_ids_forwarding_and_functional_contract(monkeypatch) -> None:
    monkeypatch.setattr(indexer_mod, "_b12x_fp8_grouped_decode_predicate", lambda: _reference_grouped_predicate)

    recorded: dict[str, list] = {
        "inv": [],
        "state_bind": [],
        "dsa_bind": [],
        "dsa_run": [],
        "finalizers": [],
        "requests": [],
    }

    class _FakePlan:
        def __init__(self, handle: int) -> None:
            self.handle = handle

        def request(self, *, name, prepare_call, benchmark_call):
            return SimpleNamespace(name=name, prepare_call=prepare_call, benchmark_call=benchmark_call)

        def scratch_specs(self):
            return (SimpleNamespace(name="indexer_scratch", shape=(128,), dtype=torch.uint8),)

    class _FakeState:
        layout = SimpleNamespace(
            caps=SimpleNamespace(num_q_heads=4, shared_page_table=False, output_physical_slots=False),
            scratch_specs=lambda: (SimpleNamespace(name="indexer_scratch", shape=(128,), dtype=torch.uint8),),
        )

        def bind(self, **kwargs):
            recorded["state_bind"].append(kwargs)
            return SimpleNamespace(kwargs=kwargs)

        def run(self, runtime, **kwargs):
            return kwargs["output_indices"]

    fake_plans: dict[int, _FakePlan] = {}

    def _fake_inv(caps, **tensors):
        recorded["inv"].append(dict(tensors))
        return {"operands": dict(tensors)}

    def _fake_plan(caps, *, invocation):
        handle = 100 + len(fake_plans)
        plan = _FakePlan(handle)
        fake_plans[handle] = plan
        return plan

    def _fake_bind(plan, **kwargs):
        recorded["dsa_bind"].append((plan.handle, dict(kwargs)))
        return SimpleNamespace(plan=plan, kwargs=kwargs)

    def _fake_run(binding):
        recorded["dsa_run"].append(binding.plan.handle)
        return binding.kwargs["output_indices"]

    monkeypatch.setattr(indexer_mod.dsa_indexer, "invocation_from_tensors", _fake_inv)
    monkeypatch.setattr(indexer_mod.dsa_indexer, "plan", _fake_plan)
    monkeypatch.setattr(indexer_mod.dsa_indexer, "bind", _fake_bind)
    monkeypatch.setattr(indexer_mod.dsa_indexer, "run", _fake_run)
    monkeypatch.setattr(indexer_mod, "plan_from_handle", lambda h: fake_plans[h])
    monkeypatch.setattr(indexer_mod, "planned_scratch", lambda specs, ws: torch.empty((128,), dtype=torch.uint8))
    monkeypatch.setattr(indexer_mod, "declare", lambda session, reqs: recorded["requests"].extend(reqs))
    monkeypatch.setattr(
        indexer_mod,
        "register_finalizer",
        lambda session, fn, workspace=None: recorded["finalizers"].append(fn),
    )

    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=8,
        max_page_table_width=16,
        topk=512,
        mode="decode",
        page_size=64,
        cache_format="fp8",
    )
    query = torch.empty((8, 4, 128), dtype=torch.float8_e4m3fn)
    weights = torch.empty((8, 4), dtype=torch.float32)
    cache = torch.empty((4, 64 * 128 + 64 * 4), dtype=torch.uint8)
    cache2 = torch.empty((6, 64 * 128 + 64 * 4), dtype=torch.uint8)
    page_table = torch.zeros((2, 16), dtype=torch.int32)
    lengths = torch.zeros((8,), dtype=torch.int32)
    output = torch.empty((8, 512), dtype=torch.int32)
    req_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32)

    # 1. Bound mode with request_ids: forwarded to invocation, prepare_call, finalize, and rebind_cache.
    op_grp = PreparedSparseIndexer(
        query, weights, cache, page_table, lengths, None, output,
        caps=caps, session=SimpleNamespace(), name="grp", workspace=None, request_ids=req_ids,
    )
    assert "request_ids" in op_grp.inputs and op_grp.inputs["request_ids"] is req_ids
    assert recorded["inv"][-1]["request_ids"] is req_ids

    prep_call = recorded["requests"][-1].prepare_call(_FakeState())
    assert recorded["state_bind"][-1]["request_ids"] is req_ids
    prep_call.run()

    recorded["finalizers"][-1]()
    assert recorded["dsa_bind"][-1][1]["request_ids"] is req_ids

    op_grp.rebind_cache(cache2)
    assert recorded["dsa_bind"][-1][1]["index_k_cache"] is cache2
    assert recorded["dsa_bind"][-1][1]["request_ids"] is req_ids

    # 2. Functional mode with request_ids: validates presence and forwards through flare::sparse_indexer.
    op_grp.functional(session=SimpleNamespace())
    recorded["finalizers"][-1]()
    with pytest.raises(ValueError, match="request_ids presence"):
        op_grp(query, weights, page_table, lengths, None)
    out = op_grp(query, weights, page_table, lengths, None, request_ids=req_ids)
    assert out.shape == (8, 512)
    assert recorded["dsa_bind"][-1][1]["request_ids"] is req_ids

    # 3. Default request_ids=None: omits request_ids key everywhere and rejects unexpected request_ids.
    op_base = PreparedSparseIndexer(
        query, weights, cache, torch.zeros((8, 16), dtype=torch.int32), lengths, None, output,
        caps=caps, session=SimpleNamespace(), name="base", workspace=None,
    )
    assert "request_ids" not in op_base.inputs
    assert "request_ids" not in recorded["inv"][-1]
    recorded["requests"][-1].prepare_call(_FakeState())
    assert "request_ids" not in recorded["state_bind"][-1]
    recorded["finalizers"][-1]()
    assert "request_ids" not in recorded["dsa_bind"][-1][1]

    op_base.functional(session=SimpleNamespace())
    recorded["finalizers"][-1]()
    with pytest.raises(ValueError, match="request_ids presence"):
        op_base(query, weights, page_table, lengths, None, request_ids=req_ids)
    out_base = op_base(query, weights, torch.zeros((8, 16), dtype=torch.int32), lengths, None)
    assert out_base.shape == (8, 512)
    assert "request_ids" not in recorded["dsa_bind"][-1][1]


def test_sparse_indexer_custom_op_fake_tensor_tracing() -> None:
    with FakeTensorMode():
        q = torch.empty((8, 4, 128), dtype=torch.float8_e4m3fn)
        w = torch.empty((8, 4), dtype=torch.float32)
        cache = torch.empty((4, 64 * 128 + 64 * 4), dtype=torch.uint8)
        pages = torch.empty((2, 16), dtype=torch.int32)
        lengths = torch.empty((8,), dtype=torch.int32)
        output = torch.empty((8, 512), dtype=torch.int32)
        scores = torch.empty((8, 512), dtype=torch.float32)
        scratch = torch.empty((256,), dtype=torch.uint8)
        req_ids = torch.empty((8,), dtype=torch.int32)

        torch.ops.flare.sparse_indexer(q, w, cache, pages, lengths, None, output, scores, scratch, 0)
        torch.ops.flare.sparse_indexer(q, w, cache, pages, lengths, None, output, None, scratch, 0, None)
        torch.ops.flare.sparse_indexer(q, w, cache, pages, lengths, None, output, scores, scratch, 0, req_ids)


def test_indexer_benchmark_inputs_initializes_request_ids_in_bounds() -> None:
    base_args = {
        "q_fp8": torch.empty((32, 4, 128), dtype=torch.float8_e4m3fn),
        "query_weights": torch.empty((32, 4), dtype=torch.float32),
        "index_k_cache": torch.empty((2, 64 * 128 + 64 * 4), dtype=torch.uint8),
        "page_table": torch.empty((4, 8), dtype=torch.int32),
        "cache_lengths": torch.empty((32,), dtype=torch.int32),
        "active_width": torch.empty((1,), dtype=torch.int32),
        "output_indices": torch.empty((32, 512), dtype=torch.int32),
        "output_scores": None,
        "request_ids": torch.empty((32,), dtype=torch.int32),
    }
    bench = indexer_fixtures.IndexerBenchmarkInputs(base_args)
    expected = torch.tensor([0] * 8 + [1] * 8 + [2] * 8 + [3] * 8, dtype=torch.int32)
    assert torch.equal(bench.arguments["request_ids"], expected)
    assert int(bench.arguments["request_ids"].min().item()) == 0
    assert int(bench.arguments["request_ids"].max().item()) == 3
    # Under default 96 MiB cap, 4 requests x 8 pages = 32 pages allocates fully disjoint per-request pages.
    assert bench.arguments["index_k_cache"].shape == (32, 64 * 128 + 64 * 4)
    assert torch.equal(bench.arguments["page_table"][:, 0], torch.tensor([0, 8, 16, 24], dtype=torch.int32))
    assert int(bench.arguments["page_table"].max().item()) == 31

    # When num_requests * pages exceeds max_cache_bytes, pool_pages stays bounded and rotates per-request offsets.
    page_bytes = 64 * 128 + 64 * 4
    bounded = indexer_fixtures.IndexerBenchmarkInputs(base_args, max_cache_bytes=12 * page_bytes)
    assert bounded.arguments["index_k_cache"].shape[0] == 12
    assert bounded.arguments["index_k_cache"].untyped_storage().nbytes() <= 12 * page_bytes
    assert torch.equal(bounded.arguments["page_table"][:, 0], torch.tensor([0, 3, 6, 9], dtype=torch.int32))
    assert int(bounded.arguments["page_table"].min().item()) == 0
    assert int(bounded.arguments["page_table"].max().item()) < 12

    # When a single request already exceeds max_cache_bytes (e.g. 1M context), pool_pages clamps to pages and still rotates.
    clamped = indexer_fixtures.IndexerBenchmarkInputs(base_args, max_cache_bytes=4 * page_bytes)
    assert clamped.arguments["index_k_cache"].shape[0] == 8
    assert torch.equal(clamped.arguments["page_table"][:, 0], torch.tensor([0, 2, 4, 6], dtype=torch.int32))
    assert int(clamped.arguments["page_table"].max().item()) < 8

    seen: list[dict] = []

    class _FakeState:
        layout = SimpleNamespace(
            caps=SimpleNamespace(num_q_heads=4, shared_page_table=False, output_physical_slots=False),
        )

        def bind(self, **kwargs):
            seen.append(kwargs)
            return kwargs

    indexer_fixtures.bind(_FakeState(), bench.arguments, torch.empty((64,), dtype=torch.uint8))
    assert seen[-1]["request_ids"] is bench.arguments["request_ids"]

    no_req_args = {k: v for k, v in base_args.items() if k != "request_ids"}
    bench_no_req = indexer_fixtures.IndexerBenchmarkInputs(no_req_args)
    assert "request_ids" not in bench_no_req.arguments
    indexer_fixtures.bind(_FakeState(), bench_no_req.arguments, torch.empty((64,), dtype=torch.uint8))
    assert "request_ids" not in seen[-1]


def test_mistral5_prepared_dsa_indexer_selects_grouped_only_for_multiquery_decode(monkeypatch) -> None:
    calls: list[dict] = []
    functional_calls: list[dict] = []

    class _FakeProj:
        def __init__(self, source, weight, output, **kwargs):
            self.output = output

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return torch.zeros((x.shape[0], self.output.shape[1]), dtype=self.output.dtype, device=x.device)

    class _FakeSparseIndexer:
        def __init__(self, q, w, cache, page_table, lengths, active_width, output, *,
                     caps, session, name, workspace, scores=None, request_ids=None):
            calls.append({
                "name": name,
                "caps": caps,
                "page_table": page_table,
                "request_ids": request_ids,
            })

        def functional(self, *, session):
            return self

        def __call__(self, q=None, w=None, page_table=None, lengths=None, active_width=None, *,
                     cache=None, request_ids=None):
            functional_calls.append({"page_table": page_table, "request_ids": request_ids})
            return torch.zeros((q.shape[0], 512), dtype=torch.int32)

    monkeypatch.setattr(mistral5_attn, "UnquantizedProjection", _FakeProj)
    monkeypatch.setattr(mistral5_attn, "PreparedSparseIndexer", _FakeSparseIndexer)
    monkeypatch.setattr(mistral5_attn, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=object()))
    monkeypatch.setattr(mistral5_attn, "launch_triton", lambda *a, **kw: None)

    hidden = 128
    dsa_cfg = DSAConfig(
        topk=512,
        n_heads=4,
        head_dim=128,
        rope_head_dim=64,
        match_nope=False,
        ssmax_scaling=False,
        norm_eps=1e-5,
        sharing=None,
        fp8_indexer=True,
        fp8_kv_cache=True,
    )
    weights = DSAIndexerWeights(
        q_input_norm_weight=torch.ones((hidden,), dtype=torch.bfloat16),
        q_input_norm_bias=torch.zeros((hidden,), dtype=torch.bfloat16),
        wq_b=torch.zeros((dsa_cfg.n_heads * dsa_cfg.head_dim, hidden), dtype=torch.bfloat16),
        wk_weights_proj=torch.zeros((dsa_cfg.head_dim + dsa_cfg.n_heads, hidden), dtype=torch.bfloat16),
        k_norm_weight=torch.ones((dsa_cfg.head_dim,), dtype=torch.bfloat16),
        k_norm_bias=torch.zeros((dsa_cfg.head_dim,), dtype=torch.bfloat16),
        head_dim=dsa_cfg.head_dim,
        n_heads=dsa_cfg.n_heads,
    )
    index_k_cache = torch.empty((4, 64 * 128 + 64 * 4), dtype=torch.uint8)
    session = SimpleNamespace()

    def _build(
        tokens: int,
        max_seqs: int,
        *,
        mode: str,
        shared: bool,
        supported: bool,
        name: str,
        max_pages: int = 512,
    ):
        monkeypatch.setattr(mistral5_attn, "supports_fp8_request_ids", lambda *a, **kw: supported)
        source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
        scratch = DSAIndexerScratch.allocate(tokens, hidden, dsa_cfg, "cpu")
        meta = SparseMQAMetadata.allocate(tokens, max_seqs, max_pages, "cpu", shared_page_table=shared)
        op = PreparedDSAIndexer(
            weights, dsa_cfg, source, scratch, index_k_cache, meta,
            mode=mode, session=session, name=name, workspace=None,
        )
        return op, meta, source

    # 1. Small/mid-batch multi-query verify (B < 16): stays on token_page_table with request_ids=None.
    for small_b, small_tokens in ((1, 8), (2, 8), (4, 16), (6, 24), (8, 32)):
        op_small, meta_small, src_small = _build(
            small_tokens, small_b, mode="decode", shared=False, supported=True, name=f"verify_b{small_b}"
        )
        assert op_small._use_grouped_request_ids is False
        assert calls[-1]["page_table"] is meta_small.token_page_table
        assert calls[-1]["request_ids"] is None
        op_small.functional(session=session)
        op_small(src_small)
        assert functional_calls[-1]["page_table"] is meta_small.token_page_table
        assert functional_calls[-1]["request_ids"] is None

    # 1b. Short-context B=16 plan (max_pages=256 -> 16384 < 32768): stays on token_page_table.
    op_short_ctx, meta_short_ctx, _ = _build(
        32, 16, mode="decode", shared=False, supported=True, name="verify_b16_short_ctx", max_pages=256
    )
    assert op_short_ctx._use_grouped_request_ids is False
    assert calls[-1]["page_table"] is meta_short_ctx.token_page_table
    assert calls[-1]["request_ids"] is None

    # 1c. Large-batch long-context multi-query verify (B >= 16, tokens > B, max_kv_tokens >= 32768):
    # activates grouped request_ids.
    op_verify, meta_verify, src_verify = _build(
        32, 16, mode="decode", shared=False, supported=True, name="verify_b16", max_pages=512
    )
    assert op_verify._use_grouped_request_ids is True
    assert calls[-1]["page_table"] is meta_verify.page_table
    assert calls[-1]["request_ids"] is meta_verify.request_ids

    op_verify_b32, meta_verify_b32, _ = _build(
        64, 32, mode="decode", shared=False, supported=True, name="verify_b32", max_pages=512
    )
    assert op_verify_b32._use_grouped_request_ids is True
    assert calls[-1]["page_table"] is meta_verify_b32.page_table
    assert calls[-1]["request_ids"] is meta_verify_b32.request_ids

    # Functional override metadata must also forward meta2.page_table and meta2.request_ids.
    op_verify.functional(session=session)
    meta_verify_2 = SparseMQAMetadata.allocate(32, 16, 512, "cpu", shared_page_table=False)
    op_verify(src_verify, metadata=meta_verify_2)
    assert functional_calls[-1]["page_table"] is meta_verify_2.page_table
    assert functional_calls[-1]["request_ids"] is meta_verify_2.request_ids

    # Incompatible metadata overrides on a grouped PreparedDSAIndexer must raise before dispatching.
    calls_before_reject = len(functional_calls)
    meta_shared_bad = SparseMQAMetadata.allocate(32, 1, 512, "cpu", shared_page_table=True)
    with pytest.raises(ValueError, match="unshared page_table"):
        op_verify(src_verify, metadata=meta_shared_bad)
    meta_width_bad = SparseMQAMetadata.allocate(32, 16, 1024, "cpu", shared_page_table=False)
    with pytest.raises(ValueError, match=r"shape \(16, 512\)"):
        op_verify(src_verify, metadata=meta_width_bad)
    meta_rows_bad = SparseMQAMetadata.allocate(32, 8, 512, "cpu", shared_page_table=False)
    with pytest.raises(ValueError, match=r"page_table=\(8, 512\)"):
        op_verify(src_verify, metadata=meta_rows_bad)
    meta_req_ids_bad = SparseMQAMetadata.allocate(32, 16, 512, "cpu", shared_page_table=False)
    meta_req_ids_bad = SimpleNamespace(
        shared_page_table=False,
        page_table=meta_req_ids_bad.page_table,
        token_page_table=meta_req_ids_bad.token_page_table,
        request_ids=torch.zeros((16,), dtype=torch.int32),
        positions=meta_req_ids_bad.positions,
        slots=meta_req_ids_bad.slots,
        cache_lengths=meta_req_ids_bad.cache_lengths,
        active_width=meta_req_ids_bad.active_width,
    )
    with pytest.raises(ValueError, match=r"request_ids=\(16,\)"):
        op_verify(src_verify, metadata=meta_req_ids_bad)
    assert len(functional_calls) == calls_before_reject

    # 2. Single-query decode (tokens=16 == max_seqs=16): stays on token_page_table (no W=1 regression).
    op_dec, meta_dec, _ = _build(16, 16, mode="decode", shared=False, supported=True, name="decode")
    assert op_dec._use_grouped_request_ids is False
    assert calls[-1]["page_table"] is meta_dec.token_page_table
    assert calls[-1]["request_ids"] is None

    # 3. Prefill (shared_page_table=True): stays on token_page_table without request_ids.
    op_pre, meta_pre, _ = _build(32, 1, mode="prefill", shared=True, supported=True, name="prefill")
    assert op_pre._use_grouped_request_ids is False
    assert calls[-1]["page_table"] is meta_pre.token_page_table
    assert calls[-1]["request_ids"] is None

    # 3b. Non-shared prefill (packed/mixed prefill: mode="prefill", shared=False, tokens > max_seqs):
    # stays on token_page_table without request_ids in both bound and functional modes.
    op_packed, meta_packed, src_packed = _build(
        64, 16, mode="prefill", shared=False, supported=True, name="packed_prefill"
    )
    assert op_packed._use_grouped_request_ids is False
    assert calls[-1]["page_table"] is meta_packed.token_page_table
    assert calls[-1]["request_ids"] is None
    op_packed.functional(session=session)
    op_packed(src_packed)
    assert functional_calls[-1]["page_table"] is meta_packed.token_page_table
    assert functional_calls[-1]["request_ids"] is None

    # 4. Large-batch multi-query verify when b12x lacks grouped support: clean fallback.
    op_fallback, meta_fallback, src_fb = _build(32, 16, mode="decode", shared=False, supported=False, name="fallback")
    assert op_fallback._use_grouped_request_ids is False
    assert calls[-1]["page_table"] is meta_fallback.token_page_table
    assert calls[-1]["request_ids"] is None
    op_fallback.functional(session=session)
    op_fallback(src_fb)
    assert functional_calls[-1]["page_table"] is meta_fallback.token_page_table
    assert functional_calls[-1]["request_ids"] is None


def test_mistral5_prepared_dsa_indexer_grouped_dcp_contract(monkeypatch) -> None:
    """Grouped multi-query decode with DCP forwards both scores and request_ids in bound and functional modes."""
    init_calls: list[dict] = []
    bound_runs: list[str] = []
    functional_runs: list[dict] = []
    pack_calls: list[dict] = []
    gather_calls: list[dict] = []
    merge_calls: list[dict] = []

    class _FakeProj:
        def __init__(self, source, weight, output, **kwargs):
            self.output = output

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return torch.zeros((x.shape[0], self.output.shape[1]), dtype=self.output.dtype, device=x.device)

    class _FakeSparseIndexer:
        def __init__(
            self,
            q,
            w,
            cache,
            page_table,
            lengths,
            active_width,
            output,
            *,
            caps,
            session,
            name,
            workspace,
            scores=None,
            request_ids=None,
        ):
            self.output = output
            self.scores = scores
            self._functional = False
            self._topk = int(caps.topk)
            init_calls.append({
                "name": name,
                "page_table": page_table,
                "scores": scores,
                "request_ids": request_ids,
            })

        def functional(self, *, session):
            self._functional = True
            return self

        def __call__(
            self,
            q=None,
            w=None,
            page_table=None,
            lengths=None,
            active_width=None,
            *,
            cache=None,
            request_ids=None,
        ):
            if not self._functional:
                assert q is None and page_table is None and request_ids is None
                bound_runs.append("bound")
                self.output.fill_(11)
                assert self.scores is not None
                self.scores.fill_(1.5)
                return None
            functional_runs.append({"page_table": page_table, "request_ids": request_ids})
            local_selected = torch.full((q.shape[0], self._topk), 23, dtype=torch.int32, device=q.device)
            local_scores = torch.full((q.shape[0], self._topk), 2.5, dtype=torch.float32, device=q.device)
            return local_selected, local_scores

    class _FakeAllGather:
        def __init__(self, source, output, *, runtime, session, coordinator, name, has_gate=False):
            self.output = output
            self.gated = False
            self._functional = False
            self._world = int(output.shape[1] // source.shape[1])

        def functional(self, *, session):
            self._functional = True
            return self

        def __call__(self, x, *, gate=None):
            gather_calls.append({"functional": self._functional, "shape": tuple(x.shape), "gate": gate})
            if not self._functional:
                return None
            return torch.zeros((x.shape[0], x.shape[1] * self._world), dtype=x.dtype, device=x.device)

    def _fake_pack_scores(selected, scores, lengths, packed, *, gate=None, compiled=None, options=None):
        pack_calls.append({"selected": selected, "scores": scores, "lengths": lengths, "packed": packed})
        packed.copy_(scores)

    def _fake_merge_owned_topk(gathered, local_selected, lengths, output, shards, *, gate=None, compiled=None, options=None):
        merge_calls.append({
            "gathered_shape": tuple(gathered.shape),
            "local_selected": local_selected,
            "lengths": lengths,
            "output": output,
            "shards": shards,
        })
        output.fill_(77)

    monkeypatch.setattr(mistral5_attn, "UnquantizedProjection", _FakeProj)
    monkeypatch.setattr(mistral5_attn, "PreparedSparseIndexer", _FakeSparseIndexer)
    monkeypatch.setattr(mistral5_attn, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(mistral5_attn, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=object()))
    monkeypatch.setattr(mistral5_attn, "launch_triton", lambda *a, **kw: None)
    monkeypatch.setattr(mistral5_attn, "prepare_pack_scores", lambda *a, **kw: (object(), {}))
    monkeypatch.setattr(mistral5_attn, "prepare_merge_owned_topk", lambda *a, **kw: (object(), {}))
    monkeypatch.setattr(mistral5_attn, "pack_scores", _fake_pack_scores)
    monkeypatch.setattr(mistral5_attn, "merge_owned_topk", _fake_merge_owned_topk)
    monkeypatch.setattr(mistral5_attn, "supports_fp8_request_ids", lambda *a, **kw: True)

    hidden = 128
    tokens = 32
    max_seqs = 16
    max_pages = 512
    world = 2
    dsa_cfg = DSAConfig(
        topk=512,
        n_heads=4,
        head_dim=128,
        rope_head_dim=64,
        match_nope=False,
        ssmax_scaling=False,
        norm_eps=1e-5,
        sharing=None,
        fp8_indexer=True,
        fp8_kv_cache=True,
    )
    weights = DSAIndexerWeights(
        q_input_norm_weight=torch.ones((hidden,), dtype=torch.bfloat16),
        q_input_norm_bias=torch.zeros((hidden,), dtype=torch.bfloat16),
        wq_b=torch.zeros((dsa_cfg.n_heads * dsa_cfg.head_dim, hidden), dtype=torch.bfloat16),
        wk_weights_proj=torch.zeros((dsa_cfg.head_dim + dsa_cfg.n_heads, hidden), dtype=torch.bfloat16),
        k_norm_weight=torch.ones((dsa_cfg.head_dim,), dtype=torch.bfloat16),
        k_norm_bias=torch.zeros((dsa_cfg.head_dim,), dtype=torch.bfloat16),
        head_dim=dsa_cfg.head_dim,
        n_heads=dsa_cfg.n_heads,
    )
    index_k_cache = torch.empty((4, 64 * 128 + 64 * 4), dtype=torch.uint8)
    context = SimpleNamespace(
        shards=SimpleNamespace(world=world, rank=0),
        slices=lambda n: ((0, n),),
        candidates=object(),
        coordinator=object(),
    )
    session = SimpleNamespace()
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    meta = SparseMQAMetadata.allocate(tokens, max_seqs, max_pages, "cpu", shared_page_table=False)

    # Missing DCP scratch buffers must fail closed.
    scratch_no_dcp = DSAIndexerScratch.allocate(tokens, hidden, dsa_cfg, "cpu", context_world=1)
    with pytest.raises(ValueError, match="context_world > 1"):
        PreparedDSAIndexer(
            weights, dsa_cfg, source, scratch_no_dcp, index_k_cache, meta,
            mode="decode", session=session, name="dcp_bad", workspace=None, context=context,
        )

    # Bound DCP grouped decode forwards both scores and request_ids and executes pack -> gather -> merge.
    scratch = DSAIndexerScratch.allocate(tokens, hidden, dsa_cfg, "cpu", context_world=world)
    op = PreparedDSAIndexer(
        weights, dsa_cfg, source, scratch, index_k_cache, meta,
        mode="decode", session=session, name="dcp_verify", workspace=None, context=context,
    )
    assert op._use_grouped_request_ids is True
    assert init_calls[-1]["page_table"] is meta.page_table
    assert init_calls[-1]["request_ids"] is meta.request_ids
    assert init_calls[-1]["scores"] is scratch.selected_scores

    bound_out = op(source)
    assert bound_out is scratch.selected_positions
    assert bound_runs == ["bound"]
    assert len(pack_calls) == 1
    assert torch.equal(pack_calls[-1]["scores"], torch.full((tokens, dsa_cfg.topk), 1.5))
    assert gather_calls[-1] == {"functional": False, "shape": (tokens, 2 * dsa_cfg.topk), "gate": None}
    assert merge_calls[-1]["gathered_shape"] == (tokens, world * dsa_cfg.topk)
    assert torch.equal(bound_out, torch.full((tokens, dsa_cfg.topk), 77, dtype=torch.int32))

    # Functional DCP grouped decode forwards override page_table + request_ids and unpacks (local_selected, local_scores).
    op.functional(session=session)
    meta2 = SparseMQAMetadata.allocate(tokens, max_seqs, max_pages, "cpu", shared_page_table=False)
    func_out = op(source, metadata=meta2)
    assert functional_runs[-1]["page_table"] is meta2.page_table
    assert functional_runs[-1]["request_ids"] is meta2.request_ids
    assert len(pack_calls) == 2
    assert torch.equal(pack_calls[-1]["selected"], torch.full((tokens, dsa_cfg.topk), 23, dtype=torch.int32))
    assert torch.equal(pack_calls[-1]["scores"], torch.full((tokens, dsa_cfg.topk), 2.5))
    assert gather_calls[-1] == {"functional": True, "shape": (tokens, 2 * dsa_cfg.topk), "gate": None}
    assert merge_calls[-1]["gathered_shape"] == (tokens, world * dsa_cfg.topk)
    assert torch.equal(func_out, torch.full((tokens, dsa_cfg.topk), 77, dtype=torch.int32))

    # Mismatched row-count override on functional DCP grouped indexer fails before selection or gather.
    runs_before = len(functional_runs)
    gathers_before = len(gather_calls)
    meta_bad = SparseMQAMetadata.allocate(tokens, max_seqs + 1, max_pages, "cpu", shared_page_table=False)
    with pytest.raises(ValueError, match=r"page_table=\(17, 512\)"):
        op(source, metadata=meta_bad)
    assert len(functional_runs) == runs_before
    assert len(gather_calls) == gathers_before
