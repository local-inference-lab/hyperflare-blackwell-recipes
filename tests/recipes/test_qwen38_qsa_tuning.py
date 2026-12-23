# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QSA candidate races use active private inputs with the serving tensor ABI."""

import gc
import os
from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from hyperflare_recipes.fixtures import qsa as qsa_fixtures
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.recipes.qwen38.attention import (
    PreparedAttention, QSAMetadata, QSAScratch, QSAState, RotaryTables,
    _unsharded_score_workspace_bytes,
)
from hyperflare_recipes.recipes.qwen38.tuning import preparation_session


def _operands(rows, batch, *, context=256, device="cpu", drafts=7):
    device = torch.device(device)
    state = QSAState.allocate(pages=1, slots=batch + 1, device=device,
                              draft_tokens=drafts, kv_heads=1)
    metadata = QSAMetadata.allocate(tokens=rows, batch=batch, context=context, device=device)
    scratch = QSAScratch.allocate(rows, device, world_size=2)
    binding = {**vars(state), **{name: getattr(metadata, name) for name in
        ("main_block_table", "compressed_block_table", "raw_state_slot_ids")},
        "output": scratch.attended, "selected_positions": scratch.selected_positions,
        "index_q_norm_weight": torch.zeros(128, device=device),
        "index_k_norm_weight": torch.zeros(128, device=device),
        "rope_cos": torch.ones(context, 32, device=device),
        "rope_sin": torch.zeros(context, 32, device=device),
        "k_descale": torch.ones(1, device=device), "v_descale": torch.ones(1, device=device)}
    dynamic = {"query": scratch.query,
        "index_query": scratch.projected_index[:, :512].view(rows, 4, 128),
        "raw_index_key": scratch.projected_index[:, 512:],
        **{name: getattr(metadata, name) for name in
           ("request_ids", "query_positions", "rope_positions", "sequence_lengths",
            "query_start_loc", "num_accepted_tokens", "is_prefilling")}}
    caps = SimpleNamespace(max_batch=batch, max_seq_len=context,
        main_page_size=64, max_speculative_tokens=drafts,
        raw_ring_capacity=state.raw_k_ring.shape[1],
        num_main_cache_pages=context // 64 + rows, num_compressed_cache_pages=context // 64 + rows)
    return caps, binding, dynamic


@pytest.mark.parametrize("rows,batch,prefill", [(65, 1, True), (4, 4, False), (18, 4, False)])
def test_active_qsa_fixture_preserves_inputs_layout_and_restores_selector_state(rows, batch, prefill):
    caps, binding, dynamic = _operands(rows, batch)
    fixture = qsa_fixtures.QSABenchmarkInputs(caps, binding, dynamic)
    d, b = fixture.dynamic, fixture.binding
    for name, value in dynamic.items():
        assert d[name].shape == value.shape and d[name].stride() == value.stride()
        assert d[name].data_ptr() != value.data_ptr()
    assert d["index_query"].stride(0) == d["raw_index_key"].stride(0) == 640
    assert d["query_start_loc"][-1] == rows
    assert torch.all(d["request_ids"] >= 0)
    assert torch.all(d["num_accepted_tokens"] == 1)
    assert torch.all(d["is_prefilling"] == prefill)
    for request in range(batch):
        start, end = d["query_start_loc"][request:request + 2].tolist()
        positions = d["query_positions"][start:end]
        assert d["request_ids"][start:end].tolist() == [request] * (end - start)
        assert positions.tolist() == list(range(positions[0], positions[0] + end - start))
        assert d["sequence_lengths"][request] == positions[-1] + 1
        assert positions[-1] < caps.max_seq_len
    history = d["query_positions"][0].item()
    table = b["main_block_table"]
    assert torch.equal(table, b["compressed_block_table"])
    suffixes = table[:, history // 64:]
    suffixes = suffixes[suffixes >= 0]
    assert suffixes.unique().numel() == suffixes.numel()
    for name in fixture.seeds:
        b[name].fill_(17)
    fixture.produce()
    for name, seed in fixture.seeds.items():
        assert torch.equal(b[name], seed)
    assert torch.all(dynamic["request_ids"] == -1)
    assert torch.all(dynamic["query_start_loc"] == 0)
    assert torch.all(binding["raw_logical_positions"] == -1)
    assert torch.all(binding["compressed_k_cache"] == 0)
    assert fixture.nbytes > 0


def test_qsa_candidate_inputs_release_private_pages_after_the_race():
    from contextlib import contextmanager

    calls = []

    @contextmanager
    def transient(*, allow_pinned=False):
        calls.append(("enter", allow_pinned))
        yield
        calls.append(("exit", allow_pinned))

    caps, binding, dynamic = _operands(16, 1)
    acquire = qsa_fixtures.input_factory(caps, binding, dynamic, storage=SimpleNamespace(transient=transient))
    fixture = acquire()
    assert calls == [("enter", True), ("exit", True)]
    assert acquire() is fixture
    owner = ref(fixture)
    del fixture
    gc.collect()
    assert owner() is None
    assert acquire() is not None


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires explicit GPU assignment and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize("rows,batch", [(4096, 1), (32, 32), (128, 32)])
def test_qwen_qsa_request_tunes_active_candidates_and_replays(rows, batch):
    from b12x.attention import qsa

    device = torch.device("cuda:0")
    context = 262144
    drafts = 7
    state = QSAState.allocate(pages=1, slots=batch + 1, device=device, draft_tokens=drafts, kv_heads=1)
    metadata = QSAMetadata.allocate(tokens=rows, batch=batch, context=context, device=device)
    scratch = QSAScratch.allocate(rows, device, world_size=2)
    source = torch.zeros(rows, 2560, device=device, dtype=torch.bfloat16)
    norm = SimpleNamespace(weight=torch.zeros(128, device=device))
    qk_norm = torch.nn.RMSNorm(256, eps=1e-6, device=device)
    module = SimpleNamespace(config=SimpleNamespace(rms_norm_eps=1e-6),
                             q_norm=qk_norm, k_norm=qk_norm,
                             indexer=SimpleNamespace(q_layernorm=norm, k_layernorm=norm))
    weights = {"qkv_proj": torch.zeros(scratch.projected_qkv.shape[1], 2560,
                                      device=device, dtype=torch.bfloat16),
               "indexer.index_qk_proj": torch.zeros(640, 2560, device=device, dtype=torch.bfloat16),
               "o_proj": torch.zeros(2560, scratch.gated.shape[1], device=device, dtype=torch.bfloat16)}
    rotary = RotaryTables(torch.ones(context, 32, device=device), torch.zeros(context, 32, device=device),
                          torch.zeros(32, device=device, dtype=torch.int64))
    workspace = ScratchArena(device)
    session = preparation_session(device=device, checkpoint="qsa-benchmark-test", autotune_effort="default",
                                  compile_workers=2)
    session.register_scratch(workspace)
    try:
        attention = PreparedAttention(module, weights, source, scratch, state, metadata, rotary,
            session=session, name=f"prefill{rows}.layer3.qsa", draft_tokens=drafts,
            workspace=workspace, max_cache_pages=8192)
        request_name = f"prefill{rows}.layer3.qsa.qsa"
        request = session._recorded_requests[request_name]
        assert request.benchmark_call is not None
        report = session.tune()
        selection = next(item for item in report["selections"] if item["name"] == request_name)
        assert selection["coverage"]["effective_count"] == 3
        print(f"QSA {rows=} {batch=}: benchmarked={report['benchmarked_candidates']}, "
              f"restored={report['restored_candidates']}, cache_hits={report['cache_hits']}")
        fixture = qsa_fixtures.QSABenchmarkInputs(attention.plan.prepared.state.caps, attention.binding_kwargs,
                                                  attention.dynamic())
        storage = workspace.views(*((spec.shape, spec.dtype) for spec in attention.plan.scratch_specs()))[0]
        binding = qsa.bind(attention.plan, scratch=storage, **fixture.binding)
        fixture.produce()
        qsa.run(binding, **fixture.dynamic)
        torch.cuda.synchronize()
        expected = fixture.binding["output"].clone()
        selected = fixture.binding["selected_positions"].clone()
        assert torch.isfinite(expected).all()
        assert (selected >= 0).any()
        fixture.produce()
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                qsa.run(binding, **fixture.dynamic)
            session.freeze()
            fixture.produce()
            allocated = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated
            torch.testing.assert_close(fixture.binding["output"], expected, rtol=0, atol=0)
            assert torch.equal(fixture.binding["selected_positions"], selected)
        finally:
            graph.reset()
        assert torch.all(metadata.request_ids == -1)
        assert torch.all(state.raw_logical_positions == -1)
        assert torch.all(state.compressed_k_cache == 0)
    finally:
        session.close()


def test_unsharded_score_workspace_bytes_policy(monkeypatch):
    cuda_dev = torch.device("cuda:0")
    cpu_dev = torch.device("cpu")

    # SM121 (GB10): large prefill chunks scale up to 65,536 groups + 512 carry slots
    # bounded at 4,096 rows (~1.008 GiB); decode / small chunks (<1024 tokens) keep
    # b12x's default 128 MiB workspace.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    assert _unsharded_score_workspace_bytes(512, 1_048_576, cuda_dev) is None
    assert _unsharded_score_workspace_bytes(1024, 1_048_576, cuda_dev) == 1024 * (65536 + 512) * 4
    assert _unsharded_score_workspace_bytes(4096, 1_048_576, cuda_dev) == 4096 * (65536 + 512) * 4
    assert _unsharded_score_workspace_bytes(8192, 1_048_576, cuda_dev) == 4096 * (65536 + 512) * 4
    assert _unsharded_score_workspace_bytes(16384, 1_048_576, cuda_dev) == 4096 * (65536 + 512) * 4
    assert _unsharded_score_workspace_bytes(4096, 262_144, cuda_dev) == 4096 * 65536 * 4
    assert _unsharded_score_workspace_bytes(4096, 16_384, cuda_dev) == 128 << 20
    assert _unsharded_score_workspace_bytes(4096, 1_048_576, cpu_dev) is None

    # SM120 keeps default None (128 MiB) on <28 GiB GPUs (e.g., 16-24 GiB cards)
    # and raises large unsharded prefill chunks (tokens >= 1024) up to 256 MiB on >=28 GiB GPUs.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    for total_bytes in (16 << 30, 24 << 30, (28 << 30) - 1):
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev, mem=total_bytes: SimpleNamespace(total_memory=mem),
        )
        assert _unsharded_score_workspace_bytes(4096, 1_048_576, cuda_dev) is None
    for total_bytes in (28 << 30, 32 << 30):
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev, mem=total_bytes: SimpleNamespace(total_memory=mem),
        )
        assert _unsharded_score_workspace_bytes(512, 1_048_576, cuda_dev) is None
        assert _unsharded_score_workspace_bytes(1024, 1_048_576, cuda_dev) == 256 << 20
        assert _unsharded_score_workspace_bytes(4096, 1_048_576, cuda_dev) == 256 << 20
        assert _unsharded_score_workspace_bytes(8192, 1_048_576, cuda_dev) == 256 << 20
        assert _unsharded_score_workspace_bytes(4096, 49_152, cuda_dev) == 192 << 20
        assert _unsharded_score_workspace_bytes(4096, 16_384, cuda_dev) == 128 << 20
        assert _unsharded_score_workspace_bytes(4096, 1_048_576, cpu_dev) is None

    # SM103 keeps full-context sizing.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    assert _unsharded_score_workspace_bytes(4096, 1_048_576, cuda_dev) == 4096 * (1_048_576 // 4) * 4
