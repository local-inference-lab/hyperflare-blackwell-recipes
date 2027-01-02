# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA tests for public b12x QSA select_groups migration in qwen38."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.qwen38 import attention as qwen_attention, qsa_sharded


def test_qsa_sharded_run_select_uses_public_select_groups_without_binding_state(monkeypatch):
    """PreparedShardedQSA.run_select must call public qsa.select_groups and never touch binding.state."""
    rows, budget = 4, 512
    expected_ids = torch.arange(rows * budget, dtype=torch.int32).view(rows, budget)
    expected_scores = torch.linspace(-1.0, 1.0, rows * budget, dtype=torch.float32).view(rows, budget)
    calls = []

    class _StrictBinding:
        @property
        def state(self):
            raise AssertionError("run_select must not access private binding.state")

    sentinel = _StrictBinding()
    monkeypatch.setattr(qsa_sharded.qsa, "bind", lambda plan, **kwargs: sentinel)

    def _fake_select_groups(binding, **kwargs):
        assert binding is sentinel
        calls.append(kwargs)
        return SimpleNamespace(group_ids=expected_ids, scores=expected_scores)

    monkeypatch.setattr(qsa_sharded.qsa, "select_groups", _fake_select_groups)

    sharded = object.__new__(qsa_sharded.PreparedShardedQSA)
    sharded.select_plan = object()
    sharded.inactive_raw_slots = torch.full((1,), -1, dtype=torch.int64)
    sharded.local_rows = rows
    sharded.mode = "row"

    out_buf = torch.full((rows, 2, 4), 1.5, dtype=torch.bfloat16)
    sel_buf = torch.full((rows, 2051), 77, dtype=torch.int32)
    index_query = torch.zeros((rows, 4, 128), dtype=torch.bfloat16)
    request_ids = torch.zeros((rows,), dtype=torch.int64)
    query_positions = torch.zeros((rows,), dtype=torch.int64)
    rope_positions = torch.zeros((rows, 3), dtype=torch.int64)
    sequence_lengths = torch.zeros((1,), dtype=torch.int32)
    reads = [
        None, None, None, None, None, None, None,
        None, None, None, None, None, None,
        None, None, out_buf, sel_buf,
        index_query, request_ids, query_positions, rope_positions, sequence_lengths,
    ]
    send = torch.zeros((rows, budget * 2), dtype=torch.bfloat16)
    workspace = torch.zeros((64,), dtype=torch.uint8)

    sharded.run_select(reads, send, workspace)
    assert len(calls) == 1
    assert set(calls[0]) == {
        "index_query",
        "request_ids",
        "query_positions",
        "rope_positions",
        "sequence_lengths",
    }
    assert calls[0]["index_query"] is index_query
    assert calls[0]["request_ids"] is request_ids
    assert calls[0]["query_positions"] is query_positions
    assert calls[0]["rope_positions"] is rope_positions
    assert calls[0]["sequence_lengths"] is sequence_lengths
    assert torch.equal(send.view(torch.int32), expected_ids)


@pytest.mark.parametrize("cache_only", [False, True])
def test_prepared_attention_pins_selected_forward_fp8_false_in_qsa_caps(monkeypatch, cache_only):
    """PreparedAttention passes explicit selected_forward_fp8=False so env vars cannot alter exports."""
    captured = []

    class _StopInit(Exception):
        pass

    def _capture_caps(**kwargs):
        captured.append(kwargs)
        raise _StopInit()

    monkeypatch.setattr(qwen_attention.qsa, "Caps", _capture_caps)
    module = SimpleNamespace(
        config=SimpleNamespace(rms_norm_eps=1e-6),
        q_norm=torch.nn.RMSNorm(256, eps=1e-6, dtype=torch.bfloat16),
        k_norm=torch.nn.RMSNorm(256, eps=1e-6, dtype=torch.bfloat16),
    )
    source = torch.zeros((4, 2560), dtype=torch.bfloat16)
    scratch = SimpleNamespace(
        query=torch.zeros((4, 12, 256), dtype=torch.bfloat16),
        key=torch.zeros((4, 1, 256), dtype=torch.bfloat16),
        output=torch.zeros((4, 2560), dtype=torch.bfloat16),
    )
    state = SimpleNamespace(
        main_k_cache=torch.zeros((4, 64, 1, 256), dtype=torch.float8_e4m3fn),
        raw_k_ring=torch.zeros((2, 4, 128), dtype=torch.bfloat16),
    )
    metadata = SimpleNamespace(
        main_block_table=torch.full((1, 4), -1, dtype=torch.int32),
        request_ids=torch.full((4,), -1, dtype=torch.int64),
        slot_mapping=torch.full((4,), -1, dtype=torch.int64),
    )
    rotary = SimpleNamespace(cos=torch.zeros((256, 32)))

    with pytest.raises(_StopInit):
        qwen_attention.PreparedAttention(
            module, {}, source, scratch, state, metadata, rotary,
            session=None, name="attn", cache_only=cache_only,
        )
    assert len(captured) == 1
    assert captured[0]["selected_forward_fp8"] is False


@pytest.mark.parametrize("mode", ["row", "group"])
def test_prepared_sharded_qsa_init_pins_select_caps_selected_forward_fp8_false(monkeypatch, mode):
    """PreparedShardedQSA.__init__ passes explicit selected_forward_fp8=False to select_caps."""
    captured = []

    class _StopInit(Exception):
        pass

    def _capture_caps(**kwargs):
        captured.append(kwargs)
        raise _StopInit()

    monkeypatch.setattr(qsa_sharded.qsa, "Caps", _capture_caps)
    monkeypatch.setattr(qsa_sharded, "persistent_copy", lambda t: t)
    monkeypatch.setattr(qsa_sharded, "sharded_score_workspace_bytes", lambda *a, **kw: 16 * 1024 * 1024)
    attention = SimpleNamespace(
        tokens=64,
        q_heads=12,
        kv_heads=1,
        cache_page_capacity=4,
        sparse=None,
        module=SimpleNamespace(config=SimpleNamespace(rms_norm_eps=1e-6)),
        plan=SimpleNamespace(query=SimpleNamespace(max_speculative_tokens=0)),
        scratch=SimpleNamespace(query=torch.zeros((64, 12, 256), dtype=torch.bfloat16)),
        state=SimpleNamespace(
            main_k_cache=torch.zeros((4, 64, 1, 256), dtype=torch.float8_e4m3fn),
            raw_k_ring=torch.zeros((2, 4, 128), dtype=torch.bfloat16),
        ),
        metadata=SimpleNamespace(main_block_table=torch.full((1, 4), -1, dtype=torch.int32)),
    )
    with pytest.raises(_StopInit):
        qsa_sharded.PreparedShardedQSA(
            attention,
            mode=mode,
            rank=0,
            world_size=2,
            gather_runtime=SimpleNamespace(),
            coordinator=None,
            session=None,
            name="sharded",
            workspace=None,
        )
    assert len(captured) == 1
    assert captured[0]["selected_forward_fp8"] is False


def test_qsa_sharded_run_select_group_mode_passes_ids_and_scores_to_packer(monkeypatch):
    rows = 8
    expected_ids = torch.arange(rows * 512, dtype=torch.int32).view(rows, 512)
    expected_scores = torch.linspace(-1.0, 1.0, rows * 512, dtype=torch.float32).view(rows, 512)
    rank_tensor = torch.tensor([1], dtype=torch.int32)
    packed_calls: list[dict] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                packed_calls.append({"grid": grid, "args": args, "kwargs": kwargs})
            return _launch

    monkeypatch.setattr(qsa_sharded.qsa, "bind", lambda plan, **kw: SimpleNamespace(plan=plan, kw=kw))
    monkeypatch.setattr(
        qsa_sharded.qsa,
        "select_groups",
        lambda binding, **kw: SimpleNamespace(group_ids=expected_ids, scores=expected_scores),
    )
    monkeypatch.setattr(qsa_sharded, "_pack_group_candidates_kernel", _FakeKernel())

    sharded = object.__new__(qsa_sharded.PreparedShardedQSA)
    sharded.select_plan = object()
    sharded.inactive_raw_slots = torch.full((1,), -1, dtype=torch.int64)
    sharded.local_rows = rows
    sharded.mode = "group"
    sharded.world_size = 2
    sharded.rank_tensor = rank_tensor

    projected = torch.zeros((rows, 640), dtype=torch.bfloat16)
    index_query = projected[:, :512].view(rows, 4, 128)
    assert index_query.stride() == (640, 128, 1)
    reads = [torch.empty(0)] * 17 + [
        index_query,
        torch.zeros((rows,), dtype=torch.int64),
        torch.zeros((rows,), dtype=torch.int64),
        torch.zeros((rows, 3), dtype=torch.int64),
        torch.zeros((1,), dtype=torch.int32),
    ]
    send = torch.zeros((rows, 512 * 4), dtype=torch.bfloat16)
    sharded.run_select(reads, send, torch.zeros((64,), dtype=torch.uint8))

    assert len(packed_calls) == 1
    call = packed_calls[0]
    assert call["grid"] == (rows,)
    assert call["args"][0] is expected_ids
    assert call["args"][1] is expected_scores
    assert call["args"][2].data_ptr() == send.data_ptr()
    assert call["args"][2].dtype == torch.int32
    assert call["args"][3] is rank_tensor
    assert call["kwargs"]["WORLD"] == 2
    assert call["kwargs"]["TOPK"] == qsa_sharded.GROUP_BUDGET


@pytest.mark.parametrize("bad_shape", [(1, 4, 128), (32, 4, 128), (16, 512)])
def test_sharded_qsa_run_select_rejects_mismatched_index_query_shape(monkeypatch, bad_shape):
    called = False

    def _forbid(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("bind/select_groups must not run on mismatched local_rows")

    monkeypatch.setattr(qsa_sharded.qsa, "bind", _forbid)
    monkeypatch.setattr(qsa_sharded.qsa, "select_groups", _forbid)
    sharded = qsa_sharded.PreparedShardedQSA.__new__(qsa_sharded.PreparedShardedQSA)
    sharded.local_rows = 16
    sharded.select_plan = object()
    sharded.inactive_raw_slots = torch.empty(0)
    sharded.mode = "row"
    reads = [torch.empty(0)] * 17 + [
        torch.zeros(bad_shape, dtype=torch.bfloat16),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int32),
    ]
    with pytest.raises(ValueError, match=r"index_query\.shape\[0\] == 16"):
        sharded.run_select(reads, torch.empty(0), torch.empty(0))
    assert not called


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned GPU")
@pytest.mark.parametrize("local_rows", [16, 2560])
def test_qsa_sharded_run_select_cuda_matches_unsharded_including_chunked_rows(monkeypatch, local_rows):
    """Exercise PreparedShardedQSA.run_select via public qsa.select_groups for both small and >2048 rows."""
    from b12x.attention import qsa
    from b12x.preparation import PreparationSession

    monkeypatch.setenv("B12X_SELECTED_FORWARD_FP8", "1")
    torch.manual_seed(20261217)
    device = torch.device("cuda:0")
    context = 16384
    page_size = 64
    comp_page_size = page_size // 4
    pages = context // page_size

    caps = qsa.Caps(
        device=device,
        max_batch=1,
        kv_dtype=torch.float8_e4m3fn,
        max_raw_state_slots=1,
        max_q_rows=local_rows,
        max_seq_len=context,
        num_main_cache_pages=pages,
        num_compressed_cache_pages=pages,
        main_page_size=page_size,
        compressed_page_size=comp_page_size,
        position_axes=3,
        q_heads=12,
        kv_heads=1,
        mrope_sections=(11, 11, 10),
        mrope_interleaved=True,
        selected_forward_fp8=False,
    )
    geom = qsa.cache_requirements(
        main_page_size=page_size, position_axes=3, kv_heads=1, kv_dtype=torch.float8_e4m3fn
    )
    main_k = torch.zeros((pages, *geom.main_k_page_shape), dtype=torch.float8_e4m3fn, device=device)
    main_v = torch.zeros((pages, *geom.main_v_page_shape), dtype=torch.float8_e4m3fn, device=device)
    comp_k = torch.randn((pages, *geom.compressed_page_shape), dtype=torch.bfloat16, device=device) * 0.2
    raw_k = torch.zeros((1, *geom.raw_k_ring_shape), dtype=torch.bfloat16, device=device)
    raw_pos = torch.full((1, *geom.raw_logical_positions_shape), -1, dtype=torch.int64, device=device)
    raw_rope = torch.full((1, *geom.raw_rope_positions_shape), -1, dtype=torch.int64, device=device)
    raw_anchor = torch.full((1,), -1, dtype=torch.int64, device=device)
    main_bt = torch.arange(pages, dtype=torch.int32, device=device)[None]
    comp_bt = torch.arange(pages, dtype=torch.int32, device=device)[None]
    inactive_slots = torch.full((1,), -1, dtype=torch.int64, device=device)
    q_norm = torch.ones((128,), dtype=torch.float32, device=device)
    k_norm = torch.ones((128,), dtype=torch.float32, device=device)
    rope_cos = torch.ones((context, 32), dtype=torch.float32, device=device)
    rope_sin = torch.zeros((context, 32), dtype=torch.float32, device=device)
    descale = torch.ones((1,), dtype=torch.float32, device=device)
    q_buf = torch.zeros((local_rows, 12, 256), dtype=torch.bfloat16, device=device)
    out_buf = torch.zeros((local_rows, 12, 256), dtype=torch.bfloat16, device=device)
    sel_buf = torch.full((local_rows, 2051), -1, dtype=torch.int32, device=device)
    index_query = torch.randn((local_rows, 4, 128), dtype=torch.bfloat16, device=device)
    raw_index_key = torch.zeros((local_rows, 128), dtype=torch.bfloat16, device=device)
    request_ids = torch.zeros((local_rows,), dtype=torch.int64, device=device)
    query_positions = torch.arange(context - local_rows, context, dtype=torch.int64, device=device)
    rope_positions = query_positions.unsqueeze(1).expand(local_rows, 3).contiguous()
    sequence_lengths = torch.tensor([context], dtype=torch.int32, device=device)

    operands = dict(
        main_k_cache=main_k, main_v_cache=main_v, compressed_k_cache=comp_k,
        raw_k_ring=raw_k, raw_logical_positions=raw_pos, raw_rope_positions=raw_rope,
        raw_interval_start_positions=raw_anchor, main_block_table=main_bt,
        compressed_block_table=comp_bt, raw_state_slot_ids=inactive_slots,
        index_q_norm_weight=q_norm, index_k_norm_weight=k_norm,
        rope_cos=rope_cos, rope_sin=rope_sin,
        request_ids=request_ids, rope_positions=rope_positions,
        index_query=index_query, raw_index_key=raw_index_key,
    )
    plan = qsa.plan(
        caps,
        invocation=qsa.invocation_from_tensors(caps, **operands),
        override=qsa.QsaConfig(backend="cutedsl", sparse_gqa_direct_kv_warps=2),
    )
    assert plan.query.selected_forward_fp8 is False
    from b12x.preparation import PreparedCall
    bind_kwargs = dict(
        main_k_cache=main_k, main_v_cache=main_v, compressed_k_cache=comp_k,
        raw_k_ring=raw_k, raw_logical_positions=raw_pos, raw_rope_positions=raw_rope,
        raw_interval_start_positions=raw_anchor, main_block_table=main_bt,
        compressed_block_table=comp_bt, raw_state_slot_ids=inactive_slots,
        index_q_norm_weight=q_norm, index_k_norm_weight=k_norm,
        rope_cos=rope_cos, rope_sin=rope_sin,
        output=out_buf, selected_positions=sel_buf, k_descale=descale, v_descale=descale,
    )
    dyn_kwargs = dict(
        query=q_buf, index_query=index_query, raw_index_key=raw_index_key,
        request_ids=request_ids, query_positions=query_positions, rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        query_start_loc=torch.tensor([0, local_rows], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.tensor([1], dtype=torch.int32, device=device),
        is_prefilling=torch.tensor([True], dtype=torch.bool, device=device),
    )
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        def _prep(materialized):
            ws = torch.zeros((materialized.scratch_specs()[0].nbytes,), dtype=torch.uint8, device=device)
            b = materialized.bind_for_preparation(scratch=ws, **bind_kwargs)
            return PreparedCall(run=lambda: materialized.run_for_preparation(b, **dyn_kwargs))
        session.prepare((plan.request(name="sharded_select", prepare_call=_prep),))
        session.freeze()
    scratch_nbytes = plan.memory_requirements().scratch_nbytes
    workspace = torch.full((scratch_nbytes,), 0xA5, dtype=torch.uint8, device=device)
    ref_ws = torch.zeros((scratch_nbytes,), dtype=torch.uint8, device=device)
    out_buf.fill_(1.5)
    sel_buf.fill_(77)
    out_canary = out_buf.clone()
    sel_canary = sel_buf.clone()

    sharded = object.__new__(qsa_sharded.PreparedShardedQSA)
    sharded.select_plan = plan
    sharded.inactive_raw_slots = inactive_slots
    sharded.local_rows = local_rows
    sharded.mode = "row"

    send = torch.zeros((local_rows, 512 * 2), dtype=torch.bfloat16, device=device)
    reads = [
        main_k, main_v, comp_k, raw_k, raw_pos, raw_rope, raw_anchor,
        q_norm, k_norm, rope_cos, rope_sin, descale, descale,
        main_bt, comp_bt, out_buf, sel_buf,
        index_query, request_ids, query_positions, rope_positions, sequence_lengths,
    ]
    sharded.run_select(reads, send, workspace)
    torch.cuda.synchronize(device)
    got_ids = send.view(torch.int32).clone()
    assert torch.equal(out_buf, out_canary), "run_select must not mutate output buffer"
    assert torch.equal(sel_buf, sel_canary), "run_select must not mutate selected_positions buffer"

    ref_binding = qsa.bind(
        plan, scratch=ref_ws,
        main_k_cache=main_k, main_v_cache=main_v, compressed_k_cache=comp_k,
        raw_k_ring=raw_k, raw_logical_positions=raw_pos, raw_rope_positions=raw_rope,
        raw_interval_start_positions=raw_anchor, main_block_table=main_bt,
        compressed_block_table=comp_bt, raw_state_slot_ids=inactive_slots,
        index_q_norm_weight=q_norm, index_k_norm_weight=k_norm,
        rope_cos=rope_cos, rope_sin=rope_sin,
        output=out_buf, selected_positions=sel_buf, k_descale=descale, v_descale=descale,
    )
    qsa.run(
        ref_binding,
        query=q_buf, index_query=index_query, raw_index_key=raw_index_key,
        request_ids=request_ids, query_positions=query_positions, rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        query_start_loc=torch.tensor([0, local_rows], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.tensor([1], dtype=torch.int32, device=device),
        is_prefilling=torch.tensor([True], dtype=torch.bool, device=device),
        selection_only=True, groups_only=True,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(got_ids, ref_binding.topk_group_ids[:local_rows])


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned GPU")
def test_qsa_sharded_run_select_group_mode_cuda_matches_unsharded_with_strided_index_query(monkeypatch):
    """Exercise PreparedShardedQSA.run_select in group mode with stride-(640, 128, 1) index_query."""
    from b12x.attention import qsa
    from b12x.preparation import PreparationSession, PreparedCall

    monkeypatch.setenv("B12X_SELECTED_FORWARD_FP8", "1")
    torch.manual_seed(20261218)
    device = torch.device("cuda:0")
    local_rows = 32
    world_size = 2
    context = 16384
    page_size = 64
    comp_page_size = page_size // 4
    pages = context // page_size

    caps = qsa.Caps(
        device=device,
        max_batch=1,
        kv_dtype=torch.float8_e4m3fn,
        max_raw_state_slots=1,
        max_q_rows=local_rows,
        max_seq_len=context,
        num_main_cache_pages=pages,
        num_compressed_cache_pages=pages,
        main_page_size=page_size,
        compressed_page_size=comp_page_size,
        position_axes=3,
        q_heads=12,
        kv_heads=1,
        mrope_sections=(11, 11, 10),
        mrope_interleaved=True,
        selected_forward_fp8=False,
    )
    geom = qsa.cache_requirements(
        main_page_size=page_size, position_axes=3, kv_heads=1, kv_dtype=torch.float8_e4m3fn
    )
    main_k = torch.zeros((pages, *geom.main_k_page_shape), dtype=torch.float8_e4m3fn, device=device)
    main_v = torch.zeros((pages, *geom.main_v_page_shape), dtype=torch.float8_e4m3fn, device=device)
    comp_k = torch.randn((pages, *geom.compressed_page_shape), dtype=torch.bfloat16, device=device) * 0.25
    raw_k = torch.zeros((1, *geom.raw_k_ring_shape), dtype=torch.bfloat16, device=device)
    raw_pos = torch.full((1, *geom.raw_logical_positions_shape), -1, dtype=torch.int64, device=device)
    raw_rope = torch.full((1, *geom.raw_rope_positions_shape), -1, dtype=torch.int64, device=device)
    raw_anchor = torch.full((1,), -1, dtype=torch.int64, device=device)
    main_bt = torch.arange(pages, dtype=torch.int32, device=device)[None]
    comp_bt = torch.arange(pages, dtype=torch.int32, device=device)[None]
    inactive_slots = torch.full((1,), -1, dtype=torch.int64, device=device)
    q_norm = torch.ones((128,), dtype=torch.float32, device=device)
    k_norm = torch.ones((128,), dtype=torch.float32, device=device)
    rope_cos = torch.ones((context, 32), dtype=torch.float32, device=device)
    rope_sin = torch.zeros((context, 32), dtype=torch.float32, device=device)
    descale = torch.ones((1,), dtype=torch.float32, device=device)
    out_buf = torch.zeros((local_rows, 12, 256), dtype=torch.bfloat16, device=device)
    sel_buf = torch.zeros((local_rows, 2051), dtype=torch.int32, device=device)
    q_buf = torch.zeros((local_rows, 12, 256), dtype=torch.bfloat16, device=device)
    # Match attention.py:492 projected_index[:, :512].view(tokens, 4, 128) non-contiguous layout.
    projected = torch.randn((local_rows, 640), dtype=torch.bfloat16, device=device)
    index_query = projected[:, :512].view(local_rows, 4, 128)
    raw_index_key = projected[:, 512:]
    assert index_query.stride() == (640, 128, 1)
    request_ids = torch.zeros((local_rows,), dtype=torch.int64, device=device)
    query_positions = torch.arange(context - local_rows, context, dtype=torch.int64, device=device)
    rope_positions = query_positions[:, None].expand(local_rows, 3).contiguous()
    sequence_lengths = torch.tensor([context], dtype=torch.int32, device=device)

    operands = dict(
        main_k_cache=main_k, main_v_cache=main_v, compressed_k_cache=comp_k,
        raw_k_ring=raw_k, raw_logical_positions=raw_pos, raw_rope_positions=raw_rope,
        raw_interval_start_positions=raw_anchor, main_block_table=main_bt,
        compressed_block_table=comp_bt, raw_state_slot_ids=inactive_slots,
        index_q_norm_weight=q_norm, index_k_norm_weight=k_norm,
        rope_cos=rope_cos, rope_sin=rope_sin,
        request_ids=request_ids, rope_positions=rope_positions,
        index_query=index_query, raw_index_key=raw_index_key,
    )
    plan = qsa.plan(
        caps,
        invocation=qsa.invocation_from_tensors(caps, **operands),
        override=qsa.QsaConfig(backend="cutedsl", sparse_gqa_direct_kv_warps=2),
    )
    assert plan.query.selected_forward_fp8 is False
    bind_kwargs = dict(
        main_k_cache=main_k, main_v_cache=main_v, compressed_k_cache=comp_k,
        raw_k_ring=raw_k, raw_logical_positions=raw_pos, raw_rope_positions=raw_rope,
        raw_interval_start_positions=raw_anchor, main_block_table=main_bt,
        compressed_block_table=comp_bt, raw_state_slot_ids=inactive_slots,
        index_q_norm_weight=q_norm, index_k_norm_weight=k_norm,
        rope_cos=rope_cos, rope_sin=rope_sin,
        output=out_buf, selected_positions=sel_buf, k_descale=descale, v_descale=descale,
    )
    dyn_kwargs = dict(
        query=q_buf, index_query=index_query, raw_index_key=raw_index_key,
        request_ids=request_ids, query_positions=query_positions, rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        query_start_loc=torch.tensor([0, local_rows], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.tensor([1], dtype=torch.int32, device=device),
        is_prefilling=torch.tensor([True], dtype=torch.bool, device=device),
    )
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        def _prep(materialized):
            ws = torch.zeros((materialized.scratch_specs()[0].nbytes,), dtype=torch.uint8, device=device)
            b = materialized.bind_for_preparation(scratch=ws, **bind_kwargs)
            return PreparedCall(run=lambda: materialized.run_for_preparation(b, **dyn_kwargs))
        session.prepare((plan.request(name="sharded_group_select", prepare_call=_prep),))
        session.freeze()

    scratch_nbytes = plan.memory_requirements().scratch_nbytes
    workspace = torch.full((scratch_nbytes,), 0xA5, dtype=torch.uint8, device=device)
    ref_ws = torch.zeros((scratch_nbytes,), dtype=torch.uint8, device=device)
    out_buf.fill_(1.5)
    sel_buf.fill_(77)
    out_canary = out_buf.clone()
    sel_canary = sel_buf.clone()

    rank_tensor = torch.tensor([1], dtype=torch.int32, device=device)
    sharded = object.__new__(qsa_sharded.PreparedShardedQSA)
    sharded.select_plan = plan
    sharded.inactive_raw_slots = inactive_slots
    sharded.local_rows = local_rows
    sharded.mode = "group"
    sharded.world_size = world_size
    sharded.rank_tensor = rank_tensor

    send = torch.zeros((local_rows, qsa_sharded.GROUP_BUDGET * 4), dtype=torch.bfloat16, device=device)
    reads = [
        main_k, main_v, comp_k, raw_k, raw_pos, raw_rope, raw_anchor,
        q_norm, k_norm, rope_cos, rope_sin, descale, descale,
        main_bt, comp_bt, out_buf, sel_buf,
        index_query, request_ids, query_positions, rope_positions, sequence_lengths,
    ]
    sharded.run_select(reads, send, workspace)
    torch.cuda.synchronize(device)
    got_packed = send.view(torch.int32).clone()
    assert torch.equal(out_buf, out_canary), "group run_select must not mutate output buffer"
    assert torch.equal(sel_buf, sel_canary), "group run_select must not mutate selected_positions buffer"

    ref_binding = qsa.bind(plan, scratch=ref_ws, **bind_kwargs)
    qsa.run(ref_binding, **dyn_kwargs, selection_only=True, groups_only=True)
    ref_packed = torch.zeros_like(send)
    qsa_sharded._pack_group_candidates_kernel[(local_rows,)](
        ref_binding.topk_group_ids[:local_rows],
        ref_binding.topk_values[:local_rows],
        ref_packed.view(torch.int32),
        rank_tensor,
        PAGE_GROUPS=qsa_sharded.COMPRESSED_PAGE_SIZE,
        WORLD=world_size,
        TOPK=qsa_sharded.GROUP_BUDGET,
        num_warps=8,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(got_packed, ref_packed.view(torch.int32))


def test_qwen38_tether_and_qsa_sharded_scope_raw_triton_launches_to_target_cuda_ordinal(monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import tether
    from tests.components.test_multi_ordinal_cuda_device_scope import (
        _FakeCudaTensor as _BaseFakeCudaTensor,
        _MultiOrdinalCudaEnv,
    )

    class _FakeCudaTensor(_BaseFakeCudaTensor):
        def view(self, dtype):
            return _FakeCudaTensor(self.shape, dtype, device=self.device)

        def copy_(self, _other):
            return self

        def __getitem__(self, _idx):
            return self

    env = _MultiOrdinalCudaEnv(monkeypatch)

    # 1. tether._tether_ple_publish_op and _tether_ple_publish_inactive_op scope all 4 Triton launches.
    tether_obs: list[tuple[str, int]] = []

    def _mk_kernel(name: str):
        class _K:
            def __getitem__(self, _grid):
                def _invoke(*_args, **_kwargs):
                    tether_obs.append((name, env.active))

                return _invoke

        return _K()

    monkeypatch.setattr(tether, "_tether_ple_hash_publish_kernel", _mk_kernel("hash_publish"))
    monkeypatch.setattr(tether, "_clear_requests", _mk_kernel("clear_requests"))
    monkeypatch.setattr(tether, "_publish_flag", _mk_kernel("publish_flag"))

    d1, d0 = "cuda:1", "cuda:0"
    bonus = _FakeCudaTensor((2,), torch.int64, device=d1)
    history = _FakeCudaTensor((2, 8), torch.int64, device=d1)
    act = _FakeCudaTensor((2,), torch.bool, device=d1)
    mult = _FakeCudaTensor((8,), torch.int64, device=d1)
    primes = _FakeCudaTensor((8,), torch.int64, device=d1)
    offsets = _FakeCudaTensor((8,), torch.int64, device=d1)
    hashes = _FakeCudaTensor((2, 16), torch.int64, device=d1)
    mailbox = _FakeCudaTensor((65,), torch.int64, device=d1)
    seq = _FakeCudaTensor((1,), torch.int64, device=d1)

    tether._tether_ple_publish_op._init_fn(bonus, history, act, mult, primes, offsets, hashes, mailbox, seq, 4, 0)
    tether._tether_ple_publish_inactive_op._init_fn(mailbox, seq, 2)
    assert tether_obs == [
        ("hash_publish", 1),
        ("publish_flag", 1),
        ("clear_requests", 1),
        ("publish_flag", 1),
    ]
    assert env.active == 0

    with pytest.raises(ValueError, match="requires all operands on cuda:1"):
        tether._tether_ple_publish_op._init_fn(
            bonus, history, act, mult, primes, offsets, hashes, mailbox,
            _FakeCudaTensor((1,), torch.int64, device=d0), 4, 0,
        )
    with pytest.raises(ValueError, match="requires CUDA operands"):
        tether._tether_ple_publish_inactive_op._init_fn(
            _FakeCudaTensor((65,), torch.int64, device="cpu"), seq, 2
        )
    assert len(tether_obs) == 4
    assert env.active == 0

    # 2. qsa_sharded._launch and PreparedShardedQSA.run_select (group and row modes).
    qsa_obs: list[tuple[str, int]] = []

    class _LaunchKernel:
        def __getitem__(self, _grid):
            def _invoke(*_args, **_kwargs):
                qsa_obs.append(("qsa_launch", env.active))

            return _invoke

    qsa_sharded._launch(
        _LaunchKernel(),
        (4,),
        (_FakeCudaTensor((4,), torch.int32, device=d1), _FakeCudaTensor((4,), torch.int32, device=d1), 16),
        num_warps=4,
    )
    assert qsa_obs == [("qsa_launch", 1)]
    assert env.active == 0
    with pytest.raises(ValueError, match="requires all operands on cuda:1"):
        qsa_sharded._launch(
            _LaunchKernel(),
            (4,),
            (_FakeCudaTensor((4,), torch.int32, device=d1), _FakeCudaTensor((4,), torch.int32, device=d0)),
        )
    assert qsa_obs == [("qsa_launch", 1)]
    assert env.active == 0

    class _PackKernel:
        def __getitem__(self, _grid):
            def _invoke(*_args, **_kwargs):
                qsa_obs.append(("pack_group", env.active))

            return _invoke

    monkeypatch.setattr(qsa_sharded, "_pack_group_candidates_kernel", _PackKernel())
    monkeypatch.setattr(qsa_sharded.qsa, "bind", lambda plan, **kw: SimpleNamespace(plan=plan, kw=kw))
    monkeypatch.setattr(
        qsa_sharded.qsa,
        "select_groups",
        lambda binding, **kw: SimpleNamespace(
            group_ids=_FakeCudaTensor((4, 512), torch.int32, device=d1),
            scores=_FakeCudaTensor((4, 512), torch.float32, device=d1),
        ),
    )
    sharded = object.__new__(qsa_sharded.PreparedShardedQSA)
    sharded.select_plan = object()
    sharded.inactive_raw_slots = _FakeCudaTensor((1,), torch.int64, device=d1)
    sharded.local_rows = 4
    sharded.mode = "group"
    sharded.world_size = 2
    sharded.rank_tensor = _FakeCudaTensor((1,), torch.int32, device=d1)

    reads = [None] * 15 + [
        _FakeCudaTensor((4, 2, 4), torch.bfloat16, device=d1),
        _FakeCudaTensor((4, 2051), torch.int32, device=d1),
        _FakeCudaTensor((4, 4, 128), torch.bfloat16, device=d1),
        _FakeCudaTensor((4,), torch.int64, device=d1),
        _FakeCudaTensor((4,), torch.int64, device=d1),
        _FakeCudaTensor((4, 3), torch.int64, device=d1),
        _FakeCudaTensor((1,), torch.int32, device=d1),
    ]
    sharded.run_select(reads, _FakeCudaTensor((4, 512 * 4), torch.bfloat16, device=d1), _FakeCudaTensor((64,), torch.uint8, device=d1))
    assert qsa_obs == [("qsa_launch", 1), ("pack_group", 1)]
    assert env.active == 0

    with pytest.raises(ValueError, match="requires all operands on cuda:1"):
        sharded.run_select(
            reads,
            _FakeCudaTensor((4, 512 * 4), torch.bfloat16, device=d0),
            _FakeCudaTensor((64,), torch.uint8, device=d1),
        )
    assert qsa_obs == [("qsa_launch", 1), ("pack_group", 1)]
    assert env.active == 0

    # Row mode validates device parity between selection.group_ids and send while keeping all-CPU support.
    sharded.mode = "row"
    sharded.run_select(reads, _FakeCudaTensor((4, 512 * 2), torch.bfloat16, device=d1), _FakeCudaTensor((64,), torch.uint8, device=d1))
    with pytest.raises(ValueError, match="requires all operands on cuda:1"):
        sharded.run_select(reads, _FakeCudaTensor((4, 512 * 2), torch.bfloat16, device=d0), _FakeCudaTensor((64,), torch.uint8, device=d1))


def test_qsa_sharded_launch_and_cuda_device_context_skip_torch_cuda_device_under_tracing(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components._cuda_device import cuda_device_context

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    def _forbid_device(dev):
        raise AssertionError(f"torch.cuda.device({dev!r}) must not be called under tracing")

    monkeypatch.setattr(torch.cuda, "device", _forbid_device)

    # 1. FunctionalTensor wrapping FakeTensor(cuda:1) must skip torch.cuda.device.
    with FakeTensorMode():
        fake_cuda = torch.empty((4,), dtype=torch.int32, device="cuda:1")
        with FunctionalTensorMode():
            func_cuda = FunctionalTensor.to_functional(fake_cuda)
            with cuda_device_context(func_cuda.device, tensor=func_cuda):
                pass
            # Also verify no-tensor call inside FakeTensorMode does not touch torch.cuda.device.
            with cuda_device_context(torch.device("cuda:1")):
                pass
        # Escaped FunctionalTensor(FakeTensor) outside FunctionalTensorMode also skips torch.cuda.device.
        with cuda_device_context(func_cuda.device, tensor=func_cuda):
            pass

    # 2. qsa_sharded._launch under make_fx routes to wrap_triton without entering torch.cuda.device.
    wrapped_calls: list[tuple[object, tuple]] = []

    def _fake_wrap_triton(kernel):
        class _Wrapped:
            def __getitem__(self, grid):
                def _invoke(*args, **meta):
                    wrapped_calls.append((kernel, grid))

                return _invoke

        return _Wrapped()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap_triton)
    dummy_kernel = object()

    def _traced_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        qsa_sharded._launch(dummy_kernel, (4,), (a, b), num_warps=4)
        return a + b

    with FakeTensorMode():
        fa = torch.empty((4,), dtype=torch.int32, device="cuda:1")
        fb = torch.empty((4,), dtype=torch.int32, device="cuda:1")
        gm = make_fx(_traced_fn)(fa, fb)
        assert gm is not None
    assert wrapped_calls == [(dummy_kernel, (4,))]
