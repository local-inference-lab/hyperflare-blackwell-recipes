# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for PreparedPagedAttention capacity and schedule wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.attention.paged.schedule import schedule_nbytes
from hyperflare_recipes.components import paged_attention
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.paged_schedule import PreparedPagedSchedules


def _stub_paged_backend(monkeypatch, *, max_work_items: int, max_partial_rows: int):
    captured = {}
    capacity = SimpleNamespace(
        max_work_items=max_work_items,
        max_partial_rows=max_partial_rows,
    )
    fake_plan = SimpleNamespace(request=lambda **kwargs: kwargs)

    monkeypatch.setattr(paged_attention.paged, "decode_graph_capacity", lambda **kwargs: capacity)
    monkeypatch.setattr(paged_attention.paged, "verify_graph_capacity", lambda **kwargs: capacity)
    monkeypatch.setattr(paged_attention.paged, "extend_graph_capacity", lambda **kwargs: capacity)

    def record_plan(caps, *, invocation):
        captured["caps"] = caps
        captured["invocation"] = invocation
        return fake_plan

    monkeypatch.setattr(paged_attention.paged, "plan", record_plan)
    monkeypatch.setattr(paged_attention, "declare", lambda session, requests: None)
    monkeypatch.setattr(paged_attention, "register_finalizer", lambda session, fn, **kwargs: None)
    return captured


@pytest.mark.parametrize("mode", ["prefill", "extend"])
@pytest.mark.parametrize("msa", [False, True], ids=["dense", "msa"])
def test_extend_and_prefill_partial_row_budget_and_schedule_registration(monkeypatch, mode, msa):
    captured = _stub_paged_backend(monkeypatch, max_work_items=376, max_partial_rows=1089)
    rows, pages_per_req = 33, 33
    q = torch.zeros((rows, 16, 128), dtype=torch.bfloat16)
    key = torch.zeros((pages_per_req + 1, 128, 1, 128), dtype=torch.float8_e4m3fn)
    value = torch.zeros_like(key)
    pages = torch.zeros((1, pages_per_req), dtype=torch.int32)
    lengths = torch.tensor([4099], dtype=torch.int32)
    cu = torch.tensor([0, rows], dtype=torch.int32)
    output = torch.zeros_like(q)
    unit = torch.ones((1,), dtype=torch.float32)
    selected = torch.full((1, rows, 16), -1, dtype=torch.int32) if msa else None
    schedules = PreparedPagedSchedules(lengths, cu, 1)

    op = PreparedPagedAttention(
        q,
        key,
        value,
        pages,
        lengths,
        cu,
        output,
        k_descale=unit,
        v_descale=unit,
        selected_blocks=selected,
        mode=mode,
        width=1,
        session=None,
        workspace=None,
        name=f"attn.{mode}.{'msa' if msa else 'dense'}",
        schedules=schedules,
    )

    caps = captured["caps"]
    invocation = captured["invocation"]
    assert caps.mode == "extend"
    assert caps.max_total_q == rows
    assert caps.max_work_items == 376
    assert caps.max_partial_rows == (0 if msa else 1089)
    assert caps.msa_block_sparse is msa
    assert caps.msa_union_tile is msa
    assert "force_split_kv" not in invocation
    assert "query_len" not in invocation
    assert schedules.components == [op]
    assert op.schedule_storage is schedules.storage
    assert schedules.storage.shape == (1, schedule_nbytes(caps))


@pytest.mark.parametrize(
    "mode,width,rows,expect_registered",
    [
        ("verify", 6, 14, True),
        ("decode", 1, 2, False),
    ],
)
def test_msa_decode_and_verify_preserve_split_kv_budgets_and_schedule_gate(
    monkeypatch, mode, width, rows, expect_registered
):
    captured = _stub_paged_backend(monkeypatch, max_work_items=64, max_partial_rows=100)
    batch, pages_per_req = 2, 33
    q = torch.zeros((rows, 16, 128), dtype=torch.bfloat16)
    key = torch.zeros((pages_per_req + 1, 128, 1, 128), dtype=torch.float8_e4m3fn)
    value = torch.zeros_like(key)
    pages = torch.zeros((batch, pages_per_req), dtype=torch.int32)
    lengths = torch.full((batch,), 4099, dtype=torch.int32)
    cu = torch.tensor([0, width, batch * width], dtype=torch.int32)
    output = torch.zeros_like(q)
    unit = torch.ones((1,), dtype=torch.float32)
    selected = torch.full((1, rows, 16), -1, dtype=torch.int32)
    schedules = PreparedPagedSchedules(lengths, cu, 1)

    op = PreparedPagedAttention(
        q,
        key,
        value,
        pages,
        lengths,
        cu,
        output,
        k_descale=unit,
        v_descale=unit,
        selected_blocks=selected,
        mode=mode,
        width=width,
        session=None,
        workspace=None,
        name=f"attn.{mode}.msa",
        schedules=schedules,
    )

    caps = captured["caps"]
    invocation = captured["invocation"]
    schedule_rows = batch * width if mode == "verify" else rows
    assert caps.mode == mode
    assert caps.max_total_q == max(schedule_rows, rows)
    assert caps.max_work_items == max(64, schedule_rows * 32)
    assert caps.max_partial_rows == max(100, schedule_rows * 32)
    assert caps.msa_block_sparse is True
    assert caps.msa_union_tile is False
    assert invocation["force_split_kv"] is True
    if mode == "verify":
        assert invocation["query_len"] == width
    else:
        assert "query_len" not in invocation
    if expect_registered:
        assert schedules.components == [op]
        assert op.schedule_storage is schedules.storage
    else:
        assert schedules.components == []
        assert op.schedule_storage is None


@pytest.mark.parametrize("cache_dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8", "bf16"])
@pytest.mark.parametrize("caller_owned_placeholders", [False, True], ids=["plan_owned", "caller_owned"])
def test_kv_writer_dummy_scale_only_for_bf16_caller_owned_placeholders(
    monkeypatch, cache_dtype, caller_owned_placeholders
):
    captured = {}
    recorded_prepare_calls = []
    recorded_runs = []

    class _FakePlan:
        def request(self, *, name, prepare_call):
            captured["request_name"] = name
            captured["prepare_call"] = prepare_call
            return SimpleNamespace(name=name, prepare_call=prepare_call)

    fake_plan = _FakePlan()

    def record_plan(caps):
        captured["caps"] = caps
        return fake_plan

    monkeypatch.setattr(paged_attention.paged_kv_write, "plan", record_plan)
    monkeypatch.setattr(paged_attention, "declare", lambda session, requests: None)
    monkeypatch.setattr(
        paged_attention.paged_kv_write,
        "run",
        lambda plan, **kwargs: recorded_runs.append((plan, kwargs)),
    )

    key = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    value = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    key_cache = torch.zeros((2, 16, 2, 128), dtype=cache_dtype)
    value_cache = torch.zeros((2, 16, 2, 128), dtype=cache_dtype)
    slots = torch.arange(4, dtype=torch.int64)

    writer = PreparedPagedKVWriter(
        key,
        value,
        key_cache,
        value_cache,
        slots,
        session=None,
        name="kv_write.test",
        caller_owned_placeholders=caller_owned_placeholders,
    )

    expect_dummy = caller_owned_placeholders and cache_dtype == torch.bfloat16
    assert captured["caps"].kv_dtype == cache_dtype
    assert captured["caps"].caller_owned_placeholders is caller_owned_placeholders
    assert ("dummy_scale" in writer.arguments) is expect_dummy
    if expect_dummy:
        assert writer.arguments["dummy_scale"].shape == (1,)
        assert writer.arguments["dummy_scale"].dtype == torch.float32

    fake_state = SimpleNamespace(run=lambda **kwargs: recorded_prepare_calls.append(kwargs))
    captured["prepare_call"](fake_state).run()
    assert len(recorded_prepare_calls) == 1
    assert ("dummy_scale" in recorded_prepare_calls[0]) is expect_dummy

    writer()
    assert len(recorded_runs) == 1
    assert recorded_runs[0][0] is fake_plan
    assert ("dummy_scale" in recorded_runs[0][1]) is expect_dummy

    functional = writer.functional()
    functional(key, value, slots)
    assert len(recorded_runs) == 2
    assert recorded_runs[1][0] is fake_plan
    if expect_dummy:
        fn_dummy = recorded_runs[1][1]["dummy_scale"]
        assert isinstance(fn_dummy, torch.Tensor)
        assert fn_dummy.shape == (1,) and fn_dummy.dtype == torch.float32
        assert fn_dummy.data_ptr() != writer.arguments["dummy_scale"].data_ptr()
    else:
        assert recorded_runs[1][1]["dummy_scale"] is None


@pytest.mark.parametrize("caller_owned_placeholders", [False, True], ids=["plan_owned", "caller_owned"])
def test_kv_writer_nvfp4_never_passes_dummy_scale(monkeypatch, caller_owned_placeholders):
    captured = {}
    recorded_prepare_calls = []
    recorded_runs = []

    class _FakePlan:
        def request(self, *, name, prepare_call):
            captured["prepare_call"] = prepare_call
            return SimpleNamespace(name=name, prepare_call=prepare_call)

    fake_plan = _FakePlan()
    monkeypatch.setattr(paged_attention.paged_kv_write, "plan", lambda caps: (captured.setdefault("caps", caps), fake_plan)[1])
    monkeypatch.setattr(paged_attention, "declare", lambda session, requests: None)
    monkeypatch.setattr(
        paged_attention.paged_kv_write,
        "run",
        lambda plan, **kwargs: recorded_runs.append((plan, kwargs)),
    )

    key = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    value = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    key_cache = torch.zeros((2, 16, 2, 64), dtype=torch.uint8)
    value_cache = torch.zeros((2, 16, 2, 64), dtype=torch.uint8)
    k_scales = torch.zeros((2, 16, 2, 8), dtype=torch.uint8)
    v_scales = torch.zeros((2, 16, 2, 8), dtype=torch.uint8)
    slots = torch.arange(4, dtype=torch.int64)

    writer = PreparedPagedKVWriter(
        key,
        value,
        key_cache,
        value_cache,
        slots,
        k_scales=k_scales,
        v_scales=v_scales,
        session=None,
        name="kv_write.nvfp4",
        caller_owned_placeholders=caller_owned_placeholders,
    )

    assert captured["caps"].kv_dtype == "nvfp4_4o6k"
    assert "dummy_scale" not in writer.arguments

    fake_state = SimpleNamespace(run=lambda **kwargs: recorded_prepare_calls.append(kwargs))
    captured["prepare_call"](fake_state).run()
    assert "dummy_scale" not in recorded_prepare_calls[0]

    writer()
    writer.functional()(key, value, slots)
    assert len(recorded_runs) == 2
    assert "dummy_scale" not in recorded_runs[0][1]
    assert "dummy_scale" not in recorded_runs[1][1]
