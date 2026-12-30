# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests and SM120 CUDA parity tests for split-SWA H24 gather and compact window staging."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import compressed_mla, window_indices
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.fixtures import compressed_mla as compressed_mla_fixtures
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention


def _make_metadata(
    *,
    rows: int,
    max_query_tokens: int,
    starts: list[int],
    lengths: list[int],
    state_rows: list[int],
    device: torch.device = torch.device("cpu"),
) -> Metadata:
    tokens = rows * max_query_tokens
    requests = []
    positions = []
    for r in range(rows):
        for col in range(max_query_tokens):
            requests.append(r)
            positions.append(starts[r] + col if col < lengths[r] else -1)
    qsl = [0]
    for length in lengths:
        qsl.append(qsl[-1] + length)
    return Metadata(
        token_ids=torch.zeros((tokens,), dtype=torch.int64, device=device),
        sample_indices=torch.arange(tokens, dtype=torch.int64, device=device),
        query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=device),
        state_rows=torch.tensor(state_rows, dtype=torch.int64, device=device),
        starts=torch.tensor(starts, dtype=torch.int64, device=device),
        lengths=torch.tensor(lengths, dtype=torch.int32, device=device),
        requests=torch.tensor(requests, dtype=torch.int64, device=device),
        positions=torch.tensor(positions, dtype=torch.int64, device=device),
        page_table=torch.zeros((rows, 2), dtype=torch.int32, device=device),
        token_page_table=torch.zeros((tokens, 2), dtype=torch.int32, device=device),
        live_counts=torch.tensor([sum(lengths), rows], dtype=torch.int32, device=device),
        max_query_tokens=max_query_tokens,
    )


def test_compressed_mla_split_swa_capability_gating_and_geometry_validation(monkeypatch) -> None:
    """PreparedCompressedMLA gates swa_history_present fail-closed, validates geometry, and guards prepare()."""
    inv_calls: list[dict[str, object]] = []
    captured_requests: list[dict[str, object]] = []

    def _legacy_inv(*, q, swa_k_cache, indexed_k_cache=None, attn_sink=None, out=None):
        inv_calls.append({"kind": "legacy"})
        return {"kind": "legacy"}

    def _modern_inv(
        *,
        q,
        swa_k_cache,
        indexed_k_cache=None,
        attn_sink=None,
        out=None,
        swa_history_present: bool = False,
    ):
        rec = {"kind": "modern", "swa_history_present": swa_history_present}
        inv_calls.append(rec)
        return rec

    monkeypatch.setattr(compressed_mla.mla, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        compressed_mla.mla,
        "plan",
        lambda caps, *, invocation: SimpleNamespace(
            handle=11,
            request=lambda **kw: captured_requests.append(kw) or ("req", kw),
            scratch_specs=lambda: (),
        ),
    )
    monkeypatch.setattr(compressed_mla, "declare", lambda session, reqs: None)
    monkeypatch.setattr(compressed_mla, "register_finalizer", lambda session, fn, **kw: None)
    monkeypatch.setattr(compressed_mla, "candidate_inputs", lambda fn, **kw: fn)

    query = torch.zeros((4, 24, 512), dtype=torch.bfloat16)
    window = torch.zeros((2, 8 * 528), dtype=torch.uint8)
    indices = torch.zeros((4, 128), dtype=torch.int32)
    lengths = torch.full((4,), 128, dtype=torch.int32)
    sink = torch.zeros((24,), dtype=torch.float32)
    output = torch.zeros((4, 24, 512), dtype=torch.bfloat16)

    # Legacy b12x: probe returns False and swa_history_present=True fails closed.
    monkeypatch.setattr(compressed_mla.mla, "invocation_from_tensors", _legacy_inv)
    assert compressed_mla.supports_split_swa_h24() is False
    with pytest.raises(ValueError, match="swa_history_present"):
        compressed_mla.PreparedCompressedMLA(
            query,
            window,
            indices,
            lengths,
            sink,
            output,
            window_page_size=8,
            session=SimpleNamespace(),
            name="mla_legacy_fail",
            workspace=SimpleNamespace(),
            swa_history_present=True,
        )

    # Default path (swa_history_present=False) skips supports_split_swa_h24() signature inspection.
    monkeypatch.setattr(
        compressed_mla,
        "supports_split_swa_h24",
        lambda: (_ for _ in ()).throw(AssertionError("default path must not probe supports_split_swa_h24")),
    )
    compressed_mla.PreparedCompressedMLA(
        query,
        torch.zeros((2, 128 * 528), dtype=torch.uint8),
        indices,
        lengths,
        sink,
        output,
        window_page_size=128,
        session=SimpleNamespace(),
        name="mla_default",
        workspace=SimpleNamespace(),
    )
    monkeypatch.undo()

    # Re-apply mocks after undo for modern b12x validation and prepare() fail-closed checks.
    monkeypatch.setattr(compressed_mla.mla, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        compressed_mla.mla,
        "plan",
        lambda caps, *, invocation: SimpleNamespace(
            handle=11,
            request=lambda **kw: captured_requests.append(kw) or ("req", kw),
            scratch_specs=lambda: (),
        ),
    )
    monkeypatch.setattr(compressed_mla, "declare", lambda session, reqs: None)
    monkeypatch.setattr(compressed_mla, "register_finalizer", lambda session, fn, **kw: None)
    monkeypatch.setattr(compressed_mla, "candidate_inputs", lambda fn, **kw: fn)
    monkeypatch.setattr(compressed_mla.mla, "invocation_from_tensors", _modern_inv)
    assert compressed_mla.supports_split_swa_h24() is True

    with pytest.raises(ValueError, match="window_page_size \\* 528"):
        compressed_mla.PreparedCompressedMLA(
            query,
            torch.zeros((2, 4 * 528), dtype=torch.uint8),
            indices,
            lengths,
            sink,
            output,
            window_page_size=8,
            session=SimpleNamespace(),
            name="mla_bad_width",
            workspace=SimpleNamespace(),
            swa_history_present=True,
        )
    with pytest.raises(ValueError, match="0 < window_page_size < 128"):
        compressed_mla.PreparedCompressedMLA(
            query,
            torch.zeros((2, 128 * 528), dtype=torch.uint8),
            indices,
            lengths,
            sink,
            output,
            window_page_size=128,
            session=SimpleNamespace(),
            name="mla_bad_page_size",
            workspace=SimpleNamespace(),
            swa_history_present=True,
        )

    captured_requests.clear()
    fake_hist = torch.zeros((1, 128 * 528), dtype=torch.uint8)
    fake_hist_rows = torch.zeros((1,), dtype=torch.int64)
    fake_inputs = SimpleNamespace(
        binding={"q": query},
        window=window,
        indexed=None,
        sink=sink,
        out=output,
        swa_history=fake_hist,
        swa_history_rows=fake_hist_rows,
    )
    monkeypatch.setattr(compressed_mla, "candidate_inputs", lambda fn, **kw: lambda: fake_inputs)
    monkeypatch.setattr(compressed_mla, "planned_scratch", lambda specs, ws: ())
    monkeypatch.setattr(compressed_mla, "prime_owners", lambda *a: ())

    compressed_mla.PreparedCompressedMLA(
        query,
        window,
        indices,
        lengths,
        sink,
        output,
        window_page_size=8,
        session=SimpleNamespace(),
        name="mla_modern",
        workspace=SimpleNamespace(),
        swa_history_present=True,
    )
    assert inv_calls[-1] == {"kind": "modern", "swa_history_present": True}

    # prepare() fails closed if candidate state does not lower to uses_swa_history=True.
    prepare_call = captured_requests[-1]["prepare_call"]
    non_split_state = SimpleNamespace(
        uses_swa_history=False,
        scratch_specs=lambda: (),
        bind_for_preparation=lambda **kw: ("prep_binding", kw),
        run=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not run non-split state")),
    )
    with pytest.raises(RuntimeError, match="uses_swa_history=True"):
        prepare_call(non_split_state)

    prep_runs: list[dict[str, object]] = []
    split_state = SimpleNamespace(
        uses_swa_history=True,
        scratch_specs=lambda: (),
        bind_for_preparation=lambda **kw: ("prep_binding", kw),
        run=lambda binding, **kw: prep_runs.append(kw),
    )
    prepare_call(split_state).run()
    assert prep_runs[-1]["swa_history"] is fake_hist
    assert prep_runs[-1]["swa_history_rows"] is fake_hist_rows


def test_compressed_mla_attend_call_and_benchmark_enforce_split_swa_contract(monkeypatch) -> None:
    """_attend, PreparedCompressedMLA.__call__/_bound_call, and benchmark_call enforce split-SWA contracts."""
    run_calls: list[dict[str, object]] = []
    prepared_state = SimpleNamespace(uses_swa_history=True)

    monkeypatch.setattr(compressed_mla, "plan_from_handle", lambda handle: SimpleNamespace(handle=handle))
    monkeypatch.setattr(compressed_mla, "require_prepared", lambda plan, comp, dev: prepared_state)
    monkeypatch.setattr(compressed_mla.mla, "bind", lambda plan, **kw: ("binding", kw))
    monkeypatch.setattr(compressed_mla.mla, "run", lambda **kw: run_calls.append(kw))

    q = torch.zeros((2, 24, 512), dtype=torch.bfloat16)
    swa = torch.zeros((1, 8 * 528), dtype=torch.uint8)
    idx = torch.zeros((2, 128), dtype=torch.int32)
    lens = torch.full((2,), 128, dtype=torch.int32)
    sink = torch.zeros((24,), dtype=torch.float32)
    out = torch.zeros_like(q)
    scratch = torch.zeros((16,), dtype=torch.uint8)
    hist = torch.zeros((2, 128 * 528), dtype=torch.uint8)
    hist_rows = torch.zeros((1,), dtype=torch.int64)

    # Supplying only one of swa_history / swa_history_rows raises ValueError.
    with pytest.raises(ValueError, match="supplied together"):
        compressed_mla._attend._init_fn(
            q, swa, idx, lens, None, None, None, None, sink, out, scratch, 0.1, 1, hist, None
        )
    with pytest.raises(ValueError, match="supplied together"):
        compressed_mla._attend._init_fn(
            q, swa, idx, lens, None, None, None, None, sink, out, scratch, 0.1, 1, None, hist_rows
        )

    # Split-SWA prepared state requires paired operands and forwards both to mla.run.
    with pytest.raises(ValueError, match="requires swa_history and swa_history_rows"):
        compressed_mla._attend._init_fn(q, swa, idx, lens, None, None, None, None, sink, out, scratch, 0.1, 1)
    compressed_mla._attend._init_fn(
        q, swa, idx, lens, None, None, None, None, sink, out, scratch, 0.1, 1, hist, hist_rows
    )
    assert run_calls[-1]["swa_history"] is hist
    assert run_calls[-1]["swa_history_rows"] is hist_rows

    # Non-split-SWA prepared state rejects supplied swa_history and succeeds when omitted.
    prepared_state.uses_swa_history = False
    with pytest.raises(ValueError, match="require a split-SWA compressed MLA plan"):
        compressed_mla._attend._init_fn(
            q, swa, idx, lens, None, None, None, None, sink, out, scratch, 0.1, 1, hist, hist_rows
        )
    compressed_mla._attend._init_fn(q, swa, idx, lens, None, None, None, None, sink, out, scratch, 0.1, 1)
    assert "swa_history" not in run_calls[-1]
    assert "swa_history_rows" not in run_calls[-1]

    # PreparedCompressedMLA class defaults preserve object.__new__ tests and enforce contract match.
    attend_calls: list[tuple[object, object]] = []
    monkeypatch.setattr(
        compressed_mla,
        "_attend",
        lambda *args: attend_calls.append((args[-2], args[-1])),
    )
    monkeypatch.setattr(compressed_mla, "_attend_mxfp8", lambda *args: None)
    monkeypatch.setattr(compressed_mla, "_attend_mxfp8_wo", lambda *args: None)

    def _make_stub_op(*, functional: bool, swa_history_present: bool | None = None, fused_mxfp8_wo: bool = False):
        op = object.__new__(compressed_mla.PreparedCompressedMLA)
        if swa_history_present is not None:
            op.swa_history_present = swa_history_present
        if fused_mxfp8_wo:
            op.fused_mxfp8_wo = True
        op.plan = SimpleNamespace(handle=1)
        op.scale = 512**-0.5
        op.window = swa
        op.indexed = None
        op.sink = sink
        if functional:
            op.inputs = None
            op.scratch_layout = (((16,), torch.uint8),)
            op.output_layout = (tuple(q.shape), tuple(q.stride()), q.dtype)
            op.mxfp8_bases_layout = (
                ((2, 8), torch.float8_e4m3fn),
                ((2, 1), torch.uint8),
                ((2, 1), torch.uint8),
            )
        else:
            op.query = q
            op.output = out
            op.scratch = scratch
            op.inputs = dict(
                q=q,
                swa_indices=idx,
                swa_lengths=lens,
                indexed_indices=None,
                indexed_lengths=None,
                indexed_page_table=None,
            )
            op.mxfp8_wo_bases = (
                torch.zeros((2, 8), dtype=torch.float8_e4m3fn),
                torch.zeros((2, 1), dtype=torch.uint8),
                torch.zeros((2, 1), dtype=torch.uint8),
            )
            op.positions = torch.zeros((2,), dtype=torch.int64)
            op.cos_sin_cache = torch.zeros((2, 64), dtype=torch.float32)
        return op

    default_op = _make_stub_op(functional=True)
    assert default_op.swa_history_present is False
    assert default_op.fused_mxfp8_wo is False

    for functional in (True, False):
        call_args = (q, idx, lens) if functional else ()
        # Disabled plan (swa_history_present=False): rejects paired or half-paired operands.
        op_disabled = _make_stub_op(functional=functional, swa_history_present=False)
        with pytest.raises(ValueError, match="supplied together"):
            op_disabled(*call_args, swa_history=hist, swa_history_rows=None)
        with pytest.raises(ValueError, match="require a split-SWA compressed MLA plan"):
            op_disabled(*call_args, swa_history=hist, swa_history_rows=hist_rows)
        op_disabled(*call_args)
        assert attend_calls[-1] == (None, None)

        # Enabled plan (swa_history_present=True): rejects omitted or half-paired operands.
        op_enabled = _make_stub_op(functional=functional, swa_history_present=True)
        with pytest.raises(ValueError, match="requires swa_history and swa_history_rows"):
            op_enabled(*call_args)
        with pytest.raises(ValueError, match="supplied together"):
            op_enabled(*call_args, swa_history=None, swa_history_rows=hist_rows)
        op_enabled(*call_args, swa_history=hist, swa_history_rows=hist_rows)
        assert attend_calls[-1] == (hist, hist_rows)

        # fused_mxfp8_wo rejects non-None swa_history even when paired, and succeeds when omitted.
        op_fused = _make_stub_op(functional=functional, swa_history_present=False, fused_mxfp8_wo=True)
        extra_fused = (
            {"positions": torch.zeros((2,), dtype=torch.int64), "cos_sin_cache": torch.zeros((2, 64))}
            if functional
            else {}
        )
        with pytest.raises(ValueError, match="require a split-SWA compressed MLA plan"):
            op_fused(*call_args, swa_history=hist, swa_history_rows=hist_rows, **extra_fused)
        op_fused(*call_args, **extra_fused)

    # benchmark_call forwards swa_history when uses_swa_history=True and fails closed on mismatch.
    bench_runs: list[dict[str, object]] = []
    fake_inputs = SimpleNamespace(
        binding={"q": q},
        fused_mxfp8_wo=False,
        window=swa,
        indexed=None,
        sink=sink,
        out=out,
        swa_history=hist,
        swa_history_rows=hist_rows,
        produce=lambda: None,
    )
    fake_state = SimpleNamespace(
        uses_swa_history=True,
        scratch_specs=lambda: (),
        bind_for_preparation=lambda **kw: ("prep_binding", kw),
        run=lambda binding, **kw: bench_runs.append(kw),
    )
    monkeypatch.setattr(compressed_mla_fixtures, "planned_scratch", lambda specs, ws: scratch)
    call = compressed_mla_fixtures.benchmark_call(
        fake_state, inputs=lambda: fake_inputs, workspace=SimpleNamespace()
    )
    call.run()
    assert bench_runs[-1]["swa_history"] is hist
    assert bench_runs[-1]["swa_history_rows"] is hist_rows

    # Split-SWA fixture with non-split-SWA candidate state fails closed with RuntimeError.
    non_split_state = SimpleNamespace(
        uses_swa_history=False,
        scratch_specs=lambda: (),
        bind_for_preparation=lambda **kw: ("prep_binding", kw),
        run=lambda binding, **kw: bench_runs.append(kw),
    )
    with pytest.raises(RuntimeError, match="uses_swa_history=True"):
        compressed_mla_fixtures.benchmark_call(
            non_split_state, inputs=lambda: fake_inputs, workspace=SimpleNamespace()
        )

    # Split-SWA state with missing fixture history fails closed with ValueError.
    missing_hist_inputs = SimpleNamespace(
        binding={"q": q},
        fused_mxfp8_wo=False,
        window=swa,
        indexed=None,
        sink=sink,
        out=out,
        swa_history=None,
        swa_history_rows=None,
        produce=lambda: None,
    )
    with pytest.raises(ValueError, match="requires swa_history and swa_history_rows"):
        compressed_mla_fixtures.benchmark_call(
            fake_state, inputs=lambda: missing_hist_inputs, workspace=SimpleNamespace()
        )

    # Verify-mode fixture Inputs with swa_history_present=True exercises both <128 and >=128 indices.
    monkeypatch.setattr(
        compressed_mla_fixtures,
        "pack_deepseek_v41_cache_reference",
        lambda values, *, page_size, cache_kind: torch.zeros((1, page_size * 528), dtype=torch.uint8),
    )
    verify_inputs = compressed_mla_fixtures.Inputs(
        q,
        swa,
        None,
        dict(
            q=q,
            swa_indices=idx,
            swa_lengths=lens,
            indexed_indices=None,
            indexed_lengths=None,
            indexed_page_table=None,
        ),
        "deepseek_v41",
        8,
        64,
        swa_history_present=True,
    )
    swa_idx = verify_inputs.binding["swa_indices"]
    assert int((swa_idx < 128).sum().item()) > 0
    assert int((swa_idx >= 128).sum().item()) > 0
    assert int(swa_idx.max().item()) < 128 + 8


def test_window_indices_compact_slots_and_validation() -> None:
    """compact_slots=True requires exact page_size == 128 + max_query_tokens and compacts verify/draft slots."""
    rows, max_q = 2, 4
    tokens = rows * max_q
    meta = _make_metadata(
        rows=rows,
        max_query_tokens=max_q,
        starts=[10, 200],
        lengths=[4, 4],
        state_rows=[3, 7],
    )

    # Case 1: mode="verify", exact staging_tokens == max_query_tokens (page_size = 132).
    page_size = 128 + max_q
    legacy = window_indices.PreparedWindowIndices(meta, mode="verify", tokens=tokens, page_size=page_size, width=128)
    compact = window_indices.PreparedWindowIndices(
        meta, mode="verify", tokens=tokens, page_size=page_size, width=128, compact_slots=True
    )
    out_legacy = legacy(meta)
    out_compact = compact(meta)

    assert out_legacy.window_slots.tolist() == [128, 129, 130, 131, 260, 261, 262, 263]
    assert out_compact.window_slots.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert torch.equal(out_compact.window_indices, out_legacy.window_indices)
    assert torch.equal(out_compact.window_lengths, out_legacy.window_lengths)

    # Case 2: mode="draft" (width = 128 + max_q) with partial lengths and an inactive row (position == -1 -> slot -1).
    draft_meta = _make_metadata(
        rows=3,
        max_query_tokens=max_q,
        starts=[10, 200, 0],
        lengths=[3, 2, 0],
        state_rows=[3, 7, 0],
    )
    draft_tokens = 3 * max_q
    draft_legacy = window_indices.PreparedWindowIndices(
        draft_meta, mode="draft", tokens=draft_tokens, page_size=page_size, width=page_size, compact_slots=False
    )(draft_meta)
    draft_compact = window_indices.PreparedWindowIndices(
        draft_meta, mode="draft", tokens=draft_tokens, page_size=page_size, width=page_size, compact_slots=True
    )(draft_meta)
    assert draft_legacy.window_slots.tolist() == [128, 129, 130, -1, 260, 261, -1, -1, -1, -1, -1, -1]
    assert draft_compact.window_slots.tolist() == [0, 1, 2, -1, 4, 5, -1, -1, -1, -1, -1, -1]
    assert torch.equal(draft_compact.window_indices, draft_legacy.window_indices)
    assert torch.equal(draft_compact.window_lengths, draft_legacy.window_lengths)
    assert draft_compact.window_lengths[8:].tolist() == [0, 0, 0, 0]
    assert (draft_compact.window_indices[8:] == -1).all()
    assert int(draft_compact.window_indices[4, 128].item()) == 260
    assert int(draft_compact.window_indices[4, 129].item()) == 261

    # Case 3: any page_size != 128 + max_query_tokens (both wider and narrower) raises ValueError.
    with pytest.raises(ValueError, match="page_size == 128 \\+ metadata.max_query_tokens"):
        window_indices.PreparedWindowIndices(
            meta, mode="verify", tokens=tokens, page_size=128 + 8, width=128, compact_slots=True
        )
    with pytest.raises(ValueError, match="page_size == 128 \\+ metadata.max_query_tokens"):
        window_indices.PreparedWindowIndices(
            meta, mode="verify", tokens=tokens, page_size=128 + 2, width=128, compact_slots=True
        )

    # Case 4: decode/prefill modes rejected for compact_slots=True.
    with pytest.raises(ValueError, match="compact SWA write slots"):
        window_indices.PreparedWindowIndices(
            meta, mode="decode", tokens=tokens, page_size=128, width=128, compact_slots=True
        )
    with pytest.raises(ValueError, match="compact SWA write slots"):
        window_indices.PreparedWindowIndices(
            meta, mode="prefill", tokens=tokens, page_size=page_size, width=128, compact_slots=True
        )


def test_resolve_split_swa_h24_single_source_and_finalizer_guard(monkeypatch) -> None:
    """resolve_split_swa_h24 agrees for draft/attention layouts, rejects pipelined modes, and fails closed."""
    cuda_dev = torch.device("cuda", 0)
    monkeypatch.setattr(ds_attention, "supports_split_swa_h24", lambda: True)
    monkeypatch.setattr(ds_attention.torch.cuda, "get_device_capability", lambda dev: (12, 0))

    attn_scratch = SimpleNamespace(query=torch.empty((8, 24, 512), dtype=torch.bfloat16))
    draft_scratch = SimpleNamespace(attention=attn_scratch)

    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=8, mode="verify", max_query_tokens=8, mla_compute_mode="bf16", device=cuda_dev
    ) is True
    assert ds_attention.resolve_split_swa_h24(
        scratch=draft_scratch, tokens=6, mode="draft", max_query_tokens=6, mla_compute_mode="bf16", device=cuda_dev
    ) is True
    # Explicit num_q_heads matches the partitioned query_buf head count over scratch.query.
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, num_q_heads=24, tokens=8, mode="verify", max_query_tokens=8,
        mla_compute_mode="bf16", device=cuda_dev,
    ) is True
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, num_q_heads=64, tokens=8, mode="verify", max_query_tokens=8,
        mla_compute_mode="bf16", device=cuda_dev,
    ) is False

    # Legacy PreparedDecoder verify staging + non-compact window_metadata downgrades cleanly to False.
    legacy_meta = SimpleNamespace(compact_slots=False)
    legacy_staging = torch.empty((2, (128 + 8) * 528), dtype=torch.uint8)
    compact_staging = torch.empty((2, 8 * 528), dtype=torch.uint8)
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=16, mode="verify", max_query_tokens=8, mla_compute_mode="bf16",
        device=cuda_dev, window_metadata=legacy_meta, window_staging=legacy_staging, rows=2,
    ) is False
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=16, mode="verify", max_query_tokens=8, mla_compute_mode="bf16",
        device=cuda_dev, window_metadata=None, window_staging=legacy_staging, rows=2,
    ) is False
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=16, mode="verify", max_query_tokens=8, mla_compute_mode="bf16",
        device=cuda_dev, window_metadata=SimpleNamespace(compact_slots=True), window_staging=compact_staging, rows=2,
    ) is True

    # Negative controls: pipelined_mode, wrong mode, heads, compute_mode, device, SM capability, or b12x probe.
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=8, mode="verify", max_query_tokens=8, mla_compute_mode="bf16",
        device=cuda_dev, pipelined_mode="full",
    ) is False
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=8, mode="draft", max_query_tokens=6, mla_compute_mode="bf16",
        device=cuda_dev, pipelined_mode="mla_wo",
    ) is False
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=8, mode="decode", max_query_tokens=8, mla_compute_mode="bf16", device=cuda_dev
    ) is False
    bad_heads = SimpleNamespace(query=torch.empty((8, 16, 512), dtype=torch.bfloat16))
    assert ds_attention.resolve_split_swa_h24(
        scratch=bad_heads, tokens=8, mode="verify", max_query_tokens=8, mla_compute_mode="bf16", device=cuda_dev
    ) is False
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=8, mode="verify", max_query_tokens=8, mla_compute_mode="auto", device=cuda_dev
    ) is False
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=8, mode="verify", max_query_tokens=8, mla_compute_mode="bf16", device=torch.device("cpu")
    ) is False
    monkeypatch.setattr(ds_attention.torch.cuda, "get_device_capability", lambda dev: (12, 1))
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=8, mode="verify", max_query_tokens=8, mla_compute_mode="bf16", device=cuda_dev
    ) is True
    monkeypatch.setattr(ds_attention.torch.cuda, "get_device_capability", lambda dev: (9, 0))
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=8, mode="verify", max_query_tokens=8, mla_compute_mode="bf16", device=cuda_dev
    ) is False
    monkeypatch.setattr(ds_attention.torch.cuda, "get_device_capability", lambda dev: (12, 0))
    monkeypatch.setattr(ds_attention, "supports_split_swa_h24", lambda: False)
    assert ds_attention.resolve_split_swa_h24(
        scratch=attn_scratch, tokens=8, mode="verify", max_query_tokens=8, mla_compute_mode="bf16", device=cuda_dev
    ) is False

    # _finalize_standalone_rope validates split_swa_h24 vs attention.uses_split_swa() in both directions.
    attn = object.__new__(ds_attention.PreparedAttention)
    attn.layer = 0
    attn.mode = "verify"
    attn.split_swa_h24 = True
    attn.attention = SimpleNamespace(uses_split_swa=lambda: False)
    with pytest.raises(RuntimeError, match="split-SWA H24"):
        attn._finalize_standalone_rope()
    attn.split_swa_h24 = False
    attn.attention = SimpleNamespace(uses_split_swa=lambda: True)
    with pytest.raises(RuntimeError, match="split-SWA H24"):
        attn._finalize_standalone_rope()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or not compressed_mla.supports_split_swa_h24(),
    reason="requires FLARE_RUN_CUDA_TESTS=1, a CUDA device, and b12x swa_history_present support",
)
@pytest.mark.parametrize(
    "mode,with_indexed",
    [
        pytest.param("verify", False, id="verify-swa-only"),
        pytest.param("draft", False, id="draft-swa-only"),
        pytest.param("draft", True, id="draft-indexed"),
    ],
)
@torch.no_grad()
def test_split_swa_h24_end_to_end_mla_and_cache_writer_cuda_parity(
    mode: str, with_indexed: bool
) -> None:
    """Contract-matching SM120 GPU parity for verify and draft split-SWA H24 gather under graph replay.

    Exercises:
    - Non-contiguous strided ``swa_history`` sliced from a wider canary-padded backing buffer
      (mirroring ``PagedStateStorage.reserved_region`` / ``ContinuationPool.window``).
    - Both ``mode="verify"`` (``width=128``) and ``mode="draft"`` (``width=128 + max_q``),
      including ``indexed`` compressed KV + ``page_table`` (mirroring ``PreparedDFly2Draft``).
    - ``.functional(session=...)`` + ``torch.compile(..., fullgraph=True)`` + ``torch.cuda.CUDAGraph``
      capture and zero-allocation replay with an inactive row (``length=0, state_row=0``).
    - Falsifiable ``std=1.0`` precision with signal-floor checks and negative controls proving
      that zeroing ``staging_compact[1]`` or ``history_ring[3]`` fails ``blk=1`` parity.
    """
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("split-SWA H24 decode kernel targets SM120/SM121")

    from b12x.attention._shared.mla.compressed_reference import pack_deepseek_v41_cache_reference
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    rows, max_q = 3, 4
    tokens = rows * max_q
    page_size = 128 + max_q
    window_width = page_size if mode == "draft" else 128
    num_state_rows = 5
    gen = torch.Generator(device=device).manual_seed(41099 + (17 if mode == "draft" else 0) + (31 if with_indexed else 0))

    # Row 0 exercises blk=0 partial history; row 1 exercises blk=1 full 128-token history + newly
    # staged tokens at logical indices >= 260; row 2 is inactive (length=0, state_row=0).
    meta = _make_metadata(
        rows=rows,
        max_query_tokens=max_q,
        starts=[10, 200, 0],
        lengths=[max_q, max_q, 0],
        state_rows=[1, 3, 0],
        device=device,
    )
    wi_legacy = window_indices.PreparedWindowIndices(
        meta, mode=mode, tokens=tokens, page_size=page_size, width=window_width, compact_slots=False
    )(meta)
    wi_compact = window_indices.PreparedWindowIndices(
        meta, mode=mode, tokens=tokens, page_size=page_size, width=window_width, compact_slots=True
    )(meta)
    assert torch.equal(wi_compact.window_indices, wi_legacy.window_indices)
    assert torch.equal(wi_compact.window_lengths, wi_legacy.window_lengths)
    assert int(wi_compact.window_indices[max_q : 2 * max_q].max().item()) >= 260
    assert (wi_compact.window_lengths[2 * max_q :] == 0).all()

    # Non-contiguous strided swa_history sliced from a wider canary-filled backing buffer.
    hist_width = 128 * 528
    row_prefix_pad, row_suffix_pad = 4096, 8192
    backing_row_bytes = row_prefix_pad + hist_width + row_suffix_pad
    history_backing = torch.full((num_state_rows, backing_row_bytes), 0xA5, dtype=torch.uint8, device=device)
    history_ring = history_backing[:, row_prefix_pad : row_prefix_pad + hist_width]
    assert not history_ring.is_contiguous()
    assert history_ring.stride(0) == backing_row_bytes > hist_width
    assert history_ring.stride(1) == 1
    assert history_ring.data_ptr() % 16 == 0

    hist_vals = torch.randn((num_state_rows * 128, 512), device=device, generator=gen).bfloat16()
    history_ring.copy_(pack_deepseek_v41_cache_reference(hist_vals, page_size=128, cache_kind="swa"))
    saved_history_backing = history_backing.clone()

    kv_new = torch.randn((tokens, 512), device=device, generator=gen).bfloat16()
    query = torch.randn((tokens, 24, 512), device=device, generator=gen).bfloat16()
    sink = torch.zeros((24,), dtype=torch.float32, device=device)

    indexed_kw: dict[str, object] = {}
    indexed_backing = None
    saved_indexed_backing = None
    indexed_indices = indexed_lengths = page_table = None
    if with_indexed:
        indexed_page_size = 128
        indexed_width = 512
        logical_pages = indexed_width // indexed_page_size
        num_pages = logical_pages + 1
        indexed_vals = torch.randn((num_pages * indexed_page_size, 512), device=device, generator=gen).bfloat16()
        indexed_backing = torch.full(
            (num_pages, indexed_page_size * 288 + 256), 0xB3, dtype=torch.uint8, device=device
        )
        indexed = indexed_backing[:, : indexed_page_size * 288]
        indexed.copy_(
            pack_deepseek_v41_cache_reference(indexed_vals, page_size=indexed_page_size, cache_kind="indexed")
        )
        saved_indexed_backing = indexed_backing.clone()
        indexed_indices = torch.arange(indexed_width, dtype=torch.int32, device=device).expand(tokens, -1).contiguous()
        indexed_lengths = torch.tensor(
            [256] * max_q + [384] * max_q + [0] * max_q, dtype=torch.int32, device=device
        )
        page_table = torch.tensor(
            [[1, 2, 3, 4]] * max_q + [[4, 3, 2, 1]] * max_q + [[0, 0, 0, 0]] * max_q,
            dtype=torch.int32,
            device=device,
        )
        indexed_kw = dict(
            indexed=indexed,
            indexed_indices=indexed_indices,
            indexed_lengths=indexed_lengths,
            page_table=page_table,
            indexed_page_size=indexed_page_size,
        )

    staging_legacy = torch.zeros((rows, page_size * 528), dtype=torch.uint8, device=device)
    staging_compact = torch.zeros((rows, max_q * 528), dtype=torch.uint8, device=device)
    out_legacy = torch.empty_like(query)
    out_compact_example = torch.empty_like(query)
    out_compact = torch.empty_like(query)

    arena = ScratchArena(device)
    graph = torch.cuda.CUDAGraph()
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"split-swa-h24-{mode}-idx{int(with_indexed)}",
        workload_schema=f"heads24-bf16-split-swa-{mode}-idx{int(with_indexed)}",
        numerical_policy="checkpoint",
        compile_workers=2,
    ) as session:
        session.register_scratch(arena)
        writer_leg = compressed_mla.PreparedCompressedCacheWriter(
            kv_new,
            staging_legacy,
            wi_legacy.window_slots,
            page_size=page_size,
            kind="swa",
            session=session,
            name="writer_legacy",
            history=history_ring,
            history_rows=meta.state_rows,
            snapshot_tokens=128,
        )
        writer_cmp = compressed_mla.PreparedCompressedCacheWriter(
            kv_new,
            staging_compact,
            wi_compact.window_slots,
            page_size=max_q,
            kind="swa",
            session=session,
            name="writer_compact",
        ).functional(session=session, cache=None)
        mla_leg = compressed_mla.PreparedCompressedMLA(
            query,
            staging_legacy,
            wi_legacy.window_indices,
            wi_legacy.window_lengths,
            sink,
            out_legacy,
            window_page_size=page_size,
            mode="decode",
            decode_row_capacity=tokens,
            session=session,
            name="mla_legacy",
            workspace=arena,
            compute_mode="bf16",
            swa_history_present=False,
            **indexed_kw,
        )
        mla_cmp = compressed_mla.PreparedCompressedMLA(
            query,
            staging_compact,
            wi_compact.window_indices,
            wi_compact.window_lengths,
            sink,
            out_compact_example,
            window_page_size=max_q,
            mode="decode",
            decode_row_capacity=tokens,
            session=session,
            name="mla_compact",
            workspace=arena,
            compute_mode="bf16",
            swa_history_present=True,
            **indexed_kw,
        ).functional(session=session, window=None)
        session.tune(show_progress=False)
        assert mla_leg.uses_split_swa() is False
        assert mla_cmp.uses_split_swa() is True

        # Legacy snapshot baseline.
        out_legacy.fill_(float("nan"))
        writer_leg(kv_new)
        mla_leg()
        torch.cuda.synchronize(device)

        def forward_compact():
            writer_cmp(kv_new, wi_compact.window_slots, cache=staging_compact)
            attended = mla_cmp(
                query,
                wi_compact.window_indices,
                wi_compact.window_lengths,
                indexed_indices=indexed_indices,
                indexed_lengths=indexed_lengths,
                page_table=page_table,
                window=staging_compact,
                swa_history=history_ring,
                swa_history_rows=meta.state_rows,
            )
            out_compact.copy_(attended)

        with torch._inductor.config.patch(compile_threads=2):
            compiled = torch.compile(forward_compact, fullgraph=True)
            compiled()
        torch.cuda.synchronize(device)

        with session.capture(), torch.cuda.graph(graph):
            compiled()
        try:
            out_compact.fill_(float("nan"))
            before = torch.cuda.memory_stats(device)
            graph.replay()
            torch.cuda.synchronize(device)
            after = torch.cuda.memory_stats(device)
            for key in (
                "allocation.all.allocated",
                "allocation.all.freed",
                "segment.all.allocated",
                "segment.all.freed",
            ):
                assert before[key] == after[key]

            # Active rows (including blk=1 specifically) have strong non-trivial signal.
            active_rows = slice(0, 2 * max_q)
            blk0_rows = slice(0, max_q)
            blk1_rows = slice(max_q, 2 * max_q)
            inactive_rows = slice(2 * max_q, tokens)

            assert out_legacy[active_rows].abs().amax(-1).min() > 0.05
            assert out_legacy[blk1_rows].abs().amax(-1).min() > 0.05
            torch.testing.assert_close(out_compact, out_legacy, atol=0.035, rtol=0.035)
            # Inactive row (length=0, state_row=0) stays strictly zeroed and backings stay unmutated.
            assert not out_legacy[inactive_rows].count_nonzero()
            assert not out_compact[inactive_rows].count_nonzero()
            assert torch.equal(history_backing, saved_history_backing)
            if indexed_backing is not None:
                assert torch.equal(indexed_backing, saved_indexed_backing)

            # Negative control 1: zeroing blk=1 compact staging must break blk=1 parity while isolating blk=0/2.
            saved_staging_blk1 = staging_compact[1].clone()
            staging_compact[1].zero_()
            out_corrupt_stage = mla_cmp(
                query,
                wi_compact.window_indices,
                wi_compact.window_lengths,
                indexed_indices=indexed_indices,
                indexed_lengths=indexed_lengths,
                page_table=page_table,
                window=staging_compact,
                swa_history=history_ring,
                swa_history_rows=meta.state_rows,
            )
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_corrupt_stage[blk0_rows], out_legacy[blk0_rows], atol=0.035, rtol=0.035)
            assert not out_corrupt_stage[inactive_rows].count_nonzero()
            with pytest.raises(AssertionError):
                torch.testing.assert_close(out_corrupt_stage[blk1_rows], out_legacy[blk1_rows], atol=0.035, rtol=0.035)
            staging_compact[1].copy_(saved_staging_blk1)

            # Negative control 2: zeroing blk=1 persistent strided history (state_row=3) must break blk=1 parity.
            history_ring[3].zero_()
            out_corrupt_hist = mla_cmp(
                query,
                wi_compact.window_indices,
                wi_compact.window_lengths,
                indexed_indices=indexed_indices,
                indexed_lengths=indexed_lengths,
                page_table=page_table,
                window=staging_compact,
                swa_history=history_ring,
                swa_history_rows=meta.state_rows,
            )
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_corrupt_hist[blk0_rows], out_legacy[blk0_rows], atol=0.035, rtol=0.035)
            assert not out_corrupt_hist[inactive_rows].count_nonzero()
            with pytest.raises(AssertionError):
                torch.testing.assert_close(out_corrupt_hist[blk1_rows], out_legacy[blk1_rows], atol=0.035, rtol=0.035)
        finally:
            graph.reset()
