# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for shared benchmark fixtures in PreparedGroupedOutputProjection."""

import gc
from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from b12x.gemm import wo_projection
from b12x.quantization import mxfp8
from hyperflare_recipes.components import attention_output
from ignition.preparation.tuning import RecordedPreparationSession


def _stub_input_storage_shapes(tokens: int, groups: int, group_width: int):
    values_shape = (tokens, group_width) if groups == 1 else (groups, tokens, group_width)
    scale_rows_shape = (groups, tokens, group_width // 32)
    m_pad = ((tokens + 127) // 128) * 128
    k_pad = ((group_width // 32 + 3) // 4) * 4
    scale_mma_shape = (groups, m_pad, k_pad)
    return values_shape, scale_rows_shape, scale_mma_shape


def _stub_input_rows_from_bases(values, scale_rows, scale_mma, *, groups: int):
    return SimpleNamespace(
        values=values if groups == 1 else values.reshape(-1, values.shape[-1]),
        scale_rows=scale_rows,
        scale_mma=scale_mma,
        bases=(values, scale_rows, scale_mma),
    )


def _fake_weights(*, groups: int = 2, group_width: int = 512, rank: int = 128, hidden: int = 256):
    empty_vals = torch.empty((1, 32), dtype=torch.float8_e4m3fn)
    empty_scales = torch.empty((1, 1), dtype=torch.uint8)
    rows = mxfp8.MXFP8Rows(empty_vals, empty_scales, empty_scales)
    return wo_projection.Weights(
        wo_a=rows,
        wo_b=rows,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )


_DEFAULT_SESSION = object()


def _build_projection(monkeypatch, mode: str, *, session=_DEFAULT_SESSION):
    tokens, groups, heads_per_group, nope_dim, rope_dim, hidden = 16, 2, 1, 448, 64, 256
    group_width = heads_per_group * (nope_dim + rope_dim)
    captured = {}

    class _FakePlan:
        def request(self, *, name, prepare_call, benchmark_call):
            captured["name"] = name
            captured["prepare_call"] = prepare_call
            captured["benchmark_call"] = benchmark_call
            return self

        def scratch_specs(self):
            return (SimpleNamespace(shape=(256,), dtype=torch.uint8, nbytes=256, device=torch.device("cpu")),)

    monkeypatch.setattr(wo_projection, "plan", lambda caps, invocation=None: _FakePlan())
    monkeypatch.setattr(wo_projection, "input_storage_shapes", _stub_input_storage_shapes, raising=False)
    monkeypatch.setattr(wo_projection, "input_rows_from_bases", _stub_input_rows_from_bases, raising=False)
    monkeypatch.setattr(wo_projection, "run_prequantized_out", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(wo_projection, "run_inv_rope_out", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(attention_output, "declare", lambda _session, _reqs: None)
    monkeypatch.setattr(attention_output, "register_finalizer", lambda _session, _fn, workspace=None: None)

    weights = _fake_weights(groups=groups, group_width=group_width, hidden=hidden)
    output = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    session = object() if session is _DEFAULT_SESSION else session

    if mode == "prequantized":
        val_shape, sr_shape, sm_shape = _stub_input_storage_shapes(tokens, groups, group_width)
        bases = (
            torch.zeros(val_shape, dtype=torch.float8_e4m3fn),
            torch.zeros(sr_shape, dtype=torch.uint8),
            torch.zeros(sm_shape, dtype=torch.uint8),
        )
        source = _stub_input_rows_from_bases(*bases, groups=groups)
        source.values = torch.zeros((tokens, group_width), dtype=torch.float8_e4m3fn)
        attention_output.PreparedGroupedOutputProjection(
            source, weights, output, session=session, name="test.wo.prequant",
            workspace=None, prequantized=True,
        )
    elif mode == "inv_rope":
        source = torch.zeros((tokens, groups * heads_per_group, nope_dim + rope_dim), dtype=torch.bfloat16)
        positions = torch.arange(tokens, dtype=torch.int32)
        cos_sin = torch.zeros((tokens, rope_dim), dtype=torch.float32)
        attention_output.PreparedGroupedOutputProjection(
            source, weights, output, session=session, name="test.wo.inv_rope",
            workspace=None, inv_rope=True, heads_per_group=heads_per_group,
            nope_dim=nope_dim, rope_dim=rope_dim, positions=positions, cos_sin_cache=cos_sin,
        )
    elif mode == "plain":
        source = torch.zeros((tokens, groups, group_width), dtype=torch.bfloat16)
        attention_output.PreparedGroupedOutputProjection(
            source, weights, output, session=session, name="test.wo.plain", workspace=None,
        )
    else:
        raise AssertionError(f"unexpected mode: {mode}")

    bound_inputs = []

    def _bind(**kwargs):
        bound_inputs.append(kwargs)
        return SimpleNamespace(**kwargs)

    def _run_prequantized(**kwargs):
        bound_inputs.append(kwargs)

    state = SimpleNamespace(
        scratch_specs=lambda: (
            SimpleNamespace(shape=(256,), dtype=torch.uint8, nbytes=256, device=torch.device("cpu")),
        ),
        bind=_bind,
        bind_inv_rope=_bind,
        run=lambda _binding: None,
        run_inv_rope=lambda _binding: None,
        run_prequantized=_run_prequantized,
    )
    return captured["benchmark_call"], state, bound_inputs, source, output


@pytest.mark.parametrize("mode", ["prequantized", "inv_rope", "plain"])
def test_benchmark_shares_single_session_fixture_and_releases_after_race(monkeypatch, mode):
    """Concurrent candidates share one weak-referenced fixture and release it when trials drop."""
    release_calls = []

    class _FakeRecordedSession(RecordedPreparationSession):
        def __init__(self):
            pass

        def release_benchmark_cache(self):
            release_calls.append(True)

    session = _FakeRecordedSession()
    benchmark_call, state, bound_inputs, source, output = _build_projection(
        monkeypatch, mode, session=session,
    )

    first = benchmark_call(state)
    second = benchmark_call(state)
    third = benchmark_call(state)

    holder = first.owners[0]
    assert isinstance(holder, attention_output._BenchmarkFixture)
    assert second.owners[0] is holder
    assert third.owners[0] is holder
    assert first.output is second.output is third.output
    assert first.output.data_ptr() != output.data_ptr()
    # Acquiring the shared fixture evicts any prior operator's cached fixture once per race.
    assert len(release_calls) == 1

    # Mutating the shared input is restored cleanly by produce() without touching declaration tensors.
    if mode == "prequantized":
        vals, _sr, _sm, seed_vals, _rows, _out = holder.items
        vals.zero_()
        first.produce()
        assert torch.equal(vals.view(torch.uint8), seed_vals.view(torch.uint8))
        assert torch.all(source.values.view(torch.uint8) == 0)
    else:
        values, _out, seed, *_ = holder.items
        values.zero_()
        first.produce()
        assert torch.equal(values, seed)
        assert torch.all(source == 0)
    assert torch.all(output == 0)

    weak_holder = ref(holder)
    bound_inputs.clear()
    del holder, first, second, third
    gc.collect()
    assert weak_holder() is None

    # A subsequent race allocates a new fixture and flushes any prior session cache entry again.
    next_race = benchmark_call(state)
    assert isinstance(next_race.owners[0], attention_output._BenchmarkFixture)
    assert len(release_calls) == 2


def test_prequantized_benchmark_allocates_seed_vals_in_bfloat16(monkeypatch):
    """Prequantized benchmark fixture generates random seed values in bfloat16 rather than float32."""
    randn_dtypes = []
    real_randn = torch.randn

    def _recording_randn(*args, **kwargs):
        randn_dtypes.append(kwargs.get("dtype", torch.get_default_dtype()))
        return real_randn(*args, **kwargs)

    monkeypatch.setattr(torch, "randn", _recording_randn)
    benchmark_call, state, _bound_inputs, _source, _output = _build_projection(monkeypatch, "prequantized")

    first = benchmark_call(state)
    second = benchmark_call(state)
    assert first.owners[0] is second.owners[0]
    assert randn_dtypes == [torch.bfloat16]

    vals, _sr, _sm, seed_vals, _rows, _out = first.owners[0].items
    assert seed_vals.dtype == torch.float8_e4m3fn
    assert vals.dtype == torch.float8_e4m3fn
    first.produce()
    assert torch.isfinite(vals.float()).all()
    assert vals.float().count_nonzero() > 0


@pytest.mark.parametrize("mode", ["prequantized", "inv_rope", "plain"])
def test_benchmark_accepts_session_none_without_error(monkeypatch, mode):
    """Passing session=None directly succeeds without AttributeError and preserves BF16 prequantized seeding."""
    randn_dtypes = []
    real_randn = torch.randn

    def _recording_randn(*args, **kwargs):
        randn_dtypes.append(kwargs.get("dtype", torch.get_default_dtype()))
        return real_randn(*args, **kwargs)

    monkeypatch.setattr(torch, "randn", _recording_randn)
    benchmark_call, state, _bound_inputs, _source, _output = _build_projection(
        monkeypatch, mode, session=None,
    )

    first = benchmark_call(state)
    second = benchmark_call(state)
    assert isinstance(first.owners[0], attention_output._BenchmarkFixture)
    assert second.owners[0] is first.owners[0]
    assert randn_dtypes == [torch.bfloat16]
    if mode == "prequantized":
        vals, _sr, _sm, seed_vals, _rows, _out = first.owners[0].items
        assert vals.dtype == seed_vals.dtype == torch.float8_e4m3fn
    first.produce()
