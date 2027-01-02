# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wiring tests for DeepSeek V4.1 sparse selection and query overlap."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
from b12x.quantization import mxfp8
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.components import projection_overlap
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention


def _fake_mxfp8_linear_weight(out_features: int, in_features: int) -> MXFP8LinearWeight:
    values = torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn)
    scale_rows = torch.full((1, out_features, in_features // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    row_tiles = (out_features + 127) // 128
    k_tiles = (in_features + 127) // 128
    scale_mma_phys = torch.full((1, row_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8)
    scale_mma = scale_mma_phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    rows = mxfp8.MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma)
    return MXFP8LinearWeight(
        weight=rows,
        out_features=out_features,
        in_features=in_features,
        padded_in_features=in_features,
    )


def test_attention_joins_indexer_before_selection_and_query_after():
    tokens, num_requests, blocks = 4, 2, 16
    selector_calls: list[dict] = []
    events: list[str] = []

    class _Selector:
        cache = torch.zeros(1)

        def __call__(self, iq, iw, pages, lengths, active, **kwargs):
            events.append("selector")
            selector_calls.append(dict(pages=pages, quantized=kwargs.get("quantized")))
            return torch.zeros((tokens, 512), dtype=torch.int32)

    class _Concurrent:
        has_indexer = True

        def start(self, query_low, source, layer_angles, *, index_angles=None, encoded_bases=None, anchors=()):
            events.append("start")
            return ("pending",)

        def finish_indexer(self, pending, dependency, *, global_dependency=None):
            events.append("finish_indexer")
            assert pending == ("pending",)
            assert global_dependency is selector.cache
            iq_flat = torch.zeros((tokens, 32 * 128), dtype=torch.bfloat16)
            iw = torch.ones((tokens, 32), dtype=torch.float32)
            return iq_flat, iw, ((torch.zeros(1), torch.zeros(1)),)

        def finish(self, pending, dependency, *, global_dependency=None):
            events.append("finish")
            assert pending == ("pending",)
            assert dependency.shape == (tokens, 512)
            return torch.zeros((tokens, 4, 4), dtype=torch.bfloat16)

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
    attn.concurrent_query = _Concurrent()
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

    token_page_table = torch.arange(tokens * blocks, dtype=torch.int32).view(tokens, blocks)
    metadata = SimpleNamespace(
        starts=torch.zeros(num_requests, dtype=torch.int64),
        state_rows=torch.arange(num_requests, dtype=torch.int64),
        token_page_table=token_page_table,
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

    attn._run(torch.zeros((tokens, 16), dtype=torch.bfloat16), metadata, (None, None, None), indices=indices)
    assert events == [
        "start",
        "window_writer",
        "global_kv",
        "finish_indexer",
        "selector",
        "finish",
        "attention",
        "output_projection",
    ]
    assert len(selector_calls) == 1
    torch.testing.assert_close(selector_calls[0]["pages"], token_page_table, rtol=0, atol=0)
    assert selector_calls[0]["quantized"] is not None


@pytest.mark.parametrize("preencoded", [False, True])
def test_concurrent_attention_aux_runs_indexer_before_qb_and_splits_joins(monkeypatch, preencoded):
    events: list[str] = []

    class _FakeEvent:
        def record(self, stream):
            events.append(f"event.record:{stream.name}")

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_stream(self, other):
            events.append(f"{self.name}.wait_stream:{other.name}")

        def wait_event(self, event):
            events.append(f"{self.name}.wait_event")

    main_stream = _FakeStream("main")
    aux_stream = _FakeStream("aux")

    @contextmanager
    def _stream_ctx(s):
        events.append(f"enter:{s.name}")
        yield
        events.append(f"exit:{s.name}")

    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda handle, device=None: aux_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)
    monkeypatch.setattr(
        projection_overlap,
        "_run_mxfp8_with_rope",
        lambda *args, **kwargs: events.append(f"mxfp8_rope:plan={args[8]}"),
    )
    monkeypatch.setattr(
        projection_overlap,
        "_run_encoded_with_rope",
        lambda *args, **kwargs: events.append(f"encoded_rope:plan={args[6]}"),
    )

    from hyperflare_recipes.components import sm103_projection
    from b12x.attention import dsa_indexer as dsa
    from b12x.preparation import types as b12x_types

    iw_scale = float(128 ** -0.5 * 32 ** -0.5)
    iw_plan_obj = SimpleNamespace(query=SimpleNamespace(alpha=iw_scale))

    def _fake_plan_from_handle(plan_handle):
        if plan_handle == 303:
            return iw_plan_obj
        return f"sel-{plan_handle}"

    def _fake_bf16_out(src, w, out, plan_handle, **kwargs):
        # Mirror b12x bf16_gemv semantics: `bf16_out` applies `plan.query.alpha` directly.
        plan = b12x_types.plan_from_handle(plan_handle)
        out.fill_(2.0 * plan.query.alpha)
        events.append(f"bf16_out:plan={plan_handle}")

    monkeypatch.setattr(sm103_projection, "bf16_out", _fake_bf16_out)
    monkeypatch.setattr(b12x_types, "plan_from_handle", _fake_plan_from_handle)

    iw_seen_at_quantize: list[float] = []

    def _fake_quantize(plan, q_slice, *, q_mxfp4, q_scales):
        events.append(f"quantize:{plan}")
        iw_seen_at_quantize.append(float(iw_out[0, 0].item()))

    monkeypatch.setattr(dsa, "quantize_q_mxfp4", _fake_quantize)

    class _Owner:
        def __init__(self, event):
            self.index_ready_event = event

    owner = _Owner(_FakeEvent())
    handle = 999_001
    projection_overlap._AUX_INDEXED_OWNERS[handle] = owner
    try:
        rows = 4
        query_low = torch.zeros((rows, 128), dtype=torch.bfloat16)
        source = torch.zeros((rows, 128), dtype=torch.bfloat16)
        layer_angles = torch.zeros((rows, 64), dtype=torch.float32)
        index_angles = torch.zeros((rows, 64), dtype=torch.float32)
        w = torch.zeros((128, 128), dtype=torch.uint8)
        s = torch.zeros((128, 4), dtype=torch.uint8)
        q_out = torch.zeros((rows, 512), dtype=torch.bfloat16)
        iq_out = torch.zeros((rows, 32 * 128), dtype=torch.bfloat16)
        iw_out = torch.zeros((rows, 32), dtype=torch.float32)
        packed_list = [torch.zeros((rows, 32, 64), dtype=torch.uint8)]
        scales_list = [torch.zeros((rows, 32, 4), dtype=torch.uint8)]
        workspace = torch.zeros(64, dtype=torch.uint8)
        q_vb = torch.zeros((rows, 128), dtype=torch.float8_e4m3fn) if preencoded else None
        q_mb = torch.zeros((rows, 4), dtype=torch.uint8) if preencoded else None

        projection_overlap._start_attn_aux_indexed(
            query_low, source, layer_angles, index_angles,
            w, s, None, None, 0, 101, q_vb, q_mb,
            w, s, None, None, 0, 202,
            w, 303,
            q_out, iq_out, iw_out, packed_list, scales_list,
            [404], [0], [rows], workspace,
            512, 128, 64, 777, handle,
        )
        expected_q = "encoded_rope:plan=101" if preencoded else "mxfp8_rope:plan=101"
        assert events == [
            "aux.wait_stream:main",
            "enter:aux",
            "mxfp8_rope:plan=202",
            "bf16_out:plan=303",
            "quantize:sel-404",
            "event.record:aux",
            expected_q,
            "exit:aux",
        ]
        # Verify `iw_out` is scaled once by `1/64` (`128**-0.5 * 32**-0.5`), not double-scaled (`1/4096`).
        assert iw_seen_at_quantize == [pytest.approx(2.0 * iw_scale)]
        assert iw_seen_at_quantize[0] != pytest.approx(2.0 * iw_scale * iw_scale)

        events.clear()
        dep = torch.zeros(1)
        projection_overlap._join_attn_aux_indexer(
            query_low, source, index_angles, dep, dep,
            iq_out, iw_out, packed_list, scales_list, 777, handle,
        )
        assert events == ["main.wait_event"]

        events.clear()
        projection_overlap._join_attn_aux_indexed(
            query_low, layer_angles, dep, q_vb, None, q_mb, q_out, workspace, 777, handle,
        )
        assert events == ["main.wait_stream:aux"]

        # Without a recorded event (e.g., skipped/non-CUDA fallback or collected owner),
        # start and finish_indexer succeed without KeyError and fall back to stream sync.
        events.clear()
        projection_overlap._AUX_INDEXED_OWNERS.pop(handle, None)
        projection_overlap._start_attn_aux_indexed(
            query_low, source, layer_angles, index_angles,
            w, s, None, None, 0, 101, q_vb, q_mb,
            w, s, None, None, 0, 202,
            w, 303,
            q_out, iq_out, iw_out, packed_list, scales_list,
            [404], [0], [rows], workspace,
            512, 128, 64, 777, handle,
        )
        assert handle not in projection_overlap._PENDING_INDEX_EVENTS
        events.clear()
        projection_overlap._join_attn_aux_indexer(
            query_low, source, index_angles, dep, dep,
            iq_out, iw_out, packed_list, scales_list, 777, handle,
        )
        assert events == ["main.wait_stream:aux"]

        # Calling finish without finish_indexer clears any pending index event.
        projection_overlap._AUX_INDEXED_OWNERS[handle] = owner
        events.clear()
        projection_overlap._start_attn_aux_indexed(
            query_low, source, layer_angles, index_angles,
            w, s, None, None, 0, 101, q_vb, q_mb,
            w, s, None, None, 0, 202,
            w, 303,
            q_out, iq_out, iw_out, packed_list, scales_list,
            [404], [0], [rows], workspace,
            512, 128, 64, 777, handle,
        )
        assert handle in projection_overlap._PENDING_INDEX_EVENTS
        events.clear()
        projection_overlap._join_attn_aux_indexed(
            query_low, layer_angles, dep, q_vb, None, q_mb, q_out, workspace, 777, handle,
        )
        assert handle not in projection_overlap._PENDING_INDEX_EVENTS
        assert events == ["main.wait_stream:aux"]

        # An exception during q_b after recording the event clears the pending event.
        def _boom(*args, **kwargs):
            if (args[6] if preencoded else args[8]) == 101:
                raise RuntimeError("injected q_b failure")
            events.append("iq_ok")

        monkeypatch.setattr(
            projection_overlap,
            "_run_encoded_with_rope" if preencoded else "_run_mxfp8_with_rope",
            _boom,
        )
        with pytest.raises(RuntimeError, match="injected q_b failure"):
            projection_overlap._start_attn_aux_indexed(
                query_low, source, layer_angles, index_angles,
                w, s, None, None, 0, 101, q_vb, q_mb,
                w, s, None, None, 0, 202,
                w, 303,
                q_out, iq_out, iw_out, packed_list, scales_list,
                [404], [0], [rows], workspace,
                512, 128, 64, 777, handle,
            )
        assert handle not in projection_overlap._PENDING_INDEX_EVENTS
    finally:
        projection_overlap._AUX_INDEXED_OWNERS.pop(handle, None)
        projection_overlap._PENDING_INDEX_EVENTS.pop(handle, None)


def test_concurrent_attention_aux_registers_selector_qb_parallel_scratch(monkeypatch):
    registered_pairs: list[tuple] = []

    class _FakeArena(ScratchArena):
        def __init__(self):
            self._stream = SimpleNamespace(cuda_stream=888)

        @property
        def auxiliary_stream(self):
            return self._stream

        def register_parallel(self, *plans):
            registered_pairs.append(plans)

    monkeypatch.setattr(projection_overlap, "register_finalizer", lambda *args, **kwargs: None)
    arena = _FakeArena()
    q_plan, iq_plan, iw_plan, main_plan, sel_plan = ("q", "iq", "iw", "main", "sel")
    q_b = SimpleNamespace(
        bias=None,
        encoded=None,
        quantizer_plan=None,
        weight=_fake_mxfp8_linear_weight(128, 128),
        activation_scale=None,
        plan=q_plan,
        output=torch.zeros((4, 128), dtype=torch.bfloat16),
    )
    index_query = SimpleNamespace(
        bias=None,
        encoded=None,
        weight=_fake_mxfp8_linear_weight(128, 128),
        activation_scale=None,
        plan=iq_plan,
        output=torch.zeros((4, 128), dtype=torch.bfloat16),
    )
    index_weight = SimpleNamespace(
        bias=None,
        weight=torch.zeros((32, 128), dtype=torch.bfloat16),
        plan=iw_plan,
        output=torch.zeros((4, 32), dtype=torch.float32),
    )
    selector = SimpleNamespace(plan=sel_plan)

    aux = projection_overlap.ConcurrentAttentionAux(
        q_b,
        parallel_plans=(main_plan,),
        session=object(),
        workspace=arena,
        index_query=index_query,
        index_weight=index_weight,
        selectors=(selector,),
        selector_rows=ds_attention.INDEXER_QUERY_ROWS,
    )
    assert (sel_plan, q_plan) in registered_pairs
    assert (sel_plan, iq_plan) not in registered_pairs
    assert (sel_plan, iw_plan) not in registered_pairs
    assert sel_plan in aux.selector_plans
    assert sel_plan not in aux.parallel_plans
    assert aux.handle in projection_overlap._AUX_INDEXED_OWNERS


@pytest.mark.parametrize("functional", [False, True])
def test_concurrent_attention_aux_refresh_respects_frozen_arena(monkeypatch, functional):
    """ScratchArena.finalize stays within frozen capacity when index_query scratch exceeds q_b."""
    class _SizedPlan:
        def __init__(self, nbytes: int, handle: int):
            self._nbytes = nbytes
            self.handle = handle

        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=self._nbytes)

    arena = ScratchArena(torch.device("cpu"), overlap=True)
    monkeypatch.setattr(ScratchArena, "auxiliary_stream", property(lambda self: SimpleNamespace(cuda_stream=888)))
    session_finalizers = []

    def _fake_register_finalizer(session, callback, *, workspace=None):
        if workspace is not None:
            workspace.register_finalizer(callback)
        else:
            session_finalizers.append(callback)

    monkeypatch.setattr(projection_overlap, "register_finalizer", _fake_register_finalizer)

    # Geometry matching q_b smaller than index_query and selector larger than main.
    q_plan = _SizedPlan(200_000, 1)
    iq_plan = _SizedPlan(400_000, 2)
    iw_plan = _SizedPlan(16_000, 3)
    main_plan = _SizedPlan(100_000, 4)
    sel_plan = _SizedPlan(1_600_000, 5)

    def _make_proj(plan, weight, out_shape, dtype=torch.bfloat16):
        obj = SimpleNamespace(
            bias=None, encoded=None, quantizer_plan=None, weight=weight,
            activation_scale=None, plan=plan, output=torch.zeros(out_shape, dtype=dtype),
        )
        obj.functional = lambda *, session=None: obj
        return obj

    q_b = _make_proj(q_plan, _fake_mxfp8_linear_weight(128, 128), (4, 128))
    index_query = _make_proj(iq_plan, _fake_mxfp8_linear_weight(128, 128), (4, 128))
    index_weight = _make_proj(iw_plan, torch.zeros((32, 128), dtype=torch.bfloat16), (4, 32), torch.float32)
    selector = SimpleNamespace(plan=sel_plan, functional=lambda *, session=None: selector)

    aux = projection_overlap.ConcurrentAttentionAux(
        q_b,
        parallel_plans=(main_plan,),
        session=object(),
        workspace=arena,
        index_query=index_query,
        index_weight=index_weight,
        selectors=(selector,),
        selector_rows=ds_attention.INDEXER_QUERY_ROWS,
    )
    if functional:
        aux.functional(session=object())
    required = arena.parallel_nbytes(lambda plan: plan.memory_requirements().scratch_nbytes)
    # Must not over-reserve aligned(sel_plan) + aligned(iq_plan).
    assert required < ((sel_plan._nbytes + 255) // 256 * 256) + ((iq_plan._nbytes + 255) // 256 * 256)
    arena.reserve(required)
    arena.freeze()
    arena.finalize()
    if functional:
        assert aux.workspace is None
        assert len(session_finalizers) == 1
    else:
        assert aux.workspace is not None and aux.q_workspace is not None


@pytest.mark.parametrize("with_flags", [False, True])
def test_concurrent_attention_aux_start_scales_index_weight_once(monkeypatch, with_flags):
    """ConcurrentAttentionAux.start applies index_weight alpha once (1/64), never twice (1/4096)."""
    from b12x.attention import dsa_indexer as dsa
    from b12x.gemm import bf16_gemv
    from b12x.preparation import types as b12x_types
    from hyperflare_recipes.components import sm103_projection

    class _FakeStream:
        def wait_stream(self, other):
            pass

        def wait_event(self, event):
            pass

    @contextmanager
    def _stream_ctx(s):
        yield

    fake_stream = _FakeStream()
    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda handle, device=None: fake_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: fake_stream)
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)
    monkeypatch.setattr(projection_overlap, "_run_mxfp8_with_rope", lambda *args, **kwargs: None)
    monkeypatch.setattr(projection_overlap, "order_barrier", lambda *args, **kwargs: None)
    monkeypatch.setattr(dsa, "quantize_q_mxfp4", lambda *args, **kwargs: None)

    rows, hidden, heads = 4, 128, 32
    iw_scale = float(128 ** -0.5 * 32 ** -0.5)  # 1 / 64
    source = torch.ones((rows, hidden), dtype=torch.bfloat16)
    iw_weight = torch.full((heads, hidden), 0.5, dtype=torch.bfloat16)
    iw_out_template = torch.empty((rows, heads), dtype=torch.bfloat16)
    # Build a real b12x GemvQuery matching DeepSeek-V4.1's UnquantizedProjection(alpha=1/64).
    iw_query = bf16_gemv.query_from_call(source, iw_weight, out=iw_out_template, alpha=iw_scale)
    assert iw_query.alpha == pytest.approx(1.0 / 64.0)
    iw_plan = SimpleNamespace(query=iw_query)

    monkeypatch.setattr(
        b12x_types,
        "plan_from_handle",
        lambda h: iw_plan if h == 303 else SimpleNamespace(handle=h),
    )

    bf16_kwargs: list[dict] = []

    def _fake_bf16_out(src, w, out, plan_handle, **kwargs):
        bf16_kwargs.append(dict(kwargs))
        plan = b12x_types.plan_from_handle(plan_handle)
        out.copy_((src.float() @ w.float().T * plan.query.alpha).to(out.dtype))

    monkeypatch.setattr(sm103_projection, "bf16_out", _fake_bf16_out)

    flag_buf = torch.zeros(4, dtype=torch.uint32)
    aux = object.__new__(projection_overlap.ConcurrentAttentionAux)
    aux.has_indexer = True
    aux.q_preencoded = False
    aux.q_layout = ((rows, 512), (512, 1), torch.bfloat16)
    aux.iq_layout = ((rows, heads * 128), (heads * 128, 1), torch.bfloat16)
    aux.iw_layout = ((rows, heads), (heads, 1), torch.bfloat16)
    aux.quant_layouts = (
        (((rows, heads, 64), (heads * 64, 64, 1), torch.uint8),
         ((rows, heads, 4), (heads * 4, 4, 1), torch.uint8)),
    )
    aux.workspace_nbytes = 64
    aux.q_weights = (torch.zeros((512, hidden), dtype=torch.uint8), torch.zeros((512, 4), dtype=torch.uint8))
    aux.q_gain = None
    aux.q_act_scale = None
    aux.q_scale_kind = 0
    aux.q_handle = 101
    aux.iq_weights = (torch.zeros((heads * 128, hidden), dtype=torch.uint8), torch.zeros((heads * 128, 4), dtype=torch.uint8))
    aux.iq_gain = None
    aux.iq_act_scale = None
    aux.iq_scale_kind = 0
    aux.iq_handle = 202
    aux.iw_weight = iw_weight
    aux.iw_handle = 303
    aux.selector_handles = [404]
    aux.selector_starts = [0]
    aux.selector_ends = [rows]
    aux.q_head_dim = 512
    aux.iq_head_dim = 128
    aux.rope_dim = 64
    aux.stream_handle = 777
    aux.handle = 999_002
    aux.flag_tensors = [flag_buf] if with_flags else []
    aux.flag_indices = [-1, -1, 0] if with_flags else []

    query_low = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    layer_angles = torch.zeros((rows, 64), dtype=torch.float32)
    index_angles = torch.zeros((rows, 64), dtype=torch.float32)

    try:
        pending = aux.start(query_low, source, layer_angles, index_angles=index_angles)
        dep = torch.zeros(1)
        _, iw_out, _ = aux.finish_indexer(pending, dep)
        aux.finish(pending, dep)
    finally:
        projection_overlap._PENDING_INDEX_EVENTS.pop(aux.handle, None)

    assert len(bf16_kwargs) == 1
    if with_flags:
        assert bf16_kwargs[0]["flags"] is flag_buf
        assert "workspace" in bf16_kwargs[0]
    else:
        assert bf16_kwargs[0] == {}

    # Raw dot product per element is hidden * 1.0 * 0.5 = 64.0; scaled once by 1/64 gives 1.0 (not 1/64).
    expected_once = torch.full((rows, heads), 64.0 * iw_scale, dtype=torch.bfloat16)
    wrong_twice = torch.full((rows, heads), 64.0 * iw_scale * iw_scale, dtype=torch.bfloat16)
    torch.testing.assert_close(iw_out, expected_once, rtol=0, atol=0)
    assert not torch.allclose(iw_out, wrong_twice)
