# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests verifying component CompileJobs use CompileJob.DEVICE_ORDINAL."""

from __future__ import annotations

import importlib
import pickle
from types import SimpleNamespace

import pytest
import torch
from b12x._lib.compile_pool import CompileJob
from b12x.preparation import DetectedDevice, DeviceIdentity, plan_compile_jobs

from hyperflare_recipes.components import (
    decode_gemv,
    gated_norm_preparation,
    image_sliding_attention,
    inkling2_router_ops,
    inkling2_vec_residual,
    megamoe_staging,
    msa_attention,
    qk_norm_rope,
    region_selection,
    selected_attention,
    sm103_batched_wv,
    tether,
    wide_paged_decode,
    window_attention,
)


def _detected(ordinal: int, *, cc: tuple[int, int] = (12, 1), sms: int = 48) -> DetectedDevice:
    return DetectedDevice(
        ordinal=ordinal,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=cc,
            sm_count=sms,
            product_name="GB10" if cc == (12, 1) else "GB300",
        ),
    )


def _assert_plan_uses_device_ordinal(
    plan,
    *,
    tactic,
    ordinal_arg_index: int,
    monkeypatch: pytest.MonkeyPatch,
    cc: tuple[int, int] = (12, 1),
    sms: int = 48,
) -> None:
    dev0 = _detected(0, cc=cc, sms=sms)
    dev1 = _detected(1, cc=cc, sms=sms)
    config = SimpleNamespace(tactic=tactic)

    jobs_0 = plan_compile_jobs(plan, config, dev0)
    jobs_1 = plan_compile_jobs(plan, config, dev1)

    assert len(jobs_0) == 1
    job = jobs_0[0]
    assert job.args[ordinal_arg_index] is CompileJob.DEVICE_ORDINAL
    assert jobs_0 == jobs_1
    assert pickle.dumps(jobs_0, protocol=5) == pickle.dumps(jobs_1, protocol=5)

    module_name, func_name = job.factory.split(":", 1)
    target_mod = importlib.import_module(module_name)
    seen_ordinals: list[int] = []

    def _fake_compile(*args, **kwargs):
        seen_ordinals.append(args[ordinal_arg_index])
        return {}

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(target_mod, func_name, _fake_compile)
    jobs_1[0].invoke()
    assert seen_ordinals == [3]


def _noop(*_args, **_kwargs) -> None:
    return None


def _first_tactic(contract, query, dev=None):
    return next(iter(contract.choices(query, _detected(0) if dev is None else dev)))[1].tactic


def test_decode_gemv_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    query = decode_gemv.DecodeGemvQuery(
        rows=1,
        in_features=512,
        out_features=16384,
        has_bias=True,
    )
    plan = decode_gemv.decode_gemv_plan(query, torch.device("cpu"))
    tactic = next(
        c.tactic for _k, c in decode_gemv.DECODE_GEMV_CONTRACT.choices(query, _detected(0)) if c.tactic[0] != "torch"
    )
    _assert_plan_uses_device_ordinal(plan, tactic=tactic, ordinal_arg_index=2, monkeypatch=monkeypatch)


def test_gated_norm_compile_job_and_unindexed_cuda_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gated_norm_preparation, "declare", _noop)
    tensors = (
        torch.empty((4, 8, 64), dtype=torch.bfloat16, device="cpu"),
        torch.empty((4, 8, 64), dtype=torch.bfloat16, device="cpu"),
        torch.empty((64,), dtype=torch.bfloat16, device="cpu"),
        torch.empty((4, 8, 64), dtype=torch.bfloat16, device="cpu"),
        torch.ones((1,), dtype=torch.int32, device="cpu"),
    )
    options = {"HEAD_DIM": 64, "HEAD_BLOCK": 4, "EPS": 1e-6}
    plan = gated_norm_preparation.declare_norm(tensors, options, session=None, name="gated_norm")
    _assert_plan_uses_device_ordinal(plan, tactic=4, ordinal_arg_index=2, monkeypatch=monkeypatch)

    # Verify materialize resolves unindexed torch.device("cuda") lazily and preserves explicit cuda:1.
    seen: list[object] = []
    monkeypatch.setattr(
        gated_norm_preparation, "compile_norm", lambda payload, warps, ordinal: seen.append(ordinal) or {}
    )
    monkeypatch.setattr(gated_norm_preparation, "load_programs", lambda _prog: None)
    monkeypatch.setattr(gated_norm_preparation, "attach_programs", lambda state, *_progs: state)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)

    def _stub_tensor(shape, stride, dtype, device):
        return SimpleNamespace(shape=shape, stride=lambda: stride, dtype=dtype, device=device)

    unindexed_args = tuple(
        _stub_tensor(tuple(t.shape), tuple(t.stride()), t.dtype, torch.device("cuda")) for t in tensors
    )
    plan_unindexed = gated_norm_preparation.declare_norm(unindexed_args, options, session=None, name="gated_norm.unidx")
    plan_unindexed._materialize(SimpleNamespace(config=SimpleNamespace(tactic=4)), _detected(0))
    assert seen == [2]

    seen.clear()
    monkeypatch.setattr(
        torch.cuda, "current_device", lambda: (_ for _ in ()).throw(AssertionError("should not query current_device"))
    )
    indexed_args = tuple(
        _stub_tensor(tuple(t.shape), tuple(t.stride()), t.dtype, torch.device("cuda", 1)) for t in tensors
    )
    plan_indexed = gated_norm_preparation.declare_norm(indexed_args, options, session=None, name="gated_norm.idx")
    plan_indexed._materialize(SimpleNamespace(config=SimpleNamespace(tactic=4)), _detected(1))
    assert seen == [1]


def test_image_sliding_attention_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(image_sliding_attention, "declare", _noop)
    dev = torch.device("cpu")
    op = image_sliding_attention.PreparedImageSlidingAttention(
        q=torch.empty((4, 8, 128), dtype=torch.bfloat16, device=dev),
        k_cache=torch.empty((4, 128, 2, 128), dtype=torch.bfloat16, device=dev),
        v_cache=torch.empty((4, 128, 2, 128), dtype=torch.bfloat16, device=dev),
        page_table=torch.zeros((2, 4), dtype=torch.int32, device=dev),
        positions=torch.zeros((4,), dtype=torch.int64, device=dev),
        image_span_end=torch.zeros((4,), dtype=torch.int32, device=dev),
        row_request=torch.zeros((4,), dtype=torch.int32, device=dev),
        output=torch.empty((4, 8, 128), dtype=torch.bfloat16, device=dev),
        window=256,
        session=None,
        workspace=None,
        name="img_slide",
    )
    tactic = _first_tactic(image_sliding_attention.CONTRACT, op.plan.query)
    _assert_plan_uses_device_ordinal(op.plan, tactic=tactic, ordinal_arg_index=2, monkeypatch=monkeypatch)


def test_inkling2_router_ops_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inkling2_router_ops, "declare", _noop)
    dev = torch.device("cpu")
    op = inkling2_router_ops.PreparedInkling2SplitKRouter(
        source=torch.empty((4, 512), dtype=torch.bfloat16, device=dev),
        weight=torch.empty((128, 512), dtype=torch.bfloat16, device=dev),
        bias=torch.empty((128,), dtype=torch.float32, device=dev),
        session=None,
        name="inkling2.router",
        route_scale=1.0,
    )
    tactic = _first_tactic(inkling2_router_ops.SPLITK_ROUTER_CONTRACT, op.query)
    _assert_plan_uses_device_ordinal(op.plan, tactic=tactic, ordinal_arg_index=2, monkeypatch=monkeypatch)


def test_inkling2_vec_residual_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inkling2_vec_residual, "declare", _noop)
    monkeypatch.setattr(inkling2_vec_residual, "supports_vec_residual_mix", lambda *_args, **_kwargs: True)
    dev = torch.device("cpu")
    op = inkling2_vec_residual.PreparedVecResidualMix(
        source=torch.empty((4, 256), dtype=torch.bfloat16, device=dev),
        queries=torch.empty((2, 256), dtype=torch.float32, device=dev),
        norms=tuple(torch.ones((256,), dtype=torch.bfloat16, device=dev) for _ in range(2)),
        sources=2,
        eps=1e-6,
        addend=False,
        session=SimpleNamespace(),
        name="inkling2.vec_res",
    )
    tactic = _first_tactic(inkling2_vec_residual.VEC_RESIDUAL_MIX_CONTRACT, op.query)
    _assert_plan_uses_device_ordinal(op.plan, tactic=tactic, ordinal_arg_index=2, monkeypatch=monkeypatch)


def test_megamoe_staging_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(megamoe_staging, "declare", _noop)
    dev = torch.device("cpu")
    tier = SimpleNamespace(
        rows=4,
        control=torch.zeros((4,), dtype=torch.int32, device=dev),
        device_views=(
            torch.zeros((4, 64), dtype=torch.uint8, device=dev),
            torch.zeros((0,), dtype=torch.uint8, device=dev),
            torch.zeros((0,), dtype=torch.uint8, device=dev),
            torch.zeros((0,), dtype=torch.uint8, device=dev),
        ),
        indirection=True,
    )
    mapping = torch.arange(4, dtype=torch.int32, device=dev)
    op = megamoe_staging.PreparedExpertStage(
        tier=tier,
        stream=None,
        mapping=mapping,
        host_experts=(0, 1, 2, 3),
        session=SimpleNamespace(),
        workspace=None,
        name="megamoe.stage",
        min_cold=2,
    )
    tactic = _first_tactic(megamoe_staging.CONTRACT, op.query)
    _assert_plan_uses_device_ordinal(op.plan, tactic=tactic, ordinal_arg_index=1, monkeypatch=monkeypatch)


def test_msa_attention_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(msa_attention, "declare", _noop)
    dev = torch.device("cpu")
    rows, hq, hkv, hi, dim = 4, 8, 2, 4, 128
    projected = torch.empty((rows, (hq + 2 * hkv + hi + 1) * dim), dtype=torch.bfloat16, device=dev)
    norms = tuple(torch.ones((dim,), dtype=torch.bfloat16, device=dev) for _ in range(4))
    inverse = torch.ones((dim // 4,), dtype=torch.float32, device=dev)
    metadata = SimpleNamespace(
        requests=torch.zeros((rows,), dtype=torch.int32, device=dev),
        positions=torch.arange(rows, dtype=torch.int64, device=dev),
        page_table=torch.zeros((1, 4), dtype=torch.int32, device=dev),
    )
    op = msa_attention.PreparedPackedAttention(
        projected,
        *norms,
        inverse,
        metadata,
        torch.empty((rows, hq, dim), dtype=torch.bfloat16, device=dev),
        torch.empty((rows, hi, dim), dtype=torch.float8_e4m3fn, device=dev),
        torch.empty((4, 128, hkv, dim), dtype=torch.bfloat16, device=dev),
        torch.empty((4, 128, hkv, dim), dtype=torch.bfloat16, device=dev),
        torch.empty((4, 128, dim), dtype=torch.float8_e4m3fn, device=dev),
        epsilon=1e-6,
        session=None,
        name="msa.packed",
    )
    tactic = _first_tactic(msa_attention.PACKED, op.plan.query)
    _assert_plan_uses_device_ordinal(op.plan, tactic=tactic, ordinal_arg_index=2, monkeypatch=monkeypatch)


def test_qk_norm_rope_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qk_norm_rope, "declare", _noop)
    dev = torch.device("cpu")
    rows, hq, hkv, dim = 4, 8, 2, 128
    metadata = SimpleNamespace(
        requests=torch.zeros((rows,), dtype=torch.int32, device=dev),
        positions=torch.arange(rows, dtype=torch.int64, device=dev),
        page_table=torch.zeros((1, 4), dtype=torch.int32, device=dev),
    )
    op = qk_norm_rope.PreparedQKNormRoPE(
        projected=torch.empty((rows, (hq + 2 * hkv) * dim), dtype=torch.bfloat16, device=dev),
        qw=torch.ones((dim,), dtype=torch.bfloat16, device=dev),
        kw=torch.ones((dim,), dtype=torch.bfloat16, device=dev),
        inverse=torch.ones((dim // 2,), dtype=torch.float32, device=dev),
        metadata=metadata,
        query=torch.empty((rows, hq, dim), dtype=torch.bfloat16, device=dev),
        key=torch.empty((rows, hkv, dim), dtype=torch.bfloat16, device=dev),
        epsilon=1e-6,
        session=None,
        name="qk_norm_rope",
    )
    tactic = _first_tactic(qk_norm_rope.CONTRACT, op.plan.query)
    _assert_plan_uses_device_ordinal(op.plan, tactic=tactic, ordinal_arg_index=2, monkeypatch=monkeypatch)


def test_region_selection_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(region_selection, "declare", _noop)
    monkeypatch.setattr(region_selection, "register_finalizer", _noop)
    dev = torch.device("cpu")
    tokens, groups, heads = 4, 2, 4
    metadata = SimpleNamespace(
        requests=torch.zeros((tokens,), dtype=torch.int32, device=dev),
        positions=torch.arange(tokens, dtype=torch.int64, device=dev),
        lengths=torch.full((1,), 512, dtype=torch.int32, device=dev),
        page_table=torch.zeros((1, 64), dtype=torch.int32, device=dev),
    )
    op = region_selection.PreparedRegionSelection(
        query=torch.empty((tokens, groups, heads, 256), dtype=torch.float8_e4m3fn, device=dev),
        weights=torch.empty((tokens, groups, heads), dtype=torch.float32, device=dev),
        cache=torch.empty((64, 16, 256), dtype=torch.float8_e4m3fn, device=dev),
        metadata=metadata,
        selected=torch.empty((tokens, groups, 512), dtype=torch.int32, device=dev),
        ratio=8,
        session=SimpleNamespace(),
        workspace=None,
        name="region.select",
    )
    tactic = _first_tactic(region_selection.CONTRACT, op.plan.query)
    _assert_plan_uses_device_ordinal(op.plan, tactic=tactic, ordinal_arg_index=1, monkeypatch=monkeypatch)


def test_selected_attention_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(selected_attention, "declare", _noop)
    monkeypatch.setattr(selected_attention, "register_finalizer", _noop)
    dev = torch.device("cpu")
    rows, hq, hkv, dim = 4, 16, 2, 256
    op = selected_attention.PreparedSelectedAttention(
        query=torch.empty((rows, hq, dim), dtype=torch.bfloat16, device=dev),
        key=torch.empty((8, 128, hkv, dim), dtype=torch.bfloat16, device=dev),
        value=torch.empty((8, 128, hkv, dim), dtype=torch.bfloat16, device=dev),
        pages=torch.zeros((1, 8), dtype=torch.int32, device=dev),
        requests=torch.zeros((rows,), dtype=torch.int32, device=dev),
        positions=torch.arange(rows, dtype=torch.int64, device=dev),
        selected=torch.zeros((rows, hkv, 512), dtype=torch.int32, device=dev),
        output=torch.empty((rows, hq, dim), dtype=torch.bfloat16, device=dev),
        session=SimpleNamespace(),
        workspace=None,
        name="selected.attn",
    )
    tactic = _first_tactic(selected_attention.CONTRACT, op.plan.query)
    _assert_plan_uses_device_ordinal(op.plan, tactic=tactic, ordinal_arg_index=3, monkeypatch=monkeypatch)


def test_sm103_batched_wv_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    query = sm103_batched_wv.LowLatencyFP8BatchedWvQuery(
        rows=8,
        groups=8,
        out_head_dim=1024,
        group_in_dim=4096,
    )
    plan = sm103_batched_wv.low_latency_batched_wv_plan(query, torch.device("cpu"))
    _assert_plan_uses_device_ordinal(
        plan,
        tactic=("sm103_triton", 128),
        ordinal_arg_index=1,
        monkeypatch=monkeypatch,
        cc=(10, 3),
        sms=148,
    )


def test_tether_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.components.test_tether import _tether_config

    dev = torch.device("cpu")
    cfg = _tether_config()
    k_cache = torch.zeros((1, 64, 2, 256), dtype=torch.float8_e4m3fn, device=dev)
    v_cache = torch.zeros_like(k_cache)
    qsa_state = SimpleNamespace(main_k_cache=k_cache, main_v_cache=v_cache)
    layer_weights = SimpleNamespace(
        ctx_q_norm=torch.zeros((256,), dtype=torch.bfloat16, device=dev),
        ctx_q_proj=torch.zeros((2048, 2048), dtype=torch.bfloat16, device=dev),
        ctx_o_proj=torch.zeros((2048, 2048), dtype=torch.bfloat16, device=dev),
    )
    monkeypatch.setattr(tether, "_tether_projection", lambda *_args, **_kwargs: (lambda x: x))
    monkeypatch.setattr(tether, "declare", _noop)
    monkeypatch.setattr(tether, "register_finalizer", _noop)
    op = tether.PreparedTetherCrossAttention(
        layer_weights,
        qsa_state,
        torch.ones((1,), dtype=torch.float32, device=dev),
        torch.ones((1,), dtype=torch.float32, device=dev),
        cfg,
        batch=4,
        k_blk=7,
        inv_freq=torch.ones((32,), dtype=torch.float32, device=dev),
        max_cache_pages=128,
        examples={},
        session=SimpleNamespace(autotune=True, autotune_effort="default"),
        name="tether.b4",
        workspace=None,
    )
    tactic = _first_tactic(tether.TETHER_CROSS_ATTN_CONTRACT, op.query)
    _assert_plan_uses_device_ordinal(op.plan, tactic=tactic, ordinal_arg_index=2, monkeypatch=monkeypatch)


def test_wide_paged_decode_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wide_paged_decode, "declare", _noop)
    monkeypatch.setattr(wide_paged_decode, "register_finalizer", _noop)
    dev = torch.device("cpu")
    op = wide_paged_decode.PreparedWidePagedDecode(
        q=torch.empty((4, 8, 512), dtype=torch.bfloat16, device=dev),
        k_cache=torch.empty((4, 128, 2, 512), dtype=torch.bfloat16, device=dev),
        v_lo_cache=torch.empty((4, 128, 2, 256), dtype=torch.bfloat16, device=dev),
        v_hi_cache=torch.empty((4, 128, 2, 256), dtype=torch.bfloat16, device=dev),
        page_table=torch.zeros((4, 4), dtype=torch.int32, device=dev),
        cache_seqlens=torch.full((4,), 64, dtype=torch.int32, device=dev),
        cu_seqlens_q=torch.arange(5, dtype=torch.int32, device=dev),
        output=torch.empty((4, 8, 512), dtype=torch.bfloat16, device=dev),
        width=1,
        session=SimpleNamespace(),
        workspace=None,
        name="wide_paged",
    )
    tactic = _first_tactic(wide_paged_decode.CONTRACT, op.plan.query)
    _assert_plan_uses_device_ordinal(op.plan, tactic=tactic, ordinal_arg_index=2, monkeypatch=monkeypatch)


def test_window_attention_compile_job_uses_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(window_attention, "declare", _noop)
    monkeypatch.setattr(window_attention, "register_finalizer", _noop)
    dev = torch.device("cpu")
    rows, hq, hkv, dim = 4, 8, 2, 256
    metadata = SimpleNamespace(
        requests=torch.zeros((rows,), dtype=torch.int32, device=dev),
        positions=torch.arange(rows, dtype=torch.int64, device=dev),
        starts=torch.zeros((1,), dtype=torch.int64, device=dev),
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32, device=dev),
        state_rows=torch.zeros((1, 1), dtype=torch.int32, device=dev),
    )
    op = window_attention.PreparedWindowAttention(
        query=torch.empty((rows, hq, dim), dtype=torch.bfloat16, device=dev),
        key=torch.empty((rows, hkv, dim), dtype=torch.bfloat16, device=dev),
        value=torch.empty((rows, hkv, dim), dtype=torch.bfloat16, device=dev),
        history_key=torch.empty((4, 128, hkv, dim), dtype=torch.bfloat16, device=dev),
        history_value=torch.empty((4, 128, hkv, dim), dtype=torch.bfloat16, device=dev),
        metadata=metadata,
        output=torch.empty((rows, hq, dim), dtype=torch.bfloat16, device=dev),
        session=SimpleNamespace(),
        workspace=None,
        name="window.attn",
    )
    tactic = _first_tactic(window_attention.CONTRACT, op.plan.query)
    _assert_plan_uses_device_ordinal(op.plan, tactic=tactic, ordinal_arg_index=2, monkeypatch=monkeypatch)
