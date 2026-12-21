# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, validation, and preparation wiring tests for Tether paged KV cross-attention."""

from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation.tuning import AutotuneEffort, CandidateIterator
from b12x.preparation import scratch_buffer_spec
from b12x.preparation.types import DeviceIdentity
from hyperflare_recipes.components import tether as module
from hyperflare_recipes.components.native_operator import NativeConfig
from hyperflare_recipes.components.tether import (
    TETHER_CROSS_ATTN_CONTRACT,
    PreparedTetherCrossAttention,
    TetherCrossAttentionQuery,
    _TETHER_KV_MAX_SCRATCH_BYTES,
    _tether_kv_splits,
    _tether_legal_kv_splits,
    _tether_split_views,
)
from hyperflare_recipes.components.tether_geometry import TetherConfig
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY as G


def _query(**overrides) -> TetherCrossAttentionQuery:
    kv_heads = overrides.get("kv_heads", 2)
    head_dim = overrides.get("head_dim", 256)
    page_size = overrides.get("page_size", 64)
    default_strides = (page_size * kv_heads * head_dim, kv_heads * head_dim, head_dim)
    params = dict(
        batch=4,
        k_blk=7,
        q_heads=8,
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        window=1024,
        sink=16,
        kv_dtype="float8_e4m3fn",
        k_strides=default_strides,
        v_strides=default_strides,
    )
    params.update(overrides)
    return TetherCrossAttentionQuery(**params)


def _tether_config(**overrides) -> TetherConfig:
    raw = dict(
        model_type="qwen4_tether",
        tether_version=4,
        hidden_size=2048,
        hc_count=4,
        vocab_size=248320,
        d_draft=2048,
        intermediate_size=4096,
        num_draft_layers=5,
        self_num_heads=16,
        self_head_dim=128,
        use_gdn_state_readout=True,
        target_kv_layer_ids=[11, 19, 27, 35, 39],
        target_gdn_layer_ids=[10, 18, 26, 34, 38],
        use_trilinear_selector=True,
        use_dynamic_conv=True,
        use_ple_ngram=True,
    )
    raw.update(overrides)
    return TetherConfig.from_dict(
        raw,
        target_hidden=G.hidden_size,
        target_vocabulary=G.vocab_size,
        target_hc_count=G.hc_count,
        target_qsa_layers=G.qsa_layers,
        target_gdn_layers=G.gdn_layers,
        target_kv_heads=G.num_key_value_heads,
        target_head_dim=G.head_dim,
        target_gdn_k_heads=G.linear_num_key_heads,
        target_gdn_v_heads=G.linear_num_value_heads,
    )


def _devices() -> tuple[DeviceIdentity | None, ...]:
    return (
        None,
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 1), sm_count=48, product_name="NVIDIA GB10"),
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 1), sm_count=44, product_name="NVIDIA GB10"),
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 1), sm_count=40, product_name="NVIDIA GB10"),
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 1), sm_count=24, product_name="NVIDIA GB10"),
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 0), sm_count=170, product_name="NVIDIA RTX 5090"),
        DeviceIdentity(vendor="nvidia", compute_capability=(10, 3), sm_count=148, product_name="NVIDIA B300"),
    )


def test_tether_cross_attention_contract_choices_defaults_and_off_effort():
    assert TETHER_CROSS_ATTN_CONTRACT.component_id == "flare.tether_cross_attention"
    assert isinstance(TETHER_CROSS_ATTN_CONTRACT.source_fingerprint, str)
    assert len(TETHER_CROSS_ATTN_CONTRACT.source_fingerprint) >= 16

    for device in _devices():
        capability = (0, 0) if device is None else device.compute_capability
        for window in (32, 64, 96, 128, 256, 512, 1024, 2048):
            expected_legal = _tether_legal_kv_splits(window)
            for k_blk in (1, 3, 7, 8):
                for batch in (1, 2, 4, 6, 8, 16):
                    query = _query(batch=batch, k_blk=k_blk, window=window, sink=min(16, window - 1))
                    expected_default = _tether_kv_splits(batch, window, k_blk, capability)

                    default_cfg = TETHER_CROSS_ATTN_CONTRACT.default_config(query, device)
                    assert default_cfg == NativeConfig(expected_default)
                    TETHER_CROSS_ATTN_CONTRACT.validate_config(query, default_cfg, device)

                    choices = [cfg.tactic for _, cfg in TETHER_CROSS_ATTN_CONTRACT.choices(query, device)]
                    assert choices[0] == expected_default
                    assert set(choices) == set(expected_legal)
                    assert len(choices) == len(expected_legal)

                    # Effort OFF yields the exact heuristic default singleton.
                    conf = TETHER_CROSS_ATTN_CONTRACT.configure(query, device=device)
                    off_conf = replace(conf, space=replace(conf.space, autotune_effort=AutotuneEffort.OFF))
                    off_choices = [cfg for _, cfg in CandidateIterator(off_conf)]
                    assert off_choices == [default_cfg]


def test_tether_cross_attention_contract_exposes_all_splits_on_non_gb10_and_non_k7():
    sm120 = DeviceIdentity(vendor="nvidia", compute_capability=(12, 0), sm_count=170, product_name="NVIDIA RTX 5090")
    sm103 = DeviceIdentity(vendor="nvidia", compute_capability=(10, 3), sm_count=148, product_name="NVIDIA B300")
    sm121_40 = DeviceIdentity(vendor="nvidia", compute_capability=(12, 1), sm_count=40, product_name="NVIDIA GB10")

    for device, batch, k_blk, window in (
        (sm120, 1, 7, 1024),
        (sm120, 8, 7, 1024),
        (sm103, 2, 7, 1024),
        (sm121_40, 1, 3, 1024),
        (sm121_40, 4, 7, 512),
    ):
        query = _query(batch=batch, k_blk=k_blk, window=window)
        tactics = [cfg.tactic for _, cfg in TETHER_CROSS_ATTN_CONTRACT.choices(query, device)]
        assert set(tactics) == {1, 2, 4, 8, 16}


def test_tether_cross_attention_contract_json_roundtrip_and_overrides():
    query = _query(batch=2, k_blk=7, window=1024, kv_dtype="bfloat16")
    encoded_q = json.loads(json.dumps(TETHER_CROSS_ATTN_CONTRACT.encode_query(query)))
    assert TetherCrossAttentionQuery(**encoded_q) == query

    for splits in (1, 2, 4, 8, 16):
        cfg = NativeConfig(splits)
        encoded_c = json.loads(json.dumps(TETHER_CROSS_ATTN_CONTRACT.encode_config(cfg)))
        assert TETHER_CROSS_ATTN_CONTRACT.decode_config(encoded_c) == cfg
        conf = TETHER_CROSS_ATTN_CONTRACT.configure(query, device=None, override=cfg)
        assert conf.pinned == cfg
        assert conf.default == cfg


def test_tether_cross_attention_contract_rejects_invalid_queries_and_configs():
    for bad in (
        dict(batch=0),
        dict(batch=True),
        dict(k_blk=0),
        dict(q_heads=6, kv_heads=4),
        dict(head_dim=16),
        dict(head_dim=96),
        dict(page_size=0),
        dict(window=16),
        dict(window=48),
        dict(sink=-1),
        dict(sink=1024),
        dict(kv_dtype="float16"),
        dict(k_strides=(0, 512, 256)),
        dict(v_strides=(512, 256)),
    ):
        q = _query(**bad)
        with pytest.raises(ValueError):
            TETHER_CROSS_ATTN_CONTRACT.validate_query(q, None)

    q1024 = _query(window=1024)
    q128 = _query(window=128)
    for query, bad_cfg in (
        (q1024, NativeConfig(0)),
        (q1024, NativeConfig(3)),
        (q1024, NativeConfig(32)),
        (q1024, NativeConfig(True)),
        (q128, NativeConfig(8)),
        (q128, NativeConfig(16)),
    ):
        with pytest.raises(ValueError):
            TETHER_CROSS_ATTN_CONTRACT.validate_config(query, bad_cfg, None)

    with pytest.raises(TypeError):
        TETHER_CROSS_ATTN_CONTRACT.validate_config(q1024, 4, None)


def test_tether_cross_attention_scratch_views_and_cap_pruning():
    q = _query(batch=4, k_blk=7, window=1024)
    assert q.scratch_bytes(1) == 0
    for splits in (2, 4, 8, 16):
        nbytes = q.scratch_bytes(splits)
        assert nbytes > 0 and nbytes % 4 == 0
        buf = torch.empty((nbytes,), dtype=torch.uint8)
        po, lse = _tether_split_views(buf, q, splits)
        assert po.shape == (4, 2, splits, 28, 256)
        assert lse.shape == (4, 2, splits, 28)
        assert po.dtype == torch.float32 and lse.dtype == torch.float32
        assert po.storage_offset() == 0
        assert lse.storage_offset() >= po.numel()
        assert lse.storage_offset() % 64 == 0
        assert (lse.storage_offset() + lse.numel()) * 4 == nbytes

    # A very large batch that exceeds the 256 MiB split-scratch cap prunes oversized splits
    # while keeping splits=1 and a legal default_config.
    huge = _query(batch=512, k_blk=7, window=1024)
    assert huge.scratch_bytes(16) > _TETHER_KV_MAX_SCRATCH_BYTES
    choices = [cfg.tactic for _, cfg in TETHER_CROSS_ATTN_CONTRACT.choices(huge, None)]
    assert 1 in choices
    assert 16 not in choices
    assert all(s == 1 or huge.scratch_bytes(s) <= _TETHER_KV_MAX_SCRATCH_BYTES for s in choices)
    default_cfg = TETHER_CROSS_ATTN_CONTRACT.default_config(huge, None)
    assert default_cfg.tactic in choices
    TETHER_CROSS_ATTN_CONTRACT.validate_config(huge, default_cfg, None)


def test_prepared_tether_cross_attention_wires_contract_rebinds_and_validates(monkeypatch):
    cfg = _tether_config()
    device = torch.device("cpu")
    k_cache = torch.zeros((1, 64, 2, 256), dtype=torch.float8_e4m3fn, device=device)
    v_cache = torch.zeros_like(k_cache)
    qsa_state = SimpleNamespace(main_k_cache=k_cache, main_v_cache=v_cache)
    layer_weights = SimpleNamespace(
        ctx_q_norm=torch.zeros((256,), dtype=torch.bfloat16, device=device),
        ctx_q_proj=torch.zeros((2048, 2048), dtype=torch.bfloat16, device=device),
        ctx_o_proj=torch.zeros((2048, 2048), dtype=torch.bfloat16, device=device),
    )
    k_descale = torch.ones((1,), dtype=torch.float32, device=device)
    v_descale = torch.ones((1,), dtype=torch.float32, device=device)
    inv_freq = torch.ones((32,), dtype=torch.float32, device=device)

    # PreparedTetherCrossAttention.__init__ must not eagerly query CUDA device capability.
    def _forbid_cuda_capability(*args, **kwargs):
        raise AssertionError("PreparedTetherCrossAttention.__init__ must not query get_device_capability")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _forbid_cuda_capability)
    monkeypatch.setattr(module, "_tether_projection", lambda *args, **kwargs: (lambda x: x))

    captured_plan = {}
    declared_requests = []
    finalizers = []

    def _fake_native_plan(*, contract, query, device, scratch_bytes, materialize, compile_jobs):
        captured_plan["contract"] = contract
        captured_plan["query"] = query
        captured_plan["scratch_bytes"] = scratch_bytes
        captured_plan["compile_jobs"] = compile_jobs
        spec = scratch_buffer_spec(
            contract.component_id,
            nbytes=scratch_bytes(8),
            device=device,
        )
        return SimpleNamespace(
            handle=42,
            prepared=SimpleNamespace(selection=SimpleNamespace(config=NativeConfig(8))),
            scratch_specs=lambda: (spec,),
            request=lambda **kw: kw,
        )

    monkeypatch.setattr(module, "native_plan", _fake_native_plan)
    monkeypatch.setattr(module, "declare", lambda session, reqs: declared_requests.extend(reqs))
    monkeypatch.setattr(module, "register_finalizer", lambda session, fn: finalizers.append(fn))

    op = PreparedTetherCrossAttention(
        layer_weights,
        qsa_state,
        k_descale,
        v_descale,
        cfg,
        batch=4,
        k_blk=7,
        inv_freq=inv_freq,
        max_cache_pages=128,
        examples={},
        session=object(),
        name="tether.layer0.ctx_attn",
        workspace=None,
    )

    assert captured_plan["contract"] is TETHER_CROSS_ATTN_CONTRACT
    assert captured_plan["query"].batch == 4
    assert captured_plan["query"].k_blk == 7
    assert captured_plan["query"].window == 1024
    assert len(declared_requests) == 1
    assert declared_requests[0]["name"] == "tether.layer0.ctx_attn"
    jobs = captured_plan["compile_jobs"](8, SimpleNamespace(ordinal=0))
    assert len(jobs) == 1
    assert jobs[0].factory == "hyperflare_recipes.components.tether:compile_cross_attention"

    # Calling before finalization fails closed.
    normed = torch.zeros((28, 2048), dtype=torch.bfloat16, device=device)
    page_table = torch.zeros((4, 16), dtype=torch.int32, device=device)
    before = torch.full((4,), 1024, dtype=torch.int64, device=device)
    active = torch.ones((4,), dtype=torch.bool, device=device)
    with pytest.raises(RuntimeError, match="finalized preparation"):
        op(normed, page_table=page_table, before=before, active=active, rotary_offsets=None)

    assert len(finalizers) == 1
    finalizers[0]()
    assert op.splits == 8
    assert op.scratch_layout == (((captured_plan["query"].scratch_bytes(8),), torch.uint8),)

    # Benchmark call with a 1-page declaration cache builds a safe multi-page benchmark table.
    seen_run = {}

    class _SpyState:
        splits = 8

        def run(self, q_g, bk, bv, bpt, bbefore, bactive, bks, bvs, bout, scratch, num_kv_pages):
            seen_run["bk_pages"] = bk.shape[0]
            seen_run["num_kv_pages"] = num_kv_pages
            seen_run["pt_min"] = int(bpt.min())
            seen_run["pt_max"] = int(bpt.max())
            seen_run["before"] = bbefore.tolist()
            seen_run["scratch_bytes"] = scratch.numel()

    monkeypatch.setattr(module, "planned_scratch", lambda specs, ws: torch.empty(specs[0].shape, dtype=specs[0].dtype))
    bench_call = declared_requests[0]["benchmark_call"](_SpyState())
    bench_call.run()
    assert seen_run["bk_pages"] == 64
    assert seen_run["num_kv_pages"] == 64
    assert 0 <= seen_run["pt_min"] <= seen_run["pt_max"] < seen_run["bk_pages"]
    assert seen_run["before"] == [1024, 1024, 1024, 1024]
    assert seen_run["scratch_bytes"] == captured_plan["query"].scratch_bytes(8)

    # Rebinding to a larger page pool with identical ABI succeeds; ABI drift raises ValueError.
    grown_k = torch.zeros((128, 64, 2, 256), dtype=torch.float8_e4m3fn, device=device)
    grown_v = torch.zeros_like(grown_k)
    op.rebind_pages_for_preparation(SimpleNamespace(main_k_cache=grown_k, main_v_cache=grown_v))
    assert op.state.main_k_cache is grown_k

    for bad_state in (
        SimpleNamespace(
            main_k_cache=torch.zeros((128, 32, 2, 256), dtype=torch.float8_e4m3fn, device=device),
            main_v_cache=grown_v,
        ),
        SimpleNamespace(
            main_k_cache=torch.zeros((128, 64, 2, 256), dtype=torch.bfloat16, device=device),
            main_v_cache=grown_v,
        ),
        SimpleNamespace(
            main_k_cache=torch.empty_strided((128, 64, 2, 256), (64 * 2 * 256 + 256, 2 * 256, 256, 1), dtype=torch.float8_e4m3fn),
            main_v_cache=grown_v,
        ),
    ):
        with pytest.raises(ValueError, match="preserve the prepared KV cache ABI"):
            op.rebind_pages_for_preparation(bad_state)

    # Runtime metadata validation rejects wrong dtypes, shapes, and non-unit strides.
    for bad_kwargs in (
        dict(page_table=page_table.to(torch.int64)),
        dict(page_table=torch.zeros((4, 32), dtype=torch.int32)[:, ::2]),
        dict(page_table=page_table[:2]),
        dict(before=before.to(torch.int32)),
        dict(before=torch.zeros((8,), dtype=torch.int64)[::2]),
        dict(active=active.to(torch.int32)),
        dict(active=torch.ones((8,), dtype=torch.bool)[::2]),
    ):
        kwargs = dict(page_table=page_table, before=before, active=active, rotary_offsets=None)
        kwargs.update(bad_kwargs)
        with pytest.raises(ValueError, match="metadata differs"):
            op(normed, **kwargs)
