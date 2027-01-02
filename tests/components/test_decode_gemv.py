# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for the SM120/SM121 tunable decode GEMV component."""

from __future__ import annotations

from dataclasses import replace
import json
import pickle
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import AutotuneEffort, DetectedDevice, autotune_effort
from b12x.preparation.types import DeviceIdentity
from hyperflare_recipes.components import linear
from hyperflare_recipes.components.decode_gemv import (
    DECODE_GEMV_CONTRACT,
    DECODE_GEMV_TACTICS,
    DEFAULT_TRITON_TACTIC,
    TILE_ROWS,
    TORCH_TACTIC,
    DecodeGemvQuery,
    DecodeGemvState,
    _decode_gemv,
    _decode_gemv_vec,
    decode_gemv_grid,
    decode_gemv_kernel_and_schedule,
    decode_gemv_options,
    decode_gemv_plan,
    decode_gemv_route_enabled,
    decode_gemv_supported,
    decode_gemv_vec_options,
    session_autotune_enabled,
)
from hyperflare_recipes.components.native_operator import NativeConfig


class _FakeCudaTensor:
    """Minimal CPU-safe tensor stand-in exposing the ABI checked by decode_gemv_supported."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda:0",
        contiguous: bool = True,
        ptr: int = 0,
    ) -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self._contiguous = contiguous
        self._ptr = int(ptr)

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        out = 1
        for dim in self.shape:
            out *= dim
        return out

    def stride(self) -> tuple[int, ...]:
        stride = 1
        strides = []
        for dim in reversed(self.shape):
            strides.append(stride)
            stride *= dim
        return tuple(reversed(strides))


def _fake_tensors(
    rows: int,
    inner: int,
    columns: int,
    *,
    with_bias: bool = True,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
):
    source = _FakeCudaTensor((rows, inner), dtype=dtype, device=device)
    weight = _FakeCudaTensor((columns, inner), dtype=dtype, device=device)
    output = _FakeCudaTensor((rows, columns), dtype=dtype, device=device)
    bias = _FakeCudaTensor((columns,), dtype=dtype, device=device) if with_bias else None
    return source, weight, output, bias


@pytest.mark.parametrize(
    "device",
    [
        None,
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 0), sm_count=96, product_name="SM120-96"),
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 0), sm_count=170, product_name="SM120-170"),
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 1), sm_count=48, product_name="SM121-48"),
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 1), sm_count=44, product_name="SM121-44"),
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 1), sm_count=40, product_name="SM121-40"),
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 1), sm_count=24, product_name="SM121-GC24"),
        DeviceIdentity(vendor="nvidia", compute_capability=(10, 3), sm_count=148, product_name="SM103-148"),
    ],
)
@pytest.mark.parametrize(
    ("inner", "columns"),
    [(256, 201024), (256, 16384), (384, 65536), (512, 16384), (512, 1 << 20)],
)
def test_decode_gemv_contract_defaults_choices_and_smem_bounds(device, inner, columns):
    query = DecodeGemvQuery(rows=1, in_features=inner, out_features=columns, has_bias=True)
    default = DECODE_GEMV_CONTRACT.default_config(query, device)
    assert default == NativeConfig(DEFAULT_TRITON_TACTIC)
    DECODE_GEMV_CONTRACT.validate_config(query, default, device)

    choices = [cfg for _, cfg in DECODE_GEMV_CONTRACT.choices(query, device)]
    assert choices[0] == default
    assert NativeConfig(TORCH_TACTIC) in choices

    backends = set()
    for cfg in choices:
        DECODE_GEMV_CONTRACT.validate_config(query, cfg, device)
        kernel, grid, options = decode_gemv_kernel_and_schedule(query, cfg.tactic)
        backend = cfg.tactic[0]
        backends.add(backend)
        if backend == "triton":
            _, bn, bk, num_warps, num_stages = cfg.tactic
            assert kernel is _decode_gemv
            assert grid == decode_gemv_grid(columns, bn=bn)
            assert inner % bk == 0
            assert num_warps in (2, 4, 8)
            assert num_stages in (2, 3)
            smem_bytes = (TILE_ROWS + bn) * bk * 2 * num_stages
            assert smem_bytes <= 99 * 1024
            assert options["BN"] == bn and options["BK"] == bk
        elif backend == "triton_vec":
            _, bn, bk, num_warps = cfg.tactic
            assert kernel is _decode_gemv_vec
            assert grid == decode_gemv_grid(columns, bn=bn)
            assert inner % bk == 0
            assert num_warps in (1, 2, 4, 8)
            assert options["BN"] == bn and options["BK"] == bk
        else:
            assert backend == "torch"
            assert (kernel, grid, options) == (None, None, None)

    assert backends == {"triton", "triton_vec", "torch"}
    has_bk512 = any(cfg.tactic[0] == "triton_vec" and cfg.tactic[2] == 512 for cfg in choices)
    assert has_bk512 is (inner % 512 == 0)


def test_decode_gemv_contract_json_roundtrip_and_validation():
    query_256 = DecodeGemvQuery(rows=1, in_features=256, out_features=201024, has_bias=True)
    query_512 = DecodeGemvQuery(rows=1, in_features=512, out_features=201024, has_bias=True)
    encoded_q = json.loads(json.dumps(DECODE_GEMV_CONTRACT.encode_query(query_256)))
    assert DecodeGemvQuery(**encoded_q) == query_256

    for tactic in DECODE_GEMV_TACTICS:
        cfg = NativeConfig(tactic)
        encoded_c = json.loads(json.dumps(DECODE_GEMV_CONTRACT.encode_config(cfg)))
        assert DECODE_GEMV_CONTRACT.decode_config(encoded_c) == cfg
        DECODE_GEMV_CONTRACT.validate_config(query_512, cfg, None)

    with pytest.raises(ValueError):
        DECODE_GEMV_CONTRACT.validate_config(query_256, NativeConfig(("triton_vec", 1, 512, 1)), None)

    for bad_query in (
        "not-a-query",
        DecodeGemvQuery(rows=0, in_features=256, out_features=201024, has_bias=True),
        DecodeGemvQuery(rows=2, in_features=256, out_features=201024, has_bias=True),
        DecodeGemvQuery(rows=1, in_features=128, out_features=201024, has_bias=True),
        DecodeGemvQuery(rows=1, in_features=320, out_features=201024, has_bias=True),
        DecodeGemvQuery(rows=1, in_features=640, out_features=201024, has_bias=True),
        DecodeGemvQuery(rows=1, in_features=256, out_features=4096, has_bias=True),
        DecodeGemvQuery(rows=1, in_features=256, out_features=(1 << 20) + 1, has_bias=True),
        DecodeGemvQuery(rows=1, in_features=256, out_features=201024, has_bias=False),
    ):
        with pytest.raises((TypeError, ValueError)):
            DECODE_GEMV_CONTRACT.validate_query(bad_query, None)

    for bad_cfg in (
        "not-a-config",
        NativeConfig(("triton", 64, 128, 4, 5)),
        NativeConfig(("b12x",)),
        NativeConfig(("triton_vec", 16, 256, 4)),
    ):
        with pytest.raises((TypeError, ValueError)):
            DECODE_GEMV_CONTRACT.validate_config(query_256, bad_cfg, None)


def test_decode_gemv_supported_alignment_and_route_enabled_matrix(monkeypatch):
    for cap, expected in (
        ((12, 0), True),
        ((12, 1), True),
        ((10, 3), False),
        ((9, 0), False),
        ((8, 9), False),
    ):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        assert decode_gemv_supported(*_fake_tensors(1, 256, 201024)) is expected
        assert decode_gemv_supported(*_fake_tensors(1, 512, 16384)) is expected

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    assert not decode_gemv_supported(*_fake_tensors(1, 256, 201024, with_bias=False))
    assert not decode_gemv_supported(*_fake_tensors(2, 256, 201024))
    assert not decode_gemv_supported(*_fake_tensors(1, 128, 201024))
    assert not decode_gemv_supported(*_fake_tensors(1, 2304, 201024))
    assert not decode_gemv_supported(*_fake_tensors(1, 256, 4096))
    assert not decode_gemv_supported(*_fake_tensors(1, 256, 201024, dtype=torch.float32))
    assert not decode_gemv_supported(*_fake_tensors(1, 256, 201024, device="cpu"))

    src, wt, out, bias = _fake_tensors(1, 256, 16384)
    assert not decode_gemv_supported(src, _FakeCudaTensor(wt.shape, contiguous=False), out, bias)
    assert not decode_gemv_supported(src, wt, out, _FakeCudaTensor((16383,)))
    assert not decode_gemv_supported(src, wt, out, _FakeCudaTensor(bias.shape, dtype=torch.float32))
    # 16-byte pointer alignment is required on all four operands.
    assert not decode_gemv_supported(_FakeCudaTensor(src.shape, ptr=2), wt, out, bias)
    assert not decode_gemv_supported(src, _FakeCudaTensor(wt.shape, ptr=2), out, bias)
    assert not decode_gemv_supported(src, wt, _FakeCudaTensor(out.shape, ptr=2), bias)
    assert not decode_gemv_supported(src, wt, out, _FakeCudaTensor(bias.shape, ptr=2))

    # Non-CUDA devices fail closed cleanly in decode_gemv_route_enabled.
    assert decode_gemv_route_enabled(torch.device("cpu"), SimpleNamespace(autotune=True)) is False

    dev = torch.device("cuda", 0)
    sessions = [
        ("none-fails-closed", None, False),
        ("empty-fails-closed", SimpleNamespace(), False),
        ("recorded-off", SimpleNamespace(autotune=False, autotune_effort="off"), False),
        ("recorded-default", SimpleNamespace(autotune=True, autotune_effort="default"), True),
        ("recorded-audit", SimpleNamespace(autotune=True, autotune_effort="audit"), True),
        ("standalone-autotune-false", SimpleNamespace(autotune=False, _autotune_effort=AutotuneEffort.DEFAULT), False),
        ("standalone-effort-off", SimpleNamespace(autotune=True, _autotune_effort=AutotuneEffort.OFF), False),
        ("standalone-autotune-true", SimpleNamespace(autotune=True, _autotune_effort=AutotuneEffort.DEFAULT), True),
        ("bool-only-true", SimpleNamespace(autotune=True), True),
    ]
    for label, session, expected_autotune in sessions:
        assert session_autotune_enabled(session) is expected_autotune, label

        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
        assert decode_gemv_route_enabled(dev, session) is True, label

        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
        assert decode_gemv_route_enabled(dev, session) is expected_autotune, label

        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
        assert decode_gemv_route_enabled(dev, session) is False, label


def test_decode_gemv_plan_compile_jobs_materialize_ordinal_and_distinct_cache_keys(monkeypatch):
    from b12x._lib.compile_pool import CompileJob
    from hyperflare_recipes.components import decode_gemv as dg_mod

    query = DecodeGemvQuery(rows=1, in_features=512, out_features=201024, has_bias=True)
    # Unindexed "cuda" device verifies materialize uses detected.ordinal directly.
    plan = decode_gemv_plan(query, torch.device("cuda"))
    assert plan.component_id == "flare.decode_gemv"
    detected = SimpleNamespace(ordinal=3)

    seen_jobs = set()
    for tactic in DECODE_GEMV_TACTICS:
        cfg = NativeConfig(tactic)
        mem = plan._memory_requirements(cfg, detected)
        assert sum(spec.nbytes for spec in mem.scratch) == 0
        jobs = plan._compile_jobs(cfg, detected)
        if tactic == TORCH_TACTIC:
            assert jobs == ()
        else:
            assert len(jobs) == 1
            job = jobs[0]
            assert job.factory == "hyperflare_recipes.components.decode_gemv:compile_decode_gemv"
            assert job.args[-1] is CompileJob.DEVICE_ORDINAL
            assert job not in seen_jobs
            seen_jobs.add(job)
    assert len(seen_jobs) == len(DECODE_GEMV_TACTICS) - 1

    captured_ordinals = []
    monkeypatch.setattr(
        dg_mod,
        "compile_decode_gemv",
        lambda payload, tactic, ordinal: (captured_ordinals.append(ordinal), {"gemv": object()})[1],
    )
    monkeypatch.setattr(dg_mod, "load_programs", lambda programs: programs)
    monkeypatch.setattr(dg_mod, "attach_programs", lambda state, *_deps: state)
    selection = SimpleNamespace(config=NativeConfig(DEFAULT_TRITON_TACTIC))
    state = plan._materialize(selection, detected)
    assert captured_ordinals == [3]
    assert state.tactic == DEFAULT_TRITON_TACTIC


def test_decode_gemv_options_and_grid_backward_compat():
    assert decode_gemv_grid(201024) == (3141, 1, 1)
    assert decode_gemv_grid(201024, bn=128) == (1571, 1, 1)
    assert decode_gemv_grid(201024, bn=8) == (25128, 1, 1)
    bias = torch.zeros(201024, dtype=torch.bfloat16)
    assert decode_gemv_options(1, 256, 201024, bias) == {
        "ROWS": 1,
        "K": 256,
        "N": 201024,
        "BN": 64,
        "BK": 128,
        "TILE": 16,
        "HAS_BIAS": True,
        "num_warps": 4,
        "num_stages": 3,
    }
    assert decode_gemv_vec_options(256, 201024, bn=8, bk=256, num_warps=8) == {
        "K": 256,
        "N": 201024,
        "BN": 8,
        "BK": 256,
        "HAS_BIAS": True,
        "num_warps": 8,
    }


def test_unquantized_projection_wiring_sm120_sm121_and_finalizer(monkeypatch):
    declared = []
    finalizers = []
    bf16_plans = []

    class _FakeBf16Plan:
        component_id = "gemm.bf16_gemv"

        def request(self, *, name, prepare_call, benchmark_call):
            return SimpleNamespace(plan=self, name=name, prepare_call=prepare_call, benchmark_call=benchmark_call)

    monkeypatch.setattr(linear.sm103_projection, "is_sm103", lambda _dev: False)
    monkeypatch.setattr(linear, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(linear, "declare", lambda _session, reqs: declared.extend(reqs))
    monkeypatch.setattr(linear, "register_finalizer", lambda _session, fn: finalizers.append(fn))
    monkeypatch.setattr(linear, "input_factory", lambda source, output, **_kw: lambda: SimpleNamespace(
        source=source, output=output, produce=lambda: None,
    ))
    monkeypatch.setattr(linear.bf16_gemv, "query_from_call", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(linear.bf16_gemv, "plan", lambda _q, **_kw: (bf16_plans.append(1), _FakeBf16Plan())[1])

    src, wt, out, bias = _fake_tensors(1, 256, 201024)

    # 1. SM121 with autotune_effort="off" stays on b12x.gemm.bf16_gemv.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    session_off = SimpleNamespace(autotune=False, autotune_effort="off", benchmark_storage=None)
    proj_sm121_off = linear.UnquantizedProjection(
        src, wt, out, session=session_off, name="vocab_corr.sm121.off", bias=bias,
    )
    assert proj_sm121_off.fused is False
    assert proj_sm121_off.plan.component_id == "gemm.bf16_gemv"
    assert len(bf16_plans) == 1

    # 2. SM121 with autotune_effort="default" enters flare.decode_gemv and registers finalizer.
    declared.clear()
    finalizers.clear()
    session_default = SimpleNamespace(autotune=True, autotune_effort="default", benchmark_storage=None)
    proj_sm121_default = linear.UnquantizedProjection(
        src, wt, out, session=session_default, name="vocab_corr.sm121.default", bias=bias,
    )
    assert proj_sm121_default.fused is True
    assert proj_sm121_default.plan.component_id == "flare.decode_gemv"
    assert proj_sm121_default.tactic == DEFAULT_TRITON_TACTIC
    assert proj_sm121_default._program is None
    assert len(declared) == 1 and declared[0].plan is proj_sm121_default.plan
    assert len(finalizers) == 1

    # Finalizer binds a tuned streaming vectorized Triton winner.
    vec_tactic = ("triton_vec", 8, 256, 8)
    sentinel_prog = object()
    state_vec = DecodeGemvState(
        query=proj_sm121_default.query,
        tactic=vec_tactic,
        grid=decode_gemv_grid(201024, bn=8),
        options=decode_gemv_vec_options(256, 201024, bn=8, bk=256, num_warps=8),
        program=sentinel_prog,
    )
    object.__setattr__(proj_sm121_default.plan, "_prepared", SimpleNamespace(state=state_vec))
    finalizers[0]()
    assert proj_sm121_default.tactic == vec_tactic
    assert proj_sm121_default.grid == (25128, 1, 1)
    assert proj_sm121_default.options["BN"] == 8
    assert proj_sm121_default.options["BK"] == 256
    assert proj_sm121_default._program is sentinel_prog

    # Pickle strips _program and unpicklable plan while preserving tuned grid/options/tactic.
    proj_sm121_default.weight = None
    proj_sm121_default.bias = None
    proj_sm121_default.output = None
    restored = pickle.loads(pickle.dumps(proj_sm121_default))
    assert "_program" not in restored.__dict__
    assert restored.plan is None
    assert restored.tactic == vec_tactic
    assert restored.grid == (25128, 1, 1)
    assert restored.options["BN"] == 8

    # Finalizer also handles a ("torch",) winner cleanly.
    state_torch = DecodeGemvState(
        query=proj_sm121_default.query,
        tactic=TORCH_TACTIC,
        grid=None,
        options=None,
        program=None,
    )
    object.__setattr__(proj_sm121_default.plan, "_prepared", SimpleNamespace(state=state_torch))
    finalizers[0]()
    assert proj_sm121_default.tactic == TORCH_TACTIC
    assert proj_sm121_default.grid is None
    assert proj_sm121_default.options is None

    # 3. SM120 with autotune_effort="off" stays on flare.decode_gemv with DEFAULT_TRITON_TACTIC.
    declared.clear()
    finalizers.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    proj_sm120_off = linear.UnquantizedProjection(
        src, wt, out, session=session_off, name="vocab_corr.sm120.off", bias=bias,
    )
    assert proj_sm120_off.fused is True
    assert proj_sm120_off.plan.component_id == "flare.decode_gemv"
    assert proj_sm120_off.tactic == DEFAULT_TRITON_TACTIC

    # 4. SM103 stays on b12x.gemm.bf16_gemv even when autotune_effort="default".
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    proj_sm103 = linear.UnquantizedProjection(
        src, wt, out, session=session_default, name="vocab_corr.sm103", bias=bias,
    )
    assert proj_sm103.fused is False
    assert proj_sm103.plan.component_id == "gemm.bf16_gemv"


def test_decode_gemv_torch_backend_alignment_and_capture_guard_on_cpu(monkeypatch):
    """Exercise run_into validation (including 16B alignment), torch.addmm, and capture fail-closed."""
    gen = torch.Generator().manual_seed(13)
    source = (torch.randn((1, 256), generator=gen, dtype=torch.bfloat16) / 4).contiguous()
    weight = (torch.randn((16385, 256), generator=gen, dtype=torch.bfloat16) / 8).contiguous()
    bias = (torch.randn((16385,), generator=gen, dtype=torch.bfloat16) / 4).contiguous()
    output = torch.full((1, 16385), float("nan"), dtype=torch.bfloat16)

    proj = object.__new__(linear.UnquantizedProjection)
    proj.dense = False
    proj.fused = True
    proj.weight = weight
    proj.bias = bias
    proj.output = output
    proj.query = DecodeGemvQuery(rows=1, in_features=256, out_features=16385, has_bias=True)
    proj._apply_decode_gemv_tactic(TORCH_TACTIC, program=None)

    # Bad source / output / weight shapes raise ValueError before launching.
    with pytest.raises(ValueError, match="decode_gemv expected"):
        proj.run_into(torch.zeros((2, 256), dtype=torch.bfloat16), output)
    with pytest.raises(ValueError, match="decode_gemv expected"):
        proj.run_into(source, torch.zeros((1, 8192), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="decode_gemv expected"):
        proj.run_into(source, output, weight=torch.zeros((8192, 256), dtype=torch.bfloat16))

    # Misaligned 16-byte slices (e.g., row 1 of (2, 16385) BF16 has data_ptr % 16 == 2) are rejected.
    misaligned_out = torch.empty((2, 16385), dtype=torch.bfloat16)[1:2]
    assert misaligned_out.is_contiguous() and misaligned_out.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        proj.run_into(source, misaligned_out)

    misaligned_bias = torch.empty((16386,), dtype=torch.bfloat16)[1:]
    assert misaligned_bias.is_contiguous() and misaligned_bias.data_ptr() % 16 != 0
    proj.bias = misaligned_bias
    with pytest.raises(ValueError, match="16-byte aligned"):
        proj.run_into(source, output)
    proj.bias = bias

    # Torch fallback computes addmm(bias, source, weight.T) into output.
    res = proj.run_into(source, output)
    assert res is output
    expected = torch.addmm(bias, source, weight.T, beta=1.0, alpha=1.0)
    assert torch.equal(output, expected)

    # Unfinalized Triton projection fails closed during CUDA graph capture without calling prepare_triton.
    proj._apply_decode_gemv_tactic(DEFAULT_TRITON_TACTIC, program=None)
    fake_src, fake_wt, fake_out, fake_bias = _fake_tensors(1, 256, 16385)
    proj.weight, proj.bias = fake_wt, fake_bias
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    prepare_called = []
    monkeypatch.setattr(linear, "prepare_triton", lambda *a, **kw: prepare_called.append(1))
    with pytest.raises(RuntimeError, match="cannot lazily compile during CUDA graph capture"):
        proj.run_into(fake_src, fake_out)
    assert prepare_called == []


@pytest.mark.parametrize(
    ("inner", "out_features", "expected_default", "expected_audit"),
    [
        (256, 16384, 4, 11),
        (256, 201024, 4, 11),
        (512, 16384, 4, 13),
        (512, 201024, 4, 13),
        # Unmeasured K=384 and N > 201024 stay unpruned at effort="default".
        (384, 201024, 8, 8),
        (256, 262144, 11, 11),
        (512, 1 << 20, 13, 13),
    ],
)
def test_decode_gemv_autotune_effort_sm121_pruning_and_isolation(
    inner: int, out_features: int, expected_default: int, expected_audit: int
):
    sm121 = DeviceIdentity(vendor="nvidia", compute_capability=(12, 1), sm_count=48, product_name="GB10")
    sm121_detected = DetectedDevice(ordinal=0, identity=sm121)
    sm120 = DeviceIdentity(vendor="nvidia", compute_capability=(12, 0), sm_count=170, product_name="SM120-170")
    sm103 = DeviceIdentity(vendor="nvidia", compute_capability=(10, 3), sm_count=148, product_name="SM103-148")
    unknown_detected = DetectedDevice(ordinal=None, identity=None)

    assert DECODE_GEMV_CONTRACT.query_schema_version == 2
    assert DECODE_GEMV_CONTRACT.candidate_contract_version == 2

    q_off = DecodeGemvQuery(rows=1, in_features=inner, out_features=out_features, has_bias=True, autotune_effort="off")
    q_def = DecodeGemvQuery(
        rows=1, in_features=inner, out_features=out_features, has_bias=True, autotune_effort="default"
    )
    q_aud = DecodeGemvQuery(
        rows=1, in_features=inner, out_features=out_features, has_bias=True, autotune_effort="audit"
    )

    for dev in (sm121, sm121_detected):
        off_choices = [cfg for _, cfg in DECODE_GEMV_CONTRACT.choices(q_off, dev)]
        def_choices = [cfg for _, cfg in DECODE_GEMV_CONTRACT.choices(q_def, dev)]
        aud_choices = [cfg for _, cfg in DECODE_GEMV_CONTRACT.choices(q_aud, dev)]
        assert off_choices == [NativeConfig(DEFAULT_TRITON_TACTIC)]
        assert len(def_choices) == expected_default
        assert sum(1 for c in def_choices if c.tactic[0] != "torch") == expected_default - 1
        assert len(aud_choices) == expected_audit
        assert set(off_choices) <= set(def_choices) <= set(aud_choices)
        assert DECODE_GEMV_CONTRACT.default_config(q_def, dev) in def_choices
        assert NativeConfig(TORCH_TACTIC) in def_choices
        # ParameterSpace knob domains stay invariant across efforts so effort
        # rewriting and ledger admission classification remain consistent.
        space_off = DECODE_GEMV_CONTRACT.parameter_space(q_off, dev)
        space_def = DECODE_GEMV_CONTRACT.parameter_space(q_def, dev)
        space_aud = DECODE_GEMV_CONTRACT.parameter_space(q_aud, dev)
        assert space_off.knobs == space_def.knobs == space_aud.knobs
        assert list(replace(space_def, autotune_effort="audit").configurations()) == list(
            space_aud.configurations()
        )
        assert list(replace(space_aud, autotune_effort="default").configurations()) == list(
            space_def.configurations()
        )
        # Explicit overrides outside the default Pareto subset stay valid at all efforts.
        override = NativeConfig(("triton", 128, 64, 8, 3))
        for q in (q_off, q_def, q_aud):
            DECODE_GEMV_CONTRACT.validate_config(q, override, dev)

    # Non-SM121 devices and device=None keep the full legal space unchanged at effort="default".
    for dev in (None, unknown_detected, sm120, sm103):
        off_choices = [cfg for _, cfg in DECODE_GEMV_CONTRACT.choices(q_off, dev)]
        def_choices = [cfg for _, cfg in DECODE_GEMV_CONTRACT.choices(q_def, dev)]
        aud_choices = [cfg for _, cfg in DECODE_GEMV_CONTRACT.choices(q_aud, dev)]
        assert off_choices == [NativeConfig(DEFAULT_TRITON_TACTIC)]
        assert len(def_choices) == expected_audit
        assert len(aud_choices) == expected_audit


def test_decode_gemv_effort_context_capture_validation_and_compile_job_dedup():
    with autotune_effort("audit"):
        q_aud = DecodeGemvQuery(rows=1, in_features=256, out_features=201024, has_bias=True)
    with autotune_effort("off"):
        q_off = DecodeGemvQuery(rows=1, in_features=256, out_features=201024, has_bias=True)
    q_def = DecodeGemvQuery(rows=1, in_features=256, out_features=201024, has_bias=True)
    q_enum = DecodeGemvQuery(
        rows=1, in_features=256, out_features=201024, has_bias=True, autotune_effort=AutotuneEffort.AUDIT
    )
    assert q_aud.autotune_effort == "audit"
    assert q_off.autotune_effort == "off"
    assert q_def.autotune_effort == "default"
    assert q_enum.autotune_effort == "audit"
    assert type(q_enum.autotune_effort) is str

    # CompileJob payloads strip autotune_effort so off/default/audit share identical cubins.
    detected = SimpleNamespace(ordinal=0)
    cfg = NativeConfig(DEFAULT_TRITON_TACTIC)
    job_off = decode_gemv_plan(q_off, torch.device("cuda"))._compile_jobs(cfg, detected)
    job_def = decode_gemv_plan(q_def, torch.device("cuda"))._compile_jobs(cfg, detected)
    job_aud = decode_gemv_plan(q_aud, torch.device("cuda"))._compile_jobs(cfg, detected)
    assert job_off == job_def == job_aud
    assert "autotune_effort" not in job_def[0].args[0]

    for bad_effort in ("fast", "", 123, True, None):
        bad_q = DecodeGemvQuery(
            rows=1, in_features=256, out_features=201024, has_bias=True, autotune_effort=bad_effort
        )
        with pytest.raises(ValueError, match="autotune_effort"):
            DECODE_GEMV_CONTRACT.validate_query(bad_q, None)


def test_decode_gemv_default_autotune_effort_lazy_fallback(monkeypatch):
    import hyperflare_recipes.components.decode_gemv as dg

    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    monkeypatch.setattr(dg, "load_b12x_symbol", lambda _mod, _sym=None: None)
    assert dg._default_autotune_effort() == "default"
    q = DecodeGemvQuery(rows=1, in_features=256, out_features=201024, has_bias=True)
    assert q.autotune_effort == "default"
