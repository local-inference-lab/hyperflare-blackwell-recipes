# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for preparation-time hyperconnection gate and combine TuningContracts."""

from __future__ import annotations

import ast
import gc
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import (
    AutotuneEffort,
    CandidateResourceIneligibleError,
    DetectedDevice,
    FrozenMapping,
)
from b12x.preparation.types import DeviceIdentity

from hyperflare_recipes.components import hyperconnection_combine as hc_comb
from hyperflare_recipes.components import hyperconnection_gate as hc_gate
from hyperflare_recipes.components.native_operator import NativeConfig
from hyperflare_recipes.recipes.qwen38 import hyperconnection as qwen_hc


def _dev(cap: tuple[int, int], sms: int) -> DeviceIdentity:
    return DeviceIdentity("nvidia", cap, sms, f"sm{cap[0]}{cap[1]}_{sms}sm")


class _FakeCudaTensor:
    def __init__(self, shape, dtype=torch.bfloat16):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = torch.device("cuda:0")

    def is_contiguous(self) -> bool:
        return True

    def stride(self, dim: int | None = None):
        strides = []
        acc = 1
        for size in reversed(self.shape):
            strides.append(acc)
            acc *= size
        strides = tuple(reversed(strides))
        return strides if dim is None else strides[dim]

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            rows = len(range(start, stop, step))
            return _FakeCudaTensor((rows, *self.shape[1:]), dtype=self.dtype)
        if isinstance(item, tuple) and all(isinstance(s, slice) for s in item):
            dims = [len(range(*s.indices(dim))) for s, dim in zip(item, self.shape)]
            dims.extend(self.shape[len(item):])
            return _FakeCudaTensor(tuple(dims), dtype=self.dtype)
        raise TypeError(f"unsupported fake slice {item!r}")


def test_hyperconnection_gate_contract_defaults_choices_and_roundtrip():
    contract = hc_gate.HYPERCONNECTION_GATE_CONTRACT
    assert contract.component_id == "flare.hyperconnection_gate"

    sm120 = _dev((12, 0), 170)
    sm121_48 = _dev((12, 1), 48)
    sm121_40 = _dev((12, 1), 40)
    sm103 = _dev((10, 3), 148)

    # Defaults under autotune_effort="off" preserve origin/main across SM120, SM121, SM103, and None.
    cases = (
        (64, 256, 2048, sm120, ("triton", 64, False)),
        (512, 256, 2048, sm120, ("triton", 128, False)),
        (4096, 320, 2560, sm120, ("triton", 128, True)),
        (64, 128, 2048, sm121_40, ("triton", 64, True)),
        (512, 256, 2048, sm121_48, ("triton", 64, True)),
        (4096, 320, 2560, sm121_48, ("triton", 64, True)),
        (4096, 352, 2560, sm121_48, ("b12x", "default")),
        (4096, 384, 3072, sm121_40, ("b12x", "default")),
        (4096, 512, 4096, sm121_48, ("b12x", "default")),
        (4096, 320, 2560, sm103, ("b12x", "default")),
        (4096, 320, 2560, None, ("b12x", "default")),
    )
    for rows, rank, hidden, device, expected_default in cases:
        for wrapped in (device, DetectedDevice(0, device) if device is not None else DetectedDevice(None, None)):
            default_query = hc_gate.HyperconnectionGateQuery(
                rows=rows, rank=rank, hidden=hidden, streams=4, autotune_effort="default"
            )
            off_query = hc_gate.HyperconnectionGateQuery(
                rows=rows, rank=rank, hidden=hidden, streams=4, autotune_effort="off"
            )
            audit_query = hc_gate.HyperconnectionGateQuery(
                rows=rows, rank=rank, hidden=hidden, streams=4, autotune_effort="audit"
            )
            default = contract.default_config(default_query, wrapped)
            assert default == NativeConfig(expected_default)
            contract.validate_query(default_query, wrapped)
            contract.validate_config(default_query, default, wrapped)

            off_choices = [cfg for _k, cfg in contract.choices(off_query, wrapped)]
            default_choices = [cfg for _k, cfg in contract.choices(default_query, wrapped)]
            audit_choices = [cfg for _k, cfg in contract.choices(audit_query, wrapped)]
            assert off_choices == [default]
            assert default in default_choices
            assert default_choices[0] == default
            assert set(off_choices) <= set(default_choices) <= set(audit_choices)
            # Audit retains the full legal domain (4 for rows < 128, 6 for rows >= 128).
            assert len(audit_choices) == (4 if rows < 128 else 6)
            # Default effort prunes dominated tactics on SM121 only; SM120, SM103, and
            # device=None preserve the full legal candidate set unchanged.
            cap = None if device is None else device.compute_capability
            if cap == (12, 1):
                assert len(default_choices) == (2 if rows < 128 else 3)
            else:
                assert default_choices == audit_choices
            # Both Triton and b12x backends stay reachable at default and audit efforts.
            assert any(c.tactic[0] == "triton" for c in default_choices)
            assert any(c.tactic[0] == "b12x" for c in default_choices)
            # JSON round-trip restores nested tuple tactics cleanly.
            encoded = contract.encode_config(default)
            json_like = FrozenMapping({"tactic": list(encoded["tactic"])})
            assert contract.decode_config(json_like) == default
            # Explicit overrides of audit-only tactics validate under default effort.
            contract.validate_config(default_query, NativeConfig(("b12x", "torch")), wrapped)

    # Reject invalid queries and tactics.
    with pytest.raises(ValueError, match="rows >= 64"):
        contract.validate_query(hc_gate.HyperconnectionGateQuery(rows=32, rank=256, hidden=2048), sm121_48)
    with pytest.raises(ValueError, match="divisible by 32"):
        contract.validate_query(hc_gate.HyperconnectionGateQuery(rows=64, rank=240, hidden=2048), sm121_48)
    with pytest.raises(ValueError, match="streams == 4"):
        contract.validate_query(hc_gate.HyperconnectionGateQuery(rows=64, rank=256, hidden=2048, streams=2), sm121_48)
    for bad_effort in ("fast", "DEFAULT", AutotuneEffort.DEFAULT):
        with pytest.raises(ValueError, match="autotune_effort"):
            contract.validate_query(
                hc_gate.HyperconnectionGateQuery(rows=64, rank=256, hidden=2048, autotune_effort=bad_effort),
                sm121_48,
            )
    with pytest.raises(ValueError, match="not a legal"):
        contract.validate_config(
            hc_gate.HyperconnectionGateQuery(rows=64, rank=256, hidden=2048),
            NativeConfig(("triton", 128, False)),
            sm121_48,
        )


def test_hyperconnection_gate_compile_job_dedup_and_query_canonicalization(monkeypatch):
    # Environment variables must never override query defaults (Charter Principle 10).
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    assert hc_gate.HyperconnectionGateQuery(rows=128, rank=256, hidden=2048).autotune_effort == "default"

    detected = DetectedDevice(0, _dev((12, 1), 48))
    aligned_rows = (128, 256, 512, 1024, 2048, 4096, 8192)
    triton_64_jobs = set()
    triton_128_jobs = set()
    b12x_torch_jobs = set()
    b12x_default_jobs_by_cfg: dict = {}
    b12x_default_rows_by_cfg: dict = {}
    for rows in aligned_rows:
        per_row_b12x_default_jobs = set()
        for effort in ("off", "default", "audit"):
            q = hc_gate.HyperconnectionGateQuery(
                rows=rows, rank=320, hidden=2560, streams=4, autotune_effort=effort
            )
            plan = hc_gate.plan_hyperconnection_gate(q, device=torch.device("cuda:0"))
            triton_64_jobs.add(plan._compile_jobs(NativeConfig(("triton", 64, True)), detected))
            triton_128_jobs.add(plan._compile_jobs(NativeConfig(("triton", 128, True)), detected))
            b12x_default_job = plan._compile_jobs(NativeConfig(("b12x", "default")), detected)
            per_row_b12x_default_jobs.add(b12x_default_job)
            b12x_torch_jobs.add(plan._compile_jobs(NativeConfig(("b12x", "torch")), detected))
            _, _, b12x_cfg = hc_gate._b12x_gate_query_and_config(q, "default", detected.identity)
            b12x_default_jobs_by_cfg.setdefault(b12x_cfg, set()).add(b12x_default_job)
            b12x_default_rows_by_cfg.setdefault(b12x_cfg, set()).add(rows)
            # Canonicalized compile payloads round-trip cleanly through query validation.
            for bm in (64, 128):
                canon = hc_gate.HyperconnectionGateQuery(**dict(hc_gate._triton_compile_payload(q, bm)))
                hc_gate.HYPERCONNECTION_GATE_CONTRACT.validate_query(canon, detected)
                assert canon.autotune_effort == AutotuneEffort.DEFAULT.value
                assert (canon.rows % bm == 0) == (q.rows % bm == 0)
        # All 3 efforts at the same row count share 1 identical b12x default CompileJob.
        assert len(per_row_b12x_default_jobs) == 1

    # All 7 128-aligned prefill buckets across all 3 efforts share 1 CompileJob per tactic.
    assert len(triton_64_jobs) == 1
    assert len(triton_128_jobs) == 1
    assert len(b12x_torch_jobs) == 1
    # Row-invariant b12x default implementations collapse to 1 CompileJob per config across rows.
    invariant_multi_row_cfgs = 0
    for b12x_cfg, jobs_for_cfg in b12x_default_jobs_by_cfg.items():
        if b12x_cfg.implementation in ("fused", "simt", "mma", "torch"):
            assert len(jobs_for_cfg) == 1
            if len(b12x_default_rows_by_cfg[b12x_cfg]) > 1:
                invariant_multi_row_cfgs += 1
    assert invariant_multi_row_cfgs >= 1

    # Unaligned rows=192 shares bm=64 (CHECK_M=False) with 128..8192, but separates bm=128 (CHECK_M=True).
    q192 = hc_gate.HyperconnectionGateQuery(rows=192, rank=320, hidden=2560, streams=4)
    p192 = hc_gate.plan_hyperconnection_gate(q192, device=torch.device("cuda:0"))
    assert p192._compile_jobs(NativeConfig(("triton", 64, True)), detected) in triton_64_jobs
    assert p192._compile_jobs(NativeConfig(("triton", 128, True)), detected) not in triton_128_jobs
    canon_192_128 = hc_gate.HyperconnectionGateQuery(**dict(hc_gate._triton_compile_payload(q192, 128)))
    hc_gate.HYPERCONNECTION_GATE_CONTRACT.validate_query(canon_192_128, detected)
    assert canon_192_128.rows % 128 != 0

    # Session effort fails closed on None / autotune=False (even when _autotune_effort is DEFAULT).
    assert hc_gate._session_autotune_effort(None) == "off"
    assert hc_gate._session_autotune_effort(object()) == "off"
    assert hc_gate._session_autotune_effort(SimpleNamespace(autotune=True)) == "default"
    assert hc_gate._session_autotune_effort(SimpleNamespace(autotune=False)) == "off"
    assert (
        hc_gate._session_autotune_effort(
            SimpleNamespace(autotune=False, _autotune_effort=AutotuneEffort.DEFAULT)
        )
        == "off"
    )
    assert hc_gate._session_autotune_effort(SimpleNamespace(autotune=False, autotune_effort="default")) == "off"
    assert (
        hc_gate._session_autotune_effort(
            SimpleNamespace(autotune=True, _autotune_effort=AutotuneEffort.OFF)
        )
        == "off"
    )
    assert hc_gate._session_autotune_effort(SimpleNamespace(autotune_effort="audit")) == "audit"


def test_combine_norm_contract_defaults_and_reachability():
    contract = hc_comb.COMBINE_NORM_CONTRACT
    assert contract.component_id == "flare.hyperconnection_combine_norm"

    sm120 = _dev((12, 0), 170)
    sm121_44 = _dev((12, 1), 44)
    sm103 = _dev((10, 3), 148)

    cases = (
        (64, 2560, True, sm120, ("triton", False)),
        (512, 2560, False, sm120, ("b12x",)),
        (1024, 2048, False, sm120, ("triton", False)),
        (4096, 3072, True, sm120, ("triton", True)),
        (8192, 2560, False, sm120, ("triton", False)),
        (1024, 2048, True, sm121_44, ("b12x",)),
        (1024, 2560, True, sm121_44, ("triton", False)),
        (1024, 2560, False, sm121_44, ("b12x",)),
        (2048, 2048, False, sm121_44, ("triton", False)),
        (4096, 2560, True, sm121_44, ("triton", True)),
        (4096, 3072, True, sm121_44, ("b12x",)),
        (4096, 2560, True, sm103, ("b12x",)),
        (4096, 2560, True, None, ("b12x",)),
    )
    for tokens, hidden, fuse_mlp, device, expected_default in cases:
        query = hc_comb.CombineNormQuery(tokens=tokens, hidden=hidden, fuse_mlp=fuse_mlp, eps=1e-6)
        default = contract.default_config(query, device)
        assert default == NativeConfig(expected_default)
        contract.validate_query(query, device)
        contract.validate_config(query, default, device)
        choices = [cfg for _k, cfg in contract.choices(query, device)]
        assert len(choices) == 3
        assert choices[0] == default
        assert {c.tactic for c in choices} == {("triton", False), ("triton", True), ("b12x",)}
        encoded = contract.encode_config(default)
        assert contract.decode_config(FrozenMapping({"tactic": list(encoded["tactic"])})) == default

    # Scratch sizing: only b12x with fuse_mlp=True needs MLP fold scratch.
    q_fused = hc_comb.CombineNormQuery(tokens=1024, hidden=2560, fuse_mlp=True)
    assert hc_comb._combine_norm_scratch_bytes(q_fused, ("triton", False)) == 0
    assert hc_comb._combine_norm_scratch_bytes(q_fused, ("b12x",)) >= 1024 * 2560 * 2
    q_plain = hc_comb.CombineNormQuery(tokens=1024, hidden=2560, fuse_mlp=False)
    assert hc_comb._combine_norm_scratch_bytes(q_plain, ("b12x",)) == 0


def test_tiled_combine_down_contract_defaults_sm_floors_and_portability():
    contract = hc_comb.TILED_COMBINE_DOWN_CONTRACT
    assert contract.component_id == "flare.hyperconnection_tiled_combine_down"

    # 1. No-norm SM121 defaults preserve _SM121_PC_SCHEDULE across 40/44/48 SMs and respect 1 + n_split floor.
    for sms in (4, 40, 44, 48):
        dev = _dev((12, 1), sms)
        q320 = hc_comb.TiledCombineDownQuery(
            tokens=4096, hidden=2560, lowrank=320, down_rows=336,
            has_next_injection=True, fuse_mlp=True, write_normalized=False,
        )
        assert contract.default_config(q320, dev) == NativeConfig(("pc", 3, 16, 3, 36))
        choices_320 = [cfg for _k, cfg in contract.choices(q320, dev)]
        assert len(choices_320) == 4
        assert choices_320[0] == NativeConfig(("pc", 3, 16, 3, 36))
        assert NativeConfig(("lockstep", 32, 128)) in choices_320

        q256 = hc_comb.TiledCombineDownQuery(
            tokens=4096, hidden=2048, lowrank=256, down_rows=272,
            has_next_injection=True, fuse_mlp=False, write_normalized=False,
        )
        assert contract.default_config(q256, dev) == NativeConfig(("pc", 1, 4, 2, 48))
        choices_256 = [cfg for _k, cfg in contract.choices(q256, dev)]
        assert len(choices_256) == 4

    # 3 active SMs: below 1 + n_split=4 for R=320 (lockstep only), still satisfies 1 + n_split=3 for R=256.
    dev_3sm = _dev((12, 1), 3)
    q320 = hc_comb.TiledCombineDownQuery(
        tokens=4096, hidden=2560, lowrank=320, down_rows=336,
        has_next_injection=True, write_normalized=False,
    )
    assert contract.default_config(q320, dev_3sm) == NativeConfig(("lockstep", 32, 128))
    assert [cfg for _k, cfg in contract.choices(q320, dev_3sm)] == [NativeConfig(("lockstep", 32, 128))]

    q256 = hc_comb.TiledCombineDownQuery(
        tokens=4096, hidden=2048, lowrank=256, down_rows=272,
        has_next_injection=True, write_normalized=False,
    )
    assert contract.default_config(q256, dev_3sm) == NativeConfig(("pc", 1, 4, 2, 48))
    assert len([cfg for _k, cfg in contract.choices(q256, dev_3sm)]) == 4

    # Non-hardcoded shape (H=3072, R=384, out_rows=388 -> n_split=4): default is lockstep, PC n_split=4 is tunable.
    q384 = hc_comb.TiledCombineDownQuery(
        tokens=4096, hidden=3072, lowrank=384, down_rows=400,
        has_next_injection=True, write_normalized=False,
    )
    assert contract.default_config(q384, _dev((12, 1), 40)) == NativeConfig(("lockstep", 32, 128))
    choices_384 = [cfg.tactic for _k, cfg in contract.choices(q384, _dev((12, 1), 40))]
    assert ("lockstep", 32, 128) in choices_384
    assert ("pc", 1, 4, 4, 48) in choices_384
    # At 4 SMs (< 1 + 4 = 5), PC n_split=4 is excluded.
    assert [cfg.tactic for _k, cfg in contract.choices(q384, _dev((12, 1), 4))] == [("lockstep", 32, 128)]

    # Out of PC token range (>16384): default falls back to lockstep while PC remains tunable.
    q_big = hc_comb.TiledCombineDownQuery(
        tokens=32768, hidden=2560, lowrank=320, down_rows=336,
        has_next_injection=True, write_normalized=False,
    )
    assert contract.default_config(q_big, _dev((12, 1), 48)) == NativeConfig(("lockstep", 32, 128))
    assert len([cfg for _k, cfg in contract.choices(q_big, _dev((12, 1), 48))]) == 4

    # 2. write_normalized=True: races lockstep (64, bn0_norm), lockstep (32, bn0_small), and b12x.
    sm120 = _dev((12, 0), 170)
    q_4096 = hc_comb.TiledCombineDownQuery(
        tokens=4096, hidden=2560, lowrank=320, down_rows=336,
        has_next_injection=True, write_normalized=True,
    )
    q_4097 = hc_comb.TiledCombineDownQuery(
        tokens=4097, hidden=2560, lowrank=320, down_rows=336,
        has_next_injection=True, write_normalized=True,
    )
    assert contract.default_config(q_4096, sm120) == NativeConfig(("b12x",))
    assert contract.default_config(q_4097, sm120) == NativeConfig(("lockstep", 64, 256))
    assert contract.default_config(q_4096, _dev((12, 1), 48)) == NativeConfig(("lockstep", 64, 256))
    assert len([cfg for _k, cfg in contract.choices(q_4096, sm120)]) == 3
    assert {cfg.tactic for _k, cfg in contract.choices(q_4096, sm120)} == {
        ("lockstep", 64, 256),
        ("lockstep", 32, 128),
        ("b12x",),
    }


def test_tiled_combine_down_materialize_rejects_infeasible_non_default_pc_and_falls_back_for_default(monkeypatch):
    query = hc_comb.TiledCombineDownQuery(
        tokens=4096, hidden=2560, lowrank=320, down_rows=336,
        has_next_injection=True, write_normalized=False,
    )
    plan = hc_comb.plan_tiled_combine_down(query, device=torch.device("cuda:0"))
    detected = SimpleNamespace(ordinal=0, identity=_dev((12, 1), 40))

    inited = []
    fake_lockstep = SimpleNamespace(_init_handles=lambda: inited.append("lockstep"))
    fake_pc = SimpleNamespace(function=0x42, _init_handles=lambda: inited.append("pc"))
    fake_red = SimpleNamespace()
    fake_red_fb = SimpleNamespace()

    monkeypatch.setattr(
        hc_comb,
        "compile_tiled_combine_down_pc_triton",
        lambda payload, tactic, ordinal: {"pc": fake_pc},
    )
    monkeypatch.setattr(
        hc_comb,
        "compile_tiled_combine_down_pc_shared_triton",
        lambda payload, ordinal: {
            "lockstep": fake_lockstep,
            "reduce": fake_red,
            "reduce_fallback": fake_red_fb,
        },
    )
    monkeypatch.setattr(hc_comb, "load_programs", lambda progs: None)
    monkeypatch.setattr(hc_comb, "attach_programs", lambda obj, *progs: obj)
    monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev: 40)
    monkeypatch.setattr(hc_comb, "_pc_compiled_blocks_per_sm", lambda _p: 0)

    # Non-default PC candidate with 0 blocks/SM raises CandidateResourceIneligibleError.
    non_default_sel = SimpleNamespace(config=NativeConfig(("pc", 1, 4, 3, 48)))
    with pytest.raises(CandidateResourceIneligibleError, match="cannot achieve residency"):
        plan._materialize(non_default_sel, detected)

    # Default PC candidate with 0 blocks/SM succeeds with pc_blocks_per_sm=0 (lockstep runtime fallback).
    default_sel = SimpleNamespace(config=NativeConfig(("pc", 3, 16, 3, 36)))
    state = plan._materialize(default_sel, detected)
    assert state.pc_blocks_per_sm == 0
    assert "lockstep" in inited


def test_prepared_hyperconnection_gate_session_wiring_and_finalization(monkeypatch):
    declared = []
    finalizers = []
    warmed = []
    monkeypatch.setattr(hc_gate, "declare", lambda session, reqs: declared.extend(reqs))
    monkeypatch.setattr(hc_gate, "register_finalizer", lambda session, cb: finalizers.append(cb))
    monkeypatch.setattr(hc_gate, "warmup_triton", lambda fn, *a, **kw: warmed.append(fn))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    monkeypatch.setattr(hc_gate, "get_active_sm_count", lambda _dev: 44)

    orig_ones = torch.ones
    orig_empty = torch.empty

    def _fake_alloc(orig_fn):
        def _wrapped(size, *args, dtype=None, device=None, **kwargs):
            if device is not None and torch.device(device).type == "cuda":
                return _FakeCudaTensor(size, dtype=dtype or torch.float32)
            return orig_fn(size, *args, dtype=dtype, device=device, **kwargs)
        return _wrapped

    monkeypatch.setattr(torch, "ones", _fake_alloc(orig_ones))
    monkeypatch.setattr(torch, "empty", _fake_alloc(orig_empty))

    session = SimpleNamespace(autotune_effort="default")

    # 1. SM121 R=384 (> _SM121_TRITON_GATE_MAX_RANK): now declares HYPERCONNECTION_GATE_CONTRACT
    #    (not fixed b12x-only), initializes default to b12x, and updates on finalization if Triton wins.
    gate_384 = hc_gate.PreparedHyperconnectionGate(
        _FakeCudaTensor((512, 384)),
        _FakeCudaTensor((4 * 3072, 384)),
        _FakeCudaTensor((512, 4 * 3072)),
        _FakeCudaTensor((512, 3072)),
        _FakeCudaTensor((512, 4 * 3072)),
        session=session,
        name="gate_384",
        allow_triton_gate=True,
    )
    assert gate_384.plan.contract is hc_gate.HYPERCONNECTION_GATE_CONTRACT
    assert gate_384.implementation is None
    assert gate_384._gate_tactic == ("b12x", "default")
    assert len(declared) == 1
    assert len(finalizers) == 1

    # Simulate autotuner picking ("triton", 128, False).
    gate_384.plan = SimpleNamespace(
        contract=hc_gate.HYPERCONNECTION_GATE_CONTRACT,
        prepared=SimpleNamespace(selection=SimpleNamespace(config=NativeConfig(("triton", 128, False)))),
    )
    finalizers[-1]()
    assert gate_384.implementation == "triton_bptr_4acc"
    assert gate_384._options["BM"] == 128
    assert gate_384._options["EVICT_NORM"] is False

    # 2. SM121 R=320 rows=4096: keeps supports_from_combined True even if standalone gate tunes to b12x.
    gate_320 = hc_gate.PreparedHyperconnectionGate(
        _FakeCudaTensor((4096, 320)),
        _FakeCudaTensor((4 * 2560, 320)),
        _FakeCudaTensor((4096, 4 * 2560)),
        _FakeCudaTensor((4096, 2560)),
        _FakeCudaTensor((4096, 4 * 2560)),
        session=session,
        name="gate_320",
        allow_triton_gate=True,
    )
    assert gate_320.implementation == "triton_bptr_4acc"
    assert gate_320.supports_from_combined is True
    gate_320.plan = SimpleNamespace(
        contract=hc_gate.HYPERCONNECTION_GATE_CONTRACT,
        prepared=SimpleNamespace(selection=SimpleNamespace(config=NativeConfig(("b12x", "torch")))),
    )
    finalizers[-1]()
    assert gate_320.implementation is None
    assert gate_320.supports_from_combined is True


def test_prepare_combine_norm_effort_off_vs_default_wiring(monkeypatch):
    declared = []
    finalizers = []
    monkeypatch.setattr(qwen_hc, "declare", lambda session, reqs: declared.extend(reqs))
    monkeypatch.setattr(qwen_hc, "register_finalizer", lambda session, cb: finalizers.append(cb))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev: 40)

    def _make_pair(tokens: int, hidden: int, lowrank: int, *, supports_fc: bool = False):
        res_w = 4 * hidden
        down_rows = ((lowrank + 4 + 15) // 16) * 16
        scratch = SimpleNamespace(
            normalized=_FakeCudaTensor((tokens, res_w)),
            block_input=_FakeCudaTensor((tokens, hidden)),
            injection_logits=_FakeCudaTensor((tokens, 4)),
            gate_workspace=_FakeCudaTensor((tokens, res_w)),
            bottleneck=_FakeCudaTensor((tokens, lowrank)),
        )
        first = object.__new__(qwen_hc.PreparedHyperconnection)
        first.tokens = tokens
        first.hidden_size = hidden
        first.lowrank = lowrank
        first.eps = 1e-6
        first.injection = scratch.injection_logits
        first.scratch = scratch
        first.plans = {}

        gate = object.__new__(hc_gate.PreparedHyperconnectionGate)
        gate._fc_grid = (1, 1, 1) if supports_fc else None
        gate.weight = _FakeCudaTensor((res_w, lowrank))

        following = object.__new__(qwen_hc.PreparedHyperconnection)
        following.tokens = tokens
        following.hidden_size = hidden
        following.lowrank = lowrank
        following.eps = 1e-6
        following.injection = scratch.injection_logits
        following.scratch = scratch
        following.norm_gain = _FakeCudaTensor((res_w,), torch.float32)
        following.down = SimpleNamespace(weight=_FakeCudaTensor((down_rows, res_w)))
        following.gate = gate
        return first, following, _FakeCudaTensor((tokens, res_w))

    # Case 1: SM121 tokens=2048, H=2048, R=256 with effort="off" keeps standalone combine_norm (Triton default).
    first_off, fol_off, prim_off = _make_pair(2048, 2048, 256)
    first_off.prepare_combine_norm(
        fol_off, priming_state=prim_off, session=SimpleNamespace(autotune_effort="off"),
        name="cn_off", fuse_mlp=False, allow_triton_combine_norm=True, allow_combine_mix=True,
    )
    assert first_off.has_combine_mix is False
    assert first_off._combine_norm_tuned is not None
    assert first_off._combine_norm_tuned["plan"].contract is hc_comb.COMBINE_NORM_CONTRACT
    assert first_off._triton_combine_norm is not None
    assert "combine_norm" not in first_off.plans

    # Case 2a: Same mid-size SM121 shape (tokens=2048 < 4096) with effort="default" stays on
    # COMBINE_NORM_CONTRACT instead of hijacking into TILED_COMBINE_DOWN_CONTRACT(write_normalized=True),
    # keeping Triton _combine_norm_512 + UnquantizedProjection + staged in_place_carry available.
    first_def, fol_def, prim_def = _make_pair(2048, 2048, 256)
    first_def.prepare_combine_norm(
        fol_def, priming_state=prim_def, session=SimpleNamespace(autotune_effort="default"),
        name="cn_def", fuse_mlp=False, allow_triton_combine_norm=True, allow_combine_mix=True,
    )
    assert first_def.has_combine_mix is False
    assert first_def._combine_norm_tuned is not None
    assert first_def._combine_norm_tuned["plan"].contract is hc_comb.COMBINE_NORM_CONTRACT
    assert "combine_norm" not in first_def.plans

    # Case 2b: SM121 tokens=4096, lowrank=320 with supports_from_combined=True enters
    # TILED_COMBINE_DOWN_CONTRACT(write_normalized=False) under both effort="off" and "default".
    tiled_def, fol_tiled, prim_tiled = _make_pair(4096, 2560, 320, supports_fc=True)
    tiled_def.prepare_combine_norm(
        fol_tiled, priming_state=prim_tiled, session=SimpleNamespace(autotune_effort="default"),
        name="tiled_4096_def", fuse_mlp=False, allow_triton_combine_norm=True, allow_combine_mix=True,
    )
    assert tiled_def.has_combine_mix is True
    assert tiled_def._triton_tiled_combine_down_no_norm is not None
    assert tiled_def._triton_tiled_combine_down_no_norm["plan"].contract is hc_comb.TILED_COMBINE_DOWN_CONTRACT
    assert tiled_def._triton_tiled_combine_down_no_norm["query"].write_normalized is False
    assert not hasattr(tiled_def, "_tiled_combine_down_tuned")

    # Case 2c: SM120 tokens=4096 (below supports_tiled_combine_down 4097 floor) stays on COMBINE_NORM_CONTRACT.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    sm120_cn, fol_120, prim_120 = _make_pair(4096, 2560, 320)
    sm120_cn.prepare_combine_norm(
        fol_120, priming_state=prim_120, session=SimpleNamespace(autotune_effort="default"),
        name="cn_sm120_4096", fuse_mlp=False, allow_triton_combine_norm=True, allow_combine_mix=True,
    )
    assert sm120_cn.has_combine_mix is False
    assert sm120_cn._combine_norm_tuned is not None
    assert sm120_cn._combine_norm_tuned["plan"].contract is hc_comb.COMBINE_NORM_CONTRACT
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))

    # Case 3: SM121 tokens=1024, H=2048, fuse_mlp=True, allow_combine_mix=False:
    # effort="off" stays on b12x hc.plan; effort="default" declares COMBINE_NORM_CONTRACT.
    cn_off, fol_c1, prim_c1 = _make_pair(1024, 2048, 256)
    cn_off.prepare_combine_norm(
        fol_c1, priming_state=prim_c1, session=SimpleNamespace(autotune_effort="off"),
        name="cn_1024_off", fuse_mlp=True, allow_triton_combine_norm=True, allow_combine_mix=False,
    )
    assert cn_off._combine_norm_mlp_tuned is None
    assert cn_off._triton_combine_norm_mlp is None
    assert "combine_norm" in cn_off.plans

    cn_def, fol_c2, prim_c2 = _make_pair(1024, 2048, 256)
    cn_def.prepare_combine_norm(
        fol_c2, priming_state=prim_c2, session=SimpleNamespace(autotune_effort="default"),
        name="cn_1024_def", fuse_mlp=True, allow_triton_combine_norm=True, allow_combine_mix=False,
    )
    assert cn_def._combine_norm_mlp_tuned is not None
    assert cn_def._combine_norm_mlp_tuned["plan"].contract is hc_comb.COMBINE_NORM_CONTRACT
    # Simulate autotuner choosing ("triton", False) -> finalizer activates _triton_combine_norm_mlp.
    plan_obj = cn_def._combine_norm_mlp_tuned["plan"]
    object.__setattr__(
        plan_obj,
        "_prepared",
        SimpleNamespace(
            closed=False,
            selection=SimpleNamespace(config=NativeConfig(("triton", False))),
            scratch=(),
        ),
    )
    finalizers[-1]()
    assert cn_def._triton_combine_norm_mlp is cn_def._combine_norm_mlp_tuned
    assert "combine_norm" not in cn_def.plans

    # Simulate autotuner choosing ("b12x",) on fuse_mlp=True: clears _triton_combine_norm_mlp
    # without putting a COMBINE_NORM_CONTRACT Plan into self.plans["combine_norm"].
    object.__setattr__(
        plan_obj,
        "_prepared",
        SimpleNamespace(
            closed=False,
            selection=SimpleNamespace(config=NativeConfig(("b12x",))),
            scratch=(),
        ),
    )
    finalizers[-1]()
    assert cn_def._triton_combine_norm_mlp is None
    assert "combine_norm" not in cn_def.plans


def test_no_physical_multi_processor_count_reads_in_hyperconnection_modules():
    root = Path(__file__).resolve().parents[2]
    for rel in (
        "hyperflare_recipes/components/hyperconnection_combine.py",
        "hyperflare_recipes/components/hyperconnection_gate.py",
        "hyperflare_recipes/recipes/qwen38/hyperconnection.py",
    ):
        tree = ast.parse((root / rel).read_text())
        attrs = [node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)]
        assert "multi_processor_count" not in attrs, f"{rel} must use get_active_sm_count"


def test_hyperconnection_contracts_have_distinct_compile_keys():
    sm121 = _dev((12, 1), 48)
    sm120 = _dev((12, 0), 170)

    for rows in (64, 128, 4096):
        q = hc_gate.HyperconnectionGateQuery(rows=rows, rank=320, hidden=2560, streams=4)
        keys = [ck for ck, _cfg in hc_gate.HYPERCONNECTION_GATE_CONTRACT.choices(q, sm121)]
        assert len(keys) == len(set(keys))

    for fuse_mlp in (False, True):
        q = hc_comb.CombineNormQuery(tokens=2048, hidden=2560, streams=4, fuse_mlp=fuse_mlp)
        keys = [ck for ck, _cfg in hc_comb.COMBINE_NORM_CONTRACT.choices(q, sm121)]
        assert len(keys) == len(set(keys))

    for write_norm in (False, True):
        for lowrank in (64, 128, 256, 320, 384):
            hidden = 3072 if lowrank == 384 else 2560
            down_rows = ((lowrank + 4 + 15) // 16) * 16
            q = hc_comb.TiledCombineDownQuery(
                tokens=4096, hidden=hidden, lowrank=lowrank, down_rows=down_rows,
                has_next_injection=True, write_normalized=write_norm,
            )
            for dev in (sm121, sm120):
                keys = [ck for ck, _cfg in hc_comb.TILED_COMBINE_DOWN_CONTRACT.choices(q, dev)]
                assert len(keys) == len(set(keys))


def test_tiled_combine_down_sm120_excludes_pc_and_pc_jobs_dedup_shared_kernels():
    sm120 = _dev((12, 0), 170)
    sm121 = _dev((12, 1), 48)
    q = hc_comb.TiledCombineDownQuery(
        tokens=4096, hidden=2560, lowrank=320, down_rows=336,
        has_next_injection=True, write_normalized=False,
    )
    sm120_tactics = [cfg.tactic for _, cfg in hc_comb.TILED_COMBINE_DOWN_CONTRACT.choices(q, sm120)]
    assert sm120_tactics == [("lockstep", 32, 128)]

    sm121_pc_configs = [
        cfg for _, cfg in hc_comb.TILED_COMBINE_DOWN_CONTRACT.choices(q, sm121)
        if cfg.tactic[0] == "pc"
    ]
    assert len(sm121_pc_configs) == 3
    plan = hc_comb.plan_tiled_combine_down(q, device=torch.device("cuda:0"))
    detected = SimpleNamespace(ordinal=0, identity=sm121)
    shared_jobs = set()
    pc_jobs = set()
    for cfg in sm121_pc_configs:
        jobs = plan._compile_jobs(cfg, detected)
        assert len(jobs) == 2
        pc_jobs.add((jobs[0].factory, jobs[0].args[1:]))
        shared_jobs.add((jobs[1].factory, jobs[1].args[1:]))
    assert len(pc_jobs) == 3
    assert len(shared_jobs) == 1


def test_launch_combine_norm_plan_skips_mlp_scratch_when_apply_mlp_fuse_false(monkeypatch):
    seen_scratch_shapes = []

    def fake_exec(
        state, block, proj, gate, inj, gain, combined, normalized, scratch, apply_mlp_fuse, handle
    ):
        del state, block, proj, gate, inj, gain, combined, normalized, handle
        seen_scratch_shapes.append((tuple(scratch.shape), apply_mlp_fuse))

    monkeypatch.setattr(hc_comb, "_execute_combine_norm_tuned", fake_exec)
    query = hc_comb.CombineNormQuery(tokens=8, hidden=512, streams=4, fuse_mlp=True)
    fake_plan = SimpleNamespace(
        handle=7,
        prepared=SimpleNamespace(selection=SimpleNamespace(config=NativeConfig(("b12x",)))),
    )
    state = torch.zeros((8, 4 * 512), dtype=torch.bfloat16)
    block = torch.zeros((8, 512), dtype=torch.bfloat16)
    inj = torch.zeros((8, 4), dtype=torch.bfloat16)
    gain = torch.ones((4 * 512,), dtype=torch.float32)
    scratch_layout = (((16384,), torch.uint8),)

    hc_comb.launch_combine_norm_plan(
        state, block, inj, gain,
        plan=fake_plan, query=query, scratch_layout=scratch_layout,
    )
    hc_comb.launch_combine_norm_plan(
        state, block, inj, gain,
        plan=fake_plan, query=query, scratch_layout=scratch_layout,
        shared_projected=block, shared_gate=torch.zeros((8, 1), dtype=torch.bfloat16),
    )
    assert seen_scratch_shapes == [((1,), False), ((16384,), True)]


def test_prepare_combine_norm_priming_has_empty_owners_and_releases_benchmark_fixtures(monkeypatch):
    """Modeled on tests/preparation/test_tuning.py: verify owners=() and weakref release after session.tune()."""
    from dataclasses import dataclass
    from threading import Event
    from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall
    from ignition.preparation.tuning import RecordedPreparationSession

    @dataclass
    class _FakeRequest:
        plan: object
        name: str
        prepare_call: object = None
        benchmark_call: object = None
        retain_benchmark_call: bool = False

    def _init_session(self, *, device, namespace, **kwargs):
        self.autotune = kwargs["autotune"]
        self.prime = kwargs.get("prime", True)
        self.device = SimpleNamespace(ordinal=0)
        self.namespace = FrozenMapping(namespace)
        self._stop = Event()
        self.compile_workers = 0
        self.race_budget = kwargs.get("race_budget")
        self._scratch_limit = kwargs.get("scratch_limit")
        self._published_owners = {}

    from contextlib import nullcontext
    from b12x.preparation import MemoryRequirements

    def _prepare_session(self, requests, *, autotune, **kwargs):
        for request in requests:
            if autotune and request.benchmark_call is not None:
                trial = request.benchmark_call(request.plan)
                if trial.produce is not None:
                    trial.produce()
                trial.invoke()
            request.plan.selection = SimpleNamespace(
                source="tuned" if autotune else "default",
                config={"tactic": request.plan.tactic},
            )
            call = request.prepare_call(request.plan)
            if call is not None and self.prime:
                if call.produce is not None:
                    call.produce()
                call.invoke()
            # Matches b12x PreparationJob._publish retaining prepare_call.owners until plan release.
            self._published_owners[request.name] = () if call is None else tuple(call.owners)
        return SimpleNamespace(
            coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
            rejected_candidates=0, elapsed_seconds=0.0,
            parent_cute_compilations=0, parent_triton_compilations=0,
            close=lambda: None,
        )

    monkeypatch.setattr(PreparationSession, "__init__", _init_session)
    monkeypatch.setattr(PreparationSession, "prepare", _prepare_session)
    monkeypatch.setattr(
        PreparationSession,
        "candidate_memory_envelope",
        lambda self, reqs: MemoryRequirements(scratch=(), persistent=()),
    )
    monkeypatch.setattr(PreparationSession, "configure_compile_workers", lambda self, count: None)
    monkeypatch.setattr(PreparationSession, "configure_scratch_limit", lambda self, limit: None)
    monkeypatch.setattr(PreparationSession, "_check_thread", lambda self: None)
    monkeypatch.setattr(PreparationSession, "_synchronize", lambda self: None)
    monkeypatch.setattr(PreparationSession, "close", lambda self: self._published_owners.clear())
    monkeypatch.setattr("ignition.preparation.host_memory.available_bytes", lambda: 128 << 30)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (24 << 30, 32 << 30))
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    prime_calls = []

    def _make_fake_plan(tactic: tuple, label: str):
        plan = SimpleNamespace(
            component_id=f"flare.test_{label}",
            contract=SimpleNamespace(config_payload=lambda cfg: FrozenMapping(cfg)),
            tactic=tactic,
            prepared=SimpleNamespace(selection=SimpleNamespace(config=NativeConfig(tactic))),
            scratch_specs=lambda: (),
            run=lambda *a: prime_calls.append(label),
        )
        plan.request = lambda **kw: _FakeRequest(plan=plan, **kw)
        return plan

    class _TrackableCNInputs:
        def __init__(self, query, dev):
            self.query = query
            self.buf = torch.zeros((4,), dtype=torch.bfloat16)

        def call(self, state, norm_gain):
            return PreparedCall(
                run=lambda: state.run(
                    self.buf, self.buf, self.buf, self.buf, self.buf, norm_gain,
                    self.buf, self.buf, self.buf, self.query.fuse_mlp,
                ),
                produce=lambda: None,
                output=self.buf,
                owners=(self, norm_gain),
            )

    class _TrackableTiledInputs:
        def __init__(self, query, dev):
            self.query = query
            self.buf = torch.zeros((4,), dtype=torch.bfloat16)

        def call(self, state, norm_gain, down_weight):
            return PreparedCall(
                run=lambda: state.run(
                    self.buf, self.buf, self.buf, self.buf, self.buf, norm_gain,
                    down_weight, self.buf, self.buf, self.buf, self.buf, self.buf, self.buf,
                ),
                produce=lambda: None,
                output=self.buf,
                owners=(self, norm_gain, down_weight),
            )

    cn_refs = []
    tiled_refs = []

    def _cn_ctor(q, d):
        obj = _TrackableCNInputs(q, d)
        cn_refs.append(weakref.ref(obj))
        return obj

    def _tiled_ctor(q, d):
        obj = _TrackableTiledInputs(q, d)
        tiled_refs.append(weakref.ref(obj))
        return obj

    monkeypatch.setattr(qwen_hc, "CombineNormBenchmarkInputs", _cn_ctor)
    monkeypatch.setattr(qwen_hc, "TiledCombineDownBenchmarkInputs", _tiled_ctor)
    monkeypatch.setattr(qwen_hc, "supports_tiled_combine_down", lambda *a, **kw: kw.get("hidden") == 2560)
    monkeypatch.setattr(qwen_hc, "supports_tunable_combine_norm", lambda *a, **kw: True)
    monkeypatch.setattr(qwen_hc, "_device_identity_for_combine", lambda _d: _dev((12, 1), 48))
    monkeypatch.setattr(qwen_hc, "_combine_norm_default_tactic", lambda q, d: ("triton", False))
    monkeypatch.setattr(qwen_hc, "_tiled_combine_down_default_tactic", lambda q, d: ("lockstep", 32, 128))
    monkeypatch.setattr(qwen_hc, "_combine_norm_scratch_bytes", lambda q, t: 0)
    monkeypatch.setattr(qwen_hc, "_tiled_combine_down_scratch_bytes", lambda q, t: 0)
    monkeypatch.setattr(
        qwen_hc,
        "plan_combine_norm",
        lambda q, *, device: _make_fake_plan(("triton", False), "cn"),
    )
    monkeypatch.setattr(
        qwen_hc,
        "plan_tiled_combine_down",
        lambda q, *, device: _make_fake_plan(("lockstep", 32, 128), "tiled"),
    )

    def _make_pair(tokens: int, hidden: int, lowrank: int):
        res_w = 4 * hidden
        first = object.__new__(qwen_hc.PreparedHyperconnection)
        first.tokens = tokens
        first.hidden_size = hidden
        first.lowrank = lowrank
        first.injection = torch.zeros((tokens, 4), dtype=torch.bfloat16)
        first.plans = {}
        first.scratch = SimpleNamespace(
            normalized=torch.zeros((tokens, res_w), dtype=torch.bfloat16),
            block_input=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
            injection_logits=torch.zeros((tokens, 4), dtype=torch.bfloat16),
            gate_workspace=torch.zeros((tokens, res_w), dtype=torch.bfloat16),
            bottleneck=torch.zeros((tokens, lowrank), dtype=torch.bfloat16),
        )
        fol = object.__new__(qwen_hc.PreparedHyperconnection)
        fol.tokens = tokens
        fol.hidden_size = hidden
        fol.lowrank = lowrank
        fol.eps = 1e-6
        fol.injection = torch.zeros((tokens, 4), dtype=torch.bfloat16)
        fol.norm_gain = torch.ones((res_w,), dtype=torch.float32)
        fol.down = SimpleNamespace(weight=torch.zeros((lowrank + 16, res_w), dtype=torch.bfloat16))
        fol.gate = SimpleNamespace(supports_from_combined=False)
        fol.scratch = SimpleNamespace(
            normalized=torch.zeros((tokens, res_w), dtype=torch.bfloat16),
            bottleneck=torch.zeros((tokens, lowrank), dtype=torch.bfloat16),
        )
        priming = torch.zeros((tokens, res_w), dtype=torch.bfloat16)
        return first, fol, priming

    # 1. Under autotune_effort="off": benchmark fixtures must NEVER be allocated, and _published_owners is empty.
    sess_off = RecordedPreparationSession(
        device=0,
        checkpoint="test-hc-owners-off",
        workload_schema="test-hc-owners",
        numerical_policy="bf16",
        autotune_effort="off",
    )
    cn_hc, cn_fol, cn_prim = _make_pair(8, 512, 64)
    cn_hc.prepare_combine_norm(
        cn_fol, priming_state=cn_prim, session=sess_off,
        name="cn_off", fuse_mlp=True, allow_triton_combine_norm=True, allow_combine_mix=False,
    )
    td_hc, td_fol, td_prim = _make_pair(8, 2560, 320)
    td_hc.prepare_combine_norm(
        td_fol, priming_state=td_prim, session=sess_off,
        name="td_off", fuse_mlp=True, allow_triton_combine_norm=True, allow_combine_mix=True,
    )
    sess_off.tune()
    assert not cn_refs, "effort=off must not allocate CombineNormBenchmarkInputs"
    assert not tiled_refs, "effort=off must not allocate TiledCombineDownBenchmarkInputs"
    assert not sess_off._published_owners["cn_off"]
    assert not sess_off._published_owners["td_off"]
    sess_off.close()

    # 2. Under autotune_effort="default": benchmark fixtures are created during tuning and freed on tune() exit.
    sess_def = RecordedPreparationSession(
        device=0,
        checkpoint="test-hc-owners-default",
        workload_schema="test-hc-owners",
        numerical_policy="bf16",
        autotune_effort="default",
    )
    cn_hc, cn_fol, cn_prim = _make_pair(8, 512, 64)
    cn_hc.prepare_combine_norm(
        cn_fol, priming_state=cn_prim, session=sess_def,
        name="cn_def", fuse_mlp=True, allow_triton_combine_norm=True, allow_combine_mix=False,
    )
    td_hc, td_fol, td_prim = _make_pair(8, 2560, 320)
    td_hc.prepare_combine_norm(
        td_fol, priming_state=td_prim, session=sess_def,
        name="td_def", fuse_mlp=True, allow_triton_combine_norm=True, allow_combine_mix=True,
    )
    sess_def.tune()
    gc.collect()
    assert cn_refs and all(ref() is None for ref in cn_refs), "CombineNormBenchmarkInputs leaked past tune()"
    assert tiled_refs and all(ref() is None for ref in tiled_refs), "TiledCombineDownBenchmarkInputs leaked past tune()"
    assert not sess_def._published_owners["cn_def"]
    assert not sess_def._published_owners["td_def"]
    sess_def.close()
