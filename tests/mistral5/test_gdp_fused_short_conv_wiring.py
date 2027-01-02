# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract and CUDA parity tests for fused short_conv + gdp_prefill in Mistral 5."""

from __future__ import annotations

from dataclasses import make_dataclass, replace
import gc
import inspect
import os
from types import SimpleNamespace

import pytest
import torch
from b12x._lib.scratch import ScratchBufferSpec
from b12x.preparation import FrozenMapping
from b12x.sequence import gdp_prefill as real_gdp_prefill

from hyperflare_recipes.fixtures.recurrent import BenchmarkStateArena, register_benchmark_state
from hyperflare_recipes.recipes.mistral5 import bootstrap as mistral5_bootstrap
from hyperflare_recipes.recipes.mistral5 import gdp as mistral5_gdp
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.decoder import DecoderScratch
from hyperflare_recipes.recipes.mistral5.gdp import (
    GDPMetadata,
    GDPRecords,
    GDPScratch,
    MixedGDPPacking,
    MixedGDPPartitions,
    MixedGDPScratch,
    PreparedGDP,
    _gdp_benchmark_call,
    gdp_prefill_supports_fused_short_conv,
    gdp_uses_fused_short_conv,
)
from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
from hyperflare_recipes.recipes.mistral5.weights import GDPWeights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from .test_flash_variant import _flash_params_dict
from .test_gdp_benchmark_state import (
    _fake_prepared_candidate,
    _make_gdp_args,
    _make_recorded_session,
    _make_vmm_like_pool,
    _patch_cpu_session_backend,
    _tiny_mistral5_config,
)

_RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"


class _CpuAsCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def _as_cuda(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_CpuAsCudaTensor)


def _tiny_gdp_weights(
    cfg: Mistral5Config,
    *,
    device: torch.device | str = "cpu",
    gen: torch.Generator | None = None,
) -> GDPWeights:
    g = cfg.gdp
    heads, conv_dim, out_dim = g.n_v_heads, g.conv_dim, g.output_dim
    if gen is None:
        return GDPWeights(
            wqkv_gate=torch.zeros((conv_dim + out_dim, cfg.dim), dtype=torch.bfloat16, device=device),
            w_decay_beta=torch.zeros((g.decay_dim + g.beta_dim, cfg.dim), dtype=torch.bfloat16, device=device),
            wo=torch.zeros((cfg.dim, out_dim), dtype=torch.bfloat16, device=device),
            conv1d=torch.randn((conv_dim, g.conv_kernel_size), dtype=torch.bfloat16, device=device) * 0.1,
            A_log=torch.zeros((heads,), dtype=torch.float32, device=device),
            dt_bias=torch.zeros((heads,), dtype=torch.float32, device=device),
            o_norm=torch.ones((out_dim,), dtype=torch.float32, device=device),
            q_dim=g.q_dim, k_dim=g.k_dim, v_dim=g.v_dim, output_dim=out_dim, local_heads=heads,
        )
    return GDPWeights(
        wqkv_gate=torch.randn((conv_dim + out_dim, cfg.dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        w_decay_beta=torch.randn((g.decay_dim + g.beta_dim, cfg.dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        wo=torch.randn((cfg.dim, out_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        conv1d=torch.randn((conv_dim, g.conv_kernel_size), dtype=torch.bfloat16, device=device, generator=gen) * 0.2,
        A_log=torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.2,
        dt_bias=torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.2,
        o_norm=torch.ones((out_dim,), dtype=torch.bfloat16, device=device),
        q_dim=g.q_dim, k_dim=g.k_dim, v_dim=g.v_dim, output_dim=out_dim, local_heads=heads,
    )


def _make_stub_session():
    finalizers: list = []

    class _StubSession:
        def declare(self, reqs, **_kw):
            for req in reqs:
                req.plan.requests.append(req)

        def register_finalizer(self, fn, **_kw):
            finalizers.append(fn)

        def finalize(self):
            for fn in finalizers:
                fn()

    return _StubSession()


def _install_gdp_stubs(monkeypatch: pytest.MonkeyPatch, *, fused: bool) -> dict[str, list]:
    """Install CPU stubs for external CUDA ops so PreparedGDP wiring runs without a GPU."""
    log: dict[str, list] = {
        k: []
        for k in (
            "short_conv_plans", "short_conv_runs", "short_conv_out_calls",
            "gdp_prefill_caps", "gdp_prefill_invocations", "gdp_prefill_binds",
            "gdp_prefill_runs", "gdp_prefill_out_calls", "gdp_prefill_fused_out_calls",
            "gdp_decode_runs",
        )
    }

    class _StubProj:
        def __init__(self, src, weight, dst, **_kw):
            self.dst, self._functional = dst, False

        def functional(self, **_kw):
            self._functional = True
            return self

        def __call__(self, source, **_kw):
            return torch.zeros((source.shape[0], self.dst.shape[1]), dtype=self.dst.dtype) if self._functional else self.dst

    class _StubNorm:
        def __init__(self, recurrence, gate, weight, dst, live, **_kw):
            self.dst, self.encoded = dst, False

        def functional(self, **_kw):
            return self

        def __call__(self, *args, **_kw):
            return torch.zeros_like(args[0]) if args else self.dst

    def _make_plan(handle: int, kind: str):
        spec = ScratchBufferSpec(name=f"{kind}_scratch", shape=(64,), dtype=torch.uint8, device=torch.device("cpu"))
        plan = SimpleNamespace(handle=handle, requests=[], scratch_specs=lambda: (spec,), layout=SimpleNamespace(scratch_specs=lambda: (spec,)))
        plan.request = lambda **kw: SimpleNamespace(plan=plan, **kw)
        return plan

    prefill_fields = [
        ("device", object), ("max_tokens", int), ("max_seqs", int), ("max_state_slots", int), ("heads", int),
        ("num_householder", int, 3), ("key_head_dim", int, 128), ("value_head_dim", int, 64),
        ("qk_l2norm", bool, True), ("fused_gate", bool, True),
        ("checkpoint_export", bool, False), ("null_state_index", object, None),
    ]
    if fused:
        prefill_fields.extend([
            ("fuse_short_conv", bool, False),
            ("conv_kernel_size", int, 4),
            ("conv_round_before_silu", bool, False),
        ])
    _PrefillCaps = make_dataclass("_PrefillCaps", prefill_fields, frozen=True, kw_only=True)

    stub_sc = SimpleNamespace(
        Caps=lambda **kw: SimpleNamespace(**kw),
        invocation_from_tensors=lambda **kw: FrozenMapping({k: str(v.dtype) for k, v in kw.items() if isinstance(v, torch.Tensor)}),
        plan=lambda caps, *, invocation=None: (log["short_conv_plans"].append((caps, invocation)), _make_plan(100 + len(log["short_conv_plans"]), "short_conv"))[1],
        bind=lambda plan, *, scratch, **kw: SimpleNamespace(
            plan=plan, scratch=scratch, gathered_state=torch.zeros((16,), dtype=torch.uint8),
            request_ids=torch.zeros((4,), dtype=torch.int32), **kw,
        ),
        run=lambda binding: log["short_conv_runs"].append(binding),
    )
    pf_attrs = {
        "Caps": _PrefillCaps,
        "invocation_from_tensors": lambda **kw: (log["gdp_prefill_invocations"].append(dict(kw)), FrozenMapping({"fused": "conv_weight" in kw}))[1],
        "plan": lambda caps, *, invocation=None: (log["gdp_prefill_caps"].append(caps), _make_plan(200 + len(log["gdp_prefill_caps"]), "gdp_prefill"))[1],
        "bind": lambda plan, *, scratch, **kw: (bd := SimpleNamespace(plan=plan, scratch=scratch, **kw), log["gdp_prefill_binds"].append(bd))[0],
        "run": lambda binding, **opts: log["gdp_prefill_runs"].append((binding, opts)),
    }
    if fused:
        pf_attrs["gdp_prefill_fused_conv_out"] = lambda *args: log["gdp_prefill_fused_out_calls"].append(args)
    stub_dec = SimpleNamespace(
        Caps=lambda **kw: SimpleNamespace(**kw),
        invocation_from_tensors=lambda **kw: FrozenMapping({}),
        plan=lambda caps, *, invocation=None: _make_plan(300, "gdp_decode"),
        bind=lambda plan, *, scratch, **kw: SimpleNamespace(plan=plan, scratch=scratch, **kw),
        run=lambda binding, **opts: log["gdp_decode_runs"].append((binding, opts)),
    )

    for attr, val in (
        ("prepare_projection", lambda *a, **kw: _StubProj(*a, **kw)),
        ("UnquantizedProjection", _StubProj),
        ("PreparedGatedRMSNorm", _StubNorm),
        ("short_conv", stub_sc),
        ("gdp_prefill", SimpleNamespace(**pf_attrs)),
        ("gdp_decode", stub_dec),
        ("short_conv_out", lambda *args: log["short_conv_out_calls"].append(args)),
        ("gdp_prefill_out", lambda *args: log["gdp_prefill_out_calls"].append(args)),
        ("declare", lambda session, reqs: session.declare(reqs)),
        ("register_finalizer", lambda session, fn, **_kw: session.register_finalizer(fn)),
        (
            "prepare_sequence_binding",
            lambda plan, args, *, session, public_bind, set_binding, **_kw: session.register_finalizer(
                lambda: set_binding(public_bind(plan, scratch=torch.zeros((64,), dtype=torch.uint8), **args))
            ),
        ),
        ("prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=SimpleNamespace())),
        ("launch_triton", lambda *a, **kw: None),
        ("record_numeric_tensor", lambda _t: None),
    ):
        monkeypatch.setattr(mistral5_gdp, attr, val)
    return log


def _make_tiny_gdp_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fused: bool,
    mode: str = "prefill",
    tokens: int = 16,
    checkpoint_export: bool = False,
    decode_mode: str = "decode",
) -> SimpleNamespace:
    """Build a minimal CPU-stubbed PreparedGDP fixture for prefill or mixed tests."""
    log = _install_gdp_stubs(monkeypatch, fused=fused)
    cfg = _tiny_mistral5_config()
    weights = _tiny_gdp_weights(cfg)
    pool = Mistral5StatePool.for_model(cfg, slots=6 if mode == "mixed" else 4, pages=2, device="cpu", speculative_tokens=3)
    state = pool.gdp(0)
    meta = GDPMetadata.allocate(4 if mode == "mixed" else 2, "cpu", checkpoint_export=checkpoint_export)
    source = _as_cuda(torch.zeros((tokens, cfg.dim), dtype=torch.bfloat16))
    parts, records, max_width = None, None, 1
    if mode == "mixed":
        prompt_tokens, decode_tokens = 12, 4
        assert tokens == prompt_tokens + decode_tokens
        max_width = 2 if decode_mode == "verify" else 1
        records = (
            GDPRecords.allocate(2, cfg.gdp.n_v_heads, max_width, "cpu", num_householder=cfg.gdp.num_householder)
            if decode_mode == "verify"
            else None
        )
        parts = MixedGDPPartitions(
            prompt_metadata=GDPMetadata.allocate(1, "cpu"),
            decode_metadata=GDPMetadata.allocate(2, "cpu"),
            decode_mode=decode_mode,
            scratch=MixedGDPScratch.allocate(prompt_tokens, decode_tokens, cfg.gdp, "cpu"),
            packing=MixedGDPPacking.allocate(prompt_tokens, decode_tokens, tokens, "cpu"),
        )

    def _build(
        scratch: GDPScratch,
        *,
        name: str,
        op_mode: str = mode,
        op_source: torch.Tensor = source,
        op_meta: GDPMetadata = meta,
        functional: bool = False,
        **extra,
    ) -> PreparedGDP:
        session = _make_stub_session()
        op = PreparedGDP(
            weights, cfg.gdp, op_source, scratch, state, op_meta,
            mode=op_mode, session=session, name=name, **extra,
        )
        if functional:
            op.functional(session=session)
        session.finalize()
        return op

    return SimpleNamespace(
        cfg=cfg, weights=weights, pool=pool, state=state, meta=meta,
        source=source, log=log, parts=parts, records=records, max_width=max_width, build=_build,
    )


def test_capability_detection_stock_vs_fused_and_kernel_size_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capability probe stays False on stock b12x, partial APIs, and non-4-tap configs."""
    cfg = _tiny_mistral5_config().gdp
    required_caps = {"fuse_short_conv", "conv_kernel_size", "conv_round_before_silu"}
    stock_expected = callable(getattr(real_gdp_prefill, "gdp_prefill_fused_conv_out", None)) and (
        required_caps <= set(real_gdp_prefill.Caps.__dataclass_fields__)
    )
    assert gdp_prefill_supports_fused_short_conv(cfg) is stock_expected

    def _dc(*names: str):
        return make_dataclass("_Caps", [(n, object, None) for n in names], frozen=True, kw_only=True)

    def _noop(*_a):
        return None

    def _non_dc_complete(*, fuse_short_conv=False, conv_kernel_size=4, conv_round_before_silu=False):
        return None

    complete_caps = _dc("fuse_short_conv", "conv_kernel_size", "conv_round_before_silu")
    for stub in (
        SimpleNamespace(Caps=complete_caps),
        SimpleNamespace(Caps=complete_caps, gdp_prefill_fused_conv_out=None),
        SimpleNamespace(Caps=_dc("fuse_short_conv", "conv_round_before_silu"), gdp_prefill_fused_conv_out=_noop),
        SimpleNamespace(Caps=_dc("fuse_short_conv", "conv_kernel_size"), gdp_prefill_fused_conv_out=_noop),
        SimpleNamespace(Caps=_dc("conv_kernel_size", "conv_round_before_silu"), gdp_prefill_fused_conv_out=_noop),
        SimpleNamespace(Caps=lambda *, fuse_short_conv=False, conv_kernel_size=4: None, gdp_prefill_fused_conv_out=_noop),
    ):
        monkeypatch.setattr(mistral5_gdp, "gdp_prefill", stub)
        assert gdp_prefill_supports_fused_short_conv(cfg) is False

    monkeypatch.setattr(mistral5_gdp, "gdp_prefill", SimpleNamespace(Caps=_non_dc_complete, gdp_prefill_fused_conv_out=_noop))
    assert gdp_prefill_supports_fused_short_conv(cfg) is True

    monkeypatch.setattr(mistral5_gdp, "gdp_prefill", SimpleNamespace(Caps=complete_caps, gdp_prefill_fused_conv_out=_noop))
    assert gdp_prefill_supports_fused_short_conv(cfg) is True
    assert gdp_prefill_supports_fused_short_conv(replace(cfg, conv_kernel_size=3)) is False
    assert gdp_prefill_supports_fused_short_conv(replace(cfg, conv_kernel_size=5)) is False
    assert gdp_uses_fused_short_conv(cfg, "prefill") is True
    assert gdp_uses_fused_short_conv(cfg, "mixed") is True
    assert gdp_uses_fused_short_conv(cfg, "decode") is False
    assert gdp_uses_fused_short_conv(cfg, "verify") is False
    assert gdp_uses_fused_short_conv(replace(cfg, conv_kernel_size=3), "prefill") is False
    with pytest.raises(TypeError):
        gdp_prefill_supports_fused_short_conv()  # type: ignore[call-arg]


def test_scratch_elision_omits_convolved_qkv_and_shrinks_decoder_overlay_slab_cpu() -> None:
    """Omitting convolved_qkv removes the buffer from GDPScratch and shrinks DecoderScratch.overlay_slab."""
    cfg = _tiny_mistral5_config()
    s_full = GDPScratch.allocate(64, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=True)
    s_fused = GDPScratch.allocate(64, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=False)
    assert s_full.convolved_qkv is not None
    assert s_fused.convolved_qkv is None and s_fused.rows(16).convolved_qkv is None
    assert s_fused.projected_qkv.shape == (64, cfg.gdp.conv_dim)
    assert s_fused.projected_qkv.stride(0) == cfg.gdp.conv_dim + cfg.gdp.output_dim

    flash_cfg = Mistral5Config.from_dict(_flash_params_dict())
    dec_kw = dict(
        world_size=2, compute_logits=False, allocate_w2_mx=True, allocate_intermediate=False,
        include_mxfp8_indexer_q=True, include_bf16_indexer_q=False,
    )
    dec_unfused = DecoderScratch.allocate(8192, flash_cfg, "meta", include_gdp_convolved_qkv=True, **dec_kw)
    dec_fused = DecoderScratch.allocate(8192, flash_cfg, "meta", include_gdp_convolved_qkv=False, **dec_kw)
    assert dec_unfused.gdp.convolved_qkv is not None
    assert dec_fused.gdp.convolved_qkv is None and dec_fused.rows(4096).gdp.convolved_qkv is None
    assert dec_unfused.overlay_slab is not None and dec_fused.overlay_slab is not None
    expected_conv_bytes = 8192 * (flash_cfg.gdp.conv_dim // 2) * 2
    assert expected_conv_bytes == 230_686_720
    assert dec_unfused.gdp.convolved_qkv.nbytes == expected_conv_bytes
    slab_delta = dec_unfused.overlay_slab.nbytes - dec_fused.overlay_slab.nbytes
    assert dec_fused.overlay_slab.nbytes < dec_unfused.overlay_slab.nbytes
    assert 200 * 1024 * 1024 <= slab_delta <= expected_conv_bytes
    assert mistral5_bootstrap._decoder_scratch_tensors(dec_fused) == []


def test_prepared_gdp_prefill_unfused_fallback_and_fail_closed_scratch_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """On stock flashinfer without fused short_conv, prefill keeps separate short_conv and rejects None scratch."""
    env = _make_tiny_gdp_env(monkeypatch, fused=False)
    scratch_none = GDPScratch.allocate(16, env.cfg.dim, env.cfg.gdp, "cpu", include_convolved_qkv=False)
    with pytest.raises(ValueError, match="convolved_qkv"):
        env.build(scratch_none, name="unfused.fail")

    scratch = GDPScratch.allocate(16, env.cfg.dim, env.cfg.gdp, "cpu", include_convolved_qkv=True)
    op = env.build(scratch, name="unfused.prefill")
    assert op._fuse_short_conv is False and op.conv_plan is not None and op.conv_binding is not None
    assert len(env.log["short_conv_plans"]) == 1 and len(env.log["gdp_prefill_caps"]) == 1
    assert not hasattr(env.log["gdp_prefill_caps"][0], "fuse_short_conv")
    assert "conv_weight" not in env.log["gdp_prefill_invocations"][0]
    assert scratch.convolved_qkv is not None
    assert env.log["gdp_prefill_binds"][0].q.untyped_storage().data_ptr() == scratch.convolved_qkv.untyped_storage().data_ptr()

    op(env.source)
    assert len(env.log["short_conv_runs"]) == 1 and len(env.log["gdp_prefill_runs"]) == 1


@pytest.mark.parametrize("checkpoint_export", [False, True])
def test_prepared_gdp_prefill_fused_wiring_bound_and_functional_cpu(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_export: bool,
) -> None:
    """Fused prefill skips short_conv, omits convolved_qkv, passes strided raw QKV, and binds 28 functional args."""
    env = _make_tiny_gdp_env(monkeypatch, fused=True, checkpoint_export=checkpoint_export)
    scratch = GDPScratch.allocate(16, env.cfg.dim, env.cfg.gdp, "cpu", include_convolved_qkv=False)
    assert scratch.convolved_qkv is None

    op = env.build(scratch, name="fused.prefill", checkpoint_export=checkpoint_export)
    assert op._fuse_short_conv is True and op.conv_plan is None and op.conv_binding is None
    assert len(env.log["short_conv_plans"]) == 0 and len(env.log["gdp_prefill_caps"]) == 1
    caps = env.log["gdp_prefill_caps"][0]
    assert caps.fuse_short_conv is True and caps.conv_kernel_size == 4
    assert caps.conv_round_before_silu is False and caps.null_state_index == 0
    assert caps.checkpoint_export is checkpoint_export

    bd = env.log["gdp_prefill_binds"][0]
    expected_stride = env.cfg.gdp.conv_dim + env.cfg.gdp.output_dim
    base_ptr = scratch.projected_qkv_gate.untyped_storage().data_ptr()
    for t in (bd.q, bd.k, bd.v):
        assert t.untyped_storage().data_ptr() == base_ptr and t.stride(0) == expected_stride
    assert bd.conv_weight is env.weights.conv1d and bd.conv_state is env.state.conv_state
    assert bd.conv_state_indices is env.meta.state_slot_ids and bd.conv_state_is_fresh is env.meta.state_is_fresh
    if checkpoint_export:
        assert bd.checkpoint_state_indices is env.meta.checkpoint_state_indices
        assert bd.checkpoint_offsets is env.meta.checkpoint_offsets

    op(env.source)
    assert len(env.log["short_conv_runs"]) == 0 and len(env.log["gdp_prefill_runs"]) == 1
    assert env.log["gdp_prefill_runs"][0][0] is bd
    assert op.run_local(env.source) is scratch.output
    assert len(env.log["short_conv_runs"]) == 0 and len(env.log["gdp_prefill_runs"]) == 2
    assert env.log["gdp_prefill_runs"][1][0] is bd

    op_func = env.build(scratch, name="fused.prefill.func", functional=True, checkpoint_export=checkpoint_export)
    op_func(env.source)
    assert len(env.log["short_conv_out_calls"]) == 0 and len(env.log["gdp_prefill_out_calls"]) == 0
    assert len(env.log["gdp_prefill_fused_out_calls"]) == 1
    fused_args = env.log["gdp_prefill_fused_out_calls"][0]
    assert len(fused_args) == 28
    assert fused_args[17] is env.weights.conv1d and fused_args[18] is None
    assert fused_args[19] is env.state.conv_state and fused_args[20] is env.meta.state_slot_ids
    assert fused_args[21] is env.meta.state_is_fresh and fused_args[22] == op_func.recurrent_plan.handle

    real_fused_out = getattr(real_gdp_prefill, "gdp_prefill_fused_conv_out", None)
    if callable(real_fused_out):
        real_sig = inspect.signature(getattr(real_fused_out, "_init_fn", real_fused_out))
        real_params = list(real_sig.parameters)
        assert len(real_params) == 28
        assert real_params[17:23] == [
            "conv_weight", "conv_bias", "conv_state", "conv_state_indices", "conv_state_is_fresh", "plan_handle",
        ]
        bound = real_sig.bind(*fused_args)
        assert bound.arguments["conv_weight"] is env.weights.conv1d and bound.arguments["conv_bias"] is None
        assert bound.arguments["conv_state"] is env.state.conv_state
        assert bound.arguments["conv_state_indices"] is env.meta.state_slot_ids
        assert bound.arguments["conv_state_is_fresh"] is env.meta.state_is_fresh
        assert bound.arguments["plan_handle"] == op_func.recurrent_plan.handle


@pytest.mark.parametrize("decode_mode", ["decode", "verify"])
def test_prepared_gdp_mixed_and_decode_verify_wiring_cpu(
    monkeypatch: pytest.MonkeyPatch,
    decode_mode: str,
) -> None:
    """Mixed prompt lane fuses short_conv without convolved_qkv; decode/verify lanes stay unfused."""
    env = _make_tiny_gdp_env(monkeypatch, fused=True, mode="mixed", decode_mode=decode_mode)
    scratch = GDPScratch.allocate(16, env.cfg.dim, env.cfg.gdp, "cpu", include_convolved_qkv=False)
    op_mix = env.build(
        scratch, name=f"fused.mixed.{decode_mode}",
        max_width=env.max_width, records=env.records, mixed_partitions=env.parts,
    )
    assert op_mix._fuse_short_conv is True
    assert op_mix.prompt_conv_plan is None and op_mix.prompt_conv_binding is None
    assert op_mix.decode_conv_binding is not None
    assert [caps.mode for caps, _ in env.log["short_conv_plans"]] == ["decode"]
    assert env.log["gdp_prefill_caps"][0].fuse_short_conv is True
    p_bd = env.log["gdp_prefill_binds"][0]
    assert p_bd.q.untyped_storage().data_ptr() == env.parts.scratch.prompt_qkv.untyped_storage().data_ptr()
    assert p_bd.conv_weight is env.weights.conv1d and p_bd.conv_state is env.state.conv_state
    assert p_bd.conv_state_indices is env.parts.prompt_metadata.state_slot_ids
    assert p_bd.conv_state_is_fresh is env.parts.prompt_metadata.state_is_fresh

    op_mix(env.source)
    assert len(env.log["gdp_prefill_runs"]) == 1 and len(env.log["gdp_decode_runs"]) == 1
    assert env.log["short_conv_runs"] == [op_mix.decode_conv_binding]

    dec_source = _as_cuda(torch.zeros((4, env.cfg.dim), dtype=torch.bfloat16))
    dec_kw = dict(op_mode=decode_mode, op_source=dec_source, op_meta=env.parts.decode_metadata, max_width=env.max_width, records=env.records)
    with pytest.raises(ValueError, match="convolved_qkv"):
        env.build(GDPScratch.allocate(4, env.cfg.dim, env.cfg.gdp, "cpu", include_convolved_qkv=False), name=f"standalone.{decode_mode}.fail", **dec_kw)
    op_dec = env.build(GDPScratch.allocate(4, env.cfg.dim, env.cfg.gdp, "cpu", include_convolved_qkv=True), name=f"standalone.{decode_mode}", **dec_kw)
    assert op_dec._fuse_short_conv is False and op_dec.conv_binding is not None


def test_prepared_gdp_mixed_unfused_fallback_and_fail_closed_scratch_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unfused mode='mixed' rejects convolved_qkv=None and runs prompt short_conv when provided."""
    env = _make_tiny_gdp_env(monkeypatch, fused=False, mode="mixed")
    with pytest.raises(ValueError, match="convolved_qkv"):
        env.build(GDPScratch.allocate(16, env.cfg.dim, env.cfg.gdp, "cpu", include_convolved_qkv=False), name="unfused.mixed.fail", mixed_partitions=env.parts)

    scratch = GDPScratch.allocate(16, env.cfg.dim, env.cfg.gdp, "cpu", include_convolved_qkv=True)
    op_mix = env.build(scratch, name="unfused.mixed", mixed_partitions=env.parts)
    assert op_mix._fuse_short_conv is False
    assert op_mix.prompt_conv_plan is not None and op_mix.prompt_conv_binding is not None
    assert op_mix.decode_conv_binding is not None
    assert [caps.mode for caps, _ in env.log["short_conv_plans"]] == ["prefill", "decode"]
    assert not hasattr(env.log["gdp_prefill_caps"][0], "fuse_short_conv")
    assert scratch.convolved_qkv is not None
    assert env.log["gdp_prefill_binds"][0].q.untyped_storage().data_ptr() == scratch.convolved_qkv.untyped_storage().data_ptr()

    op_mix(env.source)
    assert env.log["short_conv_runs"] == [op_mix.prompt_conv_binding, op_mix.decode_conv_binding]
    assert len(env.log["gdp_prefill_runs"]) == 1 and len(env.log["gdp_decode_runs"]) == 1


def test_gdp_benchmark_call_borrows_disjoint_conv_state_and_preserves_unbacked_rows_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fused prefill autotuning populates conv_* operands, borrows disjoint pool offsets, and preserves unbacked rows."""
    _patch_cpu_session_backend(monkeypatch)
    cfg = _tiny_mistral5_config()
    backed_slots, reserved_slots, seq_cap = 6, 20, 2
    pool = _make_vmm_like_pool(cfg, backed_slots=backed_slots, reserved_slots=reserved_slots)
    pool.reserved_backing.fill_(0x5A)
    gdp_state = pool.gdp(0)
    args = _make_gdp_args(gdp_state.recurrent_state, mode="prefill", tokens=32, seq_cap=seq_cap)
    args.update(
        conv_weight=torch.randn((cfg.gdp.conv_dim, cfg.gdp.conv_kernel_size), dtype=torch.bfloat16),
        conv_state=gdp_state.conv_state,
        conv_state_indices=torch.full((seq_cap,), -1, dtype=torch.int64),
        conv_state_is_fresh=torch.zeros((seq_cap,), dtype=torch.bool),
    )

    def _bench(call_args: dict, session, name: str, run_options: dict | None = None):
        return _gdp_benchmark_call(
            _fake_prepared_candidate(128), args=call_args, session=session, name=name,
            mode="prefill", max_width=1, workspace=None, run_options=run_options or {},
        )

    def _reg_session(checkpoint: str):
        s = _make_recorded_session(checkpoint=checkpoint)
        register_benchmark_state(s, pool.reserved_backing, storage=pool.reserved_backing, restore=pool.clear_for_preparation)
        s._tune_status = "tuning"
        return s

    session = _reg_session("fused-conv-bench")
    try:
        call = _bench(args, session, "fused.block0", {"scale": 128**-0.5})
        bench_args, arena, _, binding = call.owners
        assert isinstance(arena, BenchmarkStateArena) and arena.allocated_nbytes == 0
        bench_rec, bench_conv = bench_args["recurrent_state"], bench_args["conv_state"]
        assert bench_conv.untyped_storage().data_ptr() == pool.reserved_backing.untyped_storage().data_ptr()
        assert bench_conv.shape == gdp_state.conv_state.shape and bench_conv.stride() == gdp_state.conv_state.stride()
        rec_row_bytes = int(bench_rec[0].numel()) * bench_rec.element_size()
        conv_off_bytes = bench_conv.storage_offset() * bench_conv.element_size()
        conv_row_bytes = int(bench_conv[0].numel()) * bench_conv.element_size()
        assert conv_off_bytes >= rec_row_bytes and conv_off_bytes % 256 == 0
        assert conv_off_bytes + conv_row_bytes <= pool.layout.row_bytes
        assert bench_args["conv_weight"] is args["conv_weight"] and binding.conv_state is bench_conv
        assert bench_args["conv_state_indices"].tolist() == [1, 2]
        assert bench_args["conv_state_is_fresh"].tolist() == [False, False]

        live_slots = seq_cap + 1
        bench_rec[:live_slots].fill_(float("nan"))
        bench_conv[:live_slots].fill_(float("nan"))
        call.reset()
        assert not bench_rec[:live_slots].count_nonzero() and not bench_conv[:live_slots].count_nonzero()
        assert torch.all(pool.reserved_backing[live_slots:] == 0x5A)
        assert torch.all(pool.reserved_backing[backed_slots:] == 0x5A)
    finally:
        session.close()

    # Contiguous standalone recurrent_state allocates a private bench conv_state.
    contig_rec = torch.zeros((4, cfg.gdp.n_v_heads, cfg.gdp.v_head_dim, cfg.gdp.qk_head_dim), dtype=torch.float32)
    contig_conv = torch.full((4, cfg.gdp.conv_dim, 6), 3.0, dtype=torch.bfloat16)
    c_args = _make_gdp_args(contig_rec, mode="prefill", tokens=16, seq_cap=1)
    c_args.update(
        conv_weight=args["conv_weight"], conv_state=contig_conv,
        conv_state_indices=torch.full((1,), -1, dtype=torch.int64),
        conv_state_is_fresh=torch.zeros((1,), dtype=torch.bool),
    )
    c_call = _bench(c_args, SimpleNamespace(), "fused.contig")
    c_bench = c_call.owners[0]
    assert c_bench["conv_state"].data_ptr() not in (contig_conv.data_ptr(), c_bench["recurrent_state"].data_ptr())
    c_call.reset()
    assert torch.all(contig_conv == 3.0)

    # Padded conv_state.stride(1) within row bounds borrows; oversized stride(1) or non-unit stride(2) falls back.
    rec_row_bytes = int(gdp_state.recurrent_state[0].numel()) * gdp_state.recurrent_state.element_size()
    conv_off = ((rec_row_bytes + 255) // 256) * 256
    elem_bytes = gdp_state.conv_state.element_size()
    slot_row_elems = pool.layout.row_bytes // elem_bytes
    conv_dim, conv_width = int(gdp_state.conv_state.shape[1]), int(gdp_state.conv_state.shape[2])
    padded_fit_stride1 = conv_width + 2
    assert conv_off + ((conv_dim - 1) * padded_fit_stride1 + conv_width) * elem_bytes <= pool.layout.row_bytes
    padded_fit_conv = pool.reserved_backing.view(gdp_state.conv_state.dtype).as_strided(
        (reserved_slots, conv_dim, conv_width), (slot_row_elems, padded_fit_stride1, 1), conv_off // elem_bytes,
    )
    oversized_stride1 = (pool.layout.row_bytes // elem_bytes) // max(conv_dim - 1, 1) + 2
    oversized_conv = torch.zeros(
        (reserved_slots * slot_row_elems + (conv_dim - 1) * oversized_stride1 + conv_width,),
        dtype=gdp_state.conv_state.dtype,
    ).as_strided((reserved_slots, conv_dim, conv_width), (slot_row_elems, oversized_stride1, 1))
    transposed_conv = torch.zeros((reserved_slots, slot_row_elems), dtype=gdp_state.conv_state.dtype).as_strided(
        (reserved_slots, conv_dim, conv_width), (slot_row_elems, 1, conv_dim),
    )

    stride_session = _reg_session("fused-conv-stride-checks")
    try:
        fit_conv = _bench(dict(args, conv_state=padded_fit_conv), stride_session, "fused.padded_fit").owners[0]["conv_state"]
        assert fit_conv.untyped_storage().data_ptr() == pool.reserved_backing.untyped_storage().data_ptr()
        assert fit_conv.stride() == (slot_row_elems, padded_fit_stride1, 1)
        for label, bad_conv in (("oversized_stride1", oversized_conv), ("non_unit_stride2", transposed_conv)):
            fb = _bench(dict(args, conv_state=bad_conv), stride_session, f"fused.{label}").owners[0]["conv_state"]
            assert fb.untyped_storage().data_ptr() != pool.reserved_backing.untyped_storage().data_ptr()
            assert fb.shape == bad_conv.shape and fb.is_contiguous()
    finally:
        stride_session.close()


def test_decoder_scratch_split_two_halves_propagates_omitted_convolved_qkv_cpu() -> None:
    """split_two_halves fits inside the reduced overlay_slab when include_gdp_convolved_qkv=False."""
    cfg = _tiny_mistral5_config()
    common_kw = dict(world_size=2, include_gdp_convolved_qkv=False, include_mxfp8_gdp_gated=False, include_bf16_gdp_gated=True)
    scratch = DecoderScratch.allocate(512, cfg, "cpu", compute_logits=False, **common_kw)
    assert scratch.gdp.convolved_qkv is None and scratch.overlay_slab is not None
    halves = scratch.split_two_halves(cfg, allocate_w2_mx=False, allocate_intermediate=True, **common_kw)
    assert halves is not None
    s0, s1 = halves
    assert s0.gdp.convolved_qkv is None and s1.gdp.convolved_qkv is None
    assert s0.overlay_slab is not None and s1.overlay_slab is not None
    assert s0.overlay_slab.untyped_storage().data_ptr() == scratch.overlay_slab.untyped_storage().data_ptr()
    assert s1.overlay_slab.untyped_storage().data_ptr() == scratch.overlay_slab.untyped_storage().data_ptr()
    assert s0.overlay_slab.data_ptr() != s1.overlay_slab.data_ptr()

    flash_cfg = Mistral5Config.from_dict(_flash_params_dict())
    flash_kw = dict(
        **common_kw, allocate_w2_mx=True, allocate_intermediate=False,
        include_mxfp8_indexer_q=True, include_bf16_indexer_q=False,
    )
    flash_scratch = DecoderScratch.allocate(8192, flash_cfg, "meta", compute_logits=False, **flash_kw)
    assert flash_scratch.gdp.convolved_qkv is None and flash_scratch.overlay_slab is not None
    flash_halves = flash_scratch.split_two_halves(flash_cfg, **flash_kw)
    assert flash_halves is not None
    f0, f1 = flash_halves
    assert f0.gdp.convolved_qkv is None and f1.gdp.convolved_qkv is None
    assert f0.overlay_slab is not None and f1.overlay_slab is not None
    assert f0.overlay_slab.storage_offset() == 0
    assert f1.overlay_slab.storage_offset() == f0.overlay_slab.nbytes
    assert f0.overlay_slab.nbytes + f1.overlay_slab.nbytes <= flash_scratch.overlay_slab.nbytes


@pytest.mark.skipif(not _RUN_CUDA, reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)")
def test_prepared_gdp_prefill_fused_vs_unfused_parity_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fused PreparedGDP prefill matches unfused short_conv + gdp_prefill across varlen fresh/continuation rows."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cfg = _tiny_mistral5_config()
    if not gdp_prefill_supports_fused_short_conv(cfg.gdp):
        pytest.skip("b12x fused short_conv gdp_prefill unavailable")

    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(2027)
    weights = _tiny_gdp_weights(cfg, device=device, gen=gen)
    tokens, max_seqs, slots, q_lens = 32, 4, 6, [1, 2, 19]
    live_tokens = sum(q_lens)
    source = torch.randn((tokens, cfg.dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    probe_pool = Mistral5StatePool.for_model(cfg, slots=slots, pages=2, device=device, speculative_tokens=3)
    init_conv = torch.randn(probe_pool.gdp(0).conv_state.shape, dtype=probe_pool.gdp(0).conv_state.dtype, device=device, generator=gen) * 0.25
    init_rec = torch.randn(probe_pool.gdp(0).recurrent_state.shape, dtype=probe_pool.gdp(0).recurrent_state.dtype, device=device, generator=gen) * 0.1
    slot0_conv, slot0_rec = init_conv[0].clone(), init_rec[0].clone()
    del probe_pool

    def _run_arm(*, fused: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pool = Mistral5StatePool.for_model(cfg, slots=slots, pages=2, device=device, speculative_tokens=3)
        meta = GDPMetadata.allocate(max_seqs, device)
        scratch = GDPScratch.allocate(tokens, cfg.dim, cfg.gdp, device, include_convolved_qkv=not fused)
        assert (scratch.convolved_qkv is None) is fused
        arena, tag = ScratchArena(device, overlap=False), ("fused" if fused else "unfused")
        session = RecordedPreparationSession(
            device=device, checkpoint=f"test-mistral5-gdp-parity-{tag}",
            workload_schema="test-mistral5-gdp-parity-v1", numerical_policy="default",
            compile_workers=None, autotune_effort="off",
        )
        try:
            session.__enter__()
            session.register_scratch(arena)
            with monkeypatch.context() as mp:
                if not fused:
                    mp.setattr(mistral5_gdp, "gdp_prefill_supports_fused_short_conv", lambda _cfg: False)
                op = PreparedGDP(
                    weights, cfg.gdp, source, scratch, pool.gdp(0), meta,
                    mode="prefill", session=session, name=f"cuda.parity.{tag}", workspace=arena,
                )
            assert op._fuse_short_conv is fused
            session.tune()
            state = pool.gdp(0)
            state.conv_state.copy_(init_conv)
            state.recurrent_state.copy_(init_rec)
            meta.clear()
            meta.query_start_loc.copy_(torch.tensor([0, 1, 3, live_tokens, live_tokens], dtype=torch.int32, device=device))
            meta.state_slot_ids.copy_(torch.tensor([1, 2, 3, -1], dtype=torch.int64, device=device))
            meta.state_is_fresh.copy_(torch.tensor([True, False, False, False], dtype=torch.bool, device=device))
            meta.initial_state_indices.copy_(torch.tensor([0, 2, 3, 0], dtype=torch.int64, device=device))
            meta.final_state_indices.copy_(torch.tensor([1, 2, 3, 0], dtype=torch.int64, device=device))
            meta.num_seqs.fill_(len(q_lens))
            meta.num_tokens.fill_(live_tokens)
            scratch.recurrence.fill_(float("nan"))
            scratch.output.fill_(float("nan"))
            out = op(source)
            torch.cuda.synchronize(device)
            return (
                out[:live_tokens].clone(), state.conv_state[1:4].clone(),
                state.recurrent_state[1:4].clone(), state.conv_state[0].clone(), state.recurrent_state[0].clone(),
            )
        finally:
            session.close()

    try:
        out_ref, conv_ref, rec_ref, _, _ = _run_arm(fused=False)
        out_fused, conv_fused, rec_fused, s0_conv, s0_rec = _run_arm(fused=True)
        assert torch.isfinite(out_ref).all() and torch.isfinite(out_fused).all()
        torch.testing.assert_close(out_fused, out_ref, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(conv_fused, conv_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(rec_fused, rec_ref, atol=1e-3, rtol=1e-3)
        assert torch.equal(s0_conv, slot0_conv) and torch.equal(s0_rec, slot0_rec)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
