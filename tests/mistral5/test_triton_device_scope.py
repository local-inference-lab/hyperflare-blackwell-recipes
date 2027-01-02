# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU two-polarity, tracing-safety, and 1-GPU-host tests for Mistral 5 Triton helpers."""

from __future__ import annotations

from contextlib import contextmanager
import math
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

from hyperflare_recipes.recipes.mistral5 import localspark as m5_localspark
from hyperflare_recipes.recipes.mistral5 import speculative_state as m5_spec
from hyperflare_recipes.recipes.mistral5 import wide_residual as m5_wide


class _FakeCudaTensor:
    """Minimal concrete CUDA-like tensor descriptor for CPU multi-ordinal Triton tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        *,
        device: str | torch.device = "cuda:1",
        contiguous: bool = True,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.is_meta = False
        self._contiguous = contiguous
        strides = []
        acc = 1
        for dim in reversed(self.shape):
            strides.append(acc)
            acc *= max(dim, 1)
        self._stride = tuple(reversed(strides))

    def numel(self) -> int:
        return math.prod(self.shape)

    def stride(self, dim: int | None = None):
        return self._stride if dim is None else self._stride[dim]

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self) -> _FakeCudaTensor:
        return self

    def data_ptr(self) -> int:
        return 0x10000

    def copy_(self, _other) -> _FakeCudaTensor:
        return self

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        if len(shape) == 1 and isinstance(shape[0], torch.dtype):
            return _FakeCudaTensor(self.shape, shape[0], device=self.device, contiguous=self._contiguous)
        resolved = list(shape)
        if -1 in resolved:
            neg = resolved.index(-1)
            known = math.prod(d for i, d in enumerate(resolved) if i != neg)
            resolved[neg] = self.numel() // max(known, 1)
        return _FakeCudaTensor(tuple(resolved), self.dtype, device=self.device, contiguous=self._contiguous)

    def __getitem__(self, item):
        if isinstance(item, int):
            return _FakeCudaTensor(self.shape[1:], self.dtype, device=self.device, contiguous=self._contiguous)
        return self


class _MultiOrdinalCudaEnv:
    """Simulated multi-GPU CUDA environment tracking active device across Triton prepare/launch."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        ambient: int = 0,
        device_count: int = 2,
        fail_out_of_range: bool = False,
    ):
        self.active = ambient
        self.device_count = device_count
        self.enters: list[int] = []

        @contextmanager
        def _fake_device(dev):
            idx = self._resolve(dev)
            if fail_out_of_range and not (0 <= idx < self.device_count):
                raise RuntimeError(f"CUDA error: invalid device ordinal {idx}")
            prev = self.active
            self.active = idx
            self.enters.append(idx)
            try:
                yield
            finally:
                self.active = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: self.device_count)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)

    def _resolve(self, dev) -> int:
        if dev is None:
            return self.active
        if isinstance(dev, int) and not isinstance(dev, bool):
            return dev
        parsed = torch.device(dev)
        if parsed.type != "cuda":
            raise AssertionError(f"unexpected non-CUDA device: {parsed!r}")
        return self.active if parsed.index is None else int(parsed.index)


def _patch_fake_torch_allocs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *, dtype=torch.float32, device="cpu": _FakeCudaTensor(shape, dtype, device=device),
    )
    monkeypatch.setattr(
        torch,
        "empty_like",
        lambda t, **kw: _FakeCudaTensor(t.shape, kw.get("dtype", t.dtype), device=kw.get("device", t.device)),
    )
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, *, dtype=torch.float32, device="cpu": _FakeCudaTensor(shape, dtype, device=device),
    )
    monkeypatch.setattr(
        torch,
        "full",
        lambda shape, _val, *, dtype=torch.float32, device="cpu": _FakeCudaTensor(shape, dtype, device=device),
    )
    monkeypatch.setattr(
        torch,
        "tensor",
        lambda data, *, dtype=torch.int64, device="cpu": _FakeCudaTensor((len(data),), dtype, device=device),
    )


def _make_localspark_tap(monkeypatch: pytest.MonkeyPatch, dev: str) -> m5_localspark.PreparedMistral5GlobalKVTap:
    _patch_fake_torch_allocs(monkeypatch)
    monkeypatch.setattr(m5_localspark, "_validate_donor_kv", lambda *_a, **_kw: None)
    monkeypatch.setattr(m5_localspark, "_resolve_gkv_active_sms", lambda *_a, **_kw: 48)
    monkeypatch.setattr(
        m5_localspark,
        "UnquantizedProjection",
        lambda *_a, **_kw: (lambda _x: None),
    )
    dim = 128
    q_dim = m5_localspark.LOCALSPARK_NUM_HEADS * m5_localspark.LOCALSPARK_HEAD_DIM
    rank = m5_localspark.LOCALSPARK_RANK
    weights = SimpleNamespace(
        in_norm=_FakeCudaTensor((dim,), torch.float32, device=dev),
        q_down=_FakeCudaTensor((rank, dim), torch.bfloat16, device=dev),
        q_norm=_FakeCudaTensor((rank,), torch.float32, device=dev),
        q_up=_FakeCudaTensor((q_dim, rank), torch.bfloat16, device=dev),
        attn_sink=_FakeCudaTensor((m5_localspark.LOCALSPARK_NUM_HEADS,), torch.float32, device=dev),
        o_down=_FakeCudaTensor((rank, q_dim), torch.bfloat16, device=dev),
        o_up=_FakeCudaTensor((dim, rank), torch.bfloat16, device=dev),
    )
    donor_kv = SimpleNamespace(
        key_cache=_FakeCudaTensor((4, 64, 256), torch.float8_e4m3fn, device=dev),
        value_cache=_FakeCudaTensor((4, 64, 256), torch.float8_e4m3fn, device=dev),
        key_scales=_FakeCudaTensor((4, 64, 2), torch.float32, device=dev),
        value_scales=_FakeCudaTensor((4, 64, 2), torch.float32, device=dev),
    )
    return m5_localspark.PreparedMistral5GlobalKVTap(
        weights=weights,
        donor_kv=donor_kv,
        rows=2,
        max_pages=4,
        norm_eps=1e-5,
        session=SimpleNamespace(),
        name="gkv.test",
    )


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_localspark_scopes_prepare_and_launch_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=ambient)
    prep_devs: list[int] = []
    launch_devs: list[int] = []
    monkeypatch.setattr(
        m5_localspark,
        "prepare_triton",
        lambda *_a, **_kw: prep_devs.append(env.active) or SimpleNamespace(compiled="prog"),
    )
    monkeypatch.setattr(
        m5_localspark,
        "launch_triton",
        lambda *_a, **_kw: launch_devs.append(env.active),
    )

    dev = f"cuda:{target}"
    tap = _make_localspark_tap(monkeypatch, dev)
    assert prep_devs == [target] * 6
    assert env.active == ambient

    sel = _FakeCudaTensor((2, m5_localspark.DONOR_TOPK), torch.int32, device=dev)
    pt = _FakeCudaTensor((2, 4), torch.int32, device=dev)
    lens = _FakeCudaTensor((2,), torch.int32, device=dev)
    tap.prepare_round_slots(sel, pt, lens)
    assert launch_devs == [target]
    assert env.active == ambient

    launch_devs.clear()
    res = _FakeCudaTensor((2, 128), torch.bfloat16, device=dev)
    pos = _FakeCudaTensor((2,), torch.int64, device=dev)
    w = _FakeCudaTensor((128,), torch.bfloat16, device=dev)
    tap.run_and_dual_norm(res, pos, w, w, res, res)
    assert launch_devs == [target] * 5
    assert env.active == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_speculative_state_scopes_prepare_and_launch_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=ambient)
    _patch_fake_torch_allocs(monkeypatch)
    prep_devs: list[int] = []
    launch_devs: list[int] = []
    monkeypatch.setattr(
        m5_spec,
        "prepare_triton",
        lambda *_a, **_kw: prep_devs.append(env.active) or SimpleNamespace(compiled="prog"),
    )
    monkeypatch.setattr(
        m5_spec,
        "launch_triton",
        lambda *_a, **_kw: launch_devs.append(env.active),
    )

    dev = torch.device("cuda", target)
    state = m5_spec.ConvSpeculativeState(
        num_layers=2,
        max_seqs=2,
        conv_dim=128,
        device=dev,
        max_width=4,
        allocate_verify_inputs=True,
    )
    # Use [slots, conv_dim, 6] so state_cols >= state_len + (max_width - 1) exercises _tail_prog too.
    conv_layers = tuple(_FakeCudaTensor((4, 128, 6), torch.bfloat16, device=dev) for _ in range(2))
    state.bind_conv_states(conv_layers)
    assert prep_devs == [target] * 4
    assert env.active == ambient

    slots = _FakeCudaTensor((2,), torch.int32, device=dev)
    nseqs = _FakeCudaTensor((1,), torch.int32, device=dev)
    acc = _FakeCudaTensor((2,), torch.int32, device=dev)
    raw = _FakeCudaTensor((8, 128), torch.bfloat16, device=dev)
    qsl = _FakeCudaTensor((3,), torch.int32, device=dev)
    conv_w = _FakeCudaTensor((128, 4), torch.bfloat16, device=dev)
    out = _FakeCudaTensor((8, 128), torch.bfloat16, device=dev)

    prep_devs.clear()
    state.snapshot_history(slots, nseqs)
    state.record_verify_inputs(0, raw, qsl, nseqs)
    state.verify_layer_conv(0, raw, conv_w, qsl, slots, nseqs, out)
    state.commit_history(slots, acc, nseqs)
    state.rollback_speculative_tail(slots, acc, nseqs)

    assert prep_devs == [target]
    assert launch_devs == [target] * 5
    assert env.active == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_wide_residual_scopes_prepare_and_launch_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=ambient)
    _patch_fake_torch_allocs(monkeypatch)
    monkeypatch.setattr(m5_wide, "supports_triton_pdl", lambda _dev: False)

    eager_devs: list[int] = []
    prep_devs: list[int] = []
    launch_devs: list[int] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            def _call(*_a, **_kw):
                eager_devs.append(env.active)

            return _call

    monkeypatch.setattr(m5_wide, "_expand_embedding_kernel", _FakeKernel())
    monkeypatch.setattr(m5_wide, "_write_stream_kernel", _FakeKernel())
    monkeypatch.setattr(m5_wide, "_wide_write_read_rms_norm_kernel", _FakeKernel())
    monkeypatch.setattr(
        m5_wide,
        "prepare_triton",
        lambda *_a, **_kw: prep_devs.append(env.active) or SimpleNamespace(compiled="prog"),
    )
    monkeypatch.setattr(
        m5_wide,
        "launch_triton",
        lambda *_a, **_kw: launch_devs.append(env.active),
    )

    dev = f"cuda:{target}"
    x = _FakeCudaTensor((2, 128), torch.bfloat16, device=dev)
    streams = _FakeCudaTensor((2, 3, 128), torch.bfloat16, device=dev)
    w_logit = _FakeCudaTensor((3,), torch.float32, device=dev)
    r_logit = _FakeCudaTensor((3,), torch.float32, device=dev)
    norm_w = _FakeCudaTensor((128,), torch.bfloat16, device=dev)

    m5_wide.expand_embedding(x, num_streams=3)
    m5_wide.write_stream(streams, x, w_logit, r_logit)
    m5_wide.read_rms_norm(streams, r_logit, norm_w)
    assert eager_devs == [target] * 3
    assert env.active == ambient

    op = m5_wide.PreparedWideWriteDualRead(
        streams,
        read_logit_1=r_logit,
        norm_weight_1=norm_w,
        write_logit=w_logit,
        retention_logit=r_logit,
        update=x,
    )
    assert prep_devs == [target]
    assert env.active == ambient

    op(streams, x)
    assert launch_devs == [target]
    assert env.active == ambient


def test_mistral5_triton_helpers_safe_on_simulated_single_gpu_host(monkeypatch):
    """Out-of-range mocked cuda:1 ordinal falls back to nullcontext on a 1-GPU CUDA host."""
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=0, device_count=1, fail_out_of_range=True)
    _patch_fake_torch_allocs(monkeypatch)
    monkeypatch.setattr(m5_wide, "supports_triton_pdl", lambda _dev: False)

    calls: list[str] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            return lambda *_a, **_kw: calls.append("eager")

    monkeypatch.setattr(m5_wide, "_expand_embedding_kernel", _FakeKernel())
    monkeypatch.setattr(m5_wide, "_write_stream_kernel", _FakeKernel())
    monkeypatch.setattr(m5_wide, "_wide_write_read_rms_norm_kernel", _FakeKernel())
    for mod in (m5_localspark, m5_spec, m5_wide):
        monkeypatch.setattr(mod, "prepare_triton", lambda *_a, **_kw: calls.append("prep") or SimpleNamespace(compiled="p"))
        monkeypatch.setattr(mod, "launch_triton", lambda *_a, **_kw: calls.append("launch"))

    dev1 = "cuda:1"
    tap = _make_localspark_tap(monkeypatch, dev1)
    tap.prepare_round_slots(
        _FakeCudaTensor((2, m5_localspark.DONOR_TOPK), torch.int32, device=dev1),
        _FakeCudaTensor((2, 4), torch.int32, device=dev1),
        _FakeCudaTensor((2,), torch.int32, device=dev1),
    )

    state = m5_spec.ConvSpeculativeState(
        num_layers=2, max_seqs=2, conv_dim=128, device=torch.device(dev1), max_width=4, allocate_verify_inputs=True
    )
    state.bind_conv_states(tuple(_FakeCudaTensor((4, 128, 6), torch.bfloat16, device=dev1) for _ in range(2)))
    state.snapshot_history(_FakeCudaTensor((2,), torch.int32, device=dev1), _FakeCudaTensor((1,), torch.int32, device=dev1))

    x = _FakeCudaTensor((2, 128), torch.bfloat16, device=dev1)
    streams = _FakeCudaTensor((2, 3, 128), torch.bfloat16, device=dev1)
    logit = _FakeCudaTensor((3,), torch.float32, device=dev1)
    norm_w = _FakeCudaTensor((128,), torch.bfloat16, device=dev1)
    m5_wide.expand_embedding(x, num_streams=3)
    op = m5_wide.PreparedWideWriteDualRead(streams, read_logit_1=logit, norm_weight_1=norm_w)
    op(streams)

    assert env.enters == []
    assert env.active == 0
    assert calls.count("prep") == 11
    assert calls.count("launch") == 3
    assert calls.count("eager") == 1


def test_mistral5_triton_helpers_fake_functional_and_make_fx_never_enter_cuda_device(monkeypatch):
    """FakeTensorMode, FunctionalTensor(FakeTensor), and make_fx never enter torch.cuda.device."""

    def _forbid(*_args, **_kwargs):
        raise AssertionError("torch.cuda.device must not be called on fake/proxy tensors")

    monkeypatch.setattr(torch.cuda, "device", _forbid)
    monkeypatch.setattr(m5_wide, "supports_triton_pdl", lambda _dev: False)
    monkeypatch.setattr(m5_localspark, "_validate_donor_kv", lambda *_a, **_kw: None)
    monkeypatch.setattr(m5_localspark, "_resolve_gkv_active_sms", lambda *_a, **_kw: 48)
    monkeypatch.setattr(m5_localspark, "UnquantizedProjection", lambda *_a, **_kw: (lambda _x: None))

    calls: list[str] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            return lambda *_a, **_kw: calls.append("wide_eager")

    monkeypatch.setattr(m5_wide, "_expand_embedding_kernel", _FakeKernel())
    monkeypatch.setattr(m5_wide, "_write_stream_kernel", _FakeKernel())
    monkeypatch.setattr(m5_wide, "_wide_write_read_rms_norm_kernel", _FakeKernel())
    for name, mod in (("gkv", m5_localspark), ("spec", m5_spec), ("wide", m5_wide)):
        monkeypatch.setattr(
            mod,
            "prepare_triton",
            lambda *_a, _n=name, **_kw: calls.append(f"{_n}_prep") or SimpleNamespace(compiled="p"),
        )
        monkeypatch.setattr(
            mod,
            "launch_triton",
            lambda *_a, _n=name, **_kw: calls.append(f"{_n}_launch"),
        )

    with FakeTensorMode():
        dev = "cuda:0"
        dim = 128
        q_dim = m5_localspark.LOCALSPARK_NUM_HEADS * m5_localspark.LOCALSPARK_HEAD_DIM
        rank = m5_localspark.LOCALSPARK_RANK
        weights = SimpleNamespace(
            in_norm=torch.empty((dim,), dtype=torch.float32, device=dev),
            q_down=torch.empty((rank, dim), dtype=torch.bfloat16, device=dev),
            q_norm=torch.empty((rank,), dtype=torch.float32, device=dev),
            q_up=torch.empty((q_dim, rank), dtype=torch.bfloat16, device=dev),
            attn_sink=torch.empty((m5_localspark.LOCALSPARK_NUM_HEADS,), dtype=torch.float32, device=dev),
            o_down=torch.empty((rank, q_dim), dtype=torch.bfloat16, device=dev),
            o_up=torch.empty((dim, rank), dtype=torch.bfloat16, device=dev),
        )
        donor_kv = SimpleNamespace(
            key_cache=torch.empty((4, 64, 256), dtype=torch.float8_e4m3fn, device=dev),
            value_cache=torch.empty((4, 64, 256), dtype=torch.float8_e4m3fn, device=dev),
            key_scales=torch.empty((4, 64, 2), dtype=torch.float32, device=dev),
            value_scales=torch.empty((4, 64, 2), dtype=torch.float32, device=dev),
        )
        tap = m5_localspark.PreparedMistral5GlobalKVTap(
            weights=weights, donor_kv=donor_kv, rows=2, max_pages=4, norm_eps=1e-5, session=SimpleNamespace(), name="gkv.fake"
        )
        sel = torch.empty((2, m5_localspark.DONOR_TOPK), dtype=torch.int32, device=dev)
        pt = torch.empty((2, 4), dtype=torch.int32, device=dev)
        lens = torch.empty((2,), dtype=torch.int32, device=dev)
        res = torch.empty((2, dim), dtype=torch.bfloat16, device=dev)
        pos = torch.empty((2,), dtype=torch.int64, device=dev)
        w128 = torch.empty((dim,), dtype=torch.bfloat16, device=dev)

        state = m5_spec.ConvSpeculativeState(
            num_layers=2, max_seqs=2, conv_dim=dim, device=torch.device(dev), max_width=4, allocate_verify_inputs=True
        )
        state._bound_states = tuple(torch.empty((4, dim, 6), dtype=torch.bfloat16, device=dev) for _ in range(2))
        state._snap_prog = state._commit_prog = state._record_prog = state._tail_prog = "p"
        slots = torch.empty((2,), dtype=torch.int32, device=dev)
        nseqs = torch.empty((1,), dtype=torch.int32, device=dev)
        acc = torch.empty((2,), dtype=torch.int32, device=dev)
        raw = torch.empty((8, dim), dtype=torch.bfloat16, device=dev)
        qsl = torch.empty((3,), dtype=torch.int32, device=dev)
        conv_w = torch.empty((dim, 4), dtype=torch.bfloat16, device=dev)
        conv_out = torch.empty((8, dim), dtype=torch.bfloat16, device=dev)

        streams = torch.empty((2, 3, dim), dtype=torch.bfloat16, device=dev)
        logit = torch.empty((3,), dtype=torch.float32, device=dev)
        wide_op = m5_wide.PreparedWideWriteDualRead(streams, read_logit_1=logit, norm_weight_1=w128)

        # Enable CUDA availability after fake-tensor allocation so cuda_device_context would enter
        # torch.cuda.device (and trip _forbid) if fake/functional/proxy guards were missing.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        with FunctionalTensorMode():
            f_res = FunctionalTensor.to_functional(res)
            f_streams = FunctionalTensor.to_functional(streams)
            f_slots = FunctionalTensor.to_functional(slots)
            f_raw = FunctionalTensor.to_functional(raw)
            for t_res, t_streams, t_slots, t_raw in (
                (res, streams, slots, raw),
                (f_res, f_streams, f_slots, f_raw),
            ):
                tap.prepare_round_slots(sel, pt, lens)
                tap.run_and_dual_norm(t_res, pos, w128, w128, res, res)
                state.snapshot_history(t_slots, nseqs)
                state.record_verify_inputs(0, t_raw, qsl, nseqs)
                state.verify_layer_conv(0, t_raw, conv_w, qsl, t_slots, nseqs, conv_out)
                state.commit_history(t_slots, acc, nseqs)
                state.rollback_speculative_tail(t_slots, acc, nseqs)
                m5_wide.expand_embedding(t_res, num_streams=3)
                m5_wide.write_stream(t_streams, t_res, logit, logit)
                m5_wide.read_rms_norm(t_streams, logit, w128)
                wide_op(t_streams)

    from torch.fx.experimental.proxy_tensor import make_fx

    def _traced(t_res, t_streams, t_logit, t_norm, t_slots, t_nseqs):
        m5_wide.expand_embedding(t_res, num_streams=3)
        m5_wide.write_stream(t_streams, t_res, t_logit, t_logit)
        m5_wide.read_rms_norm(t_streams, t_logit, t_norm)
        wide_op(t_streams)
        tap.prepare_round_slots(sel, pt, lens)
        state.snapshot_history(t_slots, t_nseqs)
        return t_res

    with FakeTensorMode():
        make_fx(_traced)(
            torch.empty((2, 128), dtype=torch.bfloat16, device="cuda:0"),
            torch.empty((2, 3, 128), dtype=torch.bfloat16, device="cuda:0"),
            torch.empty((3,), dtype=torch.float32, device="cuda:0"),
            torch.empty((128,), dtype=torch.bfloat16, device="cuda:0"),
            torch.empty((2,), dtype=torch.int32, device="cuda:0"),
            torch.empty((1,), dtype=torch.int32, device="cuda:0"),
        )

    assert calls.count("gkv_prep") == 6
    assert calls.count("gkv_launch") == 13
    assert calls.count("spec_prep") == 1
    assert calls.count("spec_launch") == 11
    assert calls.count("wide_prep") == 1
    # 2 Fake/Functional wide_op calls + 4 make_fx calls (expand_embedding, write_stream, read_rms_norm, wide_op).
    assert calls.count("wide_launch") == 6
    assert calls.count("wide_eager") == 6
