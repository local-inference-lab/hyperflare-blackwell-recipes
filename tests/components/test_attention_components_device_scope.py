# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU two-polarity device-scoping and tracing-safety tests for attention components."""

from __future__ import annotations

from contextlib import contextmanager
import math
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

from hyperflare_recipes.components import (
    image_sliding_attention as isa_mod,
    msa_attention as msa_mod,
    selected_attention as sel_mod,
    sm103_sparse_attention as sm103_mod,
    window_attention as win_mod,
)


class _FakeCudaTensor:
    """Minimal concrete CUDA-like tensor descriptor for CPU multi-ordinal tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        *,
        device: str = "cuda:1",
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

    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    def stride(self, dim: int | None = None):
        return self._stride if dim is None else self._stride[dim]

    def is_contiguous(self) -> bool:
        return self._contiguous

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeCudaTensor(shape, self.dtype, device=str(self.device), contiguous=self._contiguous)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], torch.dtype):
            return _FakeCudaTensor(self.shape, shape[0], device=str(self.device), contiguous=self._contiguous)
        return _FakeCudaTensor(shape, self.dtype, device=str(self.device), contiguous=self._contiguous)

    def __getitem__(self, _item):
        return self


class _MultiOrdinalEnv:
    """Simulated two-GPU environment tracking active CUDA device."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, ambient: int = 0):
        self.active = ambient
        self.enters: list[int] = []

        @contextmanager
        def _fake_device(dev):
            idx = self._resolve(dev)
            prev = self.active
            self.active = idx
            self.enters.append(idx)
            try:
                yield
            finally:
                self.active = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: SimpleNamespace(L2_cache_size=64 * 1024 * 1024),
        )

    def _resolve(self, dev) -> int:
        if dev is None:
            return self.active
        if isinstance(dev, int) and not isinstance(dev, bool):
            return dev
        parsed = torch.device(dev)
        if parsed.type != "cuda":
            raise AssertionError(f"unexpected non-CUDA device: {parsed!r}")
        return self.active if parsed.index is None else int(parsed.index)


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_sm103_sparse_attention_scopes_warmup_and_launch_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalEnv(monkeypatch, ambient=ambient)
    warmup_devices: list[int] = []
    launch_devices: list[int] = []

    monkeypatch.setattr(
        sm103_mod,
        "warmup_triton",
        lambda *args, **kwargs: warmup_devices.append(env.active) or "compiled_prog",
    )
    monkeypatch.setattr(
        sm103_mod,
        "launch_triton",
        lambda *args, **kwargs: launch_devices.append(env.active),
    )

    dev = f"cuda:{target}"
    q = _FakeCudaTensor((2, 8, 64), torch.bfloat16, device=dev)
    k = _FakeCudaTensor((4, 16, 4, 64), torch.bfloat16, device=dev)
    v = _FakeCudaTensor((4, 16, 4, 64), torch.bfloat16, device=dev)
    sel = _FakeCudaTensor((2, 32), torch.int32, device=dev)
    bt = _FakeCudaTensor((2, 4), torch.int32, device=dev)
    req = _FakeCudaTensor((2,), torch.int32, device=dev)
    pos = _FakeCudaTensor((2,), torch.int32, device=dev)
    out = _FakeCudaTensor((2, 8, 64), torch.bfloat16, device=dev)
    splits = sm103_mod.splits_for(2)
    partial = _FakeCudaTensor((splits * 2, 8, 64), torch.float32, device=dev)
    partial_lse = _FakeCudaTensor((splits * 2, 8), torch.float32, device=dev)

    op = sm103_mod.PreparedSparseAttention(
        q, k, v, sel, bt, req, pos, out, partial=partial, partial_lse=partial_lse,
    )
    assert warmup_devices == [target, target]
    assert env.active == ambient

    # Bound execution scopes both split and merge launches to target.
    res = op(k, v)
    assert res is out
    assert launch_devices == [target, target]
    assert env.active == ambient

    # Functional execution scopes both split and merge launches to query.device.
    op.functional(session=None)
    monkeypatch.setattr(
        torch,
        "empty_strided",
        lambda shape, stride, *, dtype, device: SimpleNamespace(
            zero_=lambda: _FakeCudaTensor(shape, dtype, device=str(device))
        ),
    )
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, *, dtype, device: _FakeCudaTensor(shape, dtype, device=str(device)),
    )
    launch_devices.clear()
    op(k, v, query=q, selected=sel, block_table=bt, requests=req, positions=pos)
    assert launch_devices == [target, target]
    assert env.active == ambient

    # Single-split path (rows > SPLIT_ROWS) scopes warmup and both bound/functional launches.
    rows_single = sm103_mod.SPLIT_ROWS + 1
    q_s = _FakeCudaTensor((rows_single, 8, 64), torch.bfloat16, device=dev)
    sel_s = _FakeCudaTensor((rows_single, 32), torch.int32, device=dev)
    bt_s = _FakeCudaTensor((rows_single, 4), torch.int32, device=dev)
    req_s = _FakeCudaTensor((rows_single,), torch.int32, device=dev)
    pos_s = _FakeCudaTensor((rows_single,), torch.int32, device=dev)
    out_s = _FakeCudaTensor((rows_single, 8, 64), torch.bfloat16, device=dev)
    warmup_devices.clear()
    launch_devices.clear()
    op_s = sm103_mod.PreparedSparseAttention(q_s, k, v, sel_s, bt_s, req_s, pos_s, out_s)
    assert op_s.splits == 1
    assert warmup_devices == [target]
    assert env.active == ambient
    op_s(k, v)
    assert launch_devices == [target]
    assert env.active == ambient
    op_s.functional(session=None)
    launch_devices.clear()
    op_s(k, v, query=q_s, selected=sel_s, block_table=bt_s, requests=req_s, positions=pos_s)
    assert launch_devices == [target]
    assert env.active == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_image_sliding_msa_selected_window_scope_run_and_materialize_load_programs(monkeypatch, ambient, target):
    env = _MultiOrdinalEnv(monkeypatch, ambient=ambient)
    dev = f"cuda:{target}"

    def _fake_persistent_empty(shape, dtype, device):
        tensor = _FakeCudaTensor(shape, dtype, device=str(device))
        tensor.fill_ = lambda _v: tensor
        return tensor

    # 1. image_sliding_attention: State.run and materialize load_programs
    isa_launch_devs: list[int] = []
    isa_load_devs: list[int] = []
    monkeypatch.setattr(isa_mod, "_kernel_args", lambda tensors, q, t: ((1, 1, 1), tensors, {}))
    isa_state = isa_mod.State(
        query=SimpleNamespace(),
        tactic=(1, 4),
        programs={"attend": {(1, 1, 1): lambda *a: isa_launch_devs.append(env.active)}},
    )
    t_q = _FakeCudaTensor((4, 8, 128), torch.bfloat16, device=dev)
    isa_state.run((t_q,))
    assert isa_launch_devs == [target]
    assert env.active == ambient

    captured_isa_mat = {}
    monkeypatch.setattr(isa_mod, "compile_attention", lambda p, t, o: {"attend": "p"})
    monkeypatch.setattr(isa_mod, "load_programs", lambda progs: isa_load_devs.append(env.active))
    monkeypatch.setattr(isa_mod, "attach_programs", lambda st, *p: st)
    monkeypatch.setattr(
        isa_mod,
        "native_plan",
        lambda **kw: captured_isa_mat.update(kw) or SimpleNamespace(request=lambda **r: r),
    )
    monkeypatch.setattr(isa_mod, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(isa_mod, "persistent_empty", _fake_persistent_empty)

    k_c = _FakeCudaTensor((4, 128, 2, 128), torch.bfloat16, device=dev)
    pt = _FakeCudaTensor((2, 4), torch.int32, device=dev)
    pos64 = _FakeCudaTensor((4,), torch.int64, device=dev)
    i32_4 = _FakeCudaTensor((4,), torch.int32, device=dev)
    isa_mod.PreparedImageSlidingAttention(
        q=t_q,
        k_cache=k_c,
        v_cache=k_c,
        page_table=pt,
        positions=pos64,
        image_span_end=i32_4,
        row_request=i32_4,
        output=t_q,
        window=256,
        session=None,
        workspace=None,
        name="isa",
    )
    captured_isa_mat["materialize"]((1, 4))
    assert isa_load_devs == [target]
    assert env.active == ambient

    # 2. msa_attention: PackedState.run and materialize load_programs
    msa_launch_devs: list[int] = []
    msa_load_devs: list[int] = []
    monkeypatch.setattr(msa_mod, "_constants", lambda tensors, q: ())
    msa_proj = _FakeCudaTensor((4, 256), torch.bfloat16, device=dev)
    msa_state = msa_mod.PackedState(
        query=SimpleNamespace(),
        program={(4, 2, 1): lambda *a: msa_launch_devs.append(env.active)},
    )
    msa_state.run((msa_proj,))
    assert msa_launch_devs == [target]
    assert env.active == ambient

    captured_msa_mat = {}
    monkeypatch.setattr(msa_mod, "compile_packed", lambda p, w, o: "prog")
    monkeypatch.setattr(msa_mod, "load_programs", lambda progs: msa_load_devs.append(env.active))
    monkeypatch.setattr(msa_mod, "attach_programs", lambda st, *p: st)
    monkeypatch.setattr(
        msa_mod,
        "native_plan",
        lambda **kw: captured_msa_mat.update(kw) or SimpleNamespace(request=lambda **r: r),
    )
    monkeypatch.setattr(msa_mod, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(msa_mod, "persistent_empty", _fake_persistent_empty)
    monkeypatch.setattr(torch, "stack", lambda _tensors, *, out=None: out)

    rows, hq, hkv, hi, dim = 4, 8, 2, 4, 128
    norms = tuple(_FakeCudaTensor((dim,), torch.bfloat16, device=dev) for _ in range(4))
    inv = _FakeCudaTensor((dim // 4,), torch.float32, device=dev)
    msa_meta = SimpleNamespace(
        requests=i32_4,
        positions=pos64,
        page_table=_FakeCudaTensor((1, 4), torch.int32, device=dev),
    )
    msa_mod.PreparedPackedAttention(
        _FakeCudaTensor((rows, (hq + 2 * hkv + hi + 1) * dim), torch.bfloat16, device=dev),
        *norms,
        inv,
        msa_meta,
        _FakeCudaTensor((rows, hq, dim), torch.bfloat16, device=dev),
        _FakeCudaTensor((rows, hi, dim), torch.float8_e4m3fn, device=dev),
        _FakeCudaTensor((4, 128, hkv, dim), torch.bfloat16, device=dev),
        _FakeCudaTensor((4, 128, hkv, dim), torch.bfloat16, device=dev),
        _FakeCudaTensor((4, 128, dim), torch.float8_e4m3fn, device=dev),
        epsilon=1e-6,
        session=None,
        name="msa",
    )
    captured_msa_mat["materialize"](4)
    assert msa_load_devs == [target]
    assert env.active == ambient

    # 3. selected_attention: _run and materialize load_programs
    sel_launch_devs: list[int] = []
    sel_load_devs: list[int] = []
    monkeypatch.setattr(sel_mod, "launch_sparse_paged_gqa", lambda **kw: sel_launch_devs.append(env.active))
    sel_state = sel_mod.State(query=SimpleNamespace(), tactic=(1, 4, False), programs={"p": 1})
    sel_q = _FakeCudaTensor((4, 16, 256), torch.bfloat16, device=dev)
    sel_kv = _FakeCudaTensor((8, 128, 2, 256), torch.bfloat16, device=dev)
    sel_pages = _FakeCudaTensor((1, 8), torch.int32, device=dev)
    sel_ids = _FakeCudaTensor((4, 2, 512), torch.int32, device=dev)
    sel_mod._run(sel_q, sel_kv, sel_kv, sel_pages, i32_4, pos64, sel_ids, sel_q, None, i32_4, i32_4, sel_state)
    assert sel_launch_devs == [target]
    assert env.active == ambient

    captured_sel_mat = {}
    monkeypatch.setattr(sel_mod, "compile_attention", lambda *a: {"p": 1})
    monkeypatch.setattr(sel_mod, "load_programs", lambda progs: sel_load_devs.append(env.active))
    monkeypatch.setattr(sel_mod, "attach_programs", lambda st, *p: st)
    monkeypatch.setattr(
        sel_mod,
        "native_plan",
        lambda **kw: captured_sel_mat.update(kw) or SimpleNamespace(request=lambda **r: r),
    )
    monkeypatch.setattr(sel_mod, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(sel_mod, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(sel_mod.paged, "validate_output_gate", lambda *a: None)
    monkeypatch.setattr(sel_mod, "persistent_empty", _fake_persistent_empty)

    sel_mod.PreparedSelectedAttention(
        query=sel_q,
        key=sel_kv,
        value=sel_kv,
        pages=sel_pages,
        requests=i32_4,
        positions=pos64,
        selected=sel_ids,
        output=sel_q,
        session=SimpleNamespace(),
        workspace=None,
        name="sel",
    )
    captured_sel_mat["materialize"]((1, 4, False))
    assert sel_load_devs == [target]
    assert env.active == ambient

    # 4. window_attention: _run, commit_circular_kv, and materialize load_programs
    win_launch_devs: list[int] = []
    win_commit_devs: list[int] = []
    win_load_devs: list[int] = []
    monkeypatch.setattr(win_mod.paged, "run_window_attention", lambda *a, **kw: win_launch_devs.append(env.active))
    win_q = _FakeCudaTensor((4, 8, 256), torch.bfloat16, device=dev)
    win_k = _FakeCudaTensor((4, 2, 256), torch.bfloat16, device=dev)
    win_hist = _FakeCudaTensor((4, 128, 2, 256), torch.bfloat16, device=dev)
    win_state = win_mod.State(query=SimpleNamespace(), tactic=(1, 4), programs={"p": 1})
    win_mod._run(
        win_q, win_k, win_k, win_hist, win_hist, i32_4, pos64, i32_4, i32_4, i32_4, win_q, None, i32_4, i32_4, win_state
    )
    assert win_launch_devs == [target]
    assert env.active == ambient

    monkeypatch.setattr(
        torch.library,
        "wrap_triton",
        lambda _fn: type(
            "_FakeWrapped",
            (),
            {"__getitem__": lambda _self, _grid: (lambda *a, **kw: win_commit_devs.append(env.active))},
        )(),
    )
    commit_meta = SimpleNamespace(
        starts=_FakeCudaTensor((1,), torch.int64, device=dev),
        query_start_loc=_FakeCudaTensor((2,), torch.int32, device=dev),
        state_rows=_FakeCudaTensor((1,), torch.int32, device=dev),
        lengths=_FakeCudaTensor((1,), torch.int32, device=dev),
    )
    win_mod.commit_circular_kv(win_k, win_k, win_hist, win_hist, commit_meta)
    assert win_commit_devs == [target]
    assert env.active == ambient

    captured_win_mat = {}
    monkeypatch.setattr(win_mod, "compile_attention", lambda *a: {"p": 1})
    monkeypatch.setattr(win_mod, "load_programs", lambda progs: win_load_devs.append(env.active))
    monkeypatch.setattr(win_mod, "attach_programs", lambda st, *p: st)
    monkeypatch.setattr(
        win_mod,
        "native_plan",
        lambda **kw: captured_win_mat.update(kw) or SimpleNamespace(request=lambda **r: r),
    )
    monkeypatch.setattr(win_mod, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(win_mod, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(win_mod.paged, "validate_output_gate", lambda *a: None)
    monkeypatch.setattr(win_mod, "persistent_empty", _fake_persistent_empty)

    win_meta = SimpleNamespace(
        requests=i32_4,
        positions=pos64,
        starts=_FakeCudaTensor((1,), torch.int64, device=dev),
        query_start_loc=_FakeCudaTensor((2,), torch.int32, device=dev),
        state_rows=_FakeCudaTensor((1, 1), torch.int32, device=dev),
    )
    win_mod.PreparedWindowAttention(
        query=win_q,
        key=win_k,
        value=win_k,
        history_key=win_hist,
        history_value=win_hist,
        metadata=win_meta,
        output=win_q,
        session=SimpleNamespace(),
        workspace=None,
        name="win",
    )
    captured_win_mat["materialize"]((1, 4))
    assert win_load_devs == [target]
    assert env.active == ambient


def test_attention_components_fake_functional_and_make_fx_never_enter_cuda_device(monkeypatch):
    """FakeTensorMode, FunctionalTensor(FakeTensor), and make_fx never call torch.cuda.device."""

    def _forbid(*_args, **_kwargs):
        raise AssertionError("torch.cuda.device must not be called on fake/proxy tensors")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", _forbid)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(L2_cache_size=64 * 1024 * 1024),
    )

    calls: list[str] = []
    monkeypatch.setattr(sm103_mod, "warmup_triton", lambda *a, **kw: calls.append("sm103_warm") or "p")
    monkeypatch.setattr(sm103_mod, "launch_triton", lambda *a, **kw: calls.append("sm103_launch"))
    monkeypatch.setattr(isa_mod, "_kernel_args", lambda tensors, q, t: ((1, 1, 1), tensors, {}))
    monkeypatch.setattr(msa_mod, "_constants", lambda tensors, q: ())
    monkeypatch.setattr(sel_mod, "launch_sparse_paged_gqa", lambda **kw: calls.append("sel"))
    monkeypatch.setattr(win_mod.paged, "run_window_attention", lambda *a, **kw: calls.append("win"))
    monkeypatch.setattr(
        torch.library,
        "wrap_triton",
        lambda _fn: type(
            "_FakeWrapped",
            (),
            {"__getitem__": lambda _self, _grid: (lambda *a, **kw: calls.append("win_commit"))},
        )(),
    )

    isa_state = isa_mod.State(SimpleNamespace(), (1, 4), {"attend": {(1, 1, 1): lambda *a: calls.append("isa")}})
    msa_state = msa_mod.PackedState(SimpleNamespace(), {(2, 2, 1): lambda *a: calls.append("msa")})
    sel_state = sel_mod.State(SimpleNamespace(), (1, 4, False), {"p": 1})
    win_state = win_mod.State(SimpleNamespace(), (1, 4), {"p": 1})

    with FakeTensorMode():
        q = torch.empty((2, 8, 64), dtype=torch.bfloat16, device="cuda:1")
        k = torch.empty((4, 16, 4, 64), dtype=torch.bfloat16, device="cuda:1")
        sel = torch.empty((2, 32), dtype=torch.int32, device="cuda:1")
        bt = torch.empty((2, 4), dtype=torch.int32, device="cuda:1")
        req = torch.empty((2,), dtype=torch.int32, device="cuda:1")
        proj = torch.empty((2, 256), dtype=torch.bfloat16, device="cuda:1")
        wk = torch.empty((4, 2, 64), dtype=torch.bfloat16, device="cuda:1")
        whist = torch.empty((4, 16, 2, 64), dtype=torch.bfloat16, device="cuda:1")
        wmeta = SimpleNamespace(
            starts=torch.empty((1,), dtype=torch.int64, device="cuda:1"),
            query_start_loc=torch.empty((2,), dtype=torch.int32, device="cuda:1"),
            state_rows=torch.empty((1,), dtype=torch.int32, device="cuda:1"),
            lengths=torch.empty((1,), dtype=torch.int32, device="cuda:1"),
        )

        splits = sm103_mod.splits_for(2)
        partial = torch.empty((splits * 2, 8, 64), dtype=torch.float32, device="cuda:1")
        partial_lse = torch.empty((splits * 2, 8), dtype=torch.float32, device="cuda:1")
        op = sm103_mod.PreparedSparseAttention(
            q, k, k, sel, bt, req, req, q, partial=partial, partial_lse=partial_lse,
        )
        with FunctionalTensorMode():
            fq = FunctionalTensor.to_functional(q)
            fproj = FunctionalTensor.to_functional(proj)
            fwk = FunctionalTensor.to_functional(wk)
            fwhist = FunctionalTensor.to_functional(whist)
            for tq, tp, twk, twhist in ((q, proj, wk, whist), (fq, fproj, fwk, fwhist)):
                op(k, k)
                isa_state.run((tq,))
                msa_state.run((tp,))
                sel_mod._run(tq, k, k, bt, req, req, sel, tq, None, req, req, sel_state)
                win_mod._run(tq, tq, tq, k, k, req, req, req, req, req, tq, None, req, req, win_state)
                win_mod.commit_circular_kv(twk, twk, twhist, twhist, wmeta)

    from torch.fx.experimental.proxy_tensor import make_fx

    def _traced(tq, tp, twk, twhist, w_starts, w_qsl, w_sr, w_len):
        isa_state.run((tq,))
        msa_state.run((tp,))
        sel_mod._run(tq, tq, tq, tq, tq, tq, tq, tq, None, tq, tq, sel_state)
        win_mod._run(tq, tq, tq, tq, tq, tq, tq, tq, tq, tq, tq, None, tq, tq, win_state)
        win_mod.commit_circular_kv(
            twk,
            twk,
            twhist,
            twhist,
            SimpleNamespace(starts=w_starts, query_start_loc=w_qsl, state_rows=w_sr, lengths=w_len),
        )
        return tq

    with FakeTensorMode():
        make_fx(_traced)(
            torch.empty((2, 8, 64), dtype=torch.bfloat16, device="cuda:1"),
            torch.empty((2, 256), dtype=torch.bfloat16, device="cuda:1"),
            torch.empty((4, 2, 64), dtype=torch.bfloat16, device="cuda:1"),
            torch.empty((4, 16, 2, 64), dtype=torch.bfloat16, device="cuda:1"),
            torch.empty((1,), dtype=torch.int64, device="cuda:1"),
            torch.empty((2,), dtype=torch.int32, device="cuda:1"),
            torch.empty((1,), dtype=torch.int32, device="cuda:1"),
            torch.empty((1,), dtype=torch.int32, device="cuda:1"),
        )

    assert calls.count("sm103_warm") == 2
    assert calls.count("sm103_launch") == 4
    assert calls.count("isa") == 3
    assert calls.count("msa") == 3
    assert calls.count("sel") == 3
    assert calls.count("win") == 3
    assert calls.count("win_commit") == 3
