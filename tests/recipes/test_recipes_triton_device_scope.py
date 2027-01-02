# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU two-polarity, tracing-safety, and 1-GPU-host tests for qwen38, ergo, and gemma4 Triton helpers."""

from __future__ import annotations

from contextlib import contextmanager
import math
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

from hyperflare_recipes.recipes.ergo import residual as ergo_res
from hyperflare_recipes.recipes.gemma4 import moe as gemma4_moe
from hyperflare_recipes.recipes.qwen38 import ple as qwen38_ple
from hyperflare_recipes.recipes.qwen38 import vision_state as qwen38_vs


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

    def float(self) -> _FakeCudaTensor:
        return _FakeCudaTensor(self.shape, torch.float32, device=self.device)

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

    def sum(self, dim=None, keepdim: bool = False):
        if dim is None:
            return _FakeCudaTensor((), self.dtype, device=self.device)
        d = dim if dim >= 0 else self.ndim + dim
        out_shape = tuple(1 if i == d else s for i, s in enumerate(self.shape)) if keepdim else tuple(
            s for i, s in enumerate(self.shape) if i != d
        )
        return _FakeCudaTensor(out_shape, self.dtype, device=self.device)

    def __truediv__(self, _other):
        return self

    def __mul__(self, _other):
        return self

    def __getitem__(self, _item):
        return self


class _MultiOrdinalCudaEnv:
    """Simulated multi-GPU CUDA environment tracking active device."""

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
        "zeros",
        lambda shape, *, dtype=torch.float32, device="cpu": _FakeCudaTensor(shape, dtype, device=device),
    )


def _fake_wrap_triton(on_launch):
    class _Wrapped:
        def __getitem__(self, _grid):
            return lambda *_a, **_kw: on_launch()

    return lambda _kernel: _Wrapped()


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_ergo_residual_scopes_prepare_and_launch_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=ambient)
    _patch_fake_torch_allocs(monkeypatch)
    monkeypatch.setattr(ergo_res, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(
        ergo_res,
        "declaration_tensor",
        lambda _d, _n, shape, dtype, dev: _FakeCudaTensor(shape, dtype, device=dev),
    )
    prep_devs: list[int] = []
    launch_devs: list[int] = []
    monkeypatch.setattr(
        ergo_res,
        "prepare_triton",
        lambda *_a, **_kw: prep_devs.append(env.active) or SimpleNamespace(compiled="prog"),
    )
    monkeypatch.setattr(
        ergo_res,
        "launch_triton",
        lambda *_a, **_kw: launch_devs.append(env.active),
    )

    dev = f"cuda:{target}"
    src = _FakeCudaTensor((4, 128), torch.float32, device=dev)
    w = _FakeCudaTensor((128,), torch.float32, device=dev)
    init_norm = ergo_res.PreparedInitialRMSNorm(src, w, eps=1e-6)
    init_norm(src)

    branch = _FakeCudaTensor((4, 128), torch.bfloat16, device=dev)
    boundary = ergo_res.PreparedResidualBoundary(
        branch,
        src,
        post_weight=w,
        branch_coef=w,
        residual_coef=w,
        next_weight=w,
        eps=1e-6,
    )
    boundary(branch, src)

    assert prep_devs == [target, target]
    assert launch_devs == [target, target]
    assert env.active == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_gemma4_moe_scopes_prepare_and_launch_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=ambient)
    prep_devs: list[int] = []
    launch_devs: list[int] = []
    monkeypatch.setattr(
        gemma4_moe,
        "prepare_triton",
        lambda kernel, args, grid, **opts: prep_devs.append(env.active)
        or SimpleNamespace(kernel=kernel, compiled="prog", args=args, grid=grid, options=opts, scratch_slots=()),
    )
    monkeypatch.setattr(
        "ignition.preparation.triton.launch_triton",
        lambda *_a, **_kw: launch_devs.append(env.active),
    )

    dev = f"cuda:{target}"
    op = object.__new__(gemma4_moe.PreparedMoE)
    op.num_experts = 8
    op.top_k = 2
    op.hidden = 128
    op.inter = 256
    op.eps = 1e-6
    op.router_scale = 1.0
    op.root_scale = 1.0
    op.b12x_experts = None
    op.single_token = False
    op.layout = SimpleNamespace()
    op.pre_norm = _FakeCudaTensor((128,), torch.bfloat16, device=dev)
    op.post_norm = _FakeCudaTensor((128,), torch.bfloat16, device=dev)
    op.per_expert_scale = _FakeCudaTensor((8,), torch.float32, device=dev)
    op.router_proj = lambda x: _FakeCudaTensor((4, 8), torch.bfloat16, device=dev)
    op.reduce = lambda x: x
    op.tile_expert_ids = _FakeCudaTensor((8,), torch.int32, device=dev)
    op.num_valid_tokens = _FakeCudaTensor((1,), torch.int32, device=dev)
    op.moe_input = _FakeCudaTensor((4, 128), torch.bfloat16, device=dev)
    op.intermediate = _FakeCudaTensor((8, 256), torch.bfloat16, device=dev)
    op.top_k_weights = _FakeCudaTensor((8,), torch.float32, device=dev)
    op.sorted_pair_ids = _FakeCudaTensor((8,), torch.int32, device=dev)
    op.routed_out = _FakeCudaTensor((8, 128), torch.bfloat16, device=dev)

    def zeros(_name, shape, dtype):
        return _FakeCudaTensor(shape, dtype, device=dev)
    op.bins = op._prepare_bins(zeros, total_pairs=8, max_tiles=2, max_padded_rows=32)
    bf16_experts = gemma4_moe.BF16ExpertsWeight(
        gate_up_proj=_FakeCudaTensor((8, 512, 128), torch.bfloat16, device=dev),
        down_proj=_FakeCudaTensor((8, 128, 256), torch.bfloat16, device=dev),
    )
    op._prepare_stages(bf16_experts, max_tiles=2)
    nvfp4_experts = SimpleNamespace(
        gate_up_weight=_FakeCudaTensor((8, 512, 64), torch.uint8, device=dev),
        gate_up_scale=_FakeCudaTensor((8, 512, 8), torch.uint8, device=dev),
        gate_up_scale_2=_FakeCudaTensor((8,), torch.float32, device=dev),
        down_weight=_FakeCudaTensor((8, 128, 128), torch.uint8, device=dev),
        down_scale=_FakeCudaTensor((8, 128, 16), torch.uint8, device=dev),
        down_scale_2=_FakeCudaTensor((8,), torch.float32, device=dev),
    )
    op._prepare_stages(nvfp4_experts, max_tiles=2)

    assert prep_devs == [target] * 8
    assert env.active == ambient

    monkeypatch.setattr(gemma4_moe, "rms_norm_no_scale", lambda x, _eps: x)
    monkeypatch.setattr(gemma4_moe, "rms_norm", lambda x, _w, _eps: x)
    monkeypatch.setattr(torch, "softmax", lambda x, dim=-1: x)
    monkeypatch.setattr(
        torch,
        "topk",
        lambda x, k, dim=-1: (
            _FakeCudaTensor((4, k), torch.float32, device=dev),
            _FakeCudaTensor((4, k), torch.int64, device=dev),
        ),
    )
    monkeypatch.setattr(
        gemma4_moe,
        "_expert_scratch",
        lambda *_a, **_kw: {"routed_out": _FakeCudaTensor((8, 128), torch.bfloat16, device=dev)},
    )
    residual = _FakeCudaTensor((4, 128), torch.bfloat16, device=dev)
    op(residual, num_valid_tokens=_FakeCudaTensor((1,), torch.int32, device=dev))
    assert launch_devs == [target] * 6
    assert env.active == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_qwen38_vision_state_scopes_prepare_and_launch_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=ambient)
    _patch_fake_torch_allocs(monkeypatch)
    prep_devs: list[int] = []
    launch_devs: list[int] = []
    monkeypatch.setattr(
        qwen38_vs,
        "prepare_triton",
        lambda kernel, args, grid, **opts: prep_devs.append(env.active)
        or SimpleNamespace(kernel=kernel, compiled="prog", args=args, grid=grid, options=opts),
    )
    monkeypatch.setattr(
        "ignition.preparation.triton.launch_triton",
        lambda *_a, **_kw: launch_devs.append(env.active),
    )

    dev = f"cuda:{target}"
    t = _FakeCudaTensor((4,), torch.int32, device=dev)
    qwen38_vs._compile(object(), (t, 128), (1, 1, 1))
    assert prep_devs == [target]
    assert env.active == ambient

    handoff = object.__new__(qwen38_vs.PreparedVisionHandoff)
    handoff.features = SimpleNamespace(arena=_FakeCudaTensor((1, 4, 16), torch.bfloat16, device=dev))
    handoff._dynamic_calls = [(object(), "p", (None,), (1, 1, 1), {}, {0: "errors"})]
    handoff._run_dynamic(0, {"errors": t})

    inj = object.__new__(qwen38_vs.PreparedEmbeddingInjection)
    inj._prepared = True
    inj.dynamic_inputs = False
    inj.features = SimpleNamespace(arena=_FakeCudaTensor((1, 4, 16), torch.bfloat16, device=dev))
    inj._validate = SimpleNamespace(kernel=object(), compiled="p", grid=(1, 1, 1), options={})
    inj._inject = SimpleNamespace(kernel=object(), compiled="p", grid=(1, 1, 1), options={})
    inj._runtime_validate_args = tuple([t] * 11 + [None])
    inj._runtime_inject_args = tuple([None] + [t] * 11 + [None])

    err = inj.validate()
    inj.inject(_FakeCudaTensor((4, 16), torch.bfloat16, device=dev), err)

    assert launch_devs == [target, target, target]
    assert env.active == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_qwen38_ple_scopes_warmup_and_wrap_triton_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=ambient)
    _patch_fake_torch_allocs(monkeypatch)
    warmup_devs: list[int] = []
    wrap_devs: list[int] = []
    monkeypatch.setattr(qwen38_ple, "warmup_triton", lambda *_a, **_kw: warmup_devs.append(env.active))
    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap_triton(lambda: wrap_devs.append(env.active)))
    monkeypatch.setattr(
        "hyperflare_recipes.components.hyperconnection_combine.launch_ple_combine_down_no_norm",
        lambda *_a, **_kw: ("out", "inv", "bn", "inj"),
    )

    dev = torch.device("cuda", target)
    ple = object.__new__(qwen38_ple.PreparedPLE)
    ple._fused_triton = True
    ple.device = dev
    ple.tokens = 4
    ple.hidden_size = 512
    ple.residual_width = 2048
    ple._ple_grid = (16, 1, 1)
    ple._evict_io = False
    ple._gate_options = {"H": 512}
    ple._w_key = _FakeCudaTensor((512,), torch.float32, device=dev)
    ple._w_query = _FakeCudaTensor((512,), torch.float32, device=dev)
    ple._w_conv = _FakeCudaTensor((2048,), torch.float32, device=dev)
    ple._next_norm_gain = _FakeCudaTensor((2048,), torch.float32, device=dev)
    ple._next_norm_eps = 1e-6
    ple._ple_down_spec = object()
    ple.source = _FakeCudaTensor((4, 2048), torch.bfloat16, device=dev)
    ple.scratch = SimpleNamespace(
        key=_FakeCudaTensor((4, 512), torch.bfloat16, device=dev),
        value=_FakeCudaTensor((4, 2048), torch.bfloat16, device=dev),
        normalized=_FakeCudaTensor((4, 2048), torch.bfloat16, device=dev),
        convolved=_FakeCudaTensor((4, 2048), torch.bfloat16, device=dev),
        output=_FakeCudaTensor((4, 2048), torch.bfloat16, device=dev),
        gated=_FakeCudaTensor((4, 2048), torch.bfloat16, device=dev),
    )
    ple.embedding_lookup = lambda _x, _m: _FakeCudaTensor((4, 160), torch.bfloat16, device=dev)
    ple.key_projection = lambda _e: _FakeCudaTensor((4, 512), torch.bfloat16, device=dev)
    ple.value_projection = lambda _e: _FakeCudaTensor((4, 2048), torch.bfloat16, device=dev)
    ple._run_convolve = lambda n, _m, _p: n

    norm_gain = _FakeCudaTensor((2048,), torch.float32, device=dev)
    ple.prepare_residual_norm(norm_gain, eps=1e-6)
    assert warmup_devs == [target]
    assert env.active == ambient

    meta = SimpleNamespace(
        query_start_loc=_FakeCudaTensor((2,), torch.int32, device=dev),
        convolution_slots=_FakeCudaTensor((1,), torch.int32, device=dev),
        num_seqs=_FakeCudaTensor((1,), torch.int32, device=dev),
        num_tokens=_FakeCudaTensor((1,), torch.int32, device=dev),
    )
    layer1_hc = SimpleNamespace(
        norm_gain=norm_gain,
        down=SimpleNamespace(weight=_FakeCudaTensor((64, 2048), torch.bfloat16, device=dev)),
        gate=SimpleNamespace(call_from_combined_mxfp8=lambda *_a: ("mixed", "encoded")),
    )
    ple.add_to_residual_and_mix(ple.source, meta, None, layer1_hc)
    ple._run_fused(ple.source, meta, None, add_residual=True, emit_norm=True)

    assert wrap_devs == [target, target, target]
    assert env.active == ambient


def test_recipes_triton_helpers_safe_on_simulated_single_gpu_host(monkeypatch):
    """Out-of-range mocked cuda:1 ordinal falls back to nullcontext on a 1-GPU CUDA host."""
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=0, device_count=1, fail_out_of_range=True)
    _patch_fake_torch_allocs(monkeypatch)
    monkeypatch.setattr(ergo_res, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(
        ergo_res,
        "declaration_tensor",
        lambda _d, _n, shape, dtype, dev: _FakeCudaTensor(shape, dtype, device=dev),
    )

    calls: list[str] = []
    monkeypatch.setattr(ergo_res, "prepare_triton", lambda *_a, **_kw: calls.append("ergo_p") or SimpleNamespace(compiled="p"))
    monkeypatch.setattr(ergo_res, "launch_triton", lambda *_a, **_kw: calls.append("ergo_l"))
    monkeypatch.setattr(qwen38_vs, "prepare_triton", lambda *_a, **_kw: calls.append("vs_p") or SimpleNamespace(compiled="p"))
    monkeypatch.setattr("ignition.preparation.triton.launch_triton", lambda *_a, **_kw: calls.append("triton_l"))
    monkeypatch.setattr(qwen38_ple, "warmup_triton", lambda *_a, **_kw: calls.append("ple_w"))
    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap_triton(lambda: calls.append("ple_wrap")))

    dev1 = "cuda:1"
    src = _FakeCudaTensor((4, 128), torch.float32, device=dev1)
    w = _FakeCudaTensor((128,), torch.float32, device=dev1)
    ergo_res.PreparedInitialRMSNorm(src, w, eps=1e-6)(src)

    t = _FakeCudaTensor((4,), torch.int32, device=dev1)
    qwen38_vs._compile(object(), (t, 128), (1, 1, 1))
    handoff = object.__new__(qwen38_vs.PreparedVisionHandoff)
    handoff.features = SimpleNamespace(arena=_FakeCudaTensor((1, 4, 16), torch.bfloat16, device=dev1))
    handoff._dynamic_calls = [(object(), "p", (None,), (1, 1, 1), {}, {0: "errors"})]
    handoff._run_dynamic(0, {"errors": t})

    ple = object.__new__(qwen38_ple.PreparedPLE)
    ple._fused_triton = True
    ple.device = torch.device(dev1)
    ple.tokens = 4
    ple.hidden_size = 512
    ple.residual_width = 2048
    ple._ple_grid = (16, 1, 1)
    ple._evict_io = False
    ple._gate_options = {"H": 512}
    ple._w_key = _FakeCudaTensor((512,), torch.float32, device=dev1)
    ple._w_query = _FakeCudaTensor((512,), torch.float32, device=dev1)
    ple._w_conv = _FakeCudaTensor((2048,), torch.float32, device=dev1)
    ple.source = _FakeCudaTensor((4, 2048), torch.bfloat16, device=dev1)
    ple.scratch = SimpleNamespace(
        convolved=ple.source, value=ple.source, output=ple.source, gated=ple.source
    )
    ple.prepare_residual_norm(_FakeCudaTensor((2048,), torch.float32, device=dev1), eps=1e-6)

    assert env.enters == []
    assert env.active == 0
    assert calls == ["ergo_p", "ergo_l", "vs_p", "triton_l", "ple_w"]


def test_recipes_triton_helpers_fake_functional_and_make_fx_never_enter_cuda_device(monkeypatch):
    """FakeTensorMode, FunctionalTensor(FakeTensor), and make_fx never call torch.cuda.device."""

    def _forbid(*_args, **_kwargs):
        raise AssertionError("torch.cuda.device must not be called on fake/proxy tensors")

    monkeypatch.setattr(torch.cuda, "device", _forbid)
    monkeypatch.setattr(ergo_res, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(
        ergo_res,
        "declaration_tensor",
        lambda _d, _n, shape, dtype, dev: torch.empty(shape, dtype=dtype, device=dev),
    )

    calls: list[str] = []
    monkeypatch.setattr(ergo_res, "prepare_triton", lambda *_a, **_kw: calls.append("ergo_p") or SimpleNamespace(compiled="p"))
    monkeypatch.setattr(ergo_res, "launch_triton", lambda *_a, **_kw: calls.append("ergo_l"))
    monkeypatch.setattr(qwen38_vs, "prepare_triton", lambda *_a, **_kw: calls.append("vs_p") or SimpleNamespace(compiled="p"))
    monkeypatch.setattr("ignition.preparation.triton.launch_triton", lambda *_a, **_kw: calls.append("triton_l"))
    monkeypatch.setattr(qwen38_ple, "warmup_triton", lambda *_a, **_kw: calls.append("ple_w"))
    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap_triton(lambda: calls.append("ple_wrap")))

    with FakeTensorMode():
        dev = "cuda:0"
        src = torch.empty((4, 128), dtype=torch.float32, device=dev)
        w = torch.empty((128,), dtype=torch.float32, device=dev)
        branch = torch.empty((4, 128), dtype=torch.bfloat16, device=dev)
        init_norm = ergo_res.PreparedInitialRMSNorm(src, w, eps=1e-6)
        boundary = ergo_res.PreparedResidualBoundary(
            branch, src, post_weight=w, branch_coef=w, residual_coef=w, next_weight=w, eps=1e-6
        )

        t_i32 = torch.empty((4,), dtype=torch.int32, device=dev)
        emb = torch.empty((4, 16), dtype=torch.bfloat16, device=dev)
        handoff = object.__new__(qwen38_vs.PreparedVisionHandoff)
        handoff.features = SimpleNamespace(arena=torch.empty((1, 4, 16), dtype=torch.bfloat16, device=dev))
        handoff._dynamic_calls = [(object(), "p", (None,), (1, 1, 1), {}, {0: "errors"})]

        inj = object.__new__(qwen38_vs.PreparedEmbeddingInjection)
        inj._prepared = True
        inj.dynamic_inputs = False
        inj.features = handoff.features
        inj._validate = SimpleNamespace(kernel=object(), compiled="p", grid=(1, 1, 1), options={})
        inj._inject = SimpleNamespace(kernel=object(), compiled="p", grid=(1, 1, 1), options={})
        inj._runtime_validate_args = tuple([t_i32] * 11 + [None])
        inj._runtime_inject_args = tuple([None] + [t_i32] * 11 + [None])

        ple = object.__new__(qwen38_ple.PreparedPLE)
        ple._fused_triton = True
        ple.device = torch.device(dev)
        ple.tokens = 4
        ple.hidden_size = 512
        ple.residual_width = 2048
        ple._ple_grid = (16, 1, 1)
        ple._evict_io = False
        ple._gate_options = {"H": 512}
        ple._w_key = torch.empty((512,), dtype=torch.float32, device=dev)
        ple._w_query = torch.empty((512,), dtype=torch.float32, device=dev)
        ple._w_conv = torch.empty((2048,), dtype=torch.float32, device=dev)
        ple._next_norm_gain = torch.empty((2048,), dtype=torch.float32, device=dev)
        ple._next_norm_eps = 1e-6
        ple.source = torch.empty((4, 2048), dtype=torch.bfloat16, device=dev)
        ple.scratch = SimpleNamespace(convolved=ple.source, value=ple.source, output=ple.source, gated=ple.source)
        ple.embedding_lookup = lambda _x, _m: torch.empty((4, 160), dtype=torch.bfloat16, device=dev)
        ple.key_projection = lambda _e: torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
        ple.value_projection = lambda _e: torch.empty((4, 2048), dtype=torch.bfloat16, device=dev)
        ple._run_convolve = lambda n, _m, _p: n
        ple_meta = SimpleNamespace(
            query_start_loc=torch.empty((2,), dtype=torch.int32, device=dev),
            convolution_slots=torch.empty((1,), dtype=torch.int32, device=dev),
            num_seqs=torch.empty((1,), dtype=torch.int32, device=dev),
            num_tokens=torch.empty((1,), dtype=torch.int32, device=dev),
        )

        # Enable CUDA availability after fake-tensor allocation so missing guards trip _forbid.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        with FunctionalTensorMode():
            f_src = FunctionalTensor.to_functional(src)
            f_branch = FunctionalTensor.to_functional(branch)
            f_emb = FunctionalTensor.to_functional(emb)
            f_ple = FunctionalTensor.to_functional(ple.source)
            for t_src, t_br, t_emb, t_ple in ((src, branch, emb, ple.source), (f_src, f_branch, f_emb, f_ple)):
                init_norm(t_src)
                boundary(t_br, t_src)
                qwen38_vs._compile(object(), (t_emb, 128), (1, 1, 1))
                handoff._run_dynamic(0, {"errors": t_i32})
                err = inj.validate()
                inj.inject(t_emb, err)
                ple._run_fused(t_ple, ple_meta, None, add_residual=True, emit_norm=True)

    from torch.fx.experimental.proxy_tensor import make_fx

    def _traced(t_src, t_br, t_emb, t_ple):
        init_norm(t_src)
        boundary(t_br, t_src)
        handoff._run_dynamic(0, {"errors": t_emb})
        inj.inject(t_emb, t_emb)
        ple._run_fused(t_ple, ple_meta, None, add_residual=True, emit_norm=True)
        return t_src

    with FakeTensorMode():
        make_fx(_traced)(
            torch.empty((4, 128), dtype=torch.float32, device="cuda:0"),
            torch.empty((4, 128), dtype=torch.bfloat16, device="cuda:0"),
            torch.empty((4, 16), dtype=torch.bfloat16, device="cuda:0"),
            torch.empty((4, 2048), dtype=torch.bfloat16, device="cuda:0"),
        )

    assert calls.count("ergo_p") == 2
    assert calls.count("ergo_l") == 6
    assert calls.count("vs_p") == 2
    assert calls.count("triton_l") == 8
    assert calls.count("ple_wrap") == 6
