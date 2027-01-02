# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU multi-ordinal CUDA device/stream scoping tests and guarded SM12x CUDA smoke tests."""

from __future__ import annotations

from contextlib import contextmanager
import os
from types import SimpleNamespace

import pytest
import torch


class _FakeCudaTensor:
    """Minimal CUDA-like tensor descriptor usable on CPU-only hosts without CUDA init."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        *,
        device: str | torch.device = "cuda:1",
        ptr: int = 4096,
        contiguous: bool = True,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self._ptr = ptr
        self._contiguous = contiguous
        numel = 1
        for dim in self.shape:
            numel *= dim
        self._numel = numel
        self.nbytes = numel * dtype.itemsize
        strides = []
        acc = 1
        for dim in reversed(self.shape):
            strides.append(acc)
            acc *= max(dim, 1)
        self._stride = tuple(reversed(strides))

    def stride(self, dim: int | None = None):
        return self._stride if dim is None else self._stride[dim]

    def numel(self) -> int:
        return self._numel

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeCudaTensor(shape, self.dtype, device=self.device, ptr=self._ptr, contiguous=self._contiguous)

    def to(self, *args, **kwargs):
        dtype = kwargs.get("dtype", args[0] if args and isinstance(args[0], torch.dtype) else self.dtype)
        dev = kwargs.get("device", self.device)
        return _FakeCudaTensor(self.shape, dtype, device=dev, ptr=self._ptr, contiguous=self._contiguous)

    def contiguous(self):
        return self


class _MultiOrdinalCudaEnv:
    """Simulated two-GPU environment (ambient cuda:0 / stream 0x1000, target cuda:1 / stream 0x2000)."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        initial_device: int = 0,
        streams: dict[int, int] | None = None,
        capturing: dict[int, bool] | None = None,
        capabilities: dict[int, tuple[int, int]] | None = None,
    ):
        self.active = initial_device
        self.streams = {0: 0x1000, 1: 0x2000} if streams is None else dict(streams)
        self.capturing = {0: False, 1: False} if capturing is None else dict(capturing)
        self.capabilities = {0: (12, 0), 1: (12, 0)} if capabilities is None else dict(capabilities)
        self.events: list[tuple[str, int]] = []
        self.capture_queries: list[int] = []

        @contextmanager
        def _device_ctx(dev):
            idx = self._resolve(dev)
            prev = self.active
            self.active = idx
            self.events.append(("enter", idx))
            try:
                yield
            finally:
                self.active = prev
                self.events.append(("exit", idx))

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: len(self.streams))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _device_ctx)
        monkeypatch.setattr(torch.cuda, "current_stream", self._current_stream)
        monkeypatch.setattr(torch.cuda, "default_stream", self._current_stream)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", self._is_capturing)
        monkeypatch.setattr(torch.cuda, "get_device_capability", self._capability)

    def _resolve(self, dev) -> int:
        if dev is None:
            return self.active
        if isinstance(dev, int) and not isinstance(dev, bool):
            return dev
        parsed = torch.device(dev)
        if parsed.type != "cuda":
            raise AssertionError(f"unexpected non-CUDA device passed to torch.cuda: {parsed!r}")
        return self.active if parsed.index is None else int(parsed.index)

    def _current_stream(self, dev=None):
        idx = self._resolve(dev)
        return SimpleNamespace(cuda_stream=self.streams[idx], device=torch.device("cuda", idx), wait_event=lambda _ev: None)

    def _is_capturing(self) -> bool:
        self.capture_queries.append(self.active)
        return self.capturing[self.active]

    def _capability(self, dev=None) -> tuple[int, int]:
        return self.capabilities[self._resolve(dev)]


def _stream_handle(stream) -> int:
    if isinstance(stream, int):
        return stream
    if hasattr(stream, "cuda_stream"):
        return int(stream.cuda_stream)
    return int(stream)


def test_l2_prefetch_cute_scopes_compile_and_launch_to_target_ordinal(monkeypatch):
    from hyperflare_recipes.components import _l2_prefetch_cute as l2pf

    env = _MultiOrdinalCudaEnv(monkeypatch)
    compile_obs: list[tuple[int, int]] = []
    launch_obs: list[tuple[int, int]] = []

    def _fake_compile(_launch, *args, **_kwargs):
        compile_obs.append((env.active, _stream_handle(args[-1])))

        def _raw(*run_args):
            launch_obs.append((env.active, _stream_handle(run_args[-1])))

        return _raw

    monkeypatch.setattr(l2pf, "b12x_compile", _fake_compile)
    monkeypatch.setattr(l2pf, "attach_programs", lambda fn, _raw: fn)
    monkeypatch.setattr(l2pf, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None)
    monkeypatch.setattr(l2pf, "planning", lambda: True)
    l2pf.get_l2_prefetch_launcher.cache_clear()
    try:
        pf0 = _FakeCudaTensor((64,), torch.uint8, device="cuda:1", ptr=0x10000)
        l2pf.launch_l2_prefetch_tma(pf0)
        assert compile_obs == [(1, 0x2000)]
        assert launch_obs == [(1, 0x2000)]
        assert env.active == 0

        # Mismatched explicit launcher prepared for cuda:0 is rejected on cuda:1 tensors.
        launcher_dev0 = l2pf.get_l2_prefetch_launcher(0)
        assert env.active == 0
        with pytest.raises(ValueError, match="cannot run on cuda:1"):
            l2pf.launch_l2_prefetch_tma(pf0, launcher=launcher_dev0)

        # Invalid device indices fail closed.
        for bad in (-1, True):
            with pytest.raises(ValueError, match="non-negative CUDA device index"):
                l2pf.get_l2_prefetch_launcher(bad)
    finally:
        l2pf.get_l2_prefetch_launcher.cache_clear()


def test_hyperconnection_decode_pdl_scopes_both_launch_paths(monkeypatch):
    from hyperflare_recipes.components import hyperconnection_decode_pdl as pdl

    env = _MultiOrdinalCudaEnv(monkeypatch)
    seen: list[tuple[str, int, int]] = []

    def _fake_run_compiled(kernel, args):
        seen.append((kernel, env.active, _stream_handle(args[-1])))

    monkeypatch.setattr(pdl, "run_compiled", _fake_run_compiled)
    t_bf = _FakeCudaTensor((4, 64), torch.bfloat16, device="cuda:1")
    t_f32 = _FakeCudaTensor((64,), torch.float32, device="cuda:1")

    pdl._launch_compiled_trio(
        "k_cn",
        "k_dn",
        "k_gt",
        residual=t_bf,
        block_out=t_bf,
        shared_projected=t_bf,
        shared_gate=t_bf,
        injection=t_bf,
        norm_gain=t_f32,
        w_down=t_bf,
        w_up=t_bf,
        combined=t_bf,
        normalized=t_bf,
        bottleneck=t_bf,
        next_injection=t_bf,
        block_input=t_bf,
        eps=1e-6,
        use_m1=False,
    )
    assert seen == [("k_cn", 1, 0x2000), ("k_dn", 1, 0x2000), ("k_gt", 1, 0x2000)]
    assert env.active == 0

    seen.clear()
    pdl._launch_compiled_steered_trio(
        "k_cn_s",
        "k_dn_s",
        "k_gt_s",
        residual=t_bf,
        block_out=t_bf,
        injection=t_bf,
        norm_gain=t_f32,
        w_down=t_bf,
        w_up=t_bf,
        steer_basis=t_f32,
        steer_read_basis=t_f32,
        steer_strength=t_f32,
        steer_token_scale=t_f32,
        combined=t_bf,
        normalized=t_bf,
        bottleneck=t_bf,
        next_injection=t_bf,
        block_input=t_bf,
        eps=1e-6,
        use_m1=True,
    )
    assert seen == [("k_cn_s", 1, 0x2000), ("k_dn_s", 1, 0x2000), ("k_gt_s", 1, 0x2000)]
    assert env.active == 0


def test_inkling2_router_and_vec_residual_scope_launches(monkeypatch):
    import b12x._lib.compiler as b12x_compiler
    from hyperflare_recipes.components import inkling2_router_ops as router_ops
    from hyperflare_recipes.components import inkling2_vec_residual as vec_ops

    env = _MultiOrdinalCudaEnv(monkeypatch)
    obs: list[tuple[str, int, int | None]] = []

    def _fake_run_compiled(prog, args):
        obs.append((prog, env.active, _stream_handle(args[-1])))

    class _FakeTritonProg:
        def __getitem__(self, _grid):
            def _launch(*_args):
                obs.append(("reduce", env.active, None))

            return _launch

    monkeypatch.setattr(b12x_compiler, "run_compiled", _fake_run_compiled)

    q_router = router_ops.SplitKRouterQuery((), tokens=4, experts=128, hidden=2304, splits=6, route_scale=1.0)
    router_state = router_ops.SplitKRouterState(
        tactic=(128, 1),
        programs={"gemv": "gemv_prog", "reduce": _FakeTritonProg()},
        query=q_router,
    )
    t_bf = _FakeCudaTensor((4, 2304), torch.bfloat16, device="cuda:1")
    t_f32 = _FakeCudaTensor((4, 128), torch.float32, device="cuda:1")
    t_i32 = _FakeCudaTensor((4, 8), torch.int32, device="cuda:1")
    router_state.run((t_bf, t_bf, t_f32, t_f32, t_i32, t_f32, t_i32))
    assert obs == [("gemv_prog", 1, 0x2000), ("reduce", 1, None)]
    assert env.active == 0

    with pytest.raises(ValueError, match="requires CUDA tensors"):
        router_state.run((_FakeCudaTensor((4, 2304), torch.bfloat16, device="cpu"), t_bf, t_f32, t_f32, t_i32, t_f32, t_i32))

    obs.clear()
    q_vec = vec_ops.VecResidualMixQuery(hidden=2304, sources=2, has_addend=True, normalize=True, eps=1e-6, norm_eps=1e-6)
    vec_state = vec_ops.VecResidualMixState(query=q_vec, programs={"vec": "vec_prog"})
    t_blocks = _FakeCudaTensor((2, 4, 2304), torch.bfloat16, device="cuda:1")
    t_out = _FakeCudaTensor((3, 4, 2304), torch.bfloat16, device="cuda:1")
    vec_state.run(t_blocks, t_bf, t_bf, t_f32, t_f32, t_out)
    assert obs == [("vec_prog", 1, 0x2000)]
    assert env.active == 0

    with pytest.raises(ValueError, match="requires CUDA tensors"):
        vec_state.run(t_blocks, t_bf, t_bf, t_f32, t_f32, _FakeCudaTensor((3, 4, 2304), torch.bfloat16, device="cpu"))


def test_sm103_batched_wv_scopes_run_across_backends(monkeypatch):
    from hyperflare_recipes.components import sm103_batched_wv as wv
    from hyperflare_recipes.components import sm103_swizzle_kernel

    env = _MultiOrdinalCudaEnv(monkeypatch)
    q = wv.LowLatencyFP8BatchedWvQuery(
        rows=1, groups=8, group_in_dim=128, out_head_dim=128, quantize_output=False
    )

    # 0. __init__ scopes prepare_swizzle (sm103_tcgen05_v2) and load_programs + gemm compile (cute) to target device.
    init_seen: list[tuple[str, int]] = []
    monkeypatch.setattr(
        sm103_swizzle_kernel,
        "prepare",
        lambda _cache: (init_seen.append(("prepare_swizzle", env.active)), SimpleNamespace())[1],
    )
    wv.PreparedLowLatencyFP8BatchedWv(q, ("sm103_tcgen05_v2", 1), torch.device("cuda:1"))
    assert init_seen == [("prepare_swizzle", 1)]
    assert env.active == 0

    init_seen.clear()
    monkeypatch.setattr(wv, "compile_batched_wv_programs", lambda _payload, idx: ("prog", idx))
    monkeypatch.setattr(
        wv,
        "load_programs",
        lambda _prog: (init_seen.append(("load_programs", env.active)), ("swizzle_k", "out_k"))[1],
    )
    monkeypatch.setattr(
        wv,
        "_compile_batched_wv_gemm",
        lambda idx, _tactic: (init_seen.append(("compile_gemm", env.active)), f"gemm@{idx}")[1],
    )
    wv.PreparedLowLatencyFP8BatchedWv(q, ("cute", (128, 2, 1, 1)), torch.device("cuda:1"))
    assert init_seen == [("load_programs", 1), ("compile_gemm", 1)]
    assert env.active == 0

    # 1. sm103_tcgen05_v2 backend
    pdl_seen: list[int] = []
    op = wv.PreparedLowLatencyFP8BatchedWv.__new__(wv.PreparedLowLatencyFP8BatchedWv)
    op.query = q
    op.backend = "sm103_tcgen05_v2"
    op.tactic = 1
    op.pdl_lib = SimpleNamespace(run_batched_wv=lambda *_a: pdl_seen.append(env.active))

    t_fp8 = _FakeCudaTensor((1, 8, 128), torch.float8_e4m3fn, device="cuda:1")
    t_sf = _FakeCudaTensor((8, 1, 1), torch.int32, device="cuda:1")
    t_out = _FakeCudaTensor((1, 8, 128), torch.bfloat16, device="cuda:1")
    op.run(t_fp8, t_sf, t_fp8, t_sf, t_sf, t_out, None)
    assert pdl_seen == [1]
    assert env.active == 0

    # 2. CuTe + Triton backend
    cute_seen: list[tuple[str, int, int | None]] = []

    class _FakeKernel:
        def __init__(self, label: str):
            self.label = label

        def __getitem__(self, _grid):
            def _launch(*_args):
                cute_seen.append((self.label, env.active, None))

            return _launch

    with monkeypatch.context() as m:
        m.setattr(
            torch,
            "empty",
            lambda shape, *, dtype=None, device=None: _FakeCudaTensor(shape, dtype or torch.bfloat16, device=device or "cuda:1"),
        )
        op2 = wv.PreparedLowLatencyFP8BatchedWv.__new__(wv.PreparedLowLatencyFP8BatchedWv)
        op2.query = q
        op2.backend = "cute"
        op2.tactic = (128, 2, 1, 1)
        op2.rest_n = 1
        op2.k_tiles = 1
        op2.chunk_k = 1024
        op2.chunk_n = 128
        op2.swizzle_sfb_kernel = _FakeKernel("swizzle")
        op2.transpose_fp8_kernel = None
        op2.compiled_gemm = lambda *args: cute_seen.append(("gemm", env.active, _stream_handle(args[-1])))
        op2.out_kernel = _FakeKernel("out")

        op2.run(t_fp8, t_sf, t_fp8, t_sf, t_sf, t_out, None)
    assert cute_seen == [("swizzle", 1, None), ("gemm", 1, 0x2000), ("out", 1, None)]
    assert env.active == 0

    # Non-CUDA and cross-device operands fail closed before entering torch.cuda.device.
    env.events.clear()
    with pytest.raises(ValueError, match="requires a CUDA device"):
        op.run(_FakeCudaTensor((1, 8, 128), torch.float8_e4m3fn, device="cpu"), t_sf, t_fp8, t_sf, t_sf, t_out, None)
    t_sf_dev0 = _FakeCudaTensor((8, 1, 1), torch.int32, device="cuda:0")
    t_out_dev0 = _FakeCudaTensor((1, 8, 128), torch.bfloat16, device="cuda:0")
    with pytest.raises(ValueError, match="all operands on cuda:1"):
        op.run(t_fp8, t_sf_dev0, t_fp8, t_sf, t_sf, t_out, None)
    with pytest.raises(ValueError, match="all operands on cuda:1"):
        op.run(t_fp8, t_sf, t_fp8, t_sf, t_sf, t_out_dev0, None)
    assert env.events == []


def test_nemotron_parse_cute_kernels_scopes_all_ops_and_separates_cache_by_ordinal(monkeypatch):
    from hyperflare_recipes.recipes.nemotron_parse import cute_kernels as ck

    env = _MultiOrdinalCudaEnv(monkeypatch)
    saved_cache = dict(ck._CACHE)
    ck._CACHE.clear()
    compile_obs: list[tuple[str, int, int, str]] = []
    launch_obs: list[tuple[str, int, int]] = []
    fmha_obs: list[tuple[int, int]] = []

    def _fake_compile(kernel, *args, compile_spec=None, **_kwargs):
        tag = f"{type(kernel).__name__}@dev{env.active}"
        compile_obs.append((tag, env.active, _stream_handle(args[-1]), compile_spec.hash_key))
        return tag

    def _fake_run_compiled(compiled, args):
        launch_obs.append((compiled, env.active, _stream_handle(args[-1])))

    monkeypatch.setattr(ck, "b12x_compile", _fake_compile)
    monkeypatch.setattr(ck, "run_compiled", _fake_run_compiled)
    try:
        # Homogeneous cuda:0 and cuda:1 get distinct in-memory handles while sharing disk KernelCompileSpec key.
        h0 = ck._get_radio_pos_filters(torch.device("cuda:0"))
        h1 = ck._get_radio_pos_filters(torch.device("cuda:1"))
        assert h0 != h1
        assert compile_obs[0][1:3] == (0, 0x1000)
        assert compile_obs[1][1:3] == (1, 0x2000)
        assert compile_obs[0][3] == compile_obs[1][3]
        assert env.active == 0

        # Exercise all 9 custom ops on cuda:1 with ambient cuda:0.
        meta = _FakeCudaTensor((2, 2), torch.int64, device="cuda:1")
        fy = _FakeCudaTensor((16, 4), torch.float32, device="cuda:1")
        fx = _FakeCudaTensor((16, 4), torch.float32, device="cuda:1")
        bf = _FakeCudaTensor((16, 1152), torch.bfloat16, device="cuda:1")
        i32 = _FakeCudaTensor((16,), torch.int32, device="cuda:1")
        u8 = _FakeCudaTensor((16, 1152), torch.uint8, device="cuda:1")
        slots = _FakeCudaTensor((16,), torch.int64, device="cuda:1")
        qkv_bf = _FakeCudaTensor((16, 2048), torch.bfloat16, device="cuda:1")
        kv_bf = _FakeCudaTensor((2, 128, 8, 64), torch.bfloat16, device="cuda:1")

        ck._op_radio_pos_filters._init_fn(meta, fy, fx)
        ck._op_radio_add_pos_cls._init_fn(bf, bf, bf, meta, i32, bf)
        ck._op_res_layernorm._init_fn(bf, None, bf, bf, bf, 1e-6)
        ck._op_res_layernorm_mxfp8._init_fn(bf, bf, bf, bf, u8, u8, u8, 1e-6)
        ck._op_radio_qkv_split._init_fn(bf, bf, bf, bf, False)
        ck._op_gelu_exact_mxfp8._init_fn(bf, bf, u8, u8, u8, 1152)
        ck._op_decoder_kv_write._init_fn(qkv_bf, None, slots, bf, kv_bf, kv_bf)
        ck._op_radio_neck_finalize._init_fn(bf, bf, i32, bf)

        # Also test _op_radio_sm120_fp8_attn (FMHA + unpad72) on cuda:1.
        monkeypatch.setattr(
            ck,
            "_get_radio_sm120_fp8_attn",
            lambda dev: (
                lambda *_a: fmha_obs.append((env.active, torch.device(dev).index))
            ),
        )
        ck._op_radio_sm120_fp8_attn._init_fn(u8, u8, u8, i32, bf, bf, 16)

        assert len(launch_obs) == 9
        assert all(dev_idx == 1 and st == 0x2000 and compiled.endswith("@dev1") for compiled, dev_idx, st in launch_obs)
        assert fmha_obs == [(1, 1)]
        assert env.active == 0

        # Cross-device operand mismatch and non-CUDA operand fail closed before launch.
        bad_dev0 = _FakeCudaTensor((16, 4), torch.float32, device="cuda:0")
        with pytest.raises(ValueError, match="all operands on cuda:1"):
            ck._op_radio_pos_filters._init_fn(meta, bad_dev0, fx)
        with pytest.raises(ValueError, match="requires a CUDA device"):
            ck._get_radio_pos_filters(torch.device("cpu"))
    finally:
        ck._CACHE.clear()
        ck._CACHE.update(saved_cache)


def test_capture_guards_scope_device_in_side_streams_row_ownership_dcp_and_sm103_seams(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components import row_ownership, side_streams
    from hyperflare_recipes.components import sm103_inkling2_seams_kernel as seams
    from hyperflare_recipes.recipes.deepseek41 import dcp

    # Case 1: cuda:1 is capturing while ambient cuda:0 is NOT capturing.
    env = _MultiOrdinalCudaEnv(monkeypatch, capturing={0: False, 1: True}, capabilities={0: (10, 3), 1: (10, 3)})

    # 1a. side_streams._wait_on(target_stream=0)
    handle = 888_777
    side_streams._TASKS[handle] = SimpleNamespace(purpose="dev-scope", run=lambda *_: None)
    side_streams._EVENTS[handle] = SimpleNamespace()
    dep_dev1 = _FakeCudaTensor((4,), torch.bfloat16, device="cuda:1")
    try:
        with pytest.raises(RuntimeError, match="legacy default stream during CUDA graph capture"):
            side_streams._wait_on._init_fn(dep_dev1, [dep_dev1], handle, 0, False)
        assert env.capture_queries[-1] == 1
        assert env.active == 0
    finally:
        side_streams._TASKS.pop(handle, None)
        side_streams._EVENTS.pop(handle, None)

    # 1b. row_ownership unaligned-output capture guard
    ag = row_ownership.PreparedOwnedRowAllGather.__new__(row_ownership.PreparedOwnedRowAllGather)
    ag.source = None
    ag.output = _FakeCudaTensor((4, 8), torch.bfloat16, device="cuda:1", ptr=4098)  # not 16-byte aligned
    ag.output_layout = ((4, 8), torch.bfloat16)
    ag._device = torch.device("cuda:1")
    ag.rows = 4
    ag.world = 2
    ag.owner_rows = 2
    ag.cols = 8
    ag._gather_staging = None
    ag.handle = 1
    owned_dev1 = _FakeCudaTensor((2, 8), torch.bfloat16, device="cuda:1")
    with pytest.raises(ValueError, match="contiguous 16-byte-aligned output during eager CUDA graph capture"):
        ag(owned_dev1)
    assert env.capture_queries[-1] == 1
    assert env.active == 0

    # 1c. deepseek41/dcp.filter_expand_dcp_blocks_tensor capture guard + Triton launch device scope
    gbi_dev1 = _FakeCudaTensor((2, 4), torch.int32, device="cuda:1")
    with pytest.raises(RuntimeError, match="device rank tensor during CUDA graph capture"):
        dcp.filter_expand_dcp_blocks_tensor(gbi_dev1, 0, 2, 1, block_size=16)
    assert env.capture_queries[-1] == 1
    assert env.active == 0

    # 1d. sm103_inkling2_seams_kernel initialize + loaded_if_ready
    monkeypatch.setattr(seams, "_LOADED_MODULE", None)
    monkeypatch.setattr(seams, "is_sm103", lambda _dev: True)
    with pytest.raises(RuntimeError, match="prepared before CUDA graph capture"):
        seams.initialize(device=torch.device("cuda:1"))
    assert env.capture_queries[-1] == 1
    assert env.active == 0
    assert seams.loaded_if_ready(device=torch.device("cuda:1")) is None
    assert env.capture_queries[-1] == 1
    assert env.active == 0

    # Case 2: ambient cuda:0 IS capturing while target cuda:1 is NOT capturing.
    env.capturing = {0: True, 1: False}
    env.capture_queries.clear()
    side_streams._TASKS[handle] = SimpleNamespace(purpose="dev-scope-2", run=lambda *_: None)
    side_streams._EVENTS[handle] = SimpleNamespace()
    try:
        side_streams._wait_on._init_fn(dep_dev1, [dep_dev1], handle, 0, True)
        assert env.capture_queries[-1] == 1
        assert env.active == 0
    finally:
        side_streams._TASKS.pop(handle, None)
        side_streams._EVENTS.pop(handle, None)

    triton_launch_devs: list[int] = []

    class _FakeWrappedTriton:
        def __getitem__(self, _grid):
            return lambda *_a, **_kw: triton_launch_devs.append(env.active)

    with monkeypatch.context() as m:
        m.setattr(torch.library, "wrap_triton", lambda _k: _FakeWrappedTriton())
        m.setattr(
            torch,
            "empty",
            lambda shape, *, dtype=None, device=None: _FakeCudaTensor(shape, dtype or torch.int32, device=device or "cuda:1"),
        )
        m.setattr(
            torch,
            "tensor",
            lambda data, *, dtype=None, device=None: _FakeCudaTensor((len(data),), dtype or torch.int64, device=device or "cuda:1"),
        )
        dcp.filter_expand_dcp_blocks_tensor(gbi_dev1, 0, 2, 1, block_size=16)
    assert env.capture_queries[-1] == 1
    assert triton_launch_devs == [1]
    assert env.active == 0

    # Case 3a: CUDA FakeTensors under make_fx(..., tracing_mode="fake") skip capture query and torch.cuda.device.
    from torch.fx.experimental.proxy_tensor import make_fx

    env.capture_queries.clear()
    env.events.clear()
    with FakeTensorMode():
        fake_gbi_dev0 = torch.zeros((2, 4), dtype=torch.int32, device="cuda:0")
        fake_rank_dev0 = torch.zeros((1,), dtype=torch.int64, device="cuda:0")
        make_fx(
            lambda gbi, r: dcp.filter_expand_dcp_blocks_tensor(gbi, r, 2, 1, block_size=16),
            tracing_mode="fake",
        )(fake_gbi_dev0, fake_rank_dev0)
    assert env.capture_queries == []
    assert env.events == []

    # Case 3b: bare FakeTensorMode on out-of-range ordinal (device_count == 1, cuda:1) skips torch.cuda.device
    # while still honoring the capture query without crashing on an invalid ordinal.
    env.capture_queries.clear()
    env.events.clear()
    env.capturing = {0: False, 1: False}
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "device_count", lambda: 1)
        with FakeTensorMode():
            fake_gbi_dev1 = torch.zeros((2, 4), dtype=torch.int32, device="cuda:1")
            fake_rank_dev1 = torch.zeros((1,), dtype=torch.int64, device="cuda:1")
            out_f, counts_f = dcp.filter_expand_dcp_blocks_tensor(fake_gbi_dev1, fake_rank_dev1, 2, 1, block_size=16)
            assert out_f.device == torch.device("cuda:1") and counts_f.device == torch.device("cuda:1")
    assert env.events == []
    assert env.capture_queries == [0]


def test_sm103_kernel_loaders_scope_capability_capture_and_prepare_to_target_ordinal(monkeypatch, tmp_path):
    from pathlib import Path

    from hyperflare_recipes.components import (
        mega_attention,
        mega_attention_kernel,
        sm103_mover_kernel,
        sm103_nvfp4_csf_kernel,
        sm103_router,
        sm103_router_kernel,
        sm103_swizzle_kernel,
    )
    from hyperflare_recipes.recipes.inkling2_parallax import sm103_dspark_kernel

    target_dev = torch.device("cuda:1")
    # Heterogeneous capabilities (cuda:0 is SM120, cuda:1 is SM103) ensure bare
    # get_device_capability() on ambient cuda:0 fails immediately.
    env = _MultiOrdinalCudaEnv(
        monkeypatch,
        capabilities={0: (12, 0), 1: (10, 3)},
        capturing={0: False, 1: True},
    )

    # 1. mega_attention_kernel + mega_attention._State
    with pytest.raises(ValueError, match="SM103 device"):
        mega_attention_kernel.initialize(tmp_path, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="SM103 device"):
        mega_attention_kernel.initialize(tmp_path, device=torch.device("cuda", 0))
    with pytest.raises(KeyError):
        mega_attention_kernel.initialize(tmp_path, device=torch.device("cuda", 99))
    with pytest.raises(RuntimeError, match="prepared before CUDA graph capture"):
        mega_attention_kernel.initialize(tmp_path, device=target_dev)
    assert env.capture_queries[-1] == 1 and env.active == 0

    env.capturing = {0: True, 1: False}
    attn_ops: list[tuple[str, int]] = []
    decode_max_ctas: list[int] = []

    class _FakeAttnMod:
        def set_num_sms(self, n: int) -> None:
            attn_ops.append((f"set_num_sms:{n}", env.active))

        def w1_attn_prepare(self) -> None:
            attn_ops.append(("w1_attn_prepare", env.active))

        def get_num_sms(self) -> int:
            attn_ops.append(("get_num_sms", env.active))
            return 160 if env.active == 0 else 48

        def w1_attn_decode(self, *args) -> None:
            decode_max_ctas.append(args[21])

    fake_attn_mod = _FakeAttnMod()
    monkeypatch.setattr(mega_attention_kernel, "_build", lambda _p: fake_attn_mod)
    assert mega_attention_kernel.prepare(tmp_path, num_sms=64, device=target_dev) is fake_attn_mod
    assert env.capture_queries[-1] == 1
    assert attn_ops == [("set_num_sms:64", 1), ("w1_attn_prepare", 1)]
    assert env.active == 0

    # _State forwards device=device directly to prepare() so non-CUDA / non-SM103 / out-of-range fail closed.
    q_attn = mega_attention.MegaAttentionQuery(rows=8, mode=-1, nsub=0, scale_log2=0.125, max_ctas=120)
    with pytest.raises(ValueError, match="SM103 device"):
        mega_attention._State(q_attn, tmp_path, prepare_num_sms=48, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="SM103 device"):
        mega_attention._State(q_attn, tmp_path, prepare_num_sms=48, device=torch.device("cuda", 0))
    with pytest.raises(KeyError):
        mega_attention._State(q_attn, tmp_path, prepare_num_sms=48, device=torch.device("cuda", 99))

    attn_ops.clear()
    state = mega_attention._State(q_attn, tmp_path, prepare_num_sms=48, device=target_dev)
    assert state.library is fake_attn_mod
    assert attn_ops == [("set_num_sms:48", 1), ("w1_attn_prepare", 1)]
    assert env.active == 0

    # _State.run scopes get_num_sms() to query.device (cuda:1 -> 48, not ambient cuda:0 -> 160).
    attn_ops.clear()
    q_tok = _FakeCudaTensor((8, 64, 512), torch.bfloat16, device=target_dev)
    state.run((q_tok, None, None, None, None, None, None, None, None, None), None, None, (None, None, None, None))
    assert attn_ops == [("get_num_sms", 1)]
    assert decode_max_ctas == [48]
    assert env.active == 0

    # 2. sm103_router_kernel + sm103_router._PreparedSM103Router
    env.capturing = {0: False, 1: True}
    with pytest.raises(ValueError, match="SM103 device"):
        sm103_router_kernel.initialize(tmp_path, device=torch.device("cpu"))
    with pytest.raises(RuntimeError, match="prepared before CUDA graph capture"):
        sm103_router_kernel.initialize(tmp_path, device=target_dev)
    assert env.capture_queries[-1] == 1 and env.active == 0

    env.capturing = {0: True, 1: False}
    router_ops: list[tuple[str, int]] = []

    class _FakeRouterMod:
        def sm103_router_prepare(self) -> None:
            router_ops.append(("sm103_router_prepare", env.active))

    fake_router_mod = _FakeRouterMod()
    monkeypatch.setattr(sm103_router_kernel, "_build", lambda _p: fake_router_mod)
    q_router = sm103_router.SM103RouterQuery(rows=8, experts=384, hidden=5120, top_k=6)
    prepared_router = sm103_router._PreparedSM103Router(q_router, tmp_path, device=target_dev)
    assert prepared_router.library is fake_router_mod
    assert env.capture_queries[-1] == 1
    assert router_ops == [("sm103_router_prepare", 1)]
    assert env.active == 0

    # 3. sm103_swizzle_kernel
    monkeypatch.setattr(sm103_swizzle_kernel, "_LOADED_MODULE", None)
    env.capturing = {0: False, 1: True}
    with pytest.raises(ValueError, match="SM103 device"):
        sm103_swizzle_kernel.initialize(tmp_path, device=torch.device("cpu"))
    with pytest.raises(RuntimeError, match="prepared before CUDA graph capture"):
        sm103_swizzle_kernel.prepare(tmp_path, device=target_dev)
    assert env.capture_queries[-1] == 1 and env.active == 0

    env.capturing = {0: True, 1: False}
    fake_swizzle_mod = object()
    monkeypatch.setattr(sm103_swizzle_kernel, "_build", lambda _p: fake_swizzle_mod)
    assert sm103_swizzle_kernel.prepare(tmp_path, device=target_dev) is fake_swizzle_mod
    assert env.capture_queries[-1] == 1 and env.active == 0

    # 4. Cached extension loaders: sm103_mover_kernel, sm103_nvfp4_csf_kernel, sm103_dspark_kernel
    for mod in (sm103_mover_kernel, sm103_nvfp4_csf_kernel, sm103_dspark_kernel):
        monkeypatch.setattr(mod, "_LOADED_MODULES", {})
        builds: list[Path] = []
        sentinel_mod = object()

        def _fake_build(p: Path, _builds=builds, _mod=sentinel_mod):
            _builds.append(p)
            return _mod

        monkeypatch.setattr(mod, "_build", _fake_build)

        # Reject non-CUDA, non-SM103 (cuda:0 is SM120), and out-of-range ordinals on cold load.
        with pytest.raises(ValueError, match="SM103 device"):
            mod.prepare(tmp_path, device=torch.device("cpu"))
        with pytest.raises(ValueError, match="SM103 device"):
            mod.prepare(tmp_path, device=torch.device("cuda", 0))
        with pytest.raises(KeyError):
            mod.prepare(tmp_path, device=torch.device("cuda", 99))
        assert builds == []

        # Target cuda:1 capturing while ambient cuda:0 idle -> fails closed on cold build.
        env.capturing = {0: False, 1: True}
        with pytest.raises(RuntimeError, match="compiled before capture"):
            mod.prepare(tmp_path, device=target_dev)
        assert env.capture_queries[-1] == 1 and env.active == 0
        assert builds == []

        # Ambient cuda:0 capturing while target cuda:1 idle -> builds & caches cleanly.
        env.capturing = {0: True, 1: False}
        assert mod.prepare(tmp_path, device=target_dev) is sentinel_mod
        assert env.capture_queries[-1] == 1 and env.active == 0
        assert len(builds) == 1

        # Warm cache hit during cuda:1 capture returns cached extension without re-building or raising.
        env.capturing = {0: False, 1: True}
        assert mod.prepare(tmp_path, device=target_dev) is sentinel_mod
        assert len(builds) == 1

    # 5. Caller forwarding: megamoe_staging._start_worker and reference_engram._publish_engram_split4
    # forward the CUDA operand's device to sm103_mover_kernel / sm103_swizzle_kernel.
    from hyperflare_recipes.components import megamoe_staging
    from hyperflare_recipes.recipes.deepseek41 import reference_engram

    seen_mover_devices: list[object] = []
    seen_swizzle_devices: list[object] = []
    monkeypatch.setattr(
        sm103_mover_kernel,
        "prepare",
        lambda _cache, device=None: (
            seen_mover_devices.append(device),
            SimpleNamespace(launch_stage_request=lambda *_a: None),
        )[1],
    )
    monkeypatch.setattr(
        sm103_swizzle_kernel,
        "prepare",
        lambda _cache=None, device=None: (
            seen_swizzle_devices.append(device),
            SimpleNamespace(launch_publish_engram_split4=lambda *_a: None),
        )[1],
    )
    fake_t = _FakeCudaTensor((4,), torch.int32, device=target_dev)
    megamoe_staging._start_worker._init_fn(
        fake_t, [fake_t, fake_t, fake_t, fake_t], fake_t, fake_t, fake_t, 0, 4, 1, str(tmp_path), 0
    )
    reference_engram._publish_engram_split4._init_fn(
        fake_t, fake_t, fake_t, fake_t, fake_t, fake_t, fake_t, fake_t, fake_t, fake_t, fake_t, fake_t, 0, 0
    )
    assert seen_mover_devices == [target_dev]
    assert seen_swizzle_devices == [target_dev]


def test_sm103_router_workspace_rejects_non_cuda_device(monkeypatch):
    from hyperflare_recipes.components import sm103_router

    def _boom(_dev):
        raise AssertionError("torch.cuda.device must not be entered for non-CUDA devices")

    monkeypatch.setattr(torch.cuda, "device", _boom)
    with pytest.raises(ValueError, match="CUDA device"):
        sm103_router.SM103RouterWorkspace(device="cpu")


def test_sm103_router_run_cuda_guard_and_device_parity_host_harness(tmp_path):
    """Compile sm103_router_run host dispatch verbatim and verify CUDAGuard and symmetric operand parity."""
    from pathlib import Path
    import shutil
    import subprocess

    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable for sm103_router host harness")

    repo_root = Path(__file__).resolve().parents[2]
    cu_path = repo_root / "hyperflare_recipes/components/sm103_router_kernel/csrc/sm103_router.cu"
    src = cu_path.read_text(encoding="utf-8")
    start = src.index("void sm103_router_run(")
    end = src.index("}  // namespace", start)
    snippet = src[start:end]

    harness = f"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

struct __nv_bfloat16 {{ uint16_t raw; }};
using cudaStream_t = void*;

static int g_active_dev = 0;
static std::vector<std::tuple<int, uintptr_t>> g_launches;

namespace c10 {{
template <typename T>
using optional = std::optional<T>;
inline constexpr std::nullopt_t nullopt = std::nullopt;
struct Device {{
    bool cuda;
    int idx;
    bool operator==(const Device& o) const {{ return cuda == o.cuda && idx == o.idx; }}
    int index() const {{ return idx; }}
}};
static std::ostream& operator<<(std::ostream& os, const Device& d) {{
    return os << (d.cuda ? "cuda:" : "cpu:") << d.idx;
}}
namespace cuda {{
struct CUDAGuard {{
    int prev;
    explicit CUDAGuard(Device d) : prev(g_active_dev) {{
        if (!d.cuda) throw std::logic_error("CUDAGuard requires CUDA device");
        g_active_dev = d.idx;
    }}
    ~CUDAGuard() {{ g_active_dev = prev; }}
}};
struct CUDAStream {{
    int dev;
    cudaStream_t stream() const {{ return reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(0x2000 + dev * 0x100)); }}
}};
static CUDAStream getCurrentCUDAStream(int dev = -1) {{
    return CUDAStream{{dev >= 0 ? dev : g_active_dev}};
}}
}}  // namespace cuda
}}  // namespace c10

namespace torch {{
enum ScalarType {{ kBFloat16 = 1, kFloat32 = 2, kBool = 3, kInt32 = 4, kInt64 = 5 }};
struct Tensor {{
    c10::Device dev;
    ScalarType st;
    int64_t s0;
    int64_t s1;
    int64_t n;
    bool is_cuda() const {{ return dev.cuda; }}
    c10::Device device() const {{ return dev; }}
    ScalarType scalar_type() const {{ return st; }}
    bool is_contiguous() const {{ return true; }}
    int64_t size(int d) const {{ return d == 0 ? s0 : s1; }}
    int64_t numel() const {{ return n; }}
    void* data_ptr() const {{ return reinterpret_cast<void*>(0x8000); }}
    template <typename T>
    T* data_ptr() const {{ return reinterpret_cast<T*>(0x8000); }}
}};
}}  // namespace torch

template <typename... Args>
static std::string _fmt_msg(Args&&... args) {{
    std::ostringstream oss;
    if constexpr (sizeof...(Args) > 0) {{
        (oss << ... << args);
    }}
    return oss.str();
}}
#define TORCH_CHECK(cond, ...) do {{ if (!(cond)) throw std::runtime_error(_fmt_msg(__VA_ARGS__)); }} while (0)

template <int E, int K, int TOPK, int N_TILE, int K_SPLIT, bool USE_SIGMOID>
static void dispatch_router_m(
    const __nv_bfloat16*, const __nv_bfloat16*, const float*,
    const float*, const bool*, const bool*, const int32_t*,
    float*, int64_t*, float*, int64_t*,
    int, float, uint32_t*, uint32_t*, bool, bool, cudaStream_t stream
) {{
    g_launches.push_back({{g_active_dev, reinterpret_cast<uintptr_t>(stream)}});
}}

{snippet}

template <typename F>
static void expect_throws(F&& f) {{
    bool threw = false;
    try {{
        f();
    }} catch (const std::runtime_error&) {{
        threw = true;
    }}
    assert(threw);
}}

int main() {{
    auto mk = [](bool cuda, int dev, torch::ScalarType st, int64_t s0, int64_t s1, int64_t n) {{
        return torch::Tensor{{c10::Device{{cuda, dev}}, st, s0, s1, n}};
    }};
    auto call = [&](
        c10::Device dx, c10::Device dw, c10::Device db,
        c10::Device dv, c10::Device dp, c10::Device dpb,
        c10::Device dids, c10::Device dpr,
        c10::optional<c10::Device> dib = std::nullopt,
        c10::optional<c10::Device> dim = std::nullopt,
        c10::optional<c10::Device> drt = std::nullopt,
        c10::optional<c10::Device> ddc = std::nullopt
    ) {{
        auto x = mk(dx.cuda, dx.idx, torch::kBFloat16, 4, 5120, 4 * 5120);
        auto w = mk(dw.cuda, dw.idx, torch::kBFloat16, 384, 5120, 384 * 5120);
        auto b = mk(db.cuda, db.idx, torch::kFloat32, 384, 1, 384);
        auto v = mk(dv.cuda, dv.idx, torch::kBool, 4, 1, 4);
        auto p = mk(dp.cuda, dp.idx, torch::kInt32, 384, 1, 384);
        auto pb = mk(dpb.cuda, dpb.idx, torch::kFloat32, 10, 4 * 384, 10 * 4 * 384);
        auto ids = mk(dids.cuda, dids.idx, torch::kInt64, 4, 6, 24);
        auto pr = mk(dpr.cuda, dpr.idx, torch::kFloat32, 4, 6, 24);
        c10::optional<torch::Tensor> ib = dib ? c10::optional<torch::Tensor>(mk(dib->cuda, dib->idx, torch::kFloat32, 384, 1, 384)) : std::nullopt;
        c10::optional<torch::Tensor> im = dim ? c10::optional<torch::Tensor>(mk(dim->cuda, dim->idx, torch::kBool, 4, 1, 4)) : std::nullopt;
        c10::optional<torch::Tensor> rt = drt ? c10::optional<torch::Tensor>(mk(drt->cuda, drt->idx, torch::kInt64, 4, 6, 24)) : std::nullopt;
        c10::optional<torch::Tensor> dc = ddc ? c10::optional<torch::Tensor>(mk(ddc->cuda, ddc->idx, torch::kInt32, 1, 1, 1)) : std::nullopt;
        sm103_router_run(x, w, b, ib, im, v, p, pb, ids, pr, rt, 1.0, 0, dc);
    }};

    const c10::Device d0{{true, 0}};
    const c10::Device d1{{true, 1}};
    const c10::Device cpu{{false, 0}};

    // 1. Ambient cuda:0 launching cuda:1 operands must switch CUDAGuard to cuda:1, use cuda:1 stream, and restore cuda:0.
    g_active_dev = 0;
    call(d1, d1, d1, d1, d1, d1, d1, d1, d1, d1, d1, d1);
    assert(g_active_dev == 0);
    assert(g_launches.size() == 1);
    assert(std::get<0>(g_launches[0]) == 1 && std::get<1>(g_launches[0]) == 0x2100);

    // 2. Reject CPU or mismatched-ordinal operands across every required and optional argument.
    expect_throws([&]() {{ call(cpu, d1, d1, d1, d1, d1, d1, d1); }});
    expect_throws([&]() {{ call(d1, cpu, d1, d1, d1, d1, d1, d1); }});
    expect_throws([&]() {{ call(d1, d0, d1, d1, d1, d1, d1, d1); }});
    expect_throws([&]() {{ call(d1, d1, d0, d1, d1, d1, d1, d1); }});
    expect_throws([&]() {{ call(d1, d1, d1, d0, d1, d1, d1, d1); }});
    expect_throws([&]() {{ call(d1, d1, d1, d1, d0, d1, d1, d1); }});
    expect_throws([&]() {{ call(d1, d1, d1, d1, d1, d0, d1, d1); }});
    expect_throws([&]() {{ call(d1, d1, d1, d1, d1, d1, d0, d1); }});
    expect_throws([&]() {{ call(d1, d1, d1, d1, d1, d1, d1, d0); }});
    expect_throws([&]() {{ call(d1, d1, d1, d1, d1, d1, d1, d1, d0, d1, d1, d1); }});
    expect_throws([&]() {{ call(d1, d1, d1, d1, d1, d1, d1, d1, d1, cpu, d1, d1); }});
    expect_throws([&]() {{ call(d1, d1, d1, d1, d1, d1, d1, d1, d1, d1, d0, d1); }});
    expect_throws([&]() {{ call(d1, d1, d1, d1, d1, d1, d1, d1, d1, d1, d1, cpu); }});
    assert(g_launches.size() == 1);
    assert(g_active_dev == 0);
    return 0;
}}
"""
    cpp_path = tmp_path / "sm103_router_host_harness.cpp"
    bin_path = tmp_path / "sm103_router_host_harness"
    cpp_path.write_text(harness, encoding="utf-8")
    subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(cpp_path), "-o", str(bin_path)],
        check=True,
    )
    subprocess.run([str(bin_path)], check=True)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0)[0] < 12,
    reason="requires FLARE_RUN_CUDA_TESTS=1 on SM120+ CUDA GPU",
)
def test_non_default_stream_cuda_smoke():
    """Verify scoped CuTe and Triton launches execute cleanly on a non-default CUDA stream on SM120/SM121."""
    from hyperflare_recipes.components._l2_prefetch_cute import launch_l2_prefetch_tma
    from hyperflare_recipes.recipes.deepseek41 import dcp
    from hyperflare_recipes.recipes.nemotron_parse import cute_kernels as ck

    device = torch.device("cuda:0")
    side = torch.cuda.Stream(device=device)
    with torch.cuda.stream(side):
        buf = torch.zeros((4096,), dtype=torch.uint8, device=device)
        launch_l2_prefetch_tma(buf)

        # Nemotron-Parse neck finalize smoke check on non-default stream.
        feats = torch.ones((4, 1024), dtype=torch.bfloat16, device=device) * 2.0
        summary = torch.ones((1, 1024), dtype=torch.bfloat16, device=device) * 5.0
        num_features = torch.tensor([3], dtype=torch.int32, device=device)
        out = torch.full((5, 1024), -1.0, dtype=torch.bfloat16, device=device)
        ck.cute_radio_neck_finalize(feats, summary, num_features, out)

        # DeepSeek-4.1 DCP filter/expand compaction on non-default stream.
        gbi = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
        expanded, counts = dcp.filter_expand_dcp_blocks_tensor(gbi, 0, 2, 1, block_size=16)

    side.synchronize()
    assert torch.equal(out[:2], feats[:2])
    assert torch.equal(out[2:3], summary)
    assert torch.equal(out[3:], torch.zeros((2, 1024), dtype=torch.bfloat16, device=device))
    assert int(counts.item()) == 32
    assert torch.equal(expanded[0, :32], torch.arange(32, dtype=torch.int32, device=device))
