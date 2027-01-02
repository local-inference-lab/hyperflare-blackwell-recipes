# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU multi-ordinal CUDA device-scoping and tracing tests for Kimi K3 and K3.1 Triton wrappers."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.recipes.kimi3 import attention as kimi3_attention
from hyperflare_recipes.recipes.kimi3 import dcp as kimi3_dcp
from hyperflare_recipes.recipes.kimi3 import dspark as kimi3_dspark
from hyperflare_recipes.recipes.kimi3 import pointwise as kimi3_pointwise
from hyperflare_recipes.recipes.kimi3 import residual as kimi3_residual
from hyperflare_recipes.recipes.kimi31 import dcp as kimi31_dcp
from hyperflare_recipes.recipes.kimi31 import dflash as kimi31_dflash
from hyperflare_recipes.recipes.kimi31 import query_selection as kimi31_query_selection
from hyperflare_recipes.recipes.kimi31 import selection_tuning as kimi31_selection_tuning
from hyperflare_recipes.recipes.kimi31 import slot_tuning as kimi31_slot_tuning
from hyperflare_recipes.recipes.kimi31 import steering as kimi31_steering


class _FakeCudaTensor:
    """Minimal CUDA-like tensor descriptor usable on CPU-only hosts without CUDA init."""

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

    def unsqueeze(self, dim: int):
        if dim < 0:
            dim += self.ndim + 1
        shape = list(self.shape)
        shape.insert(dim, 1)
        return _FakeCudaTensor(tuple(shape), self.dtype, device=self.device, contiguous=self._contiguous)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeCudaTensor(tuple(shape), self.dtype, device=self.device, contiguous=self._contiguous)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeCudaTensor(tuple(shape), self.dtype, device=self.device, contiguous=self._contiguous)

    def expand(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        resolved = tuple(self.shape[i] if d == -1 else d for i, d in enumerate(shape))
        return _FakeCudaTensor(resolved, self.dtype, device=self.device, contiguous=False)

    def __getitem__(self, item):
        if isinstance(item, tuple) and len(item) == 2 and item[0] == slice(None) and item[1] is None:
            return _FakeCudaTensor((self.shape[0], 1, *self.shape[1:]), self.dtype, device=self.device)
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            length = max(0, (stop - start + (step - 1)) // step)
            return _FakeCudaTensor((length, *self.shape[1:]), self.dtype, device=self.device)
        if isinstance(item, int):
            return _FakeCudaTensor(self.shape[1:], self.dtype, device=self.device)
        raise NotImplementedError(item)

    def copy_(self, _other):
        return self


class _MultiOrdinalCudaEnv:
    """Simulated two-GPU environment tracking active CUDA device at every kernel launch."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, initial_device: int = 0):
        self.active = initial_device
        self.events: list[tuple[str, int]] = []
        self.launch_devices: list[int] = []

        @contextmanager
        def _device_ctx(dev):
            parsed = torch.device("cuda", dev) if isinstance(dev, int) else torch.device(dev)
            idx = self.active if parsed.index is None else int(parsed.index)
            prev = self.active
            self.active = idx
            self.events.append(("enter", idx))
            try:
                yield
            finally:
                self.active = prev
                self.events.append(("exit", idx))

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _device_ctx)

    def wrap_triton_stub(self):
        env = self

        def _wrap(_kernel):
            class _Launcher:
                def __getitem__(self, _grid):
                    def _call(*_args, **_kwargs):
                        env.launch_devices.append(env.active)

                    return _call

            return _Launcher()

        return _wrap

    def raw_kernel_stub(self):
        env = self

        class _Kernel:
            def __getitem__(self, _grid):
                def _call(*_args, **_kwargs):
                    env.launch_devices.append(env.active)

                return _call

        return _Kernel()


def _patch_fake_allocators(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *, dtype=torch.float32, device="cpu": _FakeCudaTensor(shape, dtype, device=device),
    )
    monkeypatch.setattr(
        torch,
        "empty_like",
        lambda t, **kw: _FakeCudaTensor(
            t.shape, kw.get("dtype", t.dtype), device=kw.get("device", t.device)
        ),
    )


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_kimi3_pointwise_and_attention_scope_launches_and_reject_mismatch(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    _patch_fake_allocators(monkeypatch)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    dev = f"cuda:{target}"
    other = f"cuda:{ambient}"

    x2 = _FakeCudaTensor((4, 128), torch.bfloat16, device=dev)
    out = _FakeCudaTensor((4, 64), torch.bfloat16, device=dev)
    w64 = _FakeCudaTensor((64,), torch.bfloat16, device=dev)
    begin = _FakeCudaTensor((1,), torch.int32, device=dev)
    x64 = _FakeCudaTensor((4, 64), torch.bfloat16, device=dev)

    kimi3_pointwise.situ(x2, out)
    kimi3_pointwise.rms_norm_columns(x2, w64, out, 1e-6, begin=begin)
    kimi3_pointwise.rms_norm_rows(x64, out, 1e-6)
    kimi3_pointwise.scale_columns(x64, w64, out)
    kimi3_pointwise.sigmoid_gate(x64, out)

    gathered = _FakeCudaTensor((4, 2, 1056), torch.bfloat16, device=dev)
    q_w = _FakeCudaTensor((1536,), torch.bfloat16, device=dev)
    kv_w = _FakeCudaTensor((512,), torch.bfloat16, device=dev)
    q_out = _FakeCudaTensor((4, 1536), torch.bfloat16, device=dev)
    lat_out = _FakeCudaTensor((4, 576), torch.bfloat16, device=dev)
    kimi3_pointwise.unpack_and_rms_norm_qkv(gathered, 768, 288, q_w, kv_w, q_out, lat_out, 1e-6)

    absorbed = _FakeCudaTensor((4, 2, 576), torch.bfloat16, device=dev)
    rope = _FakeCudaTensor((4, 2, 64), torch.bfloat16, device=dev)
    kimi3_attention.quantize_absorbed_with_rope(absorbed, rope)

    assert env.launch_devices == [target] * 7
    assert env.active == ambient

    env.launch_devices.clear()
    with pytest.raises(ValueError, match="requires all operands on"):
        kimi3_pointwise.situ(x2, _FakeCudaTensor((4, 64), torch.bfloat16, device=other))
    with pytest.raises(ValueError, match="requires all operands on"):
        kimi3_pointwise.rms_norm_columns(
            x2, w64, out, 1e-6, begin=_FakeCudaTensor((1,), torch.int32, device=other)
        )
    with pytest.raises(ValueError, match="requires all operands on"):
        kimi3_pointwise.rms_norm_rows(x64, _FakeCudaTensor((4, 64), torch.bfloat16, device=other), 1e-6)
    with pytest.raises(ValueError, match="requires all operands on"):
        kimi3_pointwise.scale_columns(x64, _FakeCudaTensor((64,), torch.bfloat16, device=other), out)
    with pytest.raises(ValueError, match="requires all operands on"):
        kimi3_pointwise.sigmoid_gate(x64, _FakeCudaTensor((4, 64), torch.bfloat16, device=other))
    with pytest.raises(ValueError, match="requires all operands on"):
        kimi3_pointwise.unpack_and_rms_norm_qkv(
            gathered, 768, 288, q_w, _FakeCudaTensor((512,), torch.bfloat16, device=other), q_out, lat_out, 1e-6
        )
    with pytest.raises(ValueError, match="requires all operands on"):
        kimi3_attention.quantize_absorbed_with_rope(
            absorbed, _FakeCudaTensor((4, 2, 64), torch.bfloat16, device=other)
        )
    with pytest.raises(ValueError, match="contiguous last dim"):
        kimi3_attention.quantize_absorbed_with_rope(
            _FakeCudaTensor((4, 2, 256), torch.bfloat16, device=dev), rope
        )
    assert env.launch_devices == []


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_kimi3_residual_and_dcp_scope_launches_and_reject_mismatch(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    _patch_fake_allocators(monkeypatch)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    monkeypatch.setattr(kimi3_dcp, "_pull_context", env.raw_kernel_stub())
    monkeypatch.setattr(kimi3_dcp, "_write_records", env.raw_kernel_stub())
    dev = f"cuda:{target}"
    other = f"cuda:{ambient}"

    prefix = _FakeCudaTensor((4, 128), torch.bfloat16, device=dev)
    blocks = _FakeCudaTensor((4, 2, 128), torch.bfloat16, device=dev)
    output = _FakeCudaTensor((4, 128), torch.bfloat16, device=dev)
    delta = _FakeCudaTensor((4, 128), torch.bfloat16, device=dev)
    score = _FakeCudaTensor((128,), torch.float32, device=dev)
    norm = _FakeCudaTensor((128,), torch.bfloat16, device=dev)
    stream = kimi3_residual.ResidualStream(prefix, blocks, output)
    stream.mix(delta, kimi3_residual.ADD, sources=1, write=1, score=score, norm=norm, eps=1e-6, output_eps=1e-6)

    addresses = _FakeCudaTensor((2,), torch.int64, device=dev)
    table = _FakeCudaTensor((4,), torch.int32, device=dev)
    window = _FakeCudaTensor((2,), torch.int64, device=dev)
    slab = _FakeCudaTensor((32, 144), torch.int32, device=dev)
    shards = SimpleNamespace(world=2, index=_FakeCudaTensor((1,), torch.int64, device=dev))
    kimi3_dcp.pull_context(addresses, table, window, slab, shards)

    latent = _FakeCudaTensor((4, 576), torch.bfloat16, device=dev)
    indices = _FakeCudaTensor((4,), torch.int64, device=dev)
    pages = _FakeCudaTensor((2, 128, 576), torch.float8_e4m3fn, device=dev)
    kimi3_dcp.write_records(latent, indices, pages)

    assert env.launch_devices == [target, target, target]
    assert env.active == ambient

    env.launch_devices.clear()
    with pytest.raises(ValueError, match="requires all operands on"):
        stream.mix(
            _FakeCudaTensor((4, 128), torch.bfloat16, device=other),
            kimi3_residual.ADD,
            sources=1,
            write=1,
            score=score,
            norm=norm,
            eps=1e-6,
            output_eps=1e-6,
        )
    with pytest.raises(ValueError, match="requires all operands on"):
        kimi3_dcp.pull_context(
            addresses, table, _FakeCudaTensor((2,), torch.int64, device=other), slab, shards
        )
    with pytest.raises(ValueError, match="requires all operands on"):
        kimi3_dcp.write_records(latent, _FakeCudaTensor((4,), torch.int64, device=other), pages)
    assert env.launch_devices == []


@pytest.mark.parametrize("mode", [kimi3_residual.REPLACE, kimi3_residual.ADD])
@pytest.mark.parametrize("mismatch", ["delta", "score"])
def test_kimi3_residual_mix_steered_post_mlp_rejects_mismatch_before_mutating_prefix(
    monkeypatch, mode, mismatch
):
    """ResidualStream.mix validates all operands before steer_residual or self.prefix.copy_ runs."""
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=0)
    _patch_fake_allocators(monkeypatch)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    steer_calls: list[object] = []
    copy_calls: list[object] = []

    def _forbid_steer(*args, **kwargs):
        steer_calls.append((args, kwargs))
        return args[0], None

    monkeypatch.setattr(kimi31_steering, "steer_residual", _forbid_steer)

    class _TrackingFakeTensor(_FakeCudaTensor):
        def copy_(self, src):
            copy_calls.append(src)
            return self

        def float(self):
            return self

        def to(self, *_args, **_kwargs):
            return self

        def __add__(self, _other):
            return self

    prefix = _TrackingFakeTensor((4, 128), torch.bfloat16, device="cuda:1")
    blocks = _FakeCudaTensor((4, 2, 128), torch.bfloat16, device="cuda:1")
    output = _FakeCudaTensor((4, 128), torch.bfloat16, device="cuda:1")
    delta = _TrackingFakeTensor(
        (4, 128), torch.bfloat16, device="cuda:0" if mismatch == "delta" else "cuda:1"
    )
    score = _FakeCudaTensor(
        (128,), torch.float32, device="cuda:0" if mismatch == "score" else "cuda:1"
    )
    norm = _FakeCudaTensor((128,), torch.bfloat16, device="cuda:1")
    token_scale = _FakeCudaTensor((4, 1), torch.float32, device="cuda:1")
    stream = kimi3_residual.ResidualStream(prefix, blocks, output)

    with pytest.raises(ValueError, match="requires all operands on"):
        stream.mix(
            delta,
            mode,
            sources=1,
            write=1,
            score=score,
            norm=norm,
            eps=1e-6,
            output_eps=1e-6,
            steering=object(),
            token_scale=token_scale,
            read_site="post_mlp_residual",
        )
    assert steer_calls == []
    assert copy_calls == []
    assert env.launch_devices == []


@pytest.mark.parametrize("mismatch", ["token_scale", "gate_state", "basis", "strength", "read_basis", "gate_probe"])
def test_kimi3_residual_mix_steered_post_attn_res_rejects_steering_mismatch_before_mutating(
    monkeypatch, mismatch
):
    """Default post_attn_res_mix path must reject cross-device steering operands before _mix mutates prefix/blocks/output."""
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=0)
    _patch_fake_allocators(monkeypatch)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    steer_calls: list[object] = []

    def _forbid_steer(*args, **kwargs):
        steer_calls.append((args, kwargs))
        return args[0], None

    monkeypatch.setattr(kimi31_steering, "steer_attnres_mixture", _forbid_steer)

    def _dev(name: str) -> str:
        return "cuda:0" if mismatch == name else "cuda:1"

    prefix = _FakeCudaTensor((4, 128), torch.bfloat16, device="cuda:1")
    blocks = _FakeCudaTensor((4, 2, 128), torch.bfloat16, device="cuda:1")
    output = _FakeCudaTensor((4, 128), torch.bfloat16, device="cuda:1")
    delta = _FakeCudaTensor((4, 128), torch.bfloat16, device="cuda:1")
    score = _FakeCudaTensor((128,), torch.float32, device="cuda:1")
    norm = _FakeCudaTensor((128,), torch.bfloat16, device="cuda:1")
    token_scale = _FakeCudaTensor((4, 1), torch.float32, device=_dev("token_scale"))
    gate_state = _FakeCudaTensor((4, 1), torch.float32, device=_dev("gate_state"))
    steering = SimpleNamespace(
        basis=_FakeCudaTensor((128, 4), torch.bfloat16, device=_dev("basis")),
        strength=_FakeCudaTensor((1,), torch.float32, device=_dev("strength")),
        read_basis=_FakeCudaTensor((128, 4), torch.bfloat16, device=_dev("read_basis")),
        gate_probe=_FakeCudaTensor((128,), torch.bfloat16, device=_dev("gate_probe")),
    )
    stream = kimi3_residual.ResidualStream(prefix, blocks, output)

    with pytest.raises(ValueError, match="requires all operands on"):
        stream.mix(
            delta,
            kimi3_residual.REPLACE,
            sources=1,
            write=1,
            score=score,
            norm=norm,
            eps=1e-6,
            output_eps=1e-6,
            steering=steering,
            token_scale=token_scale,
            gate_state=gate_state,
            read_site="post_attn_res_mix",
        )
    assert steer_calls == []
    assert env.launch_devices == []


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_kimi3_dspark_scopes_context_and_attention_launches(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    _patch_fake_allocators(monkeypatch)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    dev = f"cuda:{target}"
    other = f"cuda:{ambient}"

    # 1. PreparedContext.__call__ fused context layer write
    ctx = object.__new__(kimi3_dspark.PreparedContext)
    ctx.window = 16
    ctx.eps = 1e-6
    ctx.kv_heads = 1
    ctx.head_dim = 64
    ctx.hidden_norm = _FakeCudaTensor((64,), torch.bfloat16, device=dev)
    ctx.inverse = _FakeCudaTensor((32,), torch.float32, device=dev)
    ctx.project = lambda x: x
    ctx.gather = lambda x: x
    kv_buf = _FakeCudaTensor((2, 256), torch.bfloat16, device=dev)
    ctx.project_kv = lambda _x: kv_buf
    k_norm = _FakeCudaTensor((64,), torch.bfloat16, device=dev)
    k_cache = _FakeCudaTensor((2, 16, 1, 64), torch.bfloat16, device=dev)
    v_cache = _FakeCudaTensor((2, 16, 1, 64), torch.bfloat16, device=dev)
    ctx.fused_stages = [(k_norm, k_cache, v_cache)]
    ctx.use_fused_context = True

    aux = _FakeCudaTensor((2, 64), torch.bfloat16, device=dev)
    counts = _FakeCudaTensor((2,), torch.int32, device=dev)
    meta = SimpleNamespace(
        positions=_FakeCudaTensor((2,), torch.int64, device=dev),
        starts=_FakeCudaTensor((2,), torch.int64, device=dev),
        requests=_FakeCudaTensor((2,), torch.int64, device=dev),
        state_rows=_FakeCudaTensor((2,), torch.int64, device=dev),
    )
    ctx(aux, counts, meta)
    # 1 rms_norm_columns + 1 _draft_context_layer_write
    assert env.launch_devices == [target, target]
    assert env.active == ambient

    env.launch_devices.clear()
    ctx.fused_stages = [(k_norm, k_cache, _FakeCudaTensor((2, 16, 1, 64), torch.bfloat16, device=other))]
    with pytest.raises(ValueError, match="requires all operands on"):
        ctx(aux, counts, meta)
    # rms_norm_columns runs first, then fused context write fails closed before launching _draft_context_layer_write.
    assert env.launch_devices == [target]

    # 2. DraftAttention.forward fused qkv_prep + stage_kv_windows (+ unpad when PADDED_HEAD != 64)
    env.launch_devices.clear()
    attn = object.__new__(kimi3_dspark.DraftAttention)
    torch.nn.Module.__init__(attn)
    attn.query_shape = (2, 2, 64)
    attn.key_shape = (2, 1, 64)
    attn.window_shape = (2, 128, 1, 64)
    attn.head_dim = 64
    attn.query_scale = 1.0
    attn.eps = 1e-6
    attn.window = 16
    attn.q_norm_weight = _FakeCudaTensor((64,), torch.bfloat16, device=dev)
    attn.k_norm_weight = _FakeCudaTensor((64,), torch.bfloat16, device=dev)
    attn.inverse = _FakeCudaTensor((32,), torch.float32, device=dev)
    attn.key_cache = k_cache
    attn.value_cache = v_cache
    qkv_out = _FakeCudaTensor((2, 256), torch.bfloat16, device=dev)
    attn.qkv = lambda _x: qkv_out
    attn.attention = lambda q, **_kw: _FakeCudaTensor(q.shape, torch.bfloat16, device=dev)
    attn.output = lambda x: x
    attn.reduce = lambda x: x

    da_meta = SimpleNamespace(
        positions=_FakeCudaTensor((2,), torch.int64, device=dev),
        starts=_FakeCudaTensor((2,), torch.int64, device=dev),
        lengths=_FakeCudaTensor((2,), torch.int32, device=dev),
        state_rows=_FakeCudaTensor((2,), torch.int64, device=dev),
        query_start_loc=_FakeCudaTensor((3,), torch.int32, device=dev),
    )
    attn(aux, metadata=da_meta)
    assert env.launch_devices == [target, target]
    assert env.active == ambient

    env.launch_devices.clear()
    attn.value_cache = _FakeCudaTensor((2, 16, 1, 64), torch.bfloat16, device=other)
    with pytest.raises(ValueError, match="requires all operands on"):
        attn(aux, metadata=da_meta)
    assert env.launch_devices == []


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_kimi31_dcp_dflash_query_selection_and_steering_scope_launches(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    _patch_fake_allocators(monkeypatch)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    dev = f"cuda:{target}"
    other = f"cuda:{ambient}"

    # 1. kimi31.dcp.selection_slots
    selected = _FakeCudaTensor((2, 2048), torch.int32, device=dev)
    positions = _FakeCudaTensor((2,), torch.int64, device=dev)
    tables = _FakeCudaTensor((2, 8), torch.int32, device=dev)
    owners = _FakeCudaTensor((2, 2048), torch.int32, device=dev)
    slots = _FakeCudaTensor((2, 2048), torch.int32, device=dev)
    counts = _FakeCudaTensor((2,), torch.int32, device=dev)
    shards = SimpleNamespace(world=4, index=_FakeCudaTensor((1,), torch.int64, device=dev))
    kimi31_dcp.selection_slots(selected, positions, tables, owners, slots, counts, shards, 16, local=True)

    # 2. kimi31.dflash.YarnRotary.apply
    rotary = object.__new__(kimi31_dflash.YarnRotary)
    rotary.inverse = _FakeCudaTensor((32,), torch.float32, device=dev)
    rotary.scale = 1.0
    rotary.apply(_FakeCudaTensor((2, 4, 64), torch.bfloat16, device=dev), positions)

    # 3. kimi31.query_selection.PreparedQuerySelection.run_local
    monkeypatch.setattr(kimi31_query_selection, "global_index_pages", lambda *_a, **_kw: None)
    qs = object.__new__(kimi31_query_selection.PreparedQuerySelection)
    qs.page_columns = 4
    qs.columns = _FakeCudaTensor((4,), torch.int32, device=dev)
    qs.shards = shards
    qs.cache_pages = 8
    qs.local_rows = 2
    qs.rows = 4
    qs.indexers = {2: (lambda q, _w, _p, _l, cache=None: _FakeCudaTensor((2, 2048), torch.int32, device=dev), None, None)}
    qs_meta = SimpleNamespace(
        page_table=_FakeCudaTensor((1, 4), torch.int32, device=dev),
        positions=_FakeCudaTensor((4,), torch.int64, device=dev),
    )
    qs.run_local(
        _FakeCudaTensor((4, 4096), torch.bfloat16, device=dev),
        _FakeCudaTensor((4, 32), torch.bfloat16, device=dev),
        qs_meta,
        _FakeCudaTensor((4, 64 * 132), torch.uint8, device=dev),
    )

    # 4. kimi31.steering.steer_attnres_mixture
    raw_mixed = _FakeCudaTensor((2, 128), torch.bfloat16, device=dev)
    unsteered = _FakeCudaTensor((2, 128), torch.bfloat16, device=dev)
    norm_w = _FakeCudaTensor((128,), torch.bfloat16, device=dev)
    basis = _FakeCudaTensor((1, 128), torch.float32, device=dev)
    token_scale = _FakeCudaTensor((2,), torch.float32, device=dev)
    layer_steering = kimi31_steering.Kimi31LayerSteering(basis=basis, strength=1.0)
    kimi31_steering.steer_attnres_mixture(
        raw_mixed,
        unsteered,
        norm_w,
        eps=1e-6,
        output_eps=1e-6,
        steering=layer_steering,
        token_scale=token_scale,
    )

    assert env.launch_devices == [target, target, target, target]
    assert env.active == ambient

    env.launch_devices.clear()
    with pytest.raises(ValueError, match="requires all operands on"):
        kimi31_dcp.selection_slots(
            selected,
            positions,
            tables,
            owners,
            slots,
            _FakeCudaTensor((2,), torch.int32, device=other),
            shards,
            16,
            local=True,
        )
    with pytest.raises(ValueError, match="requires all operands on"):
        rotary.apply(
            _FakeCudaTensor((2, 4, 64), torch.bfloat16, device=dev),
            _FakeCudaTensor((2,), torch.int64, device=other),
        )
    with pytest.raises(ValueError, match="requires all operands on"):
        qs.run_local(
            _FakeCudaTensor((4, 4096), torch.bfloat16, device=dev),
            _FakeCudaTensor((4, 32), torch.bfloat16, device=other),
            qs_meta,
            _FakeCudaTensor((4, 64 * 132), torch.uint8, device=dev),
        )
    assert env.launch_devices == []

    # selection_slots with world == 1 (shards.index is None) must reject local=True and succeed for local=False.
    shards_w1 = SimpleNamespace(world=1, index=None)
    with pytest.raises(ValueError, match="local selection_slots requires shards.index"):
        kimi31_dcp.selection_slots(selected, positions, tables, owners, slots, counts, shards_w1, 16, local=True)
    env.launch_devices.clear()
    kimi31_dcp.selection_slots(selected, positions, tables, owners, slots, counts, shards_w1, 16, local=False)
    assert env.launch_devices == [target]
    assert env.active == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_kimi31_tuning_scopes_graph_pool_handle_and_empty_cache(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    empty_cache_devices: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_devices.append(env.active))
    dev = f"cuda:{target}"

    ctx = SimpleNamespace(
        shards=SimpleNamespace(index=_FakeCudaTensor((1,), torch.int64, device=dev)),
        coordinator=SimpleNamespace(),
    )
    tuner = kimi31_selection_tuning.CandidateSelectionTuning(ctx, None)
    tuner.selections = {4: [object()]}
    monkeypatch.setattr(tuner, "_tune_selections", lambda _session: [{"rows": 4}])
    assert tuner.tune(object()) == [{"rows": 4}]
    assert empty_cache_devices == [target, target]
    assert env.active == ambient

    empty_cache_devices.clear()
    tuner_slots = kimi31_selection_tuning.CandidateSelectionTuning(ctx, None)
    tuner_slots.slot_groups = {object(): [(object(), object())]}
    monkeypatch.setattr(kimi31_slot_tuning, "_run_local_slots", lambda *_a, **_kw: [{"rows": 4}])
    assert kimi31_slot_tuning.tune_local_slots(tuner_slots, object()) == [{"rows": 4}]
    assert empty_cache_devices == [target]
    assert env.active == ambient


def test_traced_and_functional_fake_paths_skip_cuda_device_switch(monkeypatch):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=0)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    monkeypatch.setattr(kimi3_dcp, "_pull_context", env.raw_kernel_stub())
    monkeypatch.setattr(kimi3_dcp, "_write_records", env.raw_kernel_stub())

    # 1. FunctionalTensor(FakeTensor) must not enter torch.cuda.device(...) across Kimi K3 / K3.1 wrappers.
    with FakeTensorMode():
        x2 = torch.empty((4, 128), dtype=torch.bfloat16, device="cuda:1")
        out = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda:1")
        w64 = torch.empty((64,), dtype=torch.bfloat16, device="cuda:1")
        x64 = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda:1")
        absorbed = torch.empty((4, 2, 576), dtype=torch.bfloat16, device="cuda:1")
        rope = torch.empty((4, 2, 64), dtype=torch.bfloat16, device="cuda:1")
        prefix = torch.empty((4, 128), dtype=torch.bfloat16, device="cuda:1")
        blocks = torch.empty((4, 2, 128), dtype=torch.bfloat16, device="cuda:1")
        res_out = torch.empty((4, 128), dtype=torch.bfloat16, device="cuda:1")
        delta = torch.empty((4, 128), dtype=torch.bfloat16, device="cuda:1")
        score = torch.empty((128,), dtype=torch.float32, device="cuda:1")
        norm = torch.empty((128,), dtype=torch.bfloat16, device="cuda:1")
        latent = torch.empty((4, 576), dtype=torch.bfloat16, device="cuda:1")
        indices = torch.empty((4,), dtype=torch.int64, device="cuda:1")
        pages = torch.empty((2, 128, 576), dtype=torch.float8_e4m3fn, device="cuda:1")
        selected = torch.empty((2, 2048), dtype=torch.int32, device="cuda:1")
        positions = torch.empty((2,), dtype=torch.int64, device="cuda:1")
        tables = torch.empty((2, 8), dtype=torch.int32, device="cuda:1")
        owners = torch.empty((2, 2048), dtype=torch.int32, device="cuda:1")
        slots = torch.empty((2, 2048), dtype=torch.int32, device="cuda:1")
        counts = torch.empty((2,), dtype=torch.int32, device="cuda:1")
        rank_idx = torch.empty((1,), dtype=torch.int64, device="cuda:1")
        rot_in = torch.empty((2, 4, 64), dtype=torch.bfloat16, device="cuda:1")
        rot_inv = torch.empty((32,), dtype=torch.float32, device="cuda:1")
        basis = torch.empty((1, 128), dtype=torch.float32, device="cuda:1")
        token_scale = torch.empty((4,), dtype=torch.float32, device="cuda:1")
        with FunctionalTensorMode():
            kimi3_pointwise.situ(FunctionalTensor.to_functional(x2), FunctionalTensor.to_functional(out))
            kimi3_pointwise.rms_norm_columns(
                FunctionalTensor.to_functional(x2),
                FunctionalTensor.to_functional(w64),
                FunctionalTensor.to_functional(out),
                1e-6,
            )
            kimi3_pointwise.sigmoid_gate(FunctionalTensor.to_functional(x64), FunctionalTensor.to_functional(out))
            kimi3_attention.quantize_absorbed_with_rope(
                FunctionalTensor.to_functional(absorbed),
                FunctionalTensor.to_functional(rope),
            )
            stream = kimi3_residual.ResidualStream(
                FunctionalTensor.to_functional(prefix),
                FunctionalTensor.to_functional(blocks),
                FunctionalTensor.to_functional(res_out),
            )
            stream.mix(
                FunctionalTensor.to_functional(delta),
                kimi3_residual.ADD,
                sources=1,
                write=1,
                score=FunctionalTensor.to_functional(score),
                norm=FunctionalTensor.to_functional(norm),
                eps=1e-6,
                output_eps=1e-6,
            )
            kimi3_dcp.write_records(
                FunctionalTensor.to_functional(latent),
                FunctionalTensor.to_functional(indices),
                FunctionalTensor.to_functional(pages),
            )
            kimi31_dcp.selection_slots(
                FunctionalTensor.to_functional(selected),
                FunctionalTensor.to_functional(positions),
                FunctionalTensor.to_functional(tables),
                FunctionalTensor.to_functional(owners),
                FunctionalTensor.to_functional(slots),
                FunctionalTensor.to_functional(counts),
                SimpleNamespace(world=4, index=FunctionalTensor.to_functional(rank_idx)),
                16,
                local=True,
            )
            rotary = object.__new__(kimi31_dflash.YarnRotary)
            rotary.inverse = FunctionalTensor.to_functional(rot_inv)
            rotary.scale = 1.0
            rotary.apply(FunctionalTensor.to_functional(rot_in), FunctionalTensor.to_functional(positions))
            kimi31_steering.steer_attnres_mixture(
                FunctionalTensor.to_functional(prefix),
                FunctionalTensor.to_functional(res_out),
                FunctionalTensor.to_functional(norm),
                eps=1e-6,
                output_eps=1e-6,
                steering=kimi31_steering.Kimi31LayerSteering(
                    basis=FunctionalTensor.to_functional(basis), strength=1.0
                ),
                token_scale=FunctionalTensor.to_functional(token_scale),
            )
    assert env.events == []

    # 2. make_fx fake tracing must not enter torch.cuda.device(...).
    def _traced(a, b, w, abs_q, r_q):
        kimi3_pointwise.situ(a, b)
        kimi3_pointwise.rms_norm_columns(a, w, b, 1e-6)
        return kimi3_attention.quantize_absorbed_with_rope(abs_q, r_q)

    with FakeTensorMode():
        a_f = torch.empty((4, 128), dtype=torch.bfloat16, device="cuda:1")
        b_f = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda:1")
        w_f = torch.empty((64,), dtype=torch.bfloat16, device="cuda:1")
        abs_f = torch.empty((4, 2, 576), dtype=torch.bfloat16, device="cuda:1")
        r_f = torch.empty((4, 2, 64), dtype=torch.bfloat16, device="cuda:1")
        make_fx(_traced, tracing_mode="fake")(a_f, b_f, w_f, abs_f, r_f)
    assert env.events == []
