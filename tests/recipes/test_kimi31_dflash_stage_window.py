# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU PTX/scoping/fallback and CUDA parity/CUDAGraph tests for kimi31.dflash.stage_latent_window."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
import triton
import triton.compiler
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.recipes.kimi31.dflash import (
    _STAGE_LATENT_POS_BLOCK,
    _stage_latent_window_kernel,
    stage_latent_window,
)


def _eager_stage_latent_window(history, latent, output, metadata):
    m, window, rows = metadata, history.shape[1], metadata.lengths.numel()
    capacity = output.shape[0] * output.shape[1] // rows
    offsets = torch.arange(capacity, device=latent.device)[None]
    prefix = m.starts[:, None].clamp(max=window)
    positions = m.starts[:, None] - prefix + offsets
    previous = history[m.state_rows[:, None], positions.remainder(window)].to(torch.bfloat16)
    indices = (m.query_start_loc[:-1, None] + offsets - prefix).clamp(0, latent.shape[0] - 1).long()
    valid = (m.lengths[:, None] > 0) & (offsets < prefix + m.lengths[:, None])
    values = torch.where((offsets < prefix)[..., None], previous, latent[indices])
    output.view(rows, capacity, 576).copy_(torch.where(valid[..., None], values, 0).float().clamp(-448.0, 448.0))


def test_stage_latent_window_sm120_ptx_evict_first_and_zero_spill():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")

    signature = {
        "HistoryI32": "*i32",
        "Latent": "*bf16",
        "Starts": "*i64",
        "Lengths": "*i32",
        "StateRows": "*i64",
        "QStartLoc": "*i32",
        "OutputI32": "*i32",
        "h_row_stride_i32": "i64",
        "h_pos_stride_i32": "i64",
        "l_row_stride": "i64",
    }
    constexprs = {
        "TOKENS": 128,
        "WINDOW": 1024,
        "CAPACITY": 1152,
        "POS_BLOCK": _STAGE_LATENT_POS_BLOCK,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 1, 6, 7, 8, 9)}
    compiled = triton.compiler.compile(
        ASTSource(fn=_stage_latent_window_kernel, signature=signature, constexprs=constexprs, attrs=attrs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 2},
    )
    assert compiled.metadata.shared == 0

    ptx = compiled.asm["ptx"]
    ef_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" in line]
    normal_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" not in line]
    ef_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" in line]
    normal_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" not in line]

    assert len(ef_loads) >= 2
    # Per-request metadata (Starts, Lengths, StateRows, QStartLoc) stays normal-cached.
    assert len(normal_loads) == 4
    # Dead zero-pad stores stream with evict_first; live Output stores stay write-back for attention.
    assert len(ef_stores) >= 2
    assert len(normal_stores) >= 2

    ptxas = Path(triton.__file__).resolve().parent / "backends/nvidia/bin/ptxas-blackwell"
    assert ptxas.is_file(), f"expected Triton bundled ptxas-blackwell at {ptxas}"
    with tempfile.NamedTemporaryFile("w", suffix=".ptx") as handle:
        handle.write(ptx)
        handle.flush()
        res = subprocess.run(
            [str(ptxas), "-v", "-arch=sm_120a", handle.name, "-o", "/dev/null"],
            capture_output=True,
            text=True,
            check=False,
        )
    assert res.returncode == 0, res.stderr
    assert "0 bytes spill stores, 0 bytes spill loads" in res.stderr


def test_stage_latent_window_fp8_round_trip_finite_identity():
    """All 254 finite E4M3 values plus +NaN (0x00..0xFE) are bit-exact under eager round-trip."""
    raw = torch.arange(255, dtype=torch.uint8)
    fp8 = raw.view(torch.float8_e4m3fn)
    round_trip = fp8.to(torch.bfloat16).float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(raw, round_trip.view(torch.uint8))


class _FakeCudaTensor:
    def __init__(self, shape, dtype, *, device="cuda:1", ptr=4096):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self._ptr = ptr
        numel = 1
        for dim in self.shape:
            numel *= dim
        self._numel = numel
        strides = []
        acc = 1
        for dim in reversed(self.shape):
            strides.append(acc)
            acc *= max(dim, 1)
        self._stride = tuple(reversed(strides))

    def stride(self, dim=None):
        return self._stride if dim is None else self._stride[dim]

    def numel(self):
        return self._numel

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return self._ptr

    def storage_offset(self):
        return 0

    def view(self, dtype):
        new_last = (self.shape[-1] * self.dtype.itemsize) // dtype.itemsize
        return _FakeCudaTensor((*self.shape[:-1], new_last), dtype, device=self.device, ptr=self._ptr)


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_stage_latent_window_scopes_cuda_device_and_rejects_mismatch(monkeypatch, ambient, target):
    active = ambient
    events: list[tuple[str, int]] = []
    launch_devices: list[int] = []

    @contextmanager
    def _device_ctx(dev):
        nonlocal active
        parsed = torch.device("cuda", dev) if isinstance(dev, int) else torch.device(dev)
        idx = active if parsed.index is None else int(parsed.index)
        prev = active
        active = idx
        events.append(("enter", idx))
        try:
            yield
        finally:
            active = prev
            events.append(("exit", idx))

    def _wrap(_kernel):
        class _Launcher:
            def __getitem__(self, _grid):
                def _call(*_args, **_kwargs):
                    launch_devices.append(active)

                return _call

        return _Launcher()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active)
    monkeypatch.setattr(torch.cuda, "device", _device_ctx)
    monkeypatch.setattr(torch.library, "wrap_triton", _wrap)

    dev = f"cuda:{target}"
    other = f"cuda:{ambient}"
    history = _FakeCudaTensor((2, 1024, 576), torch.float8_e4m3fn, device=dev)
    latent = _FakeCudaTensor((8, 576), torch.bfloat16, device=dev)
    output = _FakeCudaTensor((9, 128, 576), torch.float8_e4m3fn, device=dev)
    meta = SimpleNamespace(
        starts=_FakeCudaTensor((1,), torch.int64, device=dev),
        lengths=_FakeCudaTensor((1,), torch.int32, device=dev),
        state_rows=_FakeCudaTensor((1,), torch.int64, device=dev),
        query_start_loc=_FakeCudaTensor((2,), torch.int32, device=dev),
    )

    stage_latent_window(history, latent, output, meta)
    assert launch_devices == [target]
    assert active == ambient

    launch_devices.clear()
    bad_meta = SimpleNamespace(
        starts=_FakeCudaTensor((1,), torch.int64, device=other),
        lengths=meta.lengths,
        state_rows=meta.state_rows,
        query_start_loc=meta.query_start_loc,
    )
    with pytest.raises(ValueError, match="requires all operands on"):
        stage_latent_window(history, latent, output, bad_meta)
    assert launch_devices == []

    # FunctionalTensor(FakeTensor) and make_fx tracing must retain nullcontext().
    events.clear()
    with FakeTensorMode():
        h_f = torch.empty((2, 1024, 576), dtype=torch.float8_e4m3fn, device="cuda:1")
        l_f = torch.empty((8, 576), dtype=torch.bfloat16, device="cuda:1")
        o_f = torch.empty((9, 128, 576), dtype=torch.float8_e4m3fn, device="cuda:1")
        st_f = torch.empty((1,), dtype=torch.int64, device="cuda:1")
        ln_f = torch.empty((1,), dtype=torch.int32, device="cuda:1")
        sr_f = torch.empty((1,), dtype=torch.int64, device="cuda:1")
        qs_f = torch.empty((2,), dtype=torch.int32, device="cuda:1")
        with FunctionalTensorMode():
            stage_latent_window(
                FunctionalTensor.to_functional(h_f),
                FunctionalTensor.to_functional(l_f),
                FunctionalTensor.to_functional(o_f),
                SimpleNamespace(
                    starts=FunctionalTensor.to_functional(st_f),
                    lengths=FunctionalTensor.to_functional(ln_f),
                    state_rows=FunctionalTensor.to_functional(sr_f),
                    query_start_loc=FunctionalTensor.to_functional(qs_f),
                ),
            )
    assert events == []

    def _traced(h, lat, out, st, ln, sr, qs):
        stage_latent_window(
            h, lat, out, SimpleNamespace(starts=st, lengths=ln, state_rows=sr, query_start_loc=qs)
        )
        return out

    with FakeTensorMode():
        h_f = torch.empty((2, 1024, 576), dtype=torch.float8_e4m3fn, device="cuda:1")
        l_f = torch.empty((8, 576), dtype=torch.bfloat16, device="cuda:1")
        o_f = torch.empty((9, 128, 576), dtype=torch.float8_e4m3fn, device="cuda:1")
        st_f = torch.empty((1,), dtype=torch.int64, device="cuda:1")
        ln_f = torch.empty((1,), dtype=torch.int32, device="cuda:1")
        sr_f = torch.empty((1,), dtype=torch.int64, device="cuda:1")
        qs_f = torch.empty((2,), dtype=torch.int32, device="cuda:1")
        make_fx(_traced, tracing_mode="fake")(h_f, l_f, o_f, st_f, ln_f, sr_f, qs_f)
    assert events == []


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 on a CUDA GPU",
)
@pytest.mark.parametrize(
    ("rows", "starts_list", "lengths_list"),
    [
        (1, [0], [8]),
        (1, [17], [8]),
        (1, [1023], [8]),
        (1, [1024], [8]),
        (1, [500001], [8]),
        (1, [1025], [0]),
        (4, [0, 17, 1024, 500001], [8, 0, 5, 8]),
        (16, [i * 137 for i in range(16)], [0 if i % 4 == 0 else (i % 8) + 1 for i in range(16)]),
    ],
)
def test_stage_latent_window_cuda_bit_exact_compile_and_cudagraph(rows, starts_list, lengths_list):
    device = torch.device("cuda", torch.cuda.current_device())
    window, block = 1024, 8
    pages_per_row = (window + block + 127) // 128
    tokens = rows * block

    gen = torch.Generator(device=device).manual_seed(1234 + rows)
    history = (torch.randn((rows + 2, window, 576), generator=gen, device=device) * 3.0).clamp(-448.0, 448.0).to(
        torch.float8_e4m3fn
    )
    saved_history = history.clone()
    latent = (torch.randn((tokens, 576), generator=gen, device=device) * 600.0).to(torch.bfloat16)
    out_ref = torch.empty((rows * pages_per_row, 128, 576), dtype=torch.float8_e4m3fn, device=device)
    out_fused = torch.empty_like(out_ref)
    out_fused.view(torch.uint8).fill_(0x5A)
    meta = SimpleNamespace(
        starts=torch.tensor(starts_list, dtype=torch.int64, device=device),
        lengths=torch.tensor(lengths_list, dtype=torch.int32, device=device),
        state_rows=torch.arange(1, rows + 1, dtype=torch.int64, device=device),
        query_start_loc=torch.arange(0, tokens + 1, block, dtype=torch.int32, device=device),
    )

    _eager_stage_latent_window(history, latent, out_ref, meta)
    stage_latent_window(history, latent, out_fused, meta)
    torch.cuda.synchronize(device)
    assert torch.equal(out_ref.view(torch.uint8), out_fused.view(torch.uint8))
    assert torch.equal(saved_history.view(torch.uint8), history.view(torch.uint8))

    # Verify torch.compile(fullgraph=True) + CUDAGraph capture and replay.
    if rows in (1, 4):
        out_graph = torch.empty_like(out_ref)
        out_graph.view(torch.uint8).fill_(0x3C)

        def _fn(h, lat, out, m):
            stage_latent_window(h, lat, out, m)
            return out

        compiled = torch.compile(_fn, fullgraph=True)
        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(capture_stream):
            compiled(history, latent, out_graph, meta)
            out_graph.view(torch.uint8).fill_(0x2B)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                compiled(history, latent, out_graph, meta)
            out_graph.view(torch.uint8).fill_(0x1A)
            graph.replay()
        capture_stream.synchronize()
        assert torch.equal(out_ref.view(torch.uint8), out_graph.view(torch.uint8))
        assert torch.equal(saved_history.view(torch.uint8), history.view(torch.uint8))
