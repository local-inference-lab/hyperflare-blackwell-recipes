# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU, FakeTensor/FunctionalTensor, offline SM120 PTX/ptxas, and CUDA parity tests for coalesced sigmoid output gate."""

from __future__ import annotations

import gc
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

import hyperflare_recipes.components._cuda_device as cuda_device_mod
from hyperflare_recipes.components.sigmoid_output_gate import (
    _select_tile_and_warps,
    _sigmoid_output_gate_bf16_kernel,
    sigmoid_output_gate,
    sigmoid_output_gate_reference,
)

_CUDA_ENABLED = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


def _div16_attrs(sig: dict[str, str]) -> dict[tuple[int], list[list[object]]]:
    return {(i,): [["tt.divisibility", 16]] for i in range(len(sig))}


def _bundled_ptxas_blackwell() -> pathlib.Path:
    ptxas = pathlib.Path(triton.__file__).resolve().parent / "backends/nvidia/bin/ptxas-blackwell"
    assert ptxas.is_file(), f"bundled ptxas-blackwell not found at {ptxas}"
    return ptxas


@pytest.mark.parametrize("tokens,heads,kv_heads,head_dim", [(1, 32, 2, 128), (8, 16, 1, 128), (32, 8, 1, 64)])
def test_sigmoid_output_gate_cpu_matches_unfused_strided_slice(tokens: int, heads: int, kv_heads: int, head_dim: int):
    gen = torch.Generator(device="cpu").manual_seed(23 + tokens + heads)
    width = heads * head_dim
    gate_offset = width + 2 * kv_heads * head_dim
    projected = torch.randn((tokens, gate_offset + width), dtype=torch.bfloat16, generator=gen)
    gate = projected[:, gate_offset : gate_offset + width]
    attended = torch.randn((tokens, heads, head_dim), dtype=torch.bfloat16, generator=gen)

    got = sigmoid_output_gate(attended, gate)
    expected = (attended * torch.sigmoid(gate.view_as(attended))).flatten(1).contiguous()
    assert torch.equal(got, expected)
    assert got.is_contiguous() and got.shape == (tokens, width)


def test_sigmoid_output_gate_preserves_fp64_and_validation():
    att64 = torch.full((1, 1, 64), 16777217.0, dtype=torch.float64)
    gate64 = torch.zeros((1, 64), dtype=torch.float64)
    out64 = sigmoid_output_gate(att64, gate64)
    assert torch.all(out64 == 8388608.5)

    out_empty = sigmoid_output_gate(
        torch.empty((0, 16, 128), dtype=torch.bfloat16),
        torch.empty((0, 2048), dtype=torch.bfloat16),
    )
    assert out_empty.shape == (0, 2048)

    with pytest.raises(ValueError, match="token mismatch"):
        sigmoid_output_gate(torch.zeros((2, 4, 16), dtype=torch.bfloat16), torch.zeros((3, 64), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="width mismatch"):
        sigmoid_output_gate(torch.zeros((2, 4, 16), dtype=torch.bfloat16), torch.zeros((2, 32), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="matching dtypes"):
        sigmoid_output_gate(torch.zeros((2, 4, 16), dtype=torch.bfloat16), torch.zeros((2, 64), dtype=torch.float32))


def test_sigmoid_output_gate_fake_functional_make_fx_never_enters_cuda_device(monkeypatch):
    device_enters: list[object] = []

    def fail_cuda_device(dev):
        device_enters.append(dev)
        raise AssertionError(f"torch.cuda.device({dev!r}) must not be entered during Fake/FX tracing")

    monkeypatch.setattr(torch.cuda, "device", fail_cuda_device)

    launched: list[tuple[str, tuple[int, ...]]] = []

    class _RecordingWrapper:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launched.append((self.fn.__name__, grid))
            return _launch

    monkeypatch.setattr(torch.library, "wrap_triton", _RecordingWrapper)

    with FakeTensorMode():
        projected = torch.empty((4, 8704), dtype=torch.bfloat16, device="cuda:0")
        gate = projected[:, 4608:8704]
        attended = torch.empty((4, 32, 128), dtype=torch.bfloat16, device="cuda:0")
        with FunctionalTensorMode():
            fg = FunctionalTensor.to_functional(gate)
            fa = FunctionalTensor.to_functional(attended)
            out = sigmoid_output_gate(fa, fg)
            assert out.shape == (4, 4096)

        gm = make_fx(lambda a, g: sigmoid_output_gate(a, g))(attended, gate)
        assert gm is not None

    assert device_enters == []
    assert any(name == "_sigmoid_output_gate_bf16_kernel" for name, _ in launched)


def test_sigmoid_output_gate_multi_ordinal_cuda_device_scope(monkeypatch):
    entered: list[torch.device] = []
    launched: list[tuple[str, torch.device | None]] = []

    class _FakeCudaDeviceCtx:
        def __init__(self, dev):
            self.dev = torch.device(dev)

        def __enter__(self):
            entered.append(self.dev)

        def __exit__(self, *exc):
            return False

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, device, strides):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = torch.device(device)
            self._strides = strides
            self.is_meta = False

        def stride(self, dim):
            return self._strides[dim]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: _FakeCudaDeviceCtx(dev))
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *, dtype, device: _FakeCudaTensor(shape, dtype, device, (shape[1], 1)),
    )

    class _FakeWrap:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def _run(*args, **kwargs):
                launched.append((self.fn.__name__, entered[-1] if entered else None))
            return _run

    monkeypatch.setattr(torch.library, "wrap_triton", _FakeWrap)

    att = _FakeCudaTensor((8, 32, 128), torch.bfloat16, "cuda:1", (4096, 128, 1))
    gate = _FakeCudaTensor((8, 4096), torch.bfloat16, "cuda:1", (8704, 1))
    sigmoid_output_gate(att, gate)  # type: ignore[arg-type]
    assert launched == [("_sigmoid_output_gate_bf16_kernel", torch.device("cuda:1"))]

    gate_other = _FakeCudaTensor((8, 4096), torch.bfloat16, "cuda:0", (8704, 1))
    with pytest.raises(ValueError, match="requires all operands on cuda:1"):
        sigmoid_output_gate(att, gate_other)  # type: ignore[arg-type]


def test_sigmoid_output_gate_offline_sm120_ptx_evict_first_and_zero_spill():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation skipped under TRITON_INTERPRET=1")

    ptxas = _bundled_ptxas_blackwell()
    target = GPUTarget("cuda", 120, 32)
    sig = {
        "attended_ptr": "*bf16",
        "gate_ptr": "*bf16",
        "out_ptr": "*bf16",
        "att_stride_m": "i32",
        "gate_stride_m": "i32",
        "out_stride_m": "i32",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        for width in (4096, 2048):
            block_n, num_warps = _select_tile_and_warps(width)
            compiled = triton_compile(
                ASTSource(
                    fn=_sigmoid_output_gate_bf16_kernel,
                    signature=sig,
                    constexprs={"width": width, "BLOCK_N": block_n},
                    attrs=_div16_attrs(sig),
                ),
                target=target,
                options={"num_warps": num_warps},
            )
            ptx = compiled.asm["ptx"]
            assert re.search(r"ld\.global\.[^\n]*evict_first[^\n]*\.v4\.", ptx), f"W={width} missing 128-bit evict_first load"
            assert re.search(r"st\.global\.v4\.", ptx), f"W={width} missing 128-bit vectorized store"
            assert not re.search(r"st\.global\.[^\n]*evict_first", ptx), f"W={width} must not stream live output"

            ptx_path = pathlib.Path(tmpdir) / f"sig_gate_{width}.ptx"
            cubin_path = pathlib.Path(tmpdir) / f"sig_gate_{width}.cubin"
            ptx_path.write_text(ptx)
            res = subprocess.run(
                [str(ptxas), "-v", "-arch=sm_120a", str(ptx_path), "-o", str(cubin_path)],
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, f"ptxas-blackwell failed for W={width}: {res.stderr}"
            assert "0 bytes stack frame" in res.stderr, f"W={width} spilled stack: {res.stderr}"
            assert "0 bytes spill stores" in res.stderr and "0 bytes spill loads" in res.stderr, (
                f"W={width} spilled registers: {res.stderr}"
            )


@pytest.mark.skipif(not _CUDA_ENABLED, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize(
    "tokens,heads,kv_heads,head_dim",
    [(1, 32, 2, 128), (16, 32, 2, 128), (16, 16, 1, 128), (257, 32, 2, 128), (257, 16, 1, 128)],
)
def test_sigmoid_output_gate_cuda_parity_and_cudagraph(tokens: int, heads: int, kv_heads: int, head_dim: int):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(211 + tokens + heads)
    width = heads * head_dim
    gate_offset = width + 2 * kv_heads * head_dim
    projected = torch.randn((tokens, gate_offset + width), dtype=torch.bfloat16, device=device, generator=gen)
    gate = projected[:, gate_offset : gate_offset + width]
    attended = torch.randn((tokens, heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen)

    expected = sigmoid_output_gate_reference(attended, gate)

    @torch.compile(fullgraph=True)
    def run_compiled(a, g):
        return sigmoid_output_gate(a, g)

    try:
        got = run_compiled(attended, gate)
        torch.testing.assert_close(got, expected, rtol=1e-2, atol=1e-2)
        # Verify max BF16 ULP distance <= 1 against reference.
        got_bits = got.view(torch.int16).to(torch.int32)
        exp_bits = expected.view(torch.int16).to(torch.int32)
        assert int((got_bits - exp_bits).abs().max().item()) <= 1

        cap_stream = torch.cuda.Stream(device=device)
        torch.cuda.synchronize(device)
        with torch.cuda.stream(cap_stream):
            _ = run_compiled(attended, gate)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                g_out = run_compiled(attended, gate)
        cap_stream.synchronize()

        g_out.fill_(float("nan"))
        with torch.cuda.stream(cap_stream):
            graph.replay()
        cap_stream.synchronize()
        assert torch.equal(g_out, got)
    finally:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.skipif(not _CUDA_ENABLED, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_sigmoid_output_gate_cuda_sass_evict_first_and_zero_spill():
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        pytest.skip("cuobjdump not found in PATH")
    major, minor = torch.cuda.get_device_capability()
    if major != 12:
        pytest.skip(f"SM12x SASS check requires compute capability 12.x, got {major}.{minor}")

    target = GPUTarget("cuda", major * 10 + minor, 32)
    block_n, num_warps = _select_tile_and_warps(4096)
    sig = {
        "attended_ptr": "*bf16",
        "gate_ptr": "*bf16",
        "out_ptr": "*bf16",
        "att_stride_m": "i32",
        "gate_stride_m": "i32",
        "out_stride_m": "i32",
    }
    compiled = triton_compile(
        ASTSource(
            fn=_sigmoid_output_gate_bf16_kernel,
            signature=sig,
            constexprs={"width": 4096, "BLOCK_N": block_n},
            attrs=_div16_attrs(sig),
        ),
        target=target,
        options={"num_warps": num_warps},
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        cubin = pathlib.Path(tmpdir) / "sig_gate.cubin"
        cubin.write_bytes(compiled.asm["cubin"])
        out = subprocess.run(
            [cuobjdump, "--dump-resource-usage", "--dump-sass", str(cubin)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        stack = re.search(r"STACK:(\d+)", out)
        assert stack is not None and int(stack.group(1)) == 0, f"stack spill detected: {out[:400]}"
        assert re.search(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.EF\b", out), "missing LDG.*.EF in SASS"
        assert not re.search(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.EF\b", out), "unexpected STG.*.EF on live output"
