# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU, FakeTensorMode, and SM120 CUDA parity tests for fused QSA output gating."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight
from torch._subclasses.fake_tensor import FakeTensorMode

import hyperflare_recipes.recipes.qwen38.attention as attention_mod
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.qsa_output_gate import qsa_gate_mask
from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention

_CUDA_ENABLED = (
    os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()
)


def _make_inputs(tokens: int, q_heads: int, kv_heads: int, device: torch.device, seed: int = 7):
    gen = torch.Generator(device=device).manual_seed(seed)
    head_dim = 256
    qkv_cols = q_heads * 2 * head_dim + 2 * kv_heads * head_dim
    attended = torch.randn((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen)
    projected_qkv = torch.randn((tokens, qkv_cols), dtype=torch.bfloat16, device=device, generator=gen)
    request_ids = torch.arange(tokens, dtype=torch.int32, device=device)
    if tokens >= 2:
        request_ids[-1] = -1
    if tokens >= 6:
        request_ids[2] = -1
    return attended, projected_qkv, request_ids


def _legacy_unfused_gate_mask(
    attended: torch.Tensor,
    projected_qkv: torch.Tensor,
    request_ids: torch.Tensor,
    *,
    q_heads: int,
) -> torch.Tensor:
    """Literal legacy BF16 expression from qwen38/attention.py."""
    tokens = int(attended.shape[0])
    gate = projected_qkv[:, : q_heads * 512].view(tokens, q_heads, 512)[..., 256:]
    gated = attended.flatten(1) * torch.sigmoid(gate.reshape(tokens, q_heads * 256))
    return gated.masked_fill((request_ids < 0)[:, None], 0)


@pytest.mark.parametrize("tokens,q_heads,kv_heads", [(1, 16, 2), (8, 16, 2), (32, 8, 1), (64, 16, 2)])
def test_qsa_gate_mask_cpu_matches_legacy_expression_and_zero_bias_oproj(tokens, q_heads, kv_heads):
    device = torch.device("cpu")
    attended, projected_qkv, request_ids = _make_inputs(tokens, q_heads, kv_heads, device)
    hidden = 2560 if q_heads == 16 else 2048
    w_o = torch.randn((hidden, q_heads * 256), dtype=torch.bfloat16, device=device)

    fused = qsa_gate_mask(attended, projected_qkv, request_ids, q_heads=q_heads)
    legacy_gated = _legacy_unfused_gate_mask(attended, projected_qkv, request_ids, q_heads=q_heads)
    torch.testing.assert_close(fused, legacy_gated, atol=1e-2, rtol=1e-2)

    inactive = request_ids < 0
    if bool(inactive.any()):
        assert torch.all(fused[inactive] == 0)

    gate = projected_qkv[:, : q_heads * 512].view(tokens, q_heads, 512)[..., 256:]
    legacy_out = torch.nn.functional.linear(
        attended.flatten(1) * torch.sigmoid(gate.reshape(tokens, q_heads * 256)),
        w_o,
    )
    legacy_out.masked_fill_(inactive[:, None], 0)
    fused_out = torch.nn.functional.linear(fused, w_o)
    if bool(inactive.any()):
        assert torch.all(fused_out[inactive] == 0)
    torch.testing.assert_close(fused_out, legacy_out, atol=0.25, rtol=2e-2)


def test_qsa_gate_mask_cpu_preserves_fp64_and_exhaustive_bf16_ulp():
    # FP64 native precision fallback (16777217 * 0.5 == 8388608.5 exactly).
    att64 = torch.full((1, 1, 256), 16777217.0, dtype=torch.float64)
    qkv64 = torch.zeros((1, 512), dtype=torch.float64)
    req = torch.zeros((1,), dtype=torch.int32)
    out64 = qsa_gate_mask(att64, qkv64, req, q_heads=1)
    assert torch.all(out64 == 8388608.5)

    # Exhaustive check across all 65,280 finite BF16 patterns on CPU.
    bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16)
    all_bf16 = bits.view(torch.bfloat16)
    finite_bf16 = all_bf16[torch.isfinite(all_bf16)]
    padded = torch.zeros((256 * 256,), dtype=torch.bfloat16)
    padded[: finite_bf16.numel()] = finite_bf16
    att = torch.ones((256, 1, 256), dtype=torch.bfloat16)
    qkv = torch.zeros((256, 512), dtype=torch.bfloat16)
    qkv[:, 256:] = padded.view(256, 256)
    req_all = torch.arange(256, dtype=torch.int32)
    ref = qsa_gate_mask(att, qkv, req_all, q_heads=1)
    legacy = _legacy_unfused_gate_mask(att, qkv, req_all, q_heads=1)
    assert torch.equal(ref.view(torch.uint16), legacy.view(torch.uint16))


def test_qsa_gate_mask_cpu_isolates_nan_and_inf_in_inactive_rows():
    device = torch.device("cpu")
    attended, projected_qkv, request_ids = _make_inputs(8, 16, 2, device, seed=11)
    attended[2].fill_(float("nan"))
    projected_qkv[2].fill_(float("inf"))
    attended[7].fill_(float("-inf"))
    projected_qkv[7].fill_(float("nan"))

    fused = qsa_gate_mask(attended, projected_qkv, request_ids, q_heads=16)
    assert torch.isfinite(fused).all()
    assert torch.all(fused[2] == 0)
    assert torch.all(fused[7] == 0)


def test_prepare_qkv_runtime_gate_is_interleaved_view(monkeypatch):
    def fake_qk_norm(projected_qkv, *args, **kwargs):
        tokens = projected_qkv.shape[0]
        return (
            torch.zeros((tokens, kwargs["q_heads"], 256), dtype=projected_qkv.dtype),
            torch.zeros((tokens, kwargs["kv_heads"], 256), dtype=projected_qkv.dtype),
        )

    monkeypatch.setattr(attention_mod, "qk_head_norm_mrope", fake_qk_norm)
    stub = PreparedAttention.__new__(PreparedAttention)
    stub.tokens = 8
    stub.q_heads = 16
    stub.kv_heads = 2
    stub._qk_norm_zero_centered = True
    stub.module = SimpleNamespace(
        q_norm=SimpleNamespace(weight=torch.ones((256,), dtype=torch.bfloat16), eps=1e-6),
        k_norm=SimpleNamespace(weight=torch.ones((256,), dtype=torch.bfloat16), eps=1e-6),
    )
    stub.rotary = SimpleNamespace(
        cos=torch.ones((16, 32), dtype=torch.float32),
        sin=torch.zeros((16, 32), dtype=torch.float32),
    )
    meta = SimpleNamespace(rope_positions=torch.zeros((8, 3), dtype=torch.int64))
    qkv = torch.randn((8, 16 * 512 + 4 * 256), dtype=torch.bfloat16)

    _, gate, _, _ = stub._prepare_qkv_runtime(qkv, meta)
    expected = qkv[:, : 16 * 512].view(8, 16, 512)[..., 256:]
    assert gate.data_ptr() == expected.data_ptr()
    assert gate.stride() == expected.stride()
    assert torch.equal(gate, expected)


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_qsa_gate_mask_fake_tensor_mode_tracing(device_name):
    with FakeTensorMode():
        dev = torch.device(device_name)
        attended = torch.empty((32, 16, 256), dtype=torch.bfloat16, device=dev)
        projected_qkv = torch.empty((32, 16 * 512 + 4 * 256), dtype=torch.bfloat16, device=dev)
        request_ids = torch.empty((32,), dtype=torch.int32, device=dev)

        out = qsa_gate_mask(attended, projected_qkv, request_ids, q_heads=16)
        assert out.shape == (32, 4096) and out.dtype == torch.bfloat16 and out.device == attended.device


def test_prepared_attention_project_output_runtime_routes_typed_projections(monkeypatch):
    calls: list[tuple[int, int]] = []

    def spy_qsa_gate_mask(attended, projected_qkv, request_ids, *, q_heads):
        calls.append((int(attended.shape[0]), q_heads))
        return torch.empty((attended.shape[0], q_heads * 256), dtype=attended.dtype, device=attended.device)

    def fake_proj_call(self, x):
        return torch.empty((x.shape[0], 2560), dtype=x.dtype, device=x.device)

    monkeypatch.setattr(attention_mod, "qsa_gate_mask", spy_qsa_gate_mask)
    monkeypatch.setattr(UnquantizedProjection, "__call__", fake_proj_call)
    monkeypatch.setattr(QuantizedProjection, "__call__", fake_proj_call)

    class _OffsetSubclass(UnquantizedProjection):
        def __init__(self):
            self.bias = None

        def __call__(self, x):
            return torch.ones((x.shape[0], 2560), dtype=x.dtype, device=x.device)

    class _UnknownProj:
        def __call__(self, x):
            return torch.empty((x.shape[0], 2560), dtype=x.dtype, device=x.device)

    def make_unquant(bias=None):
        obj = object.__new__(UnquantizedProjection)
        obj.bias = bias
        return obj

    def make_quant(weight, bias=None):
        obj = object.__new__(QuantizedProjection)
        obj.weight = weight
        obj.bias = bias
        return obj

    with FakeTensorMode():
        dev = torch.device("cuda")
        attended = torch.empty((8, 16, 256), dtype=torch.bfloat16, device=dev)
        qkv = torch.empty((8, 16 * 512 + 4 * 256), dtype=torch.bfloat16, device=dev)
        req_ids = torch.empty((8,), dtype=torch.int32, device=dev)
        meta = SimpleNamespace(request_ids=req_ids)

        stub = PreparedAttention.__new__(PreparedAttention)
        stub.tokens = 8
        stub.q_heads = 16

        # 1) Exact UnquantizedProjection(bias=None) -> fused.
        stub.projections = {"o_proj": make_unquant(bias=None)}
        stub._project_output_runtime(attended, qkv, meta)
        assert calls == [(8, 16)]

        # 2) Exact QuantizedProjection(MXFP8LinearWeight, bias=None) -> fused.
        mx_weight = MXFP8LinearWeight.__new__(MXFP8LinearWeight)
        stub.projections = {"o_proj": make_quant(mx_weight, bias=None)}
        stub._project_output_runtime(attended, qkv, meta)
        assert calls == [(8, 16), (8, 16)]

        # 3) Subclass overriding __call__ -> rejected (fail-closed fallback).
        stub.projections = {"o_proj": _OffsetSubclass()}
        stub._project_output_runtime(attended, qkv, meta)
        assert len(calls) == 2

        # 4) Biased UnquantizedProjection / QuantizedProjection -> fallback.
        bias = torch.empty((2560,), dtype=torch.bfloat16, device=dev)
        stub.projections = {"o_proj": make_unquant(bias=bias)}
        stub._project_output_runtime(attended, qkv, meta)
        stub.projections = {"o_proj": make_quant(mx_weight, bias=bias)}
        stub._project_output_runtime(attended, qkv, meta)
        assert len(calls) == 2

        # 5) Non-MXFP8 QuantizedProjection & unknown projection -> fallback.
        stub.projections = {"o_proj": make_quant(object(), bias=None)}
        stub._project_output_runtime(attended, qkv, meta)
        stub.projections = {"o_proj": _UnknownProj()}
        stub._project_output_runtime(attended, qkv, meta)
        assert len(calls) == 2

        # 6) Layout / dtype / device mismatches -> clean fallback without raising.
        stub.projections = {"o_proj": make_unquant(bias=None)}
        stub._project_output_runtime(attended.flatten(1), qkv, meta)
        stub._project_output_runtime(
            torch.empty((8, 16, 256), dtype=torch.float16, device=dev),
            torch.empty((8, 16 * 512 + 4 * 256), dtype=torch.float16, device=dev),
            meta,
        )
        stub._project_output_runtime(
            torch.empty((8, 16, 256), dtype=torch.bfloat16, device=torch.device("cpu")),
            torch.empty((8, 16 * 512 + 4 * 256), dtype=torch.bfloat16, device=torch.device("cpu")),
            SimpleNamespace(request_ids=torch.empty((8,), dtype=torch.int32, device=torch.device("cpu"))),
        )
        stub._project_output_runtime(attended, qkv, SimpleNamespace(request_ids=torch.empty((8,), dtype=torch.int16, device=dev)))
        stub._project_output_runtime(attended, qkv, SimpleNamespace(request_ids=torch.empty((16,), dtype=torch.int32, device=dev)[::2]))
        assert len(calls) == 2

    # Real tensor verification that an offset subclass still gets masked to zero on inactive rows.
    stub_real = PreparedAttention.__new__(PreparedAttention)
    stub_real.tokens = 4
    stub_real.q_heads = 2
    stub_real.projections = {"o_proj": _OffsetSubclass()}
    att_r = torch.randn((4, 2, 256), dtype=torch.bfloat16)
    qkv_r = torch.randn((4, 2 * 512), dtype=torch.bfloat16)
    req_r = torch.tensor([0, -1, 1, -1], dtype=torch.int32)
    out_r = stub_real._project_output_runtime(att_r, qkv_r, SimpleNamespace(request_ids=req_r))
    assert torch.all(out_r[req_r < 0] == 0)
    assert torch.all(out_r[req_r >= 0] == 1)


def test_qsa_gate_mask_launch_device_context(monkeypatch):
    dev = torch.device("cuda:1")

    class _StubCudaTensor:
        is_meta = False

        def __init__(self, shape, dtype, device):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = device
            self._strides = []
            stride = 1
            for dim in reversed(shape):
                self._strides.append(stride)
                stride *= dim
            self._strides.reverse()

        def is_floating_point(self):
            return self.dtype.is_floating_point

        def is_contiguous(self):
            return True

        def stride(self, dim=None):
            return tuple(self._strides) if dim is None else self._strides[dim]

    att = _StubCudaTensor((4, 8, 256), torch.bfloat16, dev)
    qkv = _StubCudaTensor((4, 8 * 512 + 2 * 256), torch.bfloat16, dev)
    req = _StubCudaTensor((4,), torch.int32, dev)

    active_device_stack: list[torch.device] = []
    launches: list[tuple[str, torch.device | None]] = []

    class _FakeCudaDevice:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            active_device_stack.append(self.d)

        def __exit__(self, exc_type, exc, tb):
            active_device_stack.pop()
            return False

    def fake_wrap_triton(kernel):
        class _GridProxy:
            def __getitem__(self, _grid):
                def _launch(*_args, **_kwargs):
                    launches.append(
                        (kernel.__name__, active_device_stack[-1] if active_device_stack else None)
                    )

                return _launch

        return _GridProxy()

    monkeypatch.setattr(torch, "empty", lambda shape, dtype, device: _StubCudaTensor(shape, dtype, device))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", _FakeCudaDevice)
    monkeypatch.setattr(torch.library, "wrap_triton", fake_wrap_triton)

    qsa_gate_mask(att, qkv, req, q_heads=8)
    assert launches == [("_qsa_gate_mask_bf16_kernel", dev)]
    assert not active_device_stack


def test_qsa_gate_mask_rejects_invalid_inputs():
    attended = torch.zeros((4, 8, 256), dtype=torch.bfloat16)
    projected_qkv = torch.zeros((4, 8 * 512 + 512), dtype=torch.bfloat16)
    request_ids = torch.zeros((4,), dtype=torch.int32)
    with pytest.raises(ValueError, match="attended must have shape"):
        qsa_gate_mask(attended, projected_qkv, request_ids, q_heads=16)
    with pytest.raises(ValueError, match="projected_qkv must have shape"):
        qsa_gate_mask(attended, projected_qkv[:, :1024], request_ids, q_heads=8)
    with pytest.raises(ValueError, match="floating-point dtype"):
        qsa_gate_mask(
            torch.zeros((4, 8, 256), dtype=torch.int32),
            torch.zeros((4, 8 * 512), dtype=torch.int32),
            request_ids,
            q_heads=8,
        )


@pytest.mark.skipif(not _CUDA_ENABLED, reason="CUDA tests disabled")
@pytest.mark.parametrize(
    "tokens,q_heads,kv_heads,req_dtype",
    [
        (1, 16, 2, torch.int32),
        (8, 16, 2, torch.int64),
        (32, 16, 2, torch.int32),
        (64, 8, 1, torch.int32),
        (256, 16, 2, torch.int32),
        (512, 8, 1, torch.int32),
    ],
)
def test_qsa_gate_mask_cuda_parity_and_graph_replay(tokens, q_heads, kv_heads, req_dtype):
    device = torch.device("cuda")
    attended, projected_qkv, request_ids = _make_inputs(tokens, q_heads, kv_heads, device, seed=17)
    request_ids = request_ids.to(req_dtype)
    # Exercise non-contiguous row stride on projected_qkv as well.
    padded_qkv = torch.empty((tokens, projected_qkv.shape[1] + 64), dtype=torch.bfloat16, device=device)
    padded_qkv[:, : projected_qkv.shape[1]].copy_(projected_qkv)
    strided_qkv = padded_qkv[:, : projected_qkv.shape[1]]

    clean_att = attended.clone()
    clean_qkv = strided_qkv.clone()
    if tokens >= 6:
        attended[2].fill_(float("nan"))
        strided_qkv[2].fill_(float("inf"))

    fused = qsa_gate_mask(attended, strided_qkv, request_ids, q_heads=q_heads)
    expected = _legacy_unfused_gate_mask(clean_att, clean_qkv, request_ids, q_heads=q_heads)
    torch.testing.assert_close(fused, expected, atol=1e-2, rtol=1e-2)
    assert torch.isfinite(fused).all()
    if bool((request_ids < 0).any()):
        assert torch.all(fused[request_ids < 0] == 0)

    # Verify CUDA graph capture and replay across BOTH active-input mutation and all-inactive zeroing.
    out_buf = torch.empty_like(fused)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        out_buf.copy_(qsa_gate_mask(attended, strided_qkv, request_ids, q_heads=q_heads))
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out_buf.copy_(qsa_gate_mask(attended, strided_qkv, request_ids, q_heads=q_heads))
    torch.cuda.synchronize()

    # 1) Mutate active inputs & mark all rows active, replay, verify updated outputs.
    new_att, new_qkv, _ = _make_inputs(tokens, q_heads, kv_heads, device, seed=41)
    attended.copy_(new_att)
    strided_qkv.copy_(new_qkv)
    request_ids.copy_(torch.arange(tokens, dtype=req_dtype, device=device))
    graph.replay()
    torch.cuda.synchronize()
    expected_active = _legacy_unfused_gate_mask(new_att, new_qkv, request_ids, q_heads=q_heads)
    torch.testing.assert_close(out_buf, expected_active, atol=1e-2, rtol=1e-2)

    # 2) Mark all rows inactive and verify replay emits exact zeros.
    request_ids.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(out_buf == 0)


@pytest.mark.skipif(not _CUDA_ENABLED, reason="CUDA tests disabled")
def test_qsa_gate_mask_cuda_exhaustive_bf16_ulp():
    device = torch.device("cuda")
    bits = torch.arange(0, 65536, dtype=torch.int32, device=device).to(torch.int16)
    all_bf16 = bits.view(torch.bfloat16)
    finite = all_bf16[torch.isfinite(all_bf16)]
    padded = torch.zeros((256 * 256,), dtype=torch.bfloat16, device=device)
    padded[: finite.numel()] = finite
    att = torch.ones((256, 1, 256), dtype=torch.bfloat16, device=device)
    qkv = torch.zeros((256, 512), dtype=torch.bfloat16, device=device)
    qkv[:, 256:] = padded.view(256, 256)
    req = torch.arange(256, dtype=torch.int32, device=device)

    fused = qsa_gate_mask(att, qkv, req, q_heads=1).flatten()[: finite.numel()]
    legacy = _legacy_unfused_gate_mask(att, qkv, req, q_heads=1).flatten()[: finite.numel()]
    diff = (fused.view(torch.uint16).to(torch.int32) - legacy.view(torch.uint16).to(torch.int32)).abs()
    assert diff.max().item() <= 1


@pytest.mark.skipif(not _CUDA_ENABLED, reason="CUDA tests disabled")
@pytest.mark.parametrize("tokens,q_heads,hidden", [(8, 16, 2560), (32, 8, 2048)])
def test_prepared_attention_project_output_runtime_cuda_real_oproj(monkeypatch, tokens, q_heads, hidden):
    from b12x.gemm import blockscaled
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward

    device = torch.device("cuda:0")
    attended, projected_qkv, request_ids = _make_inputs(tokens, q_heads, 2, device, seed=29)
    clean_att = attended.clone()
    clean_qkv = projected_qkv.clone()
    attended[2].fill_(float("nan"))
    projected_qkv[2].fill_(float("inf"))
    meta = SimpleNamespace(request_ids=request_ids)
    k = q_heads * 256
    gen = torch.Generator(device=device).manual_seed(31)
    raw_w = (torch.randn((hidden, k), dtype=torch.bfloat16, device=device, generator=gen) * 0.02).contiguous()
    q_mx = quantize_mxfp8_rows_torch(raw_w)
    mx_w = blockscaled.pack_weight(
        q_mx.values.contiguous(),
        q_mx.scale_rows.view(torch.uint8).reshape(hidden, -1).contiguous(),
        recipe="mxfp8",
    )

    real_qsa_gate_mask = attention_mod.qsa_gate_mask
    fused_calls = 0

    def counting_qsa_gate_mask(*args, **kwargs):
        nonlocal fused_calls
        fused_calls += 1
        return real_qsa_gate_mask(*args, **kwargs)

    monkeypatch.setattr(attention_mod, "qsa_gate_mask", counting_qsa_gate_mask)

    for label, weight in (("bf16", raw_w), ("mxfp8", mx_w)):
        src_buf = torch.zeros((tokens, k), dtype=torch.bfloat16, device=device)
        out_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
            proj = (
                UnquantizedProjection(src_buf, weight, out_buf, session=session, name=f"o_proj.{label}")
                if isinstance(weight, torch.Tensor)
                else QuantizedProjection(
                    src_buf, weight, out_buf, session=session, name=f"o_proj.{label}", activation_mode="auto"
                )
            )
            proj.functional(session=session)
            stub = PreparedAttention.__new__(PreparedAttention)
            stub.tokens = tokens
            stub.q_heads = q_heads
            stub.projections = {"o_proj": proj}

            # Verify eager dispatch explicitly invokes qsa_gate_mask.
            fused_calls = 0
            eager_out = stub._project_output_runtime(attended, projected_qkv, meta).clone()
            assert fused_calls == 1, f"{label}: expected fused qsa_gate_mask dispatch in eager mode"

            # Verify compile_forward traces through qsa_gate_mask and executes cleanly.
            fused_calls = 0
            compiled = compile_forward(
                lambda: out_buf.copy_(stub._project_output_runtime(attended, projected_qkv, meta))
            )
            assert fused_calls >= 1, f"{label}: expected fused qsa_gate_mask dispatch during compile_forward"
            compiled()
            fused_out = out_buf.clone()

            # Unmasked literal legacy oracle (mask applied ONLY after proj, matching original program).
            clean_gate = clean_qkv[:, : q_heads * 512].view(tokens, q_heads, 512)[..., 256:]
            legacy_gated = clean_att.flatten(1) * torch.sigmoid(clean_gate.reshape(tokens, k))
            legacy_out = proj(legacy_gated).clone()
            legacy_out.masked_fill_((request_ids < 0)[:, None], 0)

            inactive = request_ids < 0
            assert torch.isfinite(eager_out).all()
            assert torch.isfinite(fused_out).all()
            assert torch.all(eager_out[inactive] == 0)
            assert torch.all(fused_out[inactive] == 0)
            torch.testing.assert_close(eager_out, legacy_out, atol=5e-2, rtol=2e-2)
            torch.testing.assert_close(fused_out, legacy_out, atol=5e-2, rtol=2e-2)


def test_qsa_gate_mask_sm120_ptx_emits_evict_first():
    import os
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from hyperflare_recipes.components import qsa_output_gate as qog

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    signature = {
        "ATTENDED": "*bf16",
        "PROJECTED_QKV": "*bf16",
        "REQUEST_IDS": "*i32",
        "OUT": "*bf16",
        "ATT_STRIDE_M": "i64",
        "ATT_STRIDE_H": "i64",
        "QKV_STRIDE_M": "i64",
        "OUT_STRIDE_M": "i64",
    }
    constexprs = {"Q_HEADS": 16, "HEAD_DIM": 256}
    compiled = triton_compile(
        ASTSource(fn=qog._qsa_gate_mask_bf16_kernel, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 2},
    )
    ptx = compiled.asm["ptx"]
    assert any(
        "evict_first" in line and "ld.global" in line for line in ptx.splitlines()
    )


def test_qsa_gate_mask_evict_first_ptx_parity_and_cudagraph_cuda():
    import os
    from hyperflare_recipes.components import qsa_output_gate as qog

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device")

    device = torch.device("cuda", 0)
    torch.manual_seed(673)
    tokens, q_heads, head_dim = 64, 16, 256
    att = torch.randn((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    qkv = torch.randn((tokens, (q_heads * 2 + 4) * head_dim), dtype=torch.bfloat16, device=device)
    req_ids = torch.arange(tokens, dtype=torch.int32, device=device)
    req_ids[-4:] = -1
    out = torch.full((tokens, q_heads * head_dim), float("nan"), dtype=torch.bfloat16, device=device)

    compiled = qog._qsa_gate_mask_bf16_kernel[(tokens * q_heads,)](
        att, qkv, req_ids, out,
        att.stride(0), att.stride(1), qkv.stride(0), out.stride(0),
        Q_HEADS=q_heads, HEAD_DIM=head_dim, num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in compiled.asm["ptx"].splitlines())

    ref = qog.qsa_gate_mask_reference(att, qkv, req_ids, q_heads=q_heads, head_dim=head_dim)
    assert torch.equal(out, ref)

    out.fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            qog._qsa_gate_mask_bf16_kernel[(tokens * q_heads,)](
                att, qkv, req_ids, out,
                att.stride(0), att.stride(1), qkv.stride(0), out.stride(0),
                Q_HEADS=q_heads, HEAD_DIM=head_dim, num_warps=4,
            )
        out.fill_(float("nan"))
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        assert torch.equal(out, ref)
    finally:
        graph.reset()


@pytest.mark.parametrize("device_name", ["cpu", "cuda", "cuda:7"])
def test_qsa_gate_mask_symbolic_symint_and_faketensor_skips_cuda_device_context(monkeypatch, device_name):
    """FakeTensorMode + unbacked SymInt tracing must never enter torch.cuda.device."""
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from hyperflare_recipes.components import qsa_output_gate as qog

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)

    def forbid_cuda_device(dev):
        raise AssertionError(f"torch.cuda.device({dev}) must not be called during FakeTensor tracing")

    monkeypatch.setattr(torch.cuda, "device", forbid_cuda_device)

    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        tokens = env.create_unbacked_symint()
        dev = torch.device(device_name)
        attended = torch.empty((tokens, 16, 256), dtype=torch.bfloat16, device=dev)
        projected_qkv = torch.empty((tokens, 16 * 512 + 4 * 256), dtype=torch.bfloat16, device=dev)
        request_ids = torch.empty((tokens,), dtype=torch.int32, device=dev)

        # Direct helper call with no tensor args must also avoid torch.cuda.device in FakeTensorMode.
        with qog._launch_device_context(dev):
            pass

        out = qsa_gate_mask(attended, projected_qkv, request_ids, q_heads=16)
        assert out.shape == (tokens, 16 * 256)
        assert out.dtype == torch.bfloat16
        assert out.device == attended.device

        # Zero concrete tokens still skips wrap_triton without entering torch.cuda.device.
        out_zero = qsa_gate_mask(
            torch.empty((0, 16, 256), dtype=torch.bfloat16, device=dev),
            torch.empty((0, 16 * 512 + 4 * 256), dtype=torch.bfloat16, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            q_heads=16,
        )
        assert out_zero.shape == (0, 16 * 256)


def test_qsa_gate_mask_launch_device_context_enters_cuda_device_when_eager(monkeypatch):
    """Real eager CUDA execution and in-range Dynamo compilation scope launches to the operand device."""
    import contextlib
    from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
    from hyperflare_recipes.components import qsa_output_gate as qog

    entered: list[torch.device] = []

    @contextlib.contextmanager
    def record_device(dev):
        entered.append(dev)
        yield

    def forbid_device(dev):
        raise AssertionError(f"torch.cuda.device({dev}) must not be entered")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", record_device)

    target = torch.device("cuda", 1)
    with qog._launch_device_context(target):
        pass
    assert entered == [target]

    entered.clear()
    with qog._launch_device_context(torch.device("cpu")):
        pass
    assert entered == []

    # Escaped FakeTensor and FunctionalTensor-wrapped FakeTensor skip torch.cuda.device outside Dynamo.
    with FakeTensorMode():
        fake_c1 = torch.empty((4,), dtype=torch.bfloat16, device=target)
    monkeypatch.setattr(torch.cuda, "device", forbid_device)
    with qog._launch_device_context(target, fake_c1):
        pass
    with FunctionalTensorMode():
        wrapped = FunctionalTensor.to_functional(fake_c1)
        with qog._launch_device_context(target, wrapped):
            pass

    # Under Dynamo: unavailable CUDA and out-of-range ordinals skip torch.cuda.device,
    # while an in-range ordinal enters torch.cuda.device(target).
    monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with qog._launch_device_context(target, fake_c1):
        pass
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with qog._launch_device_context(target, fake_c1):
        pass

    entered.clear()
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", record_device)
    with qog._launch_device_context(target, fake_c1):
        assert entered == [target]
    assert entered == [target]
