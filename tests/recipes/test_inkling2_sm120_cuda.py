# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 operator integration and capability-gating tests for Inkling 2."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import (
    inkling2_relative_decode_ops as decode_ops,
    inkling2_relative_prefill_ops as prefill_ops,
    inkling2_router_ops as router_ops,
    inkling2_vec_residual as vec_res_ops,
)
from hyperflare_recipes.components.native_operator import is_sm120, is_sm121, is_sm12x, load_b12x_symbol


# ---------------------------------------------------------------------------
# CPU capability-gating and fallback tests (always run, no GPU required).


def test_sm120_capability_gating_rejects_non_sm120(monkeypatch):
    assert not is_sm120(torch.device("cpu"))
    assert not is_sm121(torch.device("cpu"))
    assert not is_sm12x(torch.device("cpu"))

    class FakeTensor:
        def __init__(self, shape, dtype, stride=None, ptr=256):
            self.shape = shape
            self.dtype = dtype
            self._stride = stride if stride is not None else ((shape[-1], 1) if len(shape) == 2 else (1,) * len(shape))
            self._ptr = ptr
            self.device = torch.device("cuda:0")
            self.ndim = len(shape)

        def stride(self, dim=None):
            return self._stride if dim is None else self._stride[dim]

        def data_ptr(self):
            return self._ptr

        def element_size(self):
            return 2 if self.dtype == torch.bfloat16 else (4 if self.dtype == torch.float32 else 1)

        def is_contiguous(self):
            return True

    decode_calls = []
    prefill_calls = []

    class FakeDecodeMod:
        @staticmethod
        def supports(**kwargs):
            decode_calls.append(kwargs)
            return True

    class FakePrefillMod:
        @staticmethod
        def supports(**kwargs):
            prefill_calls.append(kwargs)
            return True

    monkeypatch.setattr(decode_ops, "load_b12x_symbol", lambda *_a: FakeDecodeMod)
    monkeypatch.setattr(prefill_ops, "load_b12x_symbol", lambda *_a: FakePrefillMod)

    q = FakeTensor((4, 24, 128), torch.bfloat16, stride=(24 * 128, 128, 1))
    kv = FakeTensor((4, 4, 128), torch.bfloat16, stride=(4 * 128, 128, 1))
    kc = FakeTensor((2, 1152, 4, 128), torch.float8_e4m3fn, stride=(1152 * 4 * 128, 4 * 128, 128, 1))
    kc_paged = FakeTensor((2, 128, 4, 128), torch.float8_e4m3fn, stride=(128 * 4 * 128, 4 * 128, 128, 1))
    bias = FakeTensor((4, 24, 1024), torch.bfloat16, stride=(24 * 1024, 1024, 1))
    sink = FakeTensor((4, 24), torch.bfloat16, stride=(24, 1))

    # SM121 (12, 1) is not SM120, but satisfies SM12x for relative decode and relative prefill guards.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 1))
    assert not is_sm120(torch.device("cuda:0"))
    assert is_sm121(torch.device("cuda:0"))
    assert is_sm12x(torch.device("cuda:0"))
    assert decode_ops.supports_relative_decode(
        query=q, key_cache=kc, value_cache=kc, is_window=True, commit_ring=True,
        window=1024, rel_extent=1024, max_q_per_req=1,
        new_key=kv, new_value=kv, relative_logits=bias, gate=q, sink=sink, gated=q,
    )
    assert prefill_ops.supports_relative_prefill(
        query=q, key_cache=kc_paged, value_cache=kc_paged, relative_logits=bias,
        gate=q, sink=sink, gated=q, window=-1,
    )
    assert len(decode_calls) == 1
    assert len(prefill_calls) == 1

    # Non-SM12x capability rejects relative attention, split-K router, and vectorized residual mix
    # before querying b12x support hooks.
    src = FakeTensor((4, 2304), torch.bfloat16, stride=(2304, 1))
    w = FakeTensor((128, 2304), torch.bfloat16, stride=(2304, 1))
    b = FakeTensor((128,), torch.float32, stride=(1,))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (10, 3))
    assert not is_sm120(torch.device("cuda:0"))
    assert not is_sm121(torch.device("cuda:0"))
    assert not is_sm12x(torch.device("cuda:0"))
    assert not decode_ops.supports_relative_decode(
        query=q, key_cache=kc, value_cache=kc, is_window=True, commit_ring=True,
        window=1024, rel_extent=1024, max_q_per_req=1,
        new_key=kv, new_value=kv, relative_logits=bias, gate=q, sink=sink, gated=q,
    )
    assert not prefill_ops.supports_relative_prefill(
        query=q, key_cache=kc_paged, value_cache=kc_paged, relative_logits=bias,
        gate=q, sink=sink, gated=q, window=-1,
    )
    assert len(decode_calls) == 1
    assert len(prefill_calls) == 1
    assert not router_ops.splitk_router_eligible(src, w, b, top_k=8)
    assert not vec_res_ops.supports_vec_residual_mix(4, 2304, 2, torch.device("cuda:0"))


def test_sm120_missing_b12x_symbol_falls_back_cleanly(monkeypatch):
    assert load_b12x_symbol("b12x.nonexistent_sm120_module") is None
    assert load_b12x_symbol("b12x.preparation", "NonExistentSm120Symbol") is None

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 0))
    monkeypatch.setattr(decode_ops, "load_b12x_symbol", lambda *_a: None)
    monkeypatch.setattr(prefill_ops, "load_b12x_symbol", lambda *_a: None)
    monkeypatch.setattr(router_ops, "load_b12x_symbol", lambda *_a: None)
    monkeypatch.setattr(vec_res_ops, "load_b12x_symbol", lambda *_a: None)

    fake = SimpleNamespace(
        device=torch.device("cuda:0"),
        shape=(4, 2304),
        dtype=torch.bfloat16,
        ndim=2,
        stride=lambda d=None: (2304, 1) if d is None else (2304, 1)[d],
        data_ptr=lambda: 256,
        element_size=lambda: 2,
        is_contiguous=lambda: True,
    )
    assert is_sm120(torch.device("cuda:0"))
    assert not decode_ops.supports_relative_decode(
        query=fake, key_cache=fake, value_cache=fake, is_window=True, commit_ring=True,
        window=1024, rel_extent=1024, max_q_per_req=1,
    )
    assert not prefill_ops.supports_relative_prefill(
        query=fake, key_cache=fake, value_cache=fake, relative_logits=fake,
        gate=fake, sink=fake, gated=fake, window=-1,
    )
    assert not router_ops.splitk_router_eligible(fake, fake, fake, top_k=8)
    assert not vec_res_ops.supports_vec_residual_mix(4, 2304, 2, torch.device("cuda:0"))


def _make_router_fake(shape, dtype, *, ptr=256, contiguous=True, device=None):
    numel = 1
    for dim in shape:
        numel *= dim
    return SimpleNamespace(
        device=torch.device("cuda:0") if device is None else device,
        shape=shape,
        ndim=len(shape),
        dtype=dtype,
        numel=lambda n=numel: n,
        is_contiguous=lambda: contiguous,
        data_ptr=lambda: ptr,
    )


def test_splitk_router_rejects_zero_and_single_split_hidden(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 0))
    monkeypatch.setattr(router_ops, "load_b12x_symbol", lambda *_a: object())

    assert router_ops._splitk_router_splits(0) == 0
    assert router_ops._splitk_router_splits(64) == 1
    assert router_ops._splitk_router_splits(128) == 2

    for hidden in (0, 64):
        src = _make_router_fake((4, hidden), torch.bfloat16)
        weight = _make_router_fake((128, hidden), torch.bfloat16)
        bias = _make_router_fake((128,), torch.float32)
        assert not router_ops.splitk_router_eligible(src, weight, bias, top_k=8)
        with pytest.raises(ValueError, match="splits"):
            router_ops.PreparedInkling2SplitKRouter(
                src, weight, bias,
                session=None, name="invalid_hidden", route_scale=2.5,
            )


def test_splitk_router_rejects_invalid_experts(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 0))
    monkeypatch.setattr(router_ops, "load_b12x_symbol", lambda *_a: object())

    hidden = 256
    src = _make_router_fake((4, hidden), torch.bfloat16)
    for experts in (0, 8, 20, 1040):
        weight = _make_router_fake((experts, hidden), torch.bfloat16)
        bias = _make_router_fake((experts,), torch.float32)
        assert not router_ops.splitk_router_eligible(src, weight, bias, top_k=8)
        with pytest.raises(ValueError, match="experts"):
            router_ops.PreparedInkling2SplitKRouter(
                src, weight, bias,
                session=None, name="invalid_experts", route_scale=2.5,
            )

    max_weight = _make_router_fake((1024, hidden), torch.bfloat16)
    max_bias = _make_router_fake((1024,), torch.float32)
    assert router_ops.splitk_router_eligible(src, max_weight, max_bias, top_k=8)


def test_splitk_router_rejects_geometry_mismatches(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 0))
    monkeypatch.setattr(router_ops, "load_b12x_symbol", lambda *_a: object())

    good_src = _make_router_fake((4, 256), torch.bfloat16)
    good_weight = _make_router_fake((128, 256), torch.bfloat16)
    good_bias = _make_router_fake((128,), torch.float32)
    assert router_ops.splitk_router_eligible(good_src, good_weight, good_bias, top_k=8)

    bad_cases = (
        (_make_router_fake((1, 4, 256), torch.bfloat16), good_weight, good_bias, "source"),
        (_make_router_fake((9, 256), torch.bfloat16), good_weight, good_bias, "tokens"),
        (good_src, _make_router_fake((128, 192), torch.bfloat16), good_bias, "weight"),
        (good_src, _make_router_fake((1, 128, 256), torch.bfloat16), good_bias, "weight"),
        (good_src, good_weight, _make_router_fake((1, 128), torch.float32), "bias"),
        (good_src, good_weight, _make_router_fake((64,), torch.float32), "bias"),
        (good_src, _make_router_fake((128, 256), torch.bfloat16, device=torch.device("cpu")), good_bias, "reside"),
        (good_src, good_weight, _make_router_fake((128,), torch.float32, device=torch.device("cpu")), "reside"),
        (good_src, _make_router_fake((128, 256), torch.float16), good_bias, "BF16"),
        (good_src, good_weight, _make_router_fake((128,), torch.bfloat16), "FP32"),
        (good_src, _make_router_fake((128, 256), torch.bfloat16, contiguous=False), good_bias, "contiguous"),
        (good_src, _make_router_fake((128, 256), torch.bfloat16, ptr=258), good_bias, "16-byte aligned"),
    )
    for src, weight, bias, match in bad_cases:
        assert not router_ops.splitk_router_eligible(src, weight, bias, top_k=8)
        with pytest.raises(ValueError, match=match):
            router_ops.PreparedInkling2SplitKRouter(
                src, weight, bias,
                session=None, name="bad_geometry", route_scale=2.5,
            )


def test_splitk_router_branch_skips_router_scratch_allocation(monkeypatch):
    import hyperflare_recipes.recipes.inkling2.mini_decoder as mini_decoder
    from hyperflare_recipes.components.moe import RouterScratch

    constructed = []

    class FakeSplitKRouter:
        def __init__(self, source, weight, bias, *, session, name, route_scale, num_valid_tokens=None, examples=None):
            constructed.append((source, weight, bias, session, name, route_scale, num_valid_tokens, examples))

        def functional(self, *, session=None):
            return ("functional", session)

    monkeypatch.setattr(mini_decoder, "splitk_router_eligible", lambda *_a, **_kw: True)
    monkeypatch.setattr(mini_decoder, "PreparedInkling2SplitKRouter", FakeSplitKRouter)
    monkeypatch.setattr(
        RouterScratch,
        "allocate",
        classmethod(lambda cls, *_a, **_kw: (_ for _ in ()).throw(AssertionError("RouterScratch should not allocate"))),
    )

    layer = object.__new__(mini_decoder.PreparedLoopLayer)
    src = torch.zeros((4, 256), dtype=torch.bfloat16)
    weights = SimpleNamespace(
        router=torch.zeros((128, 256), dtype=torch.bfloat16),
        correction=torch.zeros((128,), dtype=torch.float32),
    )
    text = SimpleNamespace(experts=128, experts_per_token=8, route_scale=2.5)
    meta = SimpleNamespace(live_counts=torch.tensor([4], dtype=torch.int32))
    examples = {}

    routes = layer._build_router(
        src, weights, text, meta, tokens=4, session="sess", name="layer0", example=None, examples=examples,
    )
    assert routes is None
    assert layer.router is None
    assert layer.router_projection is None
    assert layer.splitk_router == ("functional", "sess")
    assert len(constructed) == 1
    assert constructed[0][4] == "layer0.splitk_router"
    assert constructed[0][7] is examples


def test_splitk_router_validates_runtime_source():
    op = object.__new__(router_ops.PreparedInkling2SplitKRouter)
    op.tokens, op.hidden = 4, 256
    op.device = torch.device("cpu")
    op.has_valid_tokens = False

    good = torch.zeros((4, 256), dtype=torch.bfloat16)
    op._validate_runtime_source(good)

    with pytest.raises(ValueError, match="16-byte aligned"):
        op(torch.zeros((4, 256), dtype=torch.float32))
    with pytest.raises(ValueError, match="16-byte aligned"):
        op(torch.zeros((2, 256), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="16-byte aligned"):
        op(torch.zeros((256, 4), dtype=torch.bfloat16).t())
    flat = torch.zeros((4 * 256 + 1,), dtype=torch.bfloat16)
    misaligned = flat[1:].view(4, 256)
    assert misaligned.is_contiguous()
    assert misaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        op(misaligned)

    op.has_valid_tokens = True
    op._validate_runtime_valid_tokens(torch.tensor([4], dtype=torch.int32))
    with pytest.raises(ValueError, match="num_valid_tokens"):
        op(good, num_valid_tokens=torch.tensor([4], dtype=torch.int64))
    with pytest.raises(ValueError, match="num_valid_tokens"):
        op(good, num_valid_tokens=torch.tensor([4, 2], dtype=torch.int32))
    with pytest.raises(ValueError, match="num_valid_tokens"):
        op(good, num_valid_tokens=torch.empty((1,), dtype=torch.int32, device="meta"))


def test_vec_residual_mix_validates_session_and_alignment(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 0))
    monkeypatch.setattr(vec_res_ops, "load_b12x_symbol", lambda *_a: object())

    dev = torch.device("cuda:0")
    assert vec_res_ops.supports_vec_residual_mix(1, 256, 2, dev)
    assert vec_res_ops.supports_vec_residual_mix(32, 2304, 2, dev)
    for bad_sources in (0, 1, 3, 4, 8):
        assert not vec_res_ops.supports_vec_residual_mix(4, 2304, bad_sources, dev)
    for bad_hidden in (0, 128, 2560, 4608):
        assert not vec_res_ops.supports_vec_residual_mix(4, bad_hidden, 2, dev)
    for bad_tokens in (0, 33):
        assert not vec_res_ops.supports_vec_residual_mix(bad_tokens, 2304, 2, dev)

    def make_fake(shape, dtype, *, ptr=256, contiguous=True):
        return SimpleNamespace(
            device=dev,
            shape=shape,
            dtype=dtype,
            is_contiguous=lambda: contiguous,
            data_ptr=lambda: ptr,
        )

    aligned_src = make_fake((4, 256), torch.bfloat16, ptr=256)
    unaligned_src = make_fake((4, 256), torch.bfloat16, ptr=258)
    aligned_q = make_fake((1, 256), torch.float32, ptr=256)
    unaligned_q = make_fake((1, 256), torch.float32, ptr=260)
    norms = (make_fake((256,), torch.bfloat16, ptr=256),)

    with pytest.raises(ValueError, match="session"):
        vec_res_ops.PreparedVecResidualMix(
            aligned_src, aligned_q, norms, sources=2, eps=1e-6, addend=False, session=None, name="no_session",
        )
    with pytest.raises(ValueError, match="sources == 2"):
        vec_res_ops.PreparedVecResidualMix(
            aligned_src, aligned_q, norms, sources=3, eps=1e-6, addend=False, session=object(), name="bad_sources",
        )
    with pytest.raises(ValueError, match="hidden <= 2304"):
        vec_res_ops.PreparedVecResidualMix(
            make_fake((4, 4608), torch.bfloat16, ptr=256),
            make_fake((1, 4608), torch.float32, ptr=256),
            (make_fake((4608,), torch.bfloat16, ptr=256),),
            sources=2, eps=1e-6, addend=False, session=object(), name="bad_hidden",
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        vec_res_ops.PreparedVecResidualMix(
            unaligned_src, aligned_q, norms, sources=2, eps=1e-6, addend=False, session=object(), name="bad_src",
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        vec_res_ops.PreparedVecResidualMix(
            aligned_src, unaligned_q, norms, sources=2, eps=1e-6, addend=False, session=object(), name="bad_q",
        )
    with pytest.raises(ValueError, match="queries"):
        vec_res_ops.PreparedVecResidualMix(
            aligned_src, make_fake((2, 256), torch.float32, ptr=256), norms,
            sources=2, eps=1e-6, addend=False, session=object(), name="bad_q_streams",
        )
    with pytest.raises(ValueError, match="queries"):
        vec_res_ops.PreparedVecResidualMix(
            aligned_src, make_fake((1, 128), torch.float32, ptr=256), norms,
            sources=2, eps=1e-6, addend=False, session=object(), name="bad_q_hidden",
        )
    with pytest.raises(ValueError, match="norm"):
        vec_res_ops.PreparedVecResidualMix(
            aligned_src, aligned_q, (make_fake((128,), torch.bfloat16, ptr=256),),
            sources=2, eps=1e-6, addend=False, session=object(), name="bad_norm_hidden",
        )
    with pytest.raises(ValueError, match="norm"):
        vec_res_ops.PreparedVecResidualMix(
            aligned_src, aligned_q, (make_fake((1, 256), torch.bfloat16, ptr=256),),
            sources=2, eps=1e-6, addend=False, session=object(), name="bad_norm_ndim",
        )
    with pytest.raises(ValueError, match="norm"):
        vec_res_ops.PreparedVecResidualMix(
            aligned_src, make_fake((0, 256), torch.float32, ptr=256), (),
            sources=2, eps=1e-6, addend=False, session=object(), name="empty_norms",
        )

    # Verify runtime guard catches wrong source count, addend mismatch, wrong dtype, non-contiguity, and misalignment outside tracing.
    op = object.__new__(vec_res_ops.PreparedVecResidualMix)
    op.tokens, op.hidden, op.sources, op.addend = 4, 256, 2, False
    op.weight = SimpleNamespace(device=torch.device("cpu"))
    good = torch.zeros((4, 256), dtype=torch.bfloat16)
    op._validate_runtime_tensor(good, "source")
    with pytest.raises(ValueError, match="expected 2 sources"):
        op((good,))
    with pytest.raises(ValueError, match="does not accept an addend"):
        op((good, good), addend=good)
    op.addend = True
    with pytest.raises(ValueError, match="expected an addend"):
        op((good, good), addend=None)
    with pytest.raises(ValueError, match="source"):
        op._validate_runtime_tensor(torch.zeros((4, 256), dtype=torch.float32), "source")
    with pytest.raises(ValueError, match="source"):
        op._validate_runtime_tensor(torch.zeros((256, 4), dtype=torch.bfloat16).t(), "source")
    unaligned_slice = torch.zeros((4, 257), dtype=torch.bfloat16)[:, 1:]
    with pytest.raises(ValueError, match="addend"):
        op._validate_runtime_tensor(unaligned_slice, "addend")


def test_supports_relative_prefill_precheck_without_examples(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 0))
    calls = []

    class FakePrefillMod:
        @staticmethod
        def supports(**kwargs):
            calls.append(kwargs)
            return True

    monkeypatch.setattr(prefill_ops, "load_b12x_symbol", lambda *_a: FakePrefillMod)

    class FakeTensor:
        def __init__(self, shape, dtype, stride, ptr=256, device=None):
            self.shape = shape
            self.dtype = dtype
            self._stride = stride
            self._ptr = ptr
            self.device = torch.device("cuda:0") if device is None else device
            self.ndim = len(shape)

        def stride(self, dim=None):
            return self._stride if dim is None else self._stride[dim]

        def data_ptr(self):
            return self._ptr

        def element_size(self):
            return 2 if self.dtype == torch.bfloat16 else 1

    q = FakeTensor((128, 24, 128), torch.bfloat16, (24 * 128, 128, 1))
    kc = FakeTensor((4, 128, 4, 128), torch.float8_e4m3fn, (128 * 4 * 128, 4 * 128, 128, 1))
    assert prefill_ops.supports_relative_prefill(
        query=q, gate=q, gated=q, window=1024, rel_extent=1024, num_kv_heads=4, staged_cap=1152,
    )
    assert len(calls) == 1
    assert calls[0]["page_size"] == 64
    assert calls[0]["window_left"] == 1023
    # Undersized staged_cap must be rejected before touching b12x.
    assert not prefill_ops.supports_relative_prefill(
        query=q, gate=q, gated=q, window=1024, rel_extent=1024, num_kv_heads=4, staged_cap=1088,
    )
    assert len(calls) == 1
    # Cross-device gate, gated, key_cache, and value_cache must be rejected before touching b12x.
    other_q = FakeTensor((128, 24, 128), torch.bfloat16, (24 * 128, 128, 1), device=torch.device("cuda:1"))
    other_kc = FakeTensor((4, 128, 4, 128), torch.float8_e4m3fn, (128 * 4 * 128, 4 * 128, 128, 1), device=torch.device("cuda:1"))
    assert not prefill_ops.supports_relative_prefill(
        query=q, gate=other_q, gated=q, window=1024, rel_extent=1024, num_kv_heads=4, staged_cap=1152,
    )
    assert not prefill_ops.supports_relative_prefill(
        query=q, gate=q, gated=other_q, window=1024, rel_extent=1024, num_kv_heads=4, staged_cap=1152,
    )
    assert not prefill_ops.supports_relative_prefill(
        query=q, key_cache=other_kc, value_cache=kc, gate=q, gated=q, window=-1, rel_extent=1024,
    )
    assert not prefill_ops.supports_relative_prefill(
        query=q, key_cache=kc, value_cache=other_kc, gate=q, gated=q, window=-1, rel_extent=1024,
    )
    assert len(calls) == 1


def test_supports_relative_decode_rejects_head_dim_mismatch(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 0))
    calls = []

    class FakeDecodeMod:
        @staticmethod
        def supports(**kwargs):
            calls.append(kwargs)
            return True

    monkeypatch.setattr(decode_ops, "load_b12x_symbol", lambda *_a: FakeDecodeMod)

    class FakeTensor:
        def __init__(self, shape, dtype, stride, ptr=256):
            self.shape = shape
            self.dtype = dtype
            self._stride = stride
            self._ptr = ptr
            self.device = torch.device("cuda:0")
            self.ndim = len(shape)

        def stride(self, dim=None):
            return self._stride if dim is None else self._stride[dim]

        def data_ptr(self):
            return self._ptr

        def element_size(self):
            return 2 if self.dtype == torch.bfloat16 else 1

    q = FakeTensor((4, 24, 128), torch.bfloat16, (24 * 128, 128, 1))
    kc_match = FakeTensor((2, 1152, 4, 128), torch.float8_e4m3fn, (1152 * 4 * 128, 4 * 128, 128, 1))
    kc_mismatch = FakeTensor((2, 1152, 4, 64), torch.float8_e4m3fn, (1152 * 4 * 64, 4 * 64, 64, 1))

    assert decode_ops.supports_relative_decode(
        query=q, key_cache=kc_match, value_cache=kc_match,
        is_window=True, commit_ring=True, window=1024, rel_extent=1024, max_q_per_req=1,
    )
    assert len(calls) == 1
    assert not decode_ops.supports_relative_decode(
        query=q, key_cache=kc_mismatch, value_cache=kc_mismatch,
        is_window=True, commit_ring=True, window=1024, rel_extent=1024, max_q_per_req=1,
    )
    assert len(calls) == 1


def test_supports_relative_decode_rejects_non_bf16_operands(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 0))
    calls = []

    class FakeDecodeMod:
        @staticmethod
        def supports(**kwargs):
            calls.append(kwargs)
            return True

    monkeypatch.setattr(decode_ops, "load_b12x_symbol", lambda *_a: FakeDecodeMod)

    class FakeTensor:
        def __init__(self, shape, dtype, stride, ptr=256, device=None):
            self.shape = shape
            self.dtype = dtype
            self._stride = stride
            self._ptr = ptr
            self.device = torch.device("cuda:0") if device is None else device
            self.ndim = len(shape)

        def stride(self, dim=None):
            return self._stride if dim is None else self._stride[dim]

        def data_ptr(self):
            return self._ptr

        def element_size(self):
            return 2 if self.dtype in (torch.bfloat16, torch.float16) else (4 if self.dtype == torch.float32 else 1)

    q_bf16 = FakeTensor((4, 24, 128), torch.bfloat16, (24 * 128, 128, 1))
    kv_bf16 = FakeTensor((4, 4, 128), torch.bfloat16, (4 * 128, 128, 1))
    kc = FakeTensor((2, 1152, 4, 128), torch.float8_e4m3fn, (1152 * 4 * 128, 4 * 128, 128, 1))
    base_kwargs = dict(
        query=q_bf16,
        key_cache=kc,
        value_cache=kc,
        is_window=True,
        commit_ring=True,
        window=1024,
        rel_extent=1024,
        max_q_per_req=1,
        new_key=kv_bf16,
        new_value=kv_bf16,
        gate=q_bf16,
        gated=q_bf16,
    )
    assert decode_ops.supports_relative_decode(**base_kwargs)
    assert len(calls) == 1

    bad_q = FakeTensor((4, 24, 128), torch.float16, (24 * 128, 128, 1))
    bad_kv = FakeTensor((4, 4, 128), torch.float16, (4 * 128, 128, 1))
    other_dev = torch.device("cuda:1")
    other_q = FakeTensor((4, 24, 128), torch.bfloat16, (24 * 128, 128, 1), device=other_dev)
    other_kv = FakeTensor((4, 4, 128), torch.bfloat16, (4 * 128, 128, 1), device=other_dev)
    other_kc = FakeTensor((2, 1152, 4, 128), torch.float8_e4m3fn, (1152 * 4 * 128, 4 * 128, 128, 1), device=other_dev)
    for field, bad_tensor in (
        ("query", bad_q),
        ("new_key", bad_kv),
        ("new_value", bad_kv),
        ("gate", bad_q),
        ("gated", bad_q),
        ("key_cache", other_kc),
        ("value_cache", other_kc),
        ("new_key", other_kv),
        ("new_value", other_kv),
        ("gate", other_q),
        ("gated", other_q),
    ):
        kwargs = dict(base_kwargs)
        kwargs[field] = bad_tensor
        assert not decode_ops.supports_relative_decode(**kwargs), f"expected {field} rejection"
    assert len(calls) == 1

    good_rel = FakeTensor((4, 24, 1024), torch.bfloat16, (24 * 1024, 1024, 1))
    good_sink_2d = FakeTensor((4, 24), torch.bfloat16, (24, 1))
    good_sink_1d = FakeTensor((24,), torch.bfloat16, (1,))
    assert decode_ops.supports_relative_decode(**base_kwargs, relative_logits=good_rel, sink=good_sink_2d)
    assert decode_ops.supports_relative_decode(**base_kwargs, relative_logits=good_rel, sink=good_sink_1d)
    assert len(calls) == 3

    for bad_rel in (
        FakeTensor((4, 24, 1024), torch.float16, (24 * 1024, 1024, 1)),
        FakeTensor((4, 24, 1024), torch.bfloat16, (24 * 1024, 1024, 2)),
        FakeTensor((), torch.bfloat16, ()),
        FakeTensor((96, 1024), torch.bfloat16, (1024, 1)),
        FakeTensor((2, 24, 1024), torch.bfloat16, (24 * 1024, 1024, 1)),
        FakeTensor((4, 24, 512), torch.bfloat16, (24 * 512, 512, 1)),
    ):
        assert not decode_ops.supports_relative_decode(**base_kwargs, relative_logits=bad_rel, sink=good_sink_2d)
    for bad_sink in (
        FakeTensor((4, 24), torch.float32, (24, 1)),
        FakeTensor((4, 24), torch.bfloat16, (24, 2)),
        FakeTensor((), torch.bfloat16, ()),
        FakeTensor((1, 4, 24), torch.bfloat16, (96, 24, 1)),
        FakeTensor((4, 16), torch.bfloat16, (16, 1)),
        FakeTensor((2, 24), torch.bfloat16, (24, 1)),
    ):
        assert not decode_ops.supports_relative_decode(**base_kwargs, relative_logits=good_rel, sink=bad_sink)
    assert len(calls) == 3


def test_prepared_relative_decode_validates_relative_logits_and_sink():
    device = torch.device("cpu")
    query = torch.zeros((4, 24, 128), dtype=torch.bfloat16, device=device)
    new_kv = torch.zeros((4, 4, 128), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((2, 1152, 4, 128), dtype=torch.float8_e4m3fn, device=device)
    metadata = SimpleNamespace(starts=torch.zeros((2,), dtype=torch.int64, device=device))
    good_rel = torch.zeros((4, 24, 1024), dtype=torch.bfloat16, device=device)
    good_sink = torch.zeros((4, 24), dtype=torch.bfloat16, device=device)
    base_kwargs = dict(
        query=query,
        new_key=new_kv,
        new_value=new_kv,
        key_cache=cache,
        value_cache=cache,
        metadata=metadata,
        relative_logits=good_rel,
        gate=query,
        sink=good_sink,
        gated=query,
        is_window=True,
        commit_ring=True,
        window=1024,
        softmax_scale=128 ** -0.5,
        max_q_per_req=2,
        session=object(),
        workspace=object(),
        name="bad_rel_decode",
    )

    for bad_rel in (
        torch.zeros((4, 24, 1024), dtype=torch.float16, device=device),
        torch.zeros((4, 24, 2048), dtype=torch.bfloat16, device=device)[..., ::2],
        torch.zeros((), dtype=torch.bfloat16, device=device),
        torch.zeros((96, 1024), dtype=torch.bfloat16, device=device),
        torch.zeros((2, 24, 1024), dtype=torch.bfloat16, device=device),
        torch.zeros((4, 24, 1024), dtype=torch.bfloat16, device="meta"),
    ):
        with pytest.raises(ValueError, match="relative_logits"):
            decode_ops.PreparedRelativeDecodeAttention(**{**base_kwargs, "relative_logits": bad_rel})

    for bad_sink in (
        torch.zeros((4, 24), dtype=torch.float32, device=device),
        torch.zeros((4, 48), dtype=torch.bfloat16, device=device)[:, ::2],
        torch.zeros((), dtype=torch.bfloat16, device=device),
        torch.zeros((1, 4, 24), dtype=torch.bfloat16, device=device),
        torch.zeros((4, 16), dtype=torch.bfloat16, device=device),
        torch.zeros((2, 24), dtype=torch.bfloat16, device=device),
        torch.zeros((4, 24), dtype=torch.bfloat16, device="meta"),
    ):
        with pytest.raises(ValueError, match="sink"):
            decode_ops.PreparedRelativeDecodeAttention(**{**base_kwargs, "sink": bad_sink})

    prefill_kwargs = dict(
        query=query,
        key_cache=cache,
        value_cache=cache,
        lengths=torch.tensor([2, 2], dtype=torch.int32, device=device),
        relative_logits=good_rel,
        gate=query,
        sink=good_sink,
        gated=query,
        window=1024,
        softmax_scale=128 ** -0.5,
        session=object(),
        workspace=object(),
        name="bad_rel_prefill",
    )
    for bad_rel in (
        torch.zeros((4, 24, 1024), dtype=torch.float16, device=device),
        torch.zeros((4, 24, 2048), dtype=torch.bfloat16, device=device)[..., ::2],
        torch.zeros((), dtype=torch.bfloat16, device=device),
        torch.zeros((2, 24, 1024), dtype=torch.bfloat16, device=device),
        torch.zeros((4, 24, 1024), dtype=torch.bfloat16, device="meta"),
    ):
        with pytest.raises(ValueError, match="relative_logits"):
            prefill_ops.PreparedRelativePrefillAttention(**{**prefill_kwargs, "relative_logits": bad_rel})
    for bad_sink in (
        torch.zeros((4, 24), dtype=torch.float32, device=device),
        torch.zeros((4, 48), dtype=torch.bfloat16, device=device)[:, ::2],
        torch.zeros((), dtype=torch.bfloat16, device=device),
        torch.zeros((2, 24), dtype=torch.bfloat16, device=device),
        torch.zeros((4, 24), dtype=torch.bfloat16, device="meta"),
    ):
        with pytest.raises(ValueError, match="sink"):
            prefill_ops.PreparedRelativePrefillAttention(**{**prefill_kwargs, "sink": bad_sink})


def test_persistent_zero_buffer_deduplicates_in_examples():
    from hyperflare_recipes.components.native_operator import persistent_scalar_i32, persistent_zero_buffer

    examples = {}
    a = persistent_zero_buffer(examples, (1, 1), torch.int32, torch.device("cpu"))
    b = persistent_zero_buffer(examples, (1, 1), torch.int32, torch.device("cpu"))
    c = persistent_zero_buffer(examples, (1,), torch.int64, torch.device("cpu"))
    assert a is b
    assert a.data_ptr() == b.data_ptr()
    assert a is not c
    assert a.item() == 0
    assert c.item() == 0

    s1 = persistent_scalar_i32(examples, 8, torch.device("cpu"))
    s2 = persistent_scalar_i32(examples, 8, torch.device("cpu"))
    s3 = persistent_scalar_i32(examples, 4, torch.device("cpu"))
    assert s1 is s2
    assert s1.data_ptr() == s2.data_ptr()
    assert s1 is not s3
    assert s1.dtype == torch.int32 and s1.shape == (1,) and s1.item() == 8
    assert s3.dtype == torch.int32 and s3.shape == (1,) and s3.item() == 4


@pytest.mark.parametrize(
    "is_window,commit_ring,expected_dtype",
    [
        (True, True, torch.uint8),
        (False, False, torch.uint8),
        (True, False, torch.float8_e4m3fn),
    ],
)
def test_relative_decode_staging_placeholders_are_distinct_temporaries(
    monkeypatch, is_window, commit_ring, expected_dtype
):
    """PreparedRelativeDecodeAttention never shares a persistent buffer across mutated staging args."""
    import sys
    from types import ModuleType

    import b12x.attention

    batch, max_q, q_heads, kv_heads, head_dim = 2, 1 if commit_ring else 4, 24, 4, 128
    tokens = batch * max_q
    page_or_window = 1152 if is_window else 64
    rel_extent = 1024

    captured_requests = []
    finalizers = []
    executed_calls = []

    class FakePlan:
        handle = 17

        def request(self, *, name, prepare_call, benchmark_call):
            req = SimpleNamespace(name=name, prepare_call=prepare_call, benchmark_call=benchmark_call)
            captured_requests.append(req)
            return req

        def scratch_specs(self):
            return ()

    fake_prep_mod = ModuleType("b12x.attention.relative_decode._preparation")
    fake_prep_mod.scratch_specs = lambda _query, _config, _device: ()

    fake_rel_mod = ModuleType("b12x.attention.relative_decode")
    fake_rel_mod.Caps = lambda **kwargs: SimpleNamespace(**kwargs)
    fake_rel_mod.plan = lambda _caps: FakePlan()
    fake_rel_mod._preparation = fake_prep_mod

    # Patch the attribute on b12x.attention before inserting into sys.modules so
    # monkeypatch snapshots the real module (or absent attribute) rather than
    # resolving fake_rel_mod via lazy __getattr__ and restoring it on teardown.
    monkeypatch.setattr(b12x.attention, "relative_decode", fake_rel_mod, raising=False)
    monkeypatch.setitem(sys.modules, "b12x.attention.relative_decode", fake_rel_mod)
    monkeypatch.setitem(sys.modules, "b12x.attention.relative_decode._preparation", fake_prep_mod)
    monkeypatch.setattr(decode_ops, "declare", lambda _session, _reqs: None)
    monkeypatch.setattr(decode_ops, "register_finalizer", lambda _session, fn: finalizers.append(fn))
    monkeypatch.setattr(decode_ops, "benchmark_resource", lambda _session, _key, fn: fn())
    monkeypatch.setattr(decode_ops, "prime_owners", lambda _ws, _sc, _binding: ())
    monkeypatch.setattr(decode_ops, "resolve_scratch", lambda _specs, _ws: [])
    monkeypatch.setattr(decode_ops, "_execute_relative_decode", lambda *args: executed_calls.append(args))

    device = torch.device("cpu")
    query = torch.zeros((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    new_k = torch.zeros((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    new_v = torch.zeros((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    key_cache = torch.zeros((2, page_or_window, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    value_cache = torch.zeros_like(key_cache)
    metadata = SimpleNamespace(starts=torch.zeros((batch,), dtype=torch.int64, device=device))
    relative_logits = torch.zeros((tokens, q_heads, rel_extent), dtype=torch.bfloat16, device=device)
    gate = torch.zeros((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    sink = torch.zeros((q_heads,), dtype=torch.bfloat16, device=device)
    gated = torch.zeros((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    examples = {}

    op = decode_ops.PreparedRelativeDecodeAttention(
        query=query,
        new_key=new_k,
        new_value=new_v,
        key_cache=key_cache,
        value_cache=value_cache,
        metadata=metadata,
        relative_logits=relative_logits,
        gate=gate,
        sink=sink,
        gated=gated,
        is_window=is_window,
        commit_ring=commit_ring,
        window=1024,
        softmax_scale=head_dim ** -0.5,
        max_q_per_req=max_q,
        session=object(),
        workspace=object(),
        name="test_rel_decode",
        examples=examples,
    )

    assert not hasattr(op, "dummy_u8")
    assert all(tensor.dtype != torch.uint8 for tensor in examples.values())
    assert len(finalizers) == 1
    finalizers[0]()

    expected_shape = (
        (batch, page_or_window + max_q, kv_heads, head_dim)
        if (is_window and not commit_ring)
        else (1, 1, kv_heads, head_dim)
    )

    # Verify benchmark inputs allocate distinct staged_k/staged_v buffers.
    assert len(captured_requests) == 1
    bench_bindings = []
    fake_state = SimpleNamespace(
        query=None,
        config=None,
        bind=lambda **kwargs: bench_bindings.append(kwargs) or kwargs,
        run=lambda _binding: None,
    )
    captured_requests[0].benchmark_call(fake_state)
    assert len(bench_bindings) == 1
    b_sk, b_sv = bench_bindings[0]["staged_k"], bench_bindings[0]["staged_v"]
    assert b_sk is not b_sv
    assert b_sk.data_ptr() != b_sv.data_ptr()
    assert tuple(b_sk.shape) == expected_shape and b_sk.dtype == expected_dtype
    assert tuple(b_sv.shape) == expected_shape and b_sv.dtype == expected_dtype

    # Verify runtime __call__ passes distinct invocation-local temporaries.
    page_table = torch.zeros((batch, 2), dtype=torch.int32, device=device)
    state_rows = torch.zeros((batch,), dtype=torch.int64, device=device)
    cu_seqlens_q = torch.arange(0, tokens + 1, max_q, dtype=torch.int32, device=device)
    op(
        query,
        new_key=new_k,
        new_value=new_v,
        page_table=None if is_window else page_table,
        state_rows=state_rows if is_window else None,
        starts=metadata.starts,
        cu_seqlens_q=cu_seqlens_q,
        relative_logits=relative_logits,
        gate=gate,
        sink=sink,
    )
    with pytest.raises(ValueError, match="page_table" if is_window else "state_rows"):
        op(
            query,
            new_key=new_k,
            new_value=new_v,
            page_table=page_table,
            state_rows=state_rows,
            starts=metadata.starts,
            cu_seqlens_q=cu_seqlens_q,
            relative_logits=relative_logits,
            gate=gate,
            sink=sink,
        )
    assert len(executed_calls) == 1
    call_sk, call_sv = executed_calls[0][5], executed_calls[0][6]
    assert call_sk is not call_sv
    assert call_sk.data_ptr() != call_sv.data_ptr()
    assert tuple(call_sk.shape) == expected_shape and call_sk.dtype == expected_dtype
    assert tuple(call_sv.shape) == expected_shape and call_sv.dtype == expected_dtype
    persistent_ptrs = {tensor.data_ptr() for tensor in examples.values()}
    assert call_sk.data_ptr() not in persistent_ptrs
    assert call_sv.data_ptr() not in persistent_ptrs


@pytest.mark.parametrize("kind", ["decode_window", "decode_paged", "prefill_window", "prefill_paged"])
def test_relative_attention_benchmark_calls_provide_activation_producers(monkeypatch, kind):
    """Relative decode and prefill benchmark calls supply activation producers for candidate races."""
    import sys
    from types import ModuleType

    import b12x.attention

    is_decode = kind.startswith("decode_")
    is_window = kind.endswith("_window")
    batch, q_heads, kv_heads, head_dim = 2, 8, 2, 128
    tokens = batch if is_decode else 128
    page_or_window = 128
    rel_extent = 128

    captured_requests = []
    cached_resources = {}

    class FakePlan:
        handle = 23

        def request(self, *, name, prepare_call, benchmark_call):
            req = SimpleNamespace(name=name, prepare_call=prepare_call, benchmark_call=benchmark_call)
            captured_requests.append(req)
            return req

        def scratch_specs(self):
            return ()

    mod_name = "relative_decode" if is_decode else "relative_prefill"
    ops_mod = decode_ops if is_decode else prefill_ops

    fake_prep_mod = ModuleType(f"b12x.attention.{mod_name}._preparation")
    fake_prep_mod.scratch_specs = lambda _query, _config, _device: ()

    fake_rel_mod = ModuleType(f"b12x.attention.{mod_name}")
    fake_rel_mod.Caps = lambda **kwargs: SimpleNamespace(**kwargs)
    fake_rel_mod.plan = lambda _caps: FakePlan()
    fake_rel_mod._preparation = fake_prep_mod

    monkeypatch.setattr(b12x.attention, mod_name, fake_rel_mod, raising=False)
    monkeypatch.setitem(sys.modules, f"b12x.attention.{mod_name}", fake_rel_mod)
    monkeypatch.setitem(sys.modules, f"b12x.attention.{mod_name}._preparation", fake_prep_mod)
    monkeypatch.setattr(ops_mod, "declare", lambda _session, _reqs: None)
    monkeypatch.setattr(ops_mod, "register_finalizer", lambda _session, _fn: None)
    monkeypatch.setattr(
        ops_mod,
        "benchmark_resource",
        lambda _session, key, fn: cached_resources.setdefault(key, fn()),
    )
    monkeypatch.setattr(ops_mod, "prime_owners", lambda _ws, _sc, _binding: ())
    monkeypatch.setattr(ops_mod, "resolve_scratch", lambda _specs, _ws: [])

    device = torch.device("cpu")
    query = torch.zeros((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    key_cache = torch.zeros(
        (batch if is_window else 4, page_or_window + (tokens if not is_decode and is_window else 0), kv_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    value_cache = torch.zeros_like(key_cache)
    relative_logits = torch.zeros((tokens, q_heads, rel_extent), dtype=torch.bfloat16, device=device)
    gate = torch.zeros((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    sink = torch.zeros((q_heads,), dtype=torch.bfloat16, device=device)
    gated = torch.zeros((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)

    if is_decode:
        new_k = torch.zeros((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        new_v = torch.zeros_like(new_k)
        metadata = SimpleNamespace(starts=torch.zeros((batch,), dtype=torch.int64, device=device))
        op = decode_ops.PreparedRelativeDecodeAttention(
            query=query,
            new_key=new_k,
            new_value=new_v,
            key_cache=key_cache,
            value_cache=value_cache,
            metadata=metadata,
            relative_logits=relative_logits,
            gate=gate,
            sink=sink,
            gated=gated,
            is_window=is_window,
            commit_ring=is_window,
            window=128 if is_window else 0,
            softmax_scale=head_dim ** -0.5,
            max_q_per_req=1,
            session=object(),
            workspace=object(),
            name=f"test_{kind}",
        )
    else:
        lengths = torch.full((batch,), tokens // batch, dtype=torch.int32, device=device)
        op = prefill_ops.PreparedRelativePrefillAttention(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            lengths=lengths,
            relative_logits=relative_logits,
            gate=gate,
            sink=sink,
            gated=gated,
            window=128 if is_window else 0,
            softmax_scale=head_dim ** -0.5,
            session=object(),
            workspace=object(),
            name=f"test_{kind}",
        )

    assert len(captured_requests) == 1
    req = captured_requests[0]
    bench_bindings = []
    fake_state = SimpleNamespace(
        query=None,
        config=None,
        bind=lambda **kwargs: bench_bindings.append(kwargs) or kwargs,
        run=lambda _binding: None,
    )
    bench_call = req.benchmark_call(fake_state)
    prep_call = req.prepare_call(fake_state)

    assert callable(bench_call.produce)
    assert callable(prep_call.produce)
    assert prep_call.owners == ()

    operands = bench_bindings[0]
    assert bench_call.output is operands["gated"]
    assert torch.isfinite(operands["q"]).all()
    assert float(operands["q"].abs().max()) > 0.0
    expected_q = operands["q"].clone()
    operands["q"].zero_()
    bench_call.produce()
    assert torch.equal(operands["q"], expected_q)
    assert any(isinstance(owner, torch.Tensor) and torch.equal(owner, expected_q) for owner in bench_call.owners)

    if kind == "decode_paged":
        page_table = operands["page_table"]
        cache_blocks = int(operands["k_cache"].shape[0])
        assert cache_blocks == max(batch * 2, 2)
        assert int(operands["v_cache"].shape[0]) == cache_blocks
        expected_page_table = torch.arange(batch * 2, dtype=torch.int32, device=device).view(batch, 2)
        assert page_table.dtype == torch.int32
        assert torch.equal(page_table, expected_page_table)
        assert int(page_table.min().item()) >= 0
        assert int(page_table.max().item()) < cache_blocks
        assert page_table.unique().numel() == page_table.numel()
    elif kind == "decode_window":
        assert operands["page_table"] is op.dummy_pt
        assert tuple(operands["page_table"].shape) == (1, 1)
        assert operands["page_table"].dtype == torch.int32
        assert int(operands["page_table"].item()) == 0


def test_prepared_residual_mix_skips_triton_output_declarations_for_vec_mix(monkeypatch):
    """Selecting PreparedVecResidualMix avoids declaring unused inkling.residual.output entries."""
    import hyperflare_recipes.recipes.inkling2.residual as residual_mod

    monkeypatch.setattr(residual_mod, "is_sm103", lambda _device: False)
    monkeypatch.setattr(
        residual_mod,
        "prepare_triton",
        lambda *_args, **_kwargs: SimpleNamespace(compiled="compiled_triton"),
    )

    class FakeVecMix:
        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(residual_mod, "PreparedVecResidualMix", FakeVecMix)

    device = torch.device("cpu")
    source = torch.zeros((4, 256), dtype=torch.bfloat16, device=device)
    queries = torch.zeros((3, 256), dtype=torch.float32, device=device)
    norms = tuple(torch.ones((256,), dtype=torch.bfloat16, device=device) for _ in range(3))

    monkeypatch.setattr(residual_mod, "supports_vec_residual_mix", lambda *_args: True)
    vec_examples = {}
    vec_op = residual_mod.PreparedResidualMix(
        source, queries, norms, sources=2, eps=1e-6, session=object(), name="vec_mix", examples=vec_examples,
    )
    assert isinstance(vec_op._vec_mix, FakeVecMix)
    assert vec_op.fused_compiled is None
    vec_roles = {key[0] for key in vec_examples if isinstance(key, tuple) and key}
    assert {"inkling.residual.mixture0", "inkling.residual.mixture1", "inkling.residual.mixture2"} <= vec_roles
    assert vec_roles.isdisjoint({"inkling.residual.output0", "inkling.residual.output1", "inkling.residual.output2"})

    monkeypatch.setattr(residual_mod, "supports_vec_residual_mix", lambda *_args: False)
    triton_examples = {}
    triton_op = residual_mod.PreparedResidualMix(
        source, queries, norms, sources=2, eps=1e-6, session=object(), name="triton_mix", examples=triton_examples,
    )
    assert triton_op._vec_mix is None
    assert triton_op.fused_compiled == "compiled_triton"
    triton_roles = {key[0] for key in triton_examples if isinstance(key, tuple) and key}
    assert {"inkling.residual.output0", "inkling.residual.output1", "inkling.residual.output2"} <= triton_roles

    # Real supports_vec_residual_mix selects vec mix only for sources == 2 and hidden <= 2304.
    monkeypatch.setattr(residual_mod, "supports_vec_residual_mix", vec_res_ops.supports_vec_residual_mix)
    monkeypatch.setattr(vec_res_ops, "is_sm120", lambda _device: True)
    monkeypatch.setattr(vec_res_ops, "load_b12x_symbol", lambda *_a: object())
    for hidden, sources, expect_vec in (
        (2304, 2, True),
        (2304, 1, False),
        (2304, 3, False),
        (2304, 4, False),
        (4608, 2, False),
    ):
        src = torch.zeros((4, hidden), dtype=torch.bfloat16, device=device)
        q = torch.zeros((1, hidden), dtype=torch.float32, device=device)
        ns = (torch.ones((hidden,), dtype=torch.bfloat16, device=device),)
        op = residual_mod.PreparedResidualMix(
            src, q, ns, sources=sources, eps=1e-6, session=object(), name=f"mix_{hidden}_{sources}", examples={},
        )
        assert (op._vec_mix is not None) is expect_vec
        assert (op.fused_compiled is None) is expect_vec


# ---------------------------------------------------------------------------
# SM120 CUDA operator integration tests.


def _require_sm120_cuda():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires assigned CUDA device (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available() or not is_sm120(torch.device("cuda:0")):
        pytest.skip("requires SM120 CUDA device")


def _make_session(device, arena=None):
    from ignition.preparation.tuning import RecordedPreparationSession

    session = RecordedPreparationSession(
        device=device,
        checkpoint="test-sm120",
        workload_schema="test",
        numerical_policy="test",
        autotune_effort="off",
        compile_workers=2,
    )
    if arena is not None:
        session.register_scratch(arena)
    return session


@torch.no_grad()
@pytest.mark.parametrize("tokens,valid_count", [(1, 1), (4, 4), (8, 5), (8, 0)])
def test_splitk_router_matches_prepared_router_and_masks_padding(tokens, valid_count):
    _require_sm120_cuda()
    from hyperflare_recipes.components.linear import UnquantizedProjection
    from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch

    device = torch.device("cuda:0")
    torch.manual_seed(101 + tokens * 13 + valid_count)
    hidden, experts, top_k, route_scale = 2304, 128, 8, 2.5

    source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    weight = torch.randn((experts, hidden), dtype=torch.bfloat16, device=device) * 0.25
    bias = torch.randn((experts,), dtype=torch.float32, device=device) * 0.1
    valid_tokens = torch.tensor([valid_count], dtype=torch.int32, device=device)
    logits_ex = torch.empty((tokens, experts), dtype=torch.float32, device=device)

    assert router_ops.splitk_router_eligible(source, weight, bias, top_k)

    with _make_session(device) as session:
        splitk = router_ops.PreparedInkling2SplitKRouter(
            source, weight, bias,
            session=session, name="splitk", route_scale=route_scale, num_valid_tokens=valid_tokens,
        ).functional(session=session)
        ref_proj = UnquantizedProjection(
            source, weight, torch.empty_like(logits_ex), session=session, name="ref_proj",
        ).functional(session=session)
        ref_router = PreparedRouter(
            logits_ex, RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k),
            session=session, name="ref_router", score_func="sigmoid", renormalize=True,
            routed_scaling_factor=route_scale, correction_bias=bias, num_valid_tokens=valid_tokens,
        ).functional(session=session)
        session.tune()

        actual = splitk(source, num_valid_tokens=valid_tokens)
        expected = ref_router(ref_proj(source), num_valid_tokens=valid_tokens)

    if valid_count > 0:
        assert torch.equal(actual.ids[:valid_count], expected.ids[:valid_count])
        torch.testing.assert_close(actual.weights[:valid_count], expected.weights[:valid_count], rtol=1e-4, atol=1e-4)
    if valid_count < tokens:
        assert (actual.ids[valid_count:] == -1).all()
        assert (actual.weights[valid_count:] == 0.0).all()
        assert torch.equal(actual.ids[valid_count:], expected.ids[valid_count:])
        assert torch.equal(actual.weights[valid_count:], expected.weights[valid_count:])


@torch.no_grad()
@pytest.mark.parametrize("case", ["zero_all", "equal_logits"])
def test_splitk_router_tied_inputs_match_prepared_router(case):
    """Tied selection scores break toward the highest expert index, matching PreparedRouter."""
    _require_sm120_cuda()
    from hyperflare_recipes.components.linear import UnquantizedProjection
    from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch

    device = torch.device("cuda:0")
    tokens, hidden, experts, top_k, route_scale = 4, 2304, 128, 8, 2.5
    if case == "zero_all":
        source = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        weight = torch.zeros((experts, hidden), dtype=torch.bfloat16, device=device)
        bias = torch.zeros((experts,), dtype=torch.float32, device=device)
    else:
        torch.manual_seed(919)
        source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
        base_row = torch.randn((1, hidden), dtype=torch.bfloat16, device=device) * 0.25
        # Identical weight rows produce identical logits across all experts; split bias into tied bands.
        weight = base_row.expand(experts, hidden).contiguous()
        bias = torch.zeros((experts,), dtype=torch.float32, device=device)
        bias[16:32] = 0.5
        bias[96:112] = 0.5

    valid_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
    logits_ex = torch.empty((tokens, experts), dtype=torch.float32, device=device)

    with _make_session(device) as session:
        splitk = router_ops.PreparedInkling2SplitKRouter(
            source, weight, bias,
            session=session, name="splitk_tied", route_scale=route_scale, num_valid_tokens=valid_tokens,
        ).functional(session=session)
        ref_proj = UnquantizedProjection(
            source, weight, torch.empty_like(logits_ex), session=session, name="ref_proj_tied",
        ).functional(session=session)
        ref_router = PreparedRouter(
            logits_ex, RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k),
            session=session, name="ref_router_tied", score_func="sigmoid", renormalize=True,
            routed_scaling_factor=route_scale, correction_bias=bias, num_valid_tokens=valid_tokens,
        ).functional(session=session)
        session.tune()

        actual = splitk(source, num_valid_tokens=valid_tokens)
        expected = ref_router(ref_proj(source), num_valid_tokens=valid_tokens)

    assert torch.equal(actual.ids, expected.ids)
    if case == "zero_all":
        descending = torch.arange(experts - 1, experts - 1 - top_k, -1, dtype=torch.int32, device=device)
        assert torch.equal(actual.ids, descending.unsqueeze(0).expand(tokens, top_k))
    torch.testing.assert_close(actual.weights, expected.weights, rtol=1e-4, atol=1e-4)


@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 4, 8, 32])
@pytest.mark.parametrize("streams,addend", [(1, False), (1, True), (3, False), (3, True)])
def test_vec_residual_mix_via_prepared_residual_mix_matches_triton(monkeypatch, tokens, streams, addend):
    _require_sm120_cuda()
    from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix

    device = torch.device("cuda:0")
    sources = 2
    torch.manual_seed(211 + tokens + streams * 7 + int(addend) * 19)
    hidden, eps = 2304, 1e-6
    inputs = tuple(torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) for _ in range(sources))
    add = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) if addend else None
    queries = torch.randn((streams, hidden), dtype=torch.float32, device=device) * (hidden ** -0.5)
    norms = tuple(torch.randn((hidden,), dtype=torch.bfloat16, device=device) for _ in range(streams))

    with _make_session(device) as session:
        sm120_op = PreparedResidualMix(
            inputs[0], queries, norms, sources=sources, eps=eps,
            session=session, name="sm120_mix", addend=addend,
        )
        assert sm120_op._vec_mix is not None
        session.tune()
        actual = sm120_op(inputs, addend=add)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (9, 0))
    ref_op = PreparedResidualMix(
        inputs[0], queries, norms, sources=sources, eps=eps,
        session=None, name="triton_mix", addend=addend,
    )
    assert ref_op._vec_mix is None
    expected = ref_op(inputs, addend=add)

    for s in range(streams):
        torch.testing.assert_close(actual[s], expected[s], rtol=1e-2, atol=1e-2)
        rel_l2 = (actual[s].float() - expected[s].float()).norm() / expected[s].float().norm()
        assert rel_l2.item() <= 1e-3


@torch.no_grad()
@pytest.mark.parametrize("hidden,sources", [(2304, 1), (2304, 3), (2304, 5), (4608, 2)])
def test_prepared_residual_mix_sm120_falls_back_to_triton_outside_two_source_regime(hidden, sources):
    _require_sm120_cuda()
    from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix

    device = torch.device("cuda:0")
    tokens, streams = 4, 3
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
    queries = torch.zeros((streams, hidden), dtype=torch.float32, device=device)
    norms = tuple(torch.ones((hidden,), dtype=torch.bfloat16, device=device) for _ in range(streams))

    with _make_session(device) as session:
        op = PreparedResidualMix(
            source, queries, norms, sources=sources, eps=1e-6,
            session=session, name=f"fallback_mix_{hidden}_{sources}",
        )
        assert op._vec_mix is None
        assert op.fused_compiled is not None


@torch.no_grad()
@pytest.mark.parametrize("tokens,streams,addend", [(1, 1, False), (1, 3, True), (8, 3, False), (32, 1, True)])
def test_vec_residual_mix_captures_single_cuda_graph_node(tokens, streams, addend):
    """PreparedResidualMix on SM120 H=2304, S=2 captures as strictly one CUDA graph node."""
    _require_sm120_cuda()
    from cuda.bindings import driver
    from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix

    device = torch.device("cuda:0")
    torch.manual_seed(293 + tokens * 5 + streams * 11 + int(addend))
    hidden, sources, eps = 2304, 2, 1e-6
    inputs = tuple(torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) for _ in range(sources))
    add = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) if addend else None
    queries = torch.randn((streams, hidden), dtype=torch.float32, device=device) * (hidden ** -0.5)
    norms = tuple(torch.randn((hidden,), dtype=torch.bfloat16, device=device) for _ in range(streams))

    with _make_session(device) as session:
        op = PreparedResidualMix(
            inputs[0], queries, norms, sources=sources, eps=eps,
            session=session, name="sm120_vec_capture", addend=addend,
        )
        assert op._vec_mix is not None
        session.tune()
        expected = op(inputs, addend=add)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with session.capture(), torch.cuda.graph(graph):
            outputs = op(inputs, addend=add)
        session.freeze()
        status, _, count = driver.cuGraphGetNodes(graph.raw_cuda_graph())
        assert status == driver.CUresult.CUDA_SUCCESS
        assert count == 1
        for _ in range(3):
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            for got, want in zip(outputs, expected, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
        graph.reset()


@torch.no_grad()
def test_vec_residual_mix_shares_persistent_weights_across_instances():
    """PreparedVecResidualMix instances sharing examples and norms reuse one persistent FP32 weight."""
    _require_sm120_cuda()
    from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix

    device = torch.device("cuda:0")
    hidden, streams = 2304, 3
    src_a = torch.zeros((4, hidden), dtype=torch.bfloat16, device=device)
    src_b = torch.zeros((8, hidden), dtype=torch.bfloat16, device=device)
    queries = torch.randn((streams, hidden), dtype=torch.float32, device=device) * (hidden ** -0.5)
    norms = tuple(torch.randn((hidden,), dtype=torch.bfloat16, device=device) for _ in range(streams))
    examples = {}

    with _make_session(device) as session:
        first = PreparedResidualMix(
            src_a, queries, norms, sources=2, eps=1e-6, session=session, name="mix_a", examples=examples,
        )
        second = PreparedResidualMix(
            src_b, queries, norms, sources=2, eps=1e-6, session=session, name="mix_b", examples=examples,
        )
        assert first._vec_mix is not None
        assert second._vec_mix is not None
        assert first._vec_mix.weight is second._vec_mix.weight
        assert first._vec_mix.weight.data_ptr() == second._vec_mix.weight.data_ptr()
        declared_roles = {key[0] for key in examples if isinstance(key, tuple) and key}
        assert "inkling.vec_residual.blocks" in declared_roles
        assert "inkling.vec_residual.output" in declared_roles
        session.tune()
        assert first._vec_mix.plan.prepared.owners == ()
        assert second._vec_mix.plan.prepared.owners == ()


@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_small_k16_gemm_via_unquantized_projection(tokens):
    _require_sm120_cuda()
    from b12x.gemm import bf16_gemv
    from hyperflare_recipes.components.linear import UnquantizedProjection

    device = torch.device("cuda:0")
    torch.manual_seed(307 + tokens)
    rows = tokens * 32
    source = torch.randn((rows, 16), dtype=torch.bfloat16, device=device) * 0.5
    weight = torch.randn((1024, 16), dtype=torch.bfloat16, device=device) * 0.5
    out_ex = torch.empty((rows, 1024), dtype=torch.bfloat16, device=device)

    query = bf16_gemv.query_from_call(source, weight, out=out_ex)
    assert bf16_gemv._tuning._tc_eligible(query)

    with _make_session(device) as session:
        proj = UnquantizedProjection(source, weight, out_ex, session=session, name="small_k16").functional(session=session)
        session.tune()
        actual = proj(source)

    expected = (source.float() @ weight.float().T).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def _make_attention_fixtures(device, *, local: bool, heads: int = 24, kv_heads: int = 4, dim: int = 128,
                             hidden: int = 2304, window: int = 1024, width: int = 4, extent: int = 1024, seed: int = 7):
    from hyperflare_recipes.recipes.inkling2.attention import AttentionWeights, Columns

    torch.manual_seed(seed)
    text = SimpleNamespace(
        hidden=hidden,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=dim,
        window=window,
        convolution_width=width,
        eps=1e-6,
        qk_clip=6.0,
        relative_clip=6.0,
        log_scaling_floor=1024,
        log_scaling_alpha=0.1,
        layers=2,
        global_layers=(1,),
        local=lambda layer: layer == 0,
    )
    cols = Columns.of(local, heads, kv_heads, dim, width, separate_inputs=False)
    projections = tuple(
        torch.randn((w, hidden), dtype=torch.bfloat16, device=device) * 0.05
        for w in cols.widths()
    )
    rel_proj = torch.randn((16, extent), dtype=torch.bfloat16, device=device) * 0.05
    if local:
        k_conv = torch.randn((kv_heads * dim, 1, width), dtype=torch.bfloat16, device=device) * 0.05
        v_conv = torch.randn((kv_heads * dim, 1, width), dtype=torch.bfloat16, device=device) * 0.05
    else:
        k_conv = torch.randn((width, kv_heads * dim), dtype=torch.bfloat16, device=device) * 0.05
        v_conv = torch.randn((width, kv_heads * dim), dtype=torch.bfloat16, device=device) * 0.05
    weights = AttentionWeights(
        projections=projections,
        query_clip_scale=torch.ones((heads, dim), dtype=torch.bfloat16, device=device),
        relative_clip_scale=torch.ones((heads, 16), dtype=torch.bfloat16, device=device),
        relative_projection=rel_proj,
        relative_rows=rel_proj.t().contiguous(),
        key_convolution=k_conv,
        value_convolution=v_conv,
        output=torch.randn((hidden, heads * dim), dtype=torch.bfloat16, device=device) * 0.05,
    )
    return text, weights


def _clone_pool_state(src_pool, dst_pool):
    dst_pool.backing.copy_(src_pool.backing)
    for name, src_pages in src_pool.pages.items():
        dst_pool.pages[name].copy_(src_pages)


@torch.no_grad()
@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("mode", ["decode", "verify"])
def test_prepared_attention_sm120_decode_and_verify_match_reference(monkeypatch, local, mode):
    _require_sm120_cuda()
    import hyperflare_recipes.recipes.inkling2.attention as attention_mod
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.inkling2.attention import LayerCache, PreparedAttention
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, KV_DTYPE, RankGeometry
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda:0")
    layer = 0 if local else 1
    text, weights = _make_attention_fixtures(device, local=local, seed=401 + int(local) * 17 + int(mode == "verify") * 31)
    geometry = RankGeometry.of(text, 1)

    requests = 2
    max_q = 1 if mode == "decode" else 4
    tokens = requests * max_q
    blocks = 16
    pool_sm120 = ContinuationPool.allocate(text, geometry, slots=6, pages=32, device=device)
    pool_ref = ContinuationPool.allocate(text, geometry, slots=6, pages=32, device=device)

    # Populate prior history (including ring wrap-around past 1152 for local layers).
    torch.manual_seed(509)
    if local:
        for kind in ("key", "value"):
            ring = pool_sm120.reserved_region(f"layer{layer}.{kind}")
            ring.copy_((torch.randn(ring.shape, device=device) * 0.5).clamp(-448, 448).to(KV_DTYPE))
    else:
        for kind in ("key", "value"):
            pages = pool_sm120.cache(layer, kind)
            pages.copy_((torch.randn(pages.shape, device=device) * 0.5).clamp(-448, 448).to(KV_DTYPE))
    for kind in ("key_convolution", "value_convolution"):
        hist = pool_sm120.history(layer, kind)
        hist.copy_(torch.randn(hist.shape, dtype=torch.bfloat16, device=device) * 0.25)
    _clone_pool_state(pool_sm120, pool_ref)

    meta = Metadata.allocate(tokens, requests, blocks, device, max_query_tokens=max_q)
    starts = torch.tensor([1300 if local else 140, 20], dtype=torch.int64, device=device)
    lengths = torch.tensor([1, 0] if mode == "decode" else [3, 2], dtype=torch.int32, device=device)
    state_rows = torch.tensor([2, 4], dtype=torch.int64, device=device)
    page_table = torch.full((requests, blocks), -1, dtype=torch.int32, device=device)
    page_table[0, :12] = torch.arange(0, 12, dtype=torch.int32, device=device)
    page_table[1, :4] = torch.arange(12, 16, dtype=torch.int32, device=device)
    tok_ids = torch.zeros((requests, max_q), dtype=torch.int64, device=device)
    meta.set(starts, lengths, state_rows, page_table, tok_ids, torch.tensor([2], dtype=torch.int32, device=device))

    streams = (torch.randn((tokens, text.hidden), dtype=torch.bfloat16, device=device) * 0.5,)
    if not local:
        streams = (streams[0], streams[0], streams[0])

    arena_sm120 = ScratchArena(device)
    with _make_session(device, arena_sm120) as session:
        attn_sm120 = PreparedAttention(
            layer, weights, text, LayerCache.of(pool_sm120, layer), meta,
            mode=mode, tokens=tokens, session=session, workspace=arena_sm120, name="sm120_attn",
        )
        assert attn_sm120.use_sm120_decode
        assert attn_sm120.gate is None
        assert attn_sm120.writer is None
        assert attn_sm120.relative_projection is not None
        session.tune()
        actual_gated, actual_partial, actual_vals = attn_sm120.attend(streams, meta)
        if mode == "verify":
            accept = torch.tensor([2, 1], dtype=torch.int32, device=device)
            attn_sm120.commit(actual_vals, accept, meta)

    arena_ref = ScratchArena(device)
    with monkeypatch.context() as ref_patch:
        ref_patch.setattr(attention_mod, "supports_relative_decode", lambda **_kw: False)
        with _make_session(device, arena_ref) as session:
            attn_ref = PreparedAttention(
                layer, weights, text, LayerCache.of(pool_ref, layer), meta,
                mode=mode, tokens=tokens, session=session, workspace=arena_ref, name="ref_attn",
            )
            assert not attn_ref.use_sm120_decode
            assert attn_ref.gate is not None
            session.tune()
            ref_gated, ref_partial, ref_vals = attn_ref.attend(streams, meta)
            if mode == "verify":
                accept = torch.tensor([2, 1], dtype=torch.int32, device=device)
                attn_ref.commit(ref_vals, accept, meta)

    live = int(lengths.sum().item())
    torch.testing.assert_close(actual_gated[:live], ref_gated[:live], rtol=2e-2, atol=2e-2)
    rel_l2 = (actual_partial[:live] - ref_partial[:live]).norm() / ref_partial[:live].norm()
    assert rel_l2.item() <= 1e-2
    if live < tokens:
        assert torch.count_nonzero(actual_gated[live:]) == 0
    if local:
        for kind in ("key", "value"):
            assert torch.equal(
                pool_sm120.ring_rows(layer, kind),
                pool_ref.ring_rows(layer, kind),
            )
    else:
        for kind in ("key", "value"):
            assert torch.equal(
                pool_sm120.cache(layer, kind).view(torch.uint8),
                pool_ref.cache(layer, kind).view(torch.uint8),
            )


@torch.no_grad()
@pytest.mark.parametrize("mode", ["decode", "verify"])
def test_prepared_attention_sm120_global_log_scaling_above_floor(monkeypatch, mode):
    """Global decode/verify at positions >= log_scaling_floor exercises non-unit tau > 1.0."""
    _require_sm120_cuda()
    import hyperflare_recipes.recipes.inkling2.attention as attention_mod
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.inkling2.arithmetic import log_scaling
    from hyperflare_recipes.recipes.inkling2.attention import LayerCache, PreparedAttention
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, KV_DTYPE, RankGeometry
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda:0")
    layer = 1
    text, weights = _make_attention_fixtures(device, local=False, seed=947 + int(mode == "verify") * 19)
    geometry = RankGeometry.of(text, 1)

    requests = 2
    max_q = 1 if mode == "decode" else 4
    tokens = requests * max_q
    blocks = 20
    pool_sm120 = ContinuationPool.allocate(text, geometry, slots=4, pages=40, device=device)
    pool_ref = ContinuationPool.allocate(text, geometry, slots=4, pages=40, device=device)

    torch.manual_seed(977)
    for kind in ("key", "value"):
        pages = pool_sm120.cache(layer, kind)
        pages.copy_((torch.randn(pages.shape, device=device) * 0.5).clamp(-448, 448).to(KV_DTYPE))
    for kind in ("key_convolution", "value_convolution"):
        hist = pool_sm120.history(layer, kind)
        hist.copy_(torch.randn(hist.shape, dtype=torch.bfloat16, device=device) * 0.25)
    _clone_pool_state(pool_sm120, pool_ref)

    meta = Metadata.allocate(tokens, requests, blocks, device, max_query_tokens=max_q)
    starts = torch.tensor([1536, 2048], dtype=torch.int64, device=device)
    lengths = torch.tensor([1, 1] if mode == "decode" else [3, 2], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 2], dtype=torch.int64, device=device)
    page_table = torch.full((requests, blocks), -1, dtype=torch.int32, device=device)
    page_table[0, :14] = torch.arange(0, 14, dtype=torch.int32, device=device)
    page_table[1, :18] = torch.arange(14, 32, dtype=torch.int32, device=device)
    tok_ids = torch.zeros((requests, max_q), dtype=torch.int64, device=device)
    meta.set(starts, lengths, state_rows, page_table, tok_ids, torch.tensor([2], dtype=torch.int32, device=device))

    live = int(lengths.sum().item())
    tau = log_scaling(meta.positions[:live], text.log_scaling_floor, text.log_scaling_alpha)
    assert (tau > 1.0).all()

    base = torch.randn((tokens, text.hidden), dtype=torch.bfloat16, device=device) * 0.5
    streams = (base, base, base)

    arena_sm120 = ScratchArena(device)
    with _make_session(device, arena_sm120) as session:
        attn_sm120 = PreparedAttention(
            layer, weights, text, LayerCache.of(pool_sm120, layer), meta,
            mode=mode, tokens=tokens, session=session, workspace=arena_sm120, name="sm120_tau_attn",
        )
        assert attn_sm120.use_sm120_decode
        session.tune()
        actual_gated, actual_partial, _ = attn_sm120.attend(streams, meta)

    arena_ref = ScratchArena(device)
    with monkeypatch.context() as ref_patch:
        ref_patch.setattr(attention_mod, "supports_relative_decode", lambda **_kw: False)
        with _make_session(device, arena_ref) as session:
            attn_ref = PreparedAttention(
                layer, weights, text, LayerCache.of(pool_ref, layer), meta,
                mode=mode, tokens=tokens, session=session, workspace=arena_ref, name="ref_tau_attn",
            )
            assert not attn_ref.use_sm120_decode
            assert attn_ref.gate is not None
            session.tune()
            ref_gated, ref_partial, _ = attn_ref.attend(streams, meta)

    torch.testing.assert_close(actual_gated[:live], ref_gated[:live], rtol=2e-2, atol=2e-2)
    rel_l2 = (actual_partial[:live] - ref_partial[:live]).norm() / ref_partial[:live].norm()
    assert rel_l2.item() <= 1e-2


@torch.no_grad()
@pytest.mark.parametrize(
    "local,starts_list,lengths_list",
    [
        (True, (0,), (197,)),
        (True, (256,), (197,)),
        (True, (1300,), (197,)),
        (True, (256, 1300), (97, 100)),
        (False, (0,), (197,)),
        (False, (128,), (197,)),
    ],
)
def test_prepared_attention_sm120_prefill_matches_reference(monkeypatch, local, starts_list, lengths_list):
    _require_sm120_cuda()
    import hyperflare_recipes.recipes.inkling2.attention as attention_mod
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.inkling2.attention import LayerCache, PreparedAttention
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, KV_DTYPE, RankGeometry
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda:0")
    layer = 0 if local else 1
    text, weights = _make_attention_fixtures(
        device, local=local, seed=607 + int(local) * 19 + sum(starts_list) + len(starts_list) * 7,
    )
    geometry = RankGeometry.of(text, 1)

    requests, tokens, blocks = len(starts_list), 256, 16
    live_len = sum(lengths_list)
    pool_sm120 = ContinuationPool.allocate(text, geometry, slots=4, pages=32, device=device)
    pool_ref = ContinuationPool.allocate(text, geometry, slots=4, pages=32, device=device)

    torch.manual_seed(701)
    if local:
        for kind in ("key", "value"):
            ring = pool_sm120.reserved_region(f"layer{layer}.{kind}")
            ring.copy_((torch.randn(ring.shape, device=device) * 0.5).clamp(-448, 448).to(KV_DTYPE))
    else:
        for kind in ("key", "value"):
            pages = pool_sm120.cache(layer, kind)
            pages.copy_((torch.randn(pages.shape, device=device) * 0.5).clamp(-448, 448).to(KV_DTYPE))
    for kind in ("key_convolution", "value_convolution"):
        hist = pool_sm120.history(layer, kind)
        hist.copy_(torch.randn(hist.shape, dtype=torch.bfloat16, device=device) * 0.25)
    _clone_pool_state(pool_sm120, pool_ref)

    meta = Metadata.allocate(tokens, requests, blocks, device, max_query_tokens=tokens)
    starts = torch.tensor(starts_list, dtype=torch.int64, device=device)
    lengths = torch.tensor(lengths_list, dtype=torch.int32, device=device)
    state_rows = torch.arange(1, requests + 1, dtype=torch.int64, device=device)
    page_table = torch.arange(requests * blocks, dtype=torch.int32, device=device).view(requests, blocks)
    tok_ids = torch.zeros((requests, tokens), dtype=torch.int64, device=device)
    meta.set(starts, lengths, state_rows, page_table, tok_ids, torch.tensor([requests], dtype=torch.int32, device=device))

    streams = (torch.randn((tokens, text.hidden), dtype=torch.bfloat16, device=device) * 0.5,)
    if not local:
        streams = (streams[0], streams[0], streams[0])

    arena_sm120 = ScratchArena(device)
    with _make_session(device, arena_sm120) as session:
        attn_sm120 = PreparedAttention(
            layer, weights, text, LayerCache.of(pool_sm120, layer), meta,
            mode="prefill", tokens=tokens, session=session, workspace=arena_sm120, name="sm120_prefill",
        )
        assert attn_sm120.use_sm120_prefill
        assert attn_sm120.gate is None
        assert attn_sm120.relative_projection is not None
        session.tune()
        actual_gated, actual_partial, _ = attn_sm120.attend(streams, meta)

    arena_ref = ScratchArena(device)
    with monkeypatch.context() as ref_patch:
        ref_patch.setattr(attention_mod, "supports_relative_prefill", lambda **_kw: False)
        with _make_session(device, arena_ref) as session:
            attn_ref = PreparedAttention(
                layer, weights, text, LayerCache.of(pool_ref, layer), meta,
                mode="prefill", tokens=tokens, session=session, workspace=arena_ref, name="ref_prefill",
            )
            assert not attn_ref.use_sm120_prefill
            assert attn_ref.gate is not None
            session.tune()
            ref_gated, ref_partial, _ = attn_ref.attend(streams, meta)

    torch.testing.assert_close(actual_gated[:live_len], ref_gated[:live_len], rtol=2e-2, atol=2e-2)
    rel_l2 = (actual_partial[:live_len] - ref_partial[:live_len]).norm() / ref_partial[:live_len].norm()
    assert rel_l2.item() <= 1e-2
    if live_len < tokens:
        assert torch.count_nonzero(actual_gated[live_len:]) == 0
    if local:
        for kind in ("key", "value"):
            assert torch.equal(
                pool_sm120.ring_rows(layer, kind),
                pool_ref.ring_rows(layer, kind),
            )
    else:
        for kind in ("key", "value"):
            assert torch.equal(
                pool_sm120.cache(layer, kind).view(torch.uint8),
                pool_ref.cache(layer, kind).view(torch.uint8),
            )


@torch.no_grad()
@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("mode", ["decode", "verify", "prefill"])
def test_sm12x_fallback_preserves_non_relative_declarations_and_examples(monkeypatch, local, mode):
    """When SM120 or SM121 relative-attention support checks return False, fallback matches non-relative declarations and examples."""
    _require_sm120_cuda()
    import hyperflare_recipes.recipes.inkling2.attention as attention_mod
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.inkling2.attention import LayerCache, PreparedAttention
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda:0")
    layer = 0 if local else 1
    text, weights = _make_attention_fixtures(device, local=local, seed=853 + int(local) * 11)
    geometry = RankGeometry.of(text, 1)
    requests = 1 if mode == "prefill" else 2
    max_q = 64 if mode == "prefill" else (1 if mode == "decode" else 4)
    tokens = requests * max_q
    pool = ContinuationPool.allocate(text, geometry, slots=4, pages=16, device=device)
    meta = Metadata.allocate(tokens, requests, 8, device, max_query_tokens=max_q)

    baseline_examples = {}
    arena_base = ScratchArena(device)
    with monkeypatch.context() as base_patch:
        base_patch.setattr(attention_mod, "is_sm12x", lambda _dev: False)
        with _make_session(device, arena_base) as session_base:
            attn_base = PreparedAttention(
                layer, weights, text, LayerCache.of(pool, layer), meta,
                mode=mode, tokens=tokens, session=session_base, workspace=arena_base,
                name="fallback_attn", examples=baseline_examples,
            )
            assert not attn_base.sm120
            assert not attn_base.use_sm120_decode
            assert not attn_base.use_sm120_prefill
            assert attn_base.relative_projection is None
            assert attn_base.gate is not None
            baseline_recorded = list(session_base._recorded_requests)
    baseline_roles = {key[0] for key in baseline_examples if isinstance(key, tuple) and key}

    for cap in ((12, 0), (12, 1)):
        cap_examples = {}
        arena_cap = ScratchArena(device)
        with monkeypatch.context() as cap_patch:
            cap_patch.setattr(torch.cuda, "get_device_capability", lambda _index=None, c=cap: c)
            cap_patch.setattr(attention_mod, "supports_relative_decode", lambda **_kw: False)
            cap_patch.setattr(attention_mod, "supports_relative_prefill", lambda **_kw: False)
            with _make_session(device, arena_cap) as session_cap:
                attn_cap = PreparedAttention(
                    layer, weights, text, LayerCache.of(pool, layer), meta,
                    mode=mode, tokens=tokens, session=session_cap, workspace=arena_cap,
                    name="fallback_attn", examples=cap_examples,
                )
                assert attn_cap.sm120
                assert not attn_cap.use_sm120_decode
                assert not attn_cap.use_sm120_prefill
                assert attn_cap.relative_projection is None
                assert attn_cap.gate is not None
                cap_recorded = list(session_cap._recorded_requests)
        cap_roles = {key[0] for key in cap_examples if isinstance(key, tuple) and key}
        assert cap_recorded == baseline_recorded
        assert cap_roles == baseline_roles

    if local and mode == "prefill":
        sm121_local_examples = {}
        arena_local = ScratchArena(device)
        with monkeypatch.context() as sm121_patch:
            sm121_patch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 1))
            with _make_session(device, arena_local) as session_local:
                attn_local = PreparedAttention(
                    layer, weights, text, LayerCache.of(pool, layer), meta,
                    mode=mode, tokens=tokens, session=session_local, workspace=arena_local,
                    name="fallback_attn", examples=sm121_local_examples,
                )
                assert attn_local.sm120
                assert not attn_local.use_sm120_decode
                assert not attn_local.use_sm120_prefill
                assert attn_local.relative_projection is None
                assert attn_local.gate is not None
                sm121_local_recorded = list(session_local._recorded_requests)
        sm121_local_roles = {key[0] for key in sm121_local_examples if isinstance(key, tuple) and key}
        assert sm121_local_recorded == baseline_recorded
        assert sm121_local_roles == baseline_roles


@torch.no_grad()
@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("mode", ["decode", "verify", "prefill"])
def test_sm121_parity_zero_extra_examples_and_single_router_scratch(monkeypatch, local, mode):
    """Monkeypatched SM121 (12, 1) activates relative decode and global relative prefill, keeps local prefill on factored paged attention, and activates eligible split-K router and two-source vectorized residual mix paths."""
    _require_sm120_cuda()
    from hyperflare_recipes.components.moe import RouterScratch
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.inkling2.attention import LayerCache, PreparedAttention
    from hyperflare_recipes.recipes.inkling2.mini_decoder import PreparedLoopLayer
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry
    from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix
    from ignition.preparation.examples import declaration_tensor
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda:0")
    layer = 0 if local else 1
    text, weights = _make_attention_fixtures(device, local=local, seed=811 + int(local) * 7)
    geometry = RankGeometry.of(text, 1)
    requests = 1 if mode == "prefill" else 2
    max_q = 64 if mode == "prefill" else (1 if mode == "decode" else 4)
    tokens = requests * max_q
    pool = ContinuationPool.allocate(text, geometry, slots=4, pages=16, device=device)
    meta = Metadata.allocate(tokens, requests, 8, device, max_query_tokens=max_q)

    with monkeypatch.context() as sm121_patch:
        sm121_patch.setattr(torch.cuda, "get_device_capability", lambda _index=None: (12, 1))
        examples = {}
        arena = ScratchArena(device)
        with _make_session(device, arena) as session:
            attn = PreparedAttention(
                layer, weights, text, LayerCache.of(pool, layer), meta,
                mode=mode, tokens=tokens, session=session, workspace=arena,
                name="sm121_attn", examples=examples,
            )
            expect_rel_decode = mode in ("decode", "verify")
            expect_rel_prefill = mode == "prefill" and not local
            assert attn.sm120
            assert attn.use_sm120_decode is expect_rel_decode
            assert attn.use_sm120_prefill is expect_rel_prefill
            assert (attn.relative_projection is not None) is (expect_rel_decode or expect_rel_prefill)
            assert (attn.gate is None) is (expect_rel_decode or expect_rel_prefill)

            declared_roles = {key[0] for key in examples if isinstance(key, tuple) and key}
            recorded_names = list(session._recorded_requests)
            assert "inkling.attention.sm120_staged_key" not in declared_roles
            assert "inkling.attention.sm120_staged_value" not in declared_roles
            if expect_rel_decode:
                assert "inkling.attention.relative_bias" in declared_roles
                assert "inkling.attention.relative_source" in declared_roles
                assert "inkling.attention.relative_factor" not in declared_roles
                assert attn.writer is None
                assert "sm121_attn.gate" not in recorded_names
                assert "sm121_attn.cache_write" not in recorded_names
                assert recorded_names.index("sm121_attn.relative") < recorded_names.index("sm121_attn.attention")
            elif expect_rel_prefill:
                assert "inkling.attention.relative_bias" in declared_roles
                assert "inkling.attention.relative_source" in declared_roles
                assert "inkling.attention.relative_factor" not in declared_roles
                assert attn.writer is not None
                assert "sm121_attn.gate" not in recorded_names
                rel_idx = recorded_names.index("sm121_attn.relative")
                write_idx = recorded_names.index("sm121_attn.cache_write")
                attn_idx = recorded_names.index("sm121_attn.attention")
                assert rel_idx < write_idx < attn_idx
            else:
                assert "inkling.attention.relative_source" not in declared_roles
                assert "inkling.attention.relative_bias" not in declared_roles
                assert "inkling.attention.relative_factor" in declared_roles
                assert "inkling.attention.staged_key" in declared_roles
                assert "inkling.attention.staged_value" in declared_roles
                assert "sm121_attn.relative" not in recorded_names
                assert recorded_names.index("sm121_attn.gate") < recorded_names.index("sm121_attn.attention")

            # Residual mix uses VecResidualMixKernel for eligible 2-source SM121 shapes and falls back for 3 sources.
            src = torch.zeros((min(tokens, 8), text.hidden), dtype=torch.bfloat16, device=device)
            queries = torch.zeros((1, text.hidden), dtype=torch.float32, device=device)
            norms = (torch.ones((text.hidden,), dtype=torch.bfloat16, device=device),)
            mix = PreparedResidualMix(src, queries, norms, sources=2, eps=1e-6, session=session, name="sm121_mix")
            assert mix._vec_mix is not None
            assert mix.fused_compiled is None
            mix_3src = PreparedResidualMix(src, queries, norms, sources=3, eps=1e-6, session=session, name="sm121_mix_3src")
            assert mix_3src._vec_mix is None
            assert mix_3src.fused_compiled is not None

            # PreparedLoopLayer._build_router selects split-K router on SM121 for tokens <= 8 without RouterScratch.
            alloc_calls = 0
            orig_allocate = RouterScratch.allocate

            def counted_allocate(*args, **kwargs):
                nonlocal alloc_calls
                alloc_calls += 1
                return orig_allocate(*args, **kwargs)

            sm121_patch.setattr(RouterScratch, "allocate", classmethod(lambda cls, *a, **kw: counted_allocate(*a, **kw)))
            dummy_layer = object.__new__(PreparedLoopLayer)
            router_text = SimpleNamespace(experts=128, experts_per_token=8, route_scale=2.5)
            router_weights = SimpleNamespace(
                router=torch.zeros((128, text.hidden), dtype=torch.bfloat16, device=device),
                correction=torch.zeros((128,), dtype=torch.float32, device=device),
            )
            router_examples = {}

            def router_example(role, shape, dtype=torch.bfloat16):
                return declaration_tensor(router_examples, "inkling.mlp." + role, shape, dtype, device)

            dummy_layer._build_router(
                src, router_weights, router_text, meta,
                tokens=src.shape[0], session=session, name="sm121_layer", example=router_example,
            )
            assert dummy_layer.splitk_router is not None
            assert dummy_layer.router is None
            assert dummy_layer.router_projection is None
            assert alloc_calls == 0

            # Above the 8-token split-K ceiling, PreparedLoopLayer falls back to RouterScratch.
            wide_src = torch.zeros((16, text.hidden), dtype=torch.bfloat16, device=device)
            wide_layer = object.__new__(PreparedLoopLayer)
            wide_layer._build_router(
                wide_src, router_weights, router_text, meta,
                tokens=wide_src.shape[0], session=session, name="sm121_layer_wide", example=router_example,
            )
            assert wide_layer.splitk_router is None
            assert wide_layer.router is not None
            assert wide_layer.router_projection is not None
            assert alloc_calls == 1


def test_relative_attention_default_autotune_races_on_sm120(tmp_path):
    """PreparedRelativeDecodeAttention and PreparedRelativePrefillAttention complete default candidate races."""
    _require_sm120_cuda()
    from b12x.preparation._efficiency import autotune_effort
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    batch, q_heads, kv_heads, head_dim, page, rel_extent = 1, 8, 2, 128, 128, 128

    # Decode windowed ring attention with autotune_effort="default".
    decode_arena = ScratchArena(device)
    with autotune_effort("default"), RecordedPreparationSession(
        device=device,
        checkpoint="test-relative-decode-autotune",
        workload_schema="inkling2",
        numerical_policy="default",
        autotune_effort="default",
        compile_workers=1,
    ) as session:
        session.cache_dir = tmp_path / "decode_tuning_cache"
        session.register_scratch(decode_arena)
        q = torch.zeros((batch, q_heads, head_dim), dtype=torch.bfloat16, device=device)
        nk = torch.zeros((batch, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        nv = torch.zeros_like(nk)
        kc = torch.zeros((4, page, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
        vc = torch.zeros_like(kc)
        meta = SimpleNamespace(starts=torch.zeros((batch,), dtype=torch.int64, device=device))
        bias = torch.zeros((batch, q_heads, rel_extent), dtype=torch.bfloat16, device=device)
        gate = torch.zeros_like(q)
        sink = torch.zeros((q_heads,), dtype=torch.bfloat16, device=device)
        gated = torch.empty_like(q)
        decode_ops.PreparedRelativeDecodeAttention(
            query=q,
            new_key=nk,
            new_value=nv,
            key_cache=kc,
            value_cache=vc,
            metadata=meta,
            relative_logits=bias,
            gate=gate,
            sink=sink,
            gated=gated,
            is_window=True,
            commit_ring=True,
            window=page,
            softmax_scale=head_dim ** -0.5,
            max_q_per_req=1,
            session=session,
            workspace=decode_arena,
            name="test.rel_decode_default_autotune",
        )
        decode_tuning = session.tune()
    assert decode_tuning["selection_counts"] == {"tuned": 1}
    assert decode_tuning["benchmarked_candidates"] > 1
    assert decode_tuning["rejected_candidates"] == 0

    # Prefill paged full attention with autotune_effort="default".
    total_q = 128
    prefill_arena = ScratchArena(device)
    with autotune_effort("default"), RecordedPreparationSession(
        device=device,
        checkpoint="test-relative-prefill-autotune",
        workload_schema="inkling2",
        numerical_policy="default",
        autotune_effort="default",
        compile_workers=1,
    ) as session:
        session.cache_dir = tmp_path / "prefill_tuning_cache"
        session.register_scratch(prefill_arena)
        q = torch.zeros((total_q, q_heads, head_dim), dtype=torch.bfloat16, device=device)
        kc = torch.zeros((4, page, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
        vc = torch.zeros_like(kc)
        lengths = torch.full((batch,), total_q, dtype=torch.int32, device=device)
        bias = torch.zeros((total_q, q_heads, rel_extent), dtype=torch.bfloat16, device=device)
        gate = torch.zeros_like(q)
        sink = torch.zeros((q_heads,), dtype=torch.bfloat16, device=device)
        gated = torch.empty_like(q)
        prefill_ops.PreparedRelativePrefillAttention(
            query=q,
            key_cache=kc,
            value_cache=vc,
            lengths=lengths,
            relative_logits=bias,
            gate=gate,
            sink=sink,
            gated=gated,
            window=0,
            softmax_scale=head_dim ** -0.5,
            session=session,
            workspace=prefill_arena,
            name="test.rel_prefill_default_autotune",
        )
        prefill_tuning = session.tune()
    assert prefill_tuning["selection_counts"] == {"tuned": 1}
    assert prefill_tuning["benchmarked_candidates"] > 1
    assert prefill_tuning["rejected_candidates"] == 0
