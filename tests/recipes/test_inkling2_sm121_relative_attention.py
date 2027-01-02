# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for SM121/SM12x guards and local vs global relative attention dispatch."""

from types import SimpleNamespace

import pytest
import torch

import hyperflare_recipes.components.inkling2_relative_decode_ops as rel_decode_mod
import hyperflare_recipes.components.inkling2_relative_prefill_ops as rel_prefill_mod
import hyperflare_recipes.components.native_operator as native_op
import hyperflare_recipes.recipes.inkling2.attention as attention_mod
import ignition.preparation.examples as examples_mod


@pytest.mark.parametrize(
    "device_str,cap,exp_120,exp_121,exp_12x",
    [
        ("cpu", None, False, False, False),
        ("cuda:0", (12, 0), True, False, True),
        ("cuda:0", (12, 1), False, True, True),
        ("cuda:0", (10, 3), False, False, False),
        ("cuda:0", (9, 0), False, False, False),
    ],
)
def test_native_operator_sm121_and_sm12x_guards(monkeypatch, device_str, cap, exp_120, exp_121, exp_12x):
    if cap is not None:
        monkeypatch.setattr(native_op.torch.cuda, "get_device_capability", lambda _idx: cap)
        monkeypatch.setattr(native_op.torch.cuda, "current_device", lambda: 0)
    dev = torch.device(device_str)
    assert native_op.is_sm120(dev) is exp_120
    assert native_op.is_sm121(dev) is exp_121
    assert native_op.is_sm12x(dev) is exp_12x


@pytest.mark.parametrize("cap,expected", [((12, 0), True), ((12, 1), True), ((10, 3), False)])
def test_relative_ops_accept_sm12x_only(monkeypatch, cap, expected):
    monkeypatch.setattr(native_op.torch.cuda, "get_device_capability", lambda _idx=None: cap)
    monkeypatch.setattr(native_op.torch.cuda, "current_device", lambda: 0)

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, stride, *, ptr=256, device=None):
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
            return 2 if self.dtype == torch.bfloat16 else (4 if self.dtype == torch.float32 else 1)

        def is_contiguous(self):
            return True

    decode_calls = []
    prefill_calls = []

    class _FakeDecodeMod:
        @staticmethod
        def supports(**kwargs):
            decode_calls.append(kwargs)
            return True

    class _FakePrefillMod:
        @staticmethod
        def supports(**kwargs):
            prefill_calls.append(kwargs)
            return True

    monkeypatch.setattr(
        rel_decode_mod,
        "load_b12x_symbol",
        lambda name, *_a: _FakeDecodeMod if name == "b12x.attention.relative_decode" else None,
    )
    monkeypatch.setattr(
        rel_prefill_mod,
        "load_b12x_symbol",
        lambda name, *_a: _FakePrefillMod if name == "b12x.attention.relative_prefill" else None,
    )

    dev = torch.device("cuda:0")
    q_decode = _FakeCudaTensor((4, 24, 128), torch.bfloat16, (24 * 128, 128, 1), device=dev)
    kv_decode = _FakeCudaTensor((4, 4, 128), torch.bfloat16, (4 * 128, 128, 1), device=dev)
    kc_ring = _FakeCudaTensor((2, 1152, 4, 128), torch.float8_e4m3fn, (1152 * 4 * 128, 4 * 128, 128, 1), device=dev)
    bias_decode = _FakeCudaTensor((4, 24, 1024), torch.bfloat16, (24 * 1024, 1024, 1), device=dev)
    sink_decode = _FakeCudaTensor((4, 24), torch.bfloat16, (24, 1), device=dev)

    q_prefill = _FakeCudaTensor((128, 24, 128), torch.bfloat16, (24 * 128, 128, 1), device=dev)
    kc_paged = _FakeCudaTensor((4, 128, 4, 128), torch.float8_e4m3fn, (128 * 4 * 128, 4 * 128, 128, 1), device=dev)
    bias_prefill = _FakeCudaTensor((128, 24, 1024), torch.bfloat16, (24 * 1024, 1024, 1), device=dev)
    sink_prefill = _FakeCudaTensor((128, 24), torch.bfloat16, (24, 1), device=dev)

    decode_ok = rel_decode_mod.supports_relative_decode(
        query=q_decode,
        key_cache=kc_ring,
        value_cache=kc_ring,
        is_window=True,
        commit_ring=True,
        window=1024,
        rel_extent=1024,
        max_q_per_req=1,
        new_key=kv_decode,
        new_value=kv_decode,
        relative_logits=bias_decode,
        gate=q_decode,
        sink=sink_decode,
        gated=q_decode,
    )
    prefill_ok = rel_prefill_mod.supports_relative_prefill(
        query=q_prefill,
        key_cache=kc_paged,
        value_cache=kc_paged,
        relative_logits=bias_prefill,
        gate=q_prefill,
        sink=sink_prefill,
        gated=q_prefill,
        window=-1,
        rel_extent=1024,
    )

    assert decode_ok is expected
    assert prefill_ok is expected
    assert native_op.is_sm12x(dev) is expected
    if expected:
        assert decode_calls == [
            {
                "num_q_heads": 24,
                "num_kv_heads": 4,
                "head_dim": 128,
                "is_window": True,
                "commit_ring": True,
                "page_or_window": 1152,
                "window_left": 1023,
                "rel_extent": 1024,
                "max_q_per_req": 1,
                "device": dev,
            }
        ]
        assert prefill_calls == [
            {
                "num_q_heads": 24,
                "num_kv_heads": 4,
                "head_dim": 128,
                "page_size": 128,
                "rel_extent": 1024,
                "max_total_q": 128,
                "window_left": -1,
                "device": dev,
            }
        ]
    else:
        assert decode_calls == []
        assert prefill_calls == []


@pytest.mark.parametrize(
    "cap,local,mode,expect_rel_decode,expect_rel_prefill",
    [
        # SM121 enables relative decode and verify for both local and global layers.
        ((12, 1), True, "decode", True, False),
        ((12, 1), False, "decode", True, False),
        ((12, 1), True, "verify", True, False),
        ((12, 1), False, "verify", True, False),
        # SM121 enables relative prefill for global layers, but keeps local layers on factored PagedForwardKernel.
        ((12, 1), True, "prefill", False, False),
        ((12, 1), False, "prefill", False, True),
        # SM120 enables relative prefill for both local and global layers.
        ((12, 0), True, "prefill", False, True),
        ((12, 0), False, "prefill", False, True),
    ],
)
def test_prepared_attention_sm121_local_prefill_stays_on_factored_paged(
    monkeypatch, cap, local, mode, expect_rel_decode, expect_rel_prefill
):
    from hyperflare_recipes.recipes.inkling2.attention import Columns

    fake_cuda_device = torch.device("cuda:0")
    monkeypatch.setattr(native_op.torch.cuda, "get_device_capability", lambda _idx: cap)
    monkeypatch.setattr(native_op.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(attention_mod, "is_sm12x", lambda _dev: cap in ((12, 0), (12, 1)))
    monkeypatch.setattr(attention_mod, "is_sm121", lambda _dev: cap == (12, 1))
    monkeypatch.setattr(attention_mod, "supports_relative_decode", lambda **_kw: True)
    monkeypatch.setattr(attention_mod, "supports_relative_prefill", lambda **_kw: True)
    monkeypatch.setattr(attention_mod, "_ring_4d", lambda t, *_a: t)

    def fake_decl(examples, role, shape, dtype, _device):
        key = (role, shape, dtype)
        if key not in examples:
            examples[key] = torch.zeros(shape, dtype=dtype)
        return examples[key]

    monkeypatch.setattr(examples_mod, "declaration_tensor", fake_decl)
    monkeypatch.setattr(
        attention_mod,
        "persistent_empty",
        lambda shape, dtype, _device: torch.empty(shape, dtype=dtype),
    )

    class _StubFunctional:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **_kw):
            return self

    monkeypatch.setattr(attention_mod, "prepare_projection", lambda *a, **kw: _StubFunctional())
    monkeypatch.setattr(attention_mod, "UnquantizedProjection", _StubFunctional)
    monkeypatch.setattr(attention_mod, "PreparedRMSNorm", _StubFunctional)
    monkeypatch.setattr(attention_mod, "PreparedRelativeDecodeAttention", _StubFunctional)
    monkeypatch.setattr(attention_mod, "PreparedRelativePrefillAttention", _StubFunctional)
    monkeypatch.setattr(attention_mod, "PreparedPagedAttention", _StubFunctional)
    monkeypatch.setattr(attention_mod, "PreparedPagedKVWriter", _StubFunctional)
    monkeypatch.setattr(attention_mod, "PreparedCausalConvolution", _StubFunctional)
    monkeypatch.setattr(attention_mod, "PreparedHeadGate", _StubFunctional)
    monkeypatch.setattr(
        attention_mod,
        "PreparedRingWindow",
        type(
            "_RingStub",
            (_StubFunctional,),
            {"staged_page_count": staticmethod(lambda _window, _max_q: 1)},
        ),
    )
    monkeypatch.setattr(
        torch,
        "arange",
        lambda *args, device=None, **kwargs: torch.zeros(args[0], dtype=kwargs.get("dtype", torch.int32)),
    )

    heads, kv_heads, dim, hidden, conv_width = 12, 2, 128, 4608, 4
    tokens = 1 if mode == "decode" else (4 if mode == "verify" else 128)
    max_q = 1 if mode == "decode" else (4 if mode == "verify" else tokens)
    extent = 1024
    cols = Columns.of(local, heads, kv_heads, dim, conv_width, separate_inputs=False)
    widths = cols.widths()
    weights = SimpleNamespace(
        projections=tuple(torch.zeros((w, hidden), dtype=torch.bfloat16) for w in widths),
        output=torch.zeros((hidden, heads * dim), dtype=torch.bfloat16),
        query_clip_scale=SimpleNamespace(shape=(heads,), device=fake_cuda_device),
        key_convolution=torch.zeros((kv_heads * dim, 1, conv_width)),
        value_convolution=torch.zeros((kv_heads * dim, 1, conv_width)),
        relative_projection=torch.zeros((16, extent)),
        relative_rows=torch.zeros((extent, 16)),
    )
    text = SimpleNamespace(
        local=lambda _layer: local,
        head_dim=dim,
        window=1024,
        convolution_width=conv_width,
        hidden=hidden,
        eps=1e-6,
    )
    cache = SimpleNamespace(
        key=torch.zeros((2, 128, kv_heads, dim), dtype=torch.float8_e4m3fn),
        value=torch.zeros((2, 128, kv_heads, dim), dtype=torch.float8_e4m3fn),
        key_history=torch.zeros((1, 3, kv_heads * dim)),
        value_history=torch.zeros((1, 3, kv_heads * dim)),
        key_rings=torch.zeros((1, 128), dtype=torch.uint8),
        value_rings=torch.zeros((1, 128), dtype=torch.uint8),
        key_scales=None,
        value_scales=None,
    )
    metadata = SimpleNamespace(
        positions=torch.zeros((tokens,), dtype=torch.int64),
        lengths=torch.ones((1,), dtype=torch.int32),
        max_query_tokens=max_q,
        slots=torch.zeros((tokens,), dtype=torch.int64),
        page_table=torch.zeros((1, 2), dtype=torch.int32),
        query_starts=torch.tensor([0, tokens], dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        kv_starts=torch.tensor([0, tokens], dtype=torch.int32),
    )

    op = attention_mod.PreparedAttention(
        0 if local else 5, weights, text, cache, metadata,
        mode=mode, tokens=tokens, session=None, workspace=None, name="layer.attention",
    )
    assert op.use_sm120_decode is expect_rel_decode
    assert op.use_sm120_prefill is expect_rel_prefill
    assert (op.gate is None) is (expect_rel_decode or expect_rel_prefill)
    assert (op.relative_projection is not None) is (expect_rel_decode or expect_rel_prefill)
