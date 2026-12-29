"""Tests for fused MRoPE Q/K norm + paged KV cache write and 32-row padded MXFP8 GDN in_proj_qkvzba."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.gated_delta import (
    GDNScratch,
    PreparedGDN,
    QKVZBA_ROW_ALIGNMENT,
    _PREFILL_SPLIT_QKVZBA_MIN_TOKENS,
    _aligned_qkvzba_dim,
    _slice_mxfp8_weight_rows,
)
from hyperflare_recipes.components.head_norm_rope import (
    k_head_norm_mrope,
    k_head_norm_mrope_kv_write,
    qk_head_norm_mrope,
    qk_head_norm_mrope_kv_write,
)
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.qwen38 import attention as attention_mod
from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY, QWEN38_GEOMETRY
from hyperflare_recipes.recipes.qwen38.mixed_state import MixedScratch
from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader
from hyperflare_recipes.components.parallel import TensorParallelShard


def _make_mrope_tensors(
    tokens: int,
    q_heads: int,
    kv_heads: int,
    *,
    head_dim: int = 256,
    pages: int = 8,
    page_size: int = 64,
    kv_dtype: torch.dtype = torch.float8_e4m3fn,
    device: torch.device | str = "cpu",
):
    qkv = torch.zeros((tokens, (q_heads + kv_heads) * 2 * head_dim), dtype=torch.bfloat16, device=device)
    qw = torch.zeros((head_dim,), dtype=torch.bfloat16, device=device)
    kw = torch.zeros((head_dim,), dtype=torch.bfloat16, device=device)
    pos = torch.zeros((tokens, 3), dtype=torch.int64, device=device)
    cos = torch.ones((64, 32), dtype=torch.float32, device=device)
    sin = torch.zeros((64, 32), dtype=torch.float32, device=device)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    k_cache = torch.zeros((pages, page_size, kv_heads, head_dim), dtype=kv_dtype, device=device)
    v_cache = torch.zeros((pages, page_size, kv_heads, head_dim), dtype=kv_dtype, device=device)
    k_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    v_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    return qkv, qw, kw, pos, cos, sin, slots, k_cache, v_cache, k_scale, v_scale


def test_qk_head_norm_mrope_kv_write_validates_inputs():
    qkv, qw, kw, pos, cos, sin, slots, kc, vc, ks, vs = _make_mrope_tensors(4, 2, 1)
    base = dict(k_scale=ks, v_scale=vs, q_heads=2, kv_heads=1, eps=1e-6)

    for bad in (
        dict(q_heads=0),
        dict(kv_heads=0),
        dict(eps=-1e-6),
        dict(head_dim=192),
        dict(rotary_dim=63),
        dict(mrope_section=(11, 21)),
        dict(mrope_section=(11, 11, 11)),
        dict(k_scale=None),
        dict(v_scale=None),
        dict(k_scale=torch.ones((2,), dtype=torch.float32)),
        dict(v_scale=torch.ones((1,), dtype=torch.bfloat16)),
    ):
        with pytest.raises(ValueError):
            qk_head_norm_mrope_kv_write(qkv, qw, kw, pos, cos, sin, slots, kc, vc, **{**base, **bad})

    with pytest.raises(ValueError):
        qk_head_norm_mrope_kv_write(qkv[:, :-1], qw, kw, pos, cos, sin, slots, kc, vc, **base)
    with pytest.raises(ValueError):
        qk_head_norm_mrope_kv_write(qkv, qw, kw, pos, cos, sin, slots.to(torch.float32), kc, vc, **base)
    with pytest.raises(ValueError):
        qk_head_norm_mrope_kv_write(qkv, qw, kw, pos, cos, sin, slots[:-1], kc, vc, **base)
    with pytest.raises(ValueError):
        qk_head_norm_mrope_kv_write(
            qkv, qw, kw, pos, cos, sin, slots, kc, vc.to(torch.bfloat16), **base
        )
    with pytest.raises(ValueError):
        qk_head_norm_mrope_kv_write(
            qkv, qw, kw, pos, cos, sin, slots, kc.to(torch.float32), vc.to(torch.float32), **base
        )
    with pytest.raises(ValueError, match="same device"):
        qk_head_norm_mrope_kv_write(qkv, qw, kw, pos, cos, sin, slots.to("meta"), kc, vc, **base)
    with pytest.raises(ValueError):
        qk_head_norm_mrope_kv_write(qkv, qw, kw, pos, cos[:0], sin[:0], slots, kc, vc, **base)
    with pytest.raises(ValueError):
        qk_head_norm_mrope_kv_write(
            qkv, qw, kw, pos, cos, sin, slots, kc[:1].expand(8, 64, 1, 256), vc, **base
        )


def test_k_head_norm_mrope_kv_write_validates_inputs():
    _, _, kw, pos, cos, sin, slots, kc, vc, ks, vs = _make_mrope_tensors(4, 2, 1)
    kv = torch.zeros((4, 2 * 256), dtype=torch.bfloat16)
    base = dict(k_scale=ks, v_scale=vs, kv_heads=1, eps=1e-6)

    for bad in (
        dict(kv_heads=0),
        dict(eps=-1.0),
        dict(mrope_section=(10, 10, 10)),
        dict(k_scale=None),
    ):
        with pytest.raises(ValueError):
            k_head_norm_mrope_kv_write(kv, kw, pos, cos, sin, slots, kc, vc, **{**base, **bad})

    with pytest.raises(ValueError):
        k_head_norm_mrope_kv_write(kv[:, :-1], kw, pos, cos, sin, slots, kc, vc, **base)
    with pytest.raises(ValueError, match="same device"):
        k_head_norm_mrope_kv_write(kv, kw, pos, cos, sin, slots, kc.to("meta"), vc, **base)
    with pytest.raises(ValueError):
        k_head_norm_mrope_kv_write(kv, kw, pos, cos[:0], sin[:0], slots, kc, vc, **base)
    qkv_full, qw, kw2, pos2, cos2, sin2, *_ = _make_mrope_tensors(4, 2, 1)
    with pytest.raises(ValueError):
        qk_head_norm_mrope(qkv_full, qw, kw2, pos2, cos2[:0], sin2[:0], q_heads=2, kv_heads=1, eps=1e-6)
    with pytest.raises(ValueError):
        k_head_norm_mrope(kv, kw, pos, cos[:0], sin[:0], kv_heads=1, eps=1e-6)
    assert QKVZBA_ROW_ALIGNMENT == 32


@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_mrope_kv_write_fake_tensor_mode_tracing(kv_dtype):
    with FakeTensorMode():
        dev = torch.device("cuda")
        qkv, qw, kw, pos, cos, sin, slots, kc, vc, ks, vs = _make_mrope_tensors(
            16, 8, 1, kv_dtype=kv_dtype, device=dev
        )
        scale_kw = dict(k_scale=ks, v_scale=vs) if kv_dtype == torch.float8_e4m3fn else {}
        q_out = qk_head_norm_mrope_kv_write(
            qkv, qw, kw, pos, cos, sin, slots, kc, vc, q_heads=8, kv_heads=1, eps=1e-6, **scale_kw
        )
        assert q_out.shape == (16, 8, 256)
        assert q_out.dtype == torch.bfloat16
        assert q_out.device.type == "cuda"

        kv = qkv[:, 8 * 512 :]
        ret = k_head_norm_mrope_kv_write(
            kv, kw, pos, cos, sin, slots, kc, vc, kv_heads=1, eps=1e-6, **scale_kw
        )
        assert ret is None


def test_prepared_attention_mrope_kv_write_routing(monkeypatch):
    calls: list[str] = []

    def spy_qk_kv(*args, **kwargs):
        calls.append("qk_kv")
        return torch.empty((args[0].shape[0], kwargs["q_heads"], 256), dtype=args[0].dtype, device=args[0].device)

    def spy_k_kv(*args, **kwargs):
        calls.append("k_kv")

    def spy_qk(*args, **kwargs):
        calls.append("qk")
        t = args[0].shape[0]
        return (
            torch.empty((t, kwargs["q_heads"], 256), dtype=args[0].dtype, device=args[0].device),
            torch.empty((t, kwargs["kv_heads"], 256), dtype=args[0].dtype, device=args[0].device),
        )

    def spy_k(*args, **kwargs):
        calls.append("k")
        return torch.empty((args[0].shape[0], kwargs["kv_heads"], 256), dtype=args[0].dtype, device=args[0].device)

    def spy_paged_run(*args, **kwargs):
        calls.append("paged_write")

    monkeypatch.setattr(attention_mod, "qk_head_norm_mrope_kv_write", spy_qk_kv)
    monkeypatch.setattr(attention_mod, "k_head_norm_mrope_kv_write", spy_k_kv)
    monkeypatch.setattr(attention_mod, "qk_head_norm_mrope", spy_qk)
    monkeypatch.setattr(attention_mod, "k_head_norm_mrope", spy_k)
    monkeypatch.setattr(attention_mod.paged_kv_write, "run", spy_paged_run)

    def make_stub(device, kv_dtype=torch.float8_e4m3fn, k_eps=1e-6):
        qkv, qw, kw, pos, cos, sin, slots, kc, vc, ks, vs = _make_mrope_tensors(
            4, 4, 1, kv_dtype=kv_dtype, device=device
        )
        stub = PreparedAttention.__new__(PreparedAttention)
        stub.tokens = 4
        stub.q_heads = 4
        stub.kv_heads = 1
        stub._qk_norm_zero_centered = True
        stub.writer = object()
        stub.module = SimpleNamespace(
            q_norm=SimpleNamespace(weight=qw, eps=1e-6),
            k_norm=SimpleNamespace(weight=kw, eps=k_eps),
        )
        stub.rotary = SimpleNamespace(cos=cos, sin=sin)
        stub.state = SimpleNamespace(main_k_cache=kc, main_v_cache=vc)
        stub.constants = {"k_descale": ks, "v_descale": vs}
        meta = SimpleNamespace(rope_positions=pos, slot_mapping=slots)
        return stub, qkv, meta

    # CPU falls back cleanly to unfused qk_head_norm_mrope + paged_kv_write.run
    stub, qkv, meta = make_stub("cpu")
    stub._prepare_qkv_and_write_kv_runtime(qkv, meta)
    stub._prepare_kv_only_and_write_kv_runtime(qkv[:, 4 * 512 :], meta)
    assert calls == ["qk", "paged_write", "k", "paged_write"]
    calls.clear()

    # CUDA FP8 and BF16 route to fused kernels
    with FakeTensorMode():
        for kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
            stub, qkv, meta = make_stub("cuda", kv_dtype=kv_dtype)
            q_out = stub._prepare_qkv_and_write_kv_runtime(qkv, meta)
            assert q_out.shape == (4, 4, 256)
            stub._prepare_kv_only_and_write_kv_runtime(qkv[:, 4 * 512 :], meta)
        assert calls == ["qk_kv", "k_kv", "qk_kv", "k_kv"]
        calls.clear()

        # Expanded zero-stride cache view or missing FP8 scales falls back cleanly
        stub, qkv, meta = make_stub("cuda")
        stub.state.main_k_cache = stub.state.main_k_cache[:1].expand(8, 64, 1, 256)
        stub._prepare_qkv_and_write_kv_runtime(qkv, meta)
        stub._prepare_kv_only_and_write_kv_runtime(qkv[:, 4 * 512 :], meta)
        assert calls == ["qk", "paged_write", "k", "paged_write"]
        calls.clear()

        # Cross-device q_norm falls back on QK while keeping K-only fused
        stub, qkv, meta = make_stub("cuda")
        stub.module.q_norm.weight = stub.module.q_norm.weight.to("cpu")
        stub._prepare_qkv_and_write_kv_runtime(qkv, meta)
        stub._prepare_kv_only_and_write_kv_runtime(qkv[:, 4 * 512 :], meta)
        assert calls == ["qk", "paged_write", "k_kv"]
        calls.clear()

        # BF16 cache without k_descale/v_descale keys in constants stays on fused path cleanly
        stub, qkv, meta = make_stub("cuda", kv_dtype=torch.bfloat16)
        stub.constants = {}
        q_out = stub._prepare_qkv_and_write_kv_runtime(qkv, meta)
        assert q_out.shape == (4, 4, 256)
        stub._prepare_kv_only_and_write_kv_runtime(qkv[:, 4 * 512 :], meta)
        assert calls == ["qk_kv", "k_kv"]


def _make_fake_mxfp8_loader(monkeypatch, *, sources, formats):
    import b12x.gemm.blockscaled as blockscaled

    captured = {}

    def fake_pack_weight(values, scales, *, recipe=None, allocate=None):
        captured["values"] = values.clone()
        captured["scales"] = scales.clone()
        captured["recipe"] = recipe
        return SimpleNamespace(
            values=values,
            scales=scales,
            out_features=values.shape[0],
            in_features=values.shape[1],
            recipe=recipe,
        )

    monkeypatch.setattr(blockscaled, "pack_weight", fake_pack_weight)

    loader = DirectWeightLoader.__new__(DirectWeightLoader)
    loader.device = torch.device("cpu")
    loader.quantization = {}
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src: dst.copy_(src)
    loader.linear_format = lambda prefix: formats[prefix]
    return loader, captured


@pytest.mark.parametrize(
    ("qkvz_rows", "ba_rows", "expected_padded"),
    [
        (16384, 96, 16480),  # Qwen3.8 TP1 (already % 32 == 0)
        (8192, 48, 8256),    # Qwen3.8 TP2 (+16 zero rows)
        (4096, 24, 4128),    # Qwen3.8 TP4 (+8 zero rows)
        (3072, 16, 3104),    # Qwen4 TP4 (+16 zero rows)
    ],
)
def test_load_linear_group_mxfp8_row_alignment_padding(monkeypatch, qkvz_rows, ba_rows, expected_padded):
    in_features = 128
    w_qkvz = torch.ones((qkvz_rows, in_features), dtype=torch.float8_e4m3fn)
    s_qkvz = torch.full((qkvz_rows, in_features // 32), 129, dtype=torch.uint8)
    w_ba = torch.full((ba_rows, in_features), 2.0, dtype=torch.float8_e4m3fn)
    s_ba = torch.full((ba_rows, in_features // 32), 130, dtype=torch.uint8)
    sources = {
        "qkvz.weight": w_qkvz,
        "qkvz.weight_scale": s_qkvz,
        "ba.weight": w_ba,
        "ba.weight_scale": s_ba,
    }
    loader, captured = _make_fake_mxfp8_loader(
        monkeypatch, sources=sources, formats={"qkvz": "mxfp8", "ba": "mxfp8"}
    )
    packed = loader.load_linear_group(("qkvz", "ba"), row_alignment=32, temporary=True)
    real_rows = qkvz_rows + ba_rows
    assert packed.out_features == expected_padded
    assert captured["recipe"] == "mxfp8"
    assert captured["values"].shape == (expected_padded, in_features)
    assert captured["scales"].shape == (expected_padded, in_features // 32)
    assert torch.equal(captured["values"][:qkvz_rows].view(torch.uint8), w_qkvz.view(torch.uint8))
    assert torch.equal(captured["values"][qkvz_rows:real_rows].view(torch.uint8), w_ba.view(torch.uint8))
    assert torch.equal(captured["scales"][:qkvz_rows], s_qkvz)
    assert torch.equal(captured["scales"][qkvz_rows:real_rows], s_ba)
    if expected_padded > real_rows:
        assert torch.all(captured["values"][real_rows:].view(torch.uint8) == 0)
        assert torch.all(captured["scales"][real_rows:] == 127)


def test_load_linear_group_row_alignment_validation(monkeypatch):
    sources = {
        "a.weight": torch.zeros((16, 128), dtype=torch.bfloat16),
    }
    loader, _ = _make_fake_mxfp8_loader(monkeypatch, sources=sources, formats={"a": "bfloat16"})
    with pytest.raises(ValueError, match="positive integer"):
        loader.load_linear_group(("a",), row_alignment=0, temporary=True)
    with pytest.raises(ValueError, match="positive integer"):
        loader.load_linear_group(("a",), row_alignment=True, temporary=True)
    with pytest.raises(ValueError, match="MXFP8 and MXFP4"):
        loader.load_linear_group(("a",), row_alignment=32, temporary=True)


@pytest.mark.parametrize(
    ("geometry", "world_size"),
    [
        (QWEN38_GEOMETRY, 1),
        (QWEN38_GEOMETRY, 2),
        (QWEN38_GEOMETRY, 4),
        (QWEN4_35B_GEOMETRY, 1),
        (QWEN4_35B_GEOMETRY, 2),
        (QWEN4_35B_GEOMETRY, 4),
    ],
)
def test_qwen_weight_loader_load_gdn_projections_packs_ba_across_tp(geometry, world_size):
    recorded = {}

    class _StubQwenLoader(QwenWeightLoader):
        def __init__(self):
            self.geometry = geometry
            self.shard = TensorParallelShard(0, world_size)
            self.device = torch.device("cpu")

        def linear_format(self, prefix: str) -> str:
            return "mxfp8"

        def load_linear_group(self, prefixes, *, row_ranges=None, column_range=None, row_alignment=1, **kwargs):
            recorded["prefixes"] = tuple(prefixes)
            recorded["row_ranges"] = tuple(row_ranges)
            recorded["row_alignment"] = row_alignment
            total = sum(hi - lo for lo, hi in row_ranges)
            padded = (total + row_alignment - 1) // row_alignment * row_alignment
            return SimpleNamespace(out_features=padded, raw_rows=total)

        def load_linear(self, prefix: str, **kwargs):
            return SimpleNamespace(prefix=prefix, **kwargs)

    loader = _StubQwenLoader()
    projs = loader.load_gdn_projections("layers.0.linear_attn", pack_ba=True)
    assert set(projs) == {"in_proj_qkvzba", "out_proj"}
    assert recorded["row_alignment"] == 32
    local_k = geometry.linear_num_key_heads // world_size
    local_v = geometry.linear_num_value_heads // world_size
    qkvz_dim = (2 * local_k + 2 * local_v) * 128
    ba_dim = 2 * local_v
    assert projs["in_proj_qkvzba"].raw_rows == qkvz_dim + ba_dim
    assert projs["in_proj_qkvzba"].out_features == _aligned_qkvzba_dim(qkvz_dim, ba_dim)


@pytest.mark.parametrize(
    ("geometry", "world_size", "expected_stride"),
    [
        (QWEN38_GEOMETRY, 1, 16480),
        (QWEN38_GEOMETRY, 2, 8256),
        (QWEN38_GEOMETRY, 4, 4128),
        (QWEN4_35B_GEOMETRY, 1, 12352),
        (QWEN4_35B_GEOMETRY, 2, 6176),
        (QWEN4_35B_GEOMETRY, 4, 3104),
    ],
)
def test_gdn_scratch_and_mixed_scratch_padded_pack_ba(geometry, world_size, expected_stride):
    scratch = GDNScratch.allocate(
        8,
        torch.device("cpu"),
        world_size=world_size,
        hidden_size=geometry.hidden_size,
        key_heads=geometry.linear_num_key_heads,
        value_heads=geometry.linear_num_value_heads,
        pack_ba=True,
    )
    local_k = geometry.linear_num_key_heads // world_size
    local_v = geometry.linear_num_value_heads // world_size
    qkvz_dim = (2 * local_k + 2 * local_v) * 128
    ba_dim = 2 * local_v
    assert scratch.projected_qkvz.shape == (8, qkvz_dim)
    assert scratch.projected_ba.shape == (8, ba_dim)
    assert scratch.projected_qkvz.stride(0) == expected_stride
    assert scratch.projected_ba.stride(0) == expected_stride
    assert scratch.projected_ba.data_ptr() == scratch.projected_qkvz.data_ptr() + 2 * qkvz_dim

    sub = scratch.rows(3)
    assert sub.projected_qkvz.shape == (3, qkvz_dim)
    assert sub.projected_qkvz.stride(0) == expected_stride
    assert sub.projected_ba.data_ptr() == sub.projected_qkvz.data_ptr() + 2 * qkvz_dim

    # MixedScratch role partitions receive contiguous FunctionalStatePartition.gather(qkvz)
    # slices at runtime, so MixedScratch must stay pack_ba=False (stride == qkvz_dim) to match
    # short_conv.invocation_from_tensors preparation strides even when outer scratch is packed.
    mixed = MixedScratch.allocate(
        16, 4, torch.device("cpu"), world_size=world_size, geometry=geometry
    )
    assert mixed.prompt_gdn.projected_qkv.stride(0) == qkvz_dim
    assert mixed.decode_gdn.projected_qkv.stride(0) == qkvz_dim
    gathered_qkvz = torch.zeros((4, qkvz_dim), dtype=torch.bfloat16)
    gathered_proj, _ = gathered_qkvz.split(((2 * local_k + local_v) * 128, local_v * 128), dim=-1)
    assert gathered_proj.stride() == mixed.decode_gdn.projected_qkv.stride()
    from b12x.sequence import short_conv

    conv_dim = (2 * local_k + local_v) * 128
    conv_w = torch.zeros((conv_dim, 4), dtype=torch.bfloat16)
    qsl = torch.zeros((2,), dtype=torch.int32)
    slots_t = torch.zeros((1,), dtype=torch.int64)
    fresh = torch.zeros((1,), dtype=torch.bool)
    acc = torch.ones((1,), dtype=torch.int32)
    nseq = torch.zeros((1,), dtype=torch.int32)
    ntok = torch.zeros((1,), dtype=torch.int32)
    cstate = torch.zeros((2, conv_dim, 5), dtype=torch.bfloat16)
    out = torch.zeros((4, conv_dim), dtype=torch.bfloat16)
    inv_prep = short_conv.invocation_from_tensors(
        x=mixed.decode_gdn.projected_qkv, conv_weight=conv_w, query_start_loc=qsl,
        state_slot_ids=slots_t, state_is_fresh=fresh, num_accepted_tokens=acc,
        num_seqs=nseq, num_tokens=ntok, conv_state=cstate, out=out,
    )
    inv_run = short_conv.invocation_from_tensors(
        x=gathered_proj, conv_weight=conv_w, query_start_loc=qsl,
        state_slot_ids=slots_t, state_is_fresh=fresh, num_accepted_tokens=acc,
        num_seqs=nseq, num_tokens=ntok, conv_state=cstate, out=out,
    )
    assert inv_prep == inv_run
    assert inv_prep["input_row_stride"] == inv_run["input_row_stride"] == qkvz_dim

    # Verify PreparedGDN.project_input_runtime slices exact unpadded qkvz & ba from padded output
    owner = PreparedGDN.__new__(PreparedGDN)
    owner._functional_ready = True
    owner.key_heads = local_k
    owner.value_heads = local_v
    owner.conv_dim = (2 * local_k + local_v) * 128
    owner.v_dim = local_v * 128
    owner.qkvz_dim = qkvz_dim
    owner.ba_dim = ba_dim
    owner.fused_qkvzba = True
    owner.fused_qkvz = False
    owner.parallel_projections = None
    owner._input_encoded_keys = ()
    packed_out = torch.arange(2 * expected_stride, dtype=torch.bfloat16).view(2, expected_stride)
    owner.projections = {"in_proj_qkvzba": lambda source: packed_out}
    projected, z, a, b, qkvz, ba = owner.project_input_runtime(torch.zeros((2, geometry.hidden_size), dtype=torch.bfloat16))
    assert qkvz.shape == (2, qkvz_dim)
    assert ba.shape == (2, ba_dim)
    assert projected.shape == (2, (2 * local_k + local_v) * 128)
    assert z.shape == (2, local_v * 128)
    assert b.shape == (2, local_v)
    assert a.shape == (2, local_v)
    assert torch.equal(qkvz, packed_out[:, :qkvz_dim])
    assert torch.equal(ba, packed_out[:, qkvz_dim : qkvz_dim + ba_dim])


@pytest.mark.parametrize(
    ("geometry", "world_size"),
    [
        (QWEN38_GEOMETRY, 1),
        (QWEN38_GEOMETRY, 2),
        (QWEN38_GEOMETRY, 4),
        (QWEN4_35B_GEOMETRY, 1),
        (QWEN4_35B_GEOMETRY, 2),
        (QWEN4_35B_GEOMETRY, 4),
    ],
)
def test_gdn_scratch_contiguous_qkvz_ba_zero_copy_and_validation(geometry, world_size):
    tokens = 7
    scratch = GDNScratch.allocate(
        tokens,
        torch.device("cpu"),
        world_size=world_size,
        hidden_size=geometry.hidden_size,
        key_heads=geometry.linear_num_key_heads,
        value_heads=geometry.linear_num_value_heads,
        pack_ba=True,
    )
    local_k = geometry.linear_num_key_heads // world_size
    local_v = geometry.linear_num_value_heads // world_size
    conv_dim = (2 * local_k + local_v) * 128
    qkvz_dim = (2 * local_k + 2 * local_v) * 128
    ba_dim = 2 * local_v
    packed_stride = _aligned_qkvzba_dim(qkvz_dim, ba_dim)

    for candidate, rows in ((scratch, tokens), (scratch.rows(3), 3)):
        split = candidate.contiguous_qkvz_ba()
        assert split.projected_qkvz.shape == (rows, qkvz_dim)
        assert split.projected_qkvz.stride() == (qkvz_dim, 1)
        assert split.projected_ba.shape == (rows, ba_dim)
        assert split.projected_ba.stride() == (ba_dim, 1)
        assert split.projected_qkv.shape == (rows, conv_dim)
        assert split.projected_qkv.stride() == (qkvz_dim, 1)
        assert split.z.shape == (rows, local_v * 128)
        assert split.z.stride() == (qkvz_dim, 1)
        assert split.b.shape == (rows, local_v)
        assert split.a.shape == (rows, local_v)
        assert split.projected_qkvz.data_ptr() == candidate.projected_qkvz.data_ptr()
        assert split.projected_ba.data_ptr() % 16 == 0
        qkvz_end = split.projected_qkvz.data_ptr() + rows * qkvz_dim * 2
        ba_end = split.projected_ba.data_ptr() + rows * ba_dim * 2
        backing_end = candidate.projected_qkvz.data_ptr() + rows * packed_stride * 2
        assert qkvz_end <= split.projected_ba.data_ptr()
        assert ba_end <= backing_end

        # Distinct writes into QKV/Z and B/A must not alias each other.
        split.projected_qkvz.fill_(1.5)
        split.projected_ba.fill_(-2.5)
        assert torch.all(split.projected_qkvz == 1.5)
        assert torch.all(split.projected_ba == -2.5)
        # Idempotent on already contiguous scratch.
        assert split.contiguous_qkvz_ba() is split

    # Non-adjacent strided views must be rejected cleanly.
    bad_ba = torch.zeros((tokens, packed_stride), dtype=torch.bfloat16)[:, qkvz_dim : qkvz_dim + ba_dim]
    bad = GDNScratch(
        **{
            **{f.name: getattr(scratch, f.name) for f in scratch.__dataclass_fields__.values()},
            "projected_ba": bad_ba,
        }
    )
    with pytest.raises(ValueError, match="packed adjacent"):
        bad.contiguous_qkvz_ba()


def test_slice_mxfp8_weight_rows_cpu_validation():
    assert _PREFILL_SPLIT_QKVZBA_MIN_TOKENS == 4096
    assert _slice_mxfp8_weight_rows(object(), 0, 128) is None
    assert _slice_mxfp8_weight_rows(object(), -128, 128) is None
    assert _slice_mxfp8_weight_rows(object(), 64, 128) is None
    assert _slice_mxfp8_weight_rows(object(), 128, 128) is None


# ---------------------------------------------------------------------------
# CUDA parity & CUDA-graph tests
# ---------------------------------------------------------------------------

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)

@CUDA
@pytest.mark.parametrize("scale_val", [1.0, 0.5, 2.5, 0.125])
def test_mrope_kv_write_fp8_exhaustive_bf16_bit_exact_vs_b12x(scale_val):
    """All 65,536 BF16 bit patterns quantize to FP8 identically to b12x paged_kv_write."""
    from b12x.attention import paged_kv_write

    device = torch.device("cuda")
    # 65,536 BF16 values = 256 tokens x 1 kv_head x 256 head_dim
    all_bf16 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16).view(torch.bfloat16)
    tokens, kv_heads, head_dim, page_size = 256, 1, 256, 64
    pages = 4
    v_in = all_bf16.view(tokens, kv_heads, head_dim)
    # Use identity K norm (not tested here; test V direct quantization across all 65,536 patterns)
    kv_in = torch.cat((torch.zeros_like(v_in), v_in), dim=-1).view(tokens, 2 * head_dim).contiguous()
    kw = torch.zeros((head_dim,), dtype=torch.bfloat16, device=device)
    pos = torch.zeros((tokens, 3), dtype=torch.int64, device=device)
    cos = torch.ones((4, 32), dtype=torch.float32, device=device)
    sin = torch.zeros((4, 32), dtype=torch.float32, device=device)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    k_scale = torch.tensor([scale_val], dtype=torch.float32, device=device)
    v_scale = torch.tensor([scale_val], dtype=torch.float32, device=device)

    kc_fused = torch.zeros((pages, page_size, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    vc_fused = torch.zeros_like(kc_fused)
    k_head_norm_mrope_kv_write(
        kv_in, kw, pos, cos, sin, slots, kc_fused, vc_fused,
        k_scale=k_scale, v_scale=v_scale, kv_heads=kv_heads, eps=1e-6,
    )

    kc_ref = torch.zeros_like(kc_fused)
    vc_ref = torch.zeros_like(vc_fused)
    plan = paged_kv_write.plan(paged_kv_write.Caps(
        device=device, num_kv_heads=kv_heads, head_dim_k=head_dim, head_dim_v=head_dim,
        page_size=page_size, kv_dtype=torch.float8_e4m3fn,
    ))
    k_ref = k_head_norm_mrope(kv_in, kw, pos, cos, sin, kv_heads=kv_heads, eps=1e-6)
    paged_kv_write.run(
        plan, key=k_ref, value=v_in, k_cache=kc_ref, v_cache=vc_ref,
        slot_mapping=slots, k_scale=k_scale, v_scale=v_scale,
    )

    assert torch.equal(vc_fused.view(torch.uint8), vc_ref.view(torch.uint8))
    assert torch.equal(kc_fused.view(torch.uint8), kc_ref.view(torch.uint8))


@CUDA
@pytest.mark.parametrize(("q_heads", "kv_heads"), [(16, 2), (8, 1), (4, 1)])
@pytest.mark.parametrize("tokens", [1, 17, 64])
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("zero_centered", [True, False])
def test_qk_head_norm_mrope_kv_write_matches_unfused_cuda(q_heads, kv_heads, tokens, kv_dtype, zero_centered):
    from b12x.attention import paged_kv_write

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1234 + tokens * 7 + q_heads)
    head_dim, page_size, pages = 256, 64, 4
    qkv = torch.randn((tokens, (q_heads + kv_heads) * 2 * head_dim), dtype=torch.bfloat16, device=device, generator=gen)
    qw = torch.randn((head_dim,), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    kw = torch.randn((head_dim,), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    pos = torch.randint(0, 48, (tokens, 3), dtype=torch.int64, device=device, generator=gen)
    angles = torch.randn((64, 32), dtype=torch.float32, device=device, generator=gen)
    cos, sin = torch.cos(angles), torch.sin(angles)

    # Mix valid slots, -1 inactive slots, and OOB slots >= pages * page_size
    slots = torch.arange(tokens, dtype=torch.int64, device=device) * 3
    if tokens >= 3:
        slots[1] = -1
        slots[-1] = pages * page_size + 5

    k_scale = torch.tensor([0.75], dtype=torch.float32, device=device)
    v_scale = torch.tensor([1.25], dtype=torch.float32, device=device)

    # Initialize caches with non-zero sentinels to prove inactive/OOB slots are untouched
    sentinel_u8 = 0x3A if kv_dtype == torch.float8_e4m3fn else 0x3C00
    kc_fused = torch.empty((pages, page_size, kv_heads, head_dim), dtype=kv_dtype, device=device)
    vc_fused = torch.empty_like(kc_fused)
    view_dt = torch.uint8 if kv_dtype == torch.float8_e4m3fn else torch.uint16
    kc_fused.view(view_dt).fill_(sentinel_u8)
    vc_fused.view(view_dt).fill_(sentinel_u8)
    kc_ref = kc_fused.clone()
    vc_ref = vc_fused.clone()

    scale_kw = dict(k_scale=k_scale, v_scale=v_scale) if kv_dtype == torch.float8_e4m3fn else {}
    q_fused = qk_head_norm_mrope_kv_write(
        qkv, qw, kw, pos, cos, sin, slots, kc_fused, vc_fused,
        q_heads=q_heads, kv_heads=kv_heads, eps=1e-6, zero_centered=zero_centered, **scale_kw,
    )

    q_ref, k_ref = qk_head_norm_mrope(
        qkv, qw, kw, pos, cos, sin,
        q_heads=q_heads, kv_heads=kv_heads, eps=1e-6, zero_centered=zero_centered,
    )
    v_ref = qkv[:, q_heads * 512 + kv_heads * 256 :].view(tokens, kv_heads, head_dim)
    plan = paged_kv_write.plan(paged_kv_write.Caps(
        device=device, num_kv_heads=kv_heads, head_dim_k=head_dim, head_dim_v=head_dim,
        page_size=page_size, kv_dtype=kv_dtype,
    ))
    paged_kv_write.run(
        plan, key=k_ref, value=v_ref, k_cache=kc_ref, v_cache=vc_ref,
        slot_mapping=slots, k_scale=k_scale, v_scale=v_scale,
    )

    assert torch.equal(q_fused.view(torch.uint16), q_ref.view(torch.uint16))
    assert torch.equal(kc_fused.view(view_dt), kc_ref.view(view_dt))
    assert torch.equal(vc_fused.view(view_dt), vc_ref.view(view_dt))


@CUDA
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("strided", [False, True])
def test_k_head_norm_mrope_kv_write_matches_unfused_cuda(kv_dtype, strided):
    from b12x.attention import paged_kv_write

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(999)
    tokens, q_heads, kv_heads, head_dim, page_size, pages = 19, 8, 2, 256, 64, 4
    qkv = torch.randn((tokens, (q_heads + kv_heads) * 2 * head_dim), dtype=torch.bfloat16, device=device, generator=gen)
    kv_in = qkv[:, q_heads * 512 :] if strided else qkv[:, q_heads * 512 :].contiguous()
    kw = torch.randn((head_dim,), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    pos = torch.randint(0, 48, (tokens, 3), dtype=torch.int64, device=device, generator=gen)
    angles = torch.randn((64, 32), dtype=torch.float32, device=device, generator=gen)
    cos, sin = torch.cos(angles), torch.sin(angles)
    slots = torch.arange(tokens, dtype=torch.int64, device=device) * 2
    slots[0] = -1
    slots[-1] = pages * page_size + 1

    k_scale = torch.tensor([0.8], dtype=torch.float32, device=device)
    v_scale = torch.tensor([1.1], dtype=torch.float32, device=device)
    view_dt = torch.uint8 if kv_dtype == torch.float8_e4m3fn else torch.uint16
    kc_fused = torch.zeros((pages, page_size, kv_heads, head_dim), dtype=kv_dtype, device=device)
    vc_fused = torch.zeros_like(kc_fused)
    kc_ref, vc_ref = kc_fused.clone(), vc_fused.clone()

    scale_kw = dict(k_scale=k_scale, v_scale=v_scale) if kv_dtype == torch.float8_e4m3fn else {}
    k_head_norm_mrope_kv_write(
        kv_in, kw, pos, cos, sin, slots, kc_fused, vc_fused,
        kv_heads=kv_heads, eps=1e-6, **scale_kw,
    )
    k_ref = k_head_norm_mrope(kv_in, kw, pos, cos, sin, kv_heads=kv_heads, eps=1e-6)
    v_ref = kv_in[:, kv_heads * 256 :].view(tokens, kv_heads, head_dim)
    plan = paged_kv_write.plan(paged_kv_write.Caps(
        device=device, num_kv_heads=kv_heads, head_dim_k=head_dim, head_dim_v=head_dim,
        page_size=page_size, kv_dtype=kv_dtype,
    ))
    paged_kv_write.run(
        plan, key=k_ref, value=v_ref, k_cache=kc_ref, v_cache=vc_ref,
        slot_mapping=slots, k_scale=k_scale, v_scale=v_scale,
    )
    assert torch.equal(kc_fused.view(view_dt), kc_ref.view(view_dt))
    assert torch.equal(vc_fused.view(view_dt), vc_ref.view(view_dt))


@CUDA
def test_mrope_kv_write_cuda_graph_capture_and_replay():
    from b12x.attention import paged_kv_write

    device = torch.device("cuda")
    tokens, q_heads, kv_heads, head_dim, page_size, pages = 16, 16, 2, 256, 64, 4
    qkv, qw, kw, pos, cos, sin, slots, kc, vc, ks, vs = _make_mrope_tensors(
        tokens, q_heads, kv_heads, pages=pages, page_size=page_size, device=device
    )
    # Warmup
    q_graph_out = qk_head_norm_mrope_kv_write(
        qkv, qw, kw, pos, cos, sin, slots, kc, vc, k_scale=ks, v_scale=vs,
        q_heads=q_heads, kv_heads=kv_heads, eps=1e-6,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q_graph_out = qk_head_norm_mrope_kv_write(
            qkv, qw, kw, pos, cos, sin, slots, kc, vc, k_scale=ks, v_scale=vs,
            q_heads=q_heads, kv_heads=kv_heads, eps=1e-6,
        )

    plan = paged_kv_write.plan(paged_kv_write.Caps(
        device=device, num_kv_heads=kv_heads, head_dim_k=head_dim, head_dim_v=head_dim,
        page_size=page_size, kv_dtype=torch.float8_e4m3fn,
    ))
    for step in range(2):
        gen = torch.Generator(device=device).manual_seed(500 + step)
        qkv.copy_(torch.randn_like(qkv, generator=gen))
        pos.copy_(torch.randint(0, 32, pos.shape, dtype=torch.int64, device=device, generator=gen))
        slots.copy_(torch.arange(tokens, dtype=torch.int64, device=device) + step * 32)
        slots[0] = -1
        kc.zero_()
        vc.zero_()
        graph.replay()
        torch.cuda.synchronize()

        kc_ref = torch.zeros_like(kc)
        vc_ref = torch.zeros_like(vc)
        q_ref, k_ref = qk_head_norm_mrope(
            qkv, qw, kw, pos, cos, sin, q_heads=q_heads, kv_heads=kv_heads, eps=1e-6
        )
        v_ref = qkv[:, q_heads * 512 + kv_heads * 256 :].view(tokens, kv_heads, head_dim)
        paged_kv_write.run(
            plan, key=k_ref, value=v_ref, k_cache=kc_ref, v_cache=vc_ref,
            slot_mapping=slots, k_scale=ks, v_scale=vs,
        )
        assert torch.equal(q_graph_out.view(torch.uint16), q_ref.view(torch.uint16))
        assert torch.equal(kc.view(torch.uint8), kc_ref.view(torch.uint8))
        assert torch.equal(vc.view(torch.uint8), vc_ref.view(torch.uint8))


@CUDA
@pytest.mark.parametrize(
    ("hidden", "qkvz_rows", "ba_rows", "padded_rows"),
    [
        (2560, 8192, 48, 8256),  # Qwen3.8 TP2
        (2560, 4096, 24, 4128),  # Qwen3.8 TP4
        (2048, 3072, 16, 3104),  # Qwen4-35B TP4
    ],
)
@pytest.mark.parametrize("tokens", [1, 16, 64])
def test_padded_mxfp8_in_proj_qkvzba_matches_separate_cuda(hidden, qkvz_rows, ba_rows, padded_rows, tokens):
    from b12x.gemm import blockscaled

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(777 + tokens + ba_rows)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5

    # Build MXFP8 weights & scales directly
    w_qkvz = (torch.randn((qkvz_rows, hidden), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    s_qkvz = torch.randint(125, 130, (qkvz_rows, hidden // 32), dtype=torch.uint8, device=device, generator=gen)
    w_ba = (torch.randn((ba_rows, hidden), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    s_ba = torch.randint(125, 130, (ba_rows, hidden // 32), dtype=torch.uint8, device=device, generator=gen)

    w_comb = torch.zeros((padded_rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    s_comb = torch.full((padded_rows, hidden // 32), 127, dtype=torch.uint8, device=device)
    real_rows = qkvz_rows + ba_rows
    w_comb[:qkvz_rows].copy_(w_qkvz)
    w_comb[qkvz_rows:real_rows].copy_(w_ba)
    s_comb[:qkvz_rows].copy_(s_qkvz)
    s_comb[qkvz_rows:real_rows].copy_(s_ba)

    p_qkvz = blockscaled.pack_weight(w_qkvz, s_qkvz, recipe="mxfp8")
    p_ba = blockscaled.pack_weight(w_ba, s_ba, recipe="mxfp8")
    p_comb = blockscaled.pack_weight(w_comb, s_comb, recipe="mxfp8")

    out_qkvz = blockscaled.mm(x, p_qkvz)
    out_ba = blockscaled.mm(x, p_ba)
    out_comb = blockscaled.mm(x, p_comb)

    assert out_comb.shape == (tokens, padded_rows)
    torch.testing.assert_close(out_comb[:, :qkvz_rows], out_qkvz, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_comb[:, qkvz_rows:real_rows], out_ba, atol=2e-2, rtol=2e-2)
    assert torch.all(out_comb[:, real_rows:] == 0)


def test_load_linear_group_mxfp4_row_alignment_padding(monkeypatch):
    import b12x.gemm.blockscaled as blockscaled
    import b12x.quantization as quantization

    captured = {}

    def fake_swizzle(scales, *, allocate=None):
        captured["raw_scales"] = scales.clone()
        return scales

    from dataclasses import dataclass

    @dataclass
    class _FakeMXFP4:
        values: torch.Tensor
        scales: torch.Tensor
        out_features: int
        in_features: int
        recipe: str

    def fake_pack_weight(values, scales, *, recipe=None, allocate=None):
        captured["values"] = values.clone()
        captured["recipe"] = recipe
        return _FakeMXFP4(
            values=values,
            scales=scales,
            out_features=values.shape[0],
            in_features=values.shape[1] * 2,
            recipe=recipe,
        )

    monkeypatch.setattr(quantization, "swizzle_block_scale", fake_swizzle)
    monkeypatch.setattr(blockscaled, "pack_weight", fake_pack_weight)

    in_features = 256
    sources = {
        "qkvz.weight": torch.full((64, in_features // 2), 0x21, dtype=torch.uint8),
        "qkvz.weight_scale": torch.full((64, in_features // 32), 129, dtype=torch.uint8),
        "ba.weight": torch.full((16, in_features // 2), 0x43, dtype=torch.uint8),
        "ba.weight_scale": torch.full((16, in_features // 32), 130, dtype=torch.uint8),
    }
    loader = DirectWeightLoader.__new__(DirectWeightLoader)
    loader.device = torch.device("cpu")
    loader.quantization = {}
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src: dst.copy_(src)
    loader.linear_format = lambda prefix: "mxfp4"

    packed = loader.load_linear_group(("qkvz", "ba"), row_alignment=32, temporary=True)
    assert packed.out_features == 96
    assert captured["recipe"] == "mxfp4"
    assert torch.all(captured["values"][80:] == 0)
    assert torch.all(captured["raw_scales"][80:] == 127)


@CUDA
def test_mrope_kv_write_clamps_oob_rope_positions_cuda():
    from b12x.attention import paged_kv_write

    device = torch.device("cuda")
    tokens, q_heads, kv_heads, head_dim, page_size, pages = 8, 4, 1, 256, 64, 2
    qkv, qw, kw, pos, cos, sin, slots, kc, vc, ks, vs = _make_mrope_tensors(
        tokens, q_heads, kv_heads, pages=pages, page_size=page_size, device=device
    )
    gen = torch.Generator(device=device).manual_seed(321)
    qkv.copy_(torch.randn_like(qkv, generator=gen))
    angles = torch.randn((16, 32), dtype=torch.float32, device=device, generator=gen)
    cos, sin = torch.cos(angles), torch.sin(angles)
    # Include negative and >= rope_cos.shape[0] (16) positions on both active and inactive slots
    pos.copy_(torch.tensor([
        [-5, 0, 16],
        [17, 100, -1],
        [15, 16, 999],
        [0, 1, 2],
        [16, 16, 16],
        [-10, -20, -30],
        [7, 8, 9],
        [20, 30, 40],
    ], dtype=torch.int64, device=device))
    slots[1] = -1  # inactive Q still runs without OOB RoPE read
    clamped_pos = pos.clamp(0, cos.shape[0] - 1)

    q_fused = qk_head_norm_mrope_kv_write(
        qkv, qw, kw, pos, cos, sin, slots, kc, vc, k_scale=ks, v_scale=vs,
        q_heads=q_heads, kv_heads=kv_heads, eps=1e-6,
    )
    kc_ref, vc_ref = torch.zeros_like(kc), torch.zeros_like(vc)
    # Pass unmodified OOB pos directly to fallback kernels to verify identical upper+lower clamping.
    q_ref, k_ref = qk_head_norm_mrope(
        qkv, qw, kw, pos, cos, sin, q_heads=q_heads, kv_heads=kv_heads, eps=1e-6
    )
    q_clamped, k_clamped = qk_head_norm_mrope(
        qkv, qw, kw, clamped_pos, cos, sin, q_heads=q_heads, kv_heads=kv_heads, eps=1e-6
    )
    assert torch.equal(q_ref.view(torch.uint16), q_clamped.view(torch.uint16))
    assert torch.equal(k_ref.view(torch.uint16), k_clamped.view(torch.uint16))
    k_only_ref = k_head_norm_mrope(
        qkv[:, q_heads * 512 :], kw, pos, cos, sin, kv_heads=kv_heads, eps=1e-6
    )
    assert torch.equal(k_only_ref.view(torch.uint16), k_clamped.view(torch.uint16))

    v_ref = qkv[:, q_heads * 512 + kv_heads * 256 :].view(tokens, kv_heads, head_dim)
    plan = paged_kv_write.plan(paged_kv_write.Caps(
        device=device, num_kv_heads=kv_heads, head_dim_k=head_dim, head_dim_v=head_dim,
        page_size=page_size, kv_dtype=torch.float8_e4m3fn,
    ))
    paged_kv_write.run(plan, key=k_ref, value=v_ref, k_cache=kc_ref, v_cache=vc_ref,
                       slot_mapping=slots, k_scale=ks, v_scale=vs)
    assert torch.equal(q_fused.view(torch.uint16), q_ref.view(torch.uint16))
    assert torch.equal(kc.view(torch.uint8), kc_ref.view(torch.uint8))
    assert torch.equal(vc.view(torch.uint8), vc_ref.view(torch.uint8))

    # Cache-only K/V kernel also clamps OOB positions cleanly
    kc2, vc2 = torch.zeros_like(kc), torch.zeros_like(vc)
    k_head_norm_mrope_kv_write(
        qkv[:, q_heads * 512 :], kw, pos, cos, sin, slots, kc2, vc2,
        k_scale=ks, v_scale=vs, kv_heads=kv_heads, eps=1e-6,
    )
    assert torch.equal(kc2.view(torch.uint8), kc_ref.view(torch.uint8))
    assert torch.equal(vc2.view(torch.uint8), vc_ref.view(torch.uint8))


@CUDA
@pytest.mark.parametrize("kernel_kind", ["qk", "k_only"])
def test_mrope_kv_write_torch_compile_fullgraph_mutates_and_rebinds_cuda(kernel_kind):
    from b12x.attention import paged_kv_write

    device = torch.device("cuda")
    tokens, q_heads, kv_heads, head_dim, page_size, pages = 8, 8, 1, 256, 64, 2
    qkv, qw, kw, pos, cos, sin, slots_a, kc_a, vc_a, ks, vs = _make_mrope_tensors(
        tokens, q_heads, kv_heads, pages=pages, page_size=page_size, device=device
    )
    kc_b, vc_b = torch.zeros_like(kc_a), torch.zeros_like(vc_a)
    gen = torch.Generator(device=device).manual_seed(654 + (1 if kernel_kind == "k_only" else 0))
    qkv_a = torch.randn_like(qkv, generator=gen)
    qkv_b = torch.randn_like(qkv, generator=gen)
    angles = torch.randn((32, 32), dtype=torch.float32, device=device, generator=gen)
    cos, sin = torch.cos(angles), torch.sin(angles)
    slots_b = slots_a + 64

    @torch.compile(fullgraph=True)
    def compiled_qk(qkv_t, pos_t, slots_t, kc_t, vc_t):
        return qk_head_norm_mrope_kv_write(
            qkv_t, qw, kw, pos_t, cos, sin, slots_t, kc_t, vc_t,
            k_scale=ks, v_scale=vs, q_heads=q_heads, kv_heads=kv_heads, eps=1e-6,
        )

    @torch.compile(fullgraph=True)
    def compiled_k_only(kv_t, pos_t, slots_t, kc_t, vc_t):
        k_head_norm_mrope_kv_write(
            kv_t, kw, pos_t, cos, sin, slots_t, kc_t, vc_t,
            k_scale=ks, v_scale=vs, kv_heads=kv_heads, eps=1e-6,
        )

    plan = paged_kv_write.plan(paged_kv_write.Caps(
        device=device, num_kv_heads=kv_heads, head_dim_k=head_dim, head_dim_v=head_dim,
        page_size=page_size, kv_dtype=torch.float8_e4m3fn,
    ))

    def ref_kv(qkv_t, slots_t):
        kc_ref = torch.zeros_like(kc_a)
        vc_ref = torch.zeros_like(vc_a)
        q_ref, k_ref = qk_head_norm_mrope(
            qkv_t, qw, kw, pos, cos, sin, q_heads=q_heads, kv_heads=kv_heads, eps=1e-6
        )
        v_ref = qkv_t[:, q_heads * 512 + kv_heads * 256 :].view(tokens, kv_heads, head_dim)
        paged_kv_write.run(plan, key=k_ref, value=v_ref, k_cache=kc_ref, v_cache=vc_ref,
                           slot_mapping=slots_t, k_scale=ks, v_scale=vs)
        return q_ref, kc_ref, vc_ref

    # Step 1: write pool A and verify independently
    if kernel_kind == "qk":
        q_a = compiled_qk(qkv_a, pos, slots_a, kc_a, vc_a)
    else:
        compiled_k_only(qkv_a[:, q_heads * 512 :], pos, slots_a, kc_a, vc_a)
    q_ref_a, kc_ref_a, vc_ref_a = ref_kv(qkv_a, slots_a)
    if kernel_kind == "qk":
        assert torch.equal(q_a.view(torch.uint16), q_ref_a.view(torch.uint16))
    assert torch.equal(kc_a.view(torch.uint8), kc_ref_a.view(torch.uint8))
    assert torch.equal(vc_a.view(torch.uint8), vc_ref_a.view(torch.uint8))

    kc_a_snap = kc_a.view(torch.uint8).clone()
    vc_a_snap = vc_a.view(torch.uint8).clone()

    # Step 2: rebind to pool B with shifted slots & new values; verify pool B updated and pool A untouched
    if kernel_kind == "qk":
        q_b = compiled_qk(qkv_b, pos, slots_b, kc_b, vc_b)
    else:
        compiled_k_only(qkv_b[:, q_heads * 512 :], pos, slots_b, kc_b, vc_b)
    q_ref_b, kc_ref_b, vc_ref_b = ref_kv(qkv_b, slots_b)
    if kernel_kind == "qk":
        assert torch.equal(q_b.view(torch.uint16), q_ref_b.view(torch.uint16))
    assert torch.equal(kc_b.view(torch.uint8), kc_ref_b.view(torch.uint8))
    assert torch.equal(vc_b.view(torch.uint8), vc_ref_b.view(torch.uint8))
    assert torch.equal(kc_a.view(torch.uint8), kc_a_snap)
    assert torch.equal(vc_a.view(torch.uint8), vc_a_snap)


@CUDA
@pytest.mark.parametrize(
    ("hidden", "qkvz_rows", "ba_rows", "padded_rows"),
    [
        (2560, 8192, 48, 8256),  # Qwen3.8 TP2
        (2048, 3072, 16, 3104),  # Qwen4-35B TP4
    ],
)
def test_direct_weight_loader_padded_mxfp8_cuda_parity(hidden, qkvz_rows, ba_rows, padded_rows):
    from b12x.gemm import blockscaled

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(4242 + ba_rows)
    w_qkvz = (torch.randn((qkvz_rows, hidden), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    s_qkvz = torch.randint(125, 130, (qkvz_rows, hidden // 32), dtype=torch.uint8, device=device, generator=gen)
    w_ba = (torch.randn((ba_rows, hidden), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    s_ba = torch.randint(125, 130, (ba_rows, hidden // 32), dtype=torch.uint8, device=device, generator=gen)
    sources = {
        "qkvz.weight": w_qkvz,
        "qkvz.weight_scale": s_qkvz,
        "ba.weight": w_ba,
        "ba.weight_scale": s_ba,
    }
    loader = DirectWeightLoader.__new__(DirectWeightLoader)
    loader.device = device
    loader.quantization = {}
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src: dst.copy_(src)
    loader.linear_format = lambda prefix: "mxfp8"

    p_comb = loader.load_linear_group(("qkvz", "ba"), row_alignment=32, temporary=True)
    p_qkvz = loader.load_linear_group(("qkvz",), temporary=True)
    p_ba = loader.load_linear_group(("ba",), temporary=True)
    assert p_comb.out_features == padded_rows

    x = torch.randn((16, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    out_comb = blockscaled.mm(x, p_comb)
    out_qkvz = blockscaled.mm(x, p_qkvz)
    out_ba = blockscaled.mm(x, p_ba)
    real_rows = qkvz_rows + ba_rows
    torch.testing.assert_close(out_comb[:, :qkvz_rows], out_qkvz, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_comb[:, qkvz_rows:real_rows], out_ba, atol=2e-2, rtol=2e-2)
    assert torch.all(out_comb[:, real_rows:] == 0)


@CUDA
@pytest.mark.parametrize(
    ("geometry", "world_size", "expected_padded"),
    [
        (QWEN38_GEOMETRY, 2, 8256),     # Qwen3.8 TP2 (8192 + 48 -> 8256)
        (QWEN4_35B_GEOMETRY, 4, 3104),  # Qwen4-35B TP4 (3072 + 16 -> 3104)
    ],
)
def test_prepared_gdn_end_to_end_padded_qkvzba_cuda(geometry, world_size, expected_padded):
    """Real PreparedGDN (both bound and functional) runs end-to-end on padded MXFP8 in_proj_qkvzba."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.gated_delta import GDNState
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    device = torch.device("cuda")
    local_k = geometry.linear_num_key_heads // world_size
    local_v = geometry.linear_num_value_heads // world_size
    conv_dim = (2 * local_k + local_v) * 128
    v_dim = local_v * 128
    qkvz_dim = conv_dim + v_dim
    ba_dim = 2 * local_v
    hidden = geometry.hidden_size
    tokens, seqs, slots = 4, 4, 8

    gen = torch.Generator(device=device).manual_seed(9090 + expected_padded)

    # Synthetic canonical GDN module matching _validate_geometry
    conv_weight = torch.randn((conv_dim, 1, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.1
    module = SimpleNamespace(
        num_k_heads=local_k,
        num_v_heads=local_v,
        head_k_dim=128,
        head_v_dim=128,
        conv_dim=conv_dim,
        conv_kernel_size=4,
        hidden_size=hidden,
        activation="silu",
        conv1d=SimpleNamespace(weight=conv_weight, bias=None),
        norm=SimpleNamespace(
            weight=torch.ones((128,), dtype=torch.bfloat16, device=device),
            eps=1e-6,
            variance_epsilon=1e-6,
            activation="silu",
        ),
        A_log=torch.zeros((local_v,), dtype=torch.float32, device=device),
        dt_bias=torch.zeros((local_v,), dtype=torch.bfloat16, device=device),
    )

    # Load identical MXFP8 weights both as padded combined in_proj_qkvzba and as separate qkvz + ba
    def rand_mxfp8(rows, cols):
        w = (torch.randn((rows, cols), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.float8_e4m3fn)
        s = torch.randint(125, 129, (rows, cols // 32), dtype=torch.uint8, device=device, generator=gen)
        return w, s

    w_qkvz, s_qkvz = rand_mxfp8(qkvz_dim, hidden)
    w_ba, s_ba = rand_mxfp8(ba_dim, hidden)
    w_out, s_out = rand_mxfp8(hidden, v_dim)
    sources = {
        "qkvz.weight": w_qkvz,
        "qkvz.weight_scale": s_qkvz,
        "ba.weight": w_ba,
        "ba.weight_scale": s_ba,
        "out.weight": w_out,
        "out.weight_scale": s_out,
    }
    loader = DirectWeightLoader.__new__(DirectWeightLoader)
    loader.device = device
    loader.quantization = {}
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src: dst.copy_(src)
    loader.linear_format = lambda prefix: "mxfp8"

    p_comb = loader.load_linear_group(("qkvz", "ba"), row_alignment=32, temporary=True)
    p_qkvz = loader.load_linear_group(("qkvz",), temporary=True)
    p_ba = loader.load_linear_group(("ba",), temporary=True)
    p_out = loader.load_linear_group(("out",), temporary=True)
    assert p_comb.out_features == expected_padded

    def build_and_run(projections, pack_ba: bool, x_in: torch.Tensor):
        scratch = GDNScratch.allocate(
            tokens, device, world_size=world_size, hidden_size=hidden,
            key_heads=geometry.linear_num_key_heads, value_heads=geometry.linear_num_value_heads,
            pack_ba=pack_ba,
        )
        state = GDNState.allocate(
            slots, device, world_size=world_size,
            key_heads=geometry.linear_num_key_heads, value_heads=geometry.linear_num_value_heads,
            speculative_tokens=0,
        )
        meta = DeltaMetadata.allocate(seqs, device, verification_columns=1)
        source_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        session = PreparationSession()
        op = PreparedGDN(
            module, projections, source_buf, scratch, state, meta,
            mode="decode", session=session, name=f"test_gdn_{pack_ba}",
        )
        # Exercise bound path first
        meta.query_start_loc[: seqs + 1].copy_(torch.arange(seqs + 1, dtype=torch.int32, device=device))
        meta.state_indices[:seqs, 0].copy_(torch.arange(seqs, dtype=torch.int64, device=device))
        meta.convolution_slots[:seqs].copy_(torch.arange(seqs, dtype=torch.int64, device=device))
        meta.fresh[:seqs].fill_(True)
        meta.num_seqs.fill_(seqs)
        meta.num_tokens.fill_(tokens)
        source_buf.copy_(x_in)
        op(source_buf)
        bound_out = scratch.output.clone()
        bound_conv = state.convolution.clone()
        bound_rec = state.recurrent.clone()

        # Reset state & exercise functional path
        state.convolution.zero_()
        state.recurrent.zero_()
        meta.num_seqs.zero_()
        meta.num_tokens.zero_()
        op_func = PreparedGDN(
            module, projections, source_buf, scratch, state, meta,
            mode="decode", session=PreparationSession(), name=f"test_gdn_func_{pack_ba}",
        )
        with PreparationSession() as func_session:
            op_func.functional(session=func_session)
        meta.num_seqs.fill_(seqs)
        meta.num_tokens.fill_(tokens)
        func_out = op_func(x_in)
        return bound_out, func_out, bound_conv, bound_rec

    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    comb_bound, comb_func, comb_conv, comb_rec = build_and_run(
        {"in_proj_qkvzba": p_comb, "out_proj": p_out}, pack_ba=True, x_in=x
    )
    sep_bound, sep_func, sep_conv, sep_rec = build_and_run(
        {"in_proj_qkvz": p_qkvz, "in_proj_ba": p_ba, "out_proj": p_out}, pack_ba=False, x_in=x
    )

    assert comb_bound.shape == (tokens, hidden)
    assert comb_func.shape == (tokens, hidden)
    torch.testing.assert_close(comb_bound, sep_bound, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(comb_func, sep_func, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(comb_bound, comb_func, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(comb_conv, sep_conv, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(comb_rec, sep_rec, atol=5e-2, rtol=5e-2)


@CUDA
@pytest.mark.parametrize(
    ("hidden", "qkvz_rows", "ba_rows", "padded_rows"),
    [
        (2560, 8192, 48, 8256),  # Qwen3.8 TP2
        (2560, 4096, 24, 4128),  # Qwen3.8 TP4
        (2048, 3072, 16, 3104),  # Qwen4-35B TP4
    ],
)
def test_slice_mxfp8_weight_rows_zero_copy_and_bit_exact_cuda(hidden, qkvz_rows, ba_rows, padded_rows):
    from b12x.gemm import blockscaled
    from b12x.quantization import mxfp8

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(6100 + padded_rows)
    w_qkvz = (torch.randn((qkvz_rows, hidden), dtype=torch.float32, device=device, generator=gen) * 0.4).to(
        torch.float8_e4m3fn
    )
    s_qkvz = torch.randint(125, 130, (qkvz_rows, hidden // 32), dtype=torch.uint8, device=device, generator=gen)
    w_ba = (torch.randn((ba_rows, hidden), dtype=torch.float32, device=device, generator=gen) * 0.4).to(
        torch.float8_e4m3fn
    )
    s_ba = torch.randint(125, 130, (ba_rows, hidden // 32), dtype=torch.uint8, device=device, generator=gen)

    w_comb = torch.zeros((padded_rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    s_comb = torch.full((padded_rows, hidden // 32), 127, dtype=torch.uint8, device=device)
    real_rows = qkvz_rows + ba_rows
    w_comb[:qkvz_rows].copy_(w_qkvz)
    w_comb[qkvz_rows:real_rows].copy_(w_ba)
    s_comb[:qkvz_rows].copy_(s_qkvz)
    s_comb[qkvz_rows:real_rows].copy_(s_ba)

    p_comb = blockscaled.pack_weight(w_comb, s_comb, recipe="mxfp8")
    p_qkvz = blockscaled.pack_weight(w_qkvz, s_qkvz, recipe="mxfp8")
    p_ba = blockscaled.pack_weight(w_ba, s_ba, recipe="mxfp8")

    qkvz_view = _slice_mxfp8_weight_rows(p_comb, 0, qkvz_rows)
    ba_view = _slice_mxfp8_weight_rows(p_comb, qkvz_rows, real_rows)
    assert qkvz_view is not None and ba_view is not None
    assert qkvz_view.out_features == qkvz_rows
    assert ba_view.out_features == ba_rows
    assert qkvz_view.weight.values.data_ptr() == p_comb.weight.values.data_ptr()
    assert ba_view.weight.values.data_ptr() == p_comb.weight.values.data_ptr() + qkvz_rows * hidden
    comb_phys = mxfp8.dense_scale_storage(p_comb.weight.scale_mma)
    qkvz_phys = mxfp8.dense_scale_storage(qkvz_view.weight.scale_mma)
    ba_phys = mxfp8.dense_scale_storage(ba_view.weight.scale_mma)
    assert qkvz_phys.data_ptr() == comb_phys.data_ptr()
    assert ba_phys.data_ptr() == comb_phys.data_ptr() + (qkvz_rows // 128) * comb_phys.stride(1)
    assert _slice_mxfp8_weight_rows(p_comb, 64, qkvz_rows) is None
    assert _slice_mxfp8_weight_rows(p_comb, qkvz_rows, padded_rows + 1) is None

    x = torch.randn((4096, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    assert torch.equal(blockscaled.mm(x, qkvz_view), blockscaled.mm(x, p_qkvz))
    assert torch.equal(blockscaled.mm(x, ba_view), blockscaled.mm(x, p_ba))


@CUDA
@pytest.mark.parametrize("world_size", [2, 4])
def test_prepared_gdn_prefill_splits_qkvzba_zero_copy_and_matches_separate_cuda(world_size):
    """PreparedGDN splits packed MXFP8 in_proj_qkvzba at prefill M>=4096 with bit-exact parity."""
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components.gated_delta import GDNState
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    geometry = QWEN38_GEOMETRY
    device = torch.device("cuda")
    local_k = geometry.linear_num_key_heads // world_size
    local_v = geometry.linear_num_value_heads // world_size
    conv_dim = (2 * local_k + local_v) * 128
    v_dim = local_v * 128
    qkvz_dim = conv_dim + v_dim
    ba_dim = 2 * local_v
    hidden = geometry.hidden_size
    tokens, seqs, slots = _PREFILL_SPLIT_QKVZBA_MIN_TOKENS, 4, 8

    gen = torch.Generator(device=device).manual_seed(7200 + world_size)
    conv_weight = torch.randn((conv_dim, 1, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.1
    module = SimpleNamespace(
        num_k_heads=local_k,
        num_v_heads=local_v,
        head_k_dim=128,
        head_v_dim=128,
        conv_dim=conv_dim,
        conv_kernel_size=4,
        hidden_size=hidden,
        activation="silu",
        conv1d=SimpleNamespace(weight=conv_weight, bias=None),
        norm=SimpleNamespace(
            weight=torch.ones((128,), dtype=torch.bfloat16, device=device),
            eps=1e-6,
            variance_epsilon=1e-6,
            activation="silu",
        ),
        A_log=torch.zeros((local_v,), dtype=torch.float32, device=device),
        dt_bias=torch.zeros((local_v,), dtype=torch.bfloat16, device=device),
    )

    def rand_mxfp8(rows, cols):
        w = (torch.randn((rows, cols), dtype=torch.float32, device=device, generator=gen) * 0.25).to(
            torch.float8_e4m3fn
        )
        s = torch.randint(125, 129, (rows, cols // 32), dtype=torch.uint8, device=device, generator=gen)
        return w, s

    w_qkvz, s_qkvz = rand_mxfp8(qkvz_dim, hidden)
    w_ba, s_ba = rand_mxfp8(ba_dim, hidden)
    w_out, s_out = rand_mxfp8(hidden, v_dim)
    sources = {
        "qkvz.weight": w_qkvz,
        "qkvz.weight_scale": s_qkvz,
        "ba.weight": w_ba,
        "ba.weight_scale": s_ba,
        "out.weight": w_out,
        "out.weight_scale": s_out,
    }
    loader = DirectWeightLoader.__new__(DirectWeightLoader)
    loader.device = device
    loader.quantization = {}
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src: dst.copy_(src)
    loader.linear_format = lambda prefix: "mxfp8"

    p_comb = loader.load_linear_group(("qkvz", "ba"), row_alignment=32, temporary=True)
    p_qkvz = loader.load_linear_group(("qkvz",), temporary=True)
    p_ba = loader.load_linear_group(("ba",), temporary=True)
    p_out = loader.load_linear_group(("out",), temporary=True)

    # Small prefill chunk (< 4096) and decode must keep the single fused projection.
    for small_mode, small_tokens in (("prefill", 256), ("decode", 4)):
        small_scratch = GDNScratch.allocate(
            small_tokens, device, world_size=world_size, hidden_size=hidden,
            key_heads=geometry.linear_num_key_heads, value_heads=geometry.linear_num_value_heads,
            pack_ba=True,
        )
        small_state = GDNState.allocate(
            slots, device, world_size=world_size,
            key_heads=geometry.linear_num_key_heads, value_heads=geometry.linear_num_value_heads,
            speculative_tokens=0,
        )
        small_meta = DeltaMetadata.allocate(seqs, device, verification_columns=1)
        small_src = torch.zeros((small_tokens, hidden), dtype=torch.bfloat16, device=device)
        small_arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"test-gdn-small-{small_mode}-{world_size}",
            workload_schema="small",
            numerical_policy="default",
            autotune_effort="off",
            compile_workers=1,
        ) as small_session:
            small_session.register_scratch(small_arena)
            small_op = PreparedGDN(
                module, {"in_proj_qkvzba": p_comb, "out_proj": p_out}, small_src, small_scratch,
                small_state, small_meta, mode=small_mode, session=small_session,
                workspace=small_arena, projection_workspace=small_arena,
                name=f"small_{small_mode}",
            )
            assert small_op.split_qkvzba_prefill is False
            assert small_op.fused_qkvzba is True
            assert set(small_op.projections) == {"in_proj_qkvzba", "out_proj"}

    x_in = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    x_enc_bases = tuple(
        torch.zeros(shape, dtype=dtype, device=device)
        for shape, dtype in zip(
            mxfp8.dense_rows_storage_shapes(tokens, hidden),
            (torch.float8_e4m3fn, torch.uint8, torch.uint8),
            strict=True,
        )
    )
    x_enc_bases[1].fill_(127)
    x_enc_bases[2].fill_(127)
    x_enc = mxfp8.dense_rows_from_bases(*x_enc_bases)
    mxfp8.quantize_mxfp8_rows_cute(x_in, x_enc.values, x_enc.scale_rows, x_enc.scale_mma)

    def run_prefill(projections, pack_ba: bool):
        scratch = GDNScratch.allocate(
            tokens, device, world_size=world_size, hidden_size=hidden,
            key_heads=geometry.linear_num_key_heads, value_heads=geometry.linear_num_value_heads,
            pack_ba=pack_ba,
        )
        orig_qkvz_ptr = scratch.projected_qkvz.data_ptr()
        state = GDNState.allocate(
            slots, device, world_size=world_size,
            key_heads=geometry.linear_num_key_heads, value_heads=geometry.linear_num_value_heads,
            speculative_tokens=0,
        )
        meta = DeltaMetadata.allocate(seqs, device, verification_columns=1)
        source_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        arena = ScratchArena(device)

        # Bound path + CUDAGraph capture & replay (session kept alive through execution & replay)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"test-gdn-prefill-bound-{pack_ba}-{world_size}",
            workload_schema="prefill-bound",
            numerical_policy="default",
            autotune_effort="off",
            compile_workers=1,
        ) as prep_session:
            prep_session.register_scratch(arena)
            op = PreparedGDN(
                module, projections, source_buf, scratch, state, meta,
                mode="prefill", session=prep_session, name=f"prefill_{pack_ba}",
                workspace=arena, projection_workspace=arena,
                input_encoded=x_enc,
            )
            # Second layer sharing the same base scratch must reuse cached mxfp8_output (0 extra VRAM).
            op_layer1 = PreparedGDN(
                module, projections, source_buf, scratch, state, meta,
                mode="prefill", session=prep_session, name=f"prefill_{pack_ba}_l1",
                workspace=arena, projection_workspace=arena,
                input_encoded=x_enc,
            )
            assert op.output_encoding is not None and op_layer1.output_encoding is not None
            assert op.output_encoding.values.data_ptr() == op_layer1.output_encoding.values.data_ptr()
            prep_session.tune()
            if pack_ba:
                assert op.split_qkvzba_prefill is True
                assert op.fused_qkvzba is False
                assert op.fused_qkvz is True
                assert op.accepts_input_encoded is True
                assert op.all_inputs_encoded is True
                assert op._input_encoded_keys == frozenset({"in_proj_qkvz", "in_proj_ba"})
                assert op.scratch.projected_qkvz.data_ptr() == orig_qkvz_ptr
                assert op.projections["in_proj_qkvz"].weight.weight.values.data_ptr() == p_comb.weight.values.data_ptr()
                assert (
                    op.projections["in_proj_ba"].weight.weight.values.data_ptr()
                    == p_comb.weight.values.data_ptr() + qkvz_dim * hidden
                )

            meta.query_start_loc.copy_(torch.tensor([0, 1024, 2048, 3072, tokens], dtype=torch.int32, device=device))
            meta.convolution_slots[:seqs].copy_(torch.arange(seqs, dtype=torch.int64, device=device))
            meta.initial_state_indices[:seqs].copy_(torch.zeros((seqs,), dtype=torch.int64, device=device))
            meta.final_state_indices[:seqs].copy_(torch.arange(1, seqs + 1, dtype=torch.int64, device=device))
            meta.fresh[:seqs].fill_(True)
            meta.num_seqs.fill_(seqs)
            meta.num_tokens.fill_(tokens)
            source_buf.copy_(x_in)

            # Warmup and capture CUDAGraph
            op(source_buf)
            torch.cuda.synchronize()
            state.convolution.zero_()
            state.recurrent.zero_()
            graph = torch.cuda.CUDAGraph()
            with prep_session.capture(), torch.cuda.graph(graph):
                op(source_buf)
            state.convolution.zero_()
            state.recurrent.zero_()
            graph.replay()
            torch.cuda.synchronize()
            graph_out = scratch.output.clone()
            graph_rec = state.recurrent.clone()

        # Functional path with shared pre-encoded MXFP8 input bases
        state.convolution.zero_()
        state.recurrent.zero_()
        meta.num_seqs.zero_()
        meta.num_tokens.zero_()
        func_arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"test-gdn-prefill-func-{pack_ba}-{world_size}",
            workload_schema="prefill-func",
            numerical_policy="default",
            autotune_effort="off",
            compile_workers=1,
        ) as func_session:
            func_session.register_scratch(func_arena)
            op_func = PreparedGDN(
                module, projections, source_buf, scratch, state, meta,
                mode="prefill", session=func_session, name=f"prefill_func_{pack_ba}",
                workspace=func_arena, projection_workspace=func_arena,
                input_encoded=x_enc,
            )
            op_func.functional(session=func_session)
            func_session.tune()
            meta.num_seqs.fill_(seqs)
            meta.num_tokens.fill_(tokens)
            func_out = op_func(x_in, input_encoded_bases=x_enc_bases)
            func_rec = state.recurrent.clone()
        return graph_out, func_out, graph_rec, func_rec

    comb_graph, comb_func, comb_grec, comb_frec = run_prefill(
        {"in_proj_qkvzba": p_comb, "out_proj": p_out}, pack_ba=True
    )
    sep_graph, sep_func, sep_grec, sep_frec = run_prefill(
        {"in_proj_qkvz": p_qkvz, "in_proj_ba": p_ba, "out_proj": p_out}, pack_ba=False
    )

    assert torch.equal(comb_graph, sep_graph)
    assert torch.equal(comb_func, sep_func)
    assert torch.equal(comb_grec, sep_grec)
    assert torch.equal(comb_frec, sep_frec)
