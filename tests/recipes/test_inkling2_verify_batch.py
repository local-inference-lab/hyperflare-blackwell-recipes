# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU wiring, offset-layout, dispatch, and commit-parity tests for Inkling 2 batched verify."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton

from hyperflare_recipes.components.causal_convolution import (
    _batched_commit_inplace,
    _forward as _conv_forward,
)
from hyperflare_recipes.recipes.inkling2 import attention as attn_mod
from hyperflare_recipes.recipes.inkling2 import decoder as decoder_mod
from hyperflare_recipes.recipes.inkling2.arithmetic import l2_clip
from hyperflare_recipes.recipes.inkling2.attention import (
    RELATIVE_RANK,
    Columns,
    LayerCache,
    PreparedAttention,
    VerifyBatchSlabs,
    VerifyLayerBatch,
    _batched_retain_kv_fp8_kernel,
    _clip_k_norm_v_save_fp8,
    _retain_kv_kernel,
    _stage_kv_kernel,
)
from hyperflare_recipes.recipes.inkling2.decoder import (
    PreparedDecoder,
    PreparedLayer,
    VerifyBatchPlan,
)
from hyperflare_recipes.recipes.inkling2.mini_decoder import (
    PreparedLoopDecoder,
    PreparedLoopLayer,
)
from hyperflare_recipes.recipes.inkling2.pool import (
    KV_DTYPE,
    ContinuationPool,
    RankGeometry,
)


class _FakeCudaDevice:
    """Minimal device stub with type==cuda for exercising CUDA-gated planning on CPU."""

    type = "cuda"


def _patch_fake_cuda_init(monkeypatch, fake_device):
    """Redirect persistent_copy, record_numeric_tensor, and fake-CUDA torch.tensor to CPU."""
    orig_tensor = torch.tensor
    recorded = []

    def fake_tensor(*args, **kwargs):
        if kwargs.get("device") is fake_device:
            kwargs = dict(kwargs, device="cpu")
        return orig_tensor(*args, **kwargs)

    monkeypatch.setattr(decoder_mod.torch, "tensor", fake_tensor)
    monkeypatch.setattr(decoder_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(decoder_mod, "record_numeric_tensor", lambda t: recorded.append(t))
    return recorded


def _make_text_config(
    *,
    layers=4,
    local_ids=frozenset({0, 1, 3}),
    heads=4,
    kv_heads=2,
    head_dim=16,
    hidden=64,
    window=128,
    convolution_width=4,
    residual_block=2,
    valid_vocabulary=32,
    loop=None,
    visits=None,
):
    global_layers = tuple(i for i in range(layers) if i not in local_ids)
    return SimpleNamespace(
        layers=layers,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        hidden=hidden,
        window=window,
        convolution_width=convolution_width,
        local=lambda layer: layer in local_ids,
        global_layers=global_layers,
        log_scaling_floor=16.0,
        log_scaling_alpha=0.1,
        qk_clip=10.0,
        relative_clip=10.0,
        eps=1e-6,
        residual_block=residual_block,
        valid_vocabulary=valid_vocabulary,
        loop=loop,
        visits=visits,
    )


def _stub_layer(cache_layer, *, kv_heads=2, dim=16, local=True):
    return SimpleNamespace(
        cache_layer=cache_layer,
        attention=SimpleNamespace(kv_heads=kv_heads, dim=dim, local=local),
    )


def _ref_conv_forward(source, weight, history, metadata, dynamic=None):
    """Pure-PyTorch reference matching PreparedCausalConvolution.__call__."""
    x = source.float()
    w = weight.float()
    h = history
    tokens, channels = x.shape
    width = h.shape[1] + 1
    out = torch.zeros_like(source)
    previous = h[metadata.state_rows.clamp_min(0).long()].clone()
    begins = metadata.query_start_loc.tolist()
    starts = metadata.starts.tolist()
    lengths = metadata.lengths.tolist()
    slots = metadata.state_rows.tolist()
    for req, (start, length, slot) in enumerate(zip(starts, lengths, slots, strict=True)):
        if length <= 0:
            continue
        first = begins[req]
        prior = h[slot].float().clone() if slot >= 0 else torch.zeros((width - 1, channels), dtype=torch.float32)
        for lag in range(width - 1):
            if start - (width - 1 - lag) < 0:
                prior[lag].zero_()
        ctx = torch.cat((prior, x[first:first + length]), dim=0)
        total = torch.zeros((length, channels), dtype=torch.float32)
        for tap in range(width):
            if dynamic is None:
                term = ctx[tap:tap + length] * w.reshape(channels, width)[:, tap]
            else:
                d = dynamic[first:first + length, :, tap].float().repeat_interleave(channels // dynamic.shape[1], dim=1)
                term = ctx[width - 1 - tap:width - 1 - tap + length] * (w[tap] + d)
            total = total + term
        scale = (width * (1 if dynamic is None else 2) + 1) ** -0.5
        out[first:first + length] = ((total + x[first:first + length]) * scale).to(torch.bfloat16)
    return out, previous


def _ref_conv_commit(previous, source, history, metadata, counts):
    """Pure-PyTorch reference matching PreparedCausalConvolution.commit."""
    length = history.shape[1]
    begins = metadata.query_start_loc.tolist()
    starts = metadata.starts.tolist()
    slots = metadata.state_rows.tolist()
    for req, (start, accepted, slot) in enumerate(zip(starts, counts.tolist(), slots, strict=True)):
        if accepted <= 0 or slot < 0:
            continue
        first = begins[req]
        for lag in range(length):
            relative = accepted - length + lag
            if start + relative < 0:
                history[slot, lag].zero_()
            elif relative >= 0:
                tok = first + relative
                history[slot, lag].copy_(source[tok] if 0 <= tok < source.shape[0] else 0)
            else:
                history[slot, lag].copy_(previous[req, length + relative])


def _ref_batched_commit_inplace(raw_slab, backing_bf16, offsets, metadata, counts, *, row_stride_elems):
    """Pure-PyTorch reference matching batched_commit_inplace for width-4 histories."""
    assert backing_bf16.ndim == 2 and backing_bf16.stride(0) == row_stride_elems
    n_convs, tokens, channels = raw_slab.shape
    assert offsets.shape == (n_convs,) and offsets.dtype == torch.int64
    begins = metadata.query_start_loc.tolist()
    starts = metadata.starts.tolist()
    slots = metadata.state_rows.tolist()
    for c in range(n_convs):
        off = int(offsets[c].item())
        for req, (start, accepted, slot) in enumerate(zip(starts, counts.tolist(), slots, strict=True)):
            if accepted <= 0 or slot < 0:
                continue
            first = begins[req]
            hist = backing_bf16[slot, off:off + 3 * channels].view(3, channels)
            h1 = hist[1].clone()
            h2 = hist[2].clone()
            for lag in range(3):
                relative = accepted - 3 + lag
                if start + relative < 0:
                    hist[lag].zero_()
                elif relative >= 0:
                    tok = first + relative
                    hist[lag].copy_(raw_slab[c, tok] if 0 <= tok < tokens else 0)
                else:
                    old_idx = 3 + relative
                    hist[lag].copy_(h1 if old_idx == 1 else h2)


def _ref_clip_k_norm_v_save_fp8(k_in, v_in, k_slab, v_slab, local_idx, clip_thresh, eps):
    """Pure-PyTorch reference matching _clip_k_norm_v_save_fp8_call."""
    tokens, kv_heads, dim = k_in.shape
    k_out = l2_clip(k_in, clip_thresh)
    v_f = v_in.float()
    v_out = (v_f * torch.rsqrt(v_f.square().mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)
    k_slab[local_idx].copy_(k_out.float().clamp(-448.0, 448.0).to(KV_DTYPE).reshape(tokens, kv_heads * dim))
    v_slab[local_idx].copy_(v_out.float().clamp(-448.0, 448.0).to(KV_DTYPE).reshape(tokens, kv_heads * dim))
    return k_out, v_out


def _ref_retain_kv_single(key_rings_u8, val_rings_u8, key, value, counts, metadata, *, ring_len):
    """Pure-PyTorch reference matching _retain_kv_kernel."""
    tokens, kv_heads, dim = key.shape
    row_elems = kv_heads * dim
    k_fp8 = key.float().clamp(-448.0, 448.0).to(KV_DTYPE).reshape(tokens, row_elems)
    v_fp8 = value.float().clamp(-448.0, 448.0).to(KV_DTYPE).reshape(tokens, row_elems)
    k_ring = key_rings_u8.view(KV_DTYPE)
    v_ring = val_rings_u8.view(KV_DTYPE)
    for b, (start, accepted, srow, qstart) in enumerate(
        zip(metadata.starts.tolist(), counts.tolist(), metadata.state_rows.tolist(),
            metadata.query_start_loc[:-1].tolist(), strict=True)
    ):
        if accepted <= 0 or srow < 0:
            continue
        offset = max(accepted - ring_len, 0)
        for k_idx in range(offset, accepted):
            pos = start + k_idx
            if pos < 0:
                continue
            slot = pos % ring_len
            tok = min(max(qstart + k_idx, 0), tokens - 1)
            k_ring[srow, slot * row_elems:(slot + 1) * row_elems].copy_(k_fp8[tok])
            v_ring[srow, slot * row_elems:(slot + 1) * row_elems].copy_(v_fp8[tok])


def _ref_batched_retain_kv_fp8(
    key_slab_fp8, val_slab_fp8, backing_fp8, key_offsets, val_offsets,
    counts, metadata, *, ring_len, ring_row_stride, retain_w,
):
    """Pure-PyTorch reference matching batched_retain_kv_fp8."""
    assert backing_fp8.ndim == 2 and backing_fp8.stride(0) == ring_row_stride
    n_local, max_tokens, row_elems = key_slab_fp8.shape
    assert key_offsets.shape == (n_local,) and val_offsets.shape == (n_local,)
    for layer in range(n_local):
        k_off = int(key_offsets[layer].item())
        v_off = int(val_offsets[layer].item())
        for b, (start, accepted, srow, qstart) in enumerate(
            zip(metadata.starts.tolist(), counts.tolist(), metadata.state_rows.tolist(),
                metadata.query_start_loc[:-1].tolist(), strict=True)
        ):
            if accepted <= 0 or srow < 0:
                continue
            offset = max(accepted - ring_len, 0)
            for j in range(retain_w):
                k_idx = offset + j
                if k_idx >= accepted:
                    break
                pos = start + k_idx
                if pos < 0:
                    continue
                slot = pos % ring_len
                tok = min(max(qstart + k_idx, 0), max_tokens - 1)
                base = slot * row_elems
                backing_fp8[srow, k_off + base:k_off + base + row_elems].copy_(key_slab_fp8[layer, tok])
                backing_fp8[srow, v_off + base:v_off + base + row_elems].copy_(val_slab_fp8[layer, tok])


class _RefCausalConv:
    """CPU reference double for PreparedCausalConvolution recording call dispatch."""

    def __init__(self, weight, history, *, dynamic_heads=0):
        self.weight = weight
        self.history = history
        self.dynamic_heads = dynamic_heads
        self.channels = history.shape[2]
        self.width = history.shape[1] + 1
        self.save_raw_calls = []
        self.commit_calls = 0

    @staticmethod
    def _apply_addends(out, addend0=None, addend1=None):
        if addend0 is None and addend1 is None:
            return out
        total = out.float()
        if addend0 is not None:
            total = total + addend0.float()
        if addend1 is not None:
            total = total + addend1.float()
        return total.to(torch.bfloat16)

    def __call__(self, source, metadata, *, dynamic=None, addend0=None, addend1=None):
        out, prev = _ref_conv_forward(source, self.weight, self.history, metadata, dynamic=dynamic)
        return self._apply_addends(out, addend0, addend1), prev

    def forward_save_raw(self, source, metadata, raw_out, raw_slot, *, dynamic=None, addend0=None, addend1=None):
        self.save_raw_calls.append((raw_out, raw_slot, dynamic is not None))
        raw_out[raw_slot].copy_(source)
        out, _ = _ref_conv_forward(source, self.weight, self.history, metadata, dynamic=dynamic)
        return self._apply_addends(out, addend0, addend1)

    def commit(self, previous, source, metadata, *, counts=None):
        self.commit_calls += 1
        counts = metadata.lengths if counts is None else counts
        _ref_conv_commit(previous, source, self.history, metadata, counts)


def test_init_batched_verify_commit_offsets_and_cache_reuse(monkeypatch):
    """_init_batched_verify_commit extracts exact pool.layout offsets, reuses examples cache, and handles global-only/loop."""
    fake_cuda = _FakeCudaDevice()
    recorded = _patch_fake_cuda_init(monkeypatch, fake_cuda)

    # 1. Mixed local + global config on a real ContinuationPool.
    text = _make_text_config(layers=4, local_ids=frozenset({0, 1, 3}))
    geometry = RankGeometry.of(text, 1)
    pool = ContinuationPool.allocate(text, geometry, slots=4, pages=4, device="cpu")
    dec = object.__new__(PreparedDecoder)
    dec.mode = "verify"
    dec.pool = pool
    dec.layers = [_stub_layer(i, local=text.local(i)) for i in range(text.layers)]

    examples = {}
    meta8 = SimpleNamespace(max_query_tokens=8)
    plan8 = dec._init_batched_verify_commit(pool, text, meta8, tokens=8, device=fake_cuda, examples=examples)
    assert isinstance(plan8, VerifyBatchPlan)
    assert plan8.tokens == 8
    assert plan8.kv_channels == text.kv_heads * text.head_dim
    assert plan8.hidden == text.hidden
    assert plan8.n_convs == 8
    assert plan8.n_local == 3
    assert plan8.ring == geometry.ring
    assert plan8.row_bytes == pool.layout.row_bytes
    assert plan8.row_stride_bf16 == pool.layout.row_bytes // 2
    assert plan8.retain_w == 8
    assert plan8.local_indices == (0, 1, -1, 2)

    expected_kv = []
    expected_hid = []
    expected_lk = []
    expected_lv = []
    for cl in range(text.layers):
        expected_kv.append(pool.layout.region(f"layer{cl}.key_convolution").offset // 2)
        expected_kv.append(pool.layout.region(f"layer{cl}.value_convolution").offset // 2)
        expected_hid.append(pool.layout.region(f"layer{cl}.attention_convolution").offset // 2)
        expected_hid.append(pool.layout.region(f"layer{cl}.mlp_convolution").offset // 2)
        if text.local(cl):
            expected_lk.append(pool.layout.region(f"layer{cl}.key").offset)
            expected_lv.append(pool.layout.region(f"layer{cl}.value").offset)
    assert plan8.kv_conv_offsets.tolist() == expected_kv
    assert plan8.hidden_conv_offsets.tolist() == expected_hid
    assert plan8.local_k_offsets.tolist() == expected_lk
    assert plan8.local_v_offsets.tolist() == expected_lv
    assert len(recorded) == 4
    assert all(any(t is r for r in recorded) for t in (plan8.kv_conv_offsets, plan8.hidden_conv_offsets,
                                                       plan8.local_k_offsets, plan8.local_v_offsets))

    # 2. Second speculative variant reuses the cached offset tensors without re-recording.
    meta16 = SimpleNamespace(max_query_tokens=16)
    plan16 = dec._init_batched_verify_commit(pool, text, meta16, tokens=16, device=fake_cuda, examples=examples)
    assert plan16.tokens == 16
    assert plan16.retain_w == 16
    assert plan16.kv_conv_offsets is plan8.kv_conv_offsets
    assert plan16.hidden_conv_offsets is plan8.hidden_conv_offsets
    assert plan16.local_k_offsets is plan8.local_k_offsets
    assert plan16.local_v_offsets is plan8.local_v_offsets
    assert len(recorded) == 4

    # 3. Global-only config (n_local == 0) produces None local offsets and None FP8 slabs.
    text_global = _make_text_config(layers=2, local_ids=frozenset())
    pool_global = ContinuationPool.allocate(text_global, RankGeometry.of(text_global, 1), slots=3, pages=2, device="cpu")
    dec_global = object.__new__(PreparedDecoder)
    dec_global.mode = "verify"
    dec_global.pool = pool_global
    dec_global.layers = [_stub_layer(i, local=False) for i in range(2)]
    dec_global._verify_batch = dec_global._init_batched_verify_commit(
        pool_global, text_global, meta8, tokens=8, device=fake_cuda, examples={}
    )
    assert dec_global._verify_batch.n_local == 0
    assert dec_global._verify_batch.local_indices == (-1, -1)
    assert dec_global._verify_batch.local_k_offsets is None
    assert dec_global._verify_batch.local_v_offsets is None
    slabs_global = dec_global._alloc_verify_slabs(torch.device("cpu"))
    assert isinstance(slabs_global, VerifyBatchSlabs)
    assert slabs_global.local_k_fp8 is None and slabs_global.local_v_fp8 is None

    # 4. Non-identity cache_layer mapping (loop visits reusing physical weights with distinct cache slots).
    dec_loop = object.__new__(PreparedDecoder)
    dec_loop.mode = "verify"
    dec_loop.pool = pool
    dec_loop.layers = [_stub_layer(cl, local=text.local(cl)) for cl in (3, 1, 2)]
    plan_loop = dec_loop._init_batched_verify_commit(pool, text, meta8, tokens=8, device=fake_cuda, examples={})
    assert plan_loop.local_indices == (0, 1, -1)
    assert plan_loop.local_k_offsets.tolist() == [
        pool.layout.region("layer3.key").offset,
        pool.layout.region("layer1.key").offset,
    ]


def test_init_batched_verify_commit_fallback_guards(monkeypatch):
    """Every unsupported mode, device, geometry, alignment, or layout condition cleanly returns None."""
    fake_cuda = _FakeCudaDevice()
    _patch_fake_cuda_init(monkeypatch, fake_cuda)

    text = _make_text_config(layers=2, local_ids=frozenset({0}))
    pool = ContinuationPool.allocate(text, RankGeometry.of(text, 1), slots=3, pages=2, device="cpu")
    meta = SimpleNamespace(max_query_tokens=8)

    def run(*, mode="verify", device=fake_cuda, layers=None, cur_text=text, cur_pool=pool):
        dec = object.__new__(PreparedDecoder)
        dec.mode = mode
        dec.pool = cur_pool
        dec.layers = [_stub_layer(i, local=cur_text.local(i)) for i in range(cur_text.layers)] if layers is None else layers
        dec._verify_batch = dec._init_batched_verify_commit(cur_pool, cur_text, meta, tokens=8, device=device)
        return dec

    assert run(mode="prefill")._verify_batch is None
    assert run(mode="decode")._verify_batch is None
    assert run(device=torch.device("cpu"))._verify_batch is None
    assert run(layers=[])._verify_batch is None

    text_w3 = _make_text_config(layers=2, local_ids=frozenset({0}), convolution_width=3)
    pool_w3 = ContinuationPool.allocate(text_w3, RankGeometry.of(text_w3, 1), slots=3, pages=2, device="cpu")
    assert run(cur_text=text_w3, cur_pool=pool_w3)._verify_batch is None

    non_contig_pool = SimpleNamespace(
        reserved_backing=pool.reserved_backing[:, ::2],
        layout=pool.layout,
        geometry=pool.geometry,
    )
    assert run(cur_pool=non_contig_pool)._verify_batch is None

    bad_width_pool = SimpleNamespace(
        reserved_backing=torch.empty((3, pool.layout.row_bytes + 16), dtype=torch.uint8),
        layout=pool.layout,
        geometry=pool.geometry,
    )
    assert run(cur_pool=bad_width_pool)._verify_batch is None

    # Mismatched kv_heads * dim across layers.
    assert run(layers=[_stub_layer(0, kv_heads=2, dim=16), _stub_layer(1, kv_heads=4, dim=16, local=False)])._verify_batch is None

    # Odd byte offset for a convolution region.
    odd_layout = SimpleNamespace(
        row_bytes=pool.layout.row_bytes,
        region=lambda name: SimpleNamespace(offset=1 if name == "layer0.key_convolution" else 0),
    )
    odd_pool = SimpleNamespace(reserved_backing=pool.reserved_backing, layout=odd_layout, geometry=pool.geometry)
    dec_none = run(cur_pool=odd_pool)
    assert dec_none._verify_batch is None
    assert dec_none._alloc_verify_slabs(torch.device("cpu")) is None


def test_alloc_verify_slabs_and_for_layer(monkeypatch):
    """_alloc_verify_slabs allocates contiguous slabs and for_layer computes conv_slot = 2 * index."""
    fake_cuda = _FakeCudaDevice()
    _patch_fake_cuda_init(monkeypatch, fake_cuda)

    text = _make_text_config(layers=3, local_ids=frozenset({0, 2}))
    pool = ContinuationPool.allocate(text, RankGeometry.of(text, 1), slots=3, pages=2, device="cpu")
    dec = object.__new__(PreparedDecoder)
    dec.mode = "verify"
    dec.pool = pool
    dec.layers = [_stub_layer(i, local=text.local(i)) for i in range(3)]
    dec._verify_batch = dec._init_batched_verify_commit(pool, text, SimpleNamespace(max_query_tokens=8), tokens=10, device=fake_cuda)

    slabs = dec._alloc_verify_slabs(torch.device("cpu"))
    assert isinstance(slabs, VerifyBatchSlabs)
    assert slabs.kv_raw.shape == (6, 10, 32) and slabs.kv_raw.dtype == torch.bfloat16 and slabs.kv_raw.is_contiguous()
    assert slabs.hidden_raw.shape == (6, 10, 64) and slabs.hidden_raw.dtype == torch.bfloat16 and slabs.hidden_raw.is_contiguous()
    assert slabs.local_k_fp8.shape == (2, 10, 32) and slabs.local_k_fp8.dtype == KV_DTYPE and slabs.local_k_fp8.is_contiguous()
    assert slabs.local_v_fp8.shape == (2, 10, 32) and slabs.local_v_fp8.dtype == KV_DTYPE and slabs.local_v_fp8.is_contiguous()

    lb0 = slabs.for_layer(0, dec._verify_batch.local_indices[0])
    lb1 = slabs.for_layer(1, dec._verify_batch.local_indices[1])
    lb2 = slabs.for_layer(2, dec._verify_batch.local_indices[2])
    assert lb0 == VerifyLayerBatch(slabs.kv_raw, 0, slabs.local_k_fp8, slabs.local_v_fp8, 0, slabs.hidden_raw)
    assert lb1 == VerifyLayerBatch(slabs.kv_raw, 2, slabs.local_k_fp8, slabs.local_v_fp8, -1, slabs.hidden_raw)
    assert lb2 == VerifyLayerBatch(slabs.kv_raw, 4, slabs.local_k_fp8, slabs.local_v_fp8, 1, slabs.hidden_raw)


@torch.no_grad()
def test_prepared_attention_project_and_attend_verify_batch_dispatch(monkeypatch):
    """PreparedAttention.project/attend rejects non-verify modes and dispatches local vs global verify_batch cleanly."""
    clip_calls = []

    def spy_clip(k_in, v_in, k_slab, v_slab, local_idx, clip_thresh, eps):
        clip_calls.append(local_idx)
        return _ref_clip_k_norm_v_save_fp8(k_in, v_in, k_slab, v_slab, local_idx, clip_thresh, eps)

    monkeypatch.setattr(attn_mod, "_clip_k_norm_v_save_fp8_call", spy_clip)

    torch.manual_seed(42)
    text = _make_text_config(layers=2, local_ids=frozenset({0}), heads=4, kv_heads=2, head_dim=16, hidden=64)
    tokens = 6
    pool = ContinuationPool.allocate(text, RankGeometry.of(text, 1), slots=3, pages=2, device="cpu")
    metadata = SimpleNamespace(
        requests=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32),
        positions=torch.tensor([0, 1, 2, 5, 6, 7], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
        state_rows=torch.tensor([0, 2], dtype=torch.int32),
        starts=torch.tensor([0, 5], dtype=torch.int32),
        lengths=torch.tensor([3, 3], dtype=torch.int32),
    )

    def make_attn(layer_idx, *, mode="verify"):
        is_local = text.local(layer_idx)
        cols = Columns.of(is_local, text.heads, text.kv_heads, text.head_dim, text.convolution_width)
        kv_ch = text.kv_heads * text.head_dim
        proj_ws = tuple(torch.randn((w, text.hidden), dtype=torch.bfloat16) * 0.1 for w in cols.widths())
        attn = object.__new__(PreparedAttention)
        torch.nn.Module.__init__(attn)
        attn.layer = layer_idx
        attn.mode = mode
        attn.text = text
        attn.local = is_local
        attn.heads, attn.kv_heads, attn.dim = text.heads, text.kv_heads, text.head_dim
        attn.columns = cols
        attn.weights = SimpleNamespace(
            query_clip_scale=torch.ones((text.heads, 1), dtype=torch.float32),
            relative_clip_scale=torch.ones((text.heads, 1), dtype=torch.float32),
        )
        attn.projections = tuple((lambda src, w=w: torch.nn.functional.linear(src, w)) for w in proj_ws)
        k_w = torch.randn((kv_ch, 1, 4) if is_local else (4, kv_ch), dtype=torch.float32) * 0.1
        v_w = torch.randn((kv_ch, 1, 4) if is_local else (4, kv_ch), dtype=torch.float32) * 0.1
        attn.key_convolution = _RefCausalConv(k_w, pool.history(layer_idx, "key_convolution"), dynamic_heads=0 if is_local else text.kv_heads)
        attn.value_convolution = _RefCausalConv(v_w, pool.history(layer_idx, "value_convolution"), dynamic_heads=0 if is_local else text.kv_heads)
        attn.vnorm_calls = 0

        def vnorm(v):
            attn.vnorm_calls += 1
            vf = v.float()
            return (vf * torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + text.eps)).to(torch.bfloat16)

        attn.value_norm = vnorm
        attn._clip_query = lambda src, tau_arg, n, a=attn: l2_clip(
            src.reshape(n, a.heads, a.dim), a.text.qk_clip, scale=a.weights.query_clip_scale,
            tau=None if a.local else tau_arg,
        )
        attn._clip_key = lambda src, _pos, n, a=attn: l2_clip(src.reshape(n, a.kv_heads, a.dim), a.text.qk_clip)
        attn._clip_relative = lambda src, tau_arg, n, a=attn: l2_clip(
            src.reshape(n, a.heads, RELATIVE_RANK), a.text.relative_clip, scale=a.weights.relative_clip_scale,
            tau=None if a.local else tau_arg,
        )
        attn._verify = lambda v, _m: v["query"]
        attn.gate = lambda x, g: x.view(g.shape[0], -1) * torch.sigmoid(g.float()).to(torch.bfloat16)
        out_w = torch.randn((text.hidden, text.heads * text.head_dim), dtype=torch.bfloat16) * 0.1
        attn.output_projection = lambda x, w=out_w: torch.nn.functional.linear(x, w).float()
        return attn

    x = torch.randn((tokens, text.hidden), dtype=torch.bfloat16)
    kv_raw = torch.zeros((4, tokens, 32), dtype=torch.bfloat16)
    hid_raw = torch.zeros((4, tokens, 64), dtype=torch.bfloat16)
    lk_fp8 = torch.zeros((1, tokens, 32), dtype=KV_DTYPE)
    lv_fp8 = torch.zeros((1, tokens, 32), dtype=KV_DTYPE)
    slabs = VerifyBatchSlabs(kv_raw, hid_raw, lk_fp8, lv_fp8)

    # Non-verify modes must reject verify_batch.
    for bad_mode in ("decode", "prefill"):
        bad_attn = make_attn(0, mode=bad_mode)
        with pytest.raises(ValueError, match="verify_batch is only valid when mode == .verify."):
            bad_attn.project((x,), metadata, verify_batch=slabs.for_layer(0, 0))

    # Local layer verify_batch dispatch: forward_save_raw + _clip_k_norm_v_save_fp8_call, skipping value_norm.
    local_attn = make_attn(0, mode="verify")
    att_ref, part_ref, vals_ref = local_attn.attend((x,), metadata, verify_batch=None)
    assert local_attn.vnorm_calls == 1
    assert vals_ref["key_previous"] is not None and vals_ref["value_previous"] is not None

    att_bat, part_bat, vals_bat = local_attn.attend((x,), metadata, verify_batch=slabs.for_layer(0, 0))
    assert local_attn.vnorm_calls == 1  # untouched on local verify_batch path
    assert clip_calls == [0]
    assert len(local_attn.key_convolution.save_raw_calls) == 1
    assert local_attn.key_convolution.save_raw_calls[0][1:] == (0, False)
    assert len(local_attn.value_convolution.save_raw_calls) == 1
    assert local_attn.value_convolution.save_raw_calls[0][1:] == (1, False)
    assert vals_bat["key_previous"] is None and vals_bat["value_previous"] is None
    assert torch.equal(att_bat, att_ref) and torch.equal(part_bat, part_ref)
    assert torch.equal(kv_raw[0], vals_ref["key_raw"])
    assert torch.equal(kv_raw[1], vals_ref["value_raw"])

    # Global layer verify_batch dispatch: dynamic forward_save_raw, skipping _clip_k_norm_v_save_fp8_call.
    global_attn = make_attn(1, mode="verify")
    att_gref, part_gref, vals_gref = global_attn.attend((x,), metadata, verify_batch=None)
    att_gbat, part_gbat, vals_gbat = global_attn.attend((x,), metadata, verify_batch=slabs.for_layer(1, -1))
    assert clip_calls == [0]  # not called for global layer
    assert global_attn.vnorm_calls == 2  # called on both paths
    assert global_attn.key_convolution.save_raw_calls[0][1:] == (2, True)
    assert global_attn.value_convolution.save_raw_calls[0][1:] == (3, True)
    assert vals_gbat["key_previous"] is None and vals_gbat["value_previous"] is None
    assert torch.equal(att_gbat, att_gref) and torch.equal(part_gbat, part_gref)
    assert torch.equal(kv_raw[2], vals_gref["key_raw"])
    assert torch.equal(kv_raw[3], vals_gref["value_raw"])


@torch.no_grad()
@pytest.mark.parametrize("compact_logits", [False, True])
@pytest.mark.parametrize("decoder_kind", ["standard", "loop"])
def test_prepared_decoder_and_loop_decoder_verify_batch_commit_cpu(decoder_kind, compact_logits, monkeypatch):
    """End-to-end CPU wiring test: batched verify forward + commit matches per-layer fallback bit-for-bit."""
    fake_cuda = _FakeCudaDevice()
    _patch_fake_cuda_init(monkeypatch, fake_cuda)

    batched_conv_calls = []
    batched_kv_calls = []

    def spy_batched_commit(raw_slab, backing_bf16, offsets, metadata, counts, *, row_stride_elems):
        batched_conv_calls.append((raw_slab.shape, offsets.tolist(), row_stride_elems))
        _ref_batched_commit_inplace(raw_slab, backing_bf16, offsets, metadata, counts, row_stride_elems=row_stride_elems)

    def spy_batched_retain(key_slab_fp8, val_slab_fp8, backing_fp8, key_offsets, val_offsets,
                           counts, metadata, *, ring_len, ring_row_stride, retain_w):
        batched_kv_calls.append((key_slab_fp8.shape, key_offsets.tolist(), val_offsets.tolist(), retain_w))
        _ref_batched_retain_kv_fp8(
            key_slab_fp8, val_slab_fp8, backing_fp8, key_offsets, val_offsets,
            counts, metadata, ring_len=ring_len, ring_row_stride=ring_row_stride, retain_w=retain_w,
        )

    monkeypatch.setattr(attn_mod, "_clip_k_norm_v_save_fp8_call", _ref_clip_k_norm_v_save_fp8)
    monkeypatch.setattr(decoder_mod, "batched_commit_inplace", spy_batched_commit)
    monkeypatch.setattr(decoder_mod, "batched_retain_kv_fp8", spy_batched_retain)

    torch.manual_seed(120 + (1 if decoder_kind == "loop" else 0))
    heads, kv_heads, dim, hidden = 4, 2, 16, 64
    window, tokens, slots, pages = 128, 12, 6, 4

    if decoder_kind == "standard":
        # 3 layers: local 0, global 1, local 2.
        n_visits = 3
        local_ids = frozenset({0, 2})
        visits = None
        loop_cfg = None
        text = _make_text_config(
            layers=n_visits, local_ids=local_ids, heads=heads, kv_heads=kv_heads,
            head_dim=dim, hidden=hidden, window=window, residual_block=2,
        )
    else:
        # Prelude (layer 0 local) + 2-pass core (layer 1 local, layer 2 global), residual_block=1
        # so (core_end - core_start) // residual_block == 2 (matching PreparedCrossPassRouter):
        # 5 visits total -> cache layers 0..4, with local visits {0, 1, 3} and global visits {2, 4}.
        visits = ((0, 0), (1, 0), (2, 0), (1, 1), (2, 1))
        n_visits = len(visits)
        loop_cfg = SimpleNamespace(core_start=1, core_end=3, num_passes=2, gate_rank=8)
        local_ids = frozenset({0, 1, 3})
        text = _make_text_config(
            layers=n_visits, local_ids=local_ids, heads=heads, kv_heads=kv_heads,
            head_dim=dim, hidden=hidden, window=window, residual_block=1,
            loop=loop_cfg, visits=visits,
        )

    geometry = RankGeometry.of(text, 1)
    pool_batched = ContinuationPool.allocate(text, geometry, slots, pages, device="cpu")
    pool_batched.reserved_backing.copy_(
        torch.randint(0, 120, pool_batched.reserved_backing.shape, dtype=torch.uint8)
    )
    for cl in range(n_visits):
        for name in ("key_convolution", "value_convolution", "attention_convolution", "mlp_convolution"):
            h = pool_batched.history(cl, name)
            h.copy_(torch.randn_like(h))
    pool_fallback = ContinuationPool.allocate(text, geometry, slots, pages, device="cpu")
    pool_fallback.reserved_backing.copy_(pool_batched.reserved_backing)

    # Include count=0, inactive state_row=-1, partial accept, and wrap-around position > ring.
    starts = torch.tensor([0, 7, 130, 3], dtype=torch.int32)
    lengths = torch.tensor([3, 4, 3, 2], dtype=torch.int32)
    qstarts = torch.tensor([0, 3, 7, 10, 12], dtype=torch.int32)
    state_rows = torch.tensor([1, 3, 5, -1], dtype=torch.int32)
    requests = torch.empty((tokens,), dtype=torch.int32)
    positions = torch.empty((tokens,), dtype=torch.int32)
    for r in range(4):
        s, l, q = int(starts[r]), int(lengths[r]), int(qstarts[r])
        requests[q:q + l] = r
        positions[q:q + l] = torch.arange(s, s + l, dtype=torch.int32)
    metadata = SimpleNamespace(
        token_ids=torch.arange(tokens, dtype=torch.int64) % text.valid_vocabulary,
        requests=requests,
        positions=positions,
        query_start_loc=qstarts,
        state_rows=state_rows,
        starts=starts,
        lengths=lengths,
        max_query_tokens=8,
        live_counts=torch.tensor([tokens], dtype=torch.int32),
        sample_indices=torch.tensor([0, 3, 7, 10], dtype=torch.int64),
    )
    counts = torch.tensor([0, 3, 3, 2], dtype=torch.int32)

    embed_w = torch.randn((text.valid_vocabulary, hidden), dtype=torch.bfloat16)
    kv_ch = kv_heads * dim
    visit_specs = []
    for visit in range(n_visits):
        is_local = text.local(visit)
        pass_idx = visits[visit][1] if decoder_kind == "loop" else 0
        cols = Columns.of(is_local, heads, kv_heads, dim, 4, separate_inputs=(pass_idx > 0))
        visit_specs.append(SimpleNamespace(
            cols=cols,
            proj_ws=tuple(torch.randn((w, hidden), dtype=torch.bfloat16) * 0.05 for w in cols.widths()),
            q_scale=torch.ones((heads, 1), dtype=torch.float32),
            r_scale=torch.ones((heads, 1), dtype=torch.float32),
            k_conv_w=torch.randn((kv_ch, 1, 4) if is_local else (4, kv_ch), dtype=torch.float32) * 0.1,
            v_conv_w=torch.randn((kv_ch, 1, 4) if is_local else (4, kv_ch), dtype=torch.float32) * 0.1,
            a_conv_w=torch.randn((hidden, 1, 4), dtype=torch.float32) * 0.1,
            m_conv_w=torch.randn((hidden, 1, 4), dtype=torch.float32) * 0.1,
            out_w=torch.randn((hidden, heads * dim), dtype=torch.bfloat16) * 0.05,
            mlp_w=torch.randn((hidden, hidden), dtype=torch.bfloat16) * 0.05,
        ))

    def build_decoder(pool, *, batched):
        cls = PreparedLoopDecoder if decoder_kind == "loop" else PreparedDecoder
        layer_cls = PreparedLoopLayer if decoder_kind == "loop" else PreparedLayer
        dec = object.__new__(cls)
        dec.weights = SimpleNamespace(
            embedding=embed_w,
            draft=SimpleNamespace(),
            config=SimpleNamespace(text=text, draft=SimpleNamespace(taps=(1,))),
        )
        dec.pool = pool
        dec.mode = "verify"
        dec.vision_state = None
        dec.vocabulary_parallel = True
        dec.sample = True
        dec.need_output = True
        dec.rows = None
        dec.compact_logits = compact_logits
        dec.first_token = torch.zeros((1,), dtype=torch.int64)
        dec.reduction_dtype = torch.float32
        dec.reduce = lambda x: x
        dec.embedding_norm = lambda x: x
        dec.output_mix = lambda xs: (xs[-1],)
        dec.logits = lambda h: h[:, :text.valid_vocabulary].float()
        dec.gather = None
        if decoder_kind == "loop":
            dec.visits = visits
            dec.context_capture = None
            dec.cross_pass_router = lambda s0, s1: (s0, s1, torch.full((tokens, 1), 0.5, dtype=torch.bfloat16))

        dec.layers = []
        layer_commit_counts = []
        for visit, spec in enumerate(visit_specs):
            phys_layer = visits[visit][0] if decoder_kind == "loop" else visit
            pass_index = visits[visit][1] if decoder_kind == "loop" else 0
            is_local = text.local(visit)
            cache = LayerCache.of(pool, visit)

            attn = object.__new__(PreparedAttention)
            torch.nn.Module.__init__(attn)
            attn.layer = visit
            attn.mode = "verify"
            attn.text = text
            attn.cache = cache
            attn.local = is_local
            attn.heads, attn.kv_heads, attn.dim = heads, kv_heads, dim
            attn.window, attn.ring = window, geometry.ring
            attn.columns = spec.cols
            attn.weights = SimpleNamespace(query_clip_scale=spec.q_scale, relative_clip_scale=spec.r_scale)
            attn.projections = tuple((lambda src, w=w: torch.nn.functional.linear(src, w)) for w in spec.proj_ws)
            attn.key_convolution = _RefCausalConv(spec.k_conv_w, cache.key_history, dynamic_heads=0 if is_local else kv_heads)
            attn.value_convolution = _RefCausalConv(spec.v_conv_w, cache.value_history, dynamic_heads=0 if is_local else kv_heads)
            attn.value_norm = lambda v: (
                v.float() * torch.rsqrt(v.float().square().mean(dim=-1, keepdim=True) + text.eps)
            ).to(torch.bfloat16)
            attn._clip_query = lambda src, tau_arg, n, a=attn: l2_clip(
                src.reshape(n, a.heads, a.dim), a.text.qk_clip, scale=a.weights.query_clip_scale,
                tau=None if a.local else tau_arg,
            )
            attn._clip_key = lambda src, _pos, n, a=attn: l2_clip(src.reshape(n, a.kv_heads, a.dim), a.text.qk_clip)
            attn._clip_relative = lambda src, tau_arg, n, a=attn: l2_clip(
                src.reshape(n, a.heads, RELATIVE_RANK), a.text.relative_clip, scale=a.weights.relative_clip_scale,
                tau=None if a.local else tau_arg,
            )
            attn._verify = lambda v, _m: v["query"]
            attn.gate = lambda x, g: x.view(g.shape[0], -1) * torch.sigmoid(g.float()).to(torch.bfloat16)
            attn.output_projection = lambda x, w=spec.out_w: torch.nn.functional.linear(x, w).float()
            if is_local:
                attn._retain_kv = lambda k, v, cnts, m, c=cache: _ref_retain_kv_single(
                    c.key_rings, c.value_rings, k, v, cnts, m, ring_len=geometry.ring
                )

            layer = object.__new__(layer_cls)
            torch.nn.Module.__init__(layer)
            layer.layer = phys_layer
            layer.cache_layer = visit
            layer.text = text
            layer.mode = "verify"
            layer.reduction = lambda x: x
            layer.rows = None
            layer.reduction_dtype = torch.float32
            layer.router_dtype = torch.float32
            layer.attention = attn
            class _Mix:
                def __init__(self, n_out=1):
                    self.n_out = n_out
                def __call__(self, xs, addend=None):
                    v = xs[-1] if addend is None else (xs[-1].float() + addend.float()).to(torch.bfloat16)
                    return (v,) * self.n_out
                mix = __call__

            mix_fn = _Mix(1)
            layer.input_mix = mix_fn if decoder_kind == "loop" and pass_index > 0 else None
            layer.input_norms = (lambda x: x,)
            layer.mlp_mix = mix_fn
            layer.router_projection = lambda x: x
            layer.router = lambda x, num_valid_tokens=None: SimpleNamespace(ids=None, weights=None)
            layer.experts = lambda x, ids, ws, w=spec.mlp_w: torch.nn.functional.linear(x, w).float()
            layer.attention_convolution = _RefCausalConv(spec.a_conv_w, pool.history(visit, "attention_convolution"))
            layer.mlp_convolution = _RefCausalConv(spec.m_conv_w, pool.history(visit, "mlp_convolution"))
            if decoder_kind == "loop":
                layer.shared_qkv_cat = None
                if pass_index > 0:
                    # Distinct cross-pass gate per stream (q, k, v, mlp) so pass 1 exercises cross_pass wiring.
                    layer.gates = tuple(
                        (lambda dest, n0, n1, probs, scale=0.25 * (g + 1): (
                            dest.float() + scale * (n0.float() + n1.float()) * probs.float()
                        ).to(torch.bfloat16))
                        for g in range(4)
                    )
                    # Make input_mix.mix return 3 streams (q, k, v) when gates are active.
                    layer.input_mix = _Mix(3)
                else:
                    layer.gates = None

            orig_commit = layer.commit

            def tracked_commit(records, cnts, m, _orig=orig_commit, _idx=visit):
                layer_commit_counts.append(_idx)
                return _orig(records, cnts, m)

            layer.commit = tracked_commit
            dec.layers.append(layer)

        dec._verify_batch = (
            dec._init_batched_verify_commit(pool, text, metadata, tokens, fake_cuda, examples={})
            if batched else None
        )
        return dec, layer_commit_counts

    dec_batched, batched_layer_commits = build_decoder(pool_batched, batched=True)
    dec_fallback, fallback_layer_commits = build_decoder(pool_fallback, batched=False)
    assert dec_batched._verify_batch is not None
    assert dec_fallback._verify_batch is None

    h_bat, logits_bat, aux_bat, rec_bat = dec_batched(metadata)
    h_ref, logits_ref, aux_ref, rec_ref = dec_fallback(metadata)
    assert isinstance(rec_bat, VerifyBatchSlabs)
    assert isinstance(rec_ref, tuple) and len(rec_ref) == n_visits

    dec_batched.commit(counts, rec_bat, metadata)
    assert len(batched_conv_calls) == 2
    assert len(batched_kv_calls) == 1
    assert batched_layer_commits == []

    batched_conv_calls.clear()
    batched_kv_calls.clear()
    dec_fallback.commit(counts, rec_ref, metadata)
    assert batched_conv_calls == []
    assert batched_kv_calls == []
    assert fallback_layer_commits == list(range(n_visits))

    expected_rows = tokens if compact_logits else metadata.sample_indices.numel()
    assert h_bat.shape == (expected_rows, hidden)
    assert logits_bat.shape == (expected_rows, text.valid_vocabulary)
    assert torch.equal(h_bat, h_ref)
    assert torch.equal(logits_bat, logits_ref)
    assert torch.equal(aux_bat, aux_ref)
    assert torch.equal(pool_batched.reserved_backing, pool_fallback.reserved_backing)


@torch.no_grad()
def test_prepared_decoder_commit_global_only_skips_retain_kv_fp8(monkeypatch):
    """When n_local == 0, PreparedDecoder.commit runs 2 conv commits and skips batched_retain_kv_fp8."""
    fake_cuda = _FakeCudaDevice()
    _patch_fake_cuda_init(monkeypatch, fake_cuda)

    conv_calls = 0
    kv_calls = 0

    def count_conv(*args, **kwargs):
        nonlocal conv_calls
        conv_calls += 1

    def count_kv(*args, **kwargs):
        nonlocal kv_calls
        kv_calls += 1

    monkeypatch.setattr(decoder_mod, "batched_commit_inplace", count_conv)
    monkeypatch.setattr(decoder_mod, "batched_retain_kv_fp8", count_kv)

    text = _make_text_config(layers=2, local_ids=frozenset())
    pool = ContinuationPool.allocate(text, RankGeometry.of(text, 1), slots=3, pages=2, device="cpu")
    dec = object.__new__(PreparedDecoder)
    dec.mode = "verify"
    dec.pool = pool
    dec.layers = [_stub_layer(i, local=False) for i in range(2)]
    meta = SimpleNamespace(
        max_query_tokens=8,
        state_rows=torch.tensor([0, 1], dtype=torch.int32),
        starts=torch.tensor([0, 4], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
    )
    dec._verify_batch = dec._init_batched_verify_commit(pool, text, meta, tokens=8, device=fake_cuda)
    slabs = dec._alloc_verify_slabs(torch.device("cpu"))
    dec.commit(torch.tensor([2, 1], dtype=torch.int32), slabs, meta)
    assert conv_calls == 2
    assert kv_calls == 0


def test_folded_forward_and_fp8_kernels_compile_offline():
    """Verify folded _forward(SAVE_RAW=True), _batched_commit_inplace, and FP8 helper kernels compile offline."""
    target = GPUTarget("cuda", 120, 32)
    sig_conv = {
        "X": "*bf16", "Weight": "*fp32", "Dynamic": "*bf16", "History": "*bf16",
        "Requests": "*i32", "Positions": "*i32", "QueryStarts": "*i32", "Slots": "*i32",
        "Y": "*bf16", "Previous": "*bf16", "Add0": "*bf16", "Add1": "*bf16", "raw_slot": "i32",
    }
    for dynamic, add0, add1 in ((False, False, False), (True, False, False), (False, True, False), (False, True, True)):
        ch = 1024 if dynamic else 2304
        ce = dict(
            TOKENS=8, SEQS=4, CHANNELS=ch, WIDTH=4,
            XS=ch, WS0=ch if dynamic else 4, WS1=1,
            DS0=32 if dynamic else 0, DS1=4 if dynamic else 0, DS2=1 if dynamic else 0,
            HS0=ch * 3, HS1=ch,
            DYNAMIC=dynamic, GROUP=128 if dynamic else 1, SCALE=(9 if dynamic else 5) ** -0.5,
            BLOCK=128, HAS_ADD0=add0, HAS_ADD1=add1, SAVE_RAW=True,
        )
        triton.compile(
            ASTSource(fn=_conv_forward, signature=sig_conv, constexprs=ce),
            target=target,
            options={"enable_fp_fusion": False, "launch_pdl": add0},
        )

    triton.compile(
        ASTSource(
            fn=_batched_commit_inplace,
            signature={
                "RawSlab": "*bf16", "Backing": "*bf16", "Offsets": "*i64",
                "Starts": "*i32", "QueryStarts": "*i32", "Slots": "*i32", "Counts": "*i32",
            },
            constexprs=dict(TOKENS=8, CHANNELS=1024, LENGTH=3, ROW_STRIDE_ELEMS=131072, BLOCK=256),
        ),
        target=target,
    )
    triton.compile(
        ASTSource(
            fn=_clip_k_norm_v_save_fp8,
            signature={
                "KIn": "*bf16", "VIn": "*bf16", "KOut": "*bf16", "VOut": "*bf16",
                "KSlab": "*fp8e4nv", "VSlab": "*fp8e4nv", "local_idx": "i32",
            },
            constexprs=dict(TOTAL_ROWS=64, DIM=128, CLIP_THRESH=10.0, EPS=1e-6, BLOCK_D=128),
        ),
        target=target,
    )
    for right_aligned in (False, True):
        triton.compile(
            ASTSource(
                fn=_stage_kv_kernel,
                signature={
                    "KeyRings": "*fp8e4nv", "ValRings": "*fp8e4nv", "KeyVals": "*bf16", "ValVals": "*bf16",
                    "StateRows": "*i32", "Starts": "*i32", "Lengths": "*i32", "QueryStartLoc": "*i32",
                    "OutKey": "*fp8e4nv", "OutVal": "*fp8e4nv", "OutLengths": "*i32",
                },
                constexprs=dict(RING_LEN=1152, RING_ROW_STRIDE=1179648, WINDOW=1024, CAPACITY=1152,
                                ROW_ELEMS=1024, MAX_TOKENS=8, BLOCK_E=1024, RIGHT_ALIGNED=right_aligned),
            ),
            target=target,
        )
    triton.compile(
        ASTSource(
            fn=_retain_kv_kernel,
            signature={
                "KeyRings": "*fp8e4nv", "ValRings": "*fp8e4nv", "KeyVals": "*bf16", "ValVals": "*bf16",
                "StateRows": "*i32", "Starts": "*i32", "Counts": "*i32", "QueryStartLoc": "*i32",
            },
            constexprs=dict(RING_LEN=1152, RING_ROW_STRIDE=1179648, ROW_ELEMS=1024, MAX_TOKENS=8, BLOCK_E=1024),
        ),
        target=target,
    )
    triton.compile(
        ASTSource(
            fn=_batched_retain_kv_fp8_kernel,
            signature={
                "KeySlabFP8": "*fp8e4nv", "ValSlabFP8": "*fp8e4nv", "BackingFP8": "*fp8e4nv",
                "KeyOffsets": "*i64", "ValOffsets": "*i64",
                "StateRows": "*i32", "Starts": "*i32", "Counts": "*i32", "QueryStartLoc": "*i32",
            },
            constexprs=dict(RING_LEN=1152, RING_ROW_STRIDE=1179648, ROW_ELEMS=1024, MAX_TOKENS=8, BLOCK_E=1024),
        ),
        target=target,
    )


def test_forward_save_raw_validates_addends_and_sets_launch_pdl(monkeypatch):
    """forward_save_raw validates addend layout via _prepare_residual_io and sets launch_pdl=has_add0."""
    from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution

    channels, tokens, seqs = 16, 4, 2
    weight = torch.zeros((channels, 1, 4), dtype=torch.float32)
    history = torch.zeros((seqs, 3, channels), dtype=torch.bfloat16)
    conv = object.__new__(PreparedCausalConvolution)
    conv.weight = weight.squeeze(1).contiguous()
    conv.history = history
    conv.dynamic_heads = 0
    conv.channels = channels
    conv.width = 4
    conv.scale = 5 ** -0.5
    source = torch.zeros((tokens, channels), dtype=torch.bfloat16)
    raw_out = torch.zeros((2, tokens, channels), dtype=torch.bfloat16)
    meta = SimpleNamespace(
        requests=torch.zeros((tokens,), dtype=torch.int32),
        positions=torch.arange(tokens, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        state_rows=torch.tensor([0, 1], dtype=torch.int32),
    )

    with pytest.raises(ValueError, match="addend1 requires addend0"):
        conv.forward_save_raw(source, meta, raw_out, 0, addend1=source)
    with pytest.raises(ValueError, match="residual addends require contiguous BF16"):
        conv.forward_save_raw(source, meta, raw_out, 0, addend0=source.float())
    with pytest.raises(ValueError, match="residual addends require contiguous BF16"):
        conv.forward_save_raw(source, meta, raw_out, 0, addend0=torch.zeros((tokens, channels + 2), dtype=torch.bfloat16)[:, :channels])

    captured = []
    class _FakeKernel:
        def __init__(self, fn):
            self.fn = fn
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                captured.append((self.fn, grid, args, kwargs))
            return launch

    def fake_wrap(fn):
        return _FakeKernel(fn)

    monkeypatch.setattr(torch.library, "wrap_triton", fake_wrap)
    conv.forward_save_raw(source, meta, raw_out, 1)
    conv.forward_save_raw(source, meta, raw_out, 1, addend0=source)
    conv.forward_save_raw(source, meta, raw_out, 1, addend0=source, addend1=source)

    assert len(captured) == 3
    assert [entry[3]["launch_pdl"] for entry in captured] == [False, True, True]
    assert [entry[1] for entry in captured] == [(tokens, 1)] * 3
    assert [(entry[2][-4], entry[2][-3], entry[2][-2], entry[2][-1]) for entry in captured] == [
        (False, False, 1, True),
        (True, False, 1, True),
        (True, True, 1, True),
    ]
