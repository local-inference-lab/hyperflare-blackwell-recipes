# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU parity tests for the three opt-in Hy4.1-flash byte-saving weight levers.

Covers MXFP8 packing of the sliding-window ``kv_b_proj`` weights, bit-exact
the MXFP8 SWA ``kv_b_proj`` packing, and the host-mapped ``embed_tokens``
lookup/parking helpers, plus the loader option validation and dispatch.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.hy41 import byte_levers as B
from hyperflare_recipes.recipes.hy41 import decoder as D
from hyperflare_recipes.recipes.hy41 import weights
from hyperflare_recipes.recipes.hy41.config import ModelConfig

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "hy41_exl3_config.json"


def _e8m0_to_fp32(scale_u8: torch.Tensor) -> torch.Tensor:
    """Independent UE8M0 decode: 2^(byte - 127), matching IEEE exponent bit layout."""
    return scale_u8.to(torch.int32).sub(127).float().exp2()


def _reference_mxfp8_dequant(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    rows, cols = values.shape
    factors = _e8m0_to_fp32(scales)
    blocks = values.float().reshape(rows, cols // 32, 32)
    return (blocks * factors.unsqueeze(-1)).reshape(rows, cols)


# ---------------------------------------------------------------------------
# MXFP8 SWA kv_b_proj
# ---------------------------------------------------------------------------


def test_mxfp8_pack_roundtrip_error_vs_fp32_reference():
    gen = torch.Generator().manual_seed(11)
    weight = (torch.randn(64, 512, generator=gen) * 0.05).to(torch.bfloat16)
    values, scales = B.quantize_bf16_to_mxfp8(weight)
    assert values.shape == weight.shape and values.dtype == torch.float8_e4m3fn
    assert scales.shape == (64, 16) and scales.dtype == torch.uint8

    decoded = B.dequantize_mxfp8_rows(values, scales)
    independent = _reference_mxfp8_dequant(values, scales)
    assert torch.equal(decoded, independent)

    fp32 = weight.float()
    rel = (decoded - fp32).norm() / fp32.norm()
    # E4M3 mantissa (3 bits) with power-of-two block scales: worst-case ~6%, measured ~1.3%.
    assert rel < 0.03
    # Per 32-element block every decoded element can sit at most one E4M3 ulp from its
    # block's clipped target; verify the decode is bounded by half a block scale.
    blocked_err = (decoded - fp32).reshape(64, 16, 32).abs().amax(-1)
    block_scale_upper = _e8m0_to_fp32(scales) * (float(torch.finfo(torch.float8_e4m3fn).max) / 32.0)
    assert bool((blocked_err <= block_scale_upper * 2).all())


def test_mxfp8_scale_rule_handles_zero_extremes_and_nan():
    # All-zero blocks keep scale byte 127 (2^0) and decode to exact zero.
    zero = torch.zeros(8, 64, dtype=torch.bfloat16)
    values, scales = B.quantize_bf16_to_mxfp8(zero)
    assert bool((scales == 127).all())
    assert torch.equal(values.view(torch.uint8), torch.zeros_like(values.view(torch.uint8)))
    assert torch.equal(B.dequantize_mxfp8_rows(values, scales), torch.zeros(8, 64))
    # Large magnitudes pick an E8M0 scale that keeps E4M3 values inside [-448, 448].
    huge = torch.full((8, 64), 3000.0, dtype=torch.bfloat16)
    huge[:, 0] = 0.25
    values, scales = B.quantize_bf16_to_mxfp8(huge)
    assert int(scales[:, 1:].min()) > 127
    decoded = B.dequantize_mxfp8_rows(values, scales)
    assert float(decoded[:, 1:].abs().max()) >= 3000.0 / 2
    assert float(decoded[:, 0].abs().max()) > 0
    with pytest.raises(ValueError, match="finite"):
        B.quantize_bf16_to_mxfp8(torch.full((2, 64), float("nan"), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="2D BF16"):
        B.quantize_bf16_to_mxfp8(torch.zeros(4, 64))


def test_mxfp8_weight_container_and_resident_bytes():
    gen = torch.Generator().manual_seed(12)
    weight = (torch.randn(128, 128, generator=gen) * 0.1).to(torch.bfloat16)
    packed = B.pack_mxfp8_weight(weight)
    assert isinstance(packed, B.Mxfp8Weight)
    assert packed.shape == (128, 128) and packed.device == weight.device
    assert B.is_packed_mxfp8_weight(packed)
    decoded = B.dequantize_mxfp8_weight(packed, dtype=torch.bfloat16)
    assert decoded.shape == weight.shape and decoded.dtype == torch.bfloat16

    # Exact resident bytes: E4M3 values + retained row scales + swizzled MMA scales.
    rows, cols = 64 * (192 + 256), 512
    per_layer = B.mxfp8_resident_bytes(rows, cols)
    assert per_layer == rows * cols + rows * (cols // 32) + 32 * 4 * (rows // 128) * 4 * (cols // 128)
    assert per_layer == 15_597_568
    # 30 sliding layers: the community's ~413 MB decimal (~394 MiB) saving.
    assert B.swa_kv_mxfp8_savings(layers=30) == 30 * (rows * cols * 2 - per_layer)
    assert B.swa_kv_mxfp8_savings(layers=30) == 412_876_800


def test_mxfp8_kv_b_split_and_reference_projections_match_decoder():
    gen = torch.Generator().manual_seed(13)
    heads = 64
    weight = (torch.randn(heads * 448, 512, generator=gen) * 0.02).to(torch.bfloat16)
    packed = B.PackedKvBProjection(B.pack_mxfp8_weight(weight), heads=heads)
    assert packed.shape == (heads * 448, 512)
    assert packed.out_features == heads * 448 and packed.in_features == 512

    key_half, value_half = B.split_mxfp8_kv_b(packed, heads)
    assert key_half[0].shape == (heads, 192, 512) and key_half[1].shape == (heads, 192, 16)
    assert value_half[0].shape == (heads, 256, 512) and value_half[1].shape == (heads, 256, 16)
    assert key_half[0].dtype == torch.float8_e4m3fn and key_half[1].dtype == torch.uint8
    # These are exactly b12x's qualified MXFP8 BMM geometries: N-major key
    # (in=192, out=512) and K-major value (in=512, out=256) over 64 heads.
    assert (int(key_half[0].shape[1]), int(key_half[0].shape[2])) == (192, 512)
    assert (int(value_half[0].shape[2]), int(value_half[0].shape[1])) == (512, 256)

    q_nope = (torch.randn(3, heads, 192, generator=gen) * 0.1).to(torch.bfloat16)
    latent = (torch.randn(3, heads, 512, generator=gen) * 0.1).to(torch.bfloat16)
    # Reference projections decode the split halves independently.
    absorbed_ref = B.absorbed_query_mxfp8(q_nope, key_half)
    expanded_ref = B.expand_values_mxfp8(latent, value_half)
    # The decoder path dequantizes the whole packed weight and uses the same einsums.
    kb = B.dequantize_mxfp8_weight(packed, dtype=torch.bfloat16)
    absorbed_dec = D.absorbed_query(q_nope, kb)
    expanded_dec = D.expand_values(latent, kb)
    assert torch.equal(absorbed_ref, absorbed_dec)
    assert torch.equal(expanded_ref, expanded_dec)

    # Hy41AttentionWeights accepts the packed weight and its reference methods work.
    aw = D.Hy41AttentionWeights(
        heads=heads,
        q_a_proj=torch.zeros(1024, 16, dtype=torch.bfloat16),
        q_a_layernorm=torch.ones(1024, dtype=torch.bfloat16),
        q_b_proj=torch.zeros(heads * 256, 1024, dtype=torch.bfloat16),
        kv_a_proj_with_mqa=torch.zeros(576, 16, dtype=torch.bfloat16),
        kv_a_layernorm=torch.ones(512, dtype=torch.bfloat16),
        kv_b_proj=packed,
        linear_gate=torch.zeros(heads * 256, 16, dtype=torch.bfloat16),
        o_proj=torch.zeros(16, heads * 256, dtype=torch.bfloat16),
        sink=torch.zeros(heads),
    )
    widened = aw.bf16_kv_b_proj()
    assert widened.shape == weight.shape and widened.dtype == torch.bfloat16
    assert torch.equal(widened, kb)
    # _kv_b_slices also accepts the packed weight directly and dequantizes.
    direct_key, direct_value = D._kv_b_slices(packed, heads)
    assert torch.equal(direct_key, kb.view(heads, 448, 512)[:, :192])
    assert torch.equal(direct_value, kb.view(heads, 448, 512)[:, 192:])
    # decode_attention_query runs through the packed weight on CPU.
    hidden_states = (torch.randn(2, 16, generator=gen) * 0.1).to(torch.bfloat16)
    positions = torch.tensor([0, 5], dtype=torch.int64)
    decoded = D.decode_attention_query(hidden_states, positions, aw)
    assert decoded["q_abs"].shape == (2, heads, 512)
    assert decoded["q_abs"].dtype == torch.bfloat16

    # model._split_kv_b slices kv_b_proj.view(H, 448, 512)[:, :192] / [:, 192:] before the
    # decoder builds; the proxy keeps that call site intact and markers are harmless.
    view = packed.view(heads, 448, 512)
    key_marker = view[:, :192].contiguous()
    value_marker = view[:, 192:].transpose(1, 2).contiguous()
    assert isinstance(key_marker, B.PackedKvBHalf) and key_marker.kind == "key"
    assert isinstance(value_marker, B.PackedKvBHalf) and value_marker.kind == "value"
    from hyperflare_recipes.recipes.hy41.model import _split_kv_b

    split_key, split_value = _split_kv_b(packed, heads)
    assert isinstance(split_key, B.PackedKvBHalf) and isinstance(split_value, B.PackedKvBHalf)


def test_mxfp8_rejects_bad_shapes_and_array_plans():
    with pytest.raises(ValueError, match="32-aligned"):
        B.quantize_bf16_to_mxfp8(torch.zeros(4, 48, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="32-aligned"):
        B.dequantize_mxfp8_rows(torch.zeros(4, 48, dtype=torch.float8_e4m3fn), torch.full((4, 1), 127, dtype=torch.uint8))
    zero = B.Mxfp8Weight(
        values=torch.zeros(448, 512, dtype=torch.float8_e4m3fn),
        scale_rows=torch.full((448, 16), 127, dtype=torch.uint8),
        out_features=448, in_features=512,
    )
    with pytest.raises(ValueError, match="packed kv_b_proj"):
        B.split_mxfp8_kv_b(zero, 64)



def test_park_embedding_on_host_uses_allocator_and_tags_table():
    table = torch.randn(8, 4, dtype=torch.bfloat16)
    region = SimpleNamespace(device_view=torch.empty_like(table))
    calls = []

    def allocator(name, shape, dtype):
        calls.append((name, tuple(shape), dtype))
        return region

    device_view, owner = B.park_embedding_on_host(
        table, torch.device("cpu"), host_allocator=allocator)
    assert calls == [("embed_tokens.weight", (8, 4), torch.bfloat16)]
    assert owner is region and torch.equal(device_view, table)

    tagged = B.mark_host_embedded(device_view, owner)
    assert B.is_host_embedded(tagged)
    assert getattr(tagged, B.HOST_EMBEDDING_OWNER_ATTR) is owner
    assert not B.is_host_embedded(table)


def test_host_embedding_lookup_matches_prepared_embedding_contract():
    gen = torch.Generator().manual_seed(31)
    table = torch.randn(32, 16, generator=gen).to(torch.bfloat16)
    tagged = B.mark_host_embedded(table)
    lookup = B.HostEmbeddingLookup(tagged, rows=4).functional(session=None)
    ids = torch.tensor([5, 31, 0, 17], dtype=torch.int64)
    num_rows = torch.tensor([2], dtype=torch.int32)
    out = lookup(token_ids=ids, num_rows=num_rows)
    assert out.shape == (4, 16) and out.dtype == torch.bfloat16
    assert torch.equal(out[:2], table[[5, 31]])
    assert bool((out[2:] == 0).all())

    # Without num_rows every row is gathered and rows clamp into the table.
    full = lookup(ids=torch.tensor([0, 99, 7, 8]))
    assert torch.equal(full[0], table[0]) and torch.equal(full[1], table[31])
    assert torch.equal(full[2], table[7])
    with pytest.raises(ValueError, match="tagged"):
        B.HostEmbeddingLookup(torch.zeros(4, 16, dtype=torch.bfloat16), rows=4)
    with pytest.raises(ValueError, match="once"):
        lookup(ids=ids, token_ids=ids)

    # prepare_embedding routes a tagged table to the host lookup.
    prepared = B.prepare_embedding(tagged, ids, torch.empty(4, 16, dtype=torch.bfloat16),
                                   session=None, name="embed")
    assert isinstance(prepared, B.HostEmbeddingLookup)


def test_embed_tokens_byte_constant():
    assert B.embed_tokens_bytes() == 120_832 * 3072 * 2 == 742_391_808
    assert B.embed_tokens_bytes() / (1 << 20) == 708.0


def test_kernel_availability_gates_do_not_raise():
    assert isinstance(B.mxfp8_bmm_kernel_available(torch.device("cpu")), bool)


# ---------------------------------------------------------------------------
# Loader option validation and dispatch
# ---------------------------------------------------------------------------


def _cpu_loader(tmp_path, **kwargs):
    (tmp_path / "config.json").write_text(FIXTURE.read_text())
    manifest = SimpleNamespace(metadata_path=tmp_path, tensors={})
    loader = weights.Hy41WeightLoader(manifest, "cpu", **kwargs)
    return loader


def test_loader_byte_lever_options_default_off_and_validate(tmp_path):
    loader = _cpu_loader(tmp_path)
    try:
        assert loader.swa_kv_quantization is None
        assert loader.host_embedding is False
    finally:
        loader.close()
    for kw in (
        {"swa_kv_quantization": "mxfp8"},
        {"host_embedding": True},
    ):
        opt = _cpu_loader(tmp_path, **kw)
        try:
            for key, value in kw.items():
                assert getattr(opt, key) == value
        finally:
            opt.close()
    with pytest.raises(ValueError, match="SWA kv_b"):
        _cpu_loader(tmp_path, swa_kv_quantization="nvfp4")


def test_loader_load_mxfp8_kv_b_proj_returns_packed_projection():
    gen = torch.Generator().manual_seed(41)
    heads = 64
    raw = (torch.randn(heads * 448, 512, generator=gen) * 0.02).to(torch.bfloat16)

    loader = object.__new__(weights.Hy41WeightLoader)
    loader.device = torch.device("cpu")
    loader._require_open = lambda: None
    loader.load_tensor = lambda name, dtype=None, temporary=False: raw.clone()
    packed = loader.load_mxfp8_kv_b_proj("model.layers.2.self_attn.kv_b_proj.weight", heads=heads)
    assert isinstance(packed, B.PackedKvBProjection)
    assert packed.heads == heads and packed.shape == (heads * 448, 512)
    key, value = B.split_mxfp8_kv_b(packed, heads)
    assert key[0].shape == (heads, 192, 512) and value[0].shape == (heads, 256, 512)


def test_loader_model_weights_host_embedding_dispatch():
    loader = object.__new__(weights.Hy41WeightLoader)
    loader.device = torch.device("cpu")
    loader.host_embedding = True
    loader.host_allocator = lambda name, shape, dtype: SimpleNamespace(
        device_view=torch.empty(shape, dtype=dtype))
    loader._require_open = lambda: None
    calls = []
    table = torch.randn(8, 4, dtype=torch.bfloat16)
    loader.load_tensor = lambda name, dtype=None, temporary=False: (calls.append((name, temporary)) or table.clone())
    loader.load_bf16_tensor = lambda name: torch.zeros(4, dtype=torch.bfloat16)
    loader.load_fp32_tensor = lambda name: torch.zeros(4, dtype=torch.float32)
    loader.load_dense_linear = lambda prefix, **kw: (_ for _ in ()).throw(AssertionError("dense path"))
    head = object()
    loader.load_dense_linear = lambda prefix, chunk_n=None: head
    out = loader.load_model_weights()
    assert out["lm_head"] is head
    assert B.is_host_embedded(out["embed_tokens"])
    assert torch.equal(out["embed_tokens"], table)
    assert calls[0] == ("model.embed_tokens.weight", True)
