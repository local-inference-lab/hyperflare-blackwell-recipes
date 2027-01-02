# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU parity of Hy4.1 decoder attention wiring against the latent-space oracle.

Compares the recipe-side ``recipes/hy41/decoder.py`` single-layer attention
(absorbed 576-wide query, BF16 widened latent cache, learned sink, sparse
selected-slot page table and sliding 512-token window, value expansion, linear
gate, ``o_proj``) against ``hy41_latent_attention_reference`` /
``hy41_mla_reference`` in ``b12x.attention.compressed_sparse_mla.hy41``.
"""

from __future__ import annotations

import math

import pytest
import torch

from hyperflare_recipes.recipes.hy41 import reference as ref
from hyperflare_recipes.recipes.hy41.decoder import (
    KV_LORA_RANK,
    QK_NOPE_DIM,
    QK_ROPE_DIM,
    RECORD_WIDTH,
    SLIDING_WINDOW,
    SM_SCALE,
    VALUE_DIM,
    Hy41AttentionWeights,
    attention_caps,
    attend_latent,
    decode_attention_query,
    expand_values,
    layer_attention_reference,
    selected_slot_page_table,
)


def _make_weights(heads: int, hidden: int, gen: torch.Generator, *, seed_scale: float = 0.02) -> Hy41AttentionWeights:
    def bf16(*shape, scale=seed_scale):
        return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16)

    return Hy41AttentionWeights(
        heads=heads,
        q_a_proj=bf16(1024, hidden),
        q_a_layernorm=torch.randn(1024, generator=gen) * 0.1 + 1.0,
        q_b_proj=bf16(heads * 256, 1024),
        kv_a_proj_with_mqa=bf16(RECORD_WIDTH, hidden),
        kv_a_layernorm=torch.randn(KV_LORA_RANK, generator=gen) * 0.1 + 1.0,
        kv_b_proj=(torch.randn(heads * (QK_NOPE_DIM + VALUE_DIM), KV_LORA_RANK, generator=gen) * seed_scale).to(torch.float16),
        linear_gate=bf16(heads * VALUE_DIM, hidden),
        o_proj=bf16(hidden, heads * VALUE_DIM),
        sink=torch.randn(heads, generator=gen) * 0.5,
    )


def _record_cache(records_fp16: torch.Tensor) -> torch.Tensor:
    """Widen FP16 [slots, 576] latent+RoPE records to the BF16 dense_mla operand."""
    return records_fp16.to(torch.bfloat16).contiguous()


def test_sparse_layer_attention_matches_latent_oracle_with_sink():
    gen = torch.Generator().manual_seed(41)
    hidden, heads, rows, slots, topk = 64, 32, 4, 48, 16
    weights = _make_weights(heads, hidden, gen)
    hidden_states = torch.randn(rows, hidden, generator=gen).to(torch.bfloat16)
    positions = torch.arange(rows, dtype=torch.int64)
    records_fp16 = (torch.randn(slots, RECORD_WIDTH, generator=gen) * 0.3).to(torch.float16)
    cache = _record_cache(records_fp16).view(slots, 1, RECORD_WIDTH)
    selected = torch.randint(0, slots, (rows, topk), generator=gen)
    selected[:, -3:] = -1  # padding must be ignored by lengths
    page_table, lengths = selected_slot_page_table(selected)
    cu_seqlens_q = torch.arange(rows + 1, dtype=torch.int32)

    result = layer_attention_reference(
        hidden_states, positions, weights, cache, page_table, lengths, cu_seqlens_q,
        layer=0, sink=True, window_size=None, backend="reference",
    )

    projected = decode_attention_query(hidden_states, positions, weights, theta=ref.rope_theta(0))
    kb = weights.bf16_kv_b_proj()
    lat = cache[:, 0, :KV_LORA_RANK]
    rope = cache[:, 0, KV_LORA_RANK:]
    # `hy41_mla_reference` takes the original 192-dim noPE query rather than the
    # absorbed form, so decode it through q_a/q_b directly.
    q = (ref.rms_norm((hidden_states @ weights.q_a_proj.t()).to(torch.bfloat16),
                      weights.q_a_layernorm.to(torch.bfloat16)) @ weights.q_b_proj.t().to(torch.bfloat16)).view(rows, heads, 256)
    q_nope = q[..., :QK_NOPE_DIM]
    hy41 = pytest.importorskip(
        "b12x.attention.compressed_sparse_mla.hy41",
        reason="requires local-inference-lab/flashinfer@main (b12x Hy4.1 kernels)",
        exc_type=ImportError,
    )
    oracle_values = hy41.hy41_mla_reference(
        q_nope, projected["q_rope"], lat, rope, kb,
        page_table.to(torch.int64), lengths, weights.sink, sm_scale=SM_SCALE,
    )
    # Compare the expanded values (before gate) at BF16 tolerance.
    assert result["values"].shape == (rows, heads, VALUE_DIM)
    torch.testing.assert_close(result["values"].float(), oracle_values.float(), rtol=3e-2, atol=3e-2)
    cos = torch.nn.functional.cosine_similarity(
        result["values"].float().reshape(rows, -1), oracle_values.float().reshape(rows, -1), dim=-1
    )
    assert float(cos.min()) > 0.999
    # o_proj of gated values, independent formula.
    gated = (result["values"].float() * torch.sigmoid(projected["gate"].float())).to(result["values"].dtype)
    expected_out = gated.reshape(rows, -1).float() @ weights.o_proj.float().t()
    torch.testing.assert_close(result["output"], expected_out, rtol=1e-5, atol=1e-4)


def test_sliding_layer_window_512_matches_latent_oracle_without_sink():
    gen = torch.Generator().manual_seed(42)
    hidden, heads = 64, 64
    kv_len = SLIDING_WINDOW + 40  # crosses the window boundary in one request
    rows = 6
    weights = _make_weights(heads, hidden, gen)
    hidden_states = torch.randn(rows, hidden, generator=gen).to(torch.bfloat16)
    positions = torch.arange(kv_len - rows, kv_len, dtype=torch.int64)
    records_fp16 = (torch.randn(kv_len + 16, RECORD_WIDTH, generator=gen) * 0.3).to(torch.float16)
    cache = _record_cache(records_fp16).view(kv_len + 16, 1, RECORD_WIDTH)
    # page_size=1 selected-slot table over the causal window for this request.
    page_size = 1
    assert page_size == 1
    # Build per-row causal window selection: query row r sees positions [w0, end).
    delta = torch.arange(rows)
    windows = torch.full((rows, SLIDING_WINDOW), -1, dtype=torch.int32)
    win_lengths = torch.zeros(rows, dtype=torch.int32)
    for r in range(rows):
        visible = kv_len - rows + r + 1
        begin = max(0, visible - SLIDING_WINDOW)
        count = visible - begin
        windows[r, :count] = torch.arange(begin, visible, dtype=torch.int32)
        win_lengths[r] = count
    cu_seqlens_q = torch.tensor([0, 1, 2, 3, 4, 5, 6], dtype=torch.int32)

    # Sliding layer (layer=2 is not in SPARSE_LAYER_IDS), sink disabled, window 512.
    result = layer_attention_reference(
        hidden_states, positions, weights, cache, windows, win_lengths, cu_seqlens_q,
        layer=2, sink=False, window_size=SLIDING_WINDOW, backend="reference",
    )
    projected = decode_attention_query(hidden_states, positions, weights, theta=ref.rope_theta(2))
    kb = weights.bf16_kv_b_proj()
    lat = cache[:, 0, :KV_LORA_RANK]
    rope = cache[:, 0, KV_LORA_RANK:]
    q_oracle = (ref.rms_norm((hidden_states @ weights.q_a_proj.t()).to(torch.bfloat16),
                             weights.q_a_layernorm.to(torch.bfloat16)) @ weights.q_b_proj.t().to(torch.bfloat16)).view(rows, heads, 256)
    q_nope_oracle = q_oracle[..., :QK_NOPE_DIM]
    hy41 = pytest.importorskip(
        "b12x.attention.compressed_sparse_mla.hy41",
        reason="requires local-inference-lab/flashinfer@main (b12x Hy4.1 kernels)",
        exc_type=ImportError,
    )
    oracle_values = hy41.hy41_mla_reference(
        q_nope_oracle, projected["q_rope"], lat, rope, kb,
        windows.to(torch.int64), win_lengths, None, sm_scale=SM_SCALE,
    )
    torch.testing.assert_close(result["values"].float(), oracle_values.float(), rtol=3e-2, atol=3e-2)
    cos = torch.nn.functional.cosine_similarity(
        result["values"].float().reshape(rows, -1), oracle_values.float().reshape(rows, -1), dim=-1
    )
    assert float(cos.min()) > 0.999


def test_sink_toggle_changes_attention_and_caps_geometry():
    gen = torch.Generator().manual_seed(43)
    hidden, heads, rows, slots = 32, 32, 2, 8
    weights = _make_weights(heads, hidden, gen)
    hidden_states = torch.randn(rows, hidden, generator=gen).to(torch.bfloat16)
    positions = torch.arange(rows, dtype=torch.int64)
    records_fp16 = (torch.randn(slots, RECORD_WIDTH, generator=gen) * 0.3).to(torch.float16)
    cache = _record_cache(records_fp16).view(slots, 1, RECORD_WIDTH)
    page_table = torch.arange(slots, dtype=torch.int32).view(1, slots).repeat(rows, 1)
    lengths = torch.full((rows,), slots, dtype=torch.int32)
    starts = torch.arange(rows + 1, dtype=torch.int32)
    with_sink = layer_attention_reference(hidden_states, positions, weights, cache, page_table, lengths,
                                          starts, layer=0, sink=True, backend="reference")
    without_sink = layer_attention_reference(hidden_states, positions, weights, cache, page_table, lengths,
                                             starts, layer=0, sink=False, backend="reference")
    assert not torch.equal(with_sink["latent"], without_sink["latent"])

    # Sparse caps: 32 heads, page_size=1, BF16 576 record, sink, no window.
    sparse = attention_caps(0, mode="decode", max_total_q=rows, max_batch=rows, max_cache_tokens=slots,
                            max_page_table_width=slots, num_cache_pages=slots, device="cpu")
    assert (sparse.num_q_heads, sparse.page_size, sparse.head_dim, sparse.v_head_dim,
            sparse.physical_record_width, sparse.window_size) == (32, 1, 576, 512, 576, None)
    assert sparse.kv_dtype == torch.bfloat16 and sparse.attention_sink is True and sparse.causal is True
    # Sliding caps: 64 heads, 128-token pages, 512-token window.
    sliding = attention_caps(2, mode="decode", max_total_q=rows, max_batch=rows, max_cache_tokens=256,
                             max_page_table_width=2, num_cache_pages=2, device="cpu")
    assert (sliding.num_q_heads, sliding.page_size, sliding.window_size) == (64, 128, 512)
    assert sliding.causal is True and sliding.attention_sink is True


def test_selected_slot_page_table_padding_and_lengths():
    selected = torch.tensor([[3, 1, -1, -1], [7, 0, 5, 2]], dtype=torch.int64)
    pages, lengths = selected_slot_page_table(selected)
    assert pages.dtype == torch.int32 and pages.shape == (2, 4)
    assert pages.tolist() == [[3, 1, -1, -1], [7, 0, 5, 2]]
    assert lengths.tolist() == [2, 4]
    explicit = torch.tensor([1, 4], dtype=torch.int32)
    pages2, lengths2 = selected_slot_page_table(selected, explicit)
    assert torch.equal(pages2, pages) and torch.equal(lengths2, explicit)


def test_weights_validate_checkpoint_shapes_and_sink_dtype():
    gen = torch.Generator().manual_seed(44)
    weights = _make_weights(32, 64, gen)
    state = {
        "q_a_proj": weights.q_a_proj,
        "q_a_layernorm.weight": weights.q_a_layernorm,
        "q_b_proj": weights.q_b_proj,
        "kv_a_proj_with_mqa": weights.kv_a_proj_with_mqa,
        "kv_a_layernorm.weight": weights.kv_a_layernorm,
        "kv_b_proj.weight": weights.kv_b_proj,
        "linear_gate": weights.linear_gate,
        "o_proj": weights.o_proj,
        "learnable_sink_param": weights.sink,
    }
    loaded = Hy41AttentionWeights.from_checkpoint(state, 32)
    assert loaded.heads == 32 and loaded.bf16_kv_b_proj().dtype == torch.bfloat16
    assert torch.equal(loaded.kv_b_proj, weights.kv_b_proj)

    import pytest

    with pytest.raises(ValueError, match="sink must be float32"):
        Hy41AttentionWeights(**{**weights.__dict__, "sink": weights.sink.to(torch.bfloat16)})
    bad = dict(state, q_b_proj=weights.q_b_proj[:100])
    with pytest.raises(ValueError, match="q_b_proj"):
        Hy41AttentionWeights.from_checkpoint(bad, 32)
