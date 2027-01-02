# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU parity of the Hy4.1 decoder-layer composition against ``recipes/hy41/reference.py``.

Covers the attention block (pre-only iHC gates/collapse, input norm,
attention output post norm, FP32 scatter), the FFN block (dense MLP and
LatentMoE with clamped routed experts + shared expert + combine norm), the
Engram residual (FP8 round-trip, per-head norm, sqrt gate, branch scales,
2-token rolling history and position masking), and the complete layer.
The Engram cases run under the Triton CPU interpreter because the K=4 MUL1
n-gram lookup is a Triton kernel.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes.hy41 import reference as ref
from hyperflare_recipes.recipes.hy41.config import ENGRAM_TABLE_HEAD_DIM
from hyperflare_recipes.recipes.hy41.decoder_layer import (
    Hy41DenseMLPWeights,
    Hy41EngramWeights,
    Hy41IHCWeights,
    Hy41LayerWeights,
    Hy41MoEWeights,
    attention_block_reference,
    decoder_layer_reference,
    engram_add_reference,
    engram_history_inputs,
    engram_residual_torch,
    ffn_block_reference,
)


def _ihc(gen, hidden):
    return Hy41IHCWeights(
        fn=(torch.randn(8, 4 * hidden, generator=gen) / (4 * hidden) ** 0.5).float(),
        scale=torch.tensor([0.01, -0.02], dtype=torch.float32),
        base=(torch.randn(8, generator=gen) / 8).float(),
    )


def _attn_weights_stub(heads, hidden, gen):
    from types import SimpleNamespace

    return SimpleNamespace(heads=heads, o_proj=torch.zeros(hidden, heads * 256))


def _bfloat(*shape, gen, scale=0.08):
    return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16)


def _dense_layer(gen, hidden=32, intermediate=48):
    return Hy41LayerWeights(
        layer=0,
        attention=_attn_weights_stub(32, hidden, gen),
        attn_hc=_ihc(gen, hidden),
        ffn_hc=_ihc(gen, hidden),
        input_layernorm=torch.ones(hidden).to(torch.bfloat16),
        post_attention_layernorm=torch.ones(hidden).to(torch.bfloat16),
        post_proj_norm=torch.ones(hidden).to(torch.bfloat16),
        mlp=Hy41DenseMLPWeights(
            gate=_bfloat(intermediate, hidden, gen=gen),
            up=_bfloat(intermediate, hidden, gen=gen),
            down=_bfloat(hidden, intermediate, gen=gen),
            post_fc2_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1.0).to(torch.bfloat16),
        ),
    )


def _moe_layer(gen, hidden=32, latent=16, intermediate=24, experts=6, top_k=2):
    return Hy41LayerWeights(
        layer=2,
        attention=_attn_weights_stub(32, hidden, gen),
        attn_hc=_ihc(gen, hidden),
        ffn_hc=_ihc(gen, hidden),
        input_layernorm=torch.ones(hidden).to(torch.bfloat16),
        post_attention_layernorm=torch.ones(hidden).to(torch.bfloat16),
        post_proj_norm=torch.ones(hidden).to(torch.bfloat16),
        mlp=Hy41MoEWeights(
            router_weight=_bfloat(experts, hidden, gen=gen),
            correction_bias=torch.randn(experts, generator=gen) * 0.1,
            pre_expert=_bfloat(latent, hidden, gen=gen),
            post_expert=_bfloat(hidden, latent, gen=gen),
            shared=(_bfloat(intermediate, hidden, gen=gen),
                    _bfloat(intermediate, hidden, gen=gen),
                    _bfloat(hidden, intermediate, gen=gen)),
            combine_output_norm=(torch.randn(hidden, generator=gen) * 0.1 + 1.0),
            experts={e: (_bfloat(intermediate, latent, gen=gen, scale=0.4),
                         _bfloat(intermediate, latent, gen=gen, scale=0.4),
                         _bfloat(latent, intermediate, gen=gen, scale=0.4))
                     for e in range(experts)},
            top_k=top_k,
            routed_scaling_factor=3.998,
            swiglu_limit=10.0,
        ),
    )


def _manual_attention_block(gates_fn, hc, streams, positions, attention_fn, norm_in, norm_out, eps=1e-5):
    flat = streams.flatten(1).float()
    mixes = flat @ hc.fn.t() * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
    pre = torch.sigmoid(mixes[:, :4] * hc.scale[0] + hc.base[:4]) + 1e-6
    post = 2.0 * torch.sigmoid(mixes[:, 4:] * hc.scale[1] + hc.base[4:]) + 1e-6
    collapsed = (pre[:, :, None] * streams.float()).sum(1).to(streams.dtype)
    normed = norm_in * (collapsed.float() * torch.rsqrt(collapsed.float().pow(2).mean(-1, keepdim=True) + eps)).to(collapsed.dtype)
    out = attention_fn(normed, positions)
    out = norm_out * (out.float() * torch.rsqrt(out.float().pow(2).mean(-1, keepdim=True) + eps)).to(out.dtype)
    return (post[:, :, None] * out.float()[:, None, :] + streams.float()).to(streams.dtype)


def test_attention_and_dense_ffn_blocks_match_manual_reference():
    gen = torch.Generator().manual_seed(101)
    hidden, rows = 32, 5
    weights = _dense_layer(gen, hidden)
    streams = (torch.randn(rows, 4, hidden, generator=gen) / 3).to(torch.bfloat16)
    positions = torch.arange(rows)

    def attention_fn(branch, pos):
        del pos
        return (branch.float() @ torch.randn(hidden, hidden, generator=torch.Generator().manual_seed(7))).to(branch.dtype)

    got = attention_block_reference(streams, positions, weights, attention_fn)
    expected = _manual_attention_block(None, weights.attn_hc, streams, positions, attention_fn,
                                       weights.input_layernorm, weights.post_proj_norm)
    torch.testing.assert_close(got, expected, rtol=0, atol=2.0 / 256)
    assert got.dtype == torch.bfloat16 and got.shape == streams.shape
    # Every stream was updated by its own post gate; no stream is left untouched.
    assert all(not torch.equal(got[:, s], streams[:, s]) for s in range(4))

    # Dense FFN block: unclamped SwiGLU MLP + post_fc2_norm, no residual clamp even for huge inputs.
    got_ffn = ffn_block_reference(streams * 30, weights)
    flat = (streams * 30).flatten(1).float()
    mixes = flat @ weights.ffn_hc.fn.t() * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
    pre = torch.sigmoid(mixes[:, :4] * weights.ffn_hc.scale[0] + weights.ffn_hc.base[:4]) + 1e-6
    post = 2.0 * torch.sigmoid(mixes[:, 4:] * weights.ffn_hc.scale[1] + weights.ffn_hc.base[4:]) + 1e-6
    collapsed = (pre[:, :, None] * (streams * 30).float()).sum(1).to(streams.dtype)
    normed = (collapsed.float() * torch.rsqrt(collapsed.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(collapsed.dtype)
    mlp_out = ((F.silu(normed.float() @ weights.mlp.gate.float().t())
                * (normed.float() @ weights.mlp.up.float().t())) @ weights.mlp.down.float().t())
    mlp_out = (mlp_out * torch.rsqrt(mlp_out.pow(2).mean(-1, keepdim=True) + 1e-5)
               * weights.mlp.post_fc2_norm.float()).to(torch.bfloat16)
    expected_ffn = (post[:, :, None] * mlp_out.float()[:, None, :] + (streams * 30).float()).to(torch.bfloat16)
    torch.testing.assert_close(got_ffn, expected_ffn, rtol=2.0 / 256, atol=0.01)
    assert got_ffn.float().abs().max() > 20.0  # nothing clamps the residual streams


def test_latent_moe_ffn_block_matches_reference_latent_moe():
    gen = torch.Generator().manual_seed(102)
    hidden, rows = 32, 4
    weights = _moe_layer(gen, hidden)
    streams = (torch.randn(rows, 4, hidden, generator=gen) / 3).to(torch.bfloat16)
    got = ffn_block_reference(streams, weights)
    m = weights.mlp
    flat = streams.flatten(1).float()
    mixes = flat @ weights.ffn_hc.fn.t() * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
    pre = torch.sigmoid(mixes[:, :4] * weights.ffn_hc.scale[0] + weights.ffn_hc.base[:4]) + 1e-6
    post = 2.0 * torch.sigmoid(mixes[:, 4:] * weights.ffn_hc.scale[1] + weights.ffn_hc.base[4:]) + 1e-6
    collapsed = (pre[:, :, None] * streams.float()).sum(1).to(streams.dtype)
    normed = (collapsed.float() * torch.rsqrt(collapsed.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(collapsed.dtype)
    expected_branch = ref.latent_moe(
        normed.float(), router_weight=m.router_weight.float(), correction_bias=m.correction_bias.float(),
        pre_expert=m.pre_expert.float(), post_expert=m.post_expert.float(),
        shared=tuple(t.float() for t in m.shared),
        experts={e: tuple(v.float() for v in entry) for e, entry in m.experts.items()},
        combine_output_norm=m.combine_output_norm.float(), top_k=m.top_k,
        routed_scaling_factor=m.routed_scaling_factor, limit=m.swiglu_limit)
    expected = (post[:, :, None] * expected_branch[:, None, :] + streams.float()).to(torch.bfloat16)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    # Routed experts clamp at 10 (gate upper only, up both sides); shared expert is unclamped.
    huge = torch.full((1, 2), 40.0)
    up = torch.full((1, 2), 40.0)
    torch.testing.assert_close(ref.swiglu_limit(huge, up, 10.0), F.silu(torch.full((1, 2), 10.0)) * 10.0)


def test_ihc_gate_collapse_and_history_helpers():
    gen = torch.Generator().manual_seed(103)
    hidden, rows = 24, 3
    hc = _ihc(gen, hidden)
    streams = (torch.randn(rows, 4, hidden, generator=gen) / 3).to(torch.bfloat16)
    gates = ref.ihc_gates(streams, hc.fn, hc.scale, hc.base)
    assert gates.shape == (rows, 8) and gates.dtype == torch.float32
    assert ((gates[:, :4] > 1e-6) & (gates[:, :4] < 1 + 1e-6)).all()
    assert ((gates[:, 4:] > 1e-6) & (gates[:, 4:] < 2 + 1e-6)).all()
    # One RMS scalar over all 4*hidden values (not per stream).
    flat = streams.flatten(1).float()
    mixes = flat @ hc.fn.t() * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
    expected_pre = torch.sigmoid(mixes[:, :4] * hc.scale[0] + hc.base[:4]) + 1e-6
    torch.testing.assert_close(gates[:, :4], expected_pre, rtol=0, atol=1e-6)
    collapsed = ref.ihc_collapse(streams, gates)
    torch.testing.assert_close(collapsed, (gates[:, :4, None] * streams.float()).sum(1).to(torch.bfloat16),
                               rtol=0, atol=1.0 / 128)
    combined, new_history = engram_history_inputs(torch.tensor([5, 6, 7]), torch.tensor([120002, 120002]))
    assert combined.tolist() == [120002, 120002, 5, 6, 7]
    assert new_history.tolist() == [6, 7]


def _synthetic_ngram_case():
    from hyperflare_recipes.components.ngram_embedding import PreparedNgramTable

    gen = torch.Generator().manual_seed(104)
    hidden = 16
    rows = 4
    table = torch.zeros((64, 25), dtype=torch.int16)
    bias = (torch.randn(16, 96, generator=gen) * 0.1).to(torch.float16)
    multipliers = torch.tensor([3, 5, 7], dtype=torch.int64)
    sizes = torch.full((16,), 4, dtype=torch.int64)
    offsets = torch.arange(16, dtype=torch.int64) * 4
    ngram = PreparedNgramTable(table, bias, multipliers, offsets, sizes, pad_id=9)
    weights = Hy41EngramWeights(
        table=ngram,
        key_proj=_bfloat(4 * hidden, 16 * ENGRAM_TABLE_HEAD_DIM, gen=gen),
        key_bias=_bfloat(4 * hidden, gen=gen),
        value_proj=_bfloat(hidden, 16 * ENGRAM_TABLE_HEAD_DIM, gen=gen),
        value_bias=_bfloat(hidden, gen=gen),
        head_norm=(torch.randn(16, 96, generator=gen) * 0.1 + 1.0).to(torch.float16),
        norm_key=(torch.randn(4, hidden, generator=gen) * 0.1 + 1.0).to(torch.float16),
        norm_query=(torch.randn(4, hidden, generator=gen) * 0.1 + 1.0).to(torch.float16),
        unified_pre_gamma=(torch.randn(hidden, generator=gen) * 0.1 + 1.0).to(torch.bfloat16),
        branch_scales=(torch.randn(4, hidden, generator=gen) * 0.05).to(torch.float16),
    )
    streams = (torch.randn(rows, 4, hidden, generator=gen) / 3).to(torch.bfloat16)

    # Engram-only: history path equals an explicit concatenated n-gram stream.
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    history = torch.tensor([9, 9], dtype=torch.int64)
    delta = engram_residual_torch(streams, ids, weights, history=history)
    combined = torch.cat((history, ids))
    lookup = ngram.lookup(combined).float()[2:]
    info = torch.finfo(torch.float8_e4m3fn)
    scale = lookup.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    rounded = (lookup / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).float() * scale
    heads = (rounded.view(rows, 16, 96)
             * torch.rsqrt(rounded.view(rows, 16, 96).pow(2).mean(-1, keepdim=True) + 1e-5)
             * weights.head_norm.float())
    concat = heads.reshape(rows, 16 * 96)
    value = F.linear(concat, weights.value_proj.float(), weights.value_bias.float())
    main_signal = weights.unified_pre_gamma.float() * value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + 1e-5)
    key_all = F.linear(concat, weights.key_proj.float(), weights.key_bias.float())
    gates = []
    for s in range(4):
        key = ref.rms_norm(key_all[:, s * hidden:(s + 1) * hidden], weights.norm_key[s].float(), 1e-5)
        query = ref.rms_norm(streams[:, s].float(), weights.norm_query[s].float(), 1e-5)
        dot = (key * query).sum(-1) * hidden ** -0.5
        gates.append(torch.sigmoid(dot.abs().clamp_min(1e-6).sqrt() * dot.sign()))
    gate_tensor = torch.stack(gates, dim=1)
    expected = (gate_tensor.unsqueeze(-1) * main_signal.unsqueeze(1)
                + weights.branch_scales.float().unsqueeze(0) * main_signal.unsqueeze(1)).to(streams.dtype)
    torch.testing.assert_close(delta, expected, rtol=0, atol=2.0 / 256)

    # position_mask zeroes masked rows and leaves others intact.
    mask = torch.tensor([True, False, True, True])
    masked = engram_residual_torch(streams, ids, weights, history=history, position_mask=mask)
    assert torch.count_nonzero(masked[1]) == 0
    torch.testing.assert_close(masked[[0, 2, 3]], expected[[0, 2, 3]], rtol=0, atol=2.0 / 256)
    added = engram_add_reference(streams, ids, weights, history=history)
    torch.testing.assert_close(added, streams + expected, rtol=0, atol=2.0 / 256)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="run through the Triton CPU interpreter")
def test_engram_residual_history_mask_and_formula():
    _synthetic_ngram_case()


def test_engram_residual_under_triton_cpu_interpreter():
    if os.environ.get("TRITON_INTERPRET") == "1":
        _synthetic_ngram_case()
        return
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--engram-case"], env=env,
                            text=True, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "HY41_CASE_OK" in result.stdout, "subprocess case did not execute: " + result.stdout + result.stderr


def test_full_layer_reference_composition():
    gen = torch.Generator().manual_seed(105)
    hidden, rows = 32, 4
    dense = _dense_layer(gen, hidden)
    moe = _moe_layer(gen, hidden)
    streams = (torch.randn(rows, 4, hidden, generator=gen) / 3).to(torch.bfloat16)
    positions = torch.arange(rows)
    calls = []

    def attention_fn(branch, pos):
        calls.append((branch.shape, pos.shape))
        return (branch.float() * 0.5).to(branch.dtype)

    out_dense = decoder_layer_reference(streams, positions, dense, attention_fn=attention_fn)
    expected_dense = ffn_block_reference(
        attention_block_reference(streams, positions, dense, attention_fn), dense)
    torch.testing.assert_close(out_dense, expected_dense, rtol=0, atol=0)
    assert calls and calls[0] == ((rows, hidden), (rows,))
    assert out_dense.shape == streams.shape and out_dense.dtype == torch.bfloat16

    out_moe = decoder_layer_reference(streams, positions, moe, attention_fn=attention_fn)
    expected_moe = ffn_block_reference(
        attention_block_reference(streams, positions, moe, attention_fn), moe)
    torch.testing.assert_close(out_moe, expected_moe, rtol=0, atol=0)
    assert bool(torch.isfinite(out_moe).all())

    # Engram layers require input_ids and reject them on non-Engram layers.
    with pytest.raises(ValueError, match="Engram"):
        decoder_layer_reference(streams, positions, moe, attention_fn=attention_fn, input_ids=torch.zeros(rows, dtype=torch.int64))


def test_layer_weight_validation_rejects_bad_geometry():
    gen = torch.Generator().manual_seed(106)
    weights = _dense_layer(gen, 32)
    weights.validate()
    bad = Hy41LayerWeights(**{**weights.__dict__, "input_layernorm": torch.ones(16).to(torch.bfloat16)})
    with pytest.raises(ValueError, match="input_layernorm"):
        bad.validate()
    bad_hc = Hy41LayerWeights(**{**weights.__dict__, "attn_hc": Hy41IHCWeights(
        torch.zeros(8, 64), torch.zeros(2), torch.zeros(8))})
    with pytest.raises(ValueError, match="attn_hc fn"):
        bad_hc.validate()
    with pytest.raises(ValueError, match="layer 0 must use the dense MLP"):
        Hy41LayerWeights(**{**weights.__dict__, "mlp": _moe_layer(gen, 32).mlp}).validate()
    with pytest.raises(ValueError, match="LatentMoE"):
        Hy41LayerWeights(**{**_moe_layer(gen, 32).__dict__, "layer": 1, "mlp": weights.mlp}).validate()
    with pytest.raises(ValueError, match="Engram"):
        Hy41LayerWeights(**{**_moe_layer(gen, 32).__dict__, "layer": 1}).validate()
    with pytest.raises(TypeError, match="FP32"):
        Hy41IHCWeights(torch.zeros(8, 128).half(), torch.zeros(2), torch.zeros(8))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--engram-case":
    _synthetic_ngram_case()
    print("HY41_CASE_OK", flush=True)
