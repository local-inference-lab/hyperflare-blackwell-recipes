# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, validation, and subspace-projection tests for recipe steering sidecars."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, RotaryBatchInputs
from hyperflare_recipes.components.steering import (
    bind_steering_contract,
    gather_token_steering_scale,
    project_subspace_steering,
)
from hyperflare_recipes.recipes.deepseek41 import contract as ds_contract
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer as DeepSeekPreparedLayer
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.steering import (
    SteeringSidecar as DeepSeekSteeringSidecar,
    steer_attention as ds_steer_attention,
    steer_shared_expert as ds_steer_shared,
)
from hyperflare_recipes.recipes.qwen38 import contract as qw_contract
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs as QwenDecoderInputs
from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters, Qwen4Parameters
from hyperflare_recipes.recipes.qwen38.steering import (
    SUBSPACE_RANK as QW_RANK,
    SteeringSidecar as QwenSteeringSidecar,
    steer_attention as qw_steer_attention,
)

DS_HIDDEN = 5120
QW_HIDDEN = 2560

EXPECTED_TEXT_FORWARD_KINDS = (
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
)
EXPECTED_NON_STEERED_KINDS = ("init", "restore", "snapshot", "vision")


def _write_deepseek_sidecar(
    path: Path,
    *,
    layers: range = range(4, 37),
    bad_norm: bool = False,
    nonpos_alpha: bool = False,
) -> Path:
    g = torch.Generator().manual_seed(2026)
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        vec = torch.randn((DS_HIDDEN,), generator=g, dtype=torch.float32)
        vec = (vec / vec.norm()).to(torch.bfloat16)
        vec = (vec.float() / vec.float().norm()).to(torch.bfloat16)
        if bad_norm and layer == layers[0]:
            vec = vec * 2.0
        gain = torch.ones((DS_HIDDEN,), dtype=torch.bfloat16) + 0.02 * torch.randn(
            (DS_HIDDEN,), generator=g, dtype=torch.bfloat16
        )
        alpha = 0.0 if (nonpos_alpha and layer == layers[-1]) else (0.65 + 0.005 * layer)
        tensors[f"layers.{layer}.alpha"] = torch.tensor(alpha, dtype=torch.float32)
        tensors[f"layers.{layer}.direction"] = vec
        tensors[f"layers.{layer}.attn_row_gain"] = gain
    save_file(tensors, str(path))
    return path


def _write_qwen_sidecar(
    path: Path,
    *,
    num_layers: int = 48,
    bad_ortho: bool = False,
    neg_strength: bool = False,
    all_zero: bool = False,
    zero_basis_with_pos_strength: bool = False,
) -> Path:
    g = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(num_layers):
        raw = torch.randn((QW_RANK, QW_HIDDEN), generator=g, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw.t(), mode="reduced")
        basis = q.t().contiguous()
        if bad_ortho and layer == 5:
            basis[1] = basis[0]
        if zero_basis_with_pos_strength and layer == 2:
            basis.zero_()
        if all_zero:
            strength = 0.0
        elif neg_strength and layer == 3:
            strength = -0.5
        else:
            strength = 0.0 if layer == 0 else (0.15 + 0.01 * layer)
        tensors[f"layers.{layer}.strength"] = torch.tensor(strength, dtype=torch.float32)
        tensors[f"layers.{layer}.basis"] = basis
    save_file(tensors, str(path))
    return path


def test_paged_batch_and_decoder_suffix_padding_and_live_scales() -> None:
    dev = torch.device("cpu")
    b_off = BatchInputs.allocate(16, 4, dev, capacity=4, steering=False)
    assert "steering_scales" not in b_off.buffers()
    r_off = RotaryBatchInputs.allocate(16, 4, dev, capacity=4)
    assert "prefill_positions" in r_off.buffers()
    assert "steering_scales" not in r_off.buffers()

    b_on = BatchInputs.allocate(16, 4, dev, capacity=4, steering=True)
    assert b_on.buffers()["steering_scales"].shape == (4,)
    assert b_on.buffers()["steering_scales"].dtype == torch.float32

    meta = Metadata.allocate(8, 2, 4, dev, steering=True)
    assert meta.steering_scale is not None and meta.steering_scale.shape == (8, 1)
    starts = torch.tensor([0, 10], dtype=torch.int64)
    lengths = torch.tensor([3, 2], dtype=torch.int32)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    pages = torch.zeros((2, 4), dtype=torch.int32)
    tokens = torch.arange(6, dtype=torch.int64).view(2, 3)
    scales = torch.tensor([0.25, 0.75], dtype=torch.float32)
    meta.set(starts, lengths, state_rows, pages, tokens, torch.tensor([2], dtype=torch.int32), steering_scales=scales)
    expected = torch.tensor([0.25, 0.25, 0.25, 0.75, 0.75, 0.0, 0.0, 0.0], dtype=torch.float32)
    assert torch.equal(meta.steering_scale.squeeze(1), expected)

    packed = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, torch.tensor([2], dtype=torch.int32),
        token_capacity=8, steering_scales=scales,
    )
    assert packed.steering_scale is not None
    assert torch.equal(packed.steering_scale.squeeze(1), expected)

    # Full suffix window (10 live tokens > window 8): all 8 suffix positions carry the request scale.
    prefill_full = Metadata.allocate(16, 1, 4, dev, steering=True)
    prefill_full.set(
        torch.tensor([0]), torch.tensor([10], dtype=torch.int32), torch.tensor([1]),
        torch.zeros((1, 4), dtype=torch.int32), torch.arange(10, dtype=torch.int64).view(1, 10),
        torch.tensor([1], dtype=torch.int32), steering_scales=torch.tensor([0.5], dtype=torch.float32),
    )
    suffix_full = PreparedDecoderSuffix(prefill_full, window=8).begin(prefill_full)
    assert suffix_full.metadata.steering_scale is not None
    assert torch.equal(suffix_full.metadata.steering_scale.squeeze(1), torch.full((8,), 0.5, dtype=torch.float32))

    # Partial suffix window (5 live tokens < window 8): positions 0..4 carry 0.5 and padded positions 5..7 are 0.0.
    prefill_short = Metadata.allocate(16, 1, 4, dev, steering=True)
    prefill_short.set(
        torch.tensor([0]), torch.tensor([5], dtype=torch.int32), torch.tensor([1]),
        torch.zeros((1, 4), dtype=torch.int32), torch.arange(5, dtype=torch.int64).view(1, 5),
        torch.tensor([1], dtype=torch.int32), steering_scales=torch.tensor([0.5], dtype=torch.float32),
    )
    suffix_short = PreparedDecoderSuffix(prefill_short, window=8).begin(prefill_short)
    assert suffix_short.metadata.steering_scale is not None
    assert torch.equal(
        suffix_short.metadata.steering_scale.squeeze(1),
        torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0], dtype=torch.float32),
    )


def test_deepseek41_sidecar_validation_layer_scale_guard_and_partial_sum_linearity(tmp_path: Path) -> None:
    syn = _write_deepseek_sidecar(tmp_path / "ds_ok.safetensors", layers=range(4, 12))
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=DS_HIDDEN)
    assert set(sc.layers) == set(range(4, 12))

    bad_key_path = tmp_path / "bad_key.safetensors"
    save_file({"unexpected.tensor": torch.zeros(4)}, str(bad_key_path))
    with pytest.raises(ValueError, match="unexpected DeepSeek V4.1 steering sidecar tensor key"):
        DeepSeekSteeringSidecar.load(bad_key_path, torch.device("cpu"), hidden_size=DS_HIDDEN)
    with pytest.raises(ValueError, match="non-unit-norm"):
        DeepSeekSteeringSidecar.load(_write_deepseek_sidecar(tmp_path / "bad_n.safetensors", bad_norm=True), torch.device("cpu"), hidden_size=DS_HIDDEN)
    with pytest.raises(ValueError, match="non-positive-alpha"):
        DeepSeekSteeringSidecar.load(_write_deepseek_sidecar(tmp_path / "bad_a.safetensors", nonpos_alpha=True), torch.device("cpu"), hidden_size=DS_HIDDEN)
    layer = sc.layers[6]
    # Execute PreparedLayer.__call__ up to the steering scale check when metadata omits steering_scale.
    stub_layer = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        pipelined_ffn=False,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        split_mhc=False,
        attention_hc=lambda res, pre_mix=None: (res, res, res, res),
        attention=lambda norm, meta, sel, indices=None, window_cache=None: (norm, (), sel),
        has_image_mask=False,
        steering=layer,
    )
    with pytest.raises(ValueError, match="requires per-token scale"):
        DeepSeekPreparedLayer.__call__(
            stub_layer,
            (torch.zeros((2, DS_HIDDEN), dtype=torch.bfloat16),),
            torch.zeros((2, 4), dtype=torch.float32),
            SimpleNamespace(steering_scale=None),
            None,
            None,
            boundary=((torch.zeros((2, DS_HIDDEN)),) * 4, torch.zeros((2, 4))),
        )
    g = torch.Generator().manual_seed(42)
    attn_out = torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    scales = torch.tensor([-0.0, 0.0, 0.5, 1.0], dtype=torch.float32)
    ts = gather_token_steering_scale(scales, torch.tensor([0, 1, 2, 3], dtype=torch.int32))
    original_attn = attn_out.clone()
    steered_attn = ds_steer_attention(attn_out, layer, ts)
    assert steered_attn is not attn_out
    assert torch.equal(attn_out.view(torch.uint16), original_attn.view(torch.uint16))
    assert torch.equal(steered_attn[0].view(torch.uint16), attn_out[0].view(torch.uint16))
    assert torch.equal(steered_attn[1].view(torch.uint16), attn_out[1].view(torch.uint16))
    assert not torch.equal(steered_attn[3].view(torch.uint16), attn_out[3].view(torch.uint16))

    # Compare projection before and after summing four FP32 partials within floating-point tolerance.
    partials_fp32 = [torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.float32) for _ in range(4)]
    sum_then_steer = ds_steer_shared(sum(partials_fp32), layer, ts)
    steer_then_sum = sum(ds_steer_shared(p_r, layer, ts) for p_r in partials_fp32)
    assert torch.allclose(sum_then_steer, steer_then_sum, atol=1e-4, rtol=1e-4)

    ctx = ParameterContext(gpus=(), world_size=4, checkpoint=None, root=None)
    DeepSeek41Parameters(steering_sidecar=str(syn)).validate(ctx)
    DeepSeek41Parameters(steering_sidecar=str(syn), row_shard_prefill=True).validate(ctx)
    DeepSeek41Parameters(steering_sidecar=str(syn), row_shard_prefill=True, row_shard_attention=True).validate(ctx)
    with pytest.raises(UsageError, match="does not exist"):
        DeepSeek41Parameters(steering_sidecar=str(tmp_path / "nope.safetensors")).validate(ctx)


def test_deepseek41_row_shard_dma_roce_and_ffn_gathered_steering(tmp_path: Path) -> None:
    syn = _write_deepseek_sidecar(tmp_path / "ds_rs.safetensors", layers=range(4, 8))
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=DS_HIDDEN)
    layer = sc.layers[6]
    g = torch.Generator().manual_seed(777)

    # 1. _run_ffn_gathered must bypass supports_residual when steering is active so routed output is untouched.
    tokens = 8
    half = 4
    s_tok = 2
    routed_fixed = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    shared_fixed = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    ts_half = torch.tensor([[0.0], [0.5], [1.0], [0.0]], dtype=torch.float32)

    class _ResidualShared:
        supports_residual = True

        def __init__(self, out: torch.Tensor) -> None:
            self.out = out
            self.saw_residual = False

        def __call__(self, x: torch.Tensor, *, encoded_bases=None, residual=None) -> torch.Tensor:
            if residual is not None:
                self.saw_residual = True
                return self.out + residual
            return self.out.clone()

    shared_mock = _ResidualShared(shared_fixed)
    ffn_stub = SimpleNamespace(
        steering=layer,
        ffn_packed_gather=False,
        ffn_quantizer_plan=None,
        experts=lambda vals, rids, rw, **kw: routed_fixed,
        shared=shared_mock,
    )
    meta_packed = torch.zeros((half, 8), dtype=torch.bfloat16)
    vals_bf16 = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires per-token scale"):
        DeepSeekPreparedLayer._run_ffn_gathered(ffn_stub, vals_bf16, meta_packed, token_scale=None)
    out_steered, _ = DeepSeekPreparedLayer._run_ffn_gathered(ffn_stub, vals_bf16, meta_packed, token_scale=ts_half)
    assert not shared_mock.saw_residual
    expected_partial = routed_fixed + ds_steer_shared(shared_fixed, layer, ts_half)
    assert torch.equal(out_steered.view(torch.uint16), expected_partial.view(torch.uint16))

    # 2. _run_row_shard_dma (row_shard_attention=True & False): verify real gather_token_steering_scale
    #    with distinct per-request scales and a mixed live/padded trailing B shard (row 6 live, row 7 padded -> 0.0).
    req_scales = torch.tensor([0.25, 1.0, 0.5], dtype=torch.float32)
    tok_reqs = torch.tensor([0, 1, 2, 0, 1, 2, 1, 2], dtype=torch.int32)
    tok_pos = torch.tensor([0, 1, 0, 2, 3, 4, 5, -1], dtype=torch.int32)
    ts_full = gather_token_steering_scale(req_scales, tok_reqs, tok_pos >= 0)
    assert ts_full[6].item() == 1.0
    assert ts_full[7].item() == 0.0
    rank = 1
    shard_rows_a = torch.arange(rank * s_tok, (rank + 1) * s_tok, dtype=torch.int64)
    shard_rows_b = torch.arange(half + rank * s_tok, half + (rank + 1) * s_tok, dtype=torch.int64)
    raw_att_a = torch.randn((s_tok, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_att_b = torch.randn((s_tok, DS_HIDDEN), generator=g, dtype=torch.bfloat16)

    for use_row_shard_attn in (True, False):
        seen_ffn_hc_att: list[torch.Tensor] = []
        seen_ffn_scales: list[torch.Tensor] = []

        class _MockCR:
            def __init__(self, out: torch.Tensor) -> None:
                self._out = out

            def start(self, x, *, dependencies=(), copy_input=False, anchors=()):
                return SimpleNamespace(output=self._out)

            def finish(self, pending, dep):
                return pending.output

        def _ffn_hc(att, res, post, comb, *, pre_mix=None, pre_out=None):
            seen_ffn_hc_att.append(att)
            return res, post, comb, att

        def _run_ffn_gathered(vals, meta, *, token_scale=None):
            seen_ffn_scales.append(token_scale)
            return torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16), None

        attn_obj = SimpleNamespace(
            mode="decode",
            init_window_cache=lambda meta, dev: None,
            run_shard_qkv_q=lambda norm, **kw: (norm, norm, None),
            run_shard_mla_wo=lambda q, wv, *a, half_idx=0, **kw: (raw_att_a if half_idx == 0 else raw_att_b).clone(),
            run_half=lambda src, *a, half_idx=0, **kw: raw_att_a if half_idx == 0 else raw_att_b,
        )
        dma_stub = SimpleNamespace(
            shard_tokens=s_tok,
            half_tokens=half,
            steering=layer,
            incoming_post=None,
            engram=None,
            has_image_mask=False,
            shard_rows_a=shard_rows_a,
            shard_rows_b=shard_rows_b,
            shard_offset_a=torch.tensor([rank * s_tok], dtype=torch.int32),
            shard_offset_b=torch.tensor([half + rank * s_tok], dtype=torch.int32),
            ffn_packed_gather=True,
            row_shard_attention=use_row_shard_attn,
            pipelined_attn="full",
            pipelined_attn_hc=False,
            p2p_kv_gather=False,
            defer_mlp_b=False,
            post=None,
            attention_hc=lambda src, *, pre_mix=None, pre_out=None: (src, src, src, src),
            _prepare_attn_shard=lambda x: x,
            _unpack_attn_gathered=lambda x: (x, None),
            attention=attn_obj,
            cr_kv_gather_0=_MockCR(torch.zeros((half, 512), dtype=torch.bfloat16)),
            cr_kv_gather_1=_MockCR(torch.zeros((half, 512), dtype=torch.bfloat16)),
            cr_attn_gather_0=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_attn_gather_1=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_att_0=_MockCR(raw_att_a),
            cr_att_1=_MockCR(raw_att_b),
            ffn_hc=_ffn_hc,
            _prepare_ffn_shard=lambda norm, mask, valid: norm,
            cr_ffn_packed_0=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_ffn_packed_1=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            _run_ffn_gathered=_run_ffn_gathered,
            cr_mlp_0=_MockCR(torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_mlp_1=_MockCR(torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
        )
        meta_missing = SimpleNamespace(steering_scale=None, live_counts=torch.tensor([tokens], dtype=torch.int32))
        with pytest.raises(ValueError, match="requires per-token scale"):
            DeepSeekPreparedLayer._run_row_shard_dma(
                dma_stub,
                (torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16), torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
                (torch.zeros((s_tok, 4), dtype=torch.float32), torch.zeros((s_tok, 4), dtype=torch.float32)),
                meta_missing, None, None,
            )
        meta_ok = SimpleNamespace(steering_scale=ts_full, live_counts=torch.tensor([tokens], dtype=torch.int32))
        DeepSeekPreparedLayer._run_row_shard_dma(
            dma_stub,
            (torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16), torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
            (torch.zeros((s_tok, 4), dtype=torch.float32), torch.zeros((s_tok, 4), dtype=torch.float32)),
            meta_ok, None, None,
        )
        assert len(seen_ffn_hc_att) == 2
        assert torch.equal(
            seen_ffn_hc_att[0].view(torch.uint16),
            ds_steer_attention(raw_att_a, layer, ts_full[shard_rows_a]).view(torch.uint16),
        )
        assert torch.equal(
            seen_ffn_hc_att[1].view(torch.uint16),
            ds_steer_attention(raw_att_b, layer, ts_full[shard_rows_b]).view(torch.uint16),
        )
        # Rank 1's B shard covers global row 6 (live, scale 1.0) and row 7 (padded, token_positions == -1 -> 0.0).
        assert not torch.equal(seen_ffn_hc_att[1][0].view(torch.uint16), raw_att_b[0].view(torch.uint16))
        assert torch.equal(seen_ffn_hc_att[1][1].view(torch.uint16), raw_att_b[1].view(torch.uint16))
        assert len(seen_ffn_scales) == 2
        assert torch.equal(seen_ffn_scales[0], ts_full[:half])
        assert torch.equal(seen_ffn_scales[1], ts_full[half:])

    # 3. _run_row_shard_roce (row_shard_attn=True & False): verify shard_rows attention & real 2-shard
    #    gathered FFN multiplication with full token_scale.
    roce_rows = torch.arange(2, 6, dtype=torch.int64)
    raw_roce_att = torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    roce_routed = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    roce_shared = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    for use_roce_attn in (True, False):
        seen_roce_att: list[torch.Tensor] = []
        seen_roce_mlp_in: list[torch.Tensor] = []
        roce_shared_mock = _ResidualShared(roce_shared)
        roce_stub = SimpleNamespace(
            shard_tokens=4,
            steering=layer,
            engram=None,
            row_shard_attn=use_roce_attn,
            has_image_mask=False,
            shard_rows=roce_rows,
            shard_offset=torch.tensor([2], dtype=torch.int32),
            post=None,
            ffn_packed_gather=False,
            ffn_quantizer_plan=None,
            ffn_shared_encoded=False,
            routed_meta=None,
            experts=lambda vals, *a, **kw: roce_routed,
            shared=roce_shared_mock,
            attention_hc=lambda src, *, pre_mix=None, pre_out=None: (src, src, src, src),
            attn_gather=lambda x: x,
            attention=lambda norm, *a, **kw: (raw_roce_att.clone(), (), None),
            attention_reduce=lambda x: x,
            ffn_hc=lambda att, r, p, c, *, pre_mix=None, pre_out=None: (seen_roce_att.append(att) or (r, p, c, att)),
            _prepare_ffn_shard=lambda norm, mask, valid: (norm, norm),
            ffn_vals_gather=lambda x: torch.cat([x, x], dim=0),
            ffn_meta_gather=lambda x: torch.cat([x, x], dim=0),
            mlp_reduce=lambda x: (seen_roce_mlp_in.append(x) or x[:4]),
        )
        roce_stub._run_ffn_gathered = lambda vf, mf, *, token_scale=None, _s=roce_stub: DeepSeekPreparedLayer._run_ffn_gathered(
            _s, vf, mf, token_scale=token_scale
        )
        meta_roce = SimpleNamespace(steering_scale=ts_full, live_counts=torch.tensor([tokens], dtype=torch.int32))
        DeepSeekPreparedLayer._run_row_shard_roce(
            roce_stub,
            (torch.zeros((4, DS_HIDDEN), dtype=torch.bfloat16),),
            torch.zeros((4, 4), dtype=torch.float32),
            meta_roce, None, None,
        )
        assert len(seen_roce_att) == 1
        assert torch.equal(
            seen_roce_att[0].view(torch.uint16),
            ds_steer_attention(raw_roce_att, layer, ts_full[roce_rows]).view(torch.uint16),
        )
        assert not roce_shared_mock.saw_residual
        assert len(seen_roce_mlp_in) == 1
        expected_roce_mlp = roce_routed + ds_steer_shared(roce_shared, layer, ts_full)
        assert torch.equal(seen_roce_mlp_in[0].view(torch.uint16), expected_roce_mlp.view(torch.uint16))
        # Live row 6 differs from unsteered partial; trailing padded row 7 preserves unsteered bits identically.
        assert not torch.equal(seen_roce_mlp_in[0][6].view(torch.uint16), (roce_routed + roce_shared)[6].view(torch.uint16))
        assert torch.equal(seen_roce_mlp_in[0][7:].view(torch.uint16), (roce_routed + roce_shared)[7:].view(torch.uint16))


def test_qwen38_sidecar_validation_nonzero_basis_and_rank2_projection(tmp_path: Path) -> None:
    syn = _write_qwen_sidecar(tmp_path / "qw_ok.safetensors")
    sc = QwenSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=QW_HIDDEN)
    assert len(sc.layers) == 48
    assert sc.layers[0].strength == 0.0

    with pytest.raises(ValueError, match="orthogonal"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "bad_o.safetensors", bad_ortho=True), torch.device("cpu"), hidden_size=QW_HIDDEN)
    with pytest.raises(ValueError, match="negative-strength"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "bad_s.safetensors", neg_strength=True), torch.device("cpu"), hidden_size=QW_HIDDEN)
    with pytest.raises(ValueError, match="at least one positive-strength"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "zero.safetensors", all_zero=True), torch.device("cpu"), hidden_size=QW_HIDDEN)
    with pytest.raises(ValueError, match="all-zero basis"):
        QwenSteeringSidecar.load(
            _write_qwen_sidecar(tmp_path / "zero_basis.safetensors", zero_basis_with_pos_strength=True),
            torch.device("cpu"),
            hidden_size=QW_HIDDEN,
        )

    layer = sc.layers[7]
    scales = torch.tensor([-0.0, 1.0, 0.0, 0.5], dtype=torch.float32)
    req_ids = torch.tensor([0, 3, -1, 99, 1, 1], dtype=torch.int32)
    query_pos = torch.tensor([0, 5, -1, -1, 2, -1], dtype=torch.int32)
    ts = gather_token_steering_scale(scales, req_ids, query_pos >= 0)
    # Last token has req_ids==1 (scale 1.0) but query_pos==-1 (padded), so its scale is masked to 0.0.
    assert torch.equal(ts.squeeze(1), torch.tensor([0.0, 0.5, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32))

    g = torch.Generator().manual_seed(99)
    replicated_out = torch.randn((6, QW_HIDDEN), generator=g, dtype=torch.bfloat16)
    original_out = replicated_out.clone()
    out = qw_steer_attention(replicated_out, layer, ts)
    assert out is not replicated_out
    assert torch.equal(replicated_out.view(torch.uint16), original_out.view(torch.uint16))
    for r in (0, 2, 3, 5):
        assert torch.equal(out[r].view(torch.uint16), replicated_out[r].view(torch.uint16))

    q = layer.basis
    p_mat = torch.eye(QW_HIDDEN, dtype=torch.float32) - layer.strength * (q.t() @ q)
    out_fp32 = project_subspace_steering(replicated_out.float(), q, layer.strength, ts)
    assert torch.allclose(out_fp32[4], replicated_out[4].float() @ p_mat.t(), atol=1e-5, rtol=1e-5)

    ctx = ParameterContext(gpus=(), world_size=4, checkpoint=None, root=None)
    Qwen38Parameters(steering_sidecar=str(syn)).validate(ctx)
    with pytest.raises(UsageError, match="cannot accompany --shard-hyperconnections"):
        Qwen38Parameters(steering_sidecar=str(syn), shard_hyperconnections=True).validate(ctx)


@pytest.mark.parametrize("hidden", [QW_HIDDEN, 2048])
@pytest.mark.parametrize("metadata", [
    None,
    {"schema_version": "1"},
    {"format": "flare-runtime-steering-v1"},
    {"format": "warmind-qwen4-duo-steering-sidecar", "model": "Qwen4-35B-A3B"},
])
def test_qwen_v1_preserves_uncapped_scalar_strength(tmp_path, hidden, metadata):
    path = tmp_path / "legacy.safetensors"
    basis = torch.zeros(2, hidden, dtype=torch.bfloat16)
    basis[0, 0] = 1
    save_file({"layers.0.basis": basis, "layers.0.strength": torch.tensor(3.25)}, path, metadata=metadata)
    layer = QwenSteeringSidecar.load(path, torch.device("cpu"), hidden_size=hidden).layers[0]
    output = torch.ones(1, hidden)
    expected = output.clone()
    expected[0, 0] = -2.25
    assert torch.equal(qw_steer_attention(output, layer, torch.ones(1, 1)), expected)


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("hidden", [QW_HIDDEN, 2048])
@pytest.mark.parametrize("oblique", [False, True])
def test_qwen_v2_projection_and_rebuild_views(tmp_path, rank, hidden, oblique):
    from ignition.preparation.rebuild_manifest import declared_views
    from hyperflare_recipes.recipes.qwen38.bootstrap import _rebuild_weights
    from hyperflare_recipes.recipes.qwen38.decoder import ModelWeights

    basis = torch.eye(rank, hidden, dtype=torch.bfloat16)
    strength = torch.tensor([2.0, 0.25, 0.0])[:rank] if oblique else torch.tensor(2.0)
    tensors = {"layers.3.basis": basis, "layers.3.strength": strength}
    read = basis.roll(3, dims=1) * 3 if oblique else basis
    if oblique:
        tensors["layers.3.read_basis"] = read
    path = tmp_path / "directions.safetensors"
    save_file(tensors, path, metadata={"schema_version": "2", "read_site": "post_o_proj"})
    sidecar = QwenSteeringSidecar.load(path, torch.device("cpu"), hidden_size=hidden, layer_count=4)
    assert sidecar.sha256 == hashlib.sha256(path.read_bytes()).digest()
    layer = sidecar.layers[3]
    output = torch.arange(3 * hidden, dtype=torch.float32).view(3, hidden)
    output[0, 0] = -0.0
    output[0, 1].view(torch.int32).fill_(0x7FC01234)
    original = output.clone()
    scales = torch.tensor([[0.0], [0.5], [1.0]])
    expected = original.clone()
    expected[1:] -= ((original[1:] @ read.float().T) * (strength * scales[1:])) @ basis.float()
    actual = qw_steer_attention(output, layer, scales)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(output.view(torch.int32), original.view(torch.int32))

    tree = torch.nn.Module()
    tree.model = torch.nn.Module()
    tree.model.language_model = torch.nn.Module()
    tree.model.language_model.embed_tokens = tree.model.language_model.hyper_connection_mixer = None
    tree.lm_head = None
    head = torch.ones(1)
    weights = ModelWeights(tree, (), None, 0, steering=sidecar, lm_head=head)
    views = [(name, tensor) for name, _, tensor, _, _ in declared_views(_rebuild_weights(weights, None, None, head))]
    expected_views = {"weights.lm_head": head, "weights.steering.layers[3].basis": layer.basis}
    if oblique:
        expected_views["weights.steering.layers[3].read_basis"] = layer.read_basis
        expected_views["weights.steering.layers[3].strength"] = layer.strength
    assert sorted(name for name, _ in views) == sorted(expected_views)
    for name, tensor in views:
        assert tensor is expected_views[name]
        assert tensor.dtype == torch.float32


@pytest.mark.parametrize("metadata,rank,strength,read_shape,error", [
    ({"schema_version": "2"}, 2, 2.01, None, "at most 2.0"),
    ({"format": "flare-runtime-steering-v2"}, 2, 2.01, None, "at most 2.0"),
    ({}, 1, 2.01, None, "at most 2.0"),
    ({}, 2, 2.01, (2, 8), "at most 2.0"),
    ({}, 3, [1.0, 2.01, 1.0], None, "at most 2.0"),
    ({}, 2, [0.5], None, "strength"),
    ({}, 2, [0.5, float("nan")], None, "strength"),
    ({}, 0, 1.0, None, "rank"),
    ({}, 4, 1.0, None, "rank"),
    ({}, 2, 1.0, (2, 7), "read_basis"),
    ({}, 2, 1.0, (1, 8), "read_basis"),
    ({"read_site": "pre_o_proj"}, 2, 1.0, None, "pre_o_proj"),
    ({"schema_version": "2", "read_site": "pre_o_proj"}, 3, 1.0, (3, 8), "pre_o_proj"),
    ({"schema_version": "1"}, 2, [1.0, 1.0], None, "schema v1"),
    ({"format": "warmind-qwen4-duo-steering-sidecar"}, 2, [1.0, 1.0], None, "steering format"),
    ({"format": "warmind-qwen4-duo-steering-sidecar"}, 2, 1.0, (2, 8), "steering format"),
    ({"format": "flare-runtime-steering-v99"}, 2, 1.0, None, "steering format"),
])
def test_qwen_sidecar_rejects_invalid_directions(tmp_path, metadata, rank, strength, read_shape, error):
    path = tmp_path / "invalid.safetensors"
    tensors = {"layers.0.basis": torch.eye(rank, 8), "layers.0.strength": torch.tensor(strength)}
    if read_shape is not None:
        tensors["layers.0.read_basis"] = torch.ones(read_shape)
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match=error):
        QwenSteeringSidecar.load(path, torch.device("cpu"), hidden_size=8)


@pytest.mark.parametrize("parameters", [Qwen38Parameters, Qwen4Parameters])
def test_qwen_weight_reuse_tracks_sidecar_content(tmp_path, parameters):
    path = tmp_path / "profile.safetensors"
    params = parameters(steering_sidecar=str(path))
    tensors = {"layers.0.basis": torch.eye(2, 8), "layers.0.strength": torch.tensor(3.0)}
    save_file(tensors, path)

    def target_weights():
        return {key: value for key, scope, value in params.manifest_parameters(ParameterContext())
                if scope is ParameterScope.TARGET_WEIGHT}

    first = target_weights()
    tensors.update({"layers.1.basis": torch.eye(1, 8), "layers.1.strength": torch.tensor(1.0)})
    save_file(tensors, path)
    with pytest.raises(ValueError, match="at most 2.0"):
        QwenSteeringSidecar.load(path, torch.device("cpu"), hidden_size=8)
    tensors["layers.0.strength"] = torch.tensor(2.0)
    save_file(tensors, path)
    second = target_weights()
    assert first != second
    loaded = QwenSteeringSidecar.load(path, torch.device("cpu"), hidden_size=8)
    assert second["qwen38.steering_sidecar_sha256"] == loaded.sha256.hex()
    path.unlink()
    with pytest.raises(UsageError, match="--steering-sidecar"):
        target_weights()


def _build_deepseek_bootstrap_signatures(steering: bool) -> tuple[dict[str, SimpleNamespace], dict[str, torch.Tensor]]:
    """Construct hand-built signatures mirroring the field lists in `deepseek41/bootstrap.py`."""
    dev = torch.device("cpu")
    inp = BatchInputs.allocate(64, 8, dev, capacity=4, steering=steering)
    buffers = dict(inp.buffers())
    buffers["state_pool"] = torch.zeros((8, 64), dtype=torch.uint8)
    buffers["request_pending_token"] = torch.zeros((4, 8), dtype=torch.uint8)
    buffers["cache.layer0.kv"] = torch.zeros((4, 16), dtype=torch.uint8)
    buffers["vision_patches"] = torch.zeros((256, 64), dtype=torch.float32)

    forward_inputs = (*inp.buffers(), "sampling_grammar_mask")
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    resume_inputs = (*row_inputs, "steering_scales", "sampling_grammar_mask") if steering else (*row_inputs, "sampling_grammar_mask")
    maintenance_base = tuple(c.text_inputs("init").keys())

    sigs: dict[str, SimpleNamespace] = {}
    for k in ("prefill", "terminal_prefill", "scored_prefill", "decode", "speculative", "mixed"):
        sigs[f"ds_{k}"] = SimpleNamespace(
            name=f"ds_{k}", kind=k, batch_size=4, token_count=64,
            token_capacity=6, speculation_enabled=True,
            inputs=forward_inputs, outputs=(),
        )
    sigs["ds_resume"] = SimpleNamespace(
        name="ds_resume", kind="resume", batch_size=4, token_count=1,
        token_capacity=1, speculation_enabled=False,
        inputs=resume_inputs, outputs=(),
    )
    for k in ("init", "restore", "snapshot"):
        fields = row_inputs if k == "snapshot" else maintenance_base
        sigs[f"ds_{k}"] = SimpleNamespace(
            name=f"ds_{k}", kind=k, batch_size=4, token_count=1,
            token_capacity=1, speculation_enabled=False,
            inputs=(*fields, "page_tables"), outputs=(),
        )
    sigs["ds_vision"] = SimpleNamespace(
        name="ds_vision", kind="vision", batch_size=1, token_count=256,
        token_capacity=1, speculation_enabled=False,
        inputs=("vision_patches",), outputs=(),
    )
    return sigs, buffers


def _build_qwen_bootstrap_signatures(steering: bool) -> tuple[dict[str, SimpleNamespace], dict[str, torch.Tensor]]:
    """Construct hand-built signatures mirroring the field lists in `qwen38/bootstrap.py`."""
    dev = torch.device("cpu")
    inp = QwenDecoderInputs.allocate(dev, context=4096, tokens=64, capacity=4, steering=steering)
    buffers = dict(inp.buffers())
    buffers["state_pool"] = torch.zeros((8, 64), dtype=torch.uint8)
    buffers["request_pending_token"] = torch.zeros((4, 8), dtype=torch.uint8)
    for k in ("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens"):
        buffers[k] = torch.zeros(4, dtype=torch.int32)
    buffers["vision_patches"] = torch.zeros((256, 64), dtype=torch.float32)

    forward_fields = (*inp.buffers(), "sampling_grammar_mask")
    state_fields = ("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens")
    admission_fields = tuple(k for k in c.text_inputs("init") if k not in state_fields)
    snapshot_fields = tuple(f for f in forward_fields if f != "steering_scales")

    sigs: dict[str, SimpleNamespace] = {}
    for k in EXPECTED_TEXT_FORWARD_KINDS:
        sigs[f"qw_{k}"] = SimpleNamespace(
            name=f"qw_{k}", kind=k, batch_size=4, token_count=64,
            token_capacity=6, speculation_enabled=(k != "resume"),
            inputs=forward_fields, outputs=(),
        )
    for k in ("init", "restore", "snapshot"):
        fields = state_fields + (snapshot_fields if k == "snapshot" else ("request_state_rows", *admission_fields))
        if k == "restore":
            fields += ("page_tables",)
        sigs[f"qw_{k}"] = SimpleNamespace(
            name=f"qw_{k}", kind=k, batch_size=4, token_count=1,
            token_capacity=1, speculation_enabled=False,
            inputs=fields, outputs=(),
        )
    sigs["qw_vision"] = SimpleNamespace(
        name="qw_vision", kind="vision", batch_size=1, token_count=256,
        token_capacity=1, speculation_enabled=False,
        inputs=("vision_patches",), outputs=(),
    )
    return sigs, buffers


def test_deepseek41_and_qwen38_contracts_bind_text_forwards_and_exclude_maintenance() -> None:
    pool_qw = SimpleNamespace(
        layout=SimpleNamespace(row_bytes=64, region=lambda _n: SimpleNamespace(offset=0, nbytes=8))
    )
    sigs_qw_off, bufs_qw_off = _build_qwen_bootstrap_signatures(steering=False)
    mc_qw_off = qw_contract.prepare(sigs_qw_off, bufs_qw_off, pool_qw, page_tokens=64, draft_lag=1, steering=False)
    assert "core_parameters" not in mc_qw_off
    for g in mc_qw_off["graphs"]:
        assert all(b["buffer"] != "steering_scales" for b in g["inputs"])

    sigs_qw_on, bufs_qw_on = _build_qwen_bootstrap_signatures(steering=True)
    mc_qw_on = qw_contract.prepare(sigs_qw_on, bufs_qw_on, pool_qw, page_tokens=64, draft_lag=1, steering=True)
    assert mc_qw_on["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_kind_qw = {sigs_qw_on[g["graph"]].kind: g for g in mc_qw_on["graphs"]}
    for fk in EXPECTED_TEXT_FORWARD_KINDS:
        sb = [b for b in by_kind_qw[fk]["inputs"] if b["buffer"] == "steering_scales"]
        assert len(sb) == 1 and sb[0]["source"] == p.CORE_PARAMETER and sb[0]["indexing"] == p.SUBMISSION_ROW
    for mk in EXPECTED_NON_STEERED_KINDS:
        assert [b for b in by_kind_qw[mk]["inputs"] if b["buffer"] == "steering_scales"] == []

    pool_ds = SimpleNamespace(
        pages={"layer0.kv": torch.zeros((4, 16), dtype=torch.uint8)},
        config=SimpleNamespace(text={"compress_ratios": [1]}),
        layout=SimpleNamespace(row_bytes=64, region=lambda _n: SimpleNamespace(offset=0, nbytes=8)),
    )
    sigs_ds_off, bufs_ds_off = _build_deepseek_bootstrap_signatures(steering=False)
    mc_ds_off = ds_contract.prepare(sigs_ds_off, bufs_ds_off, pool_ds, page_tokens=128, draft_lag=0, steering=False)
    assert "core_parameters" not in mc_ds_off

    sigs_ds_on, bufs_ds_on = _build_deepseek_bootstrap_signatures(steering=True)
    mc_ds_on = ds_contract.prepare(sigs_ds_on, bufs_ds_on, pool_ds, page_tokens=128, draft_lag=0, steering=True)
    assert mc_ds_on["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_kind_ds = {sigs_ds_on[g["graph"]].kind: g for g in mc_ds_on["graphs"]}
    for fk in EXPECTED_TEXT_FORWARD_KINDS:
        sb = [b for b in by_kind_ds[fk]["inputs"] if b["buffer"] == "steering_scales"]
        assert len(sb) == 1 and sb[0]["parameter"] == "steering_scale"
    for mk in EXPECTED_NON_STEERED_KINDS:
        assert [b for b in by_kind_ds[mk]["inputs"] if b["buffer"] == "steering_scales"] == []

    assert bind_steering_contract({"prefill": {}}, enabled=False) == ()


def test_deepseek41_pre_allreduce_attention_linearity_and_split_mhc_fused_path(tmp_path: Path) -> None:
    """Verify steer_attention linearity in real arithmetic and two-layer linked ffn_fused_mhc handoff."""
    from hyperflare_recipes.components.mhc_overlap import link_fused_mhc_layers

    syn = _write_deepseek_sidecar(tmp_path / "ds_fused.safetensors")
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=DS_HIDDEN)
    layer = sc.layers[4]
    g = torch.Generator().manual_seed(2026)

    # 1. Device mismatch fails loudly rather than silently launching cross-device pointers
    with pytest.raises(ValueError, match="same device"):
        project_subspace_steering(
            torch.zeros((2, DS_HIDDEN), dtype=torch.bfloat16),
            layer.direction.to("meta"),
            layer.alpha_tensor,
            torch.zeros((2, 1), dtype=torch.float32),
        )

    # 2. Pre-AllReduce algebraic linearity in real arithmetic (FP32) + BF16 -0.0/0.0 bit preservation
    partials = [torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.bfloat16) for _ in range(4)]
    partials[0][0] = torch.tensor(-0.0, dtype=torch.bfloat16)
    scales = torch.tensor([[0.0], [-0.0], [0.5], [1.0]], dtype=torch.float32)

    pre_sum_fp32 = sum(
        project_subspace_steering(
            p.float(), layer.direction, layer.alpha_tensor, scales, gain_delta=layer.attention_gain_delta
        )
        for p in partials
    )
    post_sum_fp32 = project_subspace_steering(
        sum(p.float() for p in partials),
        layer.direction,
        layer.alpha_tensor,
        scales,
        gain_delta=layer.attention_gain_delta,
    )
    assert torch.allclose(pre_sum_fp32, post_sum_fp32, atol=1e-5, rtol=1e-5)

    steered_p0 = ds_steer_attention(partials[0], layer, scales)
    assert torch.equal(steered_p0[:2].view(torch.uint16), partials[0][:2].view(torch.uint16))
    assert not torch.equal(steered_p0[3].view(torch.uint16), partials[0][3].view(torch.uint16))

    # 3. Two actually linked layers through real `link_fused_mhc_layers([layer0, layer1])`:
    #    layer0 (steered) sets `defer_mlp_reduce = True`, feeds steered `attended` into `ffn_fused_mhc`,
    #    and hands `(routed, steered_shared, residual, post, comb)` into layer1's `attn_fused_mhc`.
    tokens = 4
    raw_attended_0 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_routed_0 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_shared_0 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_attended_1 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    res_in = torch.zeros((tokens, 4, DS_HIDDEN), dtype=torch.bfloat16)
    norm_in = torch.zeros((tokens, DS_HIDDEN), dtype=torch.bfloat16)
    post_t = torch.zeros((tokens, 4), dtype=torch.float32)
    comb_t = torch.zeros((tokens, 4), dtype=torch.float32)
    mix_t = torch.zeros((tokens, 4), dtype=torch.float32)

    shared_runtime = object()
    seen_l0_fused_x: list[torch.Tensor] = []
    seen_l1_attn_sum: list[torch.Tensor] = []

    class _MockAttnFusedMhc:
        runtime = shared_runtime

        def __call__(self, prev_routed, prev_res, prev_post, prev_comb, *, pre_mix, input_addend=None):
            assert input_addend is not None
            seen_l1_attn_sum.append(prev_routed + input_addend)
            return prev_res, norm_in, None, None

    layer0 = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        carry=False,
        pipelined_ffn=False,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        split_mhc=True,
        attn_fused_mhc=None,
        ffn_fused_mhc=lambda x, r, p, c, *, pre_mix, dependencies=(): (seen_l0_fused_x.append(x) or (r, norm_in, None, None)),
        fused_mhc_runtime=shared_runtime,
        defer_mlp_reduce=False,
        has_image_mask=False,
        has_valid_tokens=False,
        steering=layer,
        concurrent_shared=None,
        post=None,
        attention_hc=SimpleNamespace(
            post_y_norm=lambda *a, **kw: (res_in, norm_in, None, None),
            start_sinkhorn=lambda r, dep, *, anchors=(): "attn_tok_0",
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        attention=lambda norm, meta, sel, **kw: (raw_attended_0, (), sel),
        ffn_hc=SimpleNamespace(
            start_sinkhorn=lambda r, dep, *, anchors=(): "ffn_tok_0",
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        router_projection=lambda x: x,
        router=lambda logits, **kw: SimpleNamespace(ids=None, weights=None, selected_logits=None),
        experts=lambda norm, ids, w, **kw: raw_routed_0,
        shared=lambda norm: raw_shared_0,
    )
    layer1 = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        carry=True,
        pipelined_ffn=False,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        split_mhc=True,
        attn_fused_mhc=_MockAttnFusedMhc(),
        ffn_fused_mhc=lambda x, r, p, c, *, pre_mix, dependencies=(): (r, norm_in, None, None),
        fused_mhc_runtime=shared_runtime,
        defer_mlp_reduce=False,
        has_image_mask=False,
        has_valid_tokens=False,
        steering=None,
        concurrent_shared=None,
        post=None,
        attention_hc=SimpleNamespace(
            start_sinkhorn=lambda r, dep, *, anchors=(): "attn_tok_1",
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        attention=lambda norm, meta, sel, **kw: (raw_attended_1, (), sel),
        ffn_hc=SimpleNamespace(
            start_sinkhorn=lambda r, dep, *extra, anchors=(): SimpleNamespace(pre_out=None),
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        router_projection=lambda x: x,
        router=lambda logits, **kw: SimpleNamespace(ids=None, weights=None, selected_logits=None),
        experts=lambda norm, ids, w, **kw: raw_routed_0,
        shared=lambda norm: raw_shared_0,
        mlp_reduce=lambda x, dependencies=(): x,
    )

    link_fused_mhc_layers([layer0, layer1])
    assert layer0.defer_mlp_reduce is True
    assert layer1.defer_mlp_reduce is False

    meta = SimpleNamespace(steering_scale=scales, token_ids=torch.zeros(tokens, dtype=torch.int64))
    incoming_01, mix_01, _, _ = DeepSeekPreparedLayer.__call__(layer0, (res_in,), mix_t, meta, None, None)
    assert len(seen_l0_fused_x) == 1
    expected_att_0 = ds_steer_attention(raw_attended_0, layer, scales)
    assert torch.equal(seen_l0_fused_x[0].view(torch.uint16), expected_att_0.view(torch.uint16))
    assert len(incoming_01) == 5

    DeepSeekPreparedLayer.__call__(layer1, incoming_01, mix_01, meta, None, None)
    assert len(seen_l1_attn_sum) == 1
    expected_l1_sum = raw_routed_0 + ds_steer_shared(raw_shared_0, layer, scales)
    assert torch.equal(seen_l1_attn_sum[0].view(torch.uint16), expected_l1_sum.view(torch.uint16))
    assert torch.equal(seen_l1_attn_sum[0][:2].view(torch.uint16), (raw_routed_0 + raw_shared_0)[:2].view(torch.uint16))
    assert not torch.equal(seen_l1_attn_sum[0][3].view(torch.uint16), (raw_routed_0 + raw_shared_0)[3].view(torch.uint16))


def test_triton_subspace_steering_sm120_offline_compile() -> None:
    """Compile all production sm_120 Triton steering specializations (including gain-only) on CPU."""
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from hyperflare_recipes.components.steering import _project_subspace_steering_kernel

    target = GPUTarget("cuda", 120, 32)
    signature = {
        "InPtr": "*bf16",
        "ReadPtr": "constexpr",
        "OutPtr": "*bf16",
        "AddendPtr": "constexpr",
        "BasisPtr": "*fp32",
        "ReadBasisPtr": "*fp32",
        "GainPtr": "*fp32",
        "ScalePtr": "*fp32",
        "StrengthPtr": "*fp32",
        "strength": "fp64",  # Whole-forward compilation may widen Python floats.
        "in_row_stride": "i32",
        "read_row_stride": "i32",
        "out_row_stride": "i32",
        "addend_row_stride": "i32",
        "basis_row_stride": "i32",
        "read_basis_row_stride": "i32",
        "scale_row_stride": "i32",
        "strength_stride": "i32",
    }
    for hidden, rank, has_strength, has_gain, tensor_strength in (
        (5120, 1, True, True, True),
        (5120, 1, True, False, True),
        (5120, 1, True, True, False),
        (5120, 1, True, False, False),
        (5120, 1, False, True, False),
        (2560, 2, True, False, False),
        (4096, 1, True, False, False),
        (4096, 2, True, False, False),
        (4096, 3, True, False, False),
        (4096, 3, True, False, True),
        (8192, 1, True, False, False),
        (8192, 3, True, False, True),
    ):
        for in_ptr, out_ptr in (("*bf16", "*bf16"), ("constexpr", "*bf16"), ("*bf16", "*fp16"), ("*bf16", "*fp32")):
            for add_ptr, has_addend in (
                ("constexpr", False),
                (out_ptr, True),
                ("constexpr", True),
            ):
                variant_signature = signature | {"InPtr": in_ptr, "OutPtr": out_ptr, "AddendPtr": add_ptr}
                constexprs = {
                    "ReadPtr": None,
                    "HIDDEN": hidden,
                    "READ_WIDTH": hidden,
                    "RANK": rank,
                    "HAS_STRENGTH": has_strength,
                    "STRENGTH_IS_TENSOR": tensor_strength,
                    "HAS_GAIN": has_gain,
                    "HAS_ADDEND": has_addend,
                    "BLOCK_D": 1024,
                }
                if in_ptr == "constexpr":
                    constexprs["InPtr"] = None
                if add_ptr == "constexpr":
                    constexprs["AddendPtr"] = None
                src = ASTSource(
                    fn=_project_subspace_steering_kernel,
                    signature=variant_signature,
                    constexprs=constexprs,
                )
                compiled = triton.compile(src, target=target, options={"num_warps": 8})
                assert compiled.asm.get("ptx")
                assert compiled.asm.get("cubin")


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(), reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA")
def test_triton_subspace_steering_cuda_matches_torch_reference(
    monkeypatch: pytest.MonkeyPatch, inplace: bool,
) -> None:
    import hyperflare_recipes.components.steering as st_mod

    ref_fn = st_mod._project_subspace_steering_torch
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(777)

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("CUDA BF16 Triton test unexpectedly fell back to PyTorch reference")

    for hidden, rank, strength, has_gain, asymmetric in (
        (5120, 1, 1.35, True, False),
        (5120, 1, 1.35, False, False),
        (5120, 1, 0.0, True, False),
        (2560, 2, 1.35, False, False),
        (4096, 3, 1.35, False, False),
        (4096, 3, torch.tensor([0.5, 1.0, 1.5], device=dev), False, False),
        (4096, 3, torch.tensor([0.5, 1.0, 1.5], device=dev), True, True),
        (8192, 3, torch.tensor([0.5, 1.0, 1.5], device=dev), False, True),
    ):
        # Include row-strided non-contiguous x (sliced from wider stride) and explicit BF16 NaN payload
        backing = torch.randn((34, hidden), generator=g, device=dev, dtype=torch.bfloat16)
        x = backing[::2]
        x[0] = torch.tensor(-0.0, device=dev, dtype=torch.bfloat16)
        x[1, 0] = torch.tensor(0x7FC1, device=dev, dtype=torch.uint16).view(torch.bfloat16)
        raw_b = torch.randn((rank, hidden), generator=g, device=dev, dtype=torch.float32)
        basis, _ = torch.linalg.qr(raw_b.t(), mode="reduced")
        basis = basis.t().contiguous()
        read_basis = torch.randn((rank, hidden), generator=g, device=dev, dtype=torch.float32) if asymmetric else None
        gain = torch.randn((hidden,), generator=g, device=dev, dtype=torch.float32) * 0.05 if has_gain else None
        scales = torch.tensor(
            [[0.0], [-0.0], [0.25], [0.5], [1.0]] + [[float(i % 3) * 0.5] for i in range(12)],
            device=dev,
            dtype=torch.float32,
        )
        basis_2d = basis.unsqueeze(0) if basis.ndim == 1 else basis
        x_orig = backing.clone()[::2]
        out_torch = ref_fn(
            x_orig, basis_2d, strength, scales, gain_delta=gain,
            read_input=x_orig if asymmetric else None, read_basis=read_basis, inplace=False,
        )
        with monkeypatch.context() as mp:
            mp.setattr(st_mod, "_project_subspace_steering_torch", _forbid_fallback)
            out_triton = project_subspace_steering(
                x, basis, strength, scales, gain_delta=gain,
                read_input=x if asymmetric else None, read_basis=read_basis, inplace=inplace,
            )
        assert (out_triton is x) == inplace
        if not inplace:
            assert torch.equal(x.view(torch.uint16), x_orig.view(torch.uint16))
        if rank == 1 and strength != 0.0:
            alpha = torch.tensor([strength], device=dev, dtype=torch.float32)
            with monkeypatch.context() as mp:
                mp.setattr(st_mod, "_project_subspace_steering_torch", _forbid_fallback)
                bound = project_subspace_steering(x_orig.clone(), basis, alpha, scales, gain_delta=gain, inplace=True)
            assert torch.equal(bound.view(torch.uint16), out_triton.view(torch.uint16))
        zero_rows = (scales[:, 0] == 0.0)
        nz_rows = ~zero_rows
        assert torch.equal(out_triton[zero_rows].view(torch.uint16), x_orig[zero_rows].view(torch.uint16))
        assert not torch.equal(out_triton[nz_rows].view(torch.uint16), x_orig[nz_rows].view(torch.uint16))
        assert torch.allclose(out_triton[nz_rows].float(), out_torch[nz_rows].float(), atol=1e-4, rtol=2 * (2**-7))

    # Capture rank-3 vector-strength projection and replay live scales in both ownership modes.
    x_g = torch.randn((4, 5120), generator=g, device=dev, dtype=torch.bfloat16)
    x_g_orig = x_g.clone()
    b_g = torch.randn((3, 5120), generator=g, device=dev, dtype=torch.float32)
    b_g = torch.linalg.qr(b_g.t(), mode="reduced").Q.t().contiguous()
    strength_g = torch.tensor([0.5, 1.0, 1.5], device=dev, dtype=torch.float32)
    gd_g = torch.randn((5120,), generator=g, device=dev, dtype=torch.float32) * 0.05
    s_g = torch.zeros((4, 1), device=dev, dtype=torch.float32)
    # Warmup before capture
    _ = project_subspace_steering(x_g, b_g, strength_g, s_g, gain_delta=gd_g, inplace=inplace)
    torch.cuda.synchronize()
    x_g.copy_(x_g_orig)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g = project_subspace_steering(x_g, b_g, strength_g, s_g, gain_delta=gd_g, inplace=inplace)
    assert (out_g is x_g) == inplace
    x_g.copy_(x_g_orig)
    s_g.fill_(0.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g.view(torch.uint16), x_g_orig.view(torch.uint16))
    x_g.copy_(x_g_orig)
    s_g.copy_(torch.tensor([[0.0], [1.0], [0.5], [1.0]], device=dev, dtype=torch.float32))
    graph.replay()
    torch.cuda.synchronize()
    ref_g = ref_fn(x_g_orig, b_g, strength_g, s_g, gain_delta=gd_g, inplace=False)
    assert torch.equal(out_g[0].view(torch.uint16), x_g_orig[0].view(torch.uint16))
    assert not torch.equal(out_g[1].view(torch.uint16), x_g_orig[1].view(torch.uint16))
    assert torch.allclose(out_g[1:].float(), ref_g[1:].float(), atol=1e-4, rtol=2 * (2**-7))


def test_project_subspace_steering_addend_cpu_validation_and_semantics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU validation and exact semantics for fused addend across scale=0, scale>0, inplace, and aliasing."""
    g = torch.Generator().manual_seed(2026)
    x = torch.randn((5, 64), generator=g, dtype=torch.bfloat16)
    add = torch.randn((5, 64), generator=g, dtype=torch.bfloat16)
    basis = torch.randn((64,), generator=g, dtype=torch.float32)
    basis = basis / basis.norm()
    alpha = torch.tensor([1.5], dtype=torch.float32)
    scales_mixed = torch.tensor([[0.0], [0.5], [1.0], [0.0], [1.0]], dtype=torch.float32)
    scales_zero = torch.zeros((5, 1), dtype=torch.float32)

    # Validation rejects shape, dtype, device mismatch, and overlapping in-place addend.
    with pytest.raises(ValueError, match="addend must match output shape, dtype, and device"):
        project_subspace_steering(x, basis, alpha, scales_mixed, addend=add[:4])
    with pytest.raises(ValueError, match="addend must match output shape, dtype, and device"):
        project_subspace_steering(x, basis, alpha, scales_mixed, addend=add.float())
    backing = torch.randn((6, 64), generator=g, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must not overlap"):
        project_subspace_steering(backing[:5], basis, alpha, scales_mixed, addend=backing[1:6], inplace=True)
    with pytest.raises(ValueError, match="must not overlap"):
        project_subspace_steering(backing[:5], basis, 0.0, scales_mixed, addend=backing[1:6], inplace=True)
    # Scalar zero-strength mutating path enforces the same operand-overlap check as tensor strength.
    basis_alias = torch.eye(4)[:2].clone()
    basis_before = basis_alias.clone()
    add_alias = torch.ones_like(basis_alias)
    scales_alias = torch.ones((2, 1), dtype=torch.float32)
    for zero_strength in (0.0, torch.tensor([0.0])):
        with pytest.raises(ValueError, match="must not overlap"):
            project_subspace_steering(
                basis_alias, basis_alias, zero_strength, scales_alias, addend=add_alias, inplace=True,
            )
    assert torch.equal(basis_alias, basis_before)

    # Mixed scales and all-zero scales match addend + steer(x) bit-for-bit in both inplace modes.
    for scales in (scales_mixed, scales_zero):
        ref = add + project_subspace_steering(x, basis, alpha, scales, inplace=False)
        out_oo = project_subspace_steering(x, basis, alpha, scales, addend=add, inplace=False)
        assert torch.equal(out_oo.view(torch.uint16), ref.view(torch.uint16))
        x_in = x.clone()
        out_ip = project_subspace_steering(x_in, basis, alpha, scales, addend=add, inplace=True)
        assert out_ip is x_in
        assert torch.equal(out_ip.view(torch.uint16), ref.view(torch.uint16))

    # Scalar zero-strength fast path still adds addend.
    ref_zero_s = add + x
    assert torch.equal(
        project_subspace_steering(x, basis, 0.0, scales_mixed, addend=add, inplace=False).view(torch.uint16),
        ref_zero_s.view(torch.uint16),
    )
    x_zero_in = x.clone()
    assert project_subspace_steering(x_zero_in, basis, 0.0, scales_mixed, addend=add, inplace=True) is x_zero_in
    assert torch.equal(x_zero_in.view(torch.uint16), ref_zero_s.view(torch.uint16))

    # Aliasing addend is output preserves original output as addend before in-place overwrite.
    ref_self = x + project_subspace_steering(x, basis, alpha, scales_mixed, inplace=False)
    x_self = x.clone()
    out_self = project_subspace_steering(x_self, basis, alpha, scales_mixed, addend=x_self, inplace=True)
    assert out_self is x_self
    assert torch.equal(out_self.view(torch.uint16), ref_self.view(torch.uint16))

    # Empty row count returns empty tensor cleanly.
    empty = torch.empty((0, 64), dtype=torch.bfloat16)
    out_empty = project_subspace_steering(
        empty, basis, alpha, torch.empty((0, 1), dtype=torch.float32), addend=empty.clone(),
    )
    assert out_empty.shape == (0, 64)

    # Non-unit column stride addend falls back cleanly.
    add_strided = torch.randn((5, 128), generator=g, dtype=torch.bfloat16)[:, ::2]
    assert add_strided.stride(1) == 2
    ref_strided = add_strided + project_subspace_steering(x, basis, alpha, scales_mixed, inplace=False)
    out_strided = project_subspace_steering(x, basis, alpha, scales_mixed, addend=add_strided, inplace=False)
    assert torch.equal(out_strided.view(torch.uint16), ref_strided.view(torch.uint16))

    # Fixed-shape fallback (fixed=True) preserves exact parity for inplace disjoint, inplace self-alias, and out-of-place.
    class _FixedCudaView(torch.Tensor):
        is_cuda = True

    def _forbid_nonzero(*args, **kwargs):
        pytest.fail("fixed-row steering fallback must not compact rows")

    ref_fixed = add + project_subspace_steering(x, basis, alpha, scales_mixed, inplace=False)
    with monkeypatch.context() as mp:
        mp.setattr(torch, "nonzero", _forbid_nonzero)
        out_fixed_oo = project_subspace_steering(
            x.as_subclass(_FixedCudaView), basis, alpha, scales_mixed, addend=add, inplace=False,
        )
        assert out_fixed_oo is not x
        assert torch.equal(out_fixed_oo.view(torch.uint16), ref_fixed.view(torch.uint16))

        x_fixed_ip = x.clone().as_subclass(_FixedCudaView)
        out_fixed_ip = project_subspace_steering(
            x_fixed_ip, basis, alpha, scales_mixed, addend=add, inplace=True,
        )
        assert out_fixed_ip is x_fixed_ip
        assert torch.equal(out_fixed_ip.view(torch.uint16), ref_fixed.view(torch.uint16))

        x_fixed_self = x.clone().as_subclass(_FixedCudaView)
        out_fixed_self = project_subspace_steering(
            x_fixed_self, basis, alpha, scales_mixed, addend=x_fixed_self, inplace=True,
        )
        assert out_fixed_self is x_fixed_self
        assert torch.equal(out_fixed_self.view(torch.uint16), ref_self.view(torch.uint16))


def test_deepseek41_decoder_fuses_steered_shared_addend_and_preserves_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DeepSeek decoder fuses routed + steer(shared) when unpadded and unfused-AR, and keeps guards otherwise."""
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder

    syn = _write_deepseek_sidecar(tmp_path / "ds_fused_add.safetensors", layers=range(4, 8))
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=DS_HIDDEN)
    layer_steering = sc.layers[6]
    g = torch.Generator().manual_seed(909)

    # 1. _run_ffn_gathered forwards addend=routed directly to steer_shared_expert.
    half = 4
    routed_fixed = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    shared_fixed = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    ts_half = torch.tensor([[0.0], [0.5], [1.0], [0.0]], dtype=torch.float32)
    addend_calls: list[torch.Tensor | None] = []
    real_steer_shared = ds_decoder.steer_shared_expert

    def _spy_steer_shared(out, st, scale, *, addend=None):
        addend_calls.append(addend)
        return real_steer_shared(out, st, scale, addend=addend)

    ffn_stub = SimpleNamespace(
        steering=layer_steering,
        ffn_packed_gather=False,
        ffn_quantizer_plan=None,
        experts=lambda vals, rids, rw, **kw: routed_fixed,
        shared=lambda x, **kw: shared_fixed,
    )
    meta_packed = torch.zeros((half, 8), dtype=torch.bfloat16)
    vals_bf16 = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    with monkeypatch.context() as mp:
        mp.setattr(ds_decoder, "steer_shared_expert", _spy_steer_shared)
        out_ffn, _ = DeepSeekPreparedLayer._run_ffn_gathered(ffn_stub, vals_bf16, meta_packed, token_scale=ts_half)
    assert len(addend_calls) == 1 and addend_calls[0] is routed_fixed
    expected_ffn = routed_fixed + real_steer_shared(shared_fixed, layer_steering, ts_half)
    assert torch.equal(out_ffn.view(torch.uint16), expected_ffn.view(torch.uint16))

    # 2. Non-pipelined PreparedLayer.__call__ branches:
    #    (a) full_pad == tokens and fused_addend=False -> fused steer_shared_expert(..., addend=routed)
    #    (b) full_pad == tokens and fused_addend=True  -> steer_shared_expert(..., addend=None) + mlp_reduce(routed, addend=shared)
    #    (c) full_pad > tokens and fused_addend=False  -> steer_shared_expert(..., addend=None) + _add_and_pad_rows
    tokens = 4
    ts_full = torch.tensor([[0.0], [0.25], [1.0], [0.5]], dtype=torch.float32)
    raw_routed = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_shared = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_att = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    res_in = torch.zeros((tokens, 4, DS_HIDDEN), dtype=torch.bfloat16)
    norm_in = torch.zeros((tokens, DS_HIDDEN), dtype=torch.bfloat16)
    post_t = torch.zeros((tokens, 4), dtype=torch.float32)
    comb_t = torch.zeros((tokens, 4), dtype=torch.float32)
    mix_t = torch.zeros((tokens, 4), dtype=torch.float32)
    metadata = SimpleNamespace(
        steering_scale=ts_full,
        live_counts=torch.tensor([tokens, tokens], dtype=torch.int32),
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
    )

    expected_sum = raw_routed + real_steer_shared(raw_shared, layer_steering, ts_full)
    for split_mhc, fused_ar, full_pad in (
        (False, False, tokens),
        (False, True, tokens),
        (False, False, tokens + 2),
        (True, False, tokens),
        (True, True, tokens),
    ):
        addend_calls.clear()
        pad_calls: list[int] = []
        seen_ar: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        ffn_sinkhorn_args: list[tuple[torch.Tensor, ...]] = []

        class _MockMlpReduce:
            fused_addend = fused_ar

            def __call__(self, x, *, addend=None, dependencies=(), **kw):
                seen_ar.append((x, addend))
                return x if addend is None else (x + addend)

        class _MockSplitHC:
            def __init__(self, record_sinkhorn: bool = False):
                self._record = record_sinkhorn

            def post_y_norm(self, *args, pre_mix=None, **kw):
                return res_in, norm_in, None, None

            def start_sinkhorn(self, residual, trigger, trigger2=None, *, anchors=()):
                if self._record:
                    ffn_sinkhorn_args.append((residual, trigger) if trigger2 is None else (residual, trigger, trigger2))
                return SimpleNamespace(pre_out=mix_t)

            def finish_sinkhorn(self, pending, dep, *, anchors=()):
                return post_t, comb_t, mix_t

        real_add_pad = ds_decoder._add_and_pad_rows

        def _spy_add_pad(a, b, pad_rows):
            pad_calls.append(pad_rows)
            return real_add_pad(a, b, pad_rows)

        layer_stub = SimpleNamespace(
            row_shard_dma=False,
            row_shard_roce=False,
            engram=None,
            carry=False,
            pipelined_ffn=False,
            pipelined_attn=None,
            pipelined_attn_hc=False,
            split_mhc=split_mhc,
            attn_fused_mhc=None,
            ffn_fused_mhc=None,
            defer_mlp_reduce=False,
            defer_ffn_sinkhorn=False,
            has_image_mask=False,
            has_valid_tokens=False,
            dynamic_live_rows=False,
            tokens=tokens,
            full_pad_tokens=full_pad,
            steering=layer_steering,
            concurrent_shared=None,
            post=None,
            attention_hc=_MockSplitHC() if split_mhc else (lambda x, pre_mix=None, pre_out=None: (res_in, post_t, comb_t, norm_in)),
            attention=lambda norm, meta, sel, **kw: (raw_att, (), sel),
            attention_reduce=lambda x, **kw: x,
            ffn_hc=_MockSplitHC(record_sinkhorn=True) if split_mhc else (lambda att, r, p, c, *, pre_mix=None, pre_out=None: (r, p, c, norm_in)),
            router_projection=lambda x: x,
            router=lambda logits, **kw: SimpleNamespace(ids=torch.zeros((tokens, 1), dtype=torch.int32), weights=torch.ones((tokens, 1)), selected_logits=None),
            experts=lambda norm, ids, w, **kw: raw_routed,
            shared=lambda norm: raw_shared,
            mlp_reduce=_MockMlpReduce(),
        )
        with monkeypatch.context() as mp:
            mp.setattr(ds_decoder, "steer_shared_expert", _spy_steer_shared)
            mp.setattr(ds_decoder, "_add_and_pad_rows", _spy_add_pad)
            incoming, _, _, _, _ = DeepSeekPreparedLayer._run(
                layer_stub, (res_in,), mix_t, metadata, None, None,
            )
        assert len(addend_calls) == 1
        if not fused_ar and full_pad == tokens:
            assert addend_calls[0] is raw_routed
            assert pad_calls == []
            assert seen_ar[0][1] is None
            assert torch.equal(seen_ar[0][0].view(torch.uint16), expected_sum.view(torch.uint16))
            if split_mhc:
                assert len(ffn_sinkhorn_args) == 1 and len(ffn_sinkhorn_args[0]) == 2
                assert ffn_sinkhorn_args[0][0] is res_in and ffn_sinkhorn_args[0][1] is seen_ar[0][0]
        elif fused_ar:
            assert addend_calls[0] is None
            assert pad_calls == []
            assert seen_ar[0][0] is raw_routed and seen_ar[0][1] is not None
            assert torch.equal(incoming[0].view(torch.uint16), expected_sum.view(torch.uint16))
            if split_mhc:
                assert len(ffn_sinkhorn_args) == 1 and len(ffn_sinkhorn_args[0]) == 3
                assert ffn_sinkhorn_args[0][0] is res_in and ffn_sinkhorn_args[0][2] is raw_routed
        else:
            assert addend_calls[0] is None
            assert pad_calls == [full_pad]
            assert seen_ar[0][0].shape[0] == full_pad
            assert torch.equal(seen_ar[0][0][tokens:].view(torch.uint16), torch.zeros((2, DS_HIDDEN), dtype=torch.uint16))
            assert torch.equal(incoming[0].view(torch.uint16), expected_sum.view(torch.uint16))

    # 3. Pipelined FFN halves: h_pad == h fuses addend without _add_and_pad_rows; h_pad > h keeps _add_and_pad_rows.
    half_tokens = 2
    for h_pad in (half_tokens, half_tokens + 2):
        addend_calls.clear()
        pad_calls = []
        seen_partials: list[torch.Tensor] = []

        class _PipeCR:
            def start(self, x, *, dependencies=(), copy_input=False, anchors=()):
                seen_partials.append(x)
                return SimpleNamespace(output=x)

            def finish(self, pending, dep):
                return pending.output

        def _spy_add_pad_pipe(a, b, pad_rows):
            pad_calls.append(pad_rows)
            return ds_decoder._pad_rows(a + b, pad_rows)

        r_a = raw_routed[:half_tokens]
        r_b = raw_routed[half_tokens:]
        s_a = raw_shared[:half_tokens]
        s_b = raw_shared[half_tokens:]
        call_idx = {"exp": 0, "sh": 0}

        def _pipe_experts(*a, **kw):
            out = r_a if call_idx["exp"] == 0 else r_b
            call_idx["exp"] += 1
            return out

        def _pipe_shared(*a, **kw):
            out = s_a if call_idx["sh"] == 0 else s_b
            call_idx["sh"] += 1
            return out

        pipe_layer = SimpleNamespace(
            row_shard_dma=False,
            row_shard_roce=False,
            engram=None,
            carry=False,
            pipelined_ffn=True,
            pipelined_attn=None,
            pipelined_attn_hc=False,
            defer_mlp_b=True,
            half_tokens=half_tokens,
            half_pad_tokens=h_pad,
            has_image_mask=False,
            has_valid_tokens=False,
            steering=layer_steering,
            post=None,
            attention_hc=lambda x, pre_mix=None, pre_out=None: (res_in, post_t, comb_t, norm_in),
            attention=lambda norm, meta, sel, **kw: (raw_att, (), sel),
            cr_att_0=None,
            att_reduce_0=lambda x, **kw: x,
            cr_att_1=_PipeCR(),
            cr_mlp_0=_PipeCR(),
            cr_mlp_1=_PipeCR(),
            ffn_hc=lambda att, r, p, c, *, pre_mix=None, pre_out=None: (r, p, c, norm_in[:half_tokens]),
            router_projection=lambda x: x,
            router=lambda logits, **kw: SimpleNamespace(ids=torch.zeros((half_tokens, 1), dtype=torch.int32), weights=torch.ones((half_tokens, 1)), selected_logits=None),
            experts=_pipe_experts,
            shared=_pipe_shared,
        )
        with monkeypatch.context() as mp:
            mp.setattr(ds_decoder, "steer_shared_expert", _spy_steer_shared)
            mp.setattr(ds_decoder, "_add_and_pad_rows", _spy_add_pad_pipe)
            DeepSeekPreparedLayer._run(pipe_layer, (res_in,), mix_t, metadata, None, None)
        assert len(addend_calls) == 2
        if h_pad == half_tokens:
            assert addend_calls[0] is r_a and addend_calls[1] is r_b
            assert pad_calls == []
        else:
            assert addend_calls == [None, None]
            assert pad_calls == [h_pad, h_pad]
        # seen_partials[0] is att_b_pad (from cr_att_1), [1] is partial_a, [2] is partial_b
        assert torch.equal(seen_partials[1][:half_tokens].view(torch.uint16), expected_sum[:half_tokens].view(torch.uint16))
        assert torch.equal(seen_partials[2][:half_tokens].view(torch.uint16), expected_sum[half_tokens:].view(torch.uint16))


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(), reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA")
def test_triton_subspace_steering_addend_cuda_parity_and_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inplace: bool,
) -> None:
    """Fused Triton steer(shared, addend=routed) matches routed + steer(shared) bit-for-bit across M and CUDA graph replay."""
    import hyperflare_recipes.components.steering as st_mod

    dev = torch.device("cuda")
    syn = _write_deepseek_sidecar(tmp_path / "ds_cuda_add.safetensors", layers=(6,))
    sc = DeepSeekSteeringSidecar.load(syn, dev, hidden_size=DS_HIDDEN)
    layer_steering = sc.layers[6]
    g = torch.Generator(device=dev).manual_seed(1234)

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("CUDA BF16 fused addend test unexpectedly fell back to PyTorch reference")

    for tokens in (1, 6, 64, 2048, 4096):
        shared = torch.randn((tokens, DS_HIDDEN), generator=g, device=dev, dtype=torch.bfloat16)
        routed = torch.randn((tokens, DS_HIDDEN), generator=g, device=dev, dtype=torch.bfloat16)
        for scale_val in (0.0, 1.0):
            scales = torch.full((tokens, 1), scale_val, device=dev, dtype=torch.float32)
            ref = routed + ds_steer_shared(shared, layer_steering, scales)
            shared_arg = shared.clone()
            with monkeypatch.context() as mp:
                mp.setattr(st_mod, "_project_subspace_steering_torch", _forbid_fallback)
                fused = project_subspace_steering(
                    shared_arg,
                    layer_steering.direction,
                    layer_steering.alpha_tensor,
                    scales,
                    addend=routed,
                    inplace=inplace,
                )
            assert (fused is shared_arg) == inplace
            assert torch.equal(fused.view(torch.uint16), ref.view(torch.uint16)), (
                f"mismatch at M={tokens}, scale={scale_val}, inplace={inplace}: "
                f"max_abs={(fused.float() - ref.float()).abs().max().item()}"
            )
            if not inplace:
                with monkeypatch.context() as mp:
                    mp.setattr(st_mod, "_project_subspace_steering_torch", _forbid_fallback)
                    via_helper = ds_steer_shared(shared, layer_steering, scales, addend=routed)
                assert torch.equal(via_helper.view(torch.uint16), ref.view(torch.uint16))

    # CUDA graph capture and replay switching live scales between 0.0 and 1.0 with zero steady-state allocations.
    tokens = 256
    shared_g = torch.randn((tokens, DS_HIDDEN), generator=g, device=dev, dtype=torch.bfloat16)
    routed_g = torch.randn((tokens, DS_HIDDEN), generator=g, device=dev, dtype=torch.bfloat16)
    shared_orig = shared_g.clone()
    scales_g = torch.zeros((tokens, 1), device=dev, dtype=torch.float32)
    with monkeypatch.context() as mp:
        mp.setattr(st_mod, "_project_subspace_steering_torch", _forbid_fallback)
        _ = project_subspace_steering(
            shared_g, layer_steering.direction, layer_steering.alpha_tensor,
            scales_g, addend=routed_g, inplace=inplace,
        )
        torch.cuda.synchronize(dev)
        shared_g.copy_(shared_orig)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g = project_subspace_steering(
                shared_g, layer_steering.direction, layer_steering.alpha_tensor,
                scales_g, addend=routed_g, inplace=inplace,
            )
        torch.cuda.synchronize(dev)
    for live_scale in (0.0, 1.0, 0.5):
        if not inplace:
            out_g.fill_(float("nan"))
        shared_g.copy_(shared_orig)
        scales_g.fill_(live_scale)
        alloc_before = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(dev)
        assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == alloc_before
        ref_g = routed_g + ds_steer_shared(shared_orig, layer_steering, scales_g)
        assert torch.equal(out_g.view(torch.uint16), ref_g.view(torch.uint16))


def test_metadata_pack_seams_fast_path_forwards_steering_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM103 fused seams metadata pack must populate steering_scale for live rows and zero padded rows."""
    import hyperflare_recipes.components.sm103_inkling2_seams_kernel as seams_mod

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    calls: list[int] = []

    def _fake_launch(
        starts, lengths, state_rows, pages, tokens, live_rows, rotary_offset,
        out_token_ids, out_sample_indices, out_query_start_loc, out_state_rows,
        out_starts, out_lengths, out_requests, out_positions, out_page_table,
        out_token_page_table, out_live_counts, out_rotary_positions,
    ) -> None:
        calls.append(1)
        out_token_ids.copy_(torch.tensor([10, 11, 20, 0, 0], dtype=torch.int64))
        out_sample_indices.copy_(torch.tensor([1, 2], dtype=torch.int64))
        out_query_start_loc.copy_(torch.tensor([0, 2, 3], dtype=torch.int32))
        out_state_rows.copy_(state_rows)
        out_starts.copy_(starts)
        out_lengths.copy_(lengths.to(torch.int32))
        out_requests.copy_(torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64))
        out_positions.copy_(torch.tensor([5, 6, 9, -1, -1], dtype=torch.int64))
        out_page_table.copy_(pages)
        if out_token_page_table is not None:
            out_token_page_table.copy_(pages[out_requests])
        out_live_counts.copy_(torch.tensor([3, 2], dtype=torch.int32))

    monkeypatch.setattr(
        seams_mod,
        "loaded_if_ready",
        lambda _device: SimpleNamespace(launch_fused_metadata_pack_pdl=_fake_launch),
    )

    starts = torch.tensor([5, 9], dtype=torch.int64)
    lengths = torch.tensor([2, 1], dtype=torch.int32)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    pages = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    tokens = torch.tensor([[10, 11], [20, 0]], dtype=torch.int64).as_subclass(_FakeCudaTensor)
    live_rows = torch.tensor(2, dtype=torch.int32)
    scales = torch.tensor([0.25, 0.8], dtype=torch.float32)

    packed = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, live_rows,
        token_capacity=5, steering_scales=scales,
    )
    assert len(calls) == 1
    assert packed.steering_scale is not None
    assert torch.equal(
        packed.steering_scale,
        torch.tensor([[0.25], [0.25], [0.8], [0.0], [0.0]], dtype=torch.float32),
    )

    unsteered = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, live_rows,
        token_capacity=5, steering_scales=None,
    )
    assert len(calls) == 2
    assert unsteered.steering_scale is None


def test_tiered_moe_offload_and_steering_sidecar_coexist_on_preparation_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Combined --tiered-moe-offload and --steering-sidecar configs preserve properties and disjoint identity keys."""
    from dataclasses import replace
    import json

    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    from hyperflare_recipes.parameters import TieredMoeOffloadParameters
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.qwen38 import bootstrap as qw_bootstrap

    qw_sidecar = _write_qwen_sidecar(tmp_path / "qw_steer.safetensors", num_layers=4)
    ds_sidecar = _write_deepseek_sidecar(tmp_path / "ds_steer.safetensors", layers=range(4, 6))

    # 1. Qwen3.8 combined config + _identity payload verification
    qw_offload = TieredMoeOffloadParameters(
        enabled=True,
        offloaded_expert_bytes=67_947_724_800,
        default_predictor_model="qwen38",
    )
    qw_params = replace(
        Qwen38Parameters(),
        tiered_moe_offload=qw_offload,
        steering_sidecar=str(qw_sidecar),
    )
    qw_params.validate(ParameterContext(world_size=1))
    qw_cfg = qw_bootstrap.PreparationConfig(parameters=qw_params)
    assert qw_cfg.tiered_moe_offload.enabled is True
    assert qw_cfg.steering_sidecar == str(qw_sidecar)

    captured_payloads: list[dict] = []
    real_dumps = json.dumps

    def _capture_dumps(obj, *args, **kwargs):
        if isinstance(obj, dict) and "checkpoint" in obj:
            captured_payloads.append(dict(obj))
        return real_dumps(obj, *args, **kwargs)

    manifest = SimpleNamespace(
        headers_sha256="hdr-sha",
        metadata_sha256={"config.json": "cfg-sha"},
    )
    qw_hex = "ab" * 32
    with monkeypatch.context() as mp:
        mp.setattr(qw_bootstrap.json, "dumps", _capture_dumps)
        id_both = qw_bootstrap._identity(manifest, 1, config=qw_cfg, steering_sha256=qw_hex)
        id_no_steer = qw_bootstrap._identity(manifest, 1, config=qw_cfg, steering_sha256=None)
        qw_cfg_no_offload = qw_bootstrap.PreparationConfig(
            parameters=replace(qw_params, tiered_moe_offload=replace(qw_offload, enabled=False))
        )
        id_no_offload = qw_bootstrap._identity(manifest, 1, config=qw_cfg_no_offload, steering_sha256=qw_hex)

    assert id_both != id_no_steer
    assert id_both != id_no_offload
    both_payload = captured_payloads[0]
    assert both_payload["steering_sidecar_sha256"] == qw_hex
    assert both_payload["tiered_moe_offload"] == "learned"
    assert "qwen38/model.safetensors" in both_payload["tiered_moe_weights"]

    # 2. DeepSeek-V4.1 combined config (TP2 + --tiered-moe-offload + --steering-sidecar)
    ds_offload = TieredMoeOffloadParameters(
        enabled=True,
        offloaded_expert_bytes=288_777_830_400,
        default_predictor_model="deepseek41",
    )
    ds_params = replace(
        DeepSeek41Parameters(),
        tiered_moe_offload=ds_offload,
        steering_sidecar=str(ds_sidecar),
        row_shard_prefill=False,
    )
    ds_params.validate(ParameterContext(world_size=2))
    ds_cfg = ds_bootstrap.PreparationConfig(devices=(0, 1), parameters=ds_params)
    assert ds_cfg.tiered_moe_offload.enabled is True
    assert ds_cfg.steering_sidecar == str(ds_sidecar)

    ds_tiered_fields = TieredMoeAttachment.identity_fields_for(ds_cfg.tiered_moe_offload)
    assert set(ds_tiered_fields) == {"tiered_moe_offload", "tiered_moe_weights"}
    assert "steering_sidecar_sha256" not in ds_tiered_fields
    assert ds_tiered_fields["tiered_moe_offload"] == "learned"
    assert "deepseek41/model.safetensors" in ds_tiered_fields["tiered_moe_weights"]
    ds_identity_payload = {
        "contract": "deepseek41.graph-inputs.v1",
        **ds_tiered_fields,
        "steering_sidecar_sha256": "cd" * 32,
    }
    assert set(ds_identity_payload) == {
        "contract",
        "tiered_moe_offload",
        "tiered_moe_weights",
        "steering_sidecar_sha256",
    }


def test_deepseek41_sm103_reference_rejects_steering_sidecar(tmp_path: Path) -> None:
    """DeepSeek V4.1 SM103 TP1 reference preparation must explicitly reject --steering-sidecar."""
    from dataclasses import replace

    from hyperflare_recipes.components.expert_placement import ExpertPlacement
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.deepseek41.sm103 import SM103Config

    syn = _write_deepseek_sidecar(tmp_path / "ds_sm103.safetensors")
    sm103_gpu = SimpleNamespace(capability=(10, 3))
    with pytest.raises(UsageError, match="reference SM103 preparation does not support --steering-sidecar"):
        DeepSeek41Parameters(steering_sidecar=str(syn)).validate(
            ParameterContext(gpus=(sm103_gpu,), world_size=1, checkpoint=None, root=None)
        )

    target = ExpertPlacement(384, tuple(range(160, 384)), tuple(range(256)))
    draft = ExpertPlacement(128, (), tuple(range(128)))
    placements = tuple((f"layers.{i}.ffn", target) for i in range(40)) + tuple(
        (f"mtp.{i}.ffn", draft) for i in range(3)
    )
    sm103_cfg = SM103Config(placements)

    # Without steering_sidecar, SM103 TP1 reference PreparationConfig constructs cleanly.
    ok_cfg = ds_bootstrap.PreparationConfig(
        devices=(0,),
        kernel_cache=tmp_path,
        sm103=sm103_cfg,
        parameters=replace(DeepSeek41Parameters(), row_shard_prefill=False, expert_scale_compression=replace(DeepSeek41Parameters().expert_scale_compression, encoding=None)),
    )
    assert ok_cfg.steering_sidecar is None

    # With steering_sidecar, PreparationConfig must fail closed instead of silently dropping it.
    with pytest.raises(ValueError, match="reference SM103 preparation does not support --steering-sidecar"):
        ds_bootstrap.PreparationConfig(
            devices=(0,),
            kernel_cache=tmp_path,
            sm103=sm103_cfg,
            parameters=replace(
                DeepSeek41Parameters(),
                row_shard_prefill=False,
                expert_scale_compression=replace(DeepSeek41Parameters().expert_scale_compression, encoding=None),
                steering_sidecar=str(syn),
            ),
        )


def test_prepared_batch_begin_skips_steering_gather_for_validator_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PreparedBatch.begin skips steering_scale gather when Metadata was allocated without steering, even after functional()."""
    import hyperflare_recipes.components.paged_batch as pb

    device = torch.device("cpu")
    capacity = 4
    tokens = 4
    blocks = 2
    inputs = BatchInputs.allocate(tokens, blocks, device, capacity=capacity, steering=True)
    inputs.steering_scales.copy_(torch.tensor([0.25, 0.75, 0.0, 0.5], dtype=torch.float32))
    inputs.live_rows.fill_(2)
    inputs.row_slot_ids[:2].copy_(torch.tensor([0, 1], dtype=torch.int32))
    inputs.row_generations[:2].copy_(torch.tensor([1, 1], dtype=torch.int32))
    inputs.page_tables[0, 0] = 0
    inputs.page_tables[1, 0] = 1
    requests = SimpleNamespace(
        capacity=capacity,
        vocab_size=32,
        generation=torch.tensor([1, 1, 0, 0], dtype=torch.int32),
        status=torch.zeros(capacity, dtype=torch.int32),
        error_code=torch.zeros(capacity, dtype=torch.int32),
    )
    pool = SimpleNamespace(
        capacity=capacity,
        state_rows=capacity,
        backing=SimpleNamespace(nbytes=0),
    )
    shard = SimpleNamespace(world_size=1)
    monkeypatch.setattr(
        pb,
        "PreparedTokenState",
        lambda *a, **kw: SimpleNamespace(
            prepare=lambda: None,
            functional=lambda: None,
            consume=lambda *x: None,
            gather=lambda: (
                torch.tensor([5, 6], dtype=torch.int64),
                torch.tensor([0, 0], dtype=torch.int64),
                torch.tensor([1, 1], dtype=torch.int32),
                torch.tensor([1, 1], dtype=torch.int32),
            ),
        ),
    )

    validator_meta = Metadata.allocate(tokens, 2, blocks, device, steering=False)
    steered_meta = Metadata.allocate(tokens, 2, blocks, device, steering=True)
    validator_batch = pb.PreparedBatch(inputs, requests, validator_meta, pool=pool, mode="decode", shard=shard).functional()
    steered_batch = pb.PreparedBatch(inputs, requests, steered_meta, pool=pool, mode="decode", shard=shard).functional()
    assert validator_batch.metadata is None
    assert steered_batch.metadata is None

    gather_calls = 0
    orig_gather = pb.gather_token_steering_scale

    def spy_gather(*args, **kwargs):
        nonlocal gather_calls
        gather_calls += 1
        return orig_gather(*args, **kwargs)

    monkeypatch.setattr(pb, "gather_token_steering_scale", spy_gather)

    totals = torch.zeros((1, 2 * capacity), dtype=torch.bfloat16)
    totals[0, capacity : capacity + 2] = 1.0
    present = torch.tensor([True, True, False, False])

    out_validator = validator_batch.begin(totals, present=present)
    assert out_validator.steering_scale is None
    assert gather_calls == 0

    out_steered = steered_batch.begin(totals, present=present)
    assert gather_calls == 1
    assert out_steered.steering_scale is not None
    assert out_steered.steering_scale.shape == (tokens, 1)
    assert torch.allclose(out_steered.steering_scale[:2, 0], torch.tensor([0.25, 0.75]))
    assert torch.all(out_steered.steering_scale[2:, 0] == 0.0)


def test_sidecar_loaders_require_hidden_size_and_check_layer_count_before_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sidecar loaders require explicit hidden_size, check layer_count before allocating buffers, and support Qwen4 hidden_size=2048."""
    import hyperflare_recipes.recipes.deepseek41.steering as ds_steering_mod
    import hyperflare_recipes.components.steering as shared_steering

    ds_path = _write_deepseek_sidecar(tmp_path / "ds_req.safetensors")
    qw_path = _write_qwen_sidecar(tmp_path / "qw_req.safetensors")

    with pytest.raises(TypeError):
        DeepSeekSteeringSidecar.load(ds_path, torch.device("cpu"))
    with pytest.raises(TypeError):
        QwenSteeringSidecar.load(qw_path, torch.device("cpu"))

    def fail_alloc(*_args, **_kwargs):
        raise AssertionError("layer_count validation must precede persistent allocation")

    monkeypatch.setattr(ds_steering_mod, "persistent_copy", fail_alloc)
    monkeypatch.setattr(shared_steering, "persistent_empty", fail_alloc)

    with pytest.raises(ValueError, match="layer outside the DeepSeek V4.1 decoder"):
        DeepSeekSteeringSidecar.load(ds_path, torch.device("cpu"), hidden_size=DS_HIDDEN, layer_count=6)
    with pytest.raises(ValueError, match="layer outside the Qwen decoder"):
        QwenSteeringSidecar.load(qw_path, torch.device("cpu"), hidden_size=QW_HIDDEN, layer_count=3)

    monkeypatch.undo()
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY

    qw4_hidden = QWEN4_35B_GEOMETRY.hidden_size
    assert qw4_hidden == 2048
    g = torch.Generator().manual_seed(77)
    b0 = torch.randn(qw4_hidden, generator=g, dtype=torch.float32)
    b0 = b0 / b0.norm()
    basis = torch.stack((b0, torch.zeros(qw4_hidden, dtype=torch.float32)), dim=0).to(torch.bfloat16)
    qw4_path = tmp_path / "qw4_sidecar.safetensors"
    save_file(
        {
            "layers.5.strength": torch.tensor(0.8, dtype=torch.float32),
            "layers.5.basis": basis,
        },
        str(qw4_path),
    )
    sc_qw4 = QwenSteeringSidecar.load(qw4_path, torch.device("cpu"), hidden_size=qw4_hidden, layer_count=40)
    assert list(sc_qw4.layers) == [5]
    assert sc_qw4.layers[5].basis.shape == (QW_RANK, qw4_hidden)


def test_gather_token_steering_scale_handles_empty_scales() -> None:
    """Empty steering_scales returns zero per-token scales without IndexError."""
    scales = torch.empty(0, dtype=torch.float32)
    rows = torch.tensor([0, 1, -1], dtype=torch.int64)
    out = gather_token_steering_scale(scales, rows, torch.tensor([True, True, False]))
    assert out.shape == (3, 1) and out.dtype == torch.float32
    assert torch.equal(out, torch.zeros((3, 1), dtype=torch.float32))


def test_prepared_batch_begin_rejects_missing_steering_scales_when_steered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PreparedBatch.begin fails closed when steering metadata is enabled but inputs lack steering_scales."""
    import hyperflare_recipes.components.paged_batch as pb

    device = torch.device("cpu")
    capacity = 4
    tokens = 4
    blocks = 2
    inputs = BatchInputs.allocate(tokens, blocks, device, capacity=capacity, steering=False)
    inputs.live_rows.fill_(2)
    inputs.row_slot_ids[:2].copy_(torch.tensor([0, 1], dtype=torch.int32))
    inputs.row_generations[:2].copy_(torch.tensor([1, 1], dtype=torch.int32))
    requests = SimpleNamespace(
        capacity=capacity,
        vocab_size=32,
        generation=torch.tensor([1, 1, 0, 0], dtype=torch.int32),
        status=torch.zeros(capacity, dtype=torch.int32),
        error_code=torch.zeros(capacity, dtype=torch.int32),
    )
    pool = SimpleNamespace(capacity=capacity, state_rows=capacity, backing=SimpleNamespace(nbytes=0))
    shard = SimpleNamespace(world_size=1)
    monkeypatch.setattr(
        pb,
        "PreparedTokenState",
        lambda *a, **kw: SimpleNamespace(
            prepare=lambda: None,
            functional=lambda: None,
            consume=lambda *x: None,
            gather=lambda: (
                torch.tensor([5, 6], dtype=torch.int64),
                torch.tensor([0, 0], dtype=torch.int64),
                torch.tensor([1, 1], dtype=torch.int32),
                torch.tensor([1, 1], dtype=torch.int32),
            ),
        ),
    )
    steered_meta = Metadata.allocate(tokens, 2, blocks, device, steering=True)
    batch = pb.PreparedBatch(inputs, requests, steered_meta, pool=pool, mode="decode", shard=shard).functional()
    totals = torch.zeros((1, 2 * capacity), dtype=torch.bfloat16)
    totals[0, capacity : capacity + 2] = 1.0
    present = torch.tensor([True, True, False, False])
    with pytest.raises(ValueError, match="steering metadata requires submission-row steering scales"):
        batch.begin(totals, present=present)


def _make_qwen38_decoder_stub(
    *,
    steered_layers: tuple[int, ...] = (0, 1, 3),
    row_shard_dma: bool = False,
    pipelined_prefill: bool = False,
    last_layer_single_row_tail: bool = False,
    qsa_row_gather: bool = False,
    has_combine_mix: bool = False,
    tokens: int = 8,
    hidden_size: int = 8,
    hc_count: int = 4,
):
    from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder
    from hyperflare_recipes.recipes.qwen38.steering import LayerSteering, SteeringSidecar

    residual_width = hc_count * hidden_size
    half = tokens // 2
    shard_tokens = half // 2
    shard_offset_a = 1
    shard_offset_b = half + 1

    class _FakeHC:
        def __init__(self, combine_mix: bool = False):
            self.has_combine_mix = combine_mix
            self.has_combine_mix_mlp = False

        def mix_runtime(self, residual, normalized=None):
            rows = residual.shape[0]
            mixed = residual[:, :hidden_size].clone()
            inj = torch.ones((rows, hc_count), dtype=torch.bfloat16)
            return mixed, inj

        def combine_norm_runtime(self, residual, block, injection):
            out = residual.clone()
            out[:, :hidden_size] = out[:, :hidden_size] + block
            return out, out[:, :hidden_size].clone()

        def combine_mix_runtime(self, residual, block, injection):
            out = residual.clone()
            out[:, :hidden_size] = out[:, :hidden_size] + block
            return out, out[:, :hidden_size].clone(), injection

        def combine_runtime(self, residual, block, injection):
            out = residual.clone()
            out[:, :hidden_size] = out[:, :hidden_size] + block
            return out

    class _FakeGDN:
        sharded = None

        def __call__(self, mixed, *, records=None, metadata=None, partitions=None):
            return torch.ones((mixed.shape[0], hidden_size), dtype=torch.bfloat16)

        def project_input_runtime(self, attn_full, *, input_encoded_bases=None, precomputed_ba=None):
            t = attn_full.clone()
            return (t, t, t, t, t, t)

        def finish_sequence_runtime(self, *args, qkvz=None, ba=None, metadata=None, input_dependencies=()):
            return torch.ones((qkvz.shape[0], hidden_size), dtype=torch.bfloat16)

    class _FakeQSA:
        def __init__(self, row_gather: bool):
            self.sharded = SimpleNamespace(mode="row") if row_gather else None

        def __call__(self, mixed, qsa_meta, *, input_encoded_bases=None):
            return torch.ones((mixed.shape[0], hidden_size), dtype=torch.bfloat16)

        def pre_gather_runtime(self, mixed, qsa_meta, *, input_encoded_bases=None):
            return SimpleNamespace(send=mixed.clone(), rows=mixed.shape[0])

        def gather_row_runtime(self, stage, *, gather_dependencies=()):
            return stage.send

        def attend_project_runtime(self, stage, gathered):
            return torch.ones((stage.rows, hidden_size), dtype=torch.bfloat16)

        def post_gather_runtime(self, stage, *, gather_dependencies=()):
            return torch.ones((stage.rows, hidden_size), dtype=torch.bfloat16)

    class _FakeMoE:
        experts = SimpleNamespace(reduces_into_shared=False)

        def __call__(self, mixed, *, num_valid_tokens=None, combine_output=True, pending_pred_out=None):
            out = torch.zeros((mixed.shape[0], hidden_size), dtype=torch.bfloat16)
            return out if combine_output else (out, out)

        def local_shared_runtime(self, src):
            return torch.zeros((src.shape[0], hidden_size), dtype=torch.bfloat16)

    class _FakeCR:
        def __init__(self, *, rows_out: int | None = None, slice_indices: torch.Tensor | None = None):
            self.rows_out = rows_out
            self.slice_indices = slice_indices

        def start(self, x, *, dependencies=(), anchors=(), clone=True):
            return x

        def finish(self, pending, dep, *, dependencies=()):
            if self.slice_indices is not None:
                return torch.index_select(pending, 0, self.slice_indices)
            if self.rows_out is not None and pending.shape[0] != self.rows_out:
                return torch.ones((self.rows_out, pending.shape[1]), dtype=pending.dtype)
            return pending

        def __call__(self, x, *, dependencies=()):
            return x

    layer_map = {}
    for layer_idx in steered_layers:
        basis = torch.zeros((2, hidden_size), dtype=torch.float32)
        basis[0, 0] = 1.0
        basis[1, 1] = 1.0
        layer_map[layer_idx] = LayerSteering(strength=0.5, basis=basis)
    sidecar = SteeringSidecar(layers=layer_map, sha256=b"" * 32)

    dec = qwen_decoder.PreparedDecoder.__new__(qwen_decoder.PreparedDecoder)
    dec.geometry = SimpleNamespace(
        hidden_size=hidden_size,
        residual_width=residual_width,
        hc_count=hc_count,
        linear_num_value_heads=2,
        num_experts_per_tok=2,
    )
    dec.weights = SimpleNamespace(steering=sidecar)
    dec.tokens = tokens
    dec.half_tokens = half
    dec.shard_tokens = shard_tokens
    dec.shard_offset_a = shard_offset_a
    dec.shard_offset_b = shard_offset_b
    dec.shard_rows_a = torch.arange(shard_offset_a, shard_offset_a + shard_tokens, dtype=torch.int64)
    dec.shard_rows_b = torch.arange(shard_offset_b, shard_offset_b + shard_tokens, dtype=torch.int64)
    dec.row_shard_dma = row_shard_dma
    dec.pipelined_prefill = pipelined_prefill
    dec.last_layer_single_row_tail = last_layer_single_row_tail
    dec.sample = True
    dec._single_row_final_mixer = last_layer_single_row_tail
    dec._single_row_residual = False
    dec._tiered_moe = None
    dec.embedding_injection = None
    dec.record_layout = None
    dec.context_capture = None
    dec.context_capture_reduce = None
    dec.context_layers = ()
    dec.sharded_context_layers = ()
    dec.capture_mixed_input = False
    dec.layer_outputs = None
    dec.residual_output = None
    dec.reductions = ()
    dec.ple = SimpleNamespace(
        publish_lookahead=lambda ple_meta: None,
        embedding_lookup=SimpleNamespace(publish=lambda ple_meta: None),
        add_to_residual=lambda res, ple_meta, parts=None: (res, None),
    )
    dec.embedding = lambda *, token_ids, num_rows: torch.ones((tokens, hidden_size), dtype=torch.bfloat16)
    dec.final_mixer = _FakeHC()
    dec.scoring = None
    dec.state = SimpleNamespace(finish_runtime=lambda rt, h, r: h)
    dec.lm_head = lambda s: s
    dec.sampler = None
    dec.layers = [
        (_FakeHC(has_combine_mix), _FakeGDN(), _FakeHC(), _FakeMoE()),
        (_FakeHC(has_combine_mix), _FakeGDN(), _FakeHC(), _FakeMoE()),
        (_FakeHC(has_combine_mix), _FakeGDN(), _FakeHC(), _FakeMoE()),
        (_FakeHC(has_combine_mix), _FakeQSA(qsa_row_gather), _FakeHC(), _FakeMoE()),
    ]
    dec._tail_pack_cols = hidden_size + residual_width + hc_count
    dec._tail_reductions = (_FakeCR(), _FakeCR())
    dec.row_shard_att_pack = tuple(SimpleNamespace(mode="bf16") for _ in dec.layers)
    dec.row_shard_ffn_pack = tuple("bf16" for _ in dec.layers)
    dec._prepare_ffn_shard = lambda moe, mixed_shard, *, num_valid_tokens=None: mixed_shard
    dec._run_ffn_gathered = lambda moe, packed_full: torch.zeros((packed_full.shape[0], hidden_size), dtype=torch.bfloat16)
    dec.final_res_gather_a = _FakeCR(rows_out=half)
    dec.final_res_gather_b = _FakeCR(rows_out=half)
    dec.final_row_reduce = None
    dec.final_hidden_gather_a = _FakeCR(rows_out=half)
    dec.final_hidden_gather_b = _FakeCR(rows_out=half)

    if row_shard_dma:
        local_slice_a = dec.shard_rows_a
        local_slice_b = dec.shard_rows_b - half
        dec.pipelined_reductions = [
            (_FakeCR(), _FakeCR(), _FakeCR(), _FakeCR()),
            *(
                (
                    _FakeCR(rows_out=half),
                    _FakeCR(rows_out=half),
                    _FakeCR(slice_indices=local_slice_a),
                    _FakeCR(slice_indices=local_slice_b),
                    _FakeCR(rows_out=half),
                    _FakeCR(rows_out=half),
                    _FakeCR(slice_indices=local_slice_a),
                    _FakeCR(slice_indices=local_slice_b),
                )
                for _ in range(1, len(dec.layers))
            ),
        ]
    elif pipelined_prefill:
        dec.pipelined_reductions = [(_FakeCR(), _FakeCR(), _FakeCR(), _FakeCR()) for _ in dec.layers]
    else:
        dec.pipelined_reductions = ()
    return dec


def _make_qwen38_runtime(
    *,
    tokens: int = 8,
    live_tokens: int = 6,
    request_ids: list[int] | None = None,
    steering_scales: list[float] | None = None,
):
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata

    req = torch.tensor(
        request_ids if request_ids is not None else [0, 0, 1, 1, 2, 2, 3, 3],
        dtype=torch.int64,
    )
    pos = torch.tensor(
        [i if i < live_tokens else -1 for i in range(tokens)],
        dtype=torch.int64,
    )
    gdn = DeltaMetadata(
        query_start_loc=torch.tensor([0, live_tokens], dtype=torch.int32),
        convolution_slots=torch.tensor([0], dtype=torch.int32),
        fresh=torch.tensor([1], dtype=torch.int32),
        accepted_tokens=torch.tensor([0], dtype=torch.int32),
        state_indices=torch.tensor([0], dtype=torch.int32),
        initial_state_indices=torch.tensor([0], dtype=torch.int32),
        final_state_indices=torch.tensor([0], dtype=torch.int32),
        checkpoint_state_indices=torch.tensor([0], dtype=torch.int32),
        checkpoint_offsets=torch.tensor([0], dtype=torch.int32),
        num_seqs=torch.tensor([1], dtype=torch.int32),
        num_tokens=torch.tensor([live_tokens], dtype=torch.int32),
    )
    qsa = QSAMetadata.allocate(tokens=tokens, batch=1, context=64, device=torch.device("cpu"))
    qsa.query_positions.copy_(pos)
    qsa.rope_positions.copy_(pos[:, None])
    qsa.request_ids.copy_(req)
    qsa.query_start_loc.copy_(torch.tensor([0, live_tokens], dtype=torch.int32))
    qsa.sequence_lengths.fill_(live_tokens)
    qsa.is_prefilling.fill_(True)
    inputs = (
        None
        if steering_scales is None
        else SimpleNamespace(steering_scales=torch.tensor(steering_scales, dtype=torch.float32))
    )
    return SimpleNamespace(
        ple=SimpleNamespace(token_ids=torch.arange(tokens, dtype=torch.int64)),
        gdn=gdn,
        qsa=qsa,
        inputs=inputs,
        capture_metadata=None,
    )


@pytest.mark.parametrize("has_combine_mix", [False, True])
@pytest.mark.parametrize("single_row_tail", [False, True])
def test_qwen38_decoder_call_applies_steering_and_validates_scales(
    monkeypatch: pytest.MonkeyPatch,
    has_combine_mix: bool,
    single_row_tail: bool,
) -> None:
    """Qwen3.8 PreparedDecoder.__call__ enforces steering_scales and steers normal + single-row tail paths."""
    from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder

    dec = _make_qwen38_decoder_stub(
        steered_layers=(0, 1, 3),
        has_combine_mix=has_combine_mix,
        last_layer_single_row_tail=single_row_tail,
    )

    # Missing inputs or missing steering_scales fails closed before layer execution.
    with pytest.raises(ValueError, match="steering-enabled Qwen decoder requires submission-row steering_scales"):
        dec(_make_qwen38_runtime(steering_scales=None))
    missing_attr_rt = _make_qwen38_runtime(steering_scales=[0.25, 0.5, 0.75, 1.0])
    missing_attr_rt.inputs = SimpleNamespace(steering_scales=None)
    with pytest.raises(ValueError, match="steering-enabled Qwen decoder requires submission-row steering_scales"):
        dec(missing_attr_rt)

    recorded: list[tuple[int, list[float], torch.Tensor]] = []
    orig_steer = qwen_decoder.steer_attention

    def spy_steer(output, layer_steering, token_scale):
        steered = orig_steer(output, layer_steering, token_scale)
        layer_idx = next(idx for idx, val in dec.weights.steering.layers.items() if val is layer_steering)
        recorded.append((layer_idx, token_scale.squeeze(1).tolist(), steered))
        return steered

    monkeypatch.setattr(qwen_decoder, "steer_attention", spy_steer)
    rt = _make_qwen38_runtime(live_tokens=5, steering_scales=[0.2, 0.4, 0.6, 0.8])
    dec(rt)

    expected_full = [0.2, 0.2, 0.4, 0.4, 0.6, 0.0, 0.0, 0.0]
    assert [idx for idx, _, _ in recorded] == [0, 1, 3]
    assert recorded[0][1] == pytest.approx(expected_full)
    assert recorded[1][1] == pytest.approx(expected_full)
    # Layer 3 is the last layer: single-row tail slices token_scale at last_idx = live_tokens - 1 = 4.
    expected_l3 = [expected_full[4]] if single_row_tail else expected_full
    assert recorded[2][1] == pytest.approx(expected_l3)
    # Real steer_attention numerically removes 0.5 * s along basis rows 0 and 1 (from 1.0 -> 1.0 - 0.5*s).
    for _, scales, steered in recorded:
        for row_idx, s in enumerate(scales):
            assert steered[row_idx, 0].item() == pytest.approx(1.0 - 0.5 * s, abs=1e-2)
            assert steered[row_idx, 2].item() == pytest.approx(1.0, abs=1e-2)


@pytest.mark.parametrize("single_row_tail", [False, True])
def test_qwen38_decoder_run_pipelined_applies_steering_and_single_row_tail(
    monkeypatch: pytest.MonkeyPatch,
    single_row_tail: bool,
) -> None:
    """Qwen3.8 _run_pipelined aligns token_scale[:h], token_scale[h:], and last_idx single-row tail."""
    from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder

    dec = _make_qwen38_decoder_stub(
        steered_layers=(0, 1, 3),
        pipelined_prefill=True,
        last_layer_single_row_tail=single_row_tail,
    )
    recorded: list[tuple[int, list[float]]] = []
    orig_steer = qwen_decoder.steer_attention

    def spy_steer(output, layer_steering, token_scale):
        layer_idx = next(idx for idx, val in dec.weights.steering.layers.items() if val is layer_steering)
        recorded.append((layer_idx, token_scale.squeeze(1).tolist()))
        return orig_steer(output, layer_steering, token_scale)

    monkeypatch.setattr(qwen_decoder, "steer_attention", spy_steer)
    rt = _make_qwen38_runtime(live_tokens=6, steering_scales=[0.1, 0.3, 0.5, 0.9])
    dec(rt)

    expected_full = [0.1, 0.1, 0.3, 0.3, 0.5, 0.5, 0.0, 0.0]
    expected = [
        (0, expected_full[:4]),
        (0, expected_full[4:]),
        (1, expected_full[:4]),
        (1, expected_full[4:]),
    ]
    if single_row_tail:
        expected.append((3, [expected_full[5]]))
    else:
        expected.extend([(3, expected_full[:4]), (3, expected_full[4:])])
    assert [idx for idx, _ in recorded] == [idx for idx, _ in expected]
    for (_, got), (_, want) in zip(recorded, expected, strict=True):
        assert got == pytest.approx(want)


@pytest.mark.parametrize("qsa_row_gather", [False, True])
@pytest.mark.parametrize("single_row_tail", [False, True])
def test_qwen38_decoder_run_row_shard_dma_applies_steering_across_all_branches(
    monkeypatch: pytest.MonkeyPatch,
    qsa_row_gather: bool,
    single_row_tail: bool,
) -> None:
    """Qwen3.8 _run_row_shard_dma aligns layer-0 halves, sharded GDN/QSA scale_a/scale_b, and single-row tail."""
    from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder

    dec = _make_qwen38_decoder_stub(
        steered_layers=(0, 1, 3),
        row_shard_dma=True,
        qsa_row_gather=qsa_row_gather,
        last_layer_single_row_tail=single_row_tail,
    )
    recorded: list[tuple[int, list[float]]] = []
    orig_steer = qwen_decoder.steer_attention

    def spy_steer(output, layer_steering, token_scale):
        layer_idx = next(idx for idx, val in dec.weights.steering.layers.items() if val is layer_steering)
        recorded.append((layer_idx, token_scale.squeeze(1).tolist()))
        return orig_steer(output, layer_steering, token_scale)

    monkeypatch.setattr(qwen_decoder, "steer_attention", spy_steer)
    rt = _make_qwen38_runtime(
        live_tokens=7,
        request_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        steering_scales=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    )
    dec(rt)

    expected_full = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.0]
    # shard_rows_a = [1, 2] -> [0.2, 0.3]; shard_rows_b = [5, 6] -> [0.6, 0.7]
    expected_scale_a = [expected_full[1], expected_full[2]]
    expected_scale_b = [expected_full[5], expected_full[6]]
    expected = [
        (0, expected_full[:4]),
        (0, expected_full[4:]),
        (1, expected_scale_a),
        (1, expected_scale_b),
    ]
    if single_row_tail:
        # last_idx = live_tokens - 1 = 6
        expected.append((3, [expected_full[6]]))
    else:
        expected.extend([(3, expected_scale_a), (3, expected_scale_b)])
    assert [idx for idx, _ in recorded] == [idx for idx, _ in expected]
    for (_, got), (_, want) in zip(recorded, expected, strict=True):
        assert got == pytest.approx(want)


def test_qwen38_staged_compilation_disabled_when_steering_active() -> None:
    """Qwen3.8 per-layer staged compilation falls back to monolithic PreparedDecoder when steering is active."""
    from hyperflare_recipes.recipes.qwen38.staged import (
        _decoder_can_stage,
        build_decoder_stages,
        build_speculative_stages,
    )

    unsteered = _make_qwen38_decoder_stub(steered_layers=(0,))
    unsteered.weights = SimpleNamespace(steering=None)
    unsteered._functional_requested = True
    unsteered.state = SimpleNamespace(gdn_partitions=None, ple_partitions=None, inputs=object())
    assert _decoder_can_stage(unsteered) is True

    steered = _make_qwen38_decoder_stub(steered_layers=(0,))
    steered._functional_requested = True
    steered.state = SimpleNamespace(gdn_partitions=None, ple_partitions=None, inputs=object())
    assert steered.weights.steering is not None
    assert _decoder_can_stage(steered) is False
    assert build_decoder_stages(steered) is None
    assert build_speculative_stages(SimpleNamespace(decoder=steered, state=steered.state)) is None

    # Fail closed instead of silently bypassing steering if weights.steering attribute is absent.
    malformed = _make_qwen38_decoder_stub(steered_layers=(0,))
    malformed.weights = SimpleNamespace()
    malformed._functional_requested = True
    malformed.state = SimpleNamespace(gdn_partitions=None, ple_partitions=None, inputs=object())
    with pytest.raises(AttributeError):
        _decoder_can_stage(malformed)


def test_deepseek41_steering_sidecar_isolated_from_tuning_identity() -> None:
    """DeepSeek V4.1 steering sidecar changes core and forward identities without busting b12x tuning cache."""
    import hashlib
    import json

    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap

    base_payload = ds_bootstrap._preparation_identity_payload(
        {"model_type": "deepseek_v3"},
        ["header-0"],
        world_size=4,
    )
    base_payload_dcp = {**base_payload, "dcp_degree": 2}
    tiered = {"tiered_moe_offload": "disabled"}
    sha_a = "aa" * 32
    sha_b = "bb" * 32

    tuning_none, core_none = ds_bootstrap._preparation_identities(
        base_payload, tiered_fields=tiered, steering_sidecar_sha256=None
    )
    tuning_a, core_a = ds_bootstrap._preparation_identities(
        base_payload, tiered_fields=tiered, steering_sidecar_sha256=sha_a
    )
    tuning_b, core_b = ds_bootstrap._preparation_identities(
        base_payload, tiered_fields=tiered, steering_sidecar_sha256=sha_b
    )
    # b12x kernel tuning cache is shared across steering variants.
    assert tuning_none == tuning_a == tuning_b
    # Exported core identity stays isolated per steering sidecar revision and matches legacy hash.
    assert len({core_none, core_a, core_b}) == 3
    expected_legacy_core_a = hashlib.sha256(
        json.dumps({**base_payload, **tiered, "steering_sidecar_sha256": sha_a}, sort_keys=True).encode()
    ).hexdigest()
    assert core_a == expected_legacy_core_a

    # DCP degree > 1 preserves exact legacy core identity while sharing tuning identity across steering.
    tuning_dcp_none, core_dcp_none = ds_bootstrap._preparation_identities(
        base_payload_dcp, tiered_fields=tiered, steering_sidecar_sha256=None
    )
    tuning_dcp_a, core_dcp_a = ds_bootstrap._preparation_identities(
        base_payload_dcp, tiered_fields=tiered, steering_sidecar_sha256=sha_a
    )
    assert tuning_dcp_none == tuning_dcp_a
    assert tuning_dcp_none != tuning_none
    assert core_dcp_none != core_dcp_a
    assert core_dcp_a == hashlib.sha256(
        json.dumps({**base_payload_dcp, **tiered, "steering_sidecar_sha256": sha_a}, sort_keys=True).encode()
    ).hexdigest()

    # Non-steering core-only modifiers still isolate core identity without changing tuning identity.
    tuning_hv, core_hv = ds_bootstrap._preparation_identities(
        base_payload, tiered_fields=tiered, host_vision_weights=True, steering_sidecar_sha256=sha_a
    )
    tuning_eq, core_eq = ds_bootstrap._preparation_identities(
        base_payload, tiered_fields=tiered, engram_quantization="bf16", steering_sidecar_sha256=sha_a
    )
    assert tuning_hv == tuning_eq == tuning_a
    assert core_hv != core_a and core_eq != core_a

    # Fail closed if a caller ever attempts to pass steering_sidecar_sha256 inside tuning_payload.
    with pytest.raises(ValueError, match="steering_sidecar_sha256"):
        ds_bootstrap._preparation_identities({**base_payload, "steering_sidecar_sha256": sha_a})

    # Forward compilation namespace also isolates steering sidecar revisions.
    w_none = SimpleNamespace(steering=None)
    w_a = SimpleNamespace(steering=SimpleNamespace(layers={0: object()}, sha256=bytes.fromhex(sha_a)))
    w_b = SimpleNamespace(steering=SimpleNamespace(layers={0: object()}, sha256=bytes.fromhex(sha_b)))
    ns_none = ds_bootstrap.build_forward_namespace(w_none, None)
    ns_a = ds_bootstrap.build_forward_namespace(w_a, None)
    ns_b = ds_bootstrap.build_forward_namespace(w_b, None)
    assert ns_none != ns_a
    assert ns_a != ns_b
